"""Benchmark only. Compare batched draft verification against serial greedy decoding."""
import argparse
import ctypes as C
import json
import math
import time
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from fermion._neutrino2._gpu._draft import DraftHead

P, I = C.c_void_p, C.c_int
IP = C.POINTER(I)


class Target:
    def __init__(self, library, weights, capacity, batch_size):
        dll = self.dll = C.CDLL(str(library.resolve()))
        for name, result, args in [
            ("open_greedy", P, [C.c_char_p, I, I]), ("save_prompt", I, [P]), ("restore_prompt", I, [P]), ("close", None, [P]),
            ("tensor", P, [P, I, IP]), ("eval", I, [P, IP, I, IP, I]),
            ("keep", I, [P, I]), ("reset", None, [P]),
        ]:
            f = getattr(dll, "n2_" + name)
            f.restype, f.argtypes = result, args
        self.ctx = dll.n2_open_greedy(bytes(weights.absolute()), capacity, batch_size)
        if not self.ctx:
            raise RuntimeError("Could not load target or enable recurrent rollback")
        self.capacity = capacity
        self.batch_size = batch_size

    def tensor(self, index, shape, bf=False):
        host = I()
        ptr = self.dll.n2_tensor(self.ctx, index, C.byref(host))
        if not ptr:
            raise RuntimeError(f"Unexpected tensor geometry for {index}")
        if host.value:
            if index != 1:
                raise RuntimeError("Draft taps and matrices must reside on the GPU")
            buf = ((C.c_int16 if bf else C.c_float) * math.prod(shape)).from_address(ptr)
            t = torch.frombuffer(buf, dtype=torch.int16 if bf else torch.float32).view(shape).cuda()
        else:
            obj = SimpleNamespace(__cuda_array_interface__={
                "version": 2, "shape": shape, "data": (ptr, False),
                "typestr": "<i2" if bf else "<f4", "strides": None})
            t = torch.as_tensor(obj, device="cuda")
            if t.data_ptr() != ptr:
                raise RuntimeError("Expected an alias of the target weights")
        return t.view(torch.bfloat16) if bf else t

    def eval(self, ids, prefill=False):
        n = len(ids)
        result = (I * n)()
        rc = self.dll.n2_eval(self.ctx, (I * n)(*ids), n, result, prefill)
        if rc:
            raise RuntimeError(f"Target evaluation failed ({rc})")
        return list(result)

    def close(self):
        torch.cuda.synchronize()
        self.dll.n2_close(self.ctx)
        self.ctx = None


def accept(proposed, predicted):
    # predicted[0] follows the anchor. Keep the anchor and exactly the matching prefix.
    for i, tok in enumerate(proposed):
        if predicted[i] != tok:
            return i
    return len(proposed)


@torch.inference_mode()
def prefill(tgt, draft, taps, ids, with_draft):
    torch.cuda.synchronize()
    tgt.dll.n2_reset(tgt.ctx)
    draft.reset()
    started = time.perf_counter()
    batch = tgt.batch_size
    for pos in range(0, len(ids), batch):
        chunk = ids[pos:pos+batch]
        token = tgt.eval(chunk, True)[-1]
        if with_draft:
            draft.append_ctx(taps[:len(chunk)].bfloat16(), pos)
            torch.cuda.synchronize()
        if (pos + batch) % 16384 == 0:
            print(f"prefilled {pos+len(chunk)}/{len(ids)}", file=sys.stderr, flush=True)
    return token, time.perf_counter()-started


@torch.inference_mode()
def generate(tgt, draft, taps, ids, count, k, inject=False, first=None):
    if not ids or not 1 <= count <= tgt.capacity - len(ids) or not 0 <= k <= 8:
        raise ValueError("Invalid input, generation budget or draft length")
    if first is None:
        token, _ = prefill(tgt, draft, taps, ids, bool(k))
    else:
        token = first
    pos = len(ids)
    output = [token]
    proposed = accepted = calls = rejected = 0
    draft_time = target_time = 0.0
    start = time.perf_counter()
    while len(output) < count and output[-1] != 200006:
        n = min(k, count - len(output) - 1)
        t0 = time.perf_counter()
        guess = list(draft.draft(output[-1], pos, n))[:n] if n else []
        if len(guess) != n:
            raise RuntimeError(f"Requested {n} guesses but draft head produced {len(guess)}")
        if inject and guess:
            guess[0] = 0
        t1 = time.perf_counter()
        draft_time += t1-t0
        pred = tgt.eval([output[-1], *guess])
        target_time += time.perf_counter()-t1
        hits = accept(guess, pred)
        keep = hits + 1
        rc = tgt.dll.n2_keep(tgt.ctx, keep)
        if rc:
            raise RuntimeError(f"Rollback failed ({rc})")
        if k:
            # Never append hidden states belonging to rejected guesses.
            draft.append_ctx(taps[:keep].bfloat16(), pos)
            torch.cuda.synchronize()
        pos += keep
        proposed += len(guess)
        accepted += hits
        rejected += hits < len(guess)
        calls += 1
        for tok in pred[:keep]:
            output.append(tok)
            if tok == 200006:
                break
    seconds = time.perf_counter() - start
    return dict(k=k, injected=inject, generated=len(output), calls=calls, accepted=accepted,
                proposed=proposed, rejected_batches=rejected, seconds=seconds,
                draft_s=draft_time, target_s=target_time, tok_s=(len(output)-1)/seconds, ids=output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lib", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True, help='JSON list of {"ids": [token IDs]}')
    parser.add_argument("--steps", type=int, nargs="+", default=[1])
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--capacity", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, choices=[512, 1024], default=512)
    parser.add_argument("--fault-test", action="store_true")
    parser.add_argument("--draft-shortlist", action="store_true",
                        help="Restrict guesses to 16,384 IDs. The target still checks its full vocabulary.")
    parser.add_argument("--warmup", action="store_true", help="Run each draft width once before timing")
    parser.add_argument("--draft-only", action="store_true",
                        help="Generate once with drafting, without saving a prompt or running a serial comparison")
    parser.add_argument("--shared-prompt", action="store_true",
                        help="Prefill once with drafting. Restore the prompt for each subsequent width and serial check.")
    args = parser.parse_args()
    if args.draft_only and (len(args.steps) != 1 or args.shared_prompt or args.fault_test):
        parser.error("--draft-only requires one width and no comparison flags")
    if args.shared_prompt and args.fault_test:
        parser.error("Use separate prompts for forced rejection checks")
    if not args.steps or min(args.steps) < 1 or max(args.steps) > 8:
        parser.error("Draft length must be 1..8")
    torch.cuda.set_device(0)
    target = Target(args.lib, args.model, args.capacity, args.batch_size)
    failed = False
    try:
        model = SimpleNamespace(device=torch.device("cuda:0"), dtype=torch.bfloat16,
                                embed_w=target.tensor(0, (200058, 2304), True),
                                embed_norm_w=target.tensor(1, (2304,)),
                                head_w=target.tensor(2, (200058, 2304), True))
        taps = target.tensor(3, (args.batch_size, 4, 2304))
        # This tokenizer separates raw pieces, space-prefixed pieces and special tokens.
        # The list depends only on the tokenizer layout, never on a reference answer.
        shortlist = None
        if args.draft_shortlist:
            ids = [*range(6144), *range(149856, 160036), *range(199998, 200058)]
            shortlist = torch.tensor(ids, dtype=torch.long, device=model.device)
        draft = DraftHead(args.draft, model, max_steps=max(args.steps), sub_vocab=shortlist)
        cases = json.loads(args.inputs.read_text())
        if not cases:
            raise ValueError("No test cases")
        if args.warmup:
            for k in (args.steps if args.draft_only else [0, *args.steps]):
                generate(target, draft, taps, cases[0]["ids"][:64], min(args.tokens, k+4), k)
        for index, case in enumerate(cases):
            ids = case["ids"]
            if args.draft_only:
                if not ids or not 1 <= args.tokens <= args.capacity - len(ids):
                    raise ValueError("Invalid prompt size or generation budget")
                first, seconds = prefill(target, draft, taps, ids, True)
                row = generate(target, draft, taps, ids, args.tokens, args.steps[0], first=first)
                print(json.dumps(dict(case=index, shortlist=args.draft_shortlist, prompt_n=len(ids),
                                      prefill_s=seconds, **row)), flush=True)
                continue
            if args.shared_prompt:
                # The drafted result is generated first, without a serial oracle.
                # A saved target state is used solely for independent comparisons.
                if len(ids) + args.tokens > args.capacity or not ids:
                    raise ValueError("Invalid shared prompt size")
                first, seconds = prefill(target, draft, taps, ids, True)
                print(f"prefill complete {len(ids)} in {seconds:.3f}s", file=sys.stderr, flush=True)
                if target.dll.n2_save_prompt(target.ctx):
                    raise RuntimeError("Could not save target prompt")
                snapshot = draft.snapshot() if len(args.steps) > 1 else None
                runs = []
                for i, k in enumerate(args.steps):
                    if i:
                        if target.dll.n2_restore_prompt(target.ctx):
                            raise RuntimeError("Could not restore target prompt")
                        draft.restore(snapshot)
                        torch.cuda.synchronize()
                    row = generate(target, draft, taps, ids, args.tokens, k, first=first)
                    runs.append(row)
                    print(f"draft={k} rate={row['tok_s']:.3f} accepted={row['accepted']}/{row['proposed']}",
                          file=sys.stderr, flush=True)
                if target.dll.n2_restore_prompt(target.ctx):
                    raise RuntimeError("Could not restore control prompt")
                base = generate(target, draft, taps, ids, args.tokens, 0, first=first)
                for row in runs:
                    row["match"] = row["ids"] == base["ids"]
                    failed |= not row["match"]
                for row in runs + [base]:
                    print(json.dumps(dict(case=index, shortlist=args.draft_shortlist, prompt_n=len(ids),
                                          prefill_s=seconds, **row)), flush=True)
                continue
            base = generate(target, draft, taps, ids, args.tokens, 0)
            print(json.dumps(dict(case=index, shortlist=args.draft_shortlist, **base)), flush=True)
            runs = [(k, False) for k in args.steps]
            if args.fault_test:
                runs.append((min(args.steps), True))
            for k, fault in runs:
                row = generate(target, draft, taps, ids, args.tokens, k, fault)
                match = row["ids"] == base["ids"]
                if not match:
                    failed = True
                    row["first_mismatch"] = next(
                        (i for i, (a, b) in enumerate(zip(row["ids"], base["ids"])) if a != b),
                        min(len(row["ids"]), len(base["ids"])))
                    row["serial_ids"] = base["ids"]
                print(json.dumps(dict(case=index, shortlist=args.draft_shortlist, match=match, **row)), flush=True)
    finally:
        target.close()
    if failed:
        raise SystemExit("Greedy mismatch. Actual draft and serial IDs are recorded for failed cases.")


if __name__ == "__main__":
    main()
