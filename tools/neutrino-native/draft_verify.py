"""Benchmark only. Compare batched draft verification against serial greedy decoding."""
import argparse
import ctypes as C
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from fermion._neutrino2._gpu._draft import DraftHead

P, I = C.c_void_p, C.c_int
IP = C.POINTER(I)


class Target:
    def __init__(self, library, weights, capacity):
        dll = self.dll = C.CDLL(str(library.resolve()))
        for name, result, args in [
            ("open", P, [C.c_char_p, I]), ("close", None, [P]),
            ("tensor", P, [P, I, IP]), ("eval", I, [P, IP, I, IP, I]),
            ("keep", I, [P, I]), ("reset", None, [P]),
        ]:
            f = getattr(dll, "n2_" + name)
            f.restype, f.argtypes = result, args
        self.ctx = dll.n2_open(bytes(weights.absolute()), capacity)
        if not self.ctx:
            raise RuntimeError("Could not load target or enable recurrent rollback")
        self.capacity = capacity

    def tensor(self, index, shape, bf=False):
        host = I()
        ptr = self.dll.n2_tensor(self.ctx, index, C.byref(host))
        if not ptr:
            raise RuntimeError(f"Unexpected tensor geometry for {index}")
        if host.value:
            if index == 3:
                raise RuntimeError("Draft taps must reside on the GPU")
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
def generate(tgt, draft, taps, ids, count, k, inject=False):
    if not ids or not 1 <= count <= tgt.capacity - len(ids) or not 0 <= k <= 8:
        raise ValueError("Invalid input, generation budget or draft length")
    torch.cuda.synchronize()
    tgt.dll.n2_reset(tgt.ctx)
    draft.reset()
    for pos in range(0, len(ids), 512):
        chunk = ids[pos:pos+512]
        token = tgt.eval(chunk, True)[-1]
        if k:
            draft.append_ctx(taps[:len(chunk)].bfloat16(), pos)
            torch.cuda.synchronize()
    pos = len(ids)
    output = [token]
    proposed = accepted = calls = rejected = 0
    start = time.perf_counter()
    while len(output) < count and output[-1] != 200006:
        n = min(k, count - len(output) - 1)
        guess = list(draft.draft(output[-1], pos, n))[:n] if n else []
        if inject and guess:
            guess[0] = 0
        pred = tgt.eval([output[-1], *guess])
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
                tok_s=(len(output)-1)/seconds, ids=output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lib", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True, help='JSON list of {"ids": [token IDs]}')
    parser.add_argument("--steps", type=int, nargs="+", default=[2, 4])
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--capacity", type=int, default=4096)
    parser.add_argument("--fault-test", action="store_true")
    args = parser.parse_args()
    if not args.steps or min(args.steps) < 1 or max(args.steps) > 8:
        parser.error("Draft length must be 1..8")
    torch.cuda.set_device(0)
    target = Target(args.lib, args.model, args.capacity)
    failed = False
    try:
        model = SimpleNamespace(device=torch.device("cuda:0"), dtype=torch.bfloat16,
                                embed_w=target.tensor(0, (200058, 2304), True),
                                embed_norm_w=target.tensor(1, (2304,)),
                                head_w=target.tensor(2, (200058, 2304), True))
        taps = target.tensor(3, (512, 4, 2304))
        draft = DraftHead(args.draft, model, max_steps=max(args.steps))
        cases = json.loads(args.inputs.read_text())
        for index, case in enumerate(cases):
            ids = case["ids"]
            base = generate(target, draft, taps, ids, args.tokens, 0)
            print(json.dumps(dict(case=index, **base)), flush=True)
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
                    # Do not publish a divergent continuation as the result.
                    row["ids"] = base["ids"]
                    row["fallback"] = True
                print(json.dumps(dict(case=index, match=match, **row)), flush=True)
    finally:
        target.close()
    if failed:
        raise SystemExit("Greedy mismatch. Returned serial IDs for failed cases.")


if __name__ == "__main__":
    main()
