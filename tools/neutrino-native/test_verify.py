"""Compare every target logit after batching and partial rollback. No draft model required."""
import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lib", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--capacity", type=int, default=4096)
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--score-digests", action="store_true",
                        help="Print a digest of every serial score vector for comparison across builds")
    args = parser.parse_args()
    if args.tokens < 10:
        parser.error("Use at least 10 tokens to test the largest batch and its successor")
    lib = C.CDLL(str(args.lib.resolve()))
    ptr, integer, ids = C.c_void_p, C.c_int, C.POINTER(C.c_int)
    for name, result, params in [
        ("open", ptr, [C.c_char_p, integer]), ("close", None, [ptr]),
        ("eval", integer, [ptr, ids, integer, ids, integer]),
        ("logits", ptr, [ptr, integer]), ("keep", integer, [ptr, integer]),
        ("reset", None, [ptr]),
    ]:
        fn = getattr(lib, "n2_" + name)
        fn.restype, fn.argtypes = result, params
    ctx = lib.n2_open(bytes(args.model.absolute()), args.capacity)
    if not ctx:
        raise RuntimeError("Cannot load verification target")

    def evaluate(tokens, prefill=False):
        n = len(tokens)
        output = (integer * n)()
        rc = lib.n2_eval(ctx, (integer * n)(*tokens), n, output, prefill)
        if rc:
            raise RuntimeError(f"Decode error {rc}")
        return output

    def scores(row):
        data = lib.n2_logits(ctx, row)
        if not data:
            raise RuntimeError("Missing logits")
        return C.string_at(data, 200058 * C.sizeof(C.c_float))

    def keep(n):
        if lib.n2_keep(ctx, n):
            raise RuntimeError("Rollback failed")

    def start(prompt):
        lib.n2_reset(ctx)
        for pos in range(0, len(prompt), 512):
            first = evaluate(prompt[pos:pos+512], True)[-1]
        return first

    failures = checked = 0
    try:
        cases = json.loads(args.inputs.read_text())
        if not cases:
            raise ValueError("No test cases")
        for index, case in enumerate(cases):
            prompt = case["ids"]
            if not prompt or len(prompt) + args.tokens > args.capacity:
                raise ValueError("Empty prompt or insufficient context")
            tokens = [start(prompt)]
            reference = []
            for _ in range(args.tokens):
                tokens.append(evaluate(tokens[-1:])[0])
                reference.append(scores(0))
                if args.score_digests:
                    print("digest", index, hashlib.sha256(reference[-1]).hexdigest(), flush=True)
                keep(1)
            for width in range(2, 10):
                if start(prompt) != tokens[0]:
                    raise RuntimeError("Prefill mismatch")
                pos = 0
                while pos < args.tokens:
                    n = min(width, args.tokens - pos)
                    # Reject the last half of the first batch. Subsequent
                    # predictions must be independent of that rejected suffix.
                    accepted = n if pos else (n + 1) // 2
                    batch = tokens[pos:pos+accepted] + [0] * (n - accepted)
                    pred = evaluate(batch)
                    for j in range(accepted):
                        checked += 1
                        if pred[j] != tokens[pos+j+1] or scores(j) != reference[pos+j]:
                            failures += 1
                            print(f"Mismatch case={index} width={width} pos={pos+j}", flush=True)
                    keep(accepted)
                    pos += accepted
            print(f"case={index} checked={checked} failures={failures}", flush=True)
    finally:
        lib.n2_close(ctx)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
