"""Check a pair of llama-neutrino2 --teacher-batch outputs against the same cases."""
import argparse
import json
import math
from pathlib import Path


def checked_positions(cases, results):
    rows = results["rows"]
    if not cases or len(rows) != len(cases):
        raise ValueError(f"Expected {len(cases)} nonempty cases, found {len(rows)}")
    for case, row in zip(cases, rows):
        key = (case["prefix"], case["case"])
        if key != (row["prefix"], row["case"]):
            raise ValueError(f"Wrong case order at {key}")
        positions = row["positions"]
        if not positions or len(positions) != len(case["teacher_tokens"]):
            raise ValueError(f"Incomplete output for {key}")
        for i, pos in enumerate(positions):
            top = pos["top"]
            if (pos["position"] != i or len(top) != 20 or len({t for t, _ in top}) != 20
                    or any(not math.isfinite(score) for _, score in top)):
                raise ValueError(f"Invalid top 20 for {key} at {i}")
            yield key, i, top


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cases", "reference", "candidate"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text())
    reference = list(checked_positions(cases, json.loads(args.reference.read_text())))
    candidate = list(checked_positions(cases, json.loads(args.candidate.read_text())))
    differences = [(key, i) for (key, i, a), (_, _, b) in zip(reference, candidate) if a != b]
    if differences:
        raise SystemExit(f"{len(differences)} differing positions, first at {differences[0]}")
    print(f"Identical top 20 IDs and log probabilities at {len(reference)} positions")


if __name__ == "__main__":
    main()
