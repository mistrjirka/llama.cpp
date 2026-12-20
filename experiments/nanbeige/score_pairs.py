"""Recombine already generated single answers. This does not run inference."""

import csv
from pathlib import Path
from statistics import median


def score(rows, profile):
    singles = {
        row["test"]: row["generated"].split()[0]
        for row in rows
        if row["sequence"] == "hard"
        and row["profile"] == profile
        and row["test"] not in {"fill", "list"}
        and "+" not in row["test"]
    }
    pairs = [
        row for row in rows
        if row["sequence"] == "ordered110" and row["profile"] == profile
    ]
    assert len(singles) == 24 and len(pairs) == 48
    assert len({row["test"] for row in pairs}) == len(pairs)
    direct = set()
    split = first = second = 0
    for row in pairs:
        names = row["test"].split("+")
        combined = [singles[name] for name in names]
        answer = row["generated"].split()
        expected = row["expected"].split()
        if answer == expected:
            direct.add(row["test"])
        first += answer[0] == expected[0]
        second += answer[1] == expected[1]
        split += combined == expected
    speed = median(float(r["tg"]) for r in pairs)
    print(
        f"{profile}: direct {len(direct)}, first {first}, second {second}, "
        f"recombined {split} (out of {len(pairs)}), median {speed:.2f} tokens/s"
    )
    return direct


if __name__ == "__main__":
    with Path(__file__).with_name("accuracy.csv").open(newline="") as f:
        data = list(csv.DictReader(f))
    old = score(data, "control")
    new = score(data, "candidate")
    print("Fixed:", sorted(new - old))
    print("Regressed:", sorted(old - new))
