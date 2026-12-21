"""Summarize the 18 direct retrieval requests and the 24 balanced target positions."""

import argparse
import csv
import json
import re
import statistics
import sys
from pathlib import Path

from probe_common import shipment_plan

NAMES, NUMBERS, _, ORDER = shipment_plan()


def final_codes(answer):
    lines = answer.strip().splitlines()
    if lines and lines[-1].strip() == "```":
        lines.pop()
    while lines and not lines[-1].strip():
        lines.pop()
    return re.findall(r"\b\d{6}\b", lines[-1]) if lines else []


def results(path):
    model, n = path.stem.split("-")
    n = int(n)
    start, step = (
        (540, 1330)
        if n == 32768
        else (round(n * 1800 / 110080), round(n * 4480 / 110080))
    )
    codes = dict(zip(NAMES, map(str, NUMBERS)))
    order = [NAMES[i] for i in ORDER]
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    assert len(rows) == 19 and rows[0]["test"] == "fill", path
    fill = rows[0]["timings"]
    assert fill["cache_n"] == 0 and rows[1]["new"] == 2048
    seen = []
    for i, r in enumerate(rows[1:]):
        assert r["model"] == model and r["length"] == n
        names = r["test"].split("+")
        assert not r["think"] and r["want"] == [codes[k] for k in names]
        assert n <= r["new"] + r["cache"] < n + 240
        assert r["seed"] == [42, 137, 901][i % 3]
        assert (
            r["draft_n"] == 0
            and r["settings"]["min_p"] == 0
            and r["settings"]["repeat_penalty"] == 1
        )
        want = r["want"]
        # Select the last line containing a code without consulting the answer key.
        found = []
        for line in reversed(r["answer"].splitlines()):
            found = re.findall(r"\b\d{6}\b", line)
            if found:
                break
        s = r["settings"]
        d = {
            "model": model,
            "records": n,
            "fill_tokens": fill["prompt_n"],
            "fill_tps": round(fill["prompt_per_second"], 2),
            "group": "list" if i < 3 else "pair" if i < 6 else "spread",
            "query": r["test"],
            "seed": r["seed"],
            "temperature": round(s["temperature"], 2),
            "top_p": round(s["top_p"], 2),
            "top_k": s["top_k"],
            "presence_penalty": s["presence_penalty"],
            "cached": r["cache"],
            "new": r["new"],
            "prompt_tps": round(r["pp"], 2),
            "n": r["n"],
            "decode_tps": round(r["tg"], 2),
            "decode_seconds": round((r["n"] - 1) / r["tg"], 4),
            "stop": r["stop"],
            "last_line": int(r["last_line_correct"]),
            "strict": int(r["strict"]),
            "unfenced": int(final_codes(r["answer"]) == want),
            "correct": int(found == want),
            "unordered": int(sorted(found) == sorted(want)),
            "expected": " ".join(want),
            "final_codes": " ".join(found),
            "offsets": " ".join(str(start + order.index(k) * step) for k in names),
            "early": "",
            "middle": "",
            "late": "",
            "present": "",
        }
        if i >= 6:
            assert len(names) == 2
            seen.extend(names)
            d["present"] = " ".join(str(int(code in found)) for code in want)
            for j, name in enumerate(names):
                band = ["early", "middle", "late"][order.index(name) // 8]
                d[band] = (
                    d[band] + " " + str(int(j < len(found) and found[j] == want[j]))
                ).strip()
        yield d
    assert sorted(seen) == sorted(NAMES)


def report(path):
    rows = list(results(path))

    def total(key):
        return sum(r[key] for r in rows)

    bands = [
        sum(r[key].count("1") for r in rows) for key in ("early", "middle", "late")
    ]
    correct_lists = [r["decode_seconds"] for r in rows[:3] if r["correct"]]
    print(
        path.stem,
        "correct",
        total("correct"),
        "unordered",
        total("unordered"),
        "last",
        total("last_line"),
        "strict",
        total("strict"),
        "list/pair/spread",
        [
            sum(r["correct"] for r in rows if r["group"] == g)
            for g in ("list", "pair", "spread")
        ],
        "bands",
        bands,
        "initial",
        rows[0]["fill_tps"],
        "append",
        rows[0]["prompt_tps"],
        "median decode",
        round(statistics.median(r["decode_tps"] for r in rows), 2),
        "list seconds",
        round(statistics.median(correct_lists), 3) if correct_lists else None,
        "clipped",
        sum(r["stop"] == "limit" for r in rows),
        file=sys.stderr,
    )
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("logs", nargs="+", type=Path)
    args = p.parse_args()
    data = [row for path in args.logs for row in report(path)]
    out = csv.DictWriter(sys.stdout, fieldnames=data[0].keys(), lineterminator="\n")
    out.writeheader()
    out.writerows(data)
