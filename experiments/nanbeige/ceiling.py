"""Measure cached append, ordered pairs and independent lookups near the context limit."""

import argparse
import json
import re

from probe_common import mem, post, shipment_prefix, tok

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("context", type=int)
args = parser.parse_args()
length = args.context - 256
start = length // 60
step = (length - 2 * start) // 23
names, codes, prefix, _ = shipment_prefix(length, start, step)


def run(label, prompt, expected, limit, grammar=None):
    opts = {"grammar": grammar} if grammar else {}
    x = post(
        "completion",
        prompt=prompt,
        n_predict=limit,
        cache_prompt=True,
        temperature=0,
        seed=42,
        **opts,
    )
    t = x["timings"]
    assert t["cache_n"] + t["prompt_n"] == len(prompt)
    assert not x.get("truncated")
    found = re.findall(r"\b\d{6}\b", x["content"])
    want = [str(codes[i]) for i in expected]
    row = {
        "test": label,
        "cache": t["cache_n"],
        "new": t["prompt_n"],
        "pp": round(t["prompt_per_second"], 2),
        "tg": round(t["predicted_per_second"], 2),
        "n": t["predicted_n"],
        "correct": sum(a == b for a, b in zip(want, found)),
        "want": want,
        "found": found,
        "mib": int(mem()) if label in ("fill", "list", "zinc") else None,
    }
    print(json.dumps(row), flush=True)


q = tok(
    "\nList the six-digit priority shipment tracking numbers in this exact order: amber, birch, coral, delta, elm, frost, gold, haze.\nPriority shipment amber has tracking number"
)
run("fill", prefix[:-2048 - len(q)], [], 1)
run("list", prefix[:-len(q)] + q, range(8), 144)
grammar = 'root ::= " "? [0-9]{6} ", " [0-9]{6}'
pairs = [
    (14, 2),
    (4, 17),
    (12, 23),
    (22, 0),
    (10, 9),
    (3, 19),
    (11, 6),
    (15, 5),
    (21, 7),
    (13, 20),
    (8, 18),
    (1, 16),
]
pairs += [(j, i) for i, j in pairs]
pairs += [(i, (i + 6) % 24) for i in range(24)]
assert len(set(pairs)) == 48

for i, j in pairs:
    q = tok(
        f"\nGive the tracking numbers for priority shipments {names[i]} and {names[j]}, in that order. Write the two six-digit codes separated by a comma.\nThe two tracking numbers for {names[i]} and {names[j]} are"
    )
    run(names[i] + "+" + names[j], prefix + q, [i, j], 32, grammar)

for i, name in enumerate(names):
    q = tok(
        f"\nWhat is the six-digit tracking number for priority shipment {name}? Copy the number.\nPriority shipment {name} has tracking number"
    )
    run(name, prefix + q, [i], 10)
