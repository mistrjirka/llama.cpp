"""Score requested order without consuming the output budget on reasoning."""

import argparse
import json
import re

from probe_common import post, shipment_prefix, tok

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--long", action="store_true", help="Run 48 pairs at 110080 instead of 12 at 32768"
)
args = parser.parse_args()
params = (110080, 1800, 4480) if args.long else (32768, 600, 1320)
names, codes, prefix, _ = shipment_prefix(*params)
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
if args.long:
    pairs += [(j, i) for i, j in pairs]
    pairs += [(i, (i + 6) % 24) for i in range(24)]
    assert len(set(pairs)) == 48

for i, j in pairs:
    q = tok(
        f"\nGive the tracking numbers for priority shipments {names[i]} and {names[j]}, in that order. Write the two six-digit codes separated by a comma.\nThe two tracking numbers for {names[i]} and {names[j]} are"
    )
    x = post(
        "completion",
        prompt=prefix + q,
        n_predict=32,
        cache_prompt=True,
        grammar=grammar,
        temperature=0,
        seed=42,
    )
    t = x["timings"]
    found = re.findall(r"\b\d{6}\b", x["content"])
    want = [str(codes[i]), str(codes[j])]
    print(
        json.dumps(
            {
                "test": names[i] + "+" + names[j],
                "cache": t["cache_n"],
                "new": t["prompt_n"],
                "correct": sum(a == b for a, b in zip(want, found)),
                "want": want,
                "found": found,
                "text": x["content"],
            }
        ),
        flush=True,
    )
    assert t["cache_n"] + t["prompt_n"] == len(prefix) + len(q)
