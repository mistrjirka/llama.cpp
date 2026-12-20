"""Independent exact-match queries after a 110080-token shared prefix."""

import json
import re

from probe_common import mem, post, shipment_prefix, tok

names, codes, prefix, suffix = shipment_prefix(110080, 1800, 4480)


def ask(label, prompt, count, expected):
    a = post(
        "completion",
        prompt=prompt,
        n_predict=count,
        cache_prompt=True,
        temperature=0,
        seed=42,
    )
    t = a["timings"]
    found = re.findall(r"\b\d{6}\b", a["content"])
    correct = sum(str(code) == s for code, s in zip(expected, found))
    print(
        json.dumps(
            {
                "test": label,
                "cache": t["cache_n"],
                "new": t["prompt_n"],
                "pp": round(t["prompt_per_second"], 2),
                "tg": round(t["predicted_per_second"], 2),
                "n": t["predicted_n"],
                "correct": correct,
                "want": expected,
                "found": found,
                "text": a["content"],
                "mib": int(mem()),
            }
        ),
        flush=True,
    )
    assert t["cache_n"] + t["prompt_n"] == len(prompt)


ask("fill", prefix, 1, [])
q = tok(
    "\nList the six-digit priority shipment tracking numbers in this exact order: amber, birch, coral, delta, elm, frost, gold, haze.\nPriority shipment amber has tracking number"
)
ask(
    "list",
    prefix + suffix[: 2048 - len(q)] + q,
    144,
    codes[:8],
)
for i, name in enumerate(names):
    q = tok(
        f"\nWhat is the six-digit tracking number for priority shipment {name}? Copy the number.\nPriority shipment {name} has tracking number"
    )
    ask(name, prefix + q, 10, [codes[i]])

# Reorder two records in each prompt. Match only the first two six-digit numbers.
for i, j in [(14, 2), (4, 17), (12, 23), (22, 0), (10, 9), (3, 19), (11, 6), (15, 5)]:
    q = tok(
        f"\nGive the tracking numbers for priority shipments {names[i]} and {names[j]}, in that order. Write the two six-digit codes separated by a comma.\nAnswer:"
    )
    ask(names[i] + "+" + names[j], prefix + q, 32, [codes[i], codes[j]])
