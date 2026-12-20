"""Measure real cached appends and retrieval at increasing context depths."""

import json
import random
import re
import sys

from probe_common import mem, post, tok

limit = int(sys.argv[1])
rng = random.Random(741)
ids = tok(
    "".join(
        f"Package {i} from warehouse {rng.randrange(600)} was dispatched to shelf {rng.randrange(99999)} on day {rng.randrange(365)}.\n"
        for i in range(8300)
    )
)
keys = ["482159", "356823", "792364", "945816", "714253", "268415", "629754", "183579"]
for i, pos in enumerate([3400, 15850, 28600, 43100, 60300, 76540, 90310, 105700]):
    ids[pos:pos] = tok(
        f"\nPriority shipment {chr(65 + i)} has tracking number {keys[i]}.\n"
    )
assert len(ids) > limit


def ask(prompt, n, label, expect=(), fresh=2048):
    x = post(
        "completion",
        prompt=prompt,
        n_predict=n,
        cache_prompt=True,
        temperature=0,
        seed=42,
        ignore_eos=False,
    )
    t = x["timings"]
    nums = re.findall(r"\b\d{6}\b", x["content"])
    print(
        json.dumps(
            {
                "label": label,
                "used_mib": int(mem()),
                "cache": t["cache_n"],
                "new": t["prompt_n"],
                "pp": round(t["prompt_per_second"], 2),
                "tg": round(t["predicted_per_second"], 2),
                "generated": t["predicted_n"],
                "accepted": t.get("draft_n_accepted"),
                "draft": t.get("draft_n"),
                "correct": sum(a == b for a, b in zip(nums, expect)),
                "expected": len(expect),
                "extra": nums[len(expect) :],
                "text": x["content"],
            }
        ),
        flush=True,
    )
    assert t["cache_n"] + t["prompt_n"] == len(prompt)
    if expect:
        assert t["prompt_n"] == fresh


p = ids[:110080]
ask(p, 1, "fill")
for i, letters in enumerate(["ABCDEFGH", "G", "C", "F"]):
    if len(p) + 2048 + 160 > limit:
        break
    if i == 0:
        q = tok(
            "\nList the eight priority shipment tracking numbers in order A, B, C, D, E, F, G, H. Copy the six digits of each.\nPriority shipment A has tracking number"
        )
    else:
        q = tok(
            f"\nWhat was the six-digit tracking number for priority shipment {letters}? Copy only the number.\nPriority shipment {letters} has tracking number"
        )
    p += ids[len(p) : len(p) + 2048 - len(q)] + q
    ask(p, 144 if i == 0 else 10, letters, [keys[ord(ch) - 65] for ch in letters])
if limit - len(p) > 2304:
    p += ids[len(p) : limit - 2304]
    ask(p, 1, "extend")
    q = tok(
        "\nWhat was the six-digit tracking number for priority shipment B? Copy only the number.\nPriority shipment B has tracking number"
    )
    ask(p + ids[len(p) : len(p) + 2048 - len(q)] + q, 16, "deep-B", [keys[1]])

# Ask the same question twice. Rewind only the last 32 prompt positions
# for a second pass that must take the dense path (below 128 queries).
if "--replay" in sys.argv or "--single" in sys.argv:
    for i, letter in enumerate("CFGBEH"):
        q = tok(
            f"\nWhat was the six-digit tracking number for priority shipment {letter}? Copy only the number.\nPriority shipment {letter} has tracking number"
        )
        prefix = ids[:110080]
        start = tok("!?@#%&"[i] + "\n")
        if start[0] == ids[len(prefix)]:
            start = tok("~\n")
        pair = (
            prefix
            + start
            + ids[len(prefix) : len(prefix) + 2048 - len(q) - len(start)]
            + q
        )
        expect = [keys[ord(letter) - 65]]
        ask(pair, 12, "pair-" + letter, expect)
        if "--replay" in sys.argv:
            ask(pair[:-32], 1, "rewind-" + letter)
            ask(pair, 12, "last32-" + letter, expect, 32)
