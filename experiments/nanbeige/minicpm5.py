"""Run the 110080-token test, optionally repeating it after unrelated shipments."""

import argparse
import json
import random
import re

from probe_common import mem, post, shipment_prefix, tok

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--extend", type=int, help="Total prefix length for the second probe"
)
parser.add_argument("--audit", action="store_true", help="Include list token scores")
parser.add_argument(
    "--save", help="Save a server slot after the list, using this filename"
)
parser.add_argument(
    "--step", action="store_true", help="Also request the list one token at a time"
)
args = parser.parse_args()
if args.extend and args.step:
    parser.error("Use --step with one prefix length")
probe_prompt = []
names, codes, prefix, _ = shipment_prefix(110080, 1800, 4480)


def run(label, prompt, expected, limit, grammar=None):
    opts = {"grammar": grammar} if grammar else {}
    if label == "list" and args.audit:
        opts.update(n_probs=5, return_tokens=True, post_sampling_probs=False)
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
    if label != "fill":
        assert t["cache_n"] >= len(prompt) - 4096, t
    found = re.findall(r"\b\d{6}\b", x["content"])
    want = [str(codes[i]) for i in expected]
    row = {
        "test": label,
        "cache": t["cache_n"],
        "new": t["prompt_n"],
        "pp": round(t["prompt_per_second"], 2),
        "tg": round(t["predicted_per_second"], 2),
        "n": t["predicted_n"],
        "text": x["content"],
        "draft_n": t.get("draft_n", 0),
        "accepted": t.get("draft_n_accepted", 0),
        "correct": sum(a == b for a, b in zip(want, found)),
        "want": want,
        "found": found,
        "mib": int(mem()) if label in ("fill", "list", "zinc") else None,
    }
    if label == "list":
        probe_prompt[:] = prompt
        row["last_prompt_token"] = prompt[-1]
        if args.audit:
            row["probs"] = x["completion_probabilities"]
        if args.save:
            post("slots/0?action=save", filename=args.save)
    print(json.dumps(row), flush=True)


def probe(prefix):
    q = tok(
        "\nList the six-digit priority shipment tracking numbers in this exact order: amber, birch, coral, delta, elm, frost, gold, haze.\nPriority shipment amber has tracking number"
    )
    run("fill", prefix[:-2048], [], 1)
    run("list", prefix[: -len(q)] + q, range(8), 144)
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


probe(prefix)
if args.extend is not None:
    assert 112640 <= args.extend <= 210000
    rng = random.Random(4801)
    extra = tok(
        "".join(
            f"Shipment {rng.randrange(100000, 1000000)} went from warehouse {rng.randrange(900)} to shelf {rng.randrange(99999)} on day {rng.randrange(365)}.\n"
            for _ in range(5000)
        )
    )
    assert len(extra) >= args.extend - len(prefix)
    probe(prefix + extra[: args.extend - len(prefix)])

# Replay the same prompt without allowing any draft tokens.
if args.step:
    generated = []
    for i in range(144):
        x = post(
            "completion",
            prompt=probe_prompt + generated,
            n_predict=1,
            cache_prompt=True,
            n_probs=5,
            post_sampling_probs=False,
            temperature=0,
            seed=42,
            return_tokens=True,
        )
        t = x["timings"]
        assert t.get("draft_n", 0) == 0, t
        assert t["cache_n"] >= len(probe_prompt) - 2048
        if not x.get("completion_probabilities"):
            break
        item = x["completion_probabilities"][0]
        generated.append(item["id"])
        print(
            json.dumps({"test": "step", "i": i, "p": item, "new": t["prompt_n"]}),
            flush=True,
        )
