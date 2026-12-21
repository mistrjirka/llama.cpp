import json
import random
import subprocess
import urllib.request as u


def post(url, **d):
    return json.load(
        u.urlopen(
            u.Request(
                "http://127.0.0.1:19245/" + url,
                data=json.dumps(d).encode(),
                headers={"Content-Type": "application/json"},
            ),
            timeout=1200,
        )
    )


def mem():
    return (
        subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
        )
        .decode()
        .strip()
    )


def tok(x):
    return post("tokenize", content=x, add_special=False)["tokens"]


def shipment_plan():
    """Shuffle the target records independently of the order of the questions."""
    rng = random.Random(3107)
    names = [
        "amber",
        "birch",
        "coral",
        "delta",
        "elm",
        "frost",
        "gold",
        "haze",
        "iris",
        "jade",
        "kite",
        "lime",
        "mint",
        "navy",
        "opal",
        "pine",
        "quartz",
        "rose",
        "snow",
        "teal",
        "umber",
        "vine",
        "wave",
        "zinc",
    ]
    codes = rng.sample(range(100000, 1000000), len(names))
    text = "".join(
        f"Shipment {rng.randrange(100000, 1000000)} went from warehouse {rng.randrange(900)} to shelf {rng.randrange(99999)} on day {rng.randrange(365)}.\n"
        for _ in range(6000)
    )
    order = list(range(len(names)))
    rng.shuffle(order)
    return names, codes, text, order


def shipment_prefix(length, start, step):
    names, codes, text, order = shipment_plan()
    filler = tok(text)
    assert len(filler) >= length + 2048
    for j, i in enumerate(order):
        at = start + step * j
        record = tok(
            f"\nPriority shipment {names[i]} has tracking number {codes[i]}.\n"
        )
        assert at + len(record) < length
        filler[at:at] = record
    return names, codes, filler[:length], filler[length:]
