import random

from probe_common import post, tok

rng = random.Random(350)
lines = [
    f"Package {i} from warehouse {rng.randrange(600)} was dispatched to shelf {rng.randrange(99999)} on day {rng.randrange(365)}.\n"
    for i in range(2200)
]
ids = tok("".join(lines))[:32000]
keys = ["482159", "356823", "792364", "945816"]
for i, at in enumerate([5000, 13500, 20700, 26100]):
    ids[at:at] = tok(
        f"\nPriority shipment {chr(65 + i)} has tracking number {keys[i]}.\n"
    )
ids += tok(
    "\nList the four priority shipment tracking numbers in order A, B, C, D. Copy the six digits of each.\nPriority shipment A has tracking number"
)
x = post("completion", prompt=ids, n_predict=128, temperature=0, seed=42)
print(x["timings"], x["content"], [k in x["content"] for k in keys])
