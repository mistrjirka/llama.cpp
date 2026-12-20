import random
import re
import sys

from probe_common import mem, post, tok

deep = "--deep" in sys.argv
rng = random.Random(350)
lines = [
    f"Package {i} from warehouse {rng.randrange(600)} was dispatched to shelf {rng.randrange(99999)} on day {rng.randrange(365)}.\n"
    for i in range(6000 if deep else 2200)
]
ids = tok("".join(lines))[: 99500 if deep else 32000]
keys = ["482159", "356823", "792364", "945816"]
positions = [12600, 38100, 66300, 89000] if deep else [5000, 13500, 20700, 26100]
for i, at in enumerate(positions):
    ids[at:at] = tok(
        f"\nPriority shipment {chr(65 + i)} has tracking number {keys[i]}.\n"
    )
ids += tok(
    "\nList the four priority shipment tracking numbers in order A, B, C, D. Copy the six digits of each.\nPriority shipment A has tracking number"
)
prefix = post(
    "completion",
    prompt=ids[:-2048],
    cache_prompt=True,
    n_predict=1,
    temperature=0,
    seed=42,
)
print("prefix", prefix["timings"], mem(), "MiB used", flush=True)
x = post(
    "completion", prompt=ids, cache_prompt=True, n_predict=128, temperature=0, seed=42
)
print(x["timings"], x["content"], flush=True)
numbers = re.findall(r"\b\d{6}\b", x["content"])
print(
    "first four correct",
    numbers[:4] == keys,
    "unexpected",
    sorted(set(numbers) - set(keys)),
)
assert x["timings"]["prompt_n"] == 2048 and x["timings"]["cache_n"] == len(ids) - 2048
