from probe_common import post, tok

x = post(
    "completion",
    prompt=tok(open("quality.txt").read())[:4096],
    n_predict=1,
    cache_prompt=True,
)
print(x["timings"])
print(post("slots/0?action=save", filename="keys.bin"))
