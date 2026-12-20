import sys

from probe_common import mem, post, tok

text = "".join(
    f"Record {i}: Station {i % 197} observed {i * 73 % 599} units of rainfall during the morning shift.\n"
    for i in range(650)
)
data = tok(text)


def prompt(n):
    a = tok("Read this weather log. Remember the special station code.\n")
    b = tok("\nIMPORTANT: The special station code is MARBLE-7329.\n")
    c = tok(
        "\nQuestion: What is the special station code? Copy the code exactly.\nAnswer: The special station code is"
    )
    return a + data[:500] + b + (data * 12)[: n - len(a + b + c) - 500] + c


for n in map(int, sys.argv[1:]):
    print("starting", n, mem(), flush=True)
    x = post(
        "completion",
        prompt=prompt(n),
        temperature=0,
        n_predict=128,
        ignore_eos=True,
        cache_prompt=True,
        seed=42,
    )
    print(n, mem(), x["timings"], repr(x["content"][:95]), flush=True)
