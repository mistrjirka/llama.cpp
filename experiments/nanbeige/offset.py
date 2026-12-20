import numpy as np

from kv_sample import H, co, samples, si


def errors(x):
    tr = x[:2048]
    y = x[2048:]
    denom = (y * y).sum()

    def q4(r):
        r = r.reshape(-1, 32)
        scale = r[np.arange(len(r)), np.abs(r).argmax(1)] / (-8)
        scale[scale == 0] = 1
        q = np.clip(np.floor(r / scale[:, None] + 8.5), 0, 15) - 8
        return ((q * scale[:, None] - r) ** 2).sum() / denom

    def rotate(t):
        out = np.empty_like(t)
        r = t[:, ::2]
        i = t[:, 1::2]
        out[:, ::2] = co[2048:] * r - si[2048:] * i
        out[:, 1::2] = co[2048:] * i + si[2048:] * r
        return out

    return [q4(rotate(y) @ H)] + [
        q4(rotate(y - tr[:p].mean(0)) @ H) for p in (128, 512, 2048)
    ]


for name in ["preK"]:
    out = [errors(x) for x in samples(name)]
    print(
        name,
        "post-RoPE Q4 and pre-centered by first 128,512,2048 then RoPE+Q4",
        np.percentile(out, [10, 50, 90], axis=0),
        flush=True,
    )
