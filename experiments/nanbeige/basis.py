import numpy as np

from kv_sample import H, samples


def errors(x):
    tr = x[:2048]
    y = x[2048:]
    mu = tr.mean(0)
    w = tr - mu
    _, u = np.linalg.eigh(w.T @ w)
    z = y - mu
    err = ((z @ u) ** 2).sum(0).cumsum()
    denom = (y * y).sum()
    r = (y @ H).reshape(-1, 32)
    scale = r[np.arange(len(r)), np.abs(r).argmax(1)] / (-8)
    scale[scale == 0] = 1
    q = np.clip(np.floor(r / scale[:, None] + 8.5), 0, 15) - 8
    return [
        err[31] / denom,
        err[63] / denom,
        ((q * scale[:, None] - r) ** 2).sum() / denom,
    ]


for name in ["K", "preK", "V"]:
    out = [errors(x) for x in samples(name)]
    print(
        name,
        "relative MSE rank96, rank64, rotated Q4 simulation",
        np.percentile(out, [10, 50, 90], axis=0),
        flush=True,
    )
