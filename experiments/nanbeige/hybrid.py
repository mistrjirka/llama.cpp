import numpy as np

from kv_sample import H, samples


def errors(x):
    tr = x[:2048]
    y = x[2048:]
    mu = tr.mean(0)
    w = tr - mu
    _, u = np.linalg.eigh(w.T @ w)
    z = y - mu
    denom = (y * y).sum()

    def q4(r):
        r = r.reshape(-1, 32)
        scale = r[np.arange(len(r)), np.abs(r).argmax(1)] / (-8)
        scale[scale == 0] = 1
        q = np.clip(np.floor(r / scale[:, None] + 8.5), 0, 15) - 8
        return ((q * scale[:, None] - r) ** 2).sum() / denom

    def hybrid(rank):
        coords = z @ u[:, -rank:]
        rot = H[:32, :32] * 2
        return ((z @ u[:, : 128 - rank]) ** 2).sum() / denom + q4(
            coords.reshape(-1, 32) @ rot
        )

    return [q4(y @ H), q4(z @ H), hybrid(96), hybrid(64)]


for name in ["preK", "V"]:
    out = [errors(x) for x in samples(name)]
    print(
        name,
        "relative MSE Q4, centered Q4, centered rank96 Q4, centered rank64 Q4",
        np.percentile(out, [10, 50, 90], axis=0),
        flush=True,
    )
