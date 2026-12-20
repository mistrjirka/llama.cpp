import struct
from pathlib import Path

import numpy as np

f = Path("svd/keys.bin").read_bytes()
sig = struct.pack("<iQ", 1, 2048)
start = f.index(struct.pack("<II", 0, 44) + sig) + 8
n = (f.index(sig, start + len(sig)) - start - 12) // 2048
print(len(f), start, n, flush=True)
assert 3900 <= n <= 4200


def read(i):
    off = start + i * (12 + n * 2048)
    assert f[off : off + 12] == sig, off
    return (
        np.frombuffer(f, "<f2", count=n * 1024, offset=off + 12)
        .reshape(n, 8, 128)
        .astype("f")
    )


for kind, offset in [("K", 0), ("V", 44)]:
    results = []
    for layer in range(22):
        a, b = read(offset + layer), read(offset + 22 + layer)
        for h in range(8):
            x = a[:, h]
            y = b[:, h]
            # Fit to first half only, score reconstruction on withheld tokens.
            mid = len(x) // 2
            tr = x[:mid]
            te = x[mid:]
            mu = tr.mean(0)
            z = tr - mu
            vals, U = np.linalg.eigh(z.T @ z)
            r = te - mu
            e = ((r @ U) ** 2).sum(0)
            frac = e.cumsum() / e.sum()
            both = np.concatenate([x, y], axis=-1)
            ctr = both[:mid].mean(0)
            train = both[:mid] - ctr
            _, U = np.linalg.eigh(train.T @ train)
            test = both[mid:] - ctr
            err = (test @ U[:, :128]) ** 2
            results.append(
                [
                    frac[31],
                    frac[63],
                    err.sum() / (test**2).sum(),
                    np.linalg.norm(y[mid:] - te) / np.linalg.norm(y[mid:]),
                ]
            )
    print(
        kind,
        "dropped variance 96/64, joint 128 of 256, loop delta L2 ratio",
        np.percentile(results, [10, 50, 90], axis=0),
        flush=True,
    )
