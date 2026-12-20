import struct
from pathlib import Path

import numpy as np

f = Path("svd/keys.bin").read_bytes()
sig = struct.pack("<iQ", 1, 2048)
start = f.index(struct.pack("<II", 0, 44) + sig) + 8
n = 4096
angles = np.arange(n)[:, None] * 120000000.0 ** (-np.arange(64) / 64.0)
co = np.cos(angles).astype("f")
si = np.sin(angles).astype("f")
H = np.ones((1, 1), "f")
for _ in range(7):
    H = np.block([[H, H], [H, -H]])
H /= np.sqrt(128)


def samples(name):
    """Yield per-head rows. Nanbeige uses adjacent pairs and RoPE base 120000000."""
    for layer in range(44):
        off = start + (layer + 44 * (name == "V")) * (12 + n * 2048)
        assert f[off : off + 12] == sig
        a = (
            np.frombuffer(f, "<f2", count=n * 1024, offset=off + 12)
            .reshape(n, 8, 128)
            .astype("f")
        )
        for h in range(8):
            x = a[:, h].copy()
            if name == "preK":
                r = x[:, ::2].copy()
                i = x[:, 1::2].copy()
                x[:, ::2] = co * r + si * i
                x[:, 1::2] = co * i - si * r
            yield x
