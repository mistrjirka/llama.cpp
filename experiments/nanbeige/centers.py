"""Build fixed post-RoPE key offsets from the 4096-token Nanbeige FP16 probe."""

import numpy as np

from kv_sample import H, samples


# The empirical mean is useful at calibration lengths. For longer contexts
# average the rotating component over the expected range of positions.
def write(name, keys):
    rotated = np.asarray(keys, dtype="f") @ H
    assert rotated.shape == (352, 128)
    assert np.isfinite(rotated).all()
    rotated.astype("<f4").tofile(name + ".bin")


def main():
    write("short", [x.mean(0) for x in samples("K")])
    before = np.array([x.mean(0) for x in samples("preK")])
    z = before[:, ::2] + 1j * before[:, 1::2]
    omega = 120000000.0 ** (-np.arange(64) / 64.0)
    n = 110080
    rot = np.expm1(1j * n * omega) / (n * np.expm1(1j * omega))
    keys = z * rot
    write("long", np.stack([keys.real, keys.imag], axis=2).reshape(352, 128))
    before[:, :88] = 0
    write("slow", before)


if __name__ == "__main__":
    main()
