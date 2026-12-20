"""Compare cross-loop residuals at equal payload on a Nanbeige FP16 slot.

Calibration uses positions 0..2047. The second loop sees the reconstructed
first loop, never an unavailable unquantized reference. Q3 here is a uniform
three-bit simulation using the same 32-scalar blocks as Q4, not Turbo3.
"""

import numpy as np
from kv_sample import H, samples


def quantize(x, bits):
    # Simulate the signed-scale Q4_0 layout, including half precision scales.
    limit = 2 ** (bits - 1)
    r = (x @ H).reshape(-1, 32)
    scale = r[np.arange(len(r)), abs(r).argmax(axis=1)] / -limit
    scale[scale == 0] = 1
    codes = np.clip(np.floor(r / scale[:, None] + 0.5), -limit, limit - 1)
    return (codes * scale.astype("f2").astype("f")[:, None]).reshape(x.shape) @ H.T


def pair_error(a, b):
    # Centering, when used, is estimated on calibration rows only.
    a0, b0 = a[:2048], b[:2048]
    a, b = a[2048:], b[2048:]
    scale = (b * b).sum()
    anchor = quantize(a, 4)
    independent = quantize(b, 4)
    results = [((a - anchor) ** 2).sum() / (a * a).sum()]
    for bits in (4, 3):
        direct = independent if bits == 4 else quantize(b, bits)
        delta = anchor + quantize(b - anchor, bits)
        mu = b0.mean(0)
        centered = mu + quantize(b - mu, bits)
        # One scalar and a vector per head to remove systematic loop differences.
        z = a0 - a0.mean(0)
        slope = (z * (b0 - mu)).sum() / max((z * z).sum(), 1.0e-12)
        pred = mu + slope * (anchor - a0.mean(0))
        fit = pred + quantize(b - pred, bits)
        results.extend(
            [((b - rec) ** 2).sum() / scale for rec in (direct, delta, centered, fit)]
        )
    return results


def positioned(a, b, split):
    # Fit before RoPE, but keep both stored keys in the standard post-RoPE basis.
    from kv_sample import co, si

    def mean_before(x):
        r, i = x[:split, ::2], x[:split, 1::2]
        c, s = co[:split], si[:split]
        return np.stack(
            ((r * c + i * s).mean(0), (i * c - r * s).mean(0)), axis=1
        ).ravel()

    x, y = mean_before(a), mean_before(b)
    aa, bb = a[:split], b[:split]
    slope = ((aa * bb).sum() / len(aa) - x @ y) / max(
        (aa * aa).sum() / len(aa) - x @ x, 1.0e-12
    )
    bias = y - slope * x
    c, s = co[split : len(b)], si[split : len(b)]
    offset = np.empty_like(b[split:])
    offset[:, ::2] = c * bias[::2] - s * bias[1::2]
    offset[:, 1::2] = s * bias[::2] + c * bias[1::2]
    pred = slope * quantize(a[split:], 4) + offset
    b = b[split:]
    return [
        ((b - restored) ** 2).sum() / (b * b).sum()
        for restored in (
            quantize(b, 4),
            pred + quantize(b - pred, 4),
            pred + quantize(b - pred, 3),
        )
    ]


def measure_positioned():
    a, b = samples("K"), samples("K")
    for _ in range(176):
        next(b)
    errors, calibrate = [], []
    for key in b:
        anchor = next(a)
        calibrate.append(positioned(anchor[:2048], key[:2048], 1024))
        errors.append(positioned(anchor, key, 2048))
    errors, calibrate = np.array(errors), np.array(calibrate)
    assert len(errors) == 176
    print("post-RoPE keys with position-dependent offset | direct4 fitted4 fitted3")
    print("median %", np.round(100 * np.median(errors, axis=0), 4))
    print("p90 %", np.round(100 * np.quantile(errors, 0.9, axis=0), 4))
    print("fitted3 beats direct4", sum(errors[:, 2] < errors[:, 0]), flush=True)

    # Allow Q3 only where it was at least 10% better on the calibration split.
    choose3 = calibrate[:, 2] < 0.9 * calibrate[:, 0]
    adaptive = np.where(choose3, errors[:, 2], errors[:, 1])
    print("heads at 3 bits", sum(choose3), "of", len(choose3))
    print("adaptive median/p90 %", np.round(100 * np.quantile(adaptive, [0.5, 0.9]), 4))
    print("adaptive beats direct4", sum(adaptive < errors[:, 0]))
    print("estimated main KV saving %", round(100 * choose3.mean() / (4 * 4.5), 3))


def main():
    measure_positioned()
    print("relative squared error %, median across 176 pairs")
    print("anchor4 | direct4 delta4 center4 fitted4 | direct3 delta3 center3 fitted3")
    for kind in ("K", "preK", "V"):
        first = samples(kind)
        second = samples(kind)
        for _ in range(22 * 8):
            next(second)
        results = np.array([pair_error(next(first), b) for b in second])
        assert len(results) == 176
        print(
            kind,
            np.round(100 * np.median(results, axis=0), 4),
            "delta4 wins",
            sum(results[:, 2] < results[:, 1]),
            flush=True,
        )


if __name__ == "__main__":
    main()
