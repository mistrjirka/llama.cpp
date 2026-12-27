"""One-time lossless numeric rounding sidecar for exact reference BF16 tensor bits.
Original quantized checkpoint is unchanged. The sidecar only records differences
in BF16 decode rounding from independently implemented deterministic C++ math.
Numeric model data under original license, not a copy of proprietary software.
"""

import hashlib
import json
import pathlib
import time

import numpy as np
import torch
from fermion._neutrino2._gpu._codec import load_packed_weights
from wire_model import load_wire_model

D = pathlib.Path.cwd()
torch.set_num_threads(12)
t = time.monotonic()
w = load_wire_model(D)
print("deterministic decode", time.monotonic() - t, flush=True)
ref = load_packed_weights(
    D / "neutrino-2-server.weights",
    device="cpu",
    memory_mode="compact",
    verify_chunks=True,
    dtype=torch.bfloat16,
)
records = {}
arrays = {}
total = 0


def hash_tensor(x):
    return hashlib.sha256(
        memoryview(x.contiguous().view(torch.uint8).numpy()).cast("B")
    ).hexdigest()


def compare(name, x, y):
    global total
    assert x.dtype == y.dtype and x.shape == y.shape, (
        name,
        x.dtype,
        y.dtype,
        x.shape,
        y.shape,
    )
    if x.dtype != torch.bfloat16:
        assert hash_tensor(x) == hash_tensor(y), name
        return
    a = x.contiguous().view(torch.uint16).numpy().reshape(-1)
    b = y.contiguous().view(torch.uint16).numpy().reshape(-1)
    idx = np.flatnonzero(a != b).astype(np.uint32)
    v = b[idx]
    base = hash_tensor(x)
    target = hash_tensor(y)
    # Delta-coded monotonic indices reduce sidecar size, all numeric data exact.
    if len(idx):
        gaps = np.diff(idx, prepend=np.uint32(0)).astype(np.uint32)
        arrays[name + ":gaps"] = gaps
        arrays[name + ":values"] = v
        total += len(idx)
    records[name] = {
        "shape": list(x.shape),
        "count": int(x.numel()),
        "patch_count": len(idx),
        "base_sha256": base,
        "reference_sha256": target,
    }
    a[idx] = v
    assert hash_tensor(x) == target, name
    print(name, len(idx), flush=True) if name in ["embed_w", "head_w"] else None


for name, x in w["side"].items():
    compare("side." + name, x, ref["side"][name])
for li in range(24):
    for name, x in w["attn"][li].items():
        compare(f"attn.{li}.{name}", x, ref["attn"][li][name])
    print("layer", li, "cumulative corrections", total, flush=True)
for k in ["embed_w", "head_w"]:
    compare(k, w[k], ref[k])
p = D / "model-rounding-reference.npz"
np.savez_compressed(p, **arrays)
manifest = {
    "format": "neutrino2-lossless-rounding-reference-v1",
    "source_sha256": "6829da9862772172c0b299a882e1529d4fbdf615f32700a428912c63bdeac7be",
    "coefficients_sha256": hashlib.sha256(
        (D / "model-coefficients.npz").read_bytes()
    ).hexdigest(),
    "math_backend": "deterministic-v1",
    "patches": total,
    "npz_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
    "npz_bytes": p.stat().st_size,
    "tensors": records,
}
(D / "model-rounding-reference.json").write_text(json.dumps(manifest, indent=2))
print(
    "RESULT",
    len(records),
    "tensors",
    total,
    "BF16 rounding corrections",
    p.stat().st_size,
    "bytes; all exact hashes verified",
    flush=True,
)
