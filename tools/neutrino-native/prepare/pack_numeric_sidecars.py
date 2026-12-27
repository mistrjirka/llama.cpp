"""Pack exact original-format numeric coefficient and rounding data for C++.
No proprietary executable code included; the original weight file is unchanged.
"""

import hashlib
import json
import pathlib
import struct
import zlib

import numpy as np

D = pathlib.Path.cwd()
meta = json.loads((D / "model-coefficients.json").read_text())
ref = json.loads((D / "model-rounding-reference.json").read_text())
payload = []
entries = {}
offset = 0
for library, src, manifest in [
    ("coeff", "model-coefficients.npz", meta),
    ("patch", "model-rounding-reference.npz", ref),
]:
    p = D / src
    assert hashlib.sha256(p.read_bytes()).hexdigest() == manifest["npz_sha256"]
    with np.load(p, allow_pickle=False) as a:
        for name in sorted(a.files):
            x = np.ascontiguousarray(a[name])
            assert x.dtype.kind in "fiu"
            raw = x.tobytes(order="C")
            z = zlib.compress(raw, 6)
            entries[library + ":" + name] = {
                "dtype": x.dtype.str,
                "shape": list(x.shape),
                "offset": offset,
                "raw_bytes": len(raw),
                "compressed_bytes": len(z),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }
            payload.append(z)
            offset += len(z)
header = json.dumps(
    {
        "format": "neutrino2-native-numeric-data-v1",
        "coefficients": meta,
        "reference": ref,
        "entries": entries,
    },
    separators=(",", ":"),
    sort_keys=False,
).encode()
p = D / "native-numeric-data.pack"
with p.open("wb") as file:
    file.write(b"N2DATA01")
    file.write(struct.pack("<Q", len(header)))
    file.write(hashlib.sha256(header).digest())
    file.write(header)
    for z in payload:
        file.write(z)
print(
    p,
    p.stat().st_size,
    "bytes",
    len(entries),
    "arrays",
    hashlib.sha256(p.read_bytes()).hexdigest(),
)
