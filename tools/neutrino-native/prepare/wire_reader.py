"""Independent reader for original Neutrino-2 FERMV510 model *data*.

The file contains a self-describing zlib-compressed JSON directory and SHA256
for each payload. This reader is written from those data descriptors, not
from the proprietary program. Original bytes are never requantized.
"""

import hashlib
import json
import mmap
import pathlib
import struct
import zlib

import numpy as np
import torch


class WireFile:
    def __init__(self, path, verify=True):
        self.path = pathlib.Path(path)
        self.f = self.path.open("rb")
        self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
        h = self.mm[:44]
        if h[:8] != b"FERMV510":
            raise ValueError("Not a FERMV510 checkpoint")
        n = struct.unpack_from("<I", h, 8)[0]
        if not (0 < n < 2**20):
            raise ValueError("Invalid directory size")
        z = self.mm[44 : 44 + n]
        if hashlib.sha256(z).digest() != h[12:44]:
            raise ValueError("Directory checksum mismatch")
        dec = zlib.decompressobj()
        raw = dec.decompress(z, 16 * 1024 * 1024)
        if not dec.eof or dec.unconsumed_tail:
            raise ValueError("Invalid compressed directory")
        self.meta = json.loads(raw)
        if self.meta["format"] != "fermion_v51_wire_v1" or self.meta[
            "total_bytes"
        ] != len(self.mm):
            raise ValueError("Invalid model format/size")
        offset = self.meta["header_bytes"]
        if not (44 + n <= offset <= len(self.mm)):
            raise ValueError("Invalid payload offset")
        self.groups = {}
        for desc, nbytes, digest in self.meta["entries"]:
            group, name, kind, *spec = desc
            if name in self.groups.setdefault(group, {}):
                raise ValueError("Duplicate tensor")
            if nbytes < 0 or offset + nbytes > len(self.mm):
                raise ValueError("Invalid payload size")
            if (
                nbytes
                and verify
                and hashlib.sha256(
                    memoryview(self.mm)[offset : offset + nbytes]
                ).hexdigest()
                != digest
            ):
                raise ValueError(f"Payload checksum mismatch {group}/{name}")
            self.groups[group][name] = (kind, spec, offset, nbytes)
            offset += nbytes
        if offset != len(self.mm):
            raise ValueError("Unaccounted model bytes")

    def entry(self, group, name):
        return self.groups[group][name]

    def get(self, g, k):
        typ, spec, off, n = self.entry(g, k)
        if typ == "const":
            return spec[1]
        if typ == "array":
            dt, shape = spec
            dtype = np.dtype(dt)
            if int(np.prod(shape, dtype=np.int64)) * dtype.itemsize != n:
                raise ValueError("Array extent mismatch")
            return np.frombuffer(
                self.mm, dtype=dtype, count=n // dtype.itemsize, offset=off
            ).reshape(shape)
        return self.mm[off : off + n]

    def side(self, name):
        typ, spec, off, n = self.entry("side", name)
        assert typ == "side_v51"
        s = spec[0]
        mode = s["mode"]
        shape = s["shape"]
        if mode == "native":
            dt = s["dtype"]
            if dt == "torch.bfloat16":
                return (
                    torch.from_numpy(
                        np.frombuffer(
                            self.mm, dtype="<u2", count=n // 2, offset=off
                        ).copy()
                    )
                    .view(torch.bfloat16)
                    .reshape(shape)
                )
            if dt == "torch.float32":
                return torch.from_numpy(
                    np.frombuffer(self.mm, dtype="<f4", count=n // 4, offset=off).copy()
                ).reshape(shape)
            raise ValueError(f"Unknown native dtype {dt}")
        if mode == "q8_g64":
            qlen = s["q_len"]
            g = s["gsize"]
            assert g == 64 and qlen == int(np.prod(shape))
            q = (
                np.frombuffer(self.mm, dtype="u1", count=qlen, offset=off)
                .reshape(-1, g)
                .astype(np.float32)
                - 127
            )
            sc = np.frombuffer(
                self.mm,
                dtype="<f2",
                count=int(np.prod(s["sc_shape"])),
                offset=off + qlen,
            ).astype(np.float32)
            assert n == qlen + sc.size * 2 and len(sc) == len(q)
            values = torch.from_numpy((q * sc[:, None]).reshape(shape))
            return values.to(
                torch.bfloat16 if s["orig_dtype"] == "torch.bfloat16" else torch.float32
            )
        raise ValueError(f"Unknown side mode {mode}")
