"""ctypes adapter for deterministic independent C++ file-data numeric decoder."""

import ctypes as C
import pathlib

import numpy as np
import torch


class NativeWireDecoder:
    def __init__(self, data, coeff):
        self.c = coeff
        self.lib = C.CDLL(str(pathlib.Path(data) / "libwire_decode.so"))
        self.nf = self.lib.wire_decode_nf
        self.nf.argtypes = (
            [C.c_void_p] * 3 + [C.c_int] * 5 + [C.c_void_p] * 4 + [C.c_int, C.c_void_p]
        )
        self.nf.restype = C.c_int
        self.tail = self.lib.wire_decode_vocab_tail
        self.tail.argtypes = [C.c_void_p] * 3 + [C.c_int] * 4 + [C.c_void_p] * 3
        self.tail.restype = C.c_int

    def rot(self, li, name):
        key = f"{li}:{name}"
        desc = self.c.meta["rotations"][key]
        if desc is None:
            return 0, None, None
        return (
            desc["h"],
            np.ascontiguousarray(self.c.arrays[key + ":sign"], dtype=np.int8),
            np.ascontiguousarray(self.c.arrays[key + ":q"], dtype=np.float32),
        )

    @staticmethod
    def ptr(x):
        return None if x is None else x.ctypes.data

    def decode_nf(
        self, raw, scales, rows, cols, bits, gs, li, name, eoraA=None, eoraB=None
    ):
        raw = np.ascontiguousarray(raw, dtype=np.uint8)
        scales = np.ascontiguousarray(scales, dtype="<f2")
        levels = np.ascontiguousarray(self.c.arrays[f"nf{bits}"], dtype=np.float32)
        assert scales.size == rows * cols // gs and raw.size == rows * cols * bits // 8
        h, sign, q = self.rot(li, name)
        if eoraA is not None:
            eoraA = np.ascontiguousarray(eoraA, dtype="<f2")
            eoraB = np.ascontiguousarray(eoraB, dtype="<f2")
            rank = eoraA.shape[1]
            assert eoraA.shape == (rows, rank) and eoraB.shape == (rank, cols)
        else:
            rank = 0
        out = np.empty((rows, cols), dtype="<u2")
        rc = self.nf(
            self.ptr(raw),
            self.ptr(scales),
            self.ptr(levels),
            rows,
            cols,
            bits,
            gs,
            h,
            self.ptr(sign),
            self.ptr(q),
            self.ptr(eoraA),
            self.ptr(eoraB),
            rank,
            self.ptr(out),
        )
        assert rc == 0, rc
        return torch.from_numpy(out).view(torch.bfloat16)

    def decode_tail(self, raw, alpha, rows, cols, rate, name):
        raw = np.ascontiguousarray(raw, dtype=np.uint8)
        alpha = np.ascontiguousarray(alpha, dtype="<f2")
        cb = np.ascontiguousarray(self.c.arrays["vocab_cb"], dtype=np.float32)
        assert alpha.size == rows and raw.size == rows * cols * rate // 32
        h, sign, q = self.rot(0, name)
        out = np.empty((rows, cols), dtype="<u2")
        rc = self.tail(
            self.ptr(raw),
            self.ptr(alpha),
            self.ptr(cb),
            rows,
            cols,
            rate,
            h,
            self.ptr(sign),
            self.ptr(q),
            self.ptr(out),
        )
        assert rc == 0, rc
        return torch.from_numpy(out).view(torch.bfloat16)
