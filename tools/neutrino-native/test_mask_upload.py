"""Round-trip binary attention masks and nonbinary fallbacks on CUDA."""
import argparse
import ctypes as C
import os
from pathlib import Path

import numpy as np


class InitParams(C.Structure):
    _fields_ = [("mem_size", C.c_size_t), ("mem_buffer", C.c_void_p), ("no_alloc", C.c_bool)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bin", type=Path, help="directory containing shared ggml CUDA libraries")
    args = parser.parse_args()
    os.environ["GGML_CUDA_PACK_KQ_MASK"] = "1"
    base = C.CDLL(str((args.bin / "libggml-base.so").resolve()))
    cuda = C.CDLL(str((args.bin / "libggml-cuda.so").resolve()))

    def bind(name, result, *params):
        fn = getattr(cuda if name == "backend_cuda_init" else base, "ggml_" + name)
        fn.restype = result
        fn.argtypes = params
        return fn

    p, z = C.c_void_p, C.c_size_t
    put = bind("backend_tensor_set", None, p, p, z, z)
    enqueue = bind("backend_tensor_set_async", None, p, p, p, z, z)
    sync = bind("backend_synchronize", None, p)
    get = bind("backend_tensor_get", None, p, p, z, z)
    device = bind("backend_cuda_init", p, C.c_int)(0)
    if not device:
        raise RuntimeError("Cannot initialize CUDA device 0")
    ctx = buffer = None
    try:
        ctx = bind("init", p, InitParams)(InitParams(1 << 20, None, True))
        if not ctx:
            raise RuntimeError("Cannot initialize ggml")
        tensor = bind("new_tensor_2d", p, p, C.c_int, C.c_int64, C.c_int64)(ctx, 1, 4096, 1024)
        bind("set_name", p, p, C.c_char_p)(tensor, b"CUDA0#attn_inp_kq_mask#0")
        buffer = bind("backend_alloc_ctx_tensors", p, p, p)(ctx, device)
        if not buffer:
            raise RuntimeError("Cannot allocate mask")
        binary = np.random.default_rng(4137).integers(0, 2, 4096 * 1024, dtype=np.uint16) * 0xfc00
        out = np.empty_like(binary)
        for asynchronous in (True, False):
            for case in range(9):
                src = binary.copy()
                if case in (1, 2):
                    src.fill(0xfc00 if case == 1 else 0)
                elif 3 <= case <= 6:
                    # Negative zero, one, a NaN payload and positive infinity.
                    src[-1] = (0x8000, 0x3c00, 0x7e35, 0x7c00)[case - 3]
                start = 32 if case == 7 else 0
                end = src.nbytes - (2 if case == 8 else 0)
                params = (tensor, src.ctypes.data + start, start, end - start)
                if asynchronous:
                    enqueue(device, *params)
                    sync(device)
                else:
                    put(*params)
                get(tensor, out.ctypes.data + start, start, end - start)
                if not np.array_equal(src[start//2:end//2], out[start//2:end//2]):
                    raise RuntimeError(f"Upload mismatch for {case=}, {asynchronous=}")
        print("Matched 18 binary mask and fallback uploads")
    finally:
        if buffer:
            bind("backend_buffer_free", None, p)(buffer)
        if ctx:
            bind("free", None, p)(ctx)
        bind("backend_free", None, p)(device)


if __name__ == "__main__":
    main()
