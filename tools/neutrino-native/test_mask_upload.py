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
        new = bind("new_tensor_2d", p, p, C.c_int, C.c_int64, C.c_int64)
        row = new(ctx, 1, 100096, 1)
        bins = new(ctx, 26, 100096, 1)
        bind("set_name", p, p, C.c_char_p)(row, b"CUDA0#attn_inp_kq_mask#0")
        bind("set_name", p, p, C.c_char_p)(bins, b"CUDA0#attn_inp_rel_pos#0")
        multi = new(ctx, 1, 100096, 9)
        positions = new(ctx, 26, 100098, 2)
        bind("set_name", p, p, C.c_char_p)(multi, b"CUDA0#attn_inp_kq_mask#1")
        bind("set_name", p, p, C.c_char_p)(positions, b"CUDA0#attn_inp_rel_pos_compact#0")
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
            for target, dtype, word in [(row, np.uint16, 0), (bins, np.int32, 1024)]:
                for prefix in [0, 1, 43, 98079, 100095, 100096]:
                    src = np.arange(100096, dtype=dtype)
                    src[:prefix] = word
                    dst = np.empty_like(src)
                    if asynchronous:
                        enqueue(device, target, src.ctypes.data, 0, src.nbytes)
                        sync(device)
                    else:
                        put(target, src.ctypes.data, 0, src.nbytes)
                    get(target, dst.ctypes.data, 0, dst.nbytes)
                    if not np.array_equal(src, dst):
                        raise RuntimeError(f"Incorrect attention row for {prefix=} and {dtype=}")
            for target, width, n, dtype in [(multi, 100096, 9, np.uint16), (positions, 100098, 2, np.int32)]:
                for cut in (0, 100, width - 11, width):
                    src = np.arange(n * width, dtype=dtype).reshape(n, width)
                    for i, line in enumerate(src):
                        if target == multi:
                            line[:max(0, cut-i)] = i
                        elif cut < width:
                            line[cut:] = -1
                            line[-1] = 1234567
                    dst = np.empty_like(src)
                    if asynchronous:
                        enqueue(device, target, src.ctypes.data, 0, src.nbytes)
                        sync(device)
                    else:
                        put(target, src.ctypes.data, 0, src.nbytes)
                    get(target, dst.ctypes.data, 0, dst.nbytes)
                    if not np.array_equal(src, dst):
                        raise RuntimeError(f"Incorrect attention batch for {cut=} and {dtype=}")
        # The batched path consumes the input bytes at dispatch, even if the
        # CPU immediately reuses the buffer. A rejected packet must do nothing.
        dev = bind("backend_get_device", p, p)(device)
        reg = bind("backend_dev_backend_reg", p, p)(dev)
        fn = bind("backend_reg_get_proc_address", p, p, C.c_char_p)(reg, b"ggml_backend_upload_input_batch")
        cc = bind("backend_reg_get_proc_address", p, p, C.c_char_p)(reg, b"ggml_backend_cuda_device_get_cc")
        if fn and cc and C.CFUNCTYPE(C.c_int, p)(cc)(dev) == 860:
            upload = C.CFUNCTYPE(C.c_bool, p, C.c_int, C.POINTER(p), C.POINTER(p))(fn)
            host = bind("init", p, InitParams)(InitParams(2 << 20, None, False))
            if not host:
                raise RuntimeError("Cannot allocate host inputs")
            try:
                cpu = (p * 2)(new(host, 1, 100096, 1), new(host, 26, 100096, 1))
                gpu = (p * 2)(row, bins)
                arrays = []
                for t, name, dtype in zip(cpu, (b"attn_inp_kq_mask", b"attn_inp_rel_pos"), (C.c_uint16, C.c_uint32)):
                    bind("set_name", p, p, C.c_char_p)(t, name)
                    ptr = bind("get_data", p, p)(t)
                    arrays.append(np.ctypeslib.as_array((dtype * 100096).from_address(ptr)))
                outputs = [np.empty_like(x) for x in arrays]
                for cut in (1, 3, 32, 513, 8191, 99999, 100096):
                    mask, rel = arrays
                    mask.fill(0xfc00)
                    mask[:cut] = 0
                    mask[cut-1] = 0x8000
                    rel.fill(1024)
                    begin = max(0, cut-1024)
                    rel[begin:cut] = np.arange(cut-begin, dtype=np.uint32)[::-1]
                    rel[cut//2] = 0xffffffff
                    expected = [x.copy() for x in arrays]
                    if not upload(device, 2, gpu, cpu):
                        raise RuntimeError(f"Expected a compressed upload at {cut=}")
                    for x in arrays:
                        x.fill(7)
                    sync(device)
                    for target, dst, ref in zip(gpu, outputs, expected):
                        get(target, dst.ctypes.data, 0, dst.nbytes)
                        np.testing.assert_array_equal(dst, ref)
                arrays[1][:] = np.random.default_rng(108).integers(0, 2**32, 100096, dtype=np.uint32)
                if upload(device, 2, gpu, cpu):
                    raise RuntimeError("Incompressible input should use ordinary copies")
                sync(device)
                for target, dst, ref in zip(gpu, outputs, expected):
                    get(target, dst.ctypes.data, 0, dst.nbytes)
                    np.testing.assert_array_equal(dst, ref)
                print("Matched seven input batches and one no-write fallback")
            finally:
                bind("free", None, p)(host)
        print("Matched 18 matrix, 24 single-row and 16 multi-row uploads")
    finally:
        if buffer:
            bind("backend_buffer_free", None, p)(buffer)
        if ctx:
            bind("free", None, p)(ctx)
        bind("backend_free", None, p)(device)


if __name__ == "__main__":
    main()
