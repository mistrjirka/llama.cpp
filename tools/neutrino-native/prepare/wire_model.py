"""Independent original checkpoint data loader, with no Fermion imports.
Reads the exact model file plus a tiny one-time export of numeric coefficients.
The original compressed weights are not replaced, requantized, or expanded on disk.
"""

import hashlib
import json
import pathlib
from types import SimpleNamespace

import numpy as np
import torch
from native_wire_decode import NativeWireDecoder
from wire_reader import WireFile


def unpack_lsb(raw, n, bits):
    assert bits == 2 and len(raw) * 4 == n
    return ((raw[:, None] >> np.arange(0, 8, 2, dtype=np.uint8)) & 3).reshape(-1)


class ModelCoefficients:
    def __init__(self, data):
        data = pathlib.Path(data)
        self.meta = json.loads((data / "model-coefficients.json").read_text())
        assert self.meta["format"] == "neutrino2-model-coefficients-v1"
        p = data / "model-coefficients.npz"
        if hashlib.sha256(p.read_bytes()).hexdigest() != self.meta["npz_sha256"]:
            raise ValueError("Coefficient checksum mismatch")
        with np.load(p, allow_pickle=False) as a:
            self.arrays = {k: a[k] for k in a.files}
        self.cfg = SimpleNamespace(**self.meta["config"])


ATTN_NAMES = {
    "q_proj.linear": "q_proj",
    "k_proj.linear": "k_proj",
    "v_proj.linear": "v_proj",
    "o_proj.linear": "o_proj",
    "o_proj.gate_proj": "o_gate",
    "relative_position_bias.linear": "rpb_proj",
}


def decode_attention(f, c, li, key, decoder):
    group = f"L{li}.self_attn.{key}"
    R, C = f.get(group, "shape")
    bits = f.get(group, "bits")
    raw = f.get(group, "q")
    sc = f.get(group, "sc")
    gs = f.get(group, "gsize")
    assert bits in (3, 4, 5) and C % gs == 0 and sc.shape == (R, C // gs)
    A = f.get(group, "eora_A") if "eora_A" in f.groups[group] else None
    B = f.get(group, "eora_B") if A is not None else None
    return decoder.decode_nf(raw, sc, R, C, bits, gs, li, "self_attn." + key, A, B)


def decode_vocab(f, c, name, decoder, chunk_rows=512):
    typ, spec, off, n = f.entry(name, "vocab_v51")
    assert typ == "vocab"
    m = spec[0]
    C = m["C"]
    nv = m["NV"]
    vb = m["vb_start"]
    n4 = m["n_q4"]
    n3 = m["n_q3"]
    nt = m["n_tail"]
    rate = m["tail_r"]
    g4 = m["q4_g"]
    g3 = m["q3_g"]
    extra = nv - vb
    assert vb % 4 == 0 and n4 + n3 + nt == vb and C % 576 == 0
    sizeflags = vb // 4
    flags = unpack_lsb(
        np.frombuffer(f.mm, dtype="u1", count=sizeflags, offset=off), vb, 2
    )
    tiers = [np.flatnonzero(flags == k) for k in range(3)]
    assert [len(x) for x in tiers] == [n4, n3, nt]
    q4_len = n4 * C // 2
    s4_len = n4 * (C // g4) * 2
    q3_len = n3 * C * 3 // 8
    s3_len = n3 * (C // g3) * 2
    tlen = nt * C * rate // 32
    alen = nt * 2
    o = off + sizeflags
    q4 = o
    s4 = q4 + q4_len
    q3 = s4 + s4_len
    s3 = q3 + q3_len
    tp = s3 + s3_len
    alp = tp + tlen
    special = alp + alen
    assert special + extra * C * 2 == off + n
    out = torch.empty((nv, C), dtype=torch.bfloat16)
    for bits, ids, qo, so, gs in [(4, tiers[0], q4, s4, g4), (3, tiers[1], q3, s3, g3)]:
        for i in range(0, len(ids), chunk_rows):
            k = min(chunk_rows, len(ids) - i)
            qbytes = C * bits // 8
            raw = np.frombuffer(
                f.mm, dtype="u1", count=k * qbytes, offset=qo + i * qbytes
            )
            sc = np.frombuffer(
                f.mm, dtype="<f2", count=k * (C // gs), offset=so + i * (C // gs) * 2
            ).reshape(k, -1)
            v = decoder.decode_nf(raw, sc, k, C, bits, gs, 0, name)
            out[torch.from_numpy(ids[i : i + k])] = v
    for i in range(0, nt, chunk_rows):
        k = min(chunk_rows, nt - i)
        a = np.frombuffer(f.mm, dtype="<f2", count=k, offset=alp + 2 * i)
        bytes_per_row = C * rate // 32
        raw = np.frombuffer(
            f.mm, dtype="u1", count=k * bytes_per_row, offset=tp + i * bytes_per_row
        ).reshape(-1, 144 * rate // 8)
        v = decoder.decode_tail(raw, a, k, C, rate, name)
        out[torch.from_numpy(tiers[2][i : i + k])] = v
    last = (
        torch.from_numpy(
            np.frombuffer(f.mm, dtype="<u2", count=extra * C, offset=special).copy()
        )
        .view(torch.bfloat16)
        .reshape(extra, C)
    )
    out[vb:] = last
    return out


def load_wire_model(data):
    f = WireFile(data / "neutrino-2-server.weights", verify=True)
    c = ModelCoefficients(data)
    decoder = NativeWireDecoder(data, c)
    w = {"side": {name: f.side(name) for name in f.groups["side"]}, "attn": []}
    for li in range(c.cfg.num_hidden_layers):
        w["attn"].append(
            {
                short: decode_attention(f, c, li, key, decoder)
                for key, short in ATTN_NAMES.items()
            }
        )
    for name in ("embed", "head"):
        w[name + "_w"] = decode_vocab(f, c, name, decoder)
    f.mm.close()
    f.f.close()
    return w
