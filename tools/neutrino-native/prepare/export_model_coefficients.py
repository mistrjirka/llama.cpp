"""One-time export of numeric model data, not proprietary code.

Uses published loader's exposed coefficient accessors to export rotation signs,
orthogonal matrices, and codebook data. Independent runtime only reads the NPZ
and original file. The arrays are derivatives of the original model and remain
subject to its license.
"""

import hashlib
import json
import pathlib

import numpy as np
from fermion._neutrino2._gpu._codec import (
    NF_CENTROIDS_NP,
    expand_hyb_l16_table,
    r3_signs,
    rot_ortho_q,
    rot_spec_for,
)
from fermion._neutrino2._gpu._model import Neutrino2Config
from wire_reader import WireFile

D = pathlib.Path.cwd()
f = WireFile(D / "neutrino-2-server.weights", verify=True)
cfg = Neutrino2Config()
attrs = [
    "hidden_size",
    "intermediate_size",
    "num_experts_per_tok",
    "num_hidden_layers",
    "route_scale",
    "d_rel",
    "head_dim",
    "local_layer_ids",
    "loop_end",
    "loop_gate_rank",
    "loop_start",
    "n_routed_experts",
    "num_attention_heads",
    "num_key_value_heads",
    "rel_extent",
    "vocab_size",
]
config = {k: getattr(cfg, k) for k in attrs}
config["local_layer_ids"] = sorted(config["local_layer_ids"])
meta = {
    "format": "neutrino2-model-coefficients-v1",
    "source_sha256": "6829da9862772172c0b299a882e1529d4fbdf615f32700a428912c63bdeac7be",
    "config": config,
    "rotations": {},
}
arrays = {}
for bits, values in NF_CENTROIDS_NP.items():
    arrays[f"nf{bits}"] = np.asarray(values, dtype=np.float32)
for label in ["exp", "vocab"]:
    arrays[label + "_cb"] = (
        expand_hyb_l16_table(f.get("lut", label + "_lut_i8").copy(), "cpu")
        .numpy()
        .astype(np.float32, copy=False)
    )


def record(li, name, C):
    key = f"{li}:{name}"
    s = rot_spec_for(li, name, C)
    if s is None:
        meta["rotations"][key] = None
        return
    h, seed = s
    assert C % h == 0
    sign = r3_signs(li, seed, C, "cpu").reshape(C).numpy()
    q = rot_ortho_q(li, seed, C // h, "cpu").numpy()
    assert set(np.unique(sign)).issubset({-1.0, 1.0})
    # Signs are exact ±1 so an int8 representation is lossless.
    arrays[key + ":sign"] = sign.astype(np.int8)
    arrays[key + ":q"] = q.astype(np.float32)
    meta["rotations"][key] = {"h": h, "seed": seed, "C": C}


names = [
    "q_proj.linear",
    "k_proj.linear",
    "v_proj.linear",
    "o_proj.linear",
    "o_proj.gate_proj",
    "relative_position_bias.linear",
]
for li in range(cfg.num_hidden_layers):
    for side, C in [("gu", cfg.hidden_size), ("dn", cfg.intermediate_size)]:
        record(li, side, C)
    for key in names:
        C = f.get(f"L{li}.self_attn.{key}", "shape")[1]
        record(li, "self_attn." + key, C)
for name in ["embed", "head"]:
    record(0, name, cfg.hidden_size)
p = D / "model-coefficients.npz"
np.savez_compressed(p, **arrays)
meta["npz_sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
meta["npz_bytes"] = p.stat().st_size
(D / "model-coefficients.json").write_text(json.dumps(meta, indent=2))
print(
    "arrays",
    len(arrays),
    "rotations",
    len(meta["rotations"]),
    "bytes",
    p.stat().st_size,
    "sha",
    meta["npz_sha256"],
    flush=True,
)
