"""Write tokenizer and backbone shapes for the compact Neutrino-2 loader.
Powered by Neutrino, Fermion Research. Output retains Fermion Community License 1.1.
"""

import json
import pathlib
import tempfile

import gguf
import numpy as np
import torch
from fermion._neutrino2._gpu._codec import load_packed_weights
from fermion._neutrino2._gpu._model import Neutrino2Config
from mapped_tensors import map_weights

D = pathlib.Path.cwd()
torch.set_num_threads(8)
assert not torch.cuda.is_available()
source = D / "neutrino-2-server.weights"
assert source.stat().st_size == 4795427584
cfg = Neutrino2Config()
C = cfg.hidden_size
H = cfg.num_attention_heads
K = cfg.num_key_value_heads
HD = cfg.head_dim
L = cfg.num_hidden_layers
V = cfg.vocab_size
E = cfg.n_routed_experts
I = cfg.intermediate_size
assert (C, H, K, HD, L, V, E, I) == (2304, 24, 8, 128, 24, 200058, 128, 1152)
out = D / "neutrino2-compact.meta.gguf"
assert not out.exists(), out
w = load_packed_weights(
    source,
    device="cpu",
    memory_mode="compact",
    verify_chunks=True,
    dtype=torch.bfloat16,
)
records = set()
# Keep spool on the large data disk, not root.
tempfile.tempdir = str(D)
writer = gguf.GGUFWriter(
    out.with_suffix(".gguf.partial"), "inkling2_loop", use_temp_file=True
)
writer.add_name("Neutrino-2 decoded BF16 (experimental)")
writer.add_description(
    "Powered by Neutrino, Fermion Research. Official compressed weights decoded to BF16; experimental Inkling2-loop mapping, no original base weight substitution."
)
writer.add_license("fermion-community-license-1.1")
writer.add_license_link(
    "https://huggingface.co/FermionResearch/Neutrino-2/blob/main/LICENSE.md"
)
writer.add_source_url("https://huggingface.co/FermionResearch/Neutrino-2")
writer.add_file_type(int(gguf.LlamaFileType.MOSTLY_BF16))
writer.add_quantization_version(gguf.GGML_QUANT_VERSION)
writer.add_context_length(131072)
writer.add_embedding_length(C)
writer.add_block_count(L)
writer.add_feed_forward_length(I)
writer.add_head_count(H)
writer.add_head_count_kv(K)
writer.add_key_length(HD)
writer.add_value_length(HD)
writer.add_key_length_swa(HD)
writer.add_value_length_swa(HD)
writer.add_layer_norm_rms_eps(cfg.rms_norm_eps)
writer.add_vocab_size(V)
writer.add_vocab_size_unpadded(V)
writer.add_expert_count(E)
writer.add_expert_used_count(cfg.num_experts_per_tok)
writer.add_expert_feed_forward_length(I)
writer.add_expert_weights_scale(cfg.route_scale)
writer.add_expert_weights_norm(True)
writer.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
writer.add_rope_dimension_count(0)
writer.add_sliding_window(cfg.sliding_window_size)
writer.add_sliding_window_pattern([i in cfg.local_layer_ids for i in range(L)])
writer.add_shortconv_l_cache(cfg.sconv_kernel_size)
writer.add_activation_situ_beta(cfg.mlp_gate_softcap)
writer.add_activation_situ_linear_beta(cfg.mlp_up_softcap)
writer.add_attn_res_block_size(cfg.n_layers_per_attn_res_block)
writer.add_final_logit_softcapping(cfg.final_logit_softcapping)
writer.add_relative_length(cfg.d_rel)
writer.add_relative_extent(cfg.rel_extent)
writer.add_qk_clip(cfg.qk_l2_clip_threshold)
writer.add_relative_clip(cfg.rel_l2_clip_threshold)
writer.add_log_scale_floor(int(cfg.log_scaling_n_floor))
writer.add_log_scale_alpha(cfg.log_scaling_alpha)
writer.add_loop_start(cfg.loop_start)
writer.add_loop_end(cfg.loop_end)
writer.add_loop_count(cfg.loop_passes)
writer.add_loop_gate_rank(cfg.loop_gate_rank)
writer.add_loop_varying(False)
# Exact tokenizer used by Neutrino, not padded base tokenizer.
j = json.loads((D / "metadata/neutrino-tokenizer.json").read_text())
assert j["model"]["type"] == "BPE" and j["model"]["ignore_merges"] is True
vocab = [None] * V
types = [int(gguf.TokenType.NORMAL)] * V
for token, idx in j["model"]["vocab"].items():
    vocab[idx] = token
for token in j["added_tokens"]:
    idx = token["id"]
    assert vocab[idx] in (None, token["content"])
    vocab[idx] = token["content"]
    types[idx] = int(
        gguf.TokenType.CONTROL if token["special"] else gguf.TokenType.USER_DEFINED
    )
assert all(x is not None for x in vocab)
writer.add_tokenizer_model("gpt2")
writer.add_tokenizer_pre("inkling2")
writer.add_token_list(vocab)
writer.add_token_types(types)
writer.add_token_merges(
    [" ".join(x) if isinstance(x, list) else x for x in j["model"]["merges"]]
)
writer.add_eos_token_id(200006)
writer.add_eot_token_id(200006)
writer.add_add_bos_token(False)
writer.add_add_eos_token(False)
writer.add_chat_template((D / "metadata/neutrino-chat_template.jinja").read_text())


def add(n, x, shape, fp32=False):
    assert n not in records, n
    assert tuple(x.shape) == tuple(shape), (n, x.shape, shape)
    assert x.device.type == "cpu" and x.dtype in (torch.float32, torch.bfloat16), (
        n,
        x.dtype,
    )
    if fp32:
        x = x.float()
    records.add(n)
    raw = gguf.GGMLQuantizationType.BF16 if x.dtype == torch.bfloat16 else None
    writer.add_tensor_info(
        n,
        shape,
        np.dtype(np.int16 if raw else np.float32),
        x.numel() * x.element_size(),
        raw_dtype=raw,
    )


map_weights(w, cfg, add)
assert len(records) == 608
writer.write_header_to_file()
writer.write_kv_data_to_file()
writer.write_ti_data_to_file()
for fout in writer.fout:
    writer.write_padding(fout, fout.tell())
writer.close()
out.with_suffix(".gguf.partial").replace(out)
