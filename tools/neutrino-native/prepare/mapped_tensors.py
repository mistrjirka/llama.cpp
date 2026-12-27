"""Map the backbone tensor shapes used by the compact loader."""


def map_weights(
    w,
    cfg,
    add,
):
    C = cfg.hidden_size
    H = cfg.num_attention_heads
    K = cfg.num_key_value_heads
    HD = cfg.head_dim
    L = cfg.num_hidden_layers
    V = cfg.vocab_size
    E = cfg.n_routed_experts
    I = cfg.intermediate_size
    assert (C, H, K, HD, L, V, E, I) == (2304, 24, 8, 128, 24, 200058, 128, 1152)
    side = w["side"]
    used = set()

    def take(k):
        assert k not in used, k
        used.add(k)
        return side[k]

    add("token_embd.weight", w["embed_w"], (V, C))
    add("output.weight", w["head_w"], (V, C))
    add("token_embd_norm.weight", take("embed_tokens.embed_norm.weight"), (C,), True)
    add("output_norm.weight", take("norm.weight"), (C,), True)
    add("output_res_query.weight", take("final_input.query"), (C,), True)
    msg = take("message_input.query")
    assert msg.shape == (12, 4, C)
    for i in range(L):
        b = f"blk.{i}."
        s = f"layers.{i}."
        at = w["attn"][i]
        is_swa = i in cfg.local_layer_ids
        for n, k, shape in (
            ("attn_q", "q_proj", (H * HD, C)),
            ("attn_k", "k_proj", (K * HD, C)),
            ("attn_v", "v_proj", (K * HD, C)),
            ("attn_output", "o_proj", (C, H * HD)),
            ("attn_gate", "o_gate", (H * HD, C)),
            ("attn_rel", "rpb_proj", (H * cfg.d_rel, C)),
        ):
            add(b + n + ".weight", at[k], shape)
        assert set(at) == {
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "o_gate",
            "rpb_proj",
        }, set(at)
        add(
            b + "attn_q_clip.weight",
            take(s + "self_attn.q_proj.norm.scale"),
            (H, HD),
            True,
        )
        add(
            b + "attn_rel_clip.weight",
            take(s + "self_attn.relative_position_bias.norm.scale"),
            (H, cfg.d_rel),
            True,
        )
        add(
            b + "attn_rel_bias.weight",
            take(s + "self_attn.relative_position_bias.proj").T.contiguous(),
            (cfg.rel_extent, cfg.d_rel),
            True,
        )
        add(b + "attn_sink_proj.weight", take(s + "self_attn.sink_proj.weight"), (H, C))
        for ss in ("k", "v"):
            key = s + f"self_attn.{ss}_proj.sconv."
            if is_swa:
                t = take(key + "conv1d.weight").squeeze(1)
            else:
                t = take(key + "static_weight").flip(0).T.contiguous()
                add(
                    b + f"attn_{ss}_conv_proj.weight",
                    take(key + "weight_proj.weight"),
                    (4 * K, C),
                )
            add(b + f"attn_{ss}_conv.weight", t, (K * HD, 4), True)
        add(
            b + "attn_post_conv.weight",
            take(s + "post_attention_convolution.conv1d.weight").squeeze(1),
            (C, 4),
            True,
        )
        add(
            b + "ffn_post_conv.weight",
            take(s + "post_mlp_convolution.conv1d.weight").squeeze(1),
            (C, 4),
            True,
        )
        if is_swa:
            add(b + "attn_norm.weight", take(s + "input_layernorm.weight"), (C,), True)
        else:
            for ss in ("q", "k", "v"):
                add(
                    b + f"attn_{ss}_inp_norm.weight",
                    take(s + ss + "_input_layernorm.weight"),
                    (C,),
                    True,
                )
        if i > 0:
            add(
                b + "attn_res_query.weight",
                take(s + "attention_input.query"),
                (C,) if is_swa else (3, C),
                True,
            )
        add(b + "ffn_res_query.weight", take(s + "mlp_input.query"), (C,), True)
        add(
            b + "ffn_norm.weight",
            take(s + "post_attention_layernorm.weight"),
            (C,),
            True,
        )
        take(s + "mlp.gate.weight")
        if cfg.loop_start <= i < cfg.loop_end:
            add(b + "loop_msg_query.weight", msg[i - cfg.loop_start], (4, C), True)
            for x, y in (("q", "q"), ("k", "k"), ("v", "v"), ("mlp", "ffn")):
                q = s + x + "_message_gate."
                add(
                    b + f"loop_{y}_ctrl_down.weight",
                    take(q + "down_proj.weight"),
                    (cfg.loop_gate_rank, 2 * C),
                    True,
                )
                add(
                    b + f"loop_{y}_ctrl_gain.weight",
                    take(q + "message_gate_proj.weight"),
                    (C, cfg.loop_gate_rank),
                    True,
                )
                add(
                    b + f"loop_{y}_ctrl_forget.weight",
                    take(q + "forget_gate_proj.weight"),
                    (C, cfg.loop_gate_rank),
                    True,
                )
    assert used == set(side), {
        "missing": sorted(set(side) - used),
        "extra": sorted(used - set(side)),
    }
