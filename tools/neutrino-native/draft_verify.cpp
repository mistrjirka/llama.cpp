#include "neutrino-native/native_loader.h"
// Optional, single-sequence greedy verifier for the Neutrino-2 NVIDIA draft head.
// The caller owns the draft state. Borrowed tensors expire at n2_close().
#include "llama.h"
#include "llama-model.h"
#include "llama-context.h"
#include "ggml-backend.h"
#include <algorithm>
#include <memory>
#include <vector>
#include <cmath>

namespace {
struct session {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    int pos = 0;
    int pending = 0;
    ~session() {
        if (ctx) llama_free(ctx);
        if (model) llama_model_free(model);
    }
};
constexpr int vocab_size = 200058;
constexpr int width = 2304;
constexpr int batch_max = 512;
constexpr int max_draft = 8;
}

extern "C" {
session * n2_open(const char * path, int capacity) {
    if (!path || capacity < batch_max || capacity > 32768) return nullptr;
    llama_backend_init();
    auto s = std::make_unique<session>();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.split_mode = LLAMA_SPLIT_MODE_NONE;
    s->model = llama_model_load_from_file(path, mp);
    if (!s->model || !s->model->neutrino_native_owner ||
        llama_model_n_layer(s->model) != 48 || llama_model_n_embd(s->model) != width ||
        llama_vocab_n_tokens(llama_model_get_vocab(s->model)) != vocab_size) return nullptr;
    if (!n2::enable_draft_verification(s->model)) return nullptr;
    auto cp = llama_context_default_params();
    cp.n_ctx = capacity;
    cp.n_batch = cp.n_ubatch = batch_max;
    cp.n_rs_seq = max_draft;
    cp.n_threads = cp.n_threads_batch = 4;
    s->ctx = llama_init_from_model(s->model, cp);
    if (!s->ctx || llama_n_rs_seq(s->ctx) < max_draft) return nullptr;
    for (int i : {17, 29, 41, 48}) llama_set_embeddings_layer_inp(s->ctx, i, true);
    llama_set_embeddings_layer_inp_dev(s->ctx, true);
    if (!s->ctx->get_layer_inp_dev()) return nullptr;
    return s.release();
}

void n2_close(session * s) { delete s; }

void * n2_tensor(session * s, int which, int * host) {
    if (!s || !host) return nullptr;
    ggml_tensor * t = nullptr;
    switch (which) {
        case 0: t = s->model->tok_embd; break;
        case 1: t = s->model->tok_norm; break;
        case 2: t = s->model->output; break;
        case 3: t = s->ctx->get_layer_inp_dev(); break;
        default: return nullptr;
    }
    const auto type = which == 0 || which == 2 ? GGML_TYPE_BF16 : GGML_TYPE_F32;
    const int64_t count = which == 3 ? batch_max*4*width : which == 1 ? width : width*vocab_size;
    if (!t || !t->buffer || t->type != type || !ggml_is_contiguous(t) || ggml_nelements(t) != count) return nullptr;
    *host = ggml_backend_buffer_is_host(t->buffer);
    return t->data;
}

void n2_reset(session * s) {
    llama_memory_clear(llama_get_memory(s->ctx), true);
    s->pos = s->pending = 0;
}

int n2_eval(session * s, int * tokens, int n, int * predictions, int prefill) {
    if (!s || !tokens || !predictions || s->pending || n < 1 ||
        n > (prefill ? batch_max : max_draft + 1) || s->pos + n > int(llama_n_ctx(s->ctx))) return -1;
    auto batch = llama_batch_get_one(tokens, n);
    std::vector<int8_t> output(n, prefill ? 0 : 1);
    output.back() = 1;
    batch.logits = output.data();
    for (int i = 0; i < n; i++) if (tokens[i] < 0 || tokens[i] >= vocab_size) return -2;
    if (llama_decode(s->ctx, batch)) return -3;
    llama_synchronize(s->ctx);
    for (int i = prefill ? n-1 : 0; i < n; i++) {
        const float * logits = llama_get_logits_ith(s->ctx, i);
        if (!logits) return -4;
        const float * best = std::max_element(logits, logits + vocab_size);
        if (!std::isfinite(*best)) return -5;
        predictions[i] = int(best - logits);
    }
    if (prefill) s->pos += n;
    else s->pending = n;
    return 0;
}

// Borrowed until the pending batch is consumed. Used by test_verify.py
// to check the full distribution, including tokens below the greedy winner.
const float * n2_logits(session * s, int row) {
    if (!s || row < 0 || row >= s->pending) return nullptr;
    return llama_get_logits_ith(s->ctx, row);
}

int n2_keep(session * s, int keep) {
    if (!s || keep < 1 || keep > s->pending) return -1;
    auto mem = llama_get_memory(s->ctx);
    if (keep < s->pending && !llama_memory_seq_rm(mem, 0, s->pos + keep, -1)) return -2;
    s->pos += keep;
    s->pending = 0;
    return llama_memory_seq_pos_max(mem, 0) == s->pos - 1 ? 0 : -3;
}
}
