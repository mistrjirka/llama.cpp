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
    llama_sampler * sampler = nullptr;
    int batch_size = 512;
    int pos = 0;
    int pending = 0;
    int saved_pos = 0;
    std::vector<uint8_t> saved;
    ~session() {
        if (ctx) llama_free(ctx);
        llama_sampler_free(sampler);
        if (model) llama_model_free(model);
    }
};
constexpr int vocab_size = 200058;
constexpr int width = 2304;
constexpr int max_draft = 8;
}

extern "C" {
// This context consumes greedy IDs only. Keep the score diagnostic
// separate so verification does not move 800,232 bytes per prediction.
static llama_sampler * token_only_sampler() {
    static llama_sampler_i iface = [] {
        llama_sampler_i api = {};
        api.name = [](const llama_sampler *) { return "n2-greedy-device"; };
        api.apply = [](llama_sampler *, llama_token_data_array *) {
            GGML_ABORT("Neutrino verifier requires device sampling");
        };
        api.backend_init = [](llama_sampler *, ggml_backend_buffer_type_t buft, uint32_t) {
            return buft && !ggml_backend_buft_is_host(buft);
        };
        api.backend_apply = [](llama_sampler *, ggml_context * ctx, ggml_cgraph *, llama_sampler_data * data) {
            data->sampled = ggml_argmax(ctx, data->logits);
            data->logits = nullptr;
        };
        return api;
    }();
    auto * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(chain, llama_sampler_init(&iface, nullptr));
    return chain;
}

static session * open_target(const char * path, int capacity, bool greedy, int batch_size) {
    if (batch_size != 512 && batch_size != 1024) return nullptr;
    if (!path || capacity < batch_size || capacity > 131072) return nullptr;
    llama_backend_init();
    auto s = std::make_unique<session>();
    s->batch_size = batch_size;
    auto mp = llama_model_default_params();
    // Alias one GPU embedding table from both the target and draft.
    auto * device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!device) return nullptr;
    const llama_model_tensor_buft_override overrides[] = {
        { R"(^token_embd\.weight$)", ggml_backend_dev_buffer_type(device) },
        { nullptr, nullptr },
    };
    mp.tensor_buft_overrides = overrides;
    mp.n_gpu_layers = 99;
    mp.split_mode = LLAMA_SPLIT_MODE_NONE;
    s->model = llama_model_load_from_file(path, mp);
    if (!s->model || !s->model->neutrino_native_owner ||
        llama_model_n_layer(s->model) != 48 || llama_model_n_embd(s->model) != width ||
        llama_vocab_n_tokens(llama_model_get_vocab(s->model)) != vocab_size) return nullptr;
    if (!s->model->tok_embd || !s->model->tok_embd->buffer ||
        ggml_backend_buffer_is_host(s->model->tok_embd->buffer)) return nullptr;
    if (!n2::enable_draft_verification(s->model)) return nullptr;
    auto cp = llama_context_default_params();
    cp.n_ctx = capacity;
    cp.swa_full = false;
    cp.n_batch = cp.n_ubatch = batch_size;
    cp.n_rs_seq = max_draft;
    // Prefill requests only the final row. Verification uses at most one
    // anchor and eight guesses, even for a long prefill batch.
    cp.n_outputs_max = max_draft + 1;
    cp.n_threads = cp.n_threads_batch = 4;
    llama_sampler_seq_config config = {};
    if (greedy) {
        s->sampler = token_only_sampler();
        config.sampler = s->sampler;
        cp.samplers = &config;
        cp.n_samplers = 1;
        cp.n_outputs_max_per_seq = max_draft+1;
    }
    s->ctx = llama_init_from_model(s->model, cp);
    if (!s->ctx || llama_n_rs_seq(s->ctx) < max_draft) return nullptr;
    for (int i : {17, 29, 41, 48}) llama_set_embeddings_layer_inp(s->ctx, i, true);
    llama_set_embeddings_layer_inp_dev(s->ctx, true);
    if (!s->ctx->get_layer_inp_dev()) return nullptr;
    return s.release();
}

session * n2_open(const char * path, int capacity) { return open_target(path, capacity, false, 512); }
session * n2_open_greedy(const char * path, int capacity, int batch_size) {
    return open_target(path, capacity, true, batch_size);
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
    const int64_t count = which == 3 ? s->batch_size*4*width : which == 1 ? width : width*vocab_size;
    if (!t || !t->buffer || t->type != type || !ggml_is_contiguous(t) || ggml_nelements(t) != count) return nullptr;
    *host = ggml_backend_buffer_is_host(t->buffer);
    return t->data;
}

void n2_reset(session * s) {
    llama_memory_clear(llama_get_memory(s->ctx), true);
    s->pos = s->pending = 0;
}

// Save one benchmark prompt. The draft state is tracked independently.
int n2_save_prompt(session * s) {
    if (!s || s->pending || !s->pos) return -1;
    s->saved_pos = 0;
    const size_t size = llama_state_seq_get_size(s->ctx, 0);
    if (!size) return -2;
    try {
        s->saved.resize(size);
    } catch (const std::exception &) {
        return -3;
    }
    if (llama_state_seq_get_data(s->ctx, s->saved.data(), size, 0) != size) return -4;
    s->saved_pos = s->pos;
    return 0;
}

int n2_restore_prompt(session * s) {
    if (!s || s->pending || !s->saved_pos) return -1;
    const size_t size = s->saved.size();
    if (llama_state_seq_set_data(s->ctx, s->saved.data(), size, 0) != size) return -2;
    if (llama_memory_seq_pos_max(llama_get_memory(s->ctx), 0) != s->saved_pos - 1) return -3;
    s->pos = s->saved_pos;
    return 0;
}

int n2_eval(session * s, int * tokens, int n, int * predictions, int prefill) {
    if (!s || !tokens || !predictions || s->pending || n < 1 ||
        n > (prefill ? s->batch_size : max_draft + 1) || s->pos + n > int(llama_n_ctx(s->ctx))) return -1;
    auto batch = llama_batch_get_one(tokens, n);
    std::vector<int8_t> output(n, prefill ? 0 : 1);
    output.back() = 1;
    batch.logits = output.data();
    for (int i = 0; i < n; i++) if (tokens[i] < 0 || tokens[i] >= vocab_size) return -2;
    if (llama_decode(s->ctx, batch)) return -3;
    llama_synchronize(s->ctx);
    for (int i = prefill ? n-1 : 0; i < n; i++) {
        if (s->sampler) {
            predictions[i] = llama_get_sampled_token_ith(s->ctx, i);
            if (predictions[i] < 0 || predictions[i] >= vocab_size) return -6;
            continue;
        }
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
    if (!s || s->sampler || row < 0 || row >= s->pending) return nullptr;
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
