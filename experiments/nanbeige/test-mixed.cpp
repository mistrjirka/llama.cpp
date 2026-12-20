// Standalone Linux smoke test for the Nanbeige cache settings. No model file needed.
#include "llama-kv-cache.h"
#include "llama-model.h"

#include <cstdlib>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

static std::unique_ptr<llama_kv_cache> cache(const llama_model & model, ggml_type type) {
    return std::make_unique<llama_kv_cache>(model, false, model.hparams, type, type, false, false, true, 2048, 1, 0,
                                            LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
}

static std::vector<uint32_t> chunks(llama_kv_cache & kv, int n, int pos, bool all) {
    llama_batch_ext b(n, 2, 2, 1, nullptr, 10, 1);
    for (int i = 0; i < n; ++i) {
        llama_pos p   = pos + i;
        const int row = b.add_token(0);
        GGML_ASSERT(b.set_token_id(row, 1));
        GGML_ASSERT(b.set_token_pos(row, &p));
        GGML_ASSERT(b.set_output(row, all || i == n - 1));
    }
    llama_batch_allocr ba(1);
    llama_vocab        vocab;
    GGML_ASSERT(ba.init(b, vocab, all));
    auto batch = kv.init_batch(ba, 512, all);
    GGML_ASSERT(batch->get_status() == LLAMA_MEMORY_STATUS_SUCCESS);
    std::vector<uint32_t> sizes;
    do {
        sizes.push_back(batch->get_ubatch().n_tokens);
    } while (batch->next());
    return sizes;
}

int main() {
    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_NANBEIGE, llama_model_default_params()));
    auto &                       hp = model->hparams;
    hp.n_layer_all                  = 44;
    hp.n_embd_head_k_full = hp.n_embd_head_v_full = 128;
    hp.n_head_arr.fill(6);
    hp.n_head_kv_arr.fill(1);
    std::iota(hp.kv_source_impl.begin(), hp.kv_source_impl.end(), 0);
    model->layers.resize(44);
    unsetenv("LLAMA_NANBEIGE_Q8_LAYERS");
    unsetenv("LLAMA_NANBEIGE_DENSE_TAIL");
    setenv("GGML_CUDA_NANBEIGE_PAGE_RATIO", "8", 1);
    auto plain = cache(*model, GGML_TYPE_Q4_0);
    GGML_ASSERT(plain->get_k_storage(0)->type == GGML_TYPE_Q4_0);
    GGML_ASSERT(chunks(*plain, 512, 110080, false) == std::vector<uint32_t>{ 512 });
    setenv("LLAMA_NANBEIGE_Q8_LAYERS", "0,1,43", 1);
    auto mixed = cache(*model, GGML_TYPE_Q4_0);
    for (int i = 0; i < 44; ++i) {
        GGML_ASSERT(mixed->get_k_storage(i)->type == (i < 2 || i == 43 ? GGML_TYPE_Q8_0 : GGML_TYPE_Q4_0));
    }
    GGML_ASSERT(cache(*model, GGML_TYPE_F16)->get_k_storage(0)->type == GGML_TYPE_F16);
    for (auto * invalid : { "-1", "44", "1,", "1x", "0,,3" }) {
        setenv("LLAMA_NANBEIGE_Q8_LAYERS", invalid, 1);
        bool caught = false;
        try {
            cache(*model, GGML_TYPE_Q4_0);
        } catch (const std::invalid_argument &) {
            caught = true;
        }
        GGML_ASSERT(caught);
    }
    setenv("LLAMA_NANBEIGE_DENSE_TAIL", "1", 1);
    GGML_ASSERT(chunks(*mixed, 2048, 110080, false) == std::vector<uint32_t>({ 512, 512, 512, 480, 32 }));
    GGML_ASSERT(chunks(*mixed, 512, 0, false) == std::vector<uint32_t>{ 512 });
    GGML_ASSERT(chunks(*mixed, 512, 110080, true) == std::vector<uint32_t>{ 512 });
    GGML_ASSERT(chunks(*mixed, 8, 110080, false) == std::vector<uint32_t>{ 8 });
}
