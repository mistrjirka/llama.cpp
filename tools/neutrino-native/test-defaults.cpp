#include "common.h"

#include <cstdio>

// Only the first eight bytes of the checkpoint are read. No GPU is required.
int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s neutrino-2-server.weights\n", argv[0]);
        return 2;
    }
    int failures = 0;
    auto check = [&](const char * name, bool expected, auto configure) {
        common_params params;
        params.model.path = argv[1];
        params.fit_params = false;
        params.n_ctx = 321536;
        params.n_gpu_layers = 99;
        params.n_parallel = 1;
        configure(params);
        auto mp = common_model_params_to_llama(params);
        auto cp = common_context_params_to_llama(params);
        common_fit_apply(params, mp, cp);
        if (mp.neutrino_long_context != expected) {
            std::fprintf(stderr, "unexpected profile for %s\n", name);
            ++failures;
        }
    };
    check("long prompt", true, [](auto &) {});
    check("training limit", false, [](auto & p) { p.n_ctx = 131072; });
    check("default context", false, [](auto & p) { p.n_ctx = 0; });
    check("other file", false, [](auto & p) { p.model.path.clear(); });
    check("CPU", false, [](auto & p) { p.n_gpu_layers = 0; });
    check("host cache", false, [](auto & p) { p.no_kv_offload = true; });
    check("multiple slots", false, [](auto & p) { p.n_parallel = 2; });
    check("custom K", false, [](auto & p) { p.cache_type_k = GGML_TYPE_Q8_0; });
    check("custom V", false, [](auto & p) { p.cache_type_v = GGML_TYPE_Q8_0; });
    check("no flash", false, [](auto & p) { p.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED; });
    check("noncausal", false, [](auto & p) { p.attention_type = LLAMA_ATTENTION_TYPE_NON_CAUSAL; });
    check("embedding", false, [](auto & p) { p.embedding = true; });
    check("draft", false, [](auto & p) { p.speculative.draft.mparams.path = "draft"; });
    check("MTP", false, [](auto & p) { p.speculative.types = { COMMON_SPECULATIVE_TYPE_DRAFT_MTP }; });
    return failures != 0;
}
