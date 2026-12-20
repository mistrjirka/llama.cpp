// Restore one target-only slot. Vary verification width and the future tokens
// while keeping the same cached past, input token and prediction position.
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static void check(bool good) {
    if (!good) {
        std::fprintf(stderr, "replay check failed\n");
        std::exit(1);
    }
}

using scores = std::vector<float>;
static float distance(const scores & a, const scores & b) {
    float error = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        check(std::isfinite(a[i]) && std::isfinite(b[i]));
        error = std::max(error, std::abs(a[i] - b[i]));
    }
    return error;
}

int main(int argc, char ** argv) {
    const bool walk = argc == 4;
    if (!walk && argc != 7) {
        std::fprintf(stderr, "usage: replay model slot pos [anchor candidate1 candidate2]\n");
        return 2;
    }
    int pos = std::atoi(argv[3]);
    int anchor = walk ? 0 : std::atoi(argv[4]);
    const int a = walk ? 0 : std::atoi(argv[5]);
    const int b = walk ? 0 : std::atoi(argv[6]);
    llama_backend_init();
    ggml_backend_load_all();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    auto * model = llama_model_load_from_file(argv[1], mp);
    check(model != nullptr);
    const int nv = llama_vocab_n_tokens(llama_model_get_vocab(model));
    check(pos > 0 && a >= 0 && a < nv && b >= 0 && b < nv && anchor >= 0 && anchor < nv);
    auto cp = llama_context_default_params();
    cp.n_ctx = 114688;
    cp.n_batch = 1024;
    cp.n_ubatch = 256;
    cp.n_seq_max = 1;
    cp.n_outputs_max = cp.n_outputs_max_per_seq = 8;
    cp.kv_unified = false;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = cp.type_v = GGML_TYPE_Q8_0;
    auto * ctx = llama_init_from_model(model, cp);
    check(ctx != nullptr);
    auto * mem = llama_get_memory(ctx);
    size_t count = 0;
    llama_state_seq_load_file(ctx, argv[2], 0, nullptr, 0, &count);
    check(count && count < 10000000);
    std::vector<llama_token> ids(count);
    check(llama_state_seq_load_file(ctx, argv[2], 0, ids.data(), ids.size(), &count) > 0);
    check(llama_memory_seq_pos_max(mem, 0) >= pos);
    auto * batch = llama_batch_ext_init(ctx);
    auto eval = [&](int width, int pad) {
        check(llama_memory_seq_rm(mem, 0, pos, -1));
        check(llama_memory_seq_pos_max(mem, 0) == pos - 1);
        llama_batch_ext_clear(batch);
        for (int i = 0; i < width; ++i) {
            const llama_pos p = pos + i;
            check(llama_batch_ext_add_token(batch, 0, i == 0 ? anchor : pad + i) == i);
            check(llama_batch_ext_set_pos(batch, i, &p));
            check(llama_batch_ext_set_output_embd(batch, i, true));
        }
        check(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0);
        const float * logits = llama_get_logits_ith(ctx, 0);
        check(logits != nullptr);
        return scores(logits, logits + nv);
    };
    if (walk) {
        int correct = 0, total = 0;
        float largest = 0;
        // Keep the batched KV for the next step so both builds see the same history.
        while (std::scanf("%d", &anchor) == 1) {
            check(anchor >= 0 && anchor < nv && pos + 8 <= int(cp.n_ctx));
            auto single = eval(1, 100);
            auto batch_scores = eval(8, 100);
            const int s = int(std::max_element(single.begin(), single.end()) - single.begin());
            const int t = int(std::max_element(batch_scores.begin(), batch_scores.end()) - batch_scores.begin());
            float diff = distance(single, batch_scores);
            std::printf("%d %d %d %d %.8g %.8g %.8g\n", pos, anchor, s, t, diff, single[s], batch_scores[t]);
            ++pos;
            ++total;
            correct += (s == t);
            largest = std::max(largest, diff);
        }
        check(std::feof(stdin) && total > 0);
        std::fprintf(stderr, "match %d of %d, largest %g\n", correct, total, largest);
    } else {
        const scores one = eval(1, 100);
        for (int width : { 1, 2, 4, 8, 1 }) {
            auto x = eval(width, 100);
            auto y = eval(width, 30000);
            const int top = int(std::max_element(x.begin(), x.end()) - x.begin());
            std::printf("pos=%d width=%d top=%d a=%d b=%d gap_a_b=%.8g max_delta_single=%.8g max_delta_future=%.8g\n",
                        pos, width, top, a, b, x[a]-x[b], distance(x, one), distance(x, y));
        }
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
