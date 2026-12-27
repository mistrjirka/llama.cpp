// Verify GPU checkpoints across a sliding-window wrap and independent eviction.
#include "llama-ext.h"

#include <algorithm>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
constexpr auto flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;

void require(bool ok, const char * message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

std::vector<uint8_t> serialize(llama_context * ctx) {
    std::vector<uint8_t> bytes(llama_state_seq_get_size_ext(ctx, 0, flags));
    require(llama_state_seq_get_data_ext(ctx, bytes.data(), bytes.size(), 0, flags) == bytes.size(), "serialize");
    return bytes;
}

struct snapshot {
    std::vector<uint8_t> reference;
    std::vector<uint8_t> envelope;
    std::unique_ptr<llama_local_snapshot, decltype(&llama_local_free)> saved;

    explicit snapshot(llama_context * ctx) :
        reference(serialize(ctx)), envelope(reference.size()),
        saved(llama_local_capture(ctx, 0, envelope.data(), envelope.size()), llama_local_free) {
        require(saved != nullptr, "GPU capture unavailable");
    }

    void verify(llama_context * ctx) const {
        auto exported = envelope;
        llama_local_export(saved.get(), exported.data(), exported.size());
        require(exported == reference, "materialized bytes differ");
        require(llama_local_restore(ctx, 0, envelope.data(), envelope.size(), saved.get()), "restore");
        require(serialize(ctx) == reference, "restored bytes differ");
    }
};

void append(llama_context * ctx, int count, int seed) {
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
            llama_batch_ext_init(ctx), llama_batch_ext_free);
    require(batch != nullptr, "create batch");
    const llama_pos start = llama_memory_seq_pos_max(llama_get_memory(ctx), 0) + 1;
    for (int i = 0; i < count; i += 512) {
        llama_batch_ext_clear(batch.get());
        const int n = std::min(count - i, 512);
        for (int j = 0; j < n; ++j) {
            const llama_pos pos = start + i + j;
            require(llama_batch_ext_add_token(batch.get(), 0, 100 + (seed + i + j) % 5000) == j, "add token");
            require(llama_batch_ext_set_pos(batch.get(), j, &pos), "set position");
        }
        require(llama_batch_ext_set_output_logits(batch.get(), n-1, true), "request output");
        require(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "decode");
    }
    llama_synchronize(ctx);
}

void run(const char * path) {
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.split_mode = LLAMA_SPLIT_MODE_NONE;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
            llama_model_load_from_file(path, mp), llama_model_free);
    require(model != nullptr, "load Neutrino-2");
    auto cp = llama_context_default_params();
    cp.n_ctx = 4096;
    cp.n_batch = cp.n_ubatch = 512;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.swa_full = false;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    std::unique_ptr<llama_context, decltype(&llama_free)> owner(
            llama_init_from_model(model.get(), cp), llama_free);
    auto * ctx = owner.get();
    require(ctx != nullptr, "create context");

    // The local ring has 1024 history cells plus a 512-token input batch.
    // Test a growing window, a split at cell 1536, and a wrapped pair.
    for (int length : {253, 1535, 1920}) {
        llama_memory_clear(llama_get_memory(ctx), true);
        append(ctx, length, 0);
        snapshot first(ctx);
        append(ctx, 2, length);
        snapshot second(ctx);
        append(ctx, 37, 3000);
        first.verify(ctx);
        // Partial snapshots omit the global cache. Trim its old suffix as the server does.
        require(llama_memory_seq_rm(llama_get_memory(ctx), 0, length, -1), "trim old suffix");
        // Branch from the restored full checkpoint, overwriting the same
        // physical rows with different tokens. Keep both versions alive.
        append(ctx, 2, 4000);
        snapshot branch(ctx);
        require(branch.reference != second.reference, "identical branch state");
        second.verify(ctx);
        first.saved.reset();
        llama_memory_clear(llama_get_memory(ctx), true);
        second.verify(ctx);
        branch.verify(ctx);
        std::printf("checkpoint pair at %d passed\n", length);
    }
}
} // namespace

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: test-neutrino-snapshots MODEL\n");
        return 2;
    }
    llama_backend_init();
    try {
        run(argv[1]);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "checkpoint test failed: %s\n", e.what());
        llama_backend_free();
        return 1;
    }
    llama_backend_free();
    return 0;
}
