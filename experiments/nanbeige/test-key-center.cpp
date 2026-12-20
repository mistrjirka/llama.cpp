// Linux CPU-only cache round-trip. No model file or GPU required.
#include "llama-io.h"
#include "llama-kv-cache.h"
#include "llama-model.h"

#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <vector>

struct bytes : llama_io_read_i,
               llama_io_write_i {
    std::vector<unsigned char> data;
    size_t                     cursor = 0;

    void write(const void * src, size_t n) override {
        const auto * p = static_cast<const unsigned char *>(src);
        data.insert(data.end(), p, p + n);
    }

    void read(void * dst, size_t n) override {
        GGML_ASSERT(cursor + n <= data.size());
        std::memcpy(dst, data.data() + cursor, n);
        cursor += n;
    }

    void write_tensor(ggml_tensor * t, size_t off, size_t n) override { write(static_cast<char *>(t->data) + off, n); }

    void read_tensor(ggml_tensor * t, size_t off, size_t n) override { read(static_cast<char *>(t->data) + off, n); }

    size_t n_bytes() override { return data.size(); }
};

int main() {
    std::unique_ptr<llama_model> model(llama_model_create(LLM_ARCH_NANBEIGE, llama_model_default_params()));
    auto &                       hp = model->hparams;
    hp.n_layer_all                  = 44;
    hp.n_embd_head_k_full = hp.n_embd_head_v_full = 128;
    hp.n_head_arr.fill(48);
    hp.n_head_kv_arr.fill(8);
    std::iota(hp.kv_source_impl.begin(), hp.kv_source_impl.end(), 0);
    model->layers.resize(44);
    const auto cache = [&]() {
        return std::make_unique<llama_kv_cache>(*model, false, hp, GGML_TYPE_Q4_0, GGML_TYPE_Q4_0, false, false, true,
                                                256, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr, nullptr, nullptr);
    };
    unsetenv("LLAMA_ATTN_ROT_DISABLE");
    setenv("LLAMA_NANBEIGE_Q8_LAYERS", "0,1,2,3,4,5", 1);
    char      path[] = "/tmp/test-center-XXXXXX";
    const int fd     = mkstemp(path);
    GGML_ASSERT(fd >= 0);
    setenv("LLAMA_NANBEIGE_K_CENTER", path, 1);
    bool rejected = false;
    try {
        cache();
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    GGML_ASSERT(rejected);
    std::vector<float> table(44 * 1024, 0.125f);
    const size_t       size = table.size() * sizeof(float);
    GGML_ASSERT(pwrite(fd, table.data(), size, 0) == ssize_t(size));
    auto src = cache();
    GGML_ASSERT(!src->get_can_shift());
    llama_batch_ext b(1, 2, 2, 1, nullptr, 10, 1);
    const llama_pos pos = 0;
    GGML_ASSERT(b.add_token(0) == 0 && b.set_token_id(0, 1) && b.set_token_pos(0, &pos) && b.set_output(0, true));
    llama_batch_allocr ba(1);
    llama_vocab        vocab;
    GGML_ASSERT(ba.init(b, vocab, false));
    auto batch = src->init_batch(ba, 1, false);
    GGML_ASSERT(batch->get_status() == LLAMA_MEMORY_STATUS_SUCCESS && batch->apply());
    bytes slot;
    src->state_write(slot, 0);
    auto same = cache();
    same->state_read(slot, 0);
    GGML_ASSERT(same->seq_pos_max(0) == 0 && slot.cursor == slot.data.size());
    table[1] = 0.5f;
    GGML_ASSERT(pwrite(fd, table.data(), size, 0) == ssize_t(size));
    auto other = cache();
    close(fd);
    unlink(path);
    unsetenv("LLAMA_NANBEIGE_K_CENTER");
    auto plain = cache();
    GGML_ASSERT(plain->get_can_shift());
    for (auto * dst : { other.get(), plain.get() }) {
        slot.cursor = 0;
        rejected    = false;
        try {
            dst->state_read(slot, 0);
        } catch (const std::runtime_error &) {
            rejected = true;
        }
        GGML_ASSERT(rejected);
    }
    puts("PASS table length, shift guard, round trip and incompatible offsets");
}
