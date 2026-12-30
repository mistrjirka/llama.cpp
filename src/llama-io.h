#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

struct ggml_tensor;

// Split KV tensors must be transferred in whole rows, including at stream boundaries.
inline size_t llama_state_stream_chunk_size(size_t size, size_t row_size) {
    constexpr size_t limit = 4 * 1024 * 1024;
    if (size <= limit) {
        return size;
    }
    if (row_size == 0 || size % row_size != 0) {
        return limit; // partial rows, e.g. transposed values
    }
    return row_size > limit ? row_size : limit - limit % row_size;
}

class llama_io_write_i {
public:
    llama_io_write_i() = default;
    virtual ~llama_io_write_i() = default;

    virtual void write(const void * src, size_t size) = 0;
    virtual void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) = 0;

    virtual bool layout_only() const { return false; }

    // bytes written so far
    virtual size_t n_bytes() = 0;

    void write_string(const std::string & str);
};

class llama_io_read_i {
public:
    llama_io_read_i() = default;
    virtual ~llama_io_read_i() = default;

    virtual void read(void * dst, size_t size) = 0;
    virtual void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) = 0;

    // drop tensor data that has been read but not yet applied (e.g. when a restore fails)
    virtual void discard() {}

    // bytes read so far
    virtual size_t n_bytes() = 0;

    void read_string(std::string & str);
};
