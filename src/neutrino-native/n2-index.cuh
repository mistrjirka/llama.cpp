#pragma once
#include <cstdint>

// Reorder states into 1024 groups with four rotations and 16 sign
// patterns. Derived from repeated absolute coefficient tuples in the
// model. The loader checks the entire permutation before enabling it.
__host__ __device__ static inline uint32_t n2_index(uint32_t state) {
    uint32_t t = ((state ^ (state >> 8)) * 0x88b5u) & 0xffffu;
    t = ((t ^ (t >> 7)) * 0xdb2du) & 0xffffu;
    return t ^ (t >> 9);
}

// Nine verified tokens with eight independent down-projection inputs each.
constexpr size_t n2_decode_workspace = 328 * 1024;
enum class n2_decode_mode { legacy, exact, int8 };

// One rotated expert input with its residual. At most 2304 values per row.
struct n2_quant_input {
    int high[576];
    int low[576];
    float scale;
};
