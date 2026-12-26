#pragma once

#include "ggml.h"

// Private execution hint for small verification batches. Only MUL_MAT and
// FLASH_ATTN_EXT use this slot. Store it with the op so graph capture and
// concurrent contexts do not need process-wide switches.
static constexpr int ggml_single_row_order = GGML_MAX_OP_PARAMS / sizeof(int32_t) - 1;
