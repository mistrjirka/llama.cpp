#include "common-arch.cuh"
#include "common-context.cuh"
#include "mmq-config.cuh"
#include "quantize.cuh"
#include "mmid.cuh"

#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <memory>
#include "moe-stream.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include <nvtx3/nvToolsExt.h>
struct moe_nvtx_range {
    bool active;
    explicit moe_nvtx_range(const char * name) {
        static const bool enabled = std::getenv("GGML_CUDA_MOE_NVTX") != nullptr;
        active = enabled;
        if (active) { nvtxRangePushA(name); }
    }
    ~moe_nvtx_range() { if (active) { nvtxRangePop(); } }
};
#else
struct moe_nvtx_range { explicit moe_nvtx_range(const char *) {} };
#endif


static void ggml_cuda_mul_mat_q_switch_type(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream, const ggml_prec prec_src1) {
    switch (args.type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_q_case<GGML_TYPE_Q1_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_q_case<GGML_TYPE_Q2_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_q_case<GGML_TYPE_Q4_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_q_case<GGML_TYPE_Q4_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_q_case<GGML_TYPE_Q5_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_q_case<GGML_TYPE_Q5_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_q_case<GGML_TYPE_Q8_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_TQ1_0:
            mul_mat_q_case<GGML_TYPE_TQ1_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_TQ2_0:
            mul_mat_q_case<GGML_TYPE_TQ2_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_Q2_K:
            mul_mat_q_case<GGML_TYPE_Q2_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_q_case<GGML_TYPE_Q3_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_q_case<GGML_TYPE_Q4_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_q_case<GGML_TYPE_Q5_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_q_case<GGML_TYPE_Q6_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_IQ1_S:
            mul_mat_q_case<GGML_TYPE_IQ1_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_q_case<GGML_TYPE_IQ2_XXS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_q_case<GGML_TYPE_IQ2_XS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_q_case<GGML_TYPE_IQ2_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_q_case<GGML_TYPE_IQ3_XXS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_q_case<GGML_TYPE_IQ3_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_q_case<GGML_TYPE_IQ4_XS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_q_case<GGML_TYPE_IQ4_NL, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_MXFP4:
            // src1 at Q4 uses the native FP4 instructions, which are Blackwell-only
            if (prec_src1 == GGML_PREC_Q4) {
                mul_mat_q_case<GGML_TYPE_MXFP4, GGML_PREC_Q4>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_MXFP4, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_NVFP4:
            if (prec_src1 == GGML_PREC_Q4) {
                mul_mat_q_case<GGML_TYPE_NVFP4, GGML_PREC_Q4>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_NVFP4, GGML_PREC_Q8>(ctx, args, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

static int ggml_cuda_mmq_get_J_best(
        ggml_type type, int64_t ncols, bool fallback, int cc, size_t smpbo, ggml_prec prec_src1, int * nthreads_best);

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
namespace {
struct moe_stream_options {
    bool enabled = false;
    bool trace = false;
    int group = 16;
    int min_tokens = 64;
    int trim_rows = 0;
    bool copy_all = false;
    size_t bytes = 64u * 1024u * 1024u;
};

static const moe_stream_options & moe_stream_config() {
    static const moe_stream_options config = [] {
        moe_stream_options c;
        const char * enable = std::getenv("GGML_CUDA_MOE_STREAM");
        c.enabled = enable && std::strcmp(enable, "1") == 0;
        c.trace = std::getenv("GGML_CUDA_MOE_STREAM_TRACE") != nullptr;
        auto integer = [](const char * name, long fallback, long low, long high) {
            const char * value = std::getenv(name);
            if (!value) { return fallback; }
            char * end = nullptr;
            const long parsed = std::strtol(value, &end, 10);
            if (end == value || *end || parsed < low || parsed > high) {
                GGML_LOG_WARN("moe-stream: ignoring invalid %s=%s\n", name, value);
                return fallback;
            }
            return parsed;
        };
        c.copy_all = integer("GGML_CUDA_MOE_STREAM_COPY_ALL", 0, 0, 1) != 0;
        c.trim_rows = integer("GGML_CUDA_MOE_STREAM_TRIM_ROWS", 0, 0, 2);
        c.group = integer("GGML_CUDA_MOE_STREAM_GROUP", 16, 1, 512);
        c.min_tokens = integer("GGML_CUDA_MOE_STREAM_MIN_TOKENS", 64, 2, 16384);
        c.bytes = size_t(integer("GGML_CUDA_MOE_STREAM_MIB", 64, 2, 2048)) * 1024 * 1024;
        return c;
    }();
    return config;
}

constexpr size_t moe_stream_padding = 512;
constexpr int moe_stream_max_experts = 4096;

// One pool per backend context, reused across layers; never shared across models
// or independent contexts. This first version streams individual projections.
struct moe_stream_state {
    int device;
    cudaStream_t copy = nullptr;
    cudaEvent_t metadata = nullptr;
    cudaEvent_t ready[2] = {nullptr, nullptr};
    cudaEvent_t consumed[2] = {nullptr, nullptr};
    char * weights[2] = {nullptr, nullptr};
    char * staging[2] = {nullptr, nullptr};
    int32_t * bounds = nullptr;
    bool used[2] = {false, false};
    size_t slot_bytes;
    uint64_t calls = 0, waves = 0, h2d_bytes = 0, staged_bytes = 0;

    explicit moe_stream_state(int device) : device(device), slot_bytes(moe_stream_config().bytes / 2) {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&metadata, cudaEventDisableTiming));
        CUDA_CHECK(cudaMallocHost(reinterpret_cast<void **>(&bounds), (moe_stream_max_experts + 1) * sizeof(int32_t)));
        for (int s = 0; s < 2; ++s) {
            CUDA_CHECK(cudaEventCreateWithFlags(&ready[s], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&consumed[s], cudaEventDisableTiming));
            CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&weights[s]), slot_bytes));
            CUDA_CHECK(cudaMemsetAsync(weights[s], 0, slot_bytes, copy));
        }
        if (moe_stream_config().trace) {
            GGML_LOG_INFO("moe-stream: device=%d pool=%.2f MiB group=%d min_tokens=%d\n", device,
                2.0 * slot_bytes / (1024 * 1024), moe_stream_config().group, moe_stream_config().min_tokens);
        }
    }

    ~moe_stream_state() {
        ggml_cuda_set_device(device);
        // DMA and the last readers must finish before freeing either side.
        CUDA_CHECK(cudaStreamSynchronize(copy));
        for (int s = 0; s < 2; ++s) {
            if (used[s]) { CUDA_CHECK(cudaEventSynchronize(consumed[s])); }
            CUDA_CHECK(cudaFree(weights[s]));
            if (staging[s]) { CUDA_CHECK(cudaFreeHost(staging[s])); }
            CUDA_CHECK(cudaEventDestroy(ready[s]));
            CUDA_CHECK(cudaEventDestroy(consumed[s]));
        }
        CUDA_CHECK(cudaFreeHost(bounds));
        CUDA_CHECK(cudaEventDestroy(metadata));
        CUDA_CHECK(cudaStreamDestroy(copy));
        if (moe_stream_config().trace) {
            GGML_LOG_INFO("moe-stream: calls=%llu waves=%llu H2D=%.3f GiB RAM-staging=%.3f GiB\n",
                (unsigned long long) calls, (unsigned long long) waves,
                h2d_bytes / double(1ull << 30), staged_bytes / double(1ull << 30));
        }
    }
};

static std::mutex moe_stream_mutex;
static std::unordered_map<ggml_backend_cuda_context *, std::unique_ptr<moe_stream_state>> moe_stream_states;

static moe_stream_state & moe_stream_get_state(ggml_backend_cuda_context & ctx) {
    std::lock_guard<std::mutex> lock(moe_stream_mutex);
    auto & state = moe_stream_states[&ctx];
    if (!state) { state.reset(new moe_stream_state(ctx.device)); }
    return *state;
}
} // namespace

bool ggml_cuda_moe_stream_supported(const ggml_tensor * op, const int cc) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(op); GGML_UNUSED(cc);
    return false;
#else
    const auto & cfg = moe_stream_config();
    if (!cfg.enabled || (cc != GGML_CUDA_CC_VOLTA && cc != GGML_CUDA_CC_TURING) ||
        op->op != GGML_OP_MUL_MAT_ID || op->ne[2] < cfg.min_tokens) { return false; }
    const auto * w = op->src[0];
    const auto * x = op->src[1];
    const auto * ids = op->src[2];
    if (!w || !x || !ids || !w->buffer || w->view_src || !ggml_backend_buffer_is_host(w->buffer) ||
        ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
        !ggml_is_contiguous(w) || w->ne[3] != 1 || x->ne[3] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        x->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
        w->ne[1] % 128 != 0 || w->ne[2] < 2 || w->ne[2] > moe_stream_max_experts ||
        ids->nb[0] != sizeof(int32_t) || x->nb[2] % x->nb[1] || op->nb[2] % op->nb[1] ||
        w->nb[2] + moe_stream_padding > cfg.bytes / 2) { return false; }
    switch (w->type) {
        case GGML_TYPE_Q2_K: case GGML_TYPE_Q3_K: case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K: case GGML_TYPE_Q6_K: case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1: case GGML_TYPE_Q5_0: case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0: case GGML_TYPE_IQ1_S: case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS: case GGML_TYPE_IQ2_S: case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S: case GGML_TYPE_IQ4_XS: case GGML_TYPE_IQ4_NL:
            return true;
        default: return false;
    }
#endif
}

void ggml_cuda_moe_stream_release(ggml_backend_cuda_context & ctx) {
    std::lock_guard<std::mutex> lock(moe_stream_mutex);
    moe_stream_states.erase(&ctx);
}

static __global__ void moe_stream_count_rows(
        const ggml_cuda_mm_id_tile_spec * tiles, int ntj, int32_t * counts) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < ntj) {
        const auto tile = tiles[i];
        if (tile.col_high > tile.col_low) {
            atomicAdd(counts + tile.expert, tile.col_high - tile.col_low);
        }
    }
}

static __global__ void moe_stream_make_tiles(
        const ggml_cuda_mm_id_tile_spec * source, const int32_t * bounds,
        ggml_cuda_mm_id_tile_spec * result, int ntj, int first, int count, int tiles_per_expert, int J) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ntj) {
        return;
    }
    if (tiles_per_expert > 0) {
        const int expert = i / tiles_per_expert;
        const int low = bounds[first + expert] + (i % tiles_per_expert) * J;
        const int end = bounds[first + expert + 1];
        result[i] = {expert, min(low, end), min(low + J, end), 0};
    } else {
        auto tile = source[i];
        if (tile.expert >= first && tile.expert < first + count) {
            tile.expert -= first;
        } else {
            tile = {0, 0, 0, 0};
        }
        result[i] = tile;
    }
}

static void ggml_cuda_moe_stream_mmq(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                                    const mmq_args & original, cudaStream_t compute, ggml_prec prec_src1) {
    auto & state = moe_stream_get_state(ctx);
    const int n_experts = src0->ne[2];
    const size_t expert_bytes = src0->nb[2];
    const int group = std::min<int>(moe_stream_config().group,
        (state.slot_bytes - moe_stream_padding) / expert_bytes);
    GGML_ASSERT(group > 0 && original.ids_dst != nullptr);
    const bool copy_all = moe_stream_config().copy_all;
    ggml_cuda_pool_alloc<int32_t> bounds_device(ctx.pool(), n_experts + 1);
    if (!copy_all || moe_stream_config().trim_rows != 0) {
        moe_nvtx_range range("moe_metadata_wait");
        CUDA_CHECK(cudaMemsetAsync(bounds_device.get(), 0, (n_experts + 1) * sizeof(int32_t), compute));
        moe_stream_count_rows<<<(original.ntj + 255) / 256, 256, 0, compute>>>(
                original.tile_spec, original.ntj, bounds_device.get());
        CUDA_CHECK(cudaMemcpyAsync(state.bounds, bounds_device.get(), (n_experts + 1) * sizeof(int32_t),
            cudaMemcpyDeviceToHost, compute));
        CUDA_CHECK(cudaEventRecord(state.metadata, compute));
        CUDA_CHECK(cudaEventSynchronize(state.metadata));
        int32_t total = 0;
        for (int e = 0; e < n_experts; ++e) {
            const int32_t rows = state.bounds[e];
            state.bounds[e] = total;
            total += rows;
        }
        state.bounds[n_experts] = total;
        CUDA_CHECK(cudaMemcpyAsync(bounds_device.get(), state.bounds, (n_experts + 1) * sizeof(int32_t),
                cudaMemcpyHostToDevice, compute));
    }

    cudaPointerAttributes attributes{};
    const cudaError_t pointer_result = cudaPointerGetAttributes(&attributes, src0->data);
    bool pinned = false;
    if (pointer_result == cudaSuccess) {
        pinned = attributes.type == cudaMemoryTypeHost;
    } else if (pointer_result == cudaErrorInvalidValue) {
        (void) cudaGetLastError();
    } else {
        CUDA_CHECK(pointer_result);
    }

    ++state.calls;
    int wave = 0;
    for (int first = 0; first < n_experts; first += group) {
        const int count = std::min(group, n_experts - first);
        if (!copy_all && state.bounds[first] == state.bounds[first + count]) { continue; }
        int64_t max_rows = 0;
        if (moe_stream_config().trim_rows != 0) {
            for (int expert = first; expert < first + count; ++expert) {
                max_rows = std::max<int64_t>(max_rows, state.bounds[expert + 1] - state.bounds[expert]);
            }
            if (max_rows == 0) {
                continue;
            }
        }
        const int s = wave++ % 2;
        if (state.used[s]) {
            // GPU readers protect the device slot; DMA completion separately
            // protects the reusable pinned host staging slot.
            CUDA_CHECK(cudaStreamWaitEvent(state.copy, state.consumed[s], 0));
            if (!pinned) { CUDA_CHECK(cudaEventSynchronize(state.ready[s])); }
        }
        if (!pinned && !state.staging[s]) {
            CUDA_CHECK(cudaMallocHost(reinterpret_cast<void **>(&state.staging[s]), state.slot_bytes));
        }

        // Consecutive live experts are coalesced. Empty experts keep zero rows
        // in the original bounds map, so no token routing has to be repeated.
        char range_name[256];
        std::snprintf(range_name, sizeof(range_name), "moe_copy:%s:%d-%d", src0->name, first, first + count);
        {
        moe_nvtx_range range(range_name);
        int e = first;
        while (e < first + count) {
            if (!copy_all && state.bounds[e] == state.bounds[e + 1]) { ++e; continue; }
            const int begin = e++;
            while (e < first + count && (copy_all || state.bounds[e] != state.bounds[e + 1])) { ++e; }
            const size_t bytes = size_t(e - begin) * expert_bytes;
            const size_t dst_offset = size_t(begin - first) * expert_bytes;
            const char * source = static_cast<const char *>(src0->data) + size_t(begin) * expert_bytes;
            if (!pinned) {
                std::memcpy(state.staging[s] + dst_offset, source, bytes);
                source = state.staging[s] + dst_offset;
                state.staged_bytes += bytes;
            }
            CUDA_CHECK(cudaMemcpyAsync(state.weights[s] + dst_offset, source, bytes, cudaMemcpyHostToDevice, state.copy));
            // MMQ can read past a live run into an unused expert slot.
            CUDA_CHECK(cudaMemsetAsync(state.weights[s] + dst_offset + bytes, 0, moe_stream_padding, state.copy));
            state.h2d_bytes += bytes;
        }
        CUDA_CHECK(cudaMemsetAsync(state.weights[s] + size_t(count) * expert_bytes, 0, moe_stream_padding, state.copy));
        CUDA_CHECK(cudaEventRecord(state.ready[s], state.copy));
        CUDA_CHECK(cudaStreamWaitEvent(compute, state.ready[s], 0));
        }
        std::snprintf(range_name, sizeof(range_name), "moe_compute:%s:%d-%d", src0->name, first, first + count);
        moe_nvtx_range range(range_name);
        mmq_args args = original;
        args.x = state.weights[s];
        args.nchannels_x = count;
        args.nchannels_y = 1;
        int tiles_per_expert = 0;
        if (moe_stream_config().trim_rows != 0) {
            if (moe_stream_config().trim_rows == 2) {
                const int cc = ggml_cuda_info().devices[ctx.device].cc;
                const size_t smpbo = ggml_cuda_info().devices[ctx.device].smpbo;
                args.J_best = ggml_cuda_mmq_get_J_best(src0->type, std::min<int64_t>(original.J_best, max_rows),
                        ggml_cuda_mmq_needs_fallback(src0->ne[1]), cc, smpbo, prec_src1, nullptr);
                GGML_ASSERT(args.J_best > 0);
            }
            tiles_per_expert = (max_rows + args.J_best - 1) / args.J_best;
            args.ntj = count * tiles_per_expert;
        }
        ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> group_tiles(ctx.pool(), args.ntj);
        moe_stream_make_tiles<<<(args.ntj + 255) / 256, 256, 0, compute>>>(
                original.tile_spec, bounds_device.get(), group_tiles.get(), args.ntj,
                first, count, tiles_per_expert, args.J_best);
        args.tile_spec = group_tiles.get();
        ggml_cuda_mul_mat_q_switch_type(ctx, args, compute, prec_src1);
        CUDA_CHECK(cudaEventRecord(state.consumed[s], compute));
        state.used[s] = true;
        ++state.waves;
    }
}

#else
bool ggml_cuda_moe_stream_supported(const ggml_tensor * op, int cc) {
    GGML_UNUSED(op); GGML_UNUSED(cc);
    return false;
}
void ggml_cuda_moe_stream_release(ggml_backend_cuda_context & ctx) {
    GGML_UNUSED(ctx);
}
static void ggml_cuda_moe_stream_mmq(ggml_backend_cuda_context & ctx, const ggml_tensor * src0,
                                    const mmq_args & args, cudaStream_t stream, ggml_prec prec_src1) {
    GGML_UNUSED(ctx); GGML_UNUSED(src0); GGML_UNUSED(args); GGML_UNUSED(stream); GGML_UNUSED(prec_src1);
    GGML_ABORT("MoE host streaming is only implemented for NVIDIA SM70/SM75");
}
#endif

// overrides the src1 precision requested by the graph, "auto" keeps the requested one
static ggml_prec ggml_cuda_mmq_get_prec_env() {
    const char * env_c = getenv("GGML_CUDA_MMQ_PREC");
    if (env_c == nullptr) {
        return GGML_PREC_UNDEFINED;
    }
    std::string env_cpp = env_c;
    for (char & c : env_cpp) {
        c = std::tolower(c);
    }
    if (env_cpp == "q4") {
        return GGML_PREC_Q4;
    }
    if (env_cpp == "q8") {
        return GGML_PREC_Q8;
    }
    if (env_cpp != "auto") {
        GGML_LOG_WARN("%s: Unknown value for GGML_CUDA_MMQ_PREC: '%s'. Available: 'q4', 'q8', 'auto'.\n", __func__, env_cpp.c_str());
    }
    return GGML_PREC_UNDEFINED;
}

// GGML_CUDA_MMQ_PREC if set, else the src1 precision requested by the graph
static ggml_prec ggml_cuda_mmq_get_prec(const ggml_prec prec_requested) {
    static const ggml_prec prec_env = ggml_cuda_mmq_get_prec_env();
    return prec_env != GGML_PREC_UNDEFINED ? prec_env : prec_requested;
}

bool ggml_cuda_mmq_prec_src1_supported(const ggml_prec prec_requested) {
    const ggml_prec prec = ggml_cuda_mmq_get_prec(prec_requested);
    return prec == GGML_PREC_UNDEFINED || prec == GGML_PREC_Q8 || prec == GGML_PREC_Q4;
}

// src1 is quantized to Q8_1 unless the FP4 types can use 4-bit activations, in which case they
// default to the native W4A4 instructions on Blackwell.
ggml_prec ggml_cuda_mmq_get_prec_src1(const ggml_type type, const ggml_prec prec_requested, const int cc) {
    GGML_ASSERT(ggml_cuda_mmq_prec_src1_supported(prec_requested));
    const ggml_prec prec = ggml_cuda_mmq_get_prec(prec_requested);

    // Q4 only for the FP4 types on Blackwell
    const bool can_use_q4 = (type == GGML_TYPE_NVFP4 || type == GGML_TYPE_MXFP4) && blackwell_mma_available(cc);
    if (prec == GGML_PREC_Q8 || !can_use_q4) {
        return GGML_PREC_Q8;
    }
    return GGML_PREC_Q4;
}

// Tile width in ne11 (dense) / ne12 (MoE) direction with the fewest tiles that fits into shared memory, 0 if there is none.
static int ggml_cuda_mmq_get_J_best(
        const ggml_type type, const int64_t ncols, const bool fallback, const int cc, const size_t smpbo, const ggml_prec prec_src1,
        int * nthreads_best = nullptr) {
    int J_best        = 0;
    int ntiles_J_best = INT_MAX;

    for (int J = 8; J <= 128 && ntiles_J_best > 1; J += 8) {
        const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J, fallback, cc, prec_src1);
        if (config.type == GGML_TYPE_COUNT) {
            continue;
        }

        if (mmq_get_nbytes_shared(config, cc) > smpbo) {
            continue;
        }

        const int ntiles_x = (ncols + config.J - 1) / config.J;

        if (ntiles_x < ntiles_J_best) {
            J_best = J;
            if (nthreads_best) {
                *nthreads_best = config.nthreads;
            }
            ntiles_J_best = ntiles_x;
        }
    }
    return J_best;
}

void ggml_cuda_mul_mat_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    moe_nvtx_range op_range(src0->name);
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    // Fused gate/up/GLU: src0 is the up weight, dst the GLU output.
    // Fused scale (no gate): dst is the MUL_MAT whose attached weight scale is applied.
    const ggml_tensor * gate = fusion ? fusion->gate : nullptr;
    ggml_cuda_mm_fusion_args_device fusion_device = {};
    if (fusion) {
        GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias);
        // NVFP4 weight scales (only applied for NVFP4): one value per tensor, or one per expert with ids.
        for (const ggml_tensor * scale : { fusion->x_scale, fusion->gate_scale }) {
            GGML_ASSERT(!scale || (src0->type == GGML_TYPE_NVFP4 && scale->type == GGML_TYPE_F32 && ggml_is_contiguous(scale) &&
                ggml_nelements(scale) == (ids ? src0->ne[2] : 1)));
        }
        if (gate) {
            GGML_ASSERT(!fusion->x_scale == !fusion->gate_scale);
            GGML_ASSERT(gate->type == src0->type && ggml_are_same_shape(gate, src0) && ggml_are_same_stride(gate, src0));
            fusion_device.gate       = gate->data;
            fusion_device.gate_scale = fusion->gate_scale ? fusion->gate_scale->data : nullptr;
            fusion_device.glu_op     = fusion->glu_op;
            fusion_device.glu_limit  = fusion->glu_limit;
        } else {
            GGML_ASSERT(!fusion->gate_scale && fusion->x_scale);
        }
        fusion_device.x_scale = fusion->x_scale ? fusion->x_scale->data : nullptr;
    }

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const int    id    = ggml_cuda_get_device();
    const int    cc    = ggml_cuda_info().devices[id].cc;
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    const char  * src0_d = (const char  *) src0->data;
    void        *  dst_d =                  dst->data;

    // If src0 (or the fused gate weight) is a temporary compute buffer, clear any potential padding.
    for (const ggml_tensor * t : { src0, gate }) {
        if (t && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            const size_t size_data  = ggml_nbytes(t);
            const size_t size_alloc = ggml_backend_buffer_get_alloc_size(t->buffer, t);
            if (size_alloc > size_data) {
                GGML_ASSERT(ggml_is_contiguously_allocated(t));
                GGML_ASSERT(!t->view_src);
                CUDA_CHECK(cudaMemsetAsync((char *) t->data + size_data, 0, size_alloc - size_data, stream));
            }
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const bool fallback = ggml_cuda_mmq_needs_fallback(ne01);

    // With fusion dst can be the GLU output, not a MUL_MAT; the src1 precision requested by the fused MUL_MATs is in the fusion args.
    const ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(src0->type, fusion ? fusion->prec_src1 : ggml_prec_get_src(dst, 1), cc);

    const bool use_native_fp4 = prec_src1 == GGML_PREC_Q4;
    const size_t y_block_size       = use_native_fp4 ? sizeof(block_fp4_mmq) : sizeof(block_q8_1_mmq);
    const size_t y_values_per_block = use_native_fp4 ? QK_FP4_MMQ            : QK8_1_MMQ;

    int J_best        = 0;
    int nthreads_best = 0;
    int nstages_best  = 0;
    {
        int64_t ncols_opt = ne11;
        if (ids) {
            const int64_t n_expert_used = ids->ne[0];
            ncols_opt = ne12;

            // Each expert only sees ne12*n_expert_used/ne02 tokens on average.
            ncols_opt = (ne12*n_expert_used + ne02 - 1) / ne02;
            if (ne02 == 256 && n_expert_used == 8 && ne12 > 0 && ne12 <= 512 &&
                    (cc == GGML_CUDA_CC_VOLTA || cc == GGML_CUDA_CC_TURING)) {
                if (ne00 == 2048 && ne01 == 512) {
                    // Gate/up. AD-Q6_K-Q5_K uses Q5_K; the 21 GiB Turing quant uses Q4_K.
                    if (src0->type == GGML_TYPE_Q5_K) {
                        ncols_opt = ne12 <= 128 ? 8 : ne12 <= 256 ? 16 : 24;
                    } else if (src0->type == GGML_TYPE_Q4_K && cc == GGML_CUDA_CC_TURING && ne12 >= 384) {
                        ncols_opt = 24;
                    }
                } else if (ne00 == 512 && ne01 == 2048) {
                    // Down. AD-Q6_K-Q5_K uses Q6_K; the 21 GiB Turing quant uses Q5_K.
                    if (src0->type == GGML_TYPE_Q6_K) {
                        if (ne12 < 64) {
                            // Keep TG and unmeasured tiny appends on the generic J8 choice.
                            ncols_opt = 8;
                        } else if (ne12 <= 128) {
                            // At N=64 SM75 prefers J16, while SM70 still prefers J8.
                            ncols_opt = ne12 == 64 && cc == GGML_CUDA_CC_VOLTA ? 8 : 16;
                        } else if (ne12 <= 256) {
                            ncols_opt = 24;
                        } else {
                            ncols_opt = 48;
                        }
                    } else if (src0->type == GGML_TYPE_Q5_K && cc == GGML_CUDA_CC_TURING && ne12 >= 384) {
                        ncols_opt = 64;
                    }
                }
            }

            if (cc == GGML_CUDA_CC_BLACKWELL && !fallback && ncols_opt <= 16 &&
                    (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K)) {
                ncols_opt = ncols_opt <= 8 ? 16 : 32;
            }
        }

        // MoE: try a 2-stage config first, with tiles wider than the mean tokens per expert.
        auto get_config_pipe = [&](const int J) {
            const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(src0->type, J, fallback, cc, prec_src1, 2);
            return config.type != GGML_TYPE_COUNT && (size_t) ggml_cuda_mmq_kq_pipe_nbytes_shared(config) <= smpbo;
        };
        if (ids && !fallback && ne13 == 1 && ncols_opt >= GGML_CUDA_MMQ_KQ_PIPE_J_MIN && ncols_opt <= 128 &&
                get_config_pipe(GGML_PAD(ncols_opt, 8))) {
            for (int J = GGML_PAD(std::min<int64_t>(128, std::max(ncols_opt + 16, 3*ncols_opt/2)), 8); J >= 8; J -= 8) {
                if (!get_config_pipe(J)) {
                    continue;
                }
                const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(src0->type, J, fallback, cc, prec_src1, 2);
                if (ggml_cuda_mmq_moe_pipe_ok(config, fusion_device.gate != nullptr, src0->data, fusion_device.gate,
                        ne01, ne00, ne12*ids->ne[0], ne02, ggml_cuda_info().devices[id].nsm)) {
                    J_best        = J;
                    nthreads_best = config.nthreads;
                    nstages_best  = config.nstages;
                }
                break;
            }
        }
        if (nstages_best == 0) {
            J_best = ggml_cuda_mmq_get_J_best(src0->type, ncols_opt, fallback, cc, smpbo, prec_src1, &nthreads_best);
        }
        // Default to the measured Q8_0 MoE tile for this geometry only.
        if (ids && src0->type == GGML_TYPE_Q8_0 && ne02 == 256 && ids->ne[0] == 8 &&
                ne12 >= 32 && ne12 <= 1024 &&
                ((ne00 == 2048 && ne01 == 512) || (ne00 == 512 && ne01 == 2048)) &&
                (cc == GGML_CUDA_CC_VOLTA || cc == GGML_CUDA_CC_TURING)) {
            static const bool qwen4_tile32 = [] {
                const char * tile = std::getenv("LLAMA_QWEN4_Q8_MMQ_J");
                return !tile || !*tile || std::strcmp(tile, "32") == 0;
            }();
            if (qwen4_tile32) {
                constexpr int tile = 32;
                const auto config = ggml_cuda_mmq_get_config(src0->type, tile, fallback, cc, prec_src1);
                if (config.type != GGML_TYPE_COUNT && mmq_get_nbytes_shared(config, cc) <= smpbo) {
                    J_best = tile;
                    nthreads_best = config.nthreads;
                }
            }
        }
        // Experimental exact-geometry sweep. Only override an available tile;
        // the dispatch and workspace calculations below use the same J.
        if (ids && src0->type == GGML_TYPE_NVFP4 && ne02 == 128 && ids->ne[0] == 8 &&
                ne01 == 2304 && (ne00 == 2304 || ne00 == 1152) &&
                (cc == GGML_CUDA_CC_VOLTA || cc == GGML_CUDA_CC_TURING)) {
            static const char * tile_env = std::getenv("LLAMA_INKLING_NVFP4_MMQ_J");
            if (tile_env) {
                const int tile = std::atoi(tile_env);
                if (tile >= 8 && tile <= 128 && tile % 8 == 0) {
                    const auto config = ggml_cuda_mmq_get_config(src0->type, tile, fallback, cc, prec_src1);
                    if (config.type != GGML_TYPE_COUNT && mmq_get_nbytes_shared(config, cc) <= smpbo) {
                        J_best = tile;
                        nthreads_best = config.nthreads;
                    }
                }
            }
        }
    }
    GGML_ASSERT(J_best > 0);

    // A tile of size J can read in at most J - 1 extra columns.
    // For simplicity, round up the padding of a full tile to a multiple of the number of bytes that nthreads can load in parallel.
    const size_t src1_load_chunk_size = nthreads_best * sizeof(int);
    const size_t src1_q8_1_padding = ((J_best * sizeof(block_q8_1_mmq) + src1_load_chunk_size - 1) / src1_load_chunk_size)
        * src1_load_chunk_size;

    if (!ids) {
        const int ntj = (ne1 + J_best - 1) / J_best;

        const size_t nbytes_src1_q8_1 = ne13*ne12 * ne11*ne10_padded * y_block_size/y_values_per_block + src1_q8_1_padding;
        ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), nbytes_src1_q8_1);
        ggml_cuda_pool_alloc<float> src1_scale(ctx.pool());
        if (src0->type == GGML_TYPE_NVFP4 && use_native_fp4) {
            src1_scale.alloc(ne13*ne12*ne11 + J_best-1); // Needs to be padded for unconditional memory access.
        }

        {
            const int64_t s11 = src1->nb[1] / ts_src1;
            const int64_t s12 = src1->nb[2] / ts_src1;
            const int64_t s13 = src1->nb[3] / ts_src1;
            if (use_native_fp4) {
                static constexpr size_t align_float8 = 32;
                const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, align_float8);
                static_assert(sizeof(block_fp4_mmq) == 4 * sizeof(block_q8_1));
                quantize_mmq_fp4_cuda(src1->data, src1->type, nullptr, src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13, ne10_padded,
                                        ne11, ne12, ne13, stream);

            } else {
                quantize_mmq_q8_1_cuda(src1->data, src1->type, nullptr, src1_q8_1.get(), src0->type, ne10, s11, s12, s13, ne10_padded,
                                       ne11, ne12, ne13, stream);
            }
            CUDA_CHECK(cudaGetLastError());
        }

        // Stride depends on quantization format
        const int64_t s12 = use_native_fp4 ?
                                ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
        const int64_t s13 = ne12*s12;

        const mmq_args args = {
            src0_d, src0->type, (const int *) src1_q8_1.ptr, nullptr, nullptr, dst_d, dst->type,
            src0->type == GGML_TYPE_NVFP4 && use_native_fp4 ? src1_scale.ptr : nullptr,
            ne00, ne01, ne1, s01, ne11, s1,
            ne02, ne12, s02, s12, s2,
            ne03, ne13, s03, s13, s3,
            ntj, J_best, fusion_device};
        ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
        return;
    }

    GGML_ASSERT(ne13 == 1);
    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;
    GGML_ASSERT(ne1 == n_expert_used);

    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), ne_get_rows + J_best-1); // Needs to be padded for unconditional memory access.

    const int ntj = ggml_cuda_mm_ids_n_tiles(ne02, ne_get_rows, J_best);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), ntj);

    // gate/up activations are broadcast across experts (ne11 == 1): quantize each token once and
    // scatter to its slots. ids_src1 then holds the inverse map (token slot -> compact row).
    const bool dedup_bcast = ne11 == 1 && n_expert_used > 1;

    {
        GGML_ASSERT(ids->nb[0] == ggml_element_size(ids));
        const int si1  = ids->nb[1] / ggml_element_size(ids);
        const int sis1 = nb12 / nb11;

        ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), tile_spec.get(),
            ne02, ne12, n_expert_used, ne11, J_best, si1, sis1, /*write_inverse =*/ dedup_bcast, dst_d, ne0, s1, s2, dst->type, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    const size_t nbytes_src1_q8_1 = ne12*n_expert_used*ne10_padded * y_block_size/y_values_per_block + src1_q8_1_padding;
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), nbytes_src1_q8_1);
    ggml_cuda_pool_alloc<float> src1_scale(ctx.pool());
    if (src0->type == GGML_TYPE_NVFP4 && use_native_fp4) {
        src1_scale.alloc(ne12*n_expert_used + J_best-1); // Needs to be padded for unconditional memory access.
    }

    const int64_t ne11_flat = ne12*n_expert_used;
    const int64_t ne12_flat = 1;
    const int64_t ne13_flat = 1;

    {
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;

        if (use_native_fp4) {
            static constexpr size_t align_float8 = 32;
            const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, align_float8);
            if (dedup_bcast) {
                quantize_scatter_mmq_fp4_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10,
                                        /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
            } else {
                quantize_mmq_fp4_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13,
                                        ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
            }
        } else if (dedup_bcast) {
            quantize_scatter_mmq_q8_1_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src0->type, ne10,
                                    /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
        } else {
            quantize_mmq_q8_1_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src0->type, ne10, s11, s12, s13,
                                   ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    static_assert(QK_FP4_MMQ == 8 * QK_MXFP4, "QK_FP4_MMQ needs to be 8 * QK_MXFP4");
    const int64_t s12 = use_native_fp4 ? ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                         ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
    const int64_t s13 = ne12*s12;

    // Note that ne02 is used instead of ne12 because the number of y channels determines the z dimension of the CUDA grid.
    const mmq_args args = {
        src0_d, src0->type, (const int *) src1_q8_1.get(), ids_dst.get(), tile_spec.get(), dst_d, dst->type,
        src1_scale.ptr,
        ne00, ne01, ne_get_rows, s01, ne_get_rows, s1,
        ne02,    1, s02, s12, s2,
        ne03, ne13, s03, s13, s3,
        ntj, J_best, fusion_device, dst->op_params[0] == 0x4c464d51, nstages_best};

    if (!fusion && ggml_cuda_moe_stream_supported(dst, cc)) {
        ggml_cuda_moe_stream_mmq(ctx, src0, args, stream, prec_src1);
    } else {
        ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
    }
}

bool ggml_cuda_should_use_mmq(enum ggml_type type, int cc, int64_t ne11, int64_t n_experts,
                              const ggml_tensor * op) {
#ifdef GGML_CUDA_FORCE_CUBLAS
    return false;
#endif // GGML_CUDA_FORCE_CUBLAS

    bool mmq_supported;

    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
// -------------------------------------------------
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
// -------------------------------------------------
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
// -------------------------------------------------
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
            mmq_supported = true;
            break;
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
            // MMQ configs exist for NVIDIA only.
            mmq_supported = !GGML_CUDA_CC_IS_AMD(cc);
            break;
        default:
            mmq_supported = false;
            break;
    }

    if (!mmq_supported) {
        return false;
    }

    // MMQ tiles require at least 48 KiB per-block shared memory; fall back to BLAS otherwise.
    {
        const int    id    = ggml_cuda_get_device();
        const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
        if (smpbo < 48 * 1024) {
            return false;
        }
    }

#ifdef GGML_CUDA_FORCE_MMQ
    return true;
#endif //GGML_CUDA_FORCE_MMQ

    // sm_80: MMQ saturates earlier than cuBLAS.
    if (cc == GGML_CUDA_CC_AMPERE && n_experts == 0) {
        switch (type) {
            case GGML_TYPE_IQ2_XS:
            case GGML_TYPE_IQ2_S:
            case GGML_TYPE_TQ1_0:
                return ne11 < 192;
            case GGML_TYPE_Q1_0:
                return ne11 < 512;
            case GGML_TYPE_Q2_0:
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q4_1:
            case GGML_TYPE_Q5_0:
            case GGML_TYPE_Q5_1:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_IQ1_S:
            case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_IQ4_NL:
            case GGML_TYPE_TQ2_0:
                return ne11 < 384;
            default:
                return ne11 < 256;
        }
    }

    if (turing_mma_available(cc)) {
        // On physical sm_75, dense large-N quantized matmuls cross over to
        // dequantize->FP16 + cuBLAS. A matched sweep on RTX 2080 Ti puts the best
        // default around N=256; lower thresholds convert too many medium-size ops.
        // Keep routed-MoE and small-N/decode on MMQ. Do not change Ampere+ policy.
        if (cc == GGML_CUDA_CC_TURING && n_experts == 0) {
            // Qwen4 35B-A3B marks dense Q8_0 projections in build_lora_mm.
            const bool use_hint = type == GGML_TYPE_Q8_0 && op && op->op == GGML_OP_MUL_MAT &&
                                  op->op_params[14] == 2048;
            int64_t threshold = use_hint ? 2048 : 256;
            if (const char * env = getenv("GGML_CUDA_TURING_CUBLAS_MIN_BATCH")) {
                threshold = std::max<int64_t>(1, atoll(env));
            }
            if (ne11 >= threshold) {
                return false;
            }
        } else if (n_experts == 0 && (type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K)) {
            // Preserve the pre-existing opt-in crossover experiment on non-Turing
            // tensor-core NVIDIA devices.
            if (const char * env = getenv("GGML_CUDA_TURING_CUBLAS_MIN_BATCH")) {
                const int64_t threshold = std::max<int64_t>(1, atoll(env));
                if (ne11 >= threshold) {
                    return false;
                }
            }
        }
        return true;
    }

    if (ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_DP4A) {
        // for MoE, mmq is faster even without native dp4a
        // TODO: check if cards older than pascal might benefit from this as well
        return cc >= GGML_CUDA_CC_PASCAL && n_experts > 0;
    }

    if (cc == GGML_CUDA_CC_VOLTA && n_experts > 0) {
        const char * force = getenv("GGML_CUDA_VOLTA_FORCE_MMQ");
        if (force != nullptr && strcmp(force, "moe") == 0) {
            return true;
        }
    }

    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        return !fp16_mma_hardware_available(cc) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE || n_experts > 0;
    }

    if (amd_mfma_available(cc)) {
        // As of ROCM 7.0 rocblas/tensile performs very poorly on CDNA3 and hipblaslt (via ROCBLAS_USE_HIPBLASLT)
        // performs better but is currently suffering from a crash on this architecture.
        // TODO: Revisit when hipblaslt is fixed on CDNA3
        if (GGML_CUDA_CC_IS_CDNA3(cc)) {
            return true;
        }
        if (n_experts > 64 || ne11 <= 128) {
            return true;
        }
        if (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1) {
            return true;
        }
        if (ne11 <= 256 && (type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S)) {
            return true;
        }
        return false;
    }

    if (amd_wmma_available(cc)) {
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            // High expert counts are almost always better on MMQ due to
            //     the synchronization overhead in the cuBLAS/hipBLAS path:
            // https://github.com/ggml-org/llama.cpp/pull/18202
            if (n_experts >= 64) {
                return true;
            }

            // For some quantization types MMQ can have lower peak TOPS than hipBLAS
            //     so it's only faster for sufficiently small batch sizes:
            switch (type) {
                case GGML_TYPE_Q6_K:
                    return ne11 <= (GGML_CUDA_CC_IS_RDNA3_0(cc) ? 128 : 256);
                case GGML_TYPE_IQ2_XS:
                case GGML_TYPE_IQ2_S:
                    return GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc) || ne11 <= 128;
                default:
                    return true;
            }
        }

        // For RDNA4 MMQ is consistently faster than dequantization + hipBLAS:
        // https://github.com/ggml-org/llama.cpp/pull/18537#issuecomment-3706422301
        return true;
    }

    // gfx900 (Vega 10), gfx909, and gfx90c lack native dp4a, losing to dequant + hipBLAS
    // for dense matrices; keep MMQ only for MoE, where the
    // hipBLAS path is much slower.
    if (cc == GGML_CUDA_CC_VEGA || GGML_CUDA_CC_IS_GCN_APU(cc)) {
        return n_experts > 0;
    }

    // MUSA: the MMQ kernels compute wrong values on PH1 (MTT S5000).
    if (cc == GGML_CUDA_CC_PH1) {
        return false;
    }

    return (!GGML_CUDA_CC_IS_CDNA(cc)) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
}

bool ggml_cuda_mmq_fusion_is_efficient(
        const ggml_type type, const ggml_prec prec_requested, const int64_t nrows_x, const int64_t ncols, const int64_t nchannels, const int device) {
    const int    cc    = ggml_cuda_info().devices[device].cc;
    const int    nsm   = ggml_cuda_info().devices[device].nsm;
    const size_t smpbo = ggml_cuda_info().devices[device].smpbo;

    // Same tile width as ggml_cuda_mul_mat_q; the fused kernel has no fallback and writes I/2 output rows per tile.
    const bool      fallback  = false;
    const ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(type, prec_requested, cc);
    const int       J_best    = ggml_cuda_mmq_get_J_best(type, ncols, fallback, cc, smpbo, prec_src1);
    if (J_best == 0) {
        return false;
    }
    const int64_t nrows_tile = ggml_cuda_mmq_get_config(type, J_best, fallback, cc, prec_src1).I / 2;
    const int64_t ntiles     = (ncols + J_best - 1)/J_best * ((nrows_x + nrows_tile - 1)/nrows_tile) * nchannels;
    // Same condition as launch_mul_mat_q uses to run the stream-k kernel with one block per tile.
    const int64_t tiles_nwaves             = (ntiles + nsm - 1) / nsm;
    const int64_t tiles_efficiency_percent = 100 * ntiles / (nsm*tiles_nwaves);
    return tiles_efficiency_percent >= 90;
}
