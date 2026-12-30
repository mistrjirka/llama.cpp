#include "ggml-cuda.h"
#include "ggml-row-order.h"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-math.cuh"
#include "convert.cuh"
#include "inkling2.cuh"
#include "fusion.cuh"
#include "graph.cuh"
#include "norm.cuh"

#include <cstdlib>
#include <initializer_list>
#include <type_traits>

// the fused kernels keep the operation order of the unfused graph where it is cheap to do so,
// __fmul_rn/__fadd_rn stop the compiler from contracting a separate MUL and ADD into one FMA

// T: the type of gate, up and dst (float or nv_bfloat16), the math is F32
template <typename T>
static __global__ void situ(
        const T * gate, const T * up, T * dst, const int ne0, const int ne1, const int ne2, const int64_t nrows,
        const int64_t g_s1, const int64_t g_s2, const int64_t g_s3, const int64_t u_s1, const int64_t u_s2, const int64_t u_s3,
        const float s0, const float b0, const float s1, const float b1, const float s2, const float b2, const float s3, const float b3) {
    ggml_cuda_pdl_lc();
    const int i0 = blockIdx.x*blockDim.x + threadIdx.x;

    ggml_cuda_pdl_sync();
    if (i0 >= ne0) {
        return;
    }

    for (int64_t row = blockIdx.y; row < nrows; row += gridDim.y) {
        const int64_t i1 = row % ne1;
        const int64_t i2 = (row / ne1) % ne2;
        const int64_t i3 = row / ((int64_t) ne1*ne2);

        const float g = ggml_cuda_cast<float>(gate[i3*g_s3 + i2*g_s2 + i1*g_s1 + i0]);
        const float u = ggml_cuda_cast<float>(up  [i3*u_s3 + i2*u_s2 + i1*u_s1 + i0]);

        const float act = s1*tanhf(s0*g + b0) + b1;
        const float sig = 1.0f/(1.0f + expf(-g));
        const float lin = s3*tanhf(s2*u + b2) + b3;

        dst[row*ne0 + i0] = ggml_cuda_cast<T>(__fmul_rn(__fmul_rn(act, sig), lin));
    }
}

template <typename T>
static void situ_launch(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
        const float * s, const float * b, ggml_tensor * dst) {
    const int64_t ne0   = gate->ne[0];
    const int64_t nrows = ggml_nrows(gate);
    const size_t  ts    = sizeof(T);

    const int  block_size = 256;
    const dim3 grid((ne0 + block_size - 1)/block_size, std::min<int64_t>(nrows, 65535), 1);

    const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(situ<T>, params,
            (const T *) gate->data, (const T *) up->data, (T *) dst->data, (int) ne0, (int) gate->ne[1], (int) gate->ne[2], nrows,
            (int64_t) (gate->nb[1]/ts), (int64_t) (gate->nb[2]/ts), (int64_t) (gate->nb[3]/ts),
            (int64_t) (up->nb[1]/ts), (int64_t) (up->nb[2]/ts), (int64_t) (up->nb[3]/ts),
            s[0], b[0], s[1], b[1], s[2], b[2], s[3], b[3]);
}

void ggml_cuda_op_situ(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
        const float * s, const float * b, ggml_tensor * dst) {
    GGML_ASSERT(gate->type == GGML_TYPE_F32 || gate->type == GGML_TYPE_BF16);
    GGML_ASSERT(up->type == gate->type && dst->type == gate->type);
    GGML_ASSERT(gate->nb[0] == ggml_type_size(gate->type) && up->nb[0] == ggml_type_size(up->type) && ggml_is_contiguous(dst));
    GGML_ASSERT(ggml_are_same_shape(gate, up) && ggml_are_same_shape(gate, dst));

    if (gate->type == GGML_TYPE_BF16) {
        situ_launch<nv_bfloat16>(ctx, gate, up, s, b, dst);
    } else {
        situ_launch<float>(ctx, gate, up, s, b, dst);
    }
}

// one thread per (channel, run of tokens of one sequence). the last K columns of x stay in registers, right-aligned in
// M = GGML_CUDA_SHORT_CONV_MAX_K slots with zero weights in front, so K needs no template and the sums keep their order.
// a thread reads cur at a token before it writes dst there and never again, so dst may be cur itself when a thread has
// the whole sequence
template <bool has_dyn, bool has_res>
static __global__ void short_conv_f32(const ggml_cuda_short_conv_args a) {
    ggml_cuda_pdl_lc();
    constexpr int M = GGML_CUDA_SHORT_CONV_MAX_K;

    const int K  = a.K;
    const int K1 = K - 1;
    const int c  = blockIdx.x*blockDim.x + threadIdx.x;

    ggml_cuda_pdl_sync();
    if (c >= a.C) {
        return;
    }

    float w[M];
#pragma unroll
    for (int m = 0; m < M; ++m) {
        w[m] = m >= M - K ? a.w[c*K + m - (M - K)] : 0.0f;
    }

    const int n_runs = (a.Ts + a.run - 1)/a.run;
    for (int r = blockIdx.y; r < a.S*n_runs; r += gridDim.y) {
        const int s  = r / n_runs;
        const int t0 = (r - s*n_runs)*a.run;
        const int t1 = min(t0 + a.run, a.Ts);

        const float * pc = a.past + c*a.past_s1 + s*a.past_s2;
        const float * xc = a.cur + (int64_t) s*a.Ts*a.C + c;

        // x[M - K + k] is column ts + k of [past; cur^T]
        float x[M];
#pragma unroll
        for (int m = 0; m < M - 1; ++m) {
            const int j = t0 + m - (M - K);
            x[m] = j < 0 ? 0.0f : j < K1 ? pc[j] : xc[(int64_t) (j - K1)*a.C];
        }

        for (int ts = t0; ts < t1; ++ts) {
            const int64_t t = (int64_t) s*a.Ts + ts;

            x[M - 1] = xc[(int64_t) ts*a.C];

            float y = 0.0f;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                y += x[m]*w[m];
            }

            if constexpr (has_dyn) {
                const float * d = a.dyn + t*a.dyn_s1 + (c / (a.C / a.n_heads))*K;
#pragma unroll
                for (int lag = 0; lag < M; ++lag) {
                    if (lag < K) {
                        y = __fadd_rn(y, __fmul_rn(x[M - 1 - lag], d[lag]));
                    }
                }
            }

            float o = a.scale*__fadd_rn(x[M - 1], y) + a.bias;
            if constexpr (has_res) {
                o = __fadd_rn(a.res[t*a.C + c], o);
            }
            a.dst[t*a.C + c] = o;

#pragma unroll
            for (int m = 0; m < M - 1; ++m) {
                x[m] = x[m + 1];
            }

            // x now holds the K - 1 columns that end at token ts: the conv state of slot Ts - 1 - ts, if it is kept
            if (ts >= a.Ts - a.kw) {
                float * st = a.state + (a.Ts - 1 - ts)*a.state_slot_s + c*a.state_ch_s + s*a.state_seq_s;
#pragma unroll
                for (int m = 0; m < M - 1; ++m) {
                    if (m >= M - K) {
                        st[m - (M - K)] = x[m];
                    }
                }
            }
        }
    }
}

// A single decode token needs one shift of a four-tap history. Read
// the complete history before updating an in-place recurrent slot.
template<bool dynamic, bool residual>
static __device__ __forceinline__ float inkling_conv_value(const ggml_cuda_short_conv_args & a, int c) {
    const float * past = a.past + c*a.past_s1;
    const float x[4] = {past[0], past[1], past[2], a.cur[c]};
    float y = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        y += x[j]*a.w[4*c+j];
    }
    if constexpr (dynamic) {
        const float * taps = a.dyn + 4*(c/128);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            y = __fadd_rn(y, __fmul_rn(x[3-j], taps[j]));
        }
    }
    float o = a.scale*__fadd_rn(x[3], y) + a.bias;
    if constexpr (residual) { o = __fadd_rn(a.res[c], o); }
    float * state = a.state + c*a.state_ch_s;
#pragma unroll
    for (int j = 0; j < 3; ++j) { state[j] = x[j+1]; }
    return o;
}

template<bool dynamic, bool residual>
static __device__ __forceinline__ void inkling_conv_channel(const ggml_cuda_short_conv_args & a) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c < a.C) { a.dst[c] = inkling_conv_value<dynamic, residual>(a, c); }
}

template<bool dynamic, bool residual>
static __global__ void inkling_conv_step(const ggml_cuda_short_conv_args a) {
    inkling_conv_channel<dynamic, residual>(a);
}

void ggml_cuda_op_short_conv(ggml_backend_cuda_context & ctx, const ggml_cuda_short_conv_args & a) {
    GGML_ASSERT(a.K >= 2 && a.K <= GGML_CUDA_SHORT_CONV_MAX_K);

    const int  block_size = 128;
    const int  n_runs     = (a.Ts + a.run - 1)/a.run;
    const dim3 grid((a.C + block_size - 1)/block_size, std::min(a.S*n_runs, 65535), 1);

    const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, ctx.stream());
    if (a.K == 4 && a.Ts == 1 && a.S == 1 && a.kw == 1 &&
            (!a.dyn || a.C == 128*a.n_heads) &&
            ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_AMPERE_GA10X) {
        auto kernel = a.dyn ? (a.res ? inkling_conv_step<true, true> : inkling_conv_step<true, false>) :
                              (a.res ? inkling_conv_step<false, true> : inkling_conv_step<false, false>);
        ggml_cuda_kernel_launch(kernel, params, a);
        return;
    }
    if (a.dyn) {
        if (a.res) {
            ggml_cuda_kernel_launch(short_conv_f32<true, true>, params, a);
        } else {
            ggml_cuda_kernel_launch(short_conv_f32<true, false>, params, a);
        }
    } else {
        if (a.res) {
            ggml_cuda_kernel_launch(short_conv_f32<false, true>, params, a);
        } else {
            ggml_cuda_kernel_launch(short_conv_f32<false, false>, params, a);
        }
    }
}

// ggml_cuda_memcpy_1 is not used here: its __restrict__ pointers give read-only loads, which are not safe with PDL
template <int VEC, typename T>
static __device__ __forceinline__ void depth_mix_load(float (&v)[VEC], const T * x) {
    static_assert(VEC == 1 || VEC == 4, "depth_mix: VEC must be 1 or 4");
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, nv_bfloat16>, "depth_mix: T must be float or nv_bfloat16");
    if constexpr (VEC == 4 && std::is_same_v<T, float>) {
        const float4 x4 = *(const float4 *) x;
        v[0] = x4.x;
        v[1] = x4.y;
        v[2] = x4.z;
        v[3] = x4.w;
    } else if constexpr (VEC == 4) {
        __align__(8) nv_bfloat162 x4[2];
        *(uint2 *) x4 = *(const uint2 *) x;
        const float2 lo = ggml_cuda_cast<float2>(x4[0]);
        const float2 hi = ggml_cuda_cast<float2>(x4[1]);
        v[0] = lo.x;
        v[1] = lo.y;
        v[2] = hi.x;
        v[3] = hi.y;
    } else {
        v[0] = ggml_cuda_cast<float>(x[0]);
    }
}

template <int VEC, typename T>
static __device__ __forceinline__ void depth_mix_store(T * x, const float (&v)[VEC]) {
    static_assert(VEC == 1 || VEC == 4, "depth_mix: VEC must be 1 or 4");
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, nv_bfloat16>, "depth_mix: T must be float or nv_bfloat16");
    if constexpr (VEC == 4 && std::is_same_v<T, float>) {
        *(float4 *) x = make_float4(v[0], v[1], v[2], v[3]);
    } else if constexpr (VEC == 4) {
        const __align__(8) nv_bfloat16 x4[4] = {
            ggml_cuda_cast<nv_bfloat16>(v[0]), ggml_cuda_cast<nv_bfloat16>(v[1]), ggml_cuda_cast<nv_bfloat16>(v[2]), ggml_cuda_cast<nv_bfloat16>(v[3]) };
        *(uint2 *) x = *(const uint2 *) x4;
    } else {
        x[0] = ggml_cuda_cast<T>(v[0]);
    }
}

// one block per (query, token): the dot products of the B stack rows and of cur with the query, the softmax over the
// B + 1 rows and the weighted sum; the norm of cur is a scale of its dot product
// a thread takes VEC adjacent elements per access, VEC = 4 needs n % 4 == 0 and rows aligned to 4 elements
// T_in: the type of the stack and of cur, T_out: the type of dst (float or nv_bfloat16), the math is F32
template <int block_size, int VEC, typename T_in, typename T_out, int MAX = GGML_CUDA_DEPTH_MIX_MAX_ROWS, bool fixed_rows = false>
static __global__ void depth_mix(
        const T_in * stack, const T_in * cur, const float * query, T_out * dst, const int n, const int rows, const int Q,
        const int64_t stack_s1, const int64_t stack_s2, const int64_t cur_s1, const int64_t query_s1,
        const bool norm_cur, const float eps, const float scale) {
    ggml_cuda_pdl_lc();

    const int B = fixed_rows ? MAX : rows;
    constexpr int NW  = block_size/WARP_SIZE;

    const int q    = blockIdx.x;
    const int t    = blockIdx.y;
    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;

    const float * qv = query + q*query_s1;
    const T_in  * st = stack + t*stack_s2;
    const T_in  * xc = cur   + t*cur_s1;

    // [0, B): the stack rows, MAX: cur, MAX + 1: the sum of squares of cur
    float acc[MAX + 2];
#pragma unroll
    for (int r = 0; r < MAX + 2; ++r) {
        acc[r] = 0.0f;
    }

    ggml_cuda_pdl_sync();

    for (int i = tid*VEC; i < n; i += block_size*VEC) {
        float qi[VEC];
        depth_mix_load(qi, qv + i);
#pragma unroll
        for (int r = 0; r < MAX; ++r) {
            if (r < B) {
                float si[VEC];
                depth_mix_load(si, st + r*stack_s1 + i);
#pragma unroll
                for (int j = 0; j < VEC; ++j) {
                    acc[r] += si[j]*qi[j];
                }
            }
        }
        float xi[VEC];
        depth_mix_load(xi, xc + i);
#pragma unroll
        for (int j = 0; j < VEC; ++j) {
            acc[MAX]     += xi[j]*qi[j];
            acc[MAX + 1] += xi[j]*xi[j];
        }
    }

    __shared__ float s_acc[NW][MAX + 2];
#pragma unroll
    for (int r = 0; r < MAX + 2; ++r) {
        if (r < B || r >= MAX) {
            acc[r] = warp_reduce_sum(acc[r]);
            if (lane == 0) {
                s_acc[warp][r] = acc[r];
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < MAX + 2; ++r) {
        if (r < B || r >= MAX) {
            acc[r] = 0.0f;
#pragma unroll
            for (int w = 0; w < NW; ++w) {
                acc[r] += s_acc[w][r];
            }
        }
    }

    const float sc = norm_cur ? rsqrtf(acc[MAX + 1]/n + eps) : 1.0f;

    float mx = scale*(sc*acc[MAX]);
#pragma unroll
    for (int r = 0; r < MAX; ++r) {
        if (r < B) {
            acc[r] = scale*acc[r];
            mx = fmaxf(mx, acc[r]);
        }
    }

    float p_cur = expf(scale*(sc*acc[MAX]) - mx);
    float sum = 0.0f;
#pragma unroll
    for (int r = 0; r < MAX; ++r) {
        if (r < B) {
            acc[r] = expf(acc[r] - mx);
            sum += acc[r];
        }
    }
    sum += p_cur;

    const float inv = 1.0f/sum;
#pragma unroll
    for (int r = 0; r < MAX; ++r) {
        acc[r] *= inv;
    }
    p_cur *= inv*sc;

    for (int i = tid*VEC; i < n; i += block_size*VEC) {
        float o[VEC] = {0.0f};
#pragma unroll
        for (int r = 0; r < MAX; ++r) {
            if (r < B) {
                float si[VEC];
                depth_mix_load(si, st + r*stack_s1 + i);
#pragma unroll
                for (int j = 0; j < VEC; ++j) {
                    o[j] += acc[r]*si[j];
                }
            }
        }
        float xi[VEC];
        depth_mix_load(xi, xc + i);
#pragma unroll
        for (int j = 0; j < VEC; ++j) {
            o[j] += p_cur*xi[j];
        }

        // dst is [n, Q, T]
        depth_mix_store(dst + ((int64_t) t*Q + q)*n + i, o);
    }
}

template <typename T_in, typename T_out>
static void depth_mix_launch(ggml_backend_cuda_context & ctx, const ggml_tensor * stack, const ggml_tensor * cur,
        bool norm_cur, float eps, const ggml_tensor * query, float scale, ggml_tensor * dst) {
    const int64_t n = cur->ne[0];
    const int64_t B = stack->ne[1];
    const int64_t T = stack->ne[2];
    const int64_t Q = query->ne[1];

    const int  block_size = 192;
    const dim3 grid(Q, T, 1);

    // vector accesses of 4 elements: n, the row strides and the base addresses must be multiples of 4 elements
    const bool use_vec4 = n % 4 == 0 && (stack->nb[1] | stack->nb[2] | cur->nb[2]) % (4*sizeof(T_in)) == 0 && query->nb[1] % 16 == 0 &&
        ((uintptr_t) stack->data | (uintptr_t) cur->data) % (4*sizeof(T_in)) == 0 && (uintptr_t) query->data % 16 == 0 &&
        (uintptr_t) dst->data % (4*sizeof(T_out)) == 0;
    auto kernel = use_vec4 ? depth_mix<block_size, 4, T_in, T_out> : depth_mix<block_size, 1, T_in, T_out>;

    if constexpr (std::is_same_v<T_in, float> && std::is_same_v<T_out, float>) {
        if (use_vec4 && ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_AMPERE_GA10X) {
            // Single-token launches have only one or two blocks. Specialize the
            // live rows while keeping the same reduction tree and vector width.
            if (T == 1 && n == 2304) {
                switch (B) {
                    case 1: kernel = depth_mix<block_size, 4, T_in, T_out, 1, true>; break;
                    case 2: kernel = depth_mix<block_size, 4, T_in, T_out, 2, true>; break;
                    case 3: kernel = depth_mix<block_size, 4, T_in, T_out, 3, true>; break;
                    case 4: kernel = depth_mix<block_size, 4, T_in, T_out, 4>; break;
                }
            } else if (B <= 4) {
                kernel = depth_mix<block_size, 4, T_in, T_out, 4>;
            }
        }
    }

    const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(kernel, params,
            (const T_in *) stack->data, (const T_in *) cur->data, (const float *) query->data, (T_out *) dst->data,
            (int) n, (int) B, (int) Q,
            (int64_t) (stack->nb[1]/sizeof(T_in)), (int64_t) (stack->nb[2]/sizeof(T_in)),
            (int64_t) (cur->nb[2]/sizeof(T_in)), (int64_t) (query->nb[1]/sizeof(float)),
            norm_cur, eps, scale);
}

void ggml_cuda_op_depth_mix(ggml_backend_cuda_context & ctx, const ggml_tensor * stack, const ggml_tensor * cur,
        bool norm_cur, float eps, const ggml_tensor * query, float scale, ggml_tensor * dst) {
    const int64_t n = cur->ne[0];
    const int64_t B = stack->ne[1];
    const int64_t T = stack->ne[2];
    const int64_t Q = query->ne[1];

    GGML_ASSERT(B >= 1 && B <= GGML_CUDA_DEPTH_MIX_MAX_ROWS);
    GGML_ASSERT((stack->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) ||
                (stack->type == GGML_TYPE_BF16 && (dst->type == GGML_TYPE_BF16 || dst->type == GGML_TYPE_F32)));
    GGML_ASSERT(cur->type == stack->type && query->type == GGML_TYPE_F32);
    GGML_ASSERT(stack->nb[0] == ggml_type_size(stack->type) && cur->nb[0] == ggml_type_size(cur->type) && query->nb[0] == sizeof(float));
    GGML_ASSERT(ggml_is_contiguous(dst) && dst->ne[0] == n && dst->ne[1] == Q && dst->ne[2] == T);
    GGML_ASSERT(T <= 65535 && Q <= 65535);

    if (stack->type == GGML_TYPE_F32) {
        depth_mix_launch<float, float>(ctx, stack, cur, norm_cur, eps, query, scale, dst);
    } else if (dst->type == GGML_TYPE_BF16) {
        depth_mix_launch<nv_bfloat16, nv_bfloat16>(ctx, stack, cur, norm_cur, eps, query, scale, dst);
    } else {
        depth_mix_launch<nv_bfloat16, float>(ctx, stack, cur, norm_cur, eps, query, scale, dst);
    }
}

// one block per (rank row, token): the sums of squares of cur and msg and their dot products with the two halves of the row
template <int block_size, typename W, bool single>
static __device__ __forceinline__ void loop_ctrl_down_impl(
        const float * cur, const float * msg, const W * w, float * gate, const int n, const int64_t cur_s0, const int64_t cur_s1,
        const int64_t msg_s0, const int64_t msg_s1, const int64_t w_s1, const int64_t gate_s1, const float eps) {
    ggml_cuda_pdl_lc();
    const int r   = blockIdx.x;
    const int t   = single ? 0 : blockIdx.y;
    const int tid = threadIdx.x;

    const float * xc = cur + t*cur_s1;
    const float * xm = msg + t*msg_s1;
    const W * wr = w   + r*(single ? 4608 : w_s1);

    // the token 0 block prefetches the constant row into L2 while the previous kernel runs, one prefetch per 32 byte sector
    if (!single && t == 0) {
        for (int k = tid*8; k < 2*n; k += block_size*8) {
            ggml_cuda_prefetch_l2(wr + k);
        }
    }

    ggml_cuda_pdl_sync();

    float2 ss = make_float2(0.0f, 0.0f);
    float2 dd = make_float2(0.0f, 0.0f);
    // Neutrino decode uses nine full strips. Keep the sum order
    // and let the compiler issue independent strip loads together.
    const int width = single ? 2304 : n;
#pragma unroll (single ? 9 : 1)
    for (int i = tid; i < width; i += block_size) {
        const float c = xc[single ? i : i*cur_s0];
        const float m = xm[single ? i : i*msg_s0];
        ss.x += c*c;
        ss.y += m*m;
        dd.x += ggml_cuda_cast<float>(wr[i])*c;
        dd.y += ggml_cuda_cast<float>(wr[width + i])*m;
    }

    __shared__ float2 s_ss[32];
    __shared__ float2 s_dd[32];
    ss = block_reduce<block_reduce_method::SUM, block_size>(ss, s_ss);
    dd = block_reduce<block_reduce_method::SUM, block_size>(dd, s_dd);

    if (tid == 0) {
        gate[t*gate_s1 + r] = rsqrtf(ss.x/n + eps)*dd.x + rsqrtf(ss.y/n + eps)*dd.y;
    }
}

template <int block_size, typename W, bool single>
static __global__ void loop_ctrl_down_f32(
        const float * cur, const float * msg, const W * w, float * gate, const int n, const int64_t cur_s0, const int64_t cur_s1,
        const int64_t msg_s0, const int64_t msg_s1, const int64_t w_s1, const int64_t gate_s1, const float eps) {
    loop_ctrl_down_impl<block_size, W, single>(cur, msg, w, gate, n, cur_s0, cur_s1, msg_s0, msg_s1, w_s1, gate_s1, eps);
}

// one warp per (output channel, token): the gain and forget dot products over the rank and the combine
template <typename W, bool single>
static __device__ __forceinline__ void loop_ctrl_up_impl(
        const float * cur, const float * msg, const float * gate, const W * wg, const W * wf, float * dst,
        const int n, const int rank, const int64_t cur_s0, const int64_t cur_s1, const int64_t msg_s0, const int64_t msg_s1,
        const int64_t gate_s1, const int64_t wg_s1, const int64_t wf_s1, const int64_t dst_s1) {
    ggml_cuda_pdl_lc();
    const int i    = blockIdx.x*blockDim.y + threadIdx.y;
    const int t    = single ? 0 : blockIdx.y;
    const int lane = threadIdx.x;

    // the token 0 warps prefetch the constant weight rows into L2 while the down kernel runs, one prefetch per 32 byte sector
    if (!single && t == 0 && i < n) {
        for (int k = lane*8; k < rank; k += WARP_SIZE*8) {
            ggml_cuda_prefetch_l2(wg + i*wg_s1 + k);
            ggml_cuda_prefetch_l2(wf + i*wf_s1 + k);
        }
    }

    ggml_cuda_pdl_sync();
    if (i >= n) {
        return;
    }

    const float * gt = gate + t*gate_s1;
    const float   c  = cur[t*cur_s1 + i*(single ? 1 : cur_s0)];
    const float   m  = msg[t*msg_s1 + i*(single ? 1 : msg_s0)];

    float g = 0.0f;
    float f = 0.0f;
#pragma unroll (single ? 2 : 1)
    for (int k = lane; k < (single ? 64 : rank); k += WARP_SIZE) {
        const float x = gt[k];
        g += ggml_cuda_cast<float>(wg[i*(single ? 64 : wg_s1) + k])*x;
        f += ggml_cuda_cast<float>(wf[i*(single ? 64 : wf_s1) + k])*x;
    }
    g = warp_reduce_sum(g);
    f = warp_reduce_sum(f);

    if (lane == 0) {
        const float a = __fsub_rn(c, __fmul_rn(tanhf(f), c));
        dst[t*dst_s1 + i] = __fadd_rn(a, __fmul_rn(tanhf(g), m));
    }
}

template <typename W, bool single>
static __global__ void loop_ctrl_up_f32(
        const float * cur, const float * msg, const float * gate, const W * wg, const W * wf, float * dst,
        const int n, const int rank, const int64_t cur_s0, const int64_t cur_s1, const int64_t msg_s0, const int64_t msg_s1,
        const int64_t gate_s1, const int64_t wg_s1, const int64_t wf_s1, const int64_t dst_s1) {
    loop_ctrl_up_impl<W, single>(cur, msg, gate, wg, wf, dst, n, rank, cur_s0, cur_s1, msg_s0, msg_s1, gate_s1, wg_s1, wf_s1, dst_s1);
}

// the strides in elements between the channels and the tokens of x, which is [n, T] or [1, n, T]
static void loop_ctrl_strides(const ggml_tensor * x, const int64_t n, const int64_t T, int64_t & s0, int64_t & s1) {
    const int d = x->ne[0] == n && x->ne[1] == T ? 0 : 1;
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->ne[d] == n && x->ne[d + 1] == T && ggml_nelements(x) == n*T);
    GGML_ASSERT(x->nb[d] % sizeof(float) == 0 && x->nb[d + 1] % sizeof(float) == 0);
    s0 = x->nb[d]/sizeof(float);
    s1 = x->nb[d + 1]/sizeof(float);
}

template <typename W, typename D = W>
static void ggml_cuda_op_loop_ctrl_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * cur, const ggml_tensor * msg, float eps,
        const ggml_tensor * w_down, const ggml_tensor * w_gain, const ggml_tensor * w_forget, ggml_tensor * gate, ggml_tensor * dst) {
    const int64_t n    = dst->ne[0];
    const int64_t T    = dst->ne[1];
    const int64_t rank = w_down->ne[1];

    // cur and msg are [n, T] and may have a row stride
    GGML_ASSERT(cur->type == GGML_TYPE_F32 && cur->ne[0] == n && cur->ne[1] == T && cur->nb[0] == sizeof(float));
    GGML_ASSERT(msg->type == GGML_TYPE_F32 && msg->ne[0] == n && msg->ne[1] == T && msg->nb[0] == sizeof(float));
    GGML_ASSERT(gate->nb[0] == sizeof(float) && dst->nb[0] == sizeof(float));
    GGML_ASSERT(w_down->ne[0] == 2*n && w_gain->ne[0] == rank && w_forget->ne[0] == rank && w_gain->ne[1] == n && w_forget->ne[1] == n);
    GGML_ASSERT(T <= GGML_CUDA_LOOP_CTRL_MAX_TOKENS + (gate->op_params[ggml_single_row_order] == 1));

    int64_t cur_s0, cur_s1, msg_s0, msg_s1;
    loop_ctrl_strides(cur, n, T, cur_s0, cur_s1);
    loop_ctrl_strides(msg, n, T, msg_s0, msg_s1);

    cudaStream_t stream = ctx.stream();

    // SM86 cannot overlap these prefetches with the preceding kernel.
    const bool single = T == 1 && n == 2304 && rank == 64 && cur_s0 == 1 && msg_s0 == 1 &&
                        w_down->nb[1] == 4608*sizeof(D) && w_gain->nb[1] == 64*sizeof(W) &&
                        w_forget->nb[1] == 64*sizeof(W) &&
                        ggml_cuda_info().devices[ctx.device].cc == 860;

    {
        const int block_size = 256;
        const ggml_cuda_kernel_launch_params params(dim3(rank, T, 1), dim3(block_size, 1, 1), 0, stream);
        auto down = single ? loop_ctrl_down_f32<block_size, D, true> : loop_ctrl_down_f32<block_size, D, false>;
        ggml_cuda_kernel_launch(down, params,
                (const float *) cur->data, (const float *) msg->data, (const D *) w_down->data, (float *) gate->data, (int) n,
                cur_s0, cur_s1, msg_s0, msg_s1,
                (int64_t) (w_down->nb[1]/sizeof(D)), (int64_t) (gate->nb[1]/sizeof(float)), eps);
    }
    {
        const int rows_per_block = single ? 4 : 8;
        const ggml_cuda_kernel_launch_params params(dim3((n + rows_per_block - 1)/rows_per_block, T, 1), dim3(WARP_SIZE, rows_per_block, 1), 0, stream);
        auto up = single ? loop_ctrl_up_f32<W, true> : loop_ctrl_up_f32<W, false>;
        ggml_cuda_kernel_launch(up, params,
                (const float *) cur->data, (const float *) msg->data, (const float *) gate->data,
                (const W *) w_gain->data, (const W *) w_forget->data, (float *) dst->data, (int) n, (int) rank,
                cur_s0, cur_s1, msg_s0, msg_s1, (int64_t) (gate->nb[1]/sizeof(float)),
                (int64_t) (w_gain->nb[1]/sizeof(W)), (int64_t) (w_forget->nb[1]/sizeof(W)), (int64_t) (dst->nb[1]/sizeof(float)));
    }
}


void ggml_cuda_op_loop_ctrl(ggml_backend_cuda_context & ctx, const ggml_tensor * cur, const ggml_tensor * msg, float eps,
        const ggml_tensor * w_down, const ggml_tensor * w_gain, const ggml_tensor * w_forget, ggml_tensor * gate, ggml_tensor * dst) {
    GGML_ASSERT(w_gain->type == w_forget->type);
    if (w_down->type == GGML_TYPE_BF16 && w_gain->type == GGML_TYPE_F32) {
        ggml_cuda_op_loop_ctrl_impl<float, nv_bfloat16>(ctx, cur, msg, eps, w_down, w_gain, w_forget, gate, dst);
        return;
    }
    GGML_ASSERT(w_down->type == w_gain->type);
    if (w_down->type == GGML_TYPE_BF16) {
        ggml_cuda_op_loop_ctrl_impl<nv_bfloat16>(ctx, cur, msg, eps, w_down, w_gain, w_forget, gate, dst);
    } else {
        GGML_ASSERT(w_down->type == GGML_TYPE_F32);
        ggml_cuda_op_loop_ctrl_impl<float>(ctx, cur, msg, eps, w_down, w_gain, w_forget, gate, dst);
    }
}

// one thread per bias row j, keeping its K <= GGML_CUDA_REL_BIAS_MAX_K weights in registers; a block takes the columns in tiles of REL_BIAS_COLS
// the dot product is full FP32 in k order, while the unfused MUL_MAT may use TF32 in cuBLAS, so the result is not bit-identical
static constexpr int REL_BIAS_COLS = 8;

static __global__ void rel_bias_f32(const float * w, const float * r, const float * s, float * dst,
        const int K, const int nrows_w, const int nrows, const int64_t ncols) {
    __shared__ float r_tile[REL_BIAS_COLS][GGML_CUDA_REL_BIAS_MAX_K];
    __shared__ float s_tile[REL_BIAS_COLS];

    ggml_cuda_pdl_lc();
    const int j = blockIdx.x*blockDim.x + threadIdx.x;

    ggml_cuda_pdl_sync();
    float wj[GGML_CUDA_REL_BIAS_MAX_K];
#pragma unroll
    for (int k = 0; k < GGML_CUDA_REL_BIAS_MAX_K; ++k) {
        wj[k] = k < K && j < nrows_w ? w[(int64_t) j*K + k] : 0.0f;
    }

    for (int64_t c0 = (int64_t) blockIdx.y*REL_BIAS_COLS; c0 < ncols; c0 += (int64_t) gridDim.y*REL_BIAS_COLS) {
        const int nc = (int) min((int64_t) REL_BIAS_COLS, ncols - c0);

        __syncthreads();
        for (int t = threadIdx.x; t < nc*K; t += blockDim.x) {
            r_tile[t/K][t%K] = r[c0*K + t];
        }
        for (int t = threadIdx.x; t < nc; t += blockDim.x) {
            s_tile[t] = s[c0 + t];
        }
        __syncthreads();

        if (j >= nrows) {
            continue;
        }
        for (int c = 0; c < nc; ++c) {
            float acc = 0.0f;
#pragma unroll
            for (int k = 0; k < GGML_CUDA_REL_BIAS_MAX_K; ++k) {
                if (k < K) {
                    acc += wj[k]*r_tile[c][k];
                }
            }
            dst[(c0 + c)*nrows + j] = acc - s_tile[c];
        }
    }
}

// A full block handles 128 bias rows and 16 columns. The padded
// row has zero weights, so store its sink directly from the first
// block. Keep each dot in the same k order as rel_bias_f32.
static __global__ void inkling_prompt_bias(const float * w, const float * r, const float * s,
                                          float * dst, const int64_t ncols) {
    const int tid = threadIdx.x;
    const int row = blockIdx.x*128 + tid;
    __shared__ float features[16][16];
    __shared__ float sinks[16];
    float weight[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) { weight[k] = w[row*16 + k]; }
    for (int64_t col = blockIdx.y*16; col < ncols; col += gridDim.y*16) {
        __syncthreads();
        features[tid/16][tid%16] = r[col*16 + tid];
        features[8 + tid/16][tid%16] = r[col*16 + 128 + tid];
        if (tid < 16) { sinks[tid] = s[col + tid]; }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < 16; ++c) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < 16; ++k) { sum += weight[k]*features[c][k]; }
            dst[(col + c)*1025 + row] = sum - sinks[c];
        }
        if (blockIdx.x == 0 && tid < 16) {
            dst[(col + tid)*1025 + 1024] = 0.0f - sinks[tid];
        }
    }
}

void ggml_cuda_op_rel_bias(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * r, const ggml_tensor * s,
        ggml_tensor * dst) {
    GGML_ASSERT(w->type == GGML_TYPE_F32 && r->type == GGML_TYPE_F32 && s->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(w) && ggml_is_contiguous(r) && ggml_is_contiguous(s) && ggml_is_contiguous(dst));

    const int     K     = (int) w->ne[0];
    const int     nrows = (int) dst->ne[0];
    const int64_t ncols = ggml_nrows(dst);
    GGML_ASSERT(K <= GGML_CUDA_REL_BIAS_MAX_K && r->ne[0] == K && w->ne[1] <= nrows && ggml_nelements(s) == ncols);

    const int  block_size = 64;
    // grid.y at most the SM count, so with more column tiles than SMs a block reuses the weights in its registers across tiles
    const int  nsm        = ggml_cuda_info().devices[ctx.device].nsm;
    if (K == 16 && nrows == 1025 && w->ne[1] == 1024 && ncols >= 1024 && ncols % 16 == 0 &&
            ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_AMPERE_GA10X) {
        const ggml_cuda_kernel_launch_params params(dim3(8, nsm*2), dim3(128), 0, ctx.stream());
        ggml_cuda_kernel_launch(inkling_prompt_bias, params, (const float *) w->data,
                (const float *) r->data, (const float *) s->data, (float *) dst->data, ncols);
        return;
    }
    const dim3 grid((nrows + block_size - 1)/block_size, (unsigned) std::min<int64_t>((ncols + REL_BIAS_COLS - 1)/REL_BIAS_COLS, nsm), 1);

    const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(rel_bias_f32, params,
            (const float *) w->data, (const float *) r->data, (const float *) s->data, (float *) dst->data, K, (int) w->ne[1], nrows, ncols);
}

// a dimension of src broadcasts to dst if it is 1 or equal
static bool ggml_cuda_can_bcast_to(const ggml_tensor * src, const ggml_tensor * dst, int first_dim) {
    for (int d = first_dim; d < GGML_MAX_DIMS; ++d) {
        if (src->ne[d] != 1 && src->ne[d] != dst->ne[d]) {
            return false;
        }
    }
    return true;
}

// [MUL by a per-column weight] -> L2_NORM -> SCALE [-> MUL by a per-channel/sample factor]
static int ggml_cuda_try_fuse_l2_clip(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * node  = cgraph->nodes[i];
    const bool          has_w = node->op == GGML_OP_MUL;
    if (!has_w && node->op != GGML_OP_L2_NORM) {
        return 0;
    }

    const ggml_tensor * x = node->src[0];
    const ggml_tensor * w = has_w ? node->src[1] : nullptr;
    if (x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float)) {
        return 0;
    }
    if (has_w && (!ggml_are_same_shape(x, node) || w->type != GGML_TYPE_F32 || w->nb[0] != sizeof(float) ||
                  w->ne[0] != x->ne[0] || !ggml_cuda_can_bcast_to(w, x, 1))) {
        return 0;
    }

    for (const bool has_f : { true, false }) {
        ggml_op ops[4];
        int     n = 0;
        if (has_w) {
            ops[n++] = GGML_OP_MUL;
        }
        ops[n++] = GGML_OP_L2_NORM;
        ops[n++] = GGML_OP_SCALE;
        if (has_f) {
            ops[n++] = GGML_OP_MUL;
        }

        if (!ggml_can_fuse(cgraph, i, ops, n)) {
            continue;
        }

        const ggml_tensor * l2  = cgraph->nodes[i + n - (has_f ? 3 : 2)];
        const ggml_tensor * sc  = cgraph->nodes[i + n - (has_f ? 2 : 1)];
        ggml_tensor *       dst = cgraph->nodes[i + n - 1];
        const ggml_tensor * f   = nullptr;

        if (l2->type != GGML_TYPE_F32 || sc->type != GGML_TYPE_F32 || sc->src[0] != l2 || (has_w && l2->src[0] != node) ||
            !ggml_is_contiguous(dst)) {
            continue;
        }
        if (has_f) {
            f = dst->src[1];
            if (dst->src[0] != sc || f->type != GGML_TYPE_F32 || f->ne[0] != 1 || f->ne[1] != 1 || !ggml_cuda_can_bcast_to(f, dst, 2)) {
                continue;
            }
        }

        // a block reads its row before it writes it, so dst may be x itself but must not overlap it otherwise
        const bool x_in_place = x->data == dst->data && ggml_is_contiguous(x);
        if ((!x_in_place && ggml_cuda_tensors_overlap(x, dst)) || (w && ggml_cuda_tensors_overlap(w, dst)) ||
            (f && ggml_cuda_tensors_overlap(f, dst))) {
            continue;
        }

        ggml_cuda_op_l2_clip(*cuda_ctx, x, w, l2, sc, f, dst);
        return n - 1;
    }

    return 0;
}

// situ on the halves of a merged gate_up: SCALE -> TANH -> SCALE, SIGMOID, MUL, (up view) SCALE -> TANH -> SCALE, MUL
static int ggml_cuda_try_fuse_situ(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_VIEW,
        GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_MUL,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * gate = nd[0]->src[0];
    const ggml_tensor * up   = nd[5];

    const auto is_mul_of = [](const ggml_tensor * t, const ggml_tensor * a, const ggml_tensor * b) {
        return (t->src[0] == a && t->src[1] == b) || (t->src[0] == b && t->src[1] == a);
    };

    if (ggml_get_unary_op(nd[1]) != GGML_UNARY_OP_TANH || ggml_get_unary_op(nd[3]) != GGML_UNARY_OP_SIGMOID ||
        ggml_get_unary_op(nd[7]) != GGML_UNARY_OP_TANH ||
        nd[1]->src[0] != nd[0] || nd[2]->src[0] != nd[1] || nd[3]->src[0] != gate || !is_mul_of(nd[4], nd[2], nd[3]) ||
        nd[6]->src[0] != up || nd[7]->src[0] != nd[6] || nd[8]->src[0] != nd[7] || !is_mul_of(nd[9], nd[4], nd[8])) {
        return 0;
    }

    const ggml_type type = gate->type;
    if ((type != GGML_TYPE_F32 && type != GGML_TYPE_BF16) || up->type != type || gate->nb[0] != ggml_type_size(type) ||
        up->nb[0] != ggml_type_size(type) || !ggml_are_same_shape(gate, up) || !ggml_are_same_shape(gate, nd[9]) ||
        !ggml_is_contiguous(nd[9])) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (nd[k]->type != type) {
            return 0;
        }
    }

    // the up view is a view of a node outside the group, it is not part of the subgraph check
    const int     idxs[]   = { i, i + 1, i + 2, i + 3, i + 4, i + 6, i + 7, i + 8, i + 9 };
    const ggml_op ops_ext[] = { ops[0], ops[1], ops[2], ops[3], ops[4], ops[6], ops[7], ops[8], ops[9] };
    const int     out       = i + n - 1;
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, 9, ops_ext, &out, 1) || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &out, 1)) {
        return 0;
    }

    const float s[4] = {
        ggml_get_op_params_f32(nd[0], 0), ggml_get_op_params_f32(nd[2], 0), ggml_get_op_params_f32(nd[6], 0), ggml_get_op_params_f32(nd[8], 0),
    };
    const float b[4] = {
        ggml_get_op_params_f32(nd[0], 1), ggml_get_op_params_f32(nd[2], 1), ggml_get_op_params_f32(nd[6], 1), ggml_get_op_params_f32(nd[8], 1),
    };

    ggml_cuda_op_situ(*cuda_ctx, gate, up, s, b, nd[9]);
    return n - 1;
}

// depth mix: [RMS_NORM(cur)] -> CONCAT(stack, norm) -> [REPEAT(query)] -> MUL_MAT -> SOFT_MAX -> TRANSPOSE -> OUT_PROD,
// or with the weighted sum as a mul_mat over a transposed copy of the states, as for BF16 states:
// [RMS_NORM(cur)] -> CONCAT(stack, norm) -> TRANSPOSE -> CONT -> [REPEAT(query)] -> MUL_MAT -> SOFT_MAX -> MUL_MAT
int ggml_cuda_match_depth_mix(const ggml_cgraph * cgraph, int i, ggml_cuda_depth_mix_match & match) {
    const ggml_tensor * node     = cgraph->nodes[i];
    const bool          has_norm = node->op == GGML_OP_RMS_NORM;

    const int j = i + (has_norm ? 1 : 0);
    if (j + 1 >= cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * cc = cgraph->nodes[j];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 1 || (has_norm && cc->src[1] != node) ||
        (!has_norm && cc->src[1]->op != GGML_OP_RMS_NORM)) {
        return 0;
    }

    const bool is_mm = cgraph->nodes[j + 1]->op == GGML_OP_TRANSPOSE;
    const int  jr    = j + (is_mm ? 3 : 1);
    if (jr >= cgraph->n_nodes) {
        return 0;
    }
    const bool has_rep = cgraph->nodes[jr]->op == GGML_OP_REPEAT;

    ggml_op ops[8];
    int     n = 0;
    if (has_norm) {
        ops[n++] = GGML_OP_RMS_NORM;
    }
    ops[n++] = GGML_OP_CONCAT;
    if (is_mm) {
        ops[n++] = GGML_OP_TRANSPOSE;
        ops[n++] = GGML_OP_CONT;
    }
    if (has_rep) {
        ops[n++] = GGML_OP_REPEAT;
    }
    ops[n++] = GGML_OP_MUL_MAT;
    ops[n++] = GGML_OP_SOFT_MAX;
    if (is_mm) {
        ops[n++] = GGML_OP_MUL_MAT;
    } else {
        ops[n++] = GGML_OP_TRANSPOSE;
        ops[n++] = GGML_OP_OUT_PROD;
    }

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    const ggml_tensor * rep = has_rep ? cgraph->nodes[jr] : nullptr;
    const ggml_tensor * mm1 = cgraph->nodes[jr + (has_rep ? 1 : 0)];
    const ggml_tensor * sm  = cgraph->nodes[jr + (has_rep ? 2 : 1)];
    const ggml_tensor * tr  = cgraph->nodes[is_mm ? j + 1 : i + n - 2];
    const ggml_tensor * ct  = is_mm ? cgraph->nodes[j + 2] : nullptr;
    ggml_tensor *       op  = cgraph->nodes[i + n - 1];

    const ggml_tensor * stack = cc->src[0];
    const ggml_tensor * cur   = has_norm ? node->src[0] : cc->src[1];
    const ggml_tensor * query = has_rep ? rep->src[0] : mm1->src[1];

    const bool sum_ok = is_mm ?
        tr->src[0] == cc && ct->src[0] == tr && op->src[0] == ct && op->src[1] == sm && !ggml_get_src_scale(op, 0) && !ggml_get_src_scale(op, 1) :
        tr->src[0] == sm && op->src[0] == cc && op->src[1] == tr;
    if (!sum_ok || mm1->src[0] != cc || mm1->src[1] != (has_rep ? rep : query) || sm->src[0] != mm1 || sm->src[1] || sm->src[2] ||
        ggml_get_src_scale(mm1, 0) || ggml_get_src_scale(mm1, 1) || ggml_get_op_params_f32(sm, 1) != 0.0f) {
        return 0;
    }

    const int64_t ne = cur->ne[0];
    const int64_t T  = cur->ne[2];
    const int64_t B  = stack->ne[1];
    const int64_t Q  = query->ne[1];

    const ggml_type t_in = stack->type;
    if ((t_in != GGML_TYPE_F32 && t_in != GGML_TYPE_BF16) || cur->type != t_in || cc->type != t_in || (ct && ct->type != t_in)) {
        return 0;
    }
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ query, mm1, sm }) {
        if (t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    // there is no kernel for an F32 stack with a BF16 result
    if (op->type != GGML_TYPE_F32 && !(op->type == GGML_TYPE_BF16 && t_in == GGML_TYPE_BF16)) {
        return 0;
    }
    if (cur->nb[0] != ggml_type_size(t_in) || cur->ne[1] != 1 || cur->ne[3] != 1 || !ggml_is_contiguous(stack) ||
        stack->ne[0] != ne || stack->ne[2] != T || stack->ne[3] != 1 || B < 1 || B > GGML_CUDA_DEPTH_MIX_MAX_ROWS ||
        !ggml_is_contiguous(query) || query->ne[0] != ne || query->ne[2] != 1 || query->ne[3] != 1 || (!has_rep && T != 1) ||
        op->ne[0] != ne || op->ne[1] != Q || op->ne[2] != T || op->ne[3] != 1 || !ggml_is_contiguous(op)) {
        return 0;
    }

    const int out = i + n - 1;
    if (!ggml_can_fuse_subgraph(cgraph, i, n, ops, &out, 1)) {
        return 0;
    }

    match.stack    = stack;
    match.cur      = cur;
    match.query    = query;
    match.dst      = op;
    match.norm_cur = has_norm;
    match.eps      = has_norm ? ggml_get_op_params_f32(node, 0) : 0.0f;
    match.scale    = ggml_get_op_params_f32(sm, 0);
    return n;
}

static int ggml_cuda_try_fuse_depth_mix(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    ggml_cuda_depth_mix_match match;
    const int                 n   = ggml_cuda_match_depth_mix(cgraph, i, match);
    const int                 out = i + n - 1;
    if (n == 0 || !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &out, 1)) {
        return 0;
    }

    ggml_cuda_op_depth_mix(*cuda_ctx, match.stack, match.cur, match.norm_cur, match.eps, match.query, match.scale,
                           match.dst);
    return n - 1;
}

// loop controller: CONCAT(cur, msg) -> RMS_NORM -> RESHAPE -> MUL_MAT(down) -> MUL_MAT(forget) -> TANH -> MUL(cur) -> SUB(cur),
// MUL_MAT(gain) -> TANH -> MUL(msg) -> ADD; the CONCAT inputs are [n, 1, T] views of cur and msg, which may have a row stride
static int inkling_match_loop_ctrl(ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = {
        GGML_OP_CONCAT, GGML_OP_RMS_NORM, GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_SUB,
        GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    ggml_tensor ** nd = cgraph->nodes + i;

    const ggml_tensor * cc = nd[0];
    if (ggml_get_op_params_i32(cc, 0) != 1 || cc->src[0]->op != GGML_OP_VIEW || cc->src[1]->op != GGML_OP_VIEW) {
        return 0;
    }

    const ggml_tensor * cur  = cc->src[0]->src[0];
    const ggml_tensor * msg  = cc->src[1]->src[0];
    const ggml_tensor * down = nd[3];
    const ggml_tensor * wd   = down->src[0];
    const ggml_tensor * wf   = nd[4]->src[0];
    const ggml_tensor * wg   = nd[8]->src[0];
    ggml_tensor *       dst  = nd[11];

    if (nd[1]->src[0] != cc || nd[2]->src[0] != nd[1] || down->src[1] != nd[2] || nd[4]->src[1] != down ||
        ggml_get_unary_op(nd[5]) != GGML_UNARY_OP_TANH || nd[5]->src[0] != nd[4] ||
        nd[6]->src[0] != nd[5] || nd[6]->src[1] != cur || nd[7]->src[0] != cur || nd[7]->src[1] != nd[6] ||
        nd[8]->src[1] != down || ggml_get_unary_op(nd[9]) != GGML_UNARY_OP_TANH || nd[9]->src[0] != nd[8] ||
        nd[10]->src[0] != nd[9] || nd[10]->src[1] != msg || dst->src[0] != nd[7] || dst->src[1] != nd[10]) {
        return 0;
    }

    const int64_t ne   = cur->ne[0];
    const int64_t T    = cur->ne[1];
    const int64_t rank = wd->ne[1];

    // Eight guesses plus their anchor must use the same controller as
    // serial decode. Each token owns a separate block in grid dimension y.
    const int limit = GGML_CUDA_LOOP_CTRL_MAX_TOKENS + (down->op_params[ggml_single_row_order] == 1);
    if (T > limit || cur->nb[0] != sizeof(float) || msg->nb[0] != sizeof(float) || !ggml_are_same_shape(cur, msg) ||
        cur->ne[2] != 1 || cur->ne[3] != 1 || !ggml_are_same_shape(cur, dst) || !ggml_is_contiguous(dst) ||
        !ggml_is_contiguous(down) || down->ne[0] != rank || down->ne[1] != T) {
        return 0;
    }
    // the kernels read cur and msg, so the views must hold the same elements
    for (const ggml_tensor * v : { cc->src[0], cc->src[1] }) {
        const ggml_tensor * x = v->src[0];
        if (v->data != x->data || v->ne[0] != ne || v->ne[1] != 1 || v->ne[2] != T || v->nb[0] != x->nb[0] || v->nb[2] != x->nb[1]) {
            return 0;
        }
    }
    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ cur, msg, down, dst }) {
        if (t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    if ((wd->type != GGML_TYPE_F32 && wd->type != GGML_TYPE_BF16) || wf->type != wg->type ||
        (wg->type != wd->type && !(wd->type == GGML_TYPE_BF16 && wg->type == GGML_TYPE_F32))) {
        return 0;
    }
    for (const ggml_tensor * w : { wd, wf, wg }) {
        if (!ggml_is_contiguous(w) || w->ne[2] != 1 || w->ne[3] != 1) {
            return 0;
        }
    }
    if (wd->ne[0] != 2*ne || wf->ne[0] != rank || wg->ne[0] != rank || wf->ne[1] != ne || wg->ne[1] != ne) {
        return 0;
    }

    // dst may be cur when both are contiguous: both kernels read each element of cur before it is overwritten
    const bool in_place = ggml_is_contiguous(cur) && dst->data == cur->data;

    // the down product is written by the first kernel and read by the second, so the output must not overlap it
    // only dst may be cur, so down is checked without may_alias
    const int outs[] = { i + 3, i + n - 1 };
    if (!ggml_can_fuse_subgraph(cgraph, i, n, ops, outs, 2) ||
        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &outs[0], 1) ||
        !ggml_cuda_check_fusion_memory_ranges(cgraph, i, n, &outs[1], 1, in_place ? cur : nullptr) || ggml_cuda_tensors_overlap(dst, down)) {
        return 0;
    }

    return n - 1;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// The graph reuses the same rank-64 gate for Q, K and V. Keep the three
// gates and their unnormalized results separate until all inputs are read.
struct inkling_ctrl_branch {
    const float * cur;
    const float * msg;
    const nv_bfloat16 * down;
    const float * gain;
    const float * forget;
    const float4 * weight;
    float4 * dst;
    float eps;
    float norm_eps;
};

struct inkling_ctrl_three {
    inkling_ctrl_branch q, k, v;

    __device__ __forceinline__ inkling_ctrl_branch select() const {
        return blockIdx.z == 0 ? q : blockIdx.z == 1 ? k : v;
    }
};

static __global__ void inkling_down3(inkling_ctrl_three args, float * gates) {
    const auto a = args.select();
    loop_ctrl_down_impl<256, nv_bfloat16, true>(a.cur, a.msg, a.down, gates + 64*blockIdx.z,
            2304, 1, 0, 1, 0, 4608, 64, a.eps);
}

static __global__ void inkling_up3(inkling_ctrl_three args, const float * gates, float * rows) {
    const auto a = args.select();
    loop_ctrl_up_impl<float, true>(a.cur, a.msg, gates + 64*blockIdx.z, a.gain, a.forget, rows + 2304*blockIdx.z,
            2304, 64, 1, 0, 1, 0, 64, 64, 64, 2304);
}

static __global__ void inkling_norm3(inkling_ctrl_three args, const float4 * rows) {
    const auto a = args.select();
    const int i = threadIdx.x;
    const float4 v = rows[576*blockIdx.z + i];
    const float4 w = a.weight[i];
    float sum = v.x*v.x + v.y*v.y + v.z*v.z + v.w*v.w;
    __shared__ float partial[32];
    sum = block_reduce<block_reduce_method::SUM, 576>(sum, partial);
    const float scale = rsqrtf(sum / 2304 + a.norm_eps);
    a.dst[i] = make_float4((scale*v.x)*w.x, (scale*v.y)*w.y, (scale*v.z)*w.z, (scale*v.w)*w.w);
}

static int try_inkling_ctrl_three(ggml_backend_cuda_context * ctx, ggml_cgraph * graph, int i) {
    // Each branch has twelve controller nodes, two normalization nodes
    // and at least three input views between adjacent branches.
    if (i + 3*14 + 2*3 > graph->n_nodes || graph->nodes[i]->ne[2] != 1 ||
            ggml_cuda_info().devices[ctx->device].cc != GGML_CUDA_CC_AMPERE_GA10X ||
            !ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
    int j = i;
    inkling_ctrl_branch a[3];
    ggml_tensor * outputs[3];
    ggml_tensor * weights[3];
    for (int b = 0; b < 3; ++b) {
        // Only metadata views may separate the three independent branches.
        if (b) {
            const int start = j;
            while (j < graph->n_nodes && graph->nodes[j]->op == GGML_OP_VIEW && j-start < 4) { ++j; }
            if (j-start < 3 || !inkling_match_loop_ctrl(graph, j)) { return 0; }
        }
        if (j + 14 > graph->n_nodes || !ggml_node_has_n_uses(graph, j+3, 2) ||
                !ggml_node_has_n_uses(graph, j+11, 1) ||
                !ggml_can_fuse(graph, j+12, {GGML_OP_RMS_NORM, GGML_OP_MUL})) {
            return 0;
        }
        auto ** nd = graph->nodes + j;
        auto * cur = nd[0]->src[0]->src[0];
        auto * msg = nd[0]->src[1]->src[0];
        auto * down = nd[3]->src[0];
        auto * gain = nd[8]->src[0];
        auto * forget = nd[4]->src[0];
        auto * out = nd[13];
        auto * w = out->src[1];
        if (cur->ne[0] != 2304 || cur->ne[1] != 1 || down->ne[1] != 64 || down->type != GGML_TYPE_BF16 ||
                gain->type != GGML_TYPE_F32 || nd[12]->src[0] != nd[11] || out->src[0] != nd[12] ||
                !ggml_are_same_shape(cur, out) || !ggml_are_same_shape(w, out) ||
                !ggml_cuda_is_aligned(out, 16) || !ggml_cuda_is_aligned(w, 16) ||
                !ggml_is_contiguous(w) || !ggml_is_contiguous(out) || out->type != GGML_TYPE_F32 ||
                w->type != GGML_TYPE_F32 || nd[12]->type != GGML_TYPE_F32) {
            return 0;
        }
        for (int k = 0; k < b; ++k) {
            for (auto * input : {cur, msg, down, gain, forget, w, out}) {
                if (ggml_cuda_tensors_overlap(outputs[k], input)) { return 0; }
            }
        }
        outputs[b] = out;
        weights[b] = w;
        a[b] = {(const float *) cur->data, (const float *) msg->data, (const nv_bfloat16 *) down->data,
                (const float *) gain->data, (const float *) forget->data, (const float4 *) w->data,
                (float4 *) out->data, ggml_get_op_params_f32(nd[1], 0), ggml_get_op_params_f32(nd[12], 0)};
        j += 14;
    }
    for (auto * dst : outputs) {
        for (auto * weight : weights) {
            if (ggml_cuda_tensors_overlap(dst, weight)) { return 0; }
        }
    }
    const inkling_ctrl_three args = {a[0], a[1], a[2]};
    ggml_cuda_pool_alloc<float> tmp(ctx->pool(), 3*(64 + 2304));
    float * gates = tmp.get();
    float * rows = gates + 3*64;
    const ggml_cuda_kernel_launch_params down(dim3(64,1,3), dim3(256), 0, ctx->stream());
    const ggml_cuda_kernel_launch_params up(dim3(576,1,3), dim3(32,4), 0, ctx->stream());
    const ggml_cuda_kernel_launch_params norm(dim3(1,1,3), dim3(576), 0, ctx->stream());
    ggml_cuda_kernel_launch(inkling_down3, down, args, gates);
    ggml_cuda_kernel_launch(inkling_up3, up, args, (const float *) gates, rows);
    ggml_cuda_kernel_launch(inkling_norm3, norm, args, (const float4 *) rows);
    return j - i - 1;
}
#endif

static int ggml_cuda_try_fuse_loop_ctrl(ggml_backend_cuda_context * ctx, ggml_cgraph * graph, int i) {
    const int extra = inkling_match_loop_ctrl(graph, i);
    if (!extra) { return 0; }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (int n = try_inkling_ctrl_three(ctx, graph, i)) { return n; }
#endif
    auto ** nd = graph->nodes + i;
    ggml_cuda_op_loop_ctrl(*ctx, nd[0]->src[0]->src[0], nd[0]->src[1]->src[0], ggml_get_op_params_f32(nd[1], 0),
            nd[3]->src[0], nd[8]->src[0], nd[4]->src[0], nd[3], nd[11]);
    return extra;
}

// short conv: CONCAT(past, cur^T) -> the state store -> SSM_CONV -> RESHAPE -> [taps] -> ADD(cur) -> SCALE [-> ADD]
// each tap: VIEW(x) -> TRANSPOSE -> CONT -> RESHAPE, [RESHAPE(dyn)], VIEW(dyn) -> MUL -> RESHAPE -> ADD
static int inkling_match_short_conv(ggml_cgraph * cgraph, int i, ggml_cuda_short_conv_args & args, float ** edges = nullptr) {
    // the subgraph nodes: 5 for the concat, state store and conv, 7 per tap, 3 for the adds and the scale
    constexpr int MAX_NODES = 8 + 7*GGML_CUDA_SHORT_CONV_MAX_K;

    const ggml_tensor * cc = cgraph->nodes[i];
    if (cc->op != GGML_OP_CONCAT || ggml_get_op_params_i32(cc, 0) != 0 || i + 8 > cgraph->n_nodes) {
        return 0;
    }

    const ggml_tensor * past = cc->src[0];
    const ggml_tensor * xin  = cc->src[1];

    if (cc->type != GGML_TYPE_F32 || past->type != GGML_TYPE_F32 || past->nb[0] != sizeof(float) || cc->ne[3] != 1 ||
        !ggml_is_contiguous(cc) || xin->op != GGML_OP_TRANSPOSE || xin->src[0]->op != GGML_OP_RESHAPE) {
        return 0;
    }

    const int64_t K1 = past->ne[0];
    const int64_t C  = cc->ne[1];
    const int64_t S  = cc->ne[2];
    const int64_t Ts = cc->ne[0] - K1;
    const int64_t K  = K1 + 1;

    const ggml_tensor * cur = xin->src[0]->src[0];
    if (K < 2 || K > GGML_CUDA_SHORT_CONV_MAX_K || Ts < 1 || past->ne[1] != C || past->ne[2] != S || xin->ne[0] != Ts ||
        cur->type != GGML_TYPE_F32 || !ggml_is_contiguous(cur) || cur->ne[0] != C || ggml_nelements(cur) != C*Ts*S) {
        return 0;
    }

    int     idxs[MAX_NODES];
    ggml_op ops[MAX_NODES];
    int     n_sub = 0;
    auto    add_node = [&](int k) {
        idxs[n_sub] = k;
        ops[n_sub]  = cgraph->nodes[k]->op;
        n_sub++;
    };

    int k = i;
    add_node(k++);

    // the state store: the last K - 1 columns of x copied to the cell of each sequence (VIEW, VIEW, CPY), or with rollback
    // slots the windows that end at the last kw tokens set into slots kw - 1 .. 0 (VIEW, ARANGE, SCALE, CPY, VIEW, VIEW, SET_ROWS)
    const ggml_tensor * cell    = nullptr;
    int                 st_idx  = -1;
    int64_t             kw      = 1;
    int64_t             slot_s  = 0;
    int64_t             ch_s    = K1;
    int64_t             seq_s   = 0;
    if (cgraph->nodes[k + 1]->op == GGML_OP_ARANGE) {
        if (k + 7 > cgraph->n_nodes) {
            return 0;
        }
        const ggml_tensor * win = cgraph->nodes[k];
        const ggml_tensor * ar  = cgraph->nodes[k + 1];
        const ggml_tensor * sb  = cgraph->nodes[k + 2];
        const ggml_tensor * cs  = cgraph->nodes[k + 3];
        const ggml_tensor * ord = cgraph->nodes[k + 4];
        const ggml_tensor * sl  = cgraph->nodes[k + 5];
        const ggml_tensor * sr  = cgraph->nodes[k + 6];

        const int64_t n_slots = ar->ne[0];
        kw = ord->ne[0];

        // the slot order {n_slots - 1, ..., 0}, its last kw entries
        if (win->op != GGML_OP_VIEW || sb->op != GGML_OP_SCALE || cs->op != GGML_OP_CPY || ord->op != GGML_OP_VIEW ||
            sl->op != GGML_OP_VIEW || sr->op != GGML_OP_SET_ROWS ||
            ggml_get_op_params_f32(ar, 0) != 0.0f || ggml_get_op_params_f32(ar, 2) != 1.0f || sb->src[0] != ar ||
            ggml_get_op_params_f32(sb, 0) != -1.0f || ggml_get_op_params_f32(sb, 1) != (float) (n_slots - 1) ||
            cs->src[0] != sb || cs->type != GGML_TYPE_I32 || ord->view_src != cs ||
            ord->view_offs != (size_t) (n_slots - kw)*sizeof(int32_t) || kw < 1 || kw > n_slots || kw > Ts) {
            return 0;
        }
        // window w is x[Ts - (kw - 1) + w, +K - 1) of each channel
        if (win->view_src != cc || win->ne[0] != K1 || win->ne[1] != kw || win->ne[2] != C || win->ne[3] != S ||
            win->nb[0] != sizeof(float) || win->nb[1] != sizeof(float) || win->nb[2] != cc->nb[1] || win->nb[3] != cc->nb[2] ||
            win->view_offs != (size_t) (Ts - (kw - 1))*sizeof(float)) {
            return 0;
        }
        // SET_ROWS: src[0] the rows, src[1] the indices, src[2] the destination
        if (sr->src[0] != win || sr->src[1] != ord || sr->src[2] != sl || sl->type != GGML_TYPE_F32 || sl->nb[0] != sizeof(float) ||
            sl->ne[0] != K1 || sl->ne[1] != n_slots || sl->ne[2] != C || sl->ne[3] != S) {
            return 0;
        }
        // the slot order is a constant the kernel does not need; the cast is its own src[1], so its uses are checked here
        if (ggml_node_get_use_count(cgraph, k + 1) != 1 || ggml_node_get_use_count(cgraph, k + 2) != 1 ||
            ggml_node_get_use_count(cgraph, k + 3) != 1 + (cs->src[1] == cs ? 1 : 0) || ggml_node_get_use_count(cgraph, k + 4) != 1) {
            return 0;
        }
        cell   = sl;
        st_idx = k + 6;
        slot_s = sl->nb[1]/sizeof(float);
        ch_s   = sl->nb[2]/sizeof(float);
        seq_s  = sl->nb[3]/sizeof(float);
        add_node(k);     // windows
        add_node(k + 6); // set_rows, the slots are a view of the state outside the group
        k += 7;
    } else {
        const ggml_tensor * tail = cgraph->nodes[k];
        const ggml_tensor * cpy  = cgraph->nodes[k + 2];
        cell = cgraph->nodes[k + 1];
        if (tail->op != GGML_OP_VIEW || cell->op != GGML_OP_VIEW || cpy->op != GGML_OP_CPY ||
            tail->view_src != cc || tail->view_offs != (size_t) Ts*sizeof(float) || tail->ne[0] != K1 || tail->ne[1] != C ||
            tail->ne[2] != S || tail->nb[1] != cc->nb[1] || tail->nb[2] != cc->nb[2] || cpy->src[0] != tail || cpy->src[1] != cell ||
            cell->type != GGML_TYPE_F32 || cell->nb[0] != sizeof(float) || cell->ne[0] != K1*C || ggml_nrows(cell) != S ||
            ggml_get_op_params_i32(cpy, 0) != 0) {
            return 0;
        }
        st_idx = k + 2;
        seq_s  = cell->nb[1]/sizeof(float);
        add_node(k);     // tail
        add_node(k + 2); // cpy, the cell is a view of the state outside the group
        k += 3;
    }
    const int cpy_idx = st_idx;

    if (k + 4 > cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * conv = cgraph->nodes[k];
    const ggml_tensor * w    = conv->src[1];
    const ggml_tensor * out  = cgraph->nodes[k + 1];
    if (conv->op != GGML_OP_SSM_CONV || conv->src[0] != cc || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
        w->ne[0] != K || w->ne[1] != C || out->op != GGML_OP_RESHAPE || out->src[0] != conv || out->ne[0] != C || out->ne[1] != Ts*S) {
        return 0;
    }
    add_node(k);
    add_node(k + 1);
    k += 2;

    // the input-dependent taps, one per lag
    const ggml_tensor * dyn     = nullptr;
    int64_t             n_heads = 0;
    if (cgraph->nodes[k]->op == GGML_OP_VIEW && cgraph->nodes[k]->view_src == cc) {
        for (int64_t lag = 0; lag < K; ++lag) {
            if (k + 9 > cgraph->n_nodes) {
                return 0;
            }
            const ggml_tensor * win = cgraph->nodes[k];
            const ggml_tensor * tr  = cgraph->nodes[k + 1];
            const ggml_tensor * ct  = cgraph->nodes[k + 2];
            const ggml_tensor * wr  = cgraph->nodes[k + 3];
            if (win->op != GGML_OP_VIEW || tr->op != GGML_OP_TRANSPOSE || ct->op != GGML_OP_CONT || wr->op != GGML_OP_RESHAPE ||
                win->view_src != cc || win->view_offs != (size_t) (K1 - lag)*sizeof(float) || win->ne[0] != Ts || win->ne[1] != C ||
                win->ne[2] != S || win->nb[1] != cc->nb[1] || win->nb[2] != cc->nb[2] ||
                tr->src[0] != win || ct->src[0] != tr || wr->src[0] != ct) {
                return 0;
            }
            for (int m = 0; m < 4; ++m) {
                add_node(k + m);
            }
            k += 4;

            if (lag == 0) {
                const ggml_tensor * d3 = cgraph->nodes[k];
                if (d3->op != GGML_OP_RESHAPE || d3->ne[0] != K || d3->ne[2] != Ts*S) {
                    return 0;
                }
                dyn     = d3->src[0];
                n_heads = d3->ne[1];
                if (dyn->type != GGML_TYPE_F32 || !ggml_is_contiguous(dyn) || dyn->ne[0] != K*n_heads || n_heads < 1 || C % n_heads != 0) {
                    return 0;
                }
                k += 1; // a view of the taps input outside the group
            }

            const ggml_tensor * tap  = cgraph->nodes[k];
            const ggml_tensor * mul  = cgraph->nodes[k + 1];
            const ggml_tensor * term = cgraph->nodes[k + 2];
            const ggml_tensor * add  = cgraph->nodes[k + 3];
            if (tap->op != GGML_OP_VIEW || mul->op != GGML_OP_MUL || term->op != GGML_OP_RESHAPE || add->op != GGML_OP_ADD ||
                tap->view_src != dyn || tap->view_offs != dyn->view_offs + (size_t) lag*sizeof(float) || tap->ne[0] != 1 ||
                tap->ne[1] != n_heads || tap->nb[1] != dyn->nb[0]*K || tap->nb[2] != dyn->nb[1] ||
                wr->ne[0] != C/n_heads || wr->ne[1] != n_heads ||
                mul->src[0] != wr || mul->src[1] != tap || term->src[0] != mul || add->src[0] != out || add->src[1] != term) {
                return 0;
            }
            add_node(k + 1);
            add_node(k + 2);
            add_node(k + 3);
            k += 4;
            out = add;
        }
    }

    if (k + 2 > cgraph->n_nodes) {
        return 0;
    }
    const ggml_tensor * res_add = cgraph->nodes[k];
    ggml_tensor *       sc      = cgraph->nodes[k + 1];
    if (res_add->op != GGML_OP_ADD || sc->op != GGML_OP_SCALE || res_add->src[0] != cur || res_add->src[1] != out ||
        sc->src[0] != res_add || !ggml_is_contiguous(sc) || sc->type != GGML_TYPE_F32) {
        return 0;
    }
    add_node(k);
    add_node(k + 1);
    k += 2;

    // the residual add that follows the attention and FFN output convs
    ggml_tensor *       dst   = sc;
    const ggml_tensor * resid = nullptr;
    if (k < cgraph->n_nodes && cgraph->nodes[k]->op == GGML_OP_ADD &&
        (cgraph->nodes[k]->src[0] == sc || cgraph->nodes[k]->src[1] == sc)) {
        ggml_tensor *       add = cgraph->nodes[k];
        const ggml_tensor * r   = add->src[0] == sc ? add->src[1] : add->src[0];
        if (r != sc && r->type == GGML_TYPE_F32 && ggml_is_contiguous(r) && ggml_are_same_shape(r, sc) &&
            ggml_is_contiguous(add) && add->type == GGML_TYPE_F32) {
            int     outs[] = { cpy_idx, k };
            add_node(k);
            if (ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, 2)) {
                dst   = add;
                resid = r;
                k += 1;
            } else {
                n_sub--;
            }
        }
    }

    const int n      = k - i;
    const int outs[] = { cpy_idx, k - 1 };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, n_sub, ops, outs, 2)) {
        return 0;
    }

    // A residual may be overwritten at the same index after its read.
    // Overwriting the input also requires preserving the earlier samples.
    const bool cur_in_place = cur->data == dst->data;
    const bool one_run = cur_in_place || Ts <= 8;
    // The full input and its three preceding samples may both be
    // overwritten. Snapshot all tile boundaries on the same stream
    // before starting any output stores. Only use the concat buffer
    // if it is disjoint from all live inputs and both outputs.
    bool tiled = edges && Ts > 64 && Ts <= 8192 && K == 4 && S == 1 && kw == 1 && !dyn &&
                 (C == 1024 || C == 2304) && ch_s == 3 && past->nb[1] == 3*sizeof(float);
    if (tiled) {
        for (const ggml_tensor * src : { past, cur, w, resid, cell, (const ggml_tensor *) dst }) {
            if (src && ggml_cuda_tensors_overlap(cc, src)) { tiled = false; break; }
        }
    }
    if (cur_in_place && Ts > 64 && !tiled) { return 0; }
    // With one run the thread reads the old cell before updating it.
    // With multiple tiles the first launch saves the old cell instead.
    const bool past_is_cell = (one_run || tiled) && kw == 1 && past->data == cell->data &&
        past->nb[1] == (size_t) ch_s*sizeof(float) && past->nb[2] == (size_t) seq_s*sizeof(float);
    if ((!cur_in_place && ggml_cuda_tensors_overlap(cur, dst)) ||
        (resid && resid->data != dst->data && ggml_cuda_tensors_overlap(resid, dst)) ||
        ggml_cuda_tensors_overlap(cell, dst) || (resid && ggml_cuda_tensors_overlap(resid, cell))) {
        return 0;
    }
    for (const ggml_tensor * t : { cell, (const ggml_tensor *) dst }) {
        for (const ggml_tensor * src : { past, w, dyn }) {
            if (t == cell && src == past && past_is_cell) {
                continue;
            }
            if (src && ggml_cuda_tensors_overlap(t, src)) {
                return 0;
            }
        }
    }
    if (ggml_cuda_tensors_overlap(cell, cur)) {
        return 0;
    }

    if (tiled) { *edges = (float *) cc->data; }
    args.past         = (const float *) past->data;
    args.past_s1      = past->nb[1]/sizeof(float);
    args.past_s2      = past->nb[2]/sizeof(float);
    args.cur          = (const float *) cur->data;
    args.w            = (const float *) w->data;
    args.dyn          = dyn ? (const float *) dyn->data : nullptr;
    args.dyn_s1       = dyn ? dyn->nb[1]/sizeof(float) : 0;
    args.n_heads      = n_heads;
    args.res          = resid ? (const float *) resid->data : nullptr;
    args.dst          = (float *) dst->data;
    args.state        = (float *) cell->data;
    args.state_slot_s = slot_s;
    args.state_ch_s   = ch_s;
    args.state_seq_s  = seq_s;
    args.kw           = kw;
    args.run          = one_run ? Ts : 1;
    args.C            = C;
    args.K            = K;
    args.Ts           = Ts;
    args.S            = S;
    args.scale        = ggml_get_op_params_f32(sc, 0);
    args.bias         = ggml_get_op_params_f32(sc, 1);

    return n - 1;
}

// Two independent key/value convolutions can share a launch. Each block
// reads just one set of parameters, including its own recurrent state.
static __global__ void inkling_conv_pair(ggml_cuda_short_conv_args k, ggml_cuda_short_conv_args v) {
    if (blockIdx.y == 0) {
        inkling_conv_channel<false, false>(k);
    } else {
        inkling_conv_channel<false, false>(v);
    }
}

static bool inkling_pair_input(const ggml_cuda_short_conv_args & a) {
    return a.C == 1024 && a.K == 4 && a.Ts == 1 && a.S == 1 && a.kw == 1 && !a.dyn && !a.res &&
           a.past_s1 == 3 && a.state_ch_s == 3;
}

static bool inkling_conv_independent(const ggml_cuda_short_conv_args & a, const ggml_cuda_short_conv_args & b) {
    auto overlap = [](const float * x, size_t nx, const float * y, size_t ny) {
        return uintptr_t(x) < uintptr_t(y) + ny*sizeof(float) && uintptr_t(y) < uintptr_t(x) + nx*sizeof(float);
    };
    auto touches = [&](const float * x, size_t n) {
        return overlap(x, n, b.past, 3072) || overlap(x, n, b.cur, 1024) || overlap(x, n, b.w, 4096) ||
               overlap(x, n, b.dst, 1024) || overlap(x, n, b.state, 3072);
    };
    return !touches(a.dst, 1024) && !touches(a.state, 3072);
}

// Adjacent tiles share three input samples. Save only these boundaries
// before overwriting either the input vector or its recurrent state.
static constexpr int prompt_tile = 16;

static __global__ void inkling_save_edges(ggml_cuda_short_conv_args a, float * edges) {
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    const int t = blockIdx.y*prompt_tile;
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        edges[(blockIdx.y*3+j)*a.C+c] = t ? a.cur[(t-3+j)*a.C+c] : a.past[3*c+j];
    }
}

template<bool residual>
static __global__ void inkling_prompt_conv(ggml_cuda_short_conv_args a, const float * edges) {
    const int c = blockIdx.x*blockDim.x + threadIdx.x;
    const int t = blockIdx.y*prompt_tile;
    const float * edge = edges + blockIdx.y*3*a.C+c;
    float x0 = edge[0], x1 = edge[a.C], x2 = edge[2*a.C];
    const float * w = a.w + 4*c;
#pragma unroll 4
    for (int j = 0; j < prompt_tile; ++j) {
        if (t+j >= a.Ts) { break; }
        const int i = (t+j)*a.C+c;
        const float x3 = a.cur[i];
        float y = 0.0f;
        y += x0*w[0];
        y += x1*w[1];
        y += x2*w[2];
        y += x3*w[3];
        float o = a.scale*__fadd_rn(x3, y) + a.bias;
        if constexpr (residual) { o = __fadd_rn(a.res[i], o); }
        a.dst[i] = o;
        x0 = x1;
        x1 = x2;
        x2 = x3;
    }
    if (blockIdx.y + 1 == gridDim.y) {
        a.state[3*c] = x0;
        a.state[3*c+1] = x1;
        a.state[3*c+2] = x2;
    }
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
struct inkling_local_pair {
    ggml_cuda_short_conv_args k, v;
    ggml_tensor * key;
    ggml_tensor * value;
};

static int try_inkling_local_bias(ggml_backend_cuda_context * ctx, ggml_cgraph * graph, int i,
        const inkling_local_pair * pair = nullptr);
#endif

static int ggml_cuda_try_fuse_short_conv(ggml_backend_cuda_context * ctx, ggml_cgraph * graph, int i) {
    ggml_cuda_short_conv_args a = {};
    const bool tiled = ggml_cuda_info().devices[ctx->device].cc == GGML_CUDA_CC_AMPERE_GA10X &&
                       ctx->stream_context().concurrent_events.empty();
    float * edges = nullptr;
    const int n = inkling_match_short_conv(graph, i, a, tiled ? &edges : nullptr);
    if (!n) { return 0; }
    if (edges) {
        const dim3 grid(a.C/128, (a.Ts + prompt_tile-1)/prompt_tile);
        const ggml_cuda_kernel_launch_params params(grid, dim3(128), 0, ctx->stream());
        ggml_cuda_kernel_launch(inkling_save_edges, params, a, edges);
        auto kernel = a.res ? inkling_prompt_conv<true> : inkling_prompt_conv<false>;
        ggml_cuda_kernel_launch(kernel, params, a, (const float *) edges);
        return n;
    }
    const int j = i + n + 4;
    if (inkling_pair_input(a) && j < graph->n_nodes &&
            graph->nodes[j-3]->op == GGML_OP_VIEW && graph->nodes[j-2]->op == GGML_OP_RESHAPE &&
            graph->nodes[j-1]->op == GGML_OP_TRANSPOSE && graph->nodes[j]->op == GGML_OP_CONCAT &&
            (graph->nodes[j]->flags & GGML_TENSOR_FLAG_COMPUTE) &&
            ggml_cuda_info().devices[ctx->device].cc == GGML_CUDA_CC_AMPERE_GA10X &&
            ctx->stream_context().concurrent_events.empty()) {
        ggml_cuda_short_conv_args b = {};
        const int m = inkling_match_short_conv(graph, j, b);
        if (m && inkling_pair_input(b) && inkling_conv_independent(a,b) && inkling_conv_independent(b,a)) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            const int r = j + m + 2;
            if (r < graph->n_nodes && graph->nodes[r-1]->op == GGML_OP_RESHAPE &&
                    graph->nodes[r]->op == GGML_OP_MUL && graph->nodes[r]->src[0] == graph->nodes[r-1] &&
                    ggml_node_has_n_uses(graph, i+n, 1) && ggml_node_has_n_uses(graph, j+m, 1)) {
                const inkling_local_pair pair = {a, b, graph->nodes[i+n], graph->nodes[j+m]};
                if (int extra = try_inkling_local_bias(ctx, graph, r, &pair)) { return r + extra - i; }
            }
#endif
            const ggml_cuda_kernel_launch_params params(dim3(8,2), dim3(128), 0, ctx->stream());
            ggml_cuda_kernel_launch(inkling_conv_pair, params, a, b);
            return j + m - i;
        }
    }
    ggml_cuda_op_short_conv(*ctx, a);
    return n;
}

// relative-position bias: PAD (zero rows after w) -> MUL_MAT(pad, r) -> SUB(one value per column)
static int ggml_cuda_try_fuse_rel_bias(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    static constexpr ggml_op ops[] = { GGML_OP_PAD, GGML_OP_MUL_MAT, GGML_OP_SUB };
    const int out = i + 2;
    if (!ggml_can_fuse_subgraph(cgraph, i, 3, ops, &out, 1)) {
        return 0;
    }

    const ggml_tensor * pad = cgraph->nodes[i];
    const ggml_tensor * mm  = cgraph->nodes[i + 1];
    ggml_tensor *       dst = cgraph->nodes[i + 2];
    const ggml_tensor * w   = pad->src[0];
    const ggml_tensor * r   = mm->src[1];
    const ggml_tensor * s   = dst->src[1];

    // accept only zero rows after w (rp1 >= 0, every other value 0); op params: lp0, rp0, lp1, rp1, lp2, rp2, lp3, rp3, circular
    for (int p = 0; p < 9; ++p) {
        const int32_t v = ggml_get_op_params_i32(pad, p);
        if (p == 3 ? v < 0 : v != 0) {
            return 0;
        }
    }
    // the chain must be pad -> mm -> dst with r and s from outside it, because the kernel never writes the PAD or MUL_MAT results
    if (mm->src[0] != pad || dst->src[0] != mm || r == pad || s == pad || s == mm ||
        ggml_get_src_scale(mm, 0) || ggml_get_src_scale(mm, 1) || ggml_is_empty(dst)) {
        return 0;
    }
    if (w->type != GGML_TYPE_F32 || r->type != GGML_TYPE_F32 || s->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(r) || !ggml_is_contiguous(s) || !ggml_is_contiguous(dst) ||
        w->ne[2] != 1 || w->ne[3] != 1 || w->ne[0] > GGML_CUDA_REL_BIAS_MAX_K ||
        s->ne[0] != 1 || s->ne[1] != dst->ne[1] || s->ne[2] != dst->ne[2] || s->ne[3] != dst->ne[3]) {
        return 0;
    }
    // the kernel indexes the rows with int, rounded up to its 64-thread blocks
    if (dst->ne[0] > INT32_MAX - 64) {
        return 0;
    }
    if (ggml_cuda_tensors_overlap(w, dst) || ggml_cuda_tensors_overlap(r, dst) || ggml_cuda_tensors_overlap(s, dst)) {
        return 0;
    }

    ggml_cuda_op_rel_bias(*cuda_ctx, w, r, s, dst);
    return 2;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// The local attention graph clips Q and K and normalizes V. Keep the original
// warp reductions and write K/V directly to their respective cache rows.
struct inkling_clip {
    const float * x;
    const float * w;
    int w_stride;
    float eps;
    float scale;
    float bias;

    template<int width, bool weighted>
    __device__ void apply(int head, float (&v)[4]) const {
        const int lane = threadIdx.x;
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < (width + 31)/32; ++j) {
            const int col = lane + 32*j;
            float t = 0.0f;
            if (col < width) {
                t = x[head*width + col];
                if constexpr (weighted) { t *= w[head*w_stride + col]; }
                sum += t*t;
            }
            v[j] = t;
        }
        sum = block_reduce<block_reduce_method::SUM, 32>(sum, (float *) nullptr);
        const float inv = rsqrtf(fmaxf(sum, eps*eps));
#pragma unroll
        for (int j = 0; j < (width + 31)/32; ++j) {
            v[j] = scale*(inv*v[j]) + bias;
        }
    }
};

// For one token, compute the sixteen relative features in a warp and
// broadcast them directly to the lanes that form the distance biases.
template<int heads = 1>
static __device__ __forceinline__ void inkling_bias_tile(int head, int stripe, inkling_clip r,
        const float4 * weights, const float * sinks, float * dst) {
    const int col = stripe*128 + threadIdx.y*32 + threadIdx.x;
    float z[heads], sums[heads] = {};
#pragma unroll
    for (int h = 0; h < heads; ++h) {
        float data[4];
        r.apply<16, true>(head+h, data);
        z[h] = data[0];
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float4 w = weights[col*4 + j];
#pragma unroll
        for (int h = 0; h < heads; ++h) {
            sums[h] += w.x*__shfl_sync(0xffffffffu, z[h], 4*j);
            sums[h] += w.y*__shfl_sync(0xffffffffu, z[h], 4*j+1);
            sums[h] += w.z*__shfl_sync(0xffffffffu, z[h], 4*j+2);
            sums[h] += w.w*__shfl_sync(0xffffffffu, z[h], 4*j+3);
        }
    }
#pragma unroll
    for (int h = 0; h < heads; ++h) {
        dst[(head+h)*1025+col] = sums[h] - sinks[head+h];
        if (!col) { dst[(head+h)*1025+1024] = 0.0f - sinks[head+h]; }
    }
}

static __global__ void inkling_local_bias(inkling_clip r, const float4 * weights, const float * sinks, float * dst) {
    inkling_bias_tile(blockIdx.y, blockIdx.x, r, weights, sinks, dst);
}

struct inkling_bias_args {
    inkling_clip clip;
    const ggml_tensor * weights;
    const ggml_tensor * features;
    const ggml_tensor * scale;
    const ggml_tensor * sinks;
    const ggml_tensor * dst;
};

// Query, key and value rows each need one warp. Independent distance
// tiles can occupy the remaining blocks without changing the reductions.
struct inkling_no_conv {};

template<bool with_bias, typename Conv = inkling_no_conv>
static __global__ void inkling_local_qkv(inkling_clip q, inkling_clip k, const float4 * v, const float eps,
        const int64_t * ki, const int64_t * vi, float * dst, half * keys, half * values,
        inkling_clip r, const float4 * weights, const float * sinks, float * bias, Conv kc, Conv vc) {
    if constexpr (with_bias) {
        constexpr int tiles = std::is_same_v<Conv, inkling_no_conv> ? 10 : 22;
        if (blockIdx.x >= tiles) {
            const int tile = blockIdx.x - tiles;
            if constexpr (std::is_same_v<Conv, inkling_no_conv>) {
                inkling_bias_tile(tile / 8, tile % 8, r, weights, sinks, bias);
            } else {
                constexpr int heads = 4;
                // Reuse each weight load across four adjacent heads.
                inkling_bias_tile<heads>((tile/8)*heads, tile%8, r, weights, sinks, bias);
            }
            return;
        }
    }
    // One block per cache head. All 128 lanes issue coalesced loads before
    // the first warp performs the original four-term reduction in lane order.
    __shared__ float channels[128];
    if constexpr (!std::is_same_v<Conv, inkling_no_conv>) {
        if (blockIdx.x >= 6) {
            const int h = (blockIdx.x - 6) % 8;
            const int c = threadIdx.y*32 + threadIdx.x;
            channels[c] = blockIdx.x < 14 ? inkling_conv_value<false, false>(kc, h*128 + c) :
                                            inkling_conv_value<false, false>(vc, h*128 + c);
            __syncthreads();
            if (threadIdx.y != 0) { return; }
        }
    }
    const int row = !std::is_same_v<Conv, inkling_no_conv> && blockIdx.x >= 6 ?
                    24 + blockIdx.x - 6 : blockIdx.x*blockDim.y + threadIdx.y;
    const int lane = threadIdx.x;
    float data[4];
    if (row < 24) {
        q.apply<128, true>(row, data);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            dst[row*128 + lane + 32*j] = data[j];
        }
    } else if (row < 32) {
        const int h = row - 24;
        // Preserve the exact lane order used by clipping and normalization.
        // Each channel advances its own history once, even for in-place state.
        if constexpr (std::is_same_v<Conv, inkling_no_conv>) {
            k.apply<128, false>(h, data);
        } else {
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                data[j] = channels[lane + 32*j];
                sum += data[j]*data[j];
            }
            sum = block_reduce<block_reduce_method::SUM, 32>(sum, (float *) nullptr);
            const float inv = rsqrtf(fmaxf(sum, k.eps*k.eps));
#pragma unroll
            for (int j = 0; j < 4; ++j) { data[j] = k.scale*(inv*data[j]) + k.bias; }
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            keys[*ki*1024 + h*128 + lane + 32*j] = __float2half(data[j]);
        }
    } else {
        const int i = (row - 32)*32 + lane;
        float4 a;
        if constexpr (std::is_same_v<Conv, inkling_no_conv>) {
            a = v[i];
        } else {
            a = make_float4(channels[4*lane], channels[4*lane+1], channels[4*lane+2], channels[4*lane+3]);
        }
        float sum = a.x*a.x + a.y*a.y + a.z*a.z + a.w*a.w;
        sum = block_reduce<block_reduce_method::SUM, 32>(sum, (float *) nullptr);
        const float inv = rsqrtf(sum/128.0f + eps);
        auto * out = (half2 *) (values + *vi*1024 + i*4);
        out[0] = __floats2half2_rn(inv*a.x, inv*a.y);
        out[1] = __floats2half2_rn(inv*a.z, inv*a.w);
    }
}

// The graph may reuse expired projection storage for the bias or query.
// Check the actual reads and writes across both operations before combining.
static bool inkling_pair_safe(const inkling_local_pair & pair, const inkling_bias_args & bias,
        ggml_tensor ** a, ggml_cgraph * graph, int i) {
    if (a[3]->src[0] != pair.key || a[6]->src[0] != pair.value ||
            a[3]->data != pair.k.dst || a[6]->data != pair.v.dst) { return false; }
    for (int j : {3, 6}) {
        if ((a[j]->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_node_get_use_count(graph, i+j) != 1) { return false; }
    }
    auto touches = [](const ggml_tensor * t, const float * ptr, size_t count) {
        return uintptr_t(t->data) < uintptr_t(ptr) + count*sizeof(float) &&
               uintptr_t(ptr) < uintptr_t(t->data) + ggml_nbytes(t);
    };
    for (auto * c : {&pair.k, &pair.v}) {
        for (auto * t : std::initializer_list<const ggml_tensor *>{a[2], a[9], a[11], bias.dst}) {
            if (touches(t, c->cur, 1024) || touches(t, c->past, 3072) ||
                    touches(t, c->w, 4096) || touches(t, c->state, 3072)) { return false; }
        }
        const ggml_tensor * reads[] = {a[0]->src[0], a[0]->src[1], a[9]->src[1], a[11]->src[1],
                                       bias.features, bias.scale, bias.weights, bias.sinks};
        for (auto * t : reads) {
            if (touches(t, c->state, 3072) || touches(t, c->dst, 1024)) { return false; }
        }
    }
    return true;
}

static bool inkling_clip_params(ggml_tensor * const * a, int width, int heads, bool weighted, inkling_clip & clip) {
    const auto * x = a[0]->src[0];
    const auto * w = weighted ? a[0]->src[1] : nullptr;
    const auto * l2 = a[int(weighted)];
    const auto * sc = a[int(weighted)+1];
    if (x->type != GGML_TYPE_F32 || !ggml_is_matrix(x) || !ggml_is_contiguous(x) ||
            x->ne[0] != width || x->ne[1] != heads || sc->src[0] != l2 ||
            (weighted && (l2->src[0] != a[0] || !ggml_are_same_shape(x, a[0]) ||
             w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || !ggml_is_matrix(w) ||
             w->ne[0] != width || (w->ne[1] != 1 && w->ne[1] != heads)))) {
        return false;
    }
    clip = {(const float *) x->data, weighted ? (const float *) w->data : nullptr,
            weighted && w->ne[1] > 1 ? width : 0, ggml_get_op_params_f32(l2, 0),
            ggml_get_op_params_f32(sc, 0), ggml_get_op_params_f32(sc, 1)};
    return true;
}

static int try_inkling_local_qkv(ggml_backend_cuda_context * ctx, ggml_cgraph * graph, int i,
        const inkling_bias_args * bias = nullptr, const inkling_local_pair * pair = nullptr) {
    static constexpr ggml_op ops[] = {
        GGML_OP_MUL, GGML_OP_L2_NORM, GGML_OP_SCALE,
        GGML_OP_RESHAPE, GGML_OP_L2_NORM, GGML_OP_SCALE,
        GGML_OP_RESHAPE, GGML_OP_RMS_NORM,
        GGML_OP_VIEW, GGML_OP_SET_ROWS, GGML_OP_VIEW, GGML_OP_SET_ROWS,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);
    auto ** a = graph->nodes + i;
    if (i + n > graph->n_nodes || a[0]->ne[0] != 128 || a[0]->ne[1] != 24 ||
            !ggml_is_matrix(a[0]) || ggml_cuda_info().devices[ctx->device].cc != GGML_CUDA_CC_AMPERE_GA10X ||
            !ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
    // The two reshapes alias external inputs and remain valid after this launch.
    const int outputs[] = {i+2, i+3, i+6, i+9, i+11};
    if (!ggml_can_fuse_subgraph(graph, i, n, ops, outputs, 5)) {
        return 0;
    }
    for (int j = 0; j < n; ++j) {
        if (a[j]->type != (j == 9 || j == 11 ? GGML_TYPE_F16 : GGML_TYPE_F32) || !ggml_is_contiguous(a[j])) {
            return 0;
        }
    }
    for (int j : {3, 6}) {
        for (int b = 0; b < j; ++b) {
            if (a[j]->src[0] == a[b]) { return 0; }
        }
    }
    inkling_clip q, k;
    if (!inkling_clip_params(a, 128, 24, true, q) || !inkling_clip_params(a+4, 128, 8, false, k) ||
            a[4]->src[0] != a[3] || a[7]->src[0] != a[6] || !ggml_are_same_shape(a[3], a[6]) ||
            !ggml_cuda_is_aligned(a[6], 16) || (uintptr_t(a[7]->data) % 16)) {
        return 0;
    }
    for (int j : {9, 11}) {
        auto * src = a[j == 9 ? 5 : 7];
        auto * flat = a[j-1];
        auto * idx = a[j]->src[1];
        if (flat->src[0] != src || flat->data != src->data || !ggml_is_vector(flat) || flat->ne[0] != 1024 ||
                a[j]->src[0] != flat || !ggml_is_matrix(a[j]) || a[j]->ne[0] != 1024 ||
                idx->type != GGML_TYPE_I64 || !ggml_is_scalar(idx) || uintptr_t(a[j]->data) % alignof(half2)) {
            return 0;
        }
    }
    for (auto * out : {a[2], a[9], a[11]}) {
        for (auto * src : {a[0]->src[0], a[0]->src[1], a[3], a[6], a[9]->src[1], a[11]->src[1]}) {
            if (out == a[2] && src == a[0]->src[0] && src->data == out->data) { continue; }
            if (ggml_cuda_tensors_overlap(out, src)) { return 0; }
        }
        for (auto * other : {a[2], a[9], a[11]}) {
            if (other != out && ggml_cuda_tensors_overlap(out, other)) { return 0; }
        }
    }
    if (bias) {
        // The graph allocator can recycle bias inputs for Q or cache writes.
        // Fall back to ordered launches for any cross-group dependency.
        for (auto * t : {a[0]->src[0], a[0]->src[1], a[3], a[6], a[9]->src[1], a[11]->src[1], a[2], a[9], a[11]}) {
            if (ggml_cuda_tensors_overlap(bias->dst, t)) { return 0; }
        }
        for (auto * t : {bias->features, bias->scale, bias->weights, bias->sinks}) {
            for (auto * out : {a[2], a[9], a[11]}) {
                if (ggml_cuda_tensors_overlap(out, t)) { return 0; }
            }
        }
    }
    // With convolution, six blocks handle queries and sixteen handle K/V.
    // The bias uses eight 128-column tiles per group of four heads.
    const dim3 grid(bias ? (pair ? 22 + 24*8/4 : 10 + 24*8) : 40);
    const ggml_cuda_kernel_launch_params params(grid, dim3(32, bias ? 4 : 1), 0, ctx->stream());
    if (pair) {
        if (!bias || !inkling_pair_safe(*pair, *bias, a, graph, i)) { return 0; }
        auto kernel = inkling_local_qkv<true, ggml_cuda_short_conv_args>;
        ggml_cuda_kernel_launch(kernel, params, q, k, (const float4 *) a[6]->data,
                ggml_get_op_params_f32(a[7], 0), (const int64_t *) a[9]->src[1]->data, (const int64_t *) a[11]->src[1]->data,
                (float *) a[2]->data, (half *) a[9]->data, (half *) a[11]->data,
                bias->clip, (const float4 *) bias->weights->data, (const float *) bias->sinks->data, (float *) bias->dst->data,
                pair->k, pair->v);
        return n-1;
    }
    auto kernel = bias ? inkling_local_qkv<true, inkling_no_conv> : inkling_local_qkv<false, inkling_no_conv>;
    ggml_cuda_kernel_launch(kernel, params, q, k, (const float4 *) a[6]->data,
            ggml_get_op_params_f32(a[7], 0), (const int64_t *) a[9]->src[1]->data, (const int64_t *) a[11]->src[1]->data,
            (float *) a[2]->data, (half *) a[9]->data, (half *) a[11]->data,
            bias ? bias->clip : inkling_clip{}, bias ? (const float4 *) bias->weights->data : nullptr,
            bias ? (const float *) bias->sinks->data : nullptr, bias ? (float *) bias->dst->data : nullptr,
            inkling_no_conv{}, inkling_no_conv{});
    return n-1;
}

static int try_inkling_local_bias(ggml_backend_cuda_context * ctx, ggml_cgraph * graph, int i,
        const inkling_local_pair * pair) {
    static constexpr ggml_op ops[] = {
        GGML_OP_MUL, GGML_OP_L2_NORM, GGML_OP_SCALE, GGML_OP_RESHAPE, GGML_OP_PAD, GGML_OP_MUL_MAT, GGML_OP_SUB,
    };
    constexpr int n = sizeof(ops)/sizeof(ops[0]);
    auto ** a = graph->nodes + i;
    const int outputs[] = {i+3, i+6};
    if (i+n > graph->n_nodes || a[0]->ne[0] != 16 || a[0]->ne[1] != 24 ||
            ggml_cuda_info().devices[ctx->device].cc != GGML_CUDA_CC_AMPERE_GA10X || !ctx->stream_context().concurrent_events.empty() ||
            !ggml_can_fuse_subgraph(graph, i, n, ops, outputs, 2)) {
        return 0;
    }
    inkling_clip r;
    auto * w = a[4]->src[0];
    auto * dst = a[6];
    if (!inkling_clip_params(a, 16, 24, true, r) || !ggml_cuda_is_aligned(w, 16) ||
            !ggml_is_matrix(w) || w->ne[0] != 16 || w->ne[1] != 1024 ||
            !ggml_is_matrix(a[3]) || a[3]->ne[0] != 1 || a[3]->ne[1] != 24 ||
            !ggml_is_matrix(dst) || dst->ne[0] != 1025 || dst->ne[1] != 24 ||
            a[5]->src[0] != a[4] || a[5]->src[1] != a[2] || dst->src[0] != a[5] || dst->src[1] != a[3] ||
            ggml_get_src_scale(a[5], 0) || ggml_get_src_scale(a[5], 1)) {
        return 0;
    }
    for (int j = 0; j < 9; ++j) {
        if (ggml_get_op_params_i32(a[4], j) != (j == 3 ? 1 : 0)) { return 0; }
    }
    for (auto * t : {w, a[0]->src[0], a[0]->src[1], a[3], dst}) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) ||
                (t != dst && ggml_cuda_tensors_overlap(dst, t))) { return 0; }
    }
    const int j = i + n;
    if (j + 1 < graph->n_nodes && graph->nodes[j]->op == GGML_OP_RESHAPE &&
            (graph->nodes[j+1]->flags & GGML_TENSOR_FLAG_COMPUTE) &&
            graph->nodes[j+1]->op == GGML_OP_MUL && graph->nodes[j+1]->src[0] == graph->nodes[j]) {
        const inkling_bias_args bias = {r, w, a[0]->src[0], a[0]->src[1], a[3], dst};
        if (const int extra = try_inkling_local_qkv(ctx, graph, j+1, &bias, pair)) {
            return n + 1 + extra;
        }
    }
    if (pair) { return 0; }
    const ggml_cuda_kernel_launch_params params(dim3(8,24), dim3(32,4), 0, ctx->stream());
    ggml_cuda_kernel_launch(inkling_local_bias, params, r, (const float4 *) w->data,
            (const float *) a[3]->data, (float *) dst->data);
    return n-1;
}

// Preserve the two GEMMs and the graph allocator's reuse of the first
// gate buffer. Fuse the elementwise operations immediately after each GEMM.
template<bool forget>
static __global__ void inkling_ctrl_prefill(const float * gate, const float * x, const float * prior,
        float * dst, const int64_t stride) {
    const int col = blockIdx.x*256 + threadIdx.x;
    const int64_t row = blockIdx.y;
    const int64_t i = row*2304 + col;
    const float v = x[row*stride + col];
    const float change = __fmul_rn(tanhf(gate[i]), v);
    dst[i] = forget ? __fsub_rn(v, change) : __fadd_rn(prior[i], change);
}

static int try_inkling_ctrl_prefill(ggml_backend_cuda_context * ctx, ggml_cgraph * graph, int i) {
    auto ** a = graph->nodes + i;
    if (i + 3 > graph->n_nodes || a[0]->ne[0] != 2304 || a[0]->ne[1] <= 9 || a[0]->ne[1] > 65535 ||
            !ggml_is_matrix(a[0]) || ggml_get_unary_op(a[0]) != GGML_UNARY_OP_TANH ||
            ggml_cuda_info().devices[ctx->device].cc != GGML_CUDA_CC_AMPERE_GA10X || !ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
    const bool forget = a[2]->op == GGML_OP_SUB;
    const ggml_op ops[] = {GGML_OP_UNARY, GGML_OP_MUL, forget ? GGML_OP_SUB : GGML_OP_ADD};
    const int out = i+2;
    if (!ggml_can_fuse_subgraph(graph, i, 3, ops, &out, 1)) { return 0; }
    const auto * gate = a[0]->src[0];
    const auto * x = a[1]->src[1];
    const auto * prior = a[2]->src[0];
    auto * dst = a[2];
    if (a[1]->src[0] != a[0] || dst->src[1] != a[1] || (forget && prior != x) ||
            !ggml_is_contiguous(dst) || !ggml_is_contiguous(gate) || (!forget && !ggml_is_contiguous(prior)) ||
            dst->type != GGML_TYPE_F32 || a[1]->type != GGML_TYPE_F32 || a[0]->type != GGML_TYPE_F32 ||
            !ggml_are_same_shape(dst, a[0]) || !ggml_are_same_shape(dst, a[1])) {
        return 0;
    }
    for (const auto * t : {gate, x, prior}) {
        if (t == a[0] || t == a[1] || t->type != GGML_TYPE_F32 || !ggml_are_same_shape(dst, t) ||
                t->nb[0] != sizeof(float) || t->nb[1] % sizeof(float) ||
                (ggml_cuda_tensors_overlap(dst, t) && (dst->data != t->data || !ggml_is_contiguous(t)))) {
            return 0;
        }
    }
    const ggml_cuda_kernel_launch_params params(dim3(9, dst->ne[1]), dim3(256), 0, ctx->stream());
    auto kernel = forget ? inkling_ctrl_prefill<true> : inkling_ctrl_prefill<false>;
    ggml_cuda_kernel_launch(kernel, params, (const float *) gate->data, (const float *) x->data,
            (const float *) prior->data, (float *) dst->data, x->nb[1]/sizeof(float));
    return 2;
}

struct inkling_projection {
    const nv_bfloat162 * weights;
    const float2 * input;
    float * output;
};

// Reduce decode power at a small cost in latency on the RTX 3060.
// Choose once before capturing graphs. Keep the faster default unchanged.
static bool inkling_low_power() {
    static const bool enabled = [] {
        const char * mode = std::getenv("GGML_CUDA_INKLING_LOW_POWER");
        return mode && mode[0] == '1' && mode[1] == '\0';
    }();
    return enabled;
}

// One warp reproduces the eight warp sums of the 256-thread MMVF kernel.
// Lane l takes pairs 4*l..4*l+3 in both 128-pair halves of each tile.
template<int N>
static __device__ __forceinline__ float inkling_dot(const nv_bfloat162 * w, const float2 * x) {
    static_assert(N == 2304 || N == 3072);
    const int lane = threadIdx.x % 32;
    float sum[2][4] = {};
#pragma unroll
    for (int tile = 0; tile < N/2; tile += 256) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            if (tile + h*128 >= N/2) {
                continue;
            }
            const int j = tile + h*128 + 4*lane;
            const int4 packed = *(const int4 *) (w + j);
            const float4 u = *(const float4 *) (x + j);
            const float4 v = *(const float4 *) (x + j + 2);
            const int bits[4] = { packed.x, packed.y, packed.z, packed.w };
            const float input[8] = { u.x, u.y, u.z, u.w, v.x, v.y, v.z, v.w };
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                nv_bfloat162 pair;
                memcpy(&pair, &bits[k], sizeof(pair));
                ggml_cuda_mad(sum[h][k], pair.x, input[2*k]);
                ggml_cuda_mad(sum[h][k], pair.y, input[2*k + 1]);
            }
        }
    }

    // XOR steps 16, 8 and 4 become 4, 2 and 1. Finish steps 2 and 1 within each lane.
    float p[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            sum[h][k] = warp_reduce_sum<8, true>(sum[h][k]);
        }
        p[h] = (sum[h][0] + sum[h][2]) + (sum[h][1] + sum[h][3]);
    }
    // Combine the original eight warp results in the same order, including zero padding.
    float z = ((p[0] + 0.0f) + 0.0f) + ((p[1] + 0.0f) + 0.0f);
    z += ggml_cuda_shfl_xor(z, 16, 32);
    z += ggml_cuda_shfl_xor(z, 8, 32);
    return z;
}

// Two warps keep the eight partial sums of the original 256-thread product.
// Each warp covers four sums. Combine the two halves before the final two exchanges.
static __device__ __forceinline__ float inkling_output_dot(const nv_bfloat162 * w, const float2 * x) {
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    float sum[4] = {};
#pragma unroll
    for (int tile = 0; tile < 1536; tile += 256) {
        const int j = tile + 128*((tid/32)%2) + 4*lane;
        const int4 packed = *(const int4 *) (w + j);
        const float4 u = *(const float4 *) (x + j);
        const float4 v = *(const float4 *) (x + j + 2);
        const int bits[4] = { packed.x, packed.y, packed.z, packed.w };
        const float input[8] = { u.x, u.y, u.z, u.w, v.x, v.y, v.z, v.w };
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            nv_bfloat162 pair;
            memcpy(&pair, &bits[k], sizeof(pair));
            ggml_cuda_mad(sum[k], pair.x, input[2*k]);
            ggml_cuda_mad(sum[k], pair.y, input[2*k+1]);
        }
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        sum[k] = warp_reduce_sum<8, true>(sum[k]);
    }
    const float p = (sum[0] + sum[2]) + (sum[1] + sum[3]);
    __shared__ float part[16];
    if (lane % 8 == 0) { part[tid/8] = (p + 0.f) + 0.f; }
    __syncthreads();
    const int base = (tid/64)*8 + lane/8;
    float z = part[base] + part[base+4];
    z += ggml_cuda_shfl_xor(z, 16, 32);
    z += ggml_cuda_shfl_xor(z, 8, 32);
    return z;
}

template<bool residual>
static __global__ void inkling_output_step(const nv_bfloat162 * w, const float2 * x, ggml_cuda_short_conv_args a) {
    const int c = blockIdx.x*2 + threadIdx.x/64;
    const bool owner = threadIdx.x % 64 == 0;
    // Fetch the history before the dot product. Only the owner accesses this channel's state.
    float p0, p1, p2, skip;
    float4 taps;
    if (owner) {
        const float * past = a.past + 3*c;
        p0 = past[0];
        p1 = past[1];
        p2 = past[2];
        taps = ((const float4 *) a.w)[c];
        skip = residual ? a.res[c] : 0.f;
    }
    const float cur = inkling_output_dot(w + c*1536, x);
    if (owner) {
        float y = 0.f;
        y += p0*taps.x;
        y += p1*taps.y;
        y += p2*taps.z;
        y += cur*taps.w;
        const float result = a.scale*__fadd_rn(cur, y) + a.bias;
        a.dst[c] = residual ? __fadd_rn(skip, result) : result;
        a.state[3*c] = p1;
        a.state[3*c+1] = p2;
        a.state[3*c+2] = cur;
    }
}

static int try_inkling_output_step(ggml_backend_cuda_context * ctx, ggml_cgraph * graph, int i) {
    ggml_tensor * const * n = graph->nodes + i;
    const auto * w = n[0]->src[0];
    const auto * x = n[0]->src[1];
    if (w->ne[0] != 3072 || w->ne[1] != 2304 || !ggml_is_matrix(w) || !ggml_is_vector(x) ||
            x->ne[0] != 3072 || w->type != GGML_TYPE_BF16 || x->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || uintptr_t(w->data)%16 || uintptr_t(x->data)%16 ||
            ggml_cuda_info().devices[ctx->device].cc != GGML_CUDA_CC_AMPERE_GA10X ||
            !ctx->stream_context().concurrent_events.empty() || graph->n_nodes - i < 11 ||
            n[1]->op != GGML_OP_RESHAPE || n[1]->src[0] != n[0] || n[2]->op != GGML_OP_TRANSPOSE ||
            n[2]->src[0] != n[1] || n[3]->op != GGML_OP_CONCAT || n[3]->src[1] != n[2] ||
            n[6]->op != GGML_OP_CPY || n[9]->op != GGML_OP_ADD || n[9]->src[0] != n[0]) {
        return 0;
    }
    // The projected vector is only read through the transpose and the residual add.
    for (int j = 0; j < 3; ++j) {
        if ((n[j]->flags & GGML_TENSOR_FLAG_OUTPUT) || !(n[j]->flags & GGML_TENSOR_FLAG_COMPUTE) ||
                ggml_node_get_use_count(graph, i+j) != (j == 0 ? 2 : 1)) {
            return 0;
        }
    }
    ggml_cuda_short_conv_args a = {};
    const int rest = inkling_match_short_conv(graph, i+3, a);
    if (rest != (a.res ? 8 : 7) || a.C != 2304 || a.K != 4 || a.Ts != 1 || a.S != 1 || a.kw != 1 ||
            a.dyn || a.past_s1 != 3 || a.state_ch_s != 3 || uintptr_t(a.w)%16) {
        return 0;
    }
    for (const ggml_tensor * dst : {n[5], n[3+rest]}) {
        if (ggml_cuda_tensors_overlap(dst, x) || ggml_cuda_tensors_overlap(dst, w)) { return 0; }
    }
    const ggml_cuda_kernel_launch_params params(dim3(1152), dim3(128), 0, ctx->stream());
    auto kernel = a.res ? inkling_output_step<true> : inkling_output_step<false>;
    ggml_cuda_kernel_launch(kernel, params, (const nv_bfloat162 *) w->data, (const float2 *) x->data, a);
    return 3+rest;
}

template<int N>
static __global__ void inkling_matvec(const nv_bfloat162 * w, const float2 * x, float * dst, int rows) {
    const int row = blockIdx.x*4 + threadIdx.x/32;
    if (row >= rows) {
        return;
    }
    const float dot = inkling_dot<N>(w + row*(N/2), x);
    if (threadIdx.x % 32 == 0) {
        dst[row] = dot;
    }
}

bool ggml_cuda_try_inkling_matvec(ggml_backend_cuda_context & ctx, const ggml_tensor * w, const ggml_tensor * x, ggml_tensor * dst) {
    const bool vocab = w->ne[0] == 2304 && w->ne[1] == 200058;
    const bool output = w->ne[0] == 3072 && w->ne[1] == 2304;
    if ((!vocab && !output) || !inkling_low_power() || w->type != GGML_TYPE_BF16 || x->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
            !ggml_is_matrix(w) || !ggml_is_vector(x) || !ggml_is_vector(dst) ||
            !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(dst) ||
            uintptr_t(w->data) % 16 || uintptr_t(x->data) % 16) {
        return false;
    }
    const int rows = int(w->ne[1]);
    const ggml_cuda_kernel_launch_params params(dim3((rows + 3)/4), dim3(128), 0, ctx.stream());
    if (vocab) {
        ggml_cuda_kernel_launch(inkling_matvec<2304>, params, (const nv_bfloat162 *) w->data,
                (const float2 *) x->data, (float *) dst->data, rows);
    } else {
        ggml_cuda_kernel_launch(inkling_matvec<3072>, params, (const nv_bfloat162 *) w->data,
                (const float2 *) x->data, (float *) dst->data, rows);
    }
    return true;
}

// All independent projections have 2304 columns. Keep the 256-thread
// MMVF accumulation order and its reduction tree, including zero padding.
template<int offset, bool low_power, bool conv>
static __global__ void inkling_projections(
        inkling_projection q, inkling_projection g, inkling_projection k,
        inkling_projection v, inkling_projection r, inkling_projection sink,
        inkling_projection k_conv, inkling_projection v_conv) {
    const int row = offset + (low_power ? 4*blockIdx.x + threadIdx.x/32 : blockIdx.x);
    const int tid = threadIdx.x;
    const inkling_projection p = row < 3072 ? q : row < 6144 ? g : row < 7168 ? k :
                                 row < 8192 ? v : row < 8576 ? r :
                                 !conv || row < 8600 ? sink : row < 8632 ? k_conv : v_conv;
    const int first = row < 3072 ? 0 : row < 6144 ? 3072 : row < 7168 ? 6144 :
                      row < 8192 ? 7168 : row < 8576 ? 8192 :
                      !conv || row < 8600 ? 8576 : row < 8632 ? 8600 : 8632;
    const nv_bfloat162 * w = p.weights + (row - first)*1152;
    if constexpr (low_power) {
        const float dot = inkling_dot<2304>(w, p.input);
        if (tid % 32 == 0) {
            p.output[row - first] = dot;
        }
        return;
    }
    float sum = 0.0f;
#pragma unroll
    for (int col = tid; col < 1152; col += 256) {
        const nv_bfloat162 weight = w[col];
        const float2 x = p.input[col];
        ggml_cuda_mad(sum, weight.x, x.x);
        ggml_cuda_mad(sum, weight.y, x.y);
    }
    __shared__ float partial[8];
    sum = warp_reduce_sum<32, true>(sum);
    if (tid % 32 == 0) {
        partial[tid/32] = sum;
    }
    __syncthreads();
    if (tid < 32) {
        sum = warp_reduce_sum<32, true>(tid < 8 ? partial[tid] : 0.0f);
        if (!tid) {
            p.output[row - first] = sum;
        }
    }
}

static int try_inkling_projections(ggml_backend_cuda_context * ctx, ggml_cgraph * graph, int i) {
    const int count = ggml_cuda_inkling_projection_count(graph->nodes + i, graph->n_nodes - i);
    if (!count ||
            ggml_cuda_info().devices[ctx->device].cc != GGML_CUDA_CC_AMPERE_GA10X || !ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
    bool low_power = inkling_low_power();
    inkling_projection p[8] = {};
    int outputs[8];
    for (int j = 0; j < count; ++j) {
        const ggml_tensor * dst = graph->nodes[i+j];
        if (dst->op != GGML_OP_MUL_MAT || !(dst->flags & GGML_TENSOR_FLAG_COMPUTE) ||
                dst->type != GGML_TYPE_F32 || !ggml_is_vector(dst) || !ggml_is_contiguous(dst)) {
            return 0;
        }
        const ggml_tensor * w = dst->src[0], * x = dst->src[1];
        if (w->type != GGML_TYPE_BF16 || !ggml_is_matrix(w) || w->ne[0] != 2304 || w->ne[1] != dst->ne[0] ||
                x->type != GGML_TYPE_F32 || !ggml_is_vector(x) || x->ne[0] != 2304 ||
                !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !w->buffer || ggml_backend_buffer_get_type(w->buffer) != ggml_backend_cuda_buffer_type(ctx->device) ||
                (uintptr_t(w->data) % alignof(nv_bfloat162)) || (uintptr_t(x->data) % alignof(float2))) {
            return 0;
        }
        for (int b = 0; b < j; ++b) {
            const uintptr_t a0 = uintptr_t(p[b].output), a1 = uintptr_t(dst->data);
            if ((a0 < a1 + sizeof(float)*dst->ne[0] && a1 < a0 + sizeof(float)*graph->nodes[i+b]->ne[0]) ||
                    graph->nodes[i+b] == x || graph->nodes[i+b] == w) {
                return 0;
            }
        }
        low_power = low_power && uintptr_t(w->data) % 16 == 0 && uintptr_t(x->data) % 16 == 0;
        outputs[j] = i+j;
        p[j] = {(const nv_bfloat162 *) w->data, (const float2 *) x->data, (float *) dst->data};
    }
    auto launch = [&](auto offset, int rows, auto with_conv) {
        constexpr bool conv = decltype(with_conv)::value;
        constexpr int start = decltype(offset)::value;
        const auto kernel = low_power ? inkling_projections<start, true, conv> : inkling_projections<start, false, conv>;
        const ggml_cuda_kernel_launch_params params(dim3(low_power ? rows/4 : rows), dim3(low_power ? 128 : 256), 0, ctx->stream());
        ggml_cuda_kernel_launch(kernel, params, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]);
    };
    if (count == 8 && ggml_cuda_check_fusion_memory_ranges(graph, i, 8, outputs, 8, nullptr, true)) {
        launch(std::integral_constant<int, 0>{}, 8664, std::true_type{});
        return 7;
    }
    if (!ggml_cuda_check_fusion_memory_ranges(graph, i, 6, outputs, 6, nullptr, true)) {
        // V can reuse the storage that held the K input. Separate the two
        // groups on the same stream so K finishes before V can overwrite it.
        if (!ggml_cuda_check_fusion_memory_ranges(graph, i,   3, outputs,   3, nullptr, true) ||
            !ggml_cuda_check_fusion_memory_ranges(graph, i+3, 3, outputs+3, 3, nullptr, true)) {
            return 0;
        }
        launch(std::integral_constant<int, 0>{}, 7168, std::false_type{});
        launch(std::integral_constant<int, 7168>{}, 1432, std::false_type{});
        return 5;
    }
    launch(std::integral_constant<int, 0>{}, 8600, std::false_type{});
    return 5;
}
#endif

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// The controller normalizes each half independently. Read its strided
// views directly and store the normalized rows in the GEMM input.
static __global__ void inkling_prompt_norm(const float4 * a, const float4 * b, float4 * out,
                                          int64_t sa, int64_t sb, int ncols, float eps) {
    const int t = blockIdx.x/2;
    const int i = threadIdx.x;
    const float4 v = (blockIdx.x & 1) ? b[t*sb+i] : a[t*sa+i];
    // Match the SM86 vector RMS kernel: y rounds first, then x, z
    // and w accumulate with fused multiply-adds.
    float sum = __fmul_rn(v.y, v.y);
    sum = __fmaf_rn(v.x, v.x, sum);
    sum = __fmaf_rn(v.z, v.z, sum);
    sum = __fmaf_rn(v.w, v.w, sum);
    __shared__ float partial[32];
    sum = block_reduce<block_reduce_method::SUM, 576>(sum, partial);
    const float scale = rsqrtf(sum / ncols + eps);
    out[blockIdx.x*576+i] = make_float4(v.x*scale, v.y*scale, v.z*scale, v.w*scale);
}

static bool try_inkling_prompt_norm(ggml_backend_cuda_context * ctx, ggml_cgraph * graph, int i) {
    const ggml_tensor * cc = graph->nodes[i];
    if (cc->ne[0] != 2304 || cc->ne[1] != 2 || cc->ne[2] < 16 || cc->ne[2] > 65535 ||
            cc->ne[3] != 1 || ggml_get_op_params_i32(cc, 0) != 1 || i+1 >= graph->n_nodes ||
            cc->type != GGML_TYPE_F32 || !ggml_is_contiguous(cc) ||
            ggml_cuda_info().devices[ctx->device].cc != GGML_CUDA_CC_AMPERE_GA10X ||
            !ctx->stream_context().concurrent_events.empty()) { return false; }
    ggml_tensor * dst = graph->nodes[i+1];
    if (dst->op != GGML_OP_RMS_NORM || dst->src[0] != cc || dst->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(dst) || !ggml_are_same_shape(cc, dst) || uintptr_t(dst->data)%16) { return false; }
    for (const ggml_tensor * v : {cc->src[0], cc->src[1]}) {
        if (v->type != GGML_TYPE_F32 || v->ne[0] != 2304 || v->ne[1] != 1 || v->ne[2] != cc->ne[2] ||
                v->ne[3] != 1 || v->nb[0] != sizeof(float) || v->nb[2]%16 || uintptr_t(v->data)%16 ||
                ggml_cuda_tensors_overlap(v, dst)) { return false; }
    }
    const ggml_op ops[] = {GGML_OP_CONCAT, GGML_OP_RMS_NORM};
    const int out = i+1;
    if (!ggml_can_fuse_subgraph(graph, i, 2, ops, &out, 1)) { return false; }
    const ggml_cuda_kernel_launch_params params(dim3(2*cc->ne[2]), dim3(576), 0, ctx->stream());
    ggml_cuda_kernel_launch(inkling_prompt_norm, params, (const float4 *) cc->src[0]->data,
            (const float4 *) cc->src[1]->data, (float4 *) dst->data, int64_t(cc->src[0]->nb[2]/16),
            int64_t(cc->src[1]->nb[2]/16), int(cc->ne[0]), ggml_get_op_params_f32(dst, 0));
    return true;
}
#endif

int ggml_cuda_try_fuse_inkling2(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
    switch (cgraph->nodes[i]->op) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        case GGML_OP_UNARY:
            return try_inkling_ctrl_prefill(cuda_ctx, cgraph, i);
        case GGML_OP_MUL_MAT:
            if (int n = try_inkling_output_step(cuda_ctx, cgraph, i)) { return n; }
            return try_inkling_projections(cuda_ctx, cgraph, i);
#endif
        case GGML_OP_CONCAT:
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            if (try_inkling_prompt_norm(cuda_ctx, cgraph, i)) { return 1; }
#endif
            if (int n = ggml_cuda_try_fuse_short_conv(cuda_ctx, cgraph, i)) {
                return n;
            }
            if (int n = ggml_cuda_try_fuse_loop_ctrl(cuda_ctx, cgraph, i)) {
                return n;
            }
            return ggml_cuda_try_fuse_depth_mix(cuda_ctx, cgraph, i);
        case GGML_OP_RMS_NORM:
            return ggml_cuda_try_fuse_depth_mix(cuda_ctx, cgraph, i);
        case GGML_OP_MUL:
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
            if (int n = try_inkling_local_qkv(cuda_ctx, cgraph, i)) { return n; }
            if (int n = try_inkling_local_bias(cuda_ctx, cgraph, i)) { return n; }
#endif
            return ggml_cuda_try_fuse_l2_clip(cuda_ctx, cgraph, i);
        case GGML_OP_L2_NORM:
            return ggml_cuda_try_fuse_l2_clip(cuda_ctx, cgraph, i);
        case GGML_OP_SCALE:
            return ggml_cuda_try_fuse_situ(cuda_ctx, cgraph, i);
        case GGML_OP_PAD:
            return ggml_cuda_try_fuse_rel_bias(cuda_ctx, cgraph, i);
        default:
            return 0;
    }
}
