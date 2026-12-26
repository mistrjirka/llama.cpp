#include "ggml-cuda.h"
#include "ggml-row-order.h"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-math.cuh"
#include "inkling2.cuh"
#include "convert.cuh"
#include "fusion.cuh"
#include "graph.cuh"
#include "norm.cuh"

#include <initializer_list>

// the fused kernels keep the operation order of the unfused graph where it is cheap to do so,
// __fmul_rn/__fadd_rn stop the compiler from contracting a separate MUL and ADD into one FMA

static __global__ void situ_f32(
        const float * gate, const float * up, float * dst, const int ne0, const int ne1, const int ne2, const int64_t nrows,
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

        const float g = gate[i3*g_s3 + i2*g_s2 + i1*g_s1 + i0];
        const float u = up  [i3*u_s3 + i2*u_s2 + i1*u_s1 + i0];

        const float act = s1*tanhf(s0*g + b0) + b1;
        const float sig = 1.0f/(1.0f + expf(-g));
        const float lin = s3*tanhf(s2*u + b2) + b3;

        dst[row*ne0 + i0] = __fmul_rn(__fmul_rn(act, sig), lin);
    }
}

void ggml_cuda_op_situ(ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
        const float * s, const float * b, ggml_tensor * dst) {
    GGML_ASSERT(gate->type == GGML_TYPE_F32 && up->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(gate->nb[0] == sizeof(float) && up->nb[0] == sizeof(float) && ggml_is_contiguous(dst));
    GGML_ASSERT(ggml_are_same_shape(gate, up) && ggml_are_same_shape(gate, dst));

    const int64_t ne0   = gate->ne[0];
    const int64_t nrows = ggml_nrows(gate);

    const int  block_size = 256;
    const dim3 grid((ne0 + block_size - 1)/block_size, std::min<int64_t>(nrows, 65535), 1);

    const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(situ_f32, params,
            (const float *) gate->data, (const float *) up->data, (float *) dst->data, (int) ne0, (int) gate->ne[1], (int) gate->ne[2], nrows,
            (int64_t) (gate->nb[1]/sizeof(float)), (int64_t) (gate->nb[2]/sizeof(float)), (int64_t) (gate->nb[3]/sizeof(float)),
            (int64_t) (up->nb[1]/sizeof(float)), (int64_t) (up->nb[2]/sizeof(float)), (int64_t) (up->nb[3]/sizeof(float)),
            s[0], b[0], s[1], b[1], s[2], b[2], s[3], b[3]);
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
static __device__ __forceinline__ void inkling_conv_channel(const ggml_cuda_short_conv_args & a) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= a.C) { return; }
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
    a.dst[c] = o;
    float * state = a.state + c*a.state_ch_s;
#pragma unroll
    for (int j = 0; j < 3; ++j) { state[j] = x[j+1]; }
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
template <int VEC>
static __device__ __forceinline__ void depth_mix_load(float (&v)[VEC], const float * x) {
    static_assert(VEC == 1 || VEC == 4, "depth_mix: VEC must be 1 or 4");
    if constexpr (VEC == 4) {
        const float4 x4 = *(const float4 *) x;
        v[0] = x4.x;
        v[1] = x4.y;
        v[2] = x4.z;
        v[3] = x4.w;
    } else {
        v[0] = x[0];
    }
}

template <int VEC>
static __device__ __forceinline__ void depth_mix_store(float * x, const float (&v)[VEC]) {
    static_assert(VEC == 1 || VEC == 4, "depth_mix: VEC must be 1 or 4");
    if constexpr (VEC == 4) {
        *(float4 *) x = make_float4(v[0], v[1], v[2], v[3]);
    } else {
        x[0] = v[0];
    }
}

// one block per (query, token): the dot products of the B stack rows and of cur with the query, the softmax over the
// B + 1 rows and the weighted sum; the norm of cur is a scale of its dot product
// a thread takes VEC adjacent elements per access, VEC = 4 needs n % 4 == 0 and 16 byte aligned rows
template <int block_size, int VEC, int MAX = GGML_CUDA_DEPTH_MIX_MAX_ROWS, bool fixed_rows = false>
static __global__ void depth_mix_f32(
        const float * stack, const float * cur, const float * query, float * dst, const int n, const int rows, const int Q,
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
    const float * st = stack + t*stack_s2;
    const float * xc = cur   + t*cur_s1;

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

void ggml_cuda_op_depth_mix(ggml_backend_cuda_context & ctx, const ggml_tensor * stack, const ggml_tensor * cur,
        bool norm_cur, float eps, const ggml_tensor * query, float scale, ggml_tensor * dst) {
    const int64_t n = cur->ne[0];
    const int64_t B = stack->ne[1];
    const int64_t T = stack->ne[2];
    const int64_t Q = query->ne[1];

    GGML_ASSERT(B >= 1 && B <= GGML_CUDA_DEPTH_MIX_MAX_ROWS);
    GGML_ASSERT(stack->nb[0] == sizeof(float) && cur->nb[0] == sizeof(float) && query->nb[0] == sizeof(float));
    GGML_ASSERT(ggml_is_contiguous(dst) && dst->ne[0] == n && dst->ne[1] == Q && dst->ne[2] == T);
    GGML_ASSERT(T <= 65535 && Q <= 65535);

    const int  block_size = 192;
    const dim3 grid(Q, T, 1);

    // 16 byte accesses: n, the row strides and the base addresses must be multiples of 4 floats
    const bool use_vec4 = n % 4 == 0 && (stack->nb[1] | stack->nb[2] | cur->nb[2] | query->nb[1]) % 16 == 0 &&
        ((uintptr_t) stack->data | (uintptr_t) cur->data | (uintptr_t) query->data | (uintptr_t) dst->data) % 16 == 0;
    auto kernel = use_vec4 ? depth_mix_f32<block_size, 4> : depth_mix_f32<block_size, 1>;

    if (use_vec4 && ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_AMPERE_GA10X) {
        // Single-token launches have only one or two blocks. Specialize the
        // live rows while keeping the same reduction tree and vector width.
        if (T == 1 && n == 2304) {
            switch (B) {
                case 1: kernel = depth_mix_f32<block_size, 4, 1, true>; break;
                case 2: kernel = depth_mix_f32<block_size, 4, 2, true>; break;
                case 3: kernel = depth_mix_f32<block_size, 4, 3, true>; break;
                case 4: kernel = depth_mix_f32<block_size, 4, 4>; break;
            }
        } else if (B <= 4) {
            kernel = depth_mix_f32<block_size, 4, 4>;
        }
    }
    const ggml_cuda_kernel_launch_params params(grid, dim3(block_size, 1, 1), 0, ctx.stream());
    ggml_cuda_kernel_launch(kernel, params,
            (const float *) stack->data, (const float *) cur->data, (const float *) query->data, (float *) dst->data,
            (int) n, (int) B, (int) Q,
            (int64_t) (stack->nb[1]/sizeof(float)), (int64_t) (stack->nb[2]/sizeof(float)),
            (int64_t) (cur->nb[2]/sizeof(float)), (int64_t) (query->nb[1]/sizeof(float)),
            norm_cur, eps, scale);
}

// one block per (rank row, token): the sums of squares of cur and msg and their dot products with the two halves of the row
template <int block_size, typename W, bool single>
static __global__ void loop_ctrl_down_f32(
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

// one warp per (output channel, token): the gain and forget dot products over the rank and the combine
template <typename W, bool single>
static __global__ void loop_ctrl_up_f32(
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

// the strides in elements between the channels and the tokens of x, which is [n, T] or [1, n, T]
static void loop_ctrl_strides(const ggml_tensor * x, const int64_t n, const int64_t T, int64_t & s0, int64_t & s1) {
    const int d = x->ne[0] == n && x->ne[1] == T ? 0 : 1;
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->ne[d] == n && x->ne[d + 1] == T && ggml_nelements(x) == n*T);
    GGML_ASSERT(x->nb[d] % sizeof(float) == 0 && x->nb[d + 1] % sizeof(float) == 0);
    s0 = x->nb[d]/sizeof(float);
    s1 = x->nb[d + 1]/sizeof(float);
}

template <typename W>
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
                        w_down->nb[1] == 4608*sizeof(W) && w_gain->nb[1] == 64*sizeof(W) &&
                        w_forget->nb[1] == 64*sizeof(W) &&
                        ggml_cuda_info().devices[ctx.device].cc == 860;

    {
        const int block_size = 256;
        const ggml_cuda_kernel_launch_params params(dim3(rank, T, 1), dim3(block_size, 1, 1), 0, stream);
        auto down = single ? loop_ctrl_down_f32<block_size, W, true> : loop_ctrl_down_f32<block_size, W, false>;
        ggml_cuda_kernel_launch(down, params,
                (const float *) cur->data, (const float *) msg->data, (const W *) w_down->data, (float *) gate->data, (int) n,
                cur_s0, cur_s1, msg_s0, msg_s1,
                (int64_t) (w_down->nb[1]/sizeof(W)), (int64_t) (gate->nb[1]/sizeof(float)), eps);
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
    GGML_ASSERT(w_down->type == w_gain->type && w_down->type == w_forget->type);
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

    if (gate->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 || gate->nb[0] != sizeof(float) || up->nb[0] != sizeof(float) ||
        !ggml_are_same_shape(gate, up) || !ggml_are_same_shape(gate, nd[9]) || !ggml_is_contiguous(nd[9])) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (nd[k]->type != GGML_TYPE_F32) {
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

// depth mix: [RMS_NORM(cur)] -> CONCAT(stack, norm) -> [REPEAT(query)] -> MUL_MAT -> SOFT_MAX -> TRANSPOSE -> OUT_PROD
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

    const bool has_rep = cgraph->nodes[j + 1]->op == GGML_OP_REPEAT;

    ggml_op ops[8];
    int     n = 0;
    if (has_norm) {
        ops[n++] = GGML_OP_RMS_NORM;
    }
    ops[n++] = GGML_OP_CONCAT;
    if (has_rep) {
        ops[n++] = GGML_OP_REPEAT;
    }
    ops[n++] = GGML_OP_MUL_MAT;
    ops[n++] = GGML_OP_SOFT_MAX;
    ops[n++] = GGML_OP_TRANSPOSE;
    ops[n++] = GGML_OP_OUT_PROD;

    if (i + n > cgraph->n_nodes) {
        return 0;
    }
    for (int k = 0; k < n; ++k) {
        if (cgraph->nodes[i + k]->op != ops[k]) {
            return 0;
        }
    }

    const ggml_tensor * rep = has_rep ? cgraph->nodes[j + 1] : nullptr;
    const ggml_tensor * mm1 = cgraph->nodes[i + n - 4];
    const ggml_tensor * sm  = cgraph->nodes[i + n - 3];
    const ggml_tensor * tr  = cgraph->nodes[i + n - 2];
    ggml_tensor *       op  = cgraph->nodes[i + n - 1];

    const ggml_tensor * stack = cc->src[0];
    const ggml_tensor * cur   = has_norm ? node->src[0] : cc->src[1];
    const ggml_tensor * query = has_rep ? rep->src[0] : mm1->src[1];

    if (mm1->src[0] != cc || mm1->src[1] != (has_rep ? rep : query) || sm->src[0] != mm1 || sm->src[1] || sm->src[2] ||
        ggml_get_src_scale(mm1, 0) || ggml_get_src_scale(mm1, 1) ||
        ggml_get_op_params_f32(sm, 1) != 0.0f || tr->src[0] != sm || op->src[0] != cc || op->src[1] != tr) {
        return 0;
    }

    const int64_t ne = cur->ne[0];
    const int64_t T  = cur->ne[2];
    const int64_t B  = stack->ne[1];
    const int64_t Q  = query->ne[1];

    for (const ggml_tensor * t : std::initializer_list<const ggml_tensor *>{ stack, cur, query, cc, mm1, sm, op }) {
        if (t->type != GGML_TYPE_F32) {
            return 0;
        }
    }
    if (cur->nb[0] != sizeof(float) || cur->ne[1] != 1 || cur->ne[3] != 1 || !ggml_is_contiguous(stack) ||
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
static int ggml_cuda_try_fuse_loop_ctrl(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i) {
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
    if ((wd->type != GGML_TYPE_F32 && wd->type != GGML_TYPE_BF16) || wf->type != wd->type || wg->type != wd->type) {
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

    ggml_cuda_op_loop_ctrl(*cuda_ctx, cur, msg, ggml_get_op_params_f32(nd[1], 0), wd, wg, wf, nd[3], dst);
    return n - 1;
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
static __device__ __forceinline__ void inkling_bias_tile(int head, int stripe, inkling_clip r,
        const float4 * weights, const float * sinks, float * dst) {
    const int col = stripe*128 + threadIdx.y*32 + threadIdx.x;
    float data[4];
    r.apply<16, true>(head, data);
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float4 w = weights[col*4 + j];
        sum += w.x*__shfl_sync(0xffffffffu, data[0], 4*j);
        sum += w.y*__shfl_sync(0xffffffffu, data[0], 4*j+1);
        sum += w.z*__shfl_sync(0xffffffffu, data[0], 4*j+2);
        sum += w.w*__shfl_sync(0xffffffffu, data[0], 4*j+3);
    }
    dst[head*1025 + col] = sum - sinks[head];
    if (col == 0) { dst[head*1025 + 1024] = 0.0f - sinks[head]; }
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
template<bool with_bias>
static __global__ void inkling_local_qkv(inkling_clip q, inkling_clip k, const float4 * v, const float eps,
        const int64_t * ki, const int64_t * vi, float * dst, half * keys, half * values,
        inkling_clip r, const float4 * weights, const float * sinks, float * bias) {
    if constexpr (with_bias) {
        if (blockIdx.x >= 10) {
            const int tile = blockIdx.x - 10;
            inkling_bias_tile(tile / 8, tile % 8, r, weights, sinks, bias);
            return;
        }
    }
    const int row = blockIdx.x*blockDim.y + threadIdx.y;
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
        k.apply<128, false>(h, data);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            keys[*ki*1024 + h*128 + lane + 32*j] = __float2half(data[j]);
        }
    } else {
        const int i = (row - 32)*32 + lane;
        const float4 a = v[i];
        float sum = a.x*a.x + a.y*a.y + a.z*a.z + a.w*a.w;
        sum = block_reduce<block_reduce_method::SUM, 32>(sum, (float *) nullptr);
        const float inv = rsqrtf(sum/128.0f + eps);
        auto * out = (half2 *) (values + *vi*1024 + i*4);
        out[0] = __floats2half2_rn(inv*a.x, inv*a.y);
        out[1] = __floats2half2_rn(inv*a.z, inv*a.w);
    }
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
        const inkling_bias_args * bias = nullptr) {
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
    // Four warps per block handle 40 Q/K/V rows in ten blocks. Each
    // of the 24 heads has eight 128-column bias tiles.
    const dim3 grid(bias ? 10 + 24*8 : 40);
    const ggml_cuda_kernel_launch_params params(grid, dim3(32, bias ? 4 : 1), 0, ctx->stream());
    auto kernel = bias ? inkling_local_qkv<true> : inkling_local_qkv<false>;
    ggml_cuda_kernel_launch(kernel, params, q, k, (const float4 *) a[6]->data,
            ggml_get_op_params_f32(a[7], 0), (const int64_t *) a[9]->src[1]->data, (const int64_t *) a[11]->src[1]->data,
            (float *) a[2]->data, (half *) a[9]->data, (half *) a[11]->data,
            bias ? bias->clip : inkling_clip{}, bias ? (const float4 *) bias->weights->data : nullptr,
            bias ? (const float *) bias->sinks->data : nullptr, bias ? (float *) bias->dst->data : nullptr);
    return n-1;
}

static int try_inkling_local_bias(ggml_backend_cuda_context * ctx, ggml_cgraph * graph, int i) {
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
        if (const int extra = try_inkling_local_qkv(ctx, graph, j+1, &bias)) {
            return n + 1 + extra;
        }
    }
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

// All six independent projections have 2304 columns. Keep the 256-thread
// MMVF accumulation order and its reduction tree, including zero padding.
template<int offset>
static __global__ void inkling_projections(
        inkling_projection q, inkling_projection g, inkling_projection k,
        inkling_projection v, inkling_projection r, inkling_projection sink) {
    const int row = offset + blockIdx.x;
    const int tid = threadIdx.x;
    const inkling_projection p = row < 3072 ? q : row < 6144 ? g : row < 7168 ? k :
                                 row < 8192 ? v : row < 8576 ? r : sink;
    const int first = row < 3072 ? 0 : row < 6144 ? 3072 : row < 7168 ? 6144 :
                      row < 8192 ? 7168 : row < 8576 ? 8192 : 8576;
    const nv_bfloat162 * w = p.weights + (row - first)*1152;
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
    constexpr int rows[] = {3072, 3072, 1024, 1024, 384, 24};
    if (graph->nodes[i]->ne[0] != rows[0] || i + 6 > graph->n_nodes ||
            ggml_cuda_info().devices[ctx->device].cc != GGML_CUDA_CC_AMPERE_GA10X || !ctx->stream_context().concurrent_events.empty()) {
        return 0;
    }
    inkling_projection p[6];
    int outputs[6];
    for (int j = 0; j < 6; ++j) {
        const ggml_tensor * dst = graph->nodes[i+j];
        if (dst->op != GGML_OP_MUL_MAT || !(dst->flags & GGML_TENSOR_FLAG_COMPUTE) ||
                dst->type != GGML_TYPE_F32 || !ggml_is_vector(dst) || dst->ne[0] != rows[j] || !ggml_is_contiguous(dst)) {
            return 0;
        }
        const ggml_tensor * w = dst->src[0], * x = dst->src[1];
        if (w->type != GGML_TYPE_BF16 || !ggml_is_matrix(w) || w->ne[0] != 2304 || w->ne[1] != rows[j] ||
                x->type != GGML_TYPE_F32 || !ggml_is_vector(x) || x->ne[0] != 2304 ||
                !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !w->buffer || ggml_backend_buffer_get_type(w->buffer) != ggml_backend_cuda_buffer_type(ctx->device) ||
                (uintptr_t(w->data) % alignof(nv_bfloat162)) || (uintptr_t(x->data) % alignof(float2))) {
            return 0;
        }
        for (int b = 0; b < j; ++b) {
            const uintptr_t a0 = uintptr_t(p[b].output), a1 = uintptr_t(dst->data);
            if ((a0 < a1 + sizeof(float)*rows[j] && a1 < a0 + sizeof(float)*rows[b]) ||
                    graph->nodes[i+b] == x || graph->nodes[i+b] == w) {
                return 0;
            }
        }
        outputs[j] = i+j;
        p[j] = {(const nv_bfloat162 *) w->data, (const float2 *) x->data, (float *) dst->data};
    }
    if (!ggml_cuda_check_fusion_memory_ranges(graph, i, 6, outputs, 6, nullptr, true)) {
        // V can reuse the storage that held the K input. Separate the two
        // groups on the same stream so K finishes before V can overwrite it.
        if (!ggml_cuda_check_fusion_memory_ranges(graph, i,   3, outputs,   3, nullptr, true) ||
            !ggml_cuda_check_fusion_memory_ranges(graph, i+3, 3, outputs+3, 3, nullptr, true)) {
            return 0;
        }
        const ggml_cuda_kernel_launch_params first(dim3(7168), dim3(256), 0, ctx->stream());
        const ggml_cuda_kernel_launch_params last(dim3(1432), dim3(256), 0, ctx->stream());
        ggml_cuda_kernel_launch(inkling_projections<0>, first, p[0], p[1], p[2], p[3], p[4], p[5]);
        ggml_cuda_kernel_launch(inkling_projections<7168>, last, p[0], p[1], p[2], p[3], p[4], p[5]);
        return 5;
    }
    const ggml_cuda_kernel_launch_params params(dim3(8600), dim3(256), 0, ctx->stream());
    ggml_cuda_kernel_launch(inkling_projections<0>, params, p[0], p[1], p[2], p[3], p[4], p[5]);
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
