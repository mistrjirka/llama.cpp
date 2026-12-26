// Neutrino 2. One warp handles one head. These signs were measured with
// unit impulses in the public runtime. The codebook is a fit to random
// input/output pairs. No vendor implementation is needed to run this op.
namespace n2kv {
static __device__ __constant__ unsigned signs[8][8][4] = {
    {
        { 0xfa67f996u, 0x892da039u, 0xab3b8663u, 0xc6674106u },
        { 0xa80d97a1u, 0x91a3e41au, 0xc3b01b1fu, 0x1aaa209fu },
        { 0x27f82ae0u, 0xf4a656d4u, 0x8599259fu, 0x37776e22u },
        { 0x6333324au, 0x493ce4fau, 0x5cfa0f17u, 0xc613e714u },
        { 0x2a25e9adu, 0x1fc022cbu, 0xe308296bu, 0x395565d7u },
        { 0x9192bc1bu, 0x12114f64u, 0xe0f31cffu, 0xac30b923u },
        { 0x246cfb66u, 0xae1666dfu, 0x2a6fd093u, 0x3e1ab0dau },
        { 0xfd50730bu, 0x64c305f7u, 0x38b7e14au, 0x0ba02df9u },
    },
    {
        { 0xfb4a32c7u, 0x45363463u, 0xa8330e1bu, 0xbb621ce6u },
        { 0xd106f868u, 0xc8d50086u, 0x82d8d28du, 0xca3f2597u },
        { 0xec1dd77eu, 0xc6a05555u, 0x816cf628u, 0x60134393u },
        { 0x32d88de5u, 0xa948c30au, 0x63bb52bfu, 0xaa35a9b7u },
        { 0x97265ed1u, 0x21680eb7u, 0x5f5fe6a3u, 0x33ee9c24u },
        { 0x2e821a0eu, 0x7a9b4f3eu, 0xf93a82c1u, 0x284f29c0u },
        { 0xbf8f9a0cu, 0xd9531283u, 0xe2e102bdu, 0xe61c22f4u },
        { 0x6b248772u, 0xef408885u, 0x2227bc9cu, 0x2ecb945cu },
    },
    {
        { 0x1c5b6a61u, 0x5aa42042u, 0x9fbcbfdeu, 0xc005d049u },
        { 0x4d795485u, 0xd1932227u, 0x6fdfae27u, 0x75a8633cu },
        { 0x57e3284eu, 0x4ccbeb39u, 0x8dac94c8u, 0x94e27db3u },
        { 0x2a7c5528u, 0x2989a2d5u, 0x1be31e27u, 0xf7890f28u },
        { 0xb9415055u, 0x518fb081u, 0x2e48f687u, 0x68f6c1acu },
        { 0xf922c62eu, 0x129bb293u, 0x44e81857u, 0x25cff8f3u },
        { 0xa4f42d63u, 0x9752bfc7u, 0x07d099ebu, 0xe87910aeu },
        { 0xec9e1f66u, 0xf9b24340u, 0x9a7ea87bu, 0xe736897bu },
    },
    {
        { 0x5fb13657u, 0x6bca5c1eu, 0xe3e6ce5bu, 0x0689a3a0u },
        { 0xd5da89f4u, 0x182ef04cu, 0xdc039f9du, 0x3bb07f9au },
        { 0x35c2fcabu, 0x6fb50686u, 0xbeabe69au, 0xbece2c72u },
        { 0x4dc3cda8u, 0xcd4fa8c4u, 0x8b046218u, 0x0ba12d61u },
        { 0x8cada942u, 0x2fb89b5du, 0x1163171au, 0x7da27adcu },
        { 0x7980772du, 0x81473c2eu, 0x070fb962u, 0x5295e189u },
        { 0x34c93e81u, 0xefc61685u, 0x334e5728u, 0x989ade0cu },
        { 0xe9a742fau, 0x859ae4e4u, 0x79e32699u, 0x9d335525u },
    },
    {
        { 0x48ec8fc7u, 0x49007c07u, 0x9a0a2a0eu, 0x2efe1bedu },
        { 0x2fc1fed3u, 0x4d08fc71u, 0x26584c16u, 0x7018991cu },
        { 0xa90df07fu, 0x985e9acau, 0x3e55b385u, 0x653e4720u },
        { 0x02111abcu, 0xcc9c1eb7u, 0x354ff586u, 0x8fbbb6a6u },
        { 0x53f5a702u, 0x558a990du, 0xb182ebadu, 0xc848f8c9u },
        { 0x111c3529u, 0x74af9cf5u, 0x29a7a5f2u, 0x64a6b372u },
        { 0x41da92e6u, 0xc43d9a8cu, 0x0afbc77eu, 0xb45a1ad6u },
        { 0x9f2035c2u, 0x02889c9du, 0x6b55c3f6u, 0xbc86d641u },
    },
    {
        { 0x4226f454u, 0x75088112u, 0x9d24ce22u, 0x48e7227cu },
        { 0x89bc65d9u, 0x6a32088eu, 0x6d69b826u, 0xcb2e1139u },
        { 0x83b1461bu, 0x593df62fu, 0x6cf58198u, 0xafee9f78u },
        { 0x184bb9d0u, 0x4eaf2756u, 0xd91a3c36u, 0xf61a09b8u },
        { 0x42faa894u, 0x574bb0fcu, 0x4aad0f24u, 0x65593e5cu },
        { 0xe89e2620u, 0x4bf490ccu, 0x0abddb3fu, 0x3502f83fu },
        { 0xd152d790u, 0x7448f69du, 0xb03813deu, 0x0fa1b462u },
        { 0x8d40b74cu, 0x55f4207bu, 0x564b531cu, 0x7b12d26au },
    },
    {
        { 0x48985b59u, 0x367de06cu, 0x21909e63u, 0x4549b6ffu },
        { 0x31588ca4u, 0x192bbe44u, 0x36725dafu, 0xb47ec3deu },
        { 0x24c2dd08u, 0x7fa346cfu, 0x6fc84e50u, 0x47bfa916u },
        { 0x9c3ac5edu, 0x7b365c51u, 0x2eb78721u, 0xa206555fu },
        { 0x07217bdbu, 0x574d8abbu, 0x0d6bd95du, 0x01dfd615u },
        { 0xc8f441d9u, 0xc9edb4fbu, 0xf7c0de8du, 0xa1e89ad6u },
        { 0xf5f199fbu, 0x75bf645bu, 0x952122e6u, 0x1e53fa4au },
        { 0x0560650cu, 0x7e0dc66du, 0xb02e30b2u, 0xd2d954bau },
    },
    {
        { 0x391153c7u, 0x88420049u, 0x940c7496u, 0x5c94cecdu },
        { 0x298f66a6u, 0xec7625ddu, 0xe9acb43bu, 0x3db5cf20u },
        { 0xebc8ea29u, 0xfa69fac9u, 0xb53c4c7au, 0xbe0dd27au },
        { 0xa4656438u, 0x7b06fc43u, 0xf940a1bfu, 0x53f52eaau },
        { 0x4afa7bd1u, 0x733454a1u, 0x06c8867fu, 0x7042f844u },
        { 0x20955eddu, 0x48e8b90cu, 0x4e1f2f86u, 0x12535b5au },
        { 0xb29c87afu, 0x1c93a18cu, 0x55788a1du, 0xff700829u },
        { 0x91b943a9u, 0x99755292u, 0x208906bdu, 0xe5d140a5u },
    },
};

static __device__ __forceinline__ void transform(float (&x)[4]) {
    const float a = x[0]+x[1], b = x[0]-x[1], c = x[2]+x[3], d = x[2]-x[3];
    x[0] = a+c; x[1] = b+d; x[2] = a-c; x[3] = b-d;
#pragma unroll
    for (int step = 1; step < 32; step *= 2) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float other = __shfl_xor_sync(0xffffffff, x[i], step);
            x[i] = other + ((threadIdx.x & step) ? -x[i] : x[i]);
        }
    }
}

static __device__ __forceinline__ int encode(float x) {
    const float a = fabsf(x);
    const int i = (a > .252175f) + (a > .511156f) + (a > .783780f) + (a > 1.079040f)
                + (a > 1.411753f) + (a > 1.811068f) + (a > 2.354897f);
    return x > 0 ? 8+i : 7-i;
}

static __device__ __forceinline__ float decode(unsigned v) {
    const int i = v >= 8 ? v-8 : 7-v;
    const float lo = i < 2 ? (i == 0 ? .125200f : .379149f) : (i == 2 ? .643158f : .924397f);
    const float hi = i < 6 ? (i == 4 ? 1.233675f : 1.589826f) : (i == 6 ? 2.032304f : 2.677483f);
    return (v >= 8 ? 1.f : -1.f)*(i < 4 ? lo : hi);
}

// Rows are token-major. Each row has 8x64 data bytes followed by 8 half
// scales. This keeps 16-bit stores aligned even for odd cache positions.
static __global__ void store(unsigned short * cache, const float * src, const int64_t * rows,
                            int layer, int stride, int limit) {
    const int head = threadIdx.y;
    const int lane = threadIdx.x;
    const int64_t row = rows[blockIdx.x];
    if (row < 0 || row >= limit) {
        return;
    }
    const unsigned bits = signs[layer][head][lane/8] >> (4*(lane%8));
    float x[4], norm = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float u = __bfloat162float(__float2bfloat16(src[blockIdx.x*stride + head*128 + lane*4+i]));
        norm += u*u;
        x[i] = (bits >> i & 1) ? u : -u;
    }
#pragma unroll
    for (int i = 16; i; i /= 2) {
        norm += __shfl_xor_sync(0xffffffff, norm, i);
    }
    transform(x);
    const float inv = norm > 0 ? rsqrtf(norm) : 0;
    unsigned short packed = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        packed |= encode(x[i]*inv) << (4*i);
    }
    cache[row*264 + head*32 + lane] = packed;
    if (lane == 0) {
        cache[row*264 + 256 + head] = __half_as_ushort(__float2half(sqrtf(norm/128.f)));
    }
}

static __global__ void load(const unsigned short * cache, half * dst, int layer) {
    const int head = threadIdx.y;
    const int lane = threadIdx.x;
    const unsigned bits = signs[layer][head][lane/8] >> (4*(lane%8));
    const unsigned packed = cache[blockIdx.x*264 + head*32 + lane];
    const float scale = __half2float(__ushort_as_half(cache[blockIdx.x*264 + 256 + head]))*.08838834765f;
    float x[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        x[i] = decode((packed >> (4*i)) & 15);
    }
    transform(x);
    half out[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float u = ((bits >> i & 1) ? scale : -scale)*x[i];
        out[i] = __float2half(__bfloat162float(__float2bfloat16(u)));
    }
    const int offset = blockIdx.x*1024 + head*128 + lane*4;
    dst[offset]   = out[0]; dst[offset+1] = out[1];
    dst[offset+2] = out[2]; dst[offset+3] = out[3];
}

static bool supported(const ggml_tensor * op) {
    const ggml_tensor * c = op->src[0];
    const int layer = op->op_params[GGML_INTERNAL_OP_PARAMS];
    if (!c || c->type != GGML_TYPE_I8 || c->ne[0] != 528 || !ggml_is_contiguous(c) || layer < 0 || layer >= 8) {
        return false;
    }
    const ggml_tensor * s = op->src[1];
    if (!s) {
        return op->type == GGML_TYPE_F16 && op->ne[0] == 128 && op->ne[1] == 8 &&
               op->ne[2] <= c->ne[1] && op->ne[3] == 1 && ggml_is_contiguous(op);
    }
    const ggml_tensor * r = op->src[2];
    return op->type == GGML_TYPE_I8 && r && r->type == GGML_TYPE_I64 && ggml_is_contiguous(r) &&
           ggml_nelements(r) == s->ne[1] && s->type == GGML_TYPE_F32 && s->ne[0] == 1024 && s->nb[0] == 4;
}

static void run(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int layer = dst->op_params[GGML_INTERNAL_OP_PARAMS];
    const auto * s = dst->src[1];
    if (s) {
        store<<<s->ne[1], dim3(32,8), 0, ctx.stream()>>>((unsigned short *) dst->data,
                (const float *) s->data, (const int64_t *) dst->src[2]->data, layer, s->nb[1]/4, dst->ne[1]);
    } else {
        load<<<dst->ne[2], dim3(32,8), 0, ctx.stream()>>>((const unsigned short *) dst->src[0]->data,
                (half *) dst->data, layer);
    }
}
} // namespace n2kv


// Decode directly in the transformed basis. For a common orthogonal
// transform T, dot(Tq, Tk) == dot(q,k) and T^-1 commutes with weighted
// sums. Reuse each packed row for all three queries in the same KV group.
namespace n2kv {
struct partial {
    float x[128];
    float peak, sum;
};

struct accumulator {
    float x[4] = {};
    float peak = -FLT_MAX, sum = 0.f;

    __device__ __forceinline__ void add(float score, float weight, const float * v, float scale) {
        const float m = fmaxf(peak, score);
        const float a = __expf(peak-m), b = __expf(score-m);
        peak = m;
        sum = sum*a + weight*b;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            x[i] = x[i]*a + (scale*b)*v[i];
        }
    }

    __device__ __forceinline__ void put(partial * p) const {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            p->x[threadIdx.x*4+i] = x[i];
        }
        if (!threadIdx.x) {
            p->peak = peak;
            p->sum = sum;
        }
    }

    __device__ __forceinline__ void merge(const partial * p) {
        add(p->peak, p->sum, p->x + 4*threadIdx.x, 1.f);
    }
};

static constexpr int tile = 128;
template<int tokens>
static __global__ void attend(const unsigned short * k, const unsigned short * v, const float * q,
                              const half * mask, const float * bias, const int * pos, partial * parts,
                              int n, int bins, int layer, float qscale, bool dense) {
    // One guess verifies two tokens. Read each packed row and its
    // scales once for both. Each token keeps its own causal mask,
    // positional bias and softmax state for three query heads.
    constexpr int heads = 3*tokens;
    const int nq = gridDim.x/8;
    const int h = blockIdx.x/nq;
    const int token = (blockIdx.x%nq)*tokens;
    q += token*3072;
    mask += token*n;
    bias += token*24*bins;
    if (dense) { pos += token*n; }
    parts += token*24*gridDim.y;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const unsigned bits = signs[layer][h][lane/8] >> (4*(lane%8));
    // Two coefficients per byte, so a lane needs two lookups per vector.
    __shared__ float2 lut[256];
    const int tid = warp*32 + lane;
    const float lo = decode(lane & 15);
    lut[tid]     = make_float2(lo, decode(tid >> 4));
    lut[tid+128] = make_float2(lo, decode(8 + (tid >> 4)));
    // Each lane fetches metadata for one of this warp's 32 keys.
    // The full warp consumes each lane's record during its iteration.
    const int ri = blockIdx.y*tile+warp+4*lane;
    const int rr = min(n-1, ri);
    const float key_scale = __half2float(__ushort_as_half(k[rr*264+256+h]))*(.08838834765f*qscale);
    const float val_scale = __half2float(__ushort_as_half(v[rr*264+256+h]));
    float query[heads][4], offsets[heads], masks[tokens];
    bool uniform = ri < n;
#pragma unroll
    for (int t = 0; t < tokens; ++t) {
        const int kp = pos[rr+(dense ? t*n : 0)], qp = dense ? 0 : pos[n+token+t];
        const unsigned dist = unsigned(qp)-unsigned(kp);
        const int bin = dense ? kp : (kp >= 0 && qp >= 0 && dist < unsigned(bins-1) ? int(dist) : bins-1);
        masks[t] = __half2float(mask[t*n+rr]);
        uniform = uniform && bin == bins-1 && __float_as_uint(masks[t]) == 0;
#pragma unroll
        for (int j = 0; j < 3; ++j) {
            const int head = t*24 + h*3+j;
            offsets[t*3+j] = unsigned(bin) < unsigned(bins) ? bias[head*bins+bin] : 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float a = q[head*128+lane*4+i];
                query[t*3+j][i] = (bits >> i & 1) ? a : -a;
            }
            transform(query[t*3+j]);
        }
    }
    __syncthreads();
    accumulator acc[heads];
    // Each warp processes 32 keys. For a fully visible, distant tile
    // all keys use the same terminal bin. Skip the mask and bias shuffles.
    auto accumulate = [&](auto common) {
        constexpr bool clipped = decltype(common)::value;
        const int stop = int(blockIdx.y+1)*tile;
        const int end = clipped ? stop : min(n, stop);
#pragma unroll (tokens == 1 ? 4 : 2)
        for (int r = blockIdx.y*tile+warp; r < end; r += 4) {
            const int offset = r*264 + h*32 + lane;
            const unsigned kb = k[offset], vb = v[offset];
            const int it = (r - blockIdx.y*tile)/4;
            const float ks = __shfl_sync(0xffffffffu, key_scale, it);
            const float vs = __shfl_sync(0xffffffffu, val_scale, it);
            float dots[heads] = {};
            float values[4];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const float2 key = lut[(kb >> (8*i)) & 255];
                const float2 val = lut[(vb >> (8*i)) & 255];
                values[2*i] = val.x;
                values[2*i+1] = val.y;
#pragma unroll
                for (int j = 0; j < heads; ++j) {
                    dots[j] += key.x*query[j][2*i];
                    dots[j] += key.y*query[j][2*i+1];
                }
            }
            // Reduce three heads together, keeping the original addition
            // tree (16, 8, 4, 2, 1). The first exchange leaves head 0 in
            // lanes 0..15 and head 1 in lanes 16..31. The second gives
            // lanes 8..15 and 24..31 to head 2. Broadcast from one lane
            // per head after the three independent eight-lane reductions.
#pragma unroll
            for (int j = 0; j < heads; j += 3) {
                const float a = (lane & 16 ? dots[j+1] : dots[j]) +
                    __shfl_xor_sync(0xffffffffu, lane & 16 ? dots[j] : dots[j+1], 16);
                const float b = dots[j+2] + __shfl_xor_sync(0xffffffffu, dots[j+2], 16);
                float c = (lane & 8 ? b : a) + __shfl_xor_sync(0xffffffffu, lane & 8 ? a : b, 8);
#pragma unroll
                for (int step = 4; step; step /= 2) {
                    c += __shfl_xor_sync(0xffffffffu, c, step);
                }
                dots[j]   = __shfl_sync(0xffffffffu, c, 0);
                dots[j+1] = __shfl_sync(0xffffffffu, c, 16);
                dots[j+2] = __shfl_sync(0xffffffffu, c, 8);
            }
#pragma unroll
            for (int j = 0; j < heads; ++j) {
                const float m = clipped ? 0.f : __shfl_sync(0xffffffffu, masks[j/3], it);
                if (m == -INFINITY) {
                    continue;
                }
                const float bias_val = clipped ? offsets[j] : __shfl_sync(0xffffffffu, offsets[j], it);
                // Keep the multiplication rounded before adding bias, even
                // when the compiler can eliminate the zero mask.
                const float scaled = clipped ? __fmul_rn(dots[j], ks) : dots[j]*ks + m;
                acc[j].add(scaled + bias_val, 1.f, values, vs);
            }
        }
    };
    if (__all_sync(0xffffffffu, uniform)) {
        accumulate(std::true_type{});
    } else {
        accumulate(std::false_type{});
    }
    __shared__ partial tmp[heads][4];
#pragma unroll
    for (int j = 0; j < heads; ++j) {
        acc[j].put(&tmp[j][warp]);
    }
    __syncthreads();
    for (int j = warp; j < heads; j += 4) {
        accumulator combined;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            combined.merge(&tmp[j][i]);
        }
        combined.put(parts + (24*(j/3)+3*h+j%3)*gridDim.y + blockIdx.y);
    }
}

static __global__ void finish(const partial * parts, const float * sinks, float * result, int count, int layer) {
    const int token = blockIdx.y;
    parts += token*24*count;
    result += token*3072;
    const int h = blockIdx.x;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    __shared__ partial tmp[16];
    accumulator a;
    for (int i = warp; i < count; i += 16) {
        a.merge(&parts[h*count+i]);
    }
    a.put(&tmp[warp]);
    __syncthreads();
    if (warp == 0) {
        accumulator total;
        total.peak = sinks[h];
        total.sum = 1.f;
        for (int i = 0; i < 16; ++i) {
            total.merge(&tmp[i]);
        }
        transform(total.x);
        const unsigned bits = signs[layer][h/3][lane/8] >> (4*(lane%8));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float val = total.x[i]*(.08838834765f/total.sum);
            result[h*128+lane*4+i] = (bits >> i & 1) ? val : -val;
        }
    }
}

static bool direct_supported(const ggml_tensor * op) {
    const auto * a = op->src;
    const int n = op->op_params[GGML_INTERNAL_OP_PARAMS+1];
    const int l = op->op_params[GGML_INTERNAL_OP_PARAMS];
    const ggml_type types[] = {GGML_TYPE_I8, GGML_TYPE_I8, GGML_TYPE_F32, GGML_TYPE_F16,
                               GGML_TYPE_F32, GGML_TYPE_I32, GGML_TYPE_F32};
    for (int i = 0; i < 7; ++i) {
        if (!a[i] || a[i]->type != types[i] || !ggml_is_contiguous(a[i])) {
            return false;
        }
    }
    const int nq = op->ne[1];
    return nq >= 1 && nq <= 9 && n > 0 && n <= 1048576 && l >= 0 && l < 8 &&
           a[0]->ne[0] == 528 && a[0]->ne[1] >= n && ggml_are_same_shape(a[0], a[1]) &&
           a[2]->ne[0] == 128 && ggml_nelements(a[2]) == 3072*nq &&
           a[3]->ne[0] == n && ggml_nelements(a[3]) >= n*nq &&
           a[4]->ne[1] == 24 && a[4]->ne[2] == nq &&
           ((a[5]->ne[0] == n+nq && ggml_nelements(a[5]) == n+nq) ||
            (a[5]->ne[0] == n && ggml_nelements(a[5]) == n*nq)) &&
           ggml_nelements(a[6]) == 24 && op->type == GGML_TYPE_F32 && ggml_nelements(op) == 3072*nq;
}

static void direct_run(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const auto * a = dst->src;
    const int l = dst->op_params[GGML_INTERNAL_OP_PARAMS];
    const int n = dst->op_params[GGML_INTERNAL_OP_PARAMS+1];
    float scale;
    memcpy(&scale, &dst->op_params[GGML_INTERNAL_OP_PARAMS+2], sizeof(scale));
    const int count = (n+tile-1)/tile;
    const int nq = dst->ne[1];
    ggml_cuda_pool_alloc<partial> parts(ctx.pool(), 24*count*nq);
    const int tokens = nq%2 == 0 ? 2 : 1;
    const auto kernel = tokens == 2 ? attend<2> : attend<1>;
    kernel<<<dim3(8*(nq/tokens),count), dim3(32,4), 0, ctx.stream()>>>(
            (const unsigned short *)a[0]->data, (const unsigned short *)a[1]->data, (const float *)a[2]->data,
            (const half *)a[3]->data, (const float *)a[4]->data, (const int *)a[5]->data,
            parts.get(), n, a[4]->ne[0], l, scale, a[5]->ne[0] == n);
    finish<<<dim3(24,nq), dim3(32,16), 0, ctx.stream()>>>(parts.get(), (const float *)a[6]->data,
            (float *)dst->data, count, l);
}
} // namespace n2kv
