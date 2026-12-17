// src/models/qwen4exp/prefill/clef_head.cu - Clef-2's joint schema head on the GPU (prefill/clef_head.hpp): the forward
// pass, every step of which mirrors JointSchemaHead.forward for one record (no padding, so no masks).  The weights'
// upload and the workspace are clef_head_load.cpp.
#include "clef_head_impl.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <type_traits>

namespace basalt::prefill {

namespace {

constexpr float kLnEps = 1e-5f;
constexpr float kNormEps = 1e-12f;   // F.normalize
constexpr float kCosEps = 1e-8f;     // F.cosine_similarity
constexpr int kBlock = 256;
constexpr int kMaxOptions = 8192;    // a question's options: option_summary_kernel holds their weights in shared memory

// ---------------------------------------------------------------- reductions

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
// Every thread of the block gets the sum; `sh` holds 32 floats and is free again on return.
template <bool Max = false>
__device__ float block_reduce(float v, float* sh) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    v = Max ? warp_max(v) : warp_sum(v);
    if (lane == 0) sh[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float t = lane < nw ? sh[lane] : (Max ? -INFINITY : 0.0f);
        t = Max ? warp_max(t) : warp_sum(t);
        if (lane == 0) sh[0] = t;
    }
    __syncthreads();
    const float r = sh[0];
    __syncthreads();
    return r;
}

__device__ __forceinline__ float gelu(float x) { return 0.5f * x * (1.0f + erff(x * 0.70710678118654752f)); }

// mean and 1/sqrt(var + eps) of a row of D values, two passes as torch's LayerNorm
__device__ void row_stats(const float* x, int D, float* sh, float& mean, float& inv) {
    float s = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) s += x[i];
    mean = block_reduce(s, sh) / (float) D;
    float v = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float d = x[i] - mean;
        v += d * d;
    }
    inv = 1.0f / sqrtf(block_reduce(v, sh) / (float) D + kLnEps);
}

// ---------------------------------------------------------------- kernels

// y = LayerNorm(x) * w + b per row (one block a row); x and y may be the same rows.  `add`: y += instead.
template <class Out>
__global__ void layer_norm_kernel(const float* x, int64_t ldx, const bf16* w, const bf16* b, Out* y, int64_t ldy, int D,
                                  bool add) {
    __shared__ float sh[32];
    const float* xr = x + (int64_t) blockIdx.x * ldx;
    Out* yr = y + (int64_t) blockIdx.x * ldy;
    float mean, inv;
    row_stats(xr, D, sh, mean, inv);
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = (xr[i] - mean) * inv * __bfloat162float(w[i]) + __bfloat162float(b[i]);
        if constexpr (std::is_same_v<Out, bf16>)
            yr[i] = __float2bfloat16_rn(v);
        else
            yr[i] = add ? yr[i] + v : v;
    }
}

__global__ void to_bf16_kernel(const float* x, bf16* y, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        y[i] = __float2bfloat16_rn(x[i]);
}

// The rows [row0, row0 + n) of a chunk (hidden holds row0 first) added to each span's sum of LayerNormed rows, before
// the norm's weight and bias (one block a span; each thread owns its columns of out[s], so the sums need no atomics).
__global__ void span_sum_kernel(const float* hidden, int row0, int n, const int2* spans, float* out, int D) {
    __shared__ float sh[32];
    const int2 sp = spans[blockIdx.x];
    const int a = max(sp.x, row0), b = min(sp.y, row0 + n);
    float* o = out + (int64_t) blockIdx.x * D;
    for (int r = a; r < b; ++r) {
        const float* xr = hidden + (int64_t) (r - row0) * D;
        float mean, inv;
        row_stats(xr, D, sh, mean, inv);
        for (int i = threadIdx.x; i < D; i += blockDim.x) o[i] += (xr[i] - mean) * inv;
    }
}

// out[s] = the span's mean of LayerNorm(row) * w + b, from its sum
__global__ void span_finish_kernel(const int2* spans, const bf16* w, const bf16* b, float* out, int D) {
    const int2 sp = spans[blockIdx.x];
    float* o = out + (int64_t) blockIdx.x * D;
    const float n = (float) (sp.y - sp.x);
    for (int i = threadIdx.x; i < D; i += blockDim.x) o[i] = o[i] / n * __bfloat162float(w[i]) + __bfloat162float(b[i]);
}

// The products of the few option and field rows: Y[M, N] = X[M, K] . W[N, K]^T in FP32 against the BF16 weights, the
// reference's arithmetic (cuBLAS takes BF16 or FP32 on both sides, and an FP32 copy of the head would double its VRAM).
// A block takes kThinRows rows of X through shared memory in K-steps of kThinK and 16 columns of W, two a warp, each
// lane a strided share of K; K a multiple of kThinK.
constexpr int kThinRows = 16, kThinColsPerWarp = 2, kThinWarps = 8;
using clef_impl::kThinK;
constexpr int kThinCols = kThinWarps * kThinColsPerWarp;
enum ThinFlags : int { kBias = 1, kGelu = 2, kAccumulate = 4 };

__global__ void __launch_bounds__(kThinWarps * 32)
    thin_kernel(const float* __restrict__ X, int64_t ldx, const bf16* __restrict__ W, const bf16* __restrict__ bias,
                float* Y, int64_t ldy, int M, int N, int K, int flags) {
    __shared__ __align__(16) float xs[kThinRows][kThinK];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int m0 = blockIdx.y * kThinRows, n0 = blockIdx.x * kThinCols + warp * kThinColsPerWarp;
    float acc[kThinColsPerWarp][kThinRows];
#pragma unroll
    for (int c = 0; c < kThinColsPerWarp; ++c)
#pragma unroll
        for (int r = 0; r < kThinRows; ++r) acc[c][r] = 0.0f;
    for (int k0 = 0; k0 < K; k0 += kThinK) {
        __syncthreads();
        for (int i = threadIdx.x; i < kThinRows * kThinK / 4; i += blockDim.x) {
            const int r = i / (kThinK / 4), c = (i % (kThinK / 4)) * 4;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (m0 + r < M) v = *reinterpret_cast<const float4*>(X + (int64_t) (m0 + r) * ldx + k0 + c);
            *reinterpret_cast<float4*>(&xs[r][c]) = v;
        }
        __syncthreads();
        for (int kk = lane * 2; kk < kThinK; kk += 64) {
            float2 wv[kThinColsPerWarp];
#pragma unroll
            for (int c = 0; c < kThinColsPerWarp; ++c) {
                const int n = n0 + c;
                wv[c] = n < N ? __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(W + (int64_t) n * K + k0 + kk))
                              : make_float2(0.0f, 0.0f);
            }
#pragma unroll
            for (int r = 0; r < kThinRows; ++r) {
                const float2 xv = *reinterpret_cast<const float2*>(&xs[r][kk]);
#pragma unroll
                for (int c = 0; c < kThinColsPerWarp; ++c) acc[c][r] = fmaf(wv[c].x, xv.x, fmaf(wv[c].y, xv.y, acc[c][r]));
            }
        }
    }
    // after the butterfly every lane holds every sum; lane c * kThinRows + r stores (c, r)
    float mine = 0.0f;
#pragma unroll
    for (int c = 0; c < kThinColsPerWarp; ++c)
#pragma unroll
        for (int r = 0; r < kThinRows; ++r) {
            const float v = warp_sum(acc[c][r]);
            if (lane == c * kThinRows + r) mine = v;
        }
    static_assert(kThinColsPerWarp * kThinRows == 32, "one stored sum a lane");
    const int c = lane / kThinRows, r = lane % kThinRows, m = m0 + r, n = n0 + c;
    if (m >= M || n >= N) return;
    if (flags & kBias) mine += __bfloat162float(bias[n]);
    if (flags & kGelu) mine = gelu(mine);
    float* y = Y + (int64_t) m * ldy + n;
    *y = (flags & kAccumulate) ? *y + mine : mine;
}

// softmax of each row of `n` values, in place (one block a row)
__global__ void softmax_kernel(float* s, int64_t n) {
    __shared__ float sh[32];
    float* row = s + (int64_t) blockIdx.x * n;
    float m = -INFINITY;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) m = fmaxf(m, row[i]);
    m = block_reduce<true>(m, sh);
    float t = 0.0f;
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) {
        const float e = expf(row[i] - m);
        row[i] = e;
        t += e;
    }
    const float inv = 1.0f / block_reduce(t, sh);
    for (int64_t i = threadIdx.x; i < n; i += blockDim.x) row[i] *= inv;
}

// y[r, :D] += v[:D] for rows r < rows
__global__ void add_row_vector_kernel(float* y, int64_t ldy, const bf16* v, int D, int rows) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < rows * D; i += gridDim.x * blockDim.x)
        y[(int64_t) (i / D) * ldy + i % D] += __bfloat162float(v[i % D]);
}

// r[o] += t[question_of[o]] (the option query's question term)
__global__ void add_gathered_kernel(float* r, const float* t, const int* question_of, int D, int rows) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < rows * D; i += gridDim.x * blockDim.x)
        r[i] += t[(int64_t) question_of[i / D] * D + i % D];
}

// Per question (one block): the softmax over its options of <option, base> / sqrt(D), and the options' weighted sum.
__global__ void option_summary_kernel(const float* opts, const float* base, const int* first, float* summ, int D) {
    extern __shared__ float w[];   // [options of the widest question]
    __shared__ float sh[32];
    const int q = blockIdx.x, o0 = first[q], no = first[q + 1] - o0;
    const float* fld = base + (int64_t) q * D;
    const float scale = 1.0f / sqrtf((float) D);
    for (int o = 0; o < no; ++o) {
        const float* x = opts + (int64_t) (o0 + o) * D;
        float d = 0.0f;
        for (int i = threadIdx.x; i < D; i += blockDim.x) d += x[i] * fld[i];
        d = block_reduce(d, sh);
        if (threadIdx.x == 0) w[o] = d * scale;
    }
    __syncthreads();
    float m = -INFINITY, t = 0.0f;
    for (int o = 0; o < no; ++o) m = fmaxf(m, w[o]);
    for (int o = 0; o < no; ++o) t += expf(w[o] - m);
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float acc = 0.0f;
        for (int o = 0; o < no; ++o) acc += expf(w[o] - m) / t * opts[(int64_t) (o0 + o) * D + i];
        summ[(int64_t) q * D + i] = acc;
    }
}

// fields[q] += base[q] + g + type_embedding[type[q]] (fields holds the option summary's LayerNorm)
__global__ void fields_kernel(float* fields, const float* base, const float* g, const bf16* type_emb, const int* type,
                              int D, int rows) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < rows * D; i += gridDim.x * blockDim.x) {
        const int q = i / D, c = i % D;
        fields[i] += base[i] + g[c] + __bfloat162float(type_emb[(int64_t) type[q] * D + c]);
    }
}

struct ScoreArgs {
    const float* routed;      // [options][W] after the evidence layers
    const float* fields;      // [questions][W] after field_norm
    const float* means;       // the question spans' means, then the options', then the last row (glob)
    const float* lex;         // [options][Dh]
    const int* question_of;   // [options]
    const bf16 *norm_w, *norm_b;
    float* feats;             // [options][4 W]
    float* partial;           // [options]: prior + gate * joint * cos
    int W, Dh, questions, options;
    float prior_scale, joint_scale, gate;
};

// Per option (one block): option_norm of its routed state, the residual scorer's features [f, o, f * o, |f - o|], the
// cosine to its field and the lexical prior against normalize(question + glob).
__global__ void score_features_kernel(const ScoreArgs a) {
    __shared__ float sh[32];
    const int o = blockIdx.x, q = a.question_of[o], W = a.W, Dh = a.Dh;
    const float* x = a.routed + (int64_t) o * W;
    const float* f = a.fields + (int64_t) q * W;
    float* feat = a.feats + (int64_t) o * 4 * W;
    float mean, inv;
    row_stats(x, W, sh, mean, inv);
    float fo = 0.0f, ff = 0.0f, oo = 0.0f;
    for (int i = threadIdx.x; i < W; i += blockDim.x) {
        const float v = (x[i] - mean) * inv * __bfloat162float(a.norm_w[i]) + __bfloat162float(a.norm_b[i]);
        const float fi = f[i];
        feat[i] = fi;
        feat[W + i] = v;
        feat[2 * W + i] = fi * v;
        feat[3 * W + i] = fabsf(fi - v);
        fo += fi * v;
        ff += fi * fi;
        oo += v * v;
    }
    fo = block_reduce(fo, sh);
    ff = block_reduce(ff, sh);
    oo = block_reduce(oo, sh);
    const float* qv = a.means + (int64_t) q * Dh;
    const float* glob = a.means + (int64_t) (a.questions + a.options) * Dh;
    const float* lex = a.lex + (int64_t) o * Dh;
    float la = 0.0f, ll = 0.0f, aa = 0.0f;
    for (int i = threadIdx.x; i < Dh; i += blockDim.x) {
        const float an = qv[i] + glob[i], l = lex[i];
        la += l * an;
        ll += l * l;
        aa += an * an;
    }
    la = block_reduce(la, sh);
    ll = block_reduce(ll, sh);
    aa = block_reduce(aa, sh);
    if (threadIdx.x == 0) {
        const float cosv = fo / fmaxf(sqrtf(ff) * sqrtf(oo), kCosEps);
        const float prior = a.prior_scale * la / (fmaxf(sqrtf(ll), kNormEps) * fmaxf(sqrtf(aa), kNormEps));
        a.partial[o] = prior + a.gate * a.joint_scale * cosv;
    }
}

// logit[o] = partial[o] + gate * (<hidden[o], w> + b), the residual scorer's last layer (one block an option)
__global__ void score_finish_kernel(const float* hidden, const bf16* w, const bf16* b, const float* partial, float gate,
                                    float* logits, int W) {
    __shared__ float sh[32];
    const float* h = hidden + (int64_t) blockIdx.x * W;
    float d = 0.0f;
    for (int i = threadIdx.x; i < W; i += blockDim.x) d += h[i] * __bfloat162float(w[i]);
    d = block_reduce(d, sh);
    if (threadIdx.x == 0) logits[blockIdx.x] = partial[blockIdx.x] + gate * (d + __bfloat162float(b[0]));
}

int grid_for(int64_t n) { return (int) std::min<int64_t>((n + kBlock - 1) / kBlock, 4096); }

}  // namespace

struct ClefHead::Pass {
    const ClefHead& h;
    cudaStream_t stream;
    cublasHandle_t blas;
    const Scratch::Layout& L;
    const Weights& w;
    int64_t W, Dh, F, hd;
    bool blas_ok = true;

    Pass(const ClefHead& head, cudaStream_t s)
        : h(head), stream(s), blas(static_cast<cublasHandle_t>(head.blas_)), L(head.s_->cap), w(*head.w_),
          W(head.cfg_.width), Dh(head.cfg_.hidden), F(head.cfg_.feedforward), hd(head.cfg_.width / head.cfg_.heads) {
        cublasSetStream(blas, stream);
    }
    template <class T> T* d(int64_t off) const { return h.s_->template d<T>(off); }
    void ck(cublasStatus_t s) { blas_ok = blas_ok && s == CUBLAS_STATUS_SUCCESS; }

    template <class Out>
    void ln(const float* in, int64_t ldi, const bf16* nw, const bf16* nb, Out* out, int64_t ldo, int64_t n, int64_t D,
            bool add = false) {
        layer_norm_kernel<<<(unsigned) n, kBlock, 0, stream>>>(in, ldi, nw, nb, out, ldo, (int) D, add);
    }
    // Y[M, n] (ldy) = X[M, K] (ldx) . Wt[n, K]^T, FP32 rows against BF16 weights
    void thin(const float* X, int64_t ldx, const bf16* Wt, const bf16* b, float* Y, int64_t ldy, int64_t M, int64_t n,
              int64_t K, int flags) {
        const dim3 grid((unsigned) ((n + kThinCols - 1) / kThinCols), (unsigned) ((M + kThinRows - 1) / kThinRows));
        thin_kernel<<<grid, kThinWarps * 32, 0, stream>>>(X, ldx, Wt, b, Y, ldy, (int) M, (int) n, (int) K,
                                                          flags | (b != nullptr ? kBias : 0));
    }
    // Y[rows, n] = X[rows, K] . Wt[n, K]^T, BF16 in, FP32 accumulate and out: the N-row products on the tensor cores
    void wide(const bf16* X, const bf16* Wt, float* Y, int64_t rows, int64_t n, int64_t K) {
        const float one = 1.0f, zero = 0.0f;
        ck(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, (int) n, (int) rows, (int) K, &one, Wt, CUDA_R_16BF, (int) K, X,
                        CUDA_R_16BF, (int) K, &zero, Y, CUDA_R_32F, (int) n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }
    // multi-head attention of M query rows over Lk key/value rows, every head in one batched product; out [M][W]
    void attend(const float* q, int64_t ldq, const float* k, int64_t ldk, const float* v, int64_t ldv, int64_t M,
                int64_t Lk, float* out, const bf16* vbias) {
        float* scores = d<float>(L.scores);
        const float scale = 1.0f / std::sqrt((float) hd), one = 1.0f, zero = 0.0f;
        const int heads = (int) h.cfg_.heads;
        ck(cublasSgemmStridedBatched(blas, CUBLAS_OP_T, CUBLAS_OP_N, (int) Lk, (int) M, (int) hd, &scale, k, (int) ldk,
                                     hd, q, (int) ldq, hd, &zero, scores, (int) Lk, Lk * M, heads));
        softmax_kernel<<<(unsigned) (heads * M), kBlock, 0, stream>>>(scores, Lk);
        ck(cublasSgemmStridedBatched(blas, CUBLAS_OP_N, CUBLAS_OP_N, (int) hd, (int) M, (int) Lk, &one, v, (int) ldv, hd,
                                     scores, (int) Lk, Lk * M, &zero, out, (int) W, hd, heads));
        if (vbias != nullptr)
            add_row_vector_kernel<<<grid_for(M * W), kBlock, 0, stream>>>(out, W, vbias, (int) W, (int) M);
    }
    // The memory's keys and values for one attention layer, from the BF16 rows in mx.  The key bias is left out: it adds
    // the same <q, b_k> to every score of a query, which the softmax cancels.  The value bias goes on the attention's
    // output instead (attend's vbias), since a query's weights sum to one.
    void memory_kv(const Weights::Attn& a, int64_t rows) {
        wide(d<bf16>(L.mx), a.in_w + W * W, d<float>(L.kv), rows, 2 * W, W);
    }
    bool done(std::string& err) {
        const cudaError_t le = cudaGetLastError();
        if (le == cudaSuccess && blas_ok) return true;
        err = std::string("clef head: ") + (blas_ok ? cudaGetErrorString(le) : "a cuBLAS call failed");
        return false;
    }
};

bool ClefHead::run(cudaStream_t stream, const float* hidden, int64_t rows, const int32_t* ids, const ClefSpec& spec,
                   std::vector<std::vector<float>>& logits, std::string& err) {
    return begin(stream, rows, ids, spec, err) && add_rows(stream, hidden, 0, rows, err) && finish(stream, logits, err);
}

bool ClefHead::begin(cudaStream_t stream, int64_t rows, const int32_t* ids, const ClefSpec& spec, std::string& err) {
    Scratch& S = *s_;
    S.open = false;
    if (!check_clef_spec(spec, rows, err)) return false;
    int cur = -1;
    if (cudaGetDevice(&cur) != cudaSuccess || cur != device_) {
        err = "clef head: called on device " + std::to_string(cur) + ", loaded on " + std::to_string(device_);
        return false;
    }
    const int64_t Q = (int64_t) spec.questions.size(), O = spec.option_count();
    int widest = 0;
    for (const ClefQuestion& cq : spec.questions) widest = std::max(widest, (int) cq.options.size());
    if (widest > kMaxOptions) {
        err = "clef head: a question of " + std::to_string(widest) + " options, at most " + std::to_string(kMaxOptions);
        return false;
    }
    if (!reserve(rows, Q, O, err)) return false;
    const Scratch::Layout& L = S.cap;

    // the host's part: the spans, each option's question, the questions' first options, their types and the lexical rows
    int2* spans = S.h<int2>(L.spans - L.spans);
    int* question_of = S.h<int>(L.question_of - L.spans);
    int* first = S.h<int>(L.first - L.spans);
    int* type = S.h<int>(L.type - L.spans);
    int64_t o = 0;
    for (int64_t q = 0; q < Q; ++q) {
        const ClefQuestion& cq = spec.questions[(size_t) q];
        spans[q] = make_int2(cq.span.begin, cq.span.end);
        first[q] = (int) o;
        type[q] = cq.type;
        for (const ClefSpan& sp : cq.options) {
            spans[Q + o] = make_int2(sp.begin, sp.end);
            question_of[o++] = (int) q;
        }
    }
    first[Q] = (int) O;
    spans[Q + O] = make_int2((int) rows - 1, (int) rows);
    if (!lexical_rows(ids, spec, S.h<float>(L.h_lex), err)) return false;

    cudaMemcpyAsync(S.dev + L.spans, S.host, (size_t) (L.total - L.spans), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(S.dev + L.lex, S.host + L.h_lex, (size_t) (O * cfg_.hidden * 4), cudaMemcpyHostToDevice, stream);
    cudaMemsetAsync(S.dev + L.means, 0, (size_t) ((Q + O + 1) * cfg_.hidden * 4), stream);
    S.rows = rows;
    S.next = 0;
    S.questions = Q;
    S.options = O;
    S.widest = widest;
    S.open = true;
    Pass p(*this, stream);
    if (p.done(err)) return true;
    S.open = false;
    return false;
}

bool ClefHead::add_rows(cudaStream_t stream, const float* hidden, int64_t row0, int64_t n, std::string& err) {
    Scratch& S = *s_;
    if (!S.open || row0 != S.next || n < 1 || row0 + n > S.rows) {
        err = "clef head: rows [" + std::to_string(row0) + ", " + std::to_string(row0 + n) + ") added " +
              (S.open ? "out of order; rows from " + std::to_string(S.next) + " of " + std::to_string(S.rows) + " expected"
                      : "with no read begun");
        S.open = false;
        return false;
    }
    Pass p(*this, stream);
    const Scratch::Layout& L = S.cap;
    // the hidden rows' LayerNorm in BF16 for the memory's product (in the K/V region, free until the evidence layers),
    // and their share of every span's mean in FP32
    bf16* hn = p.d<bf16>(L.kv);
    p.ln(hidden, p.Dh, p.w.hidden_norm_w, p.w.hidden_norm_b, hn, p.Dh, n, p.Dh);
    span_sum_kernel<<<(unsigned) (S.questions + S.options + 1), kBlock, 0, stream>>>(
        hidden, (int) row0, (int) n, p.d<int2>(L.spans), p.d<float>(L.means), (int) p.Dh);
    p.wide(hn, p.w.memory_proj, p.d<float>(L.memory) + row0 * p.W, n, p.W, p.Dh);
    S.next = row0 + n;
    if (p.done(err)) return true;
    S.open = false;
    return false;
}

bool ClefHead::finish(cudaStream_t stream, std::vector<std::vector<float>>& logits, std::string& err) {
    Scratch& S = *s_;
    if (!S.open || S.next != S.rows) {
        err = S.open ? "clef head: " + std::to_string(S.next) + " of " + std::to_string(S.rows) + " rows added"
                     : "clef head: no read begun";
        S.open = false;
        return false;
    }
    S.open = false;
    Pass p(*this, stream);
    const Scratch::Layout& L = S.cap;
    const Weights& w = p.w;
    const int64_t W = p.W, Dh = p.Dh, F = p.F, N = S.rows, Q = S.questions, O = S.options;

    float* memory = p.d<float>(L.memory);
    bf16* mx = p.d<bf16>(L.mx);
    float* kv = p.d<float>(L.kv);
    float* means = p.d<float>(L.means);
    float* lex = p.d<float>(L.lex);
    float* r = p.d<float>(L.r);
    float* x = p.d<float>(L.x);
    float* qb = p.d<float>(L.qb);
    float* ob = p.d<float>(L.ob);
    float* hb = p.d<float>(L.hb);
    float* base = p.d<float>(L.base);
    float* fields = p.d<float>(L.fields);
    float* g = p.d<float>(L.g);
    float* feats = p.d<float>(L.feats);
    float* partial = p.d<float>(L.partial);
    float* dlogits = p.d<float>(L.logits);
    const int* question_of = p.d<int>(L.question_of);

    span_finish_kernel<<<(unsigned) (Q + O + 1), kBlock, 0, stream>>>(p.d<int2>(L.spans), w.hidden_norm_w,
                                                                       w.hidden_norm_b, means, (int) Dh);
    const float* qvec = means;
    const float* ctx = means + Q * Dh;
    const float* glob = means + (Q + O) * Dh;

    // option queries: context + lexical + their question's term
    p.thin(ctx, Dh, w.opt_context, nullptr, r, W, O, W, Dh, 0);
    p.thin(lex, Dh, w.opt_lexical, nullptr, r, W, O, W, Dh, kAccumulate);
    p.thin(qvec, Dh, w.opt_question, nullptr, base, W, Q, W, Dh, 0);
    add_gathered_kernel<<<grid_for(O * W), kBlock, 0, stream>>>(r, base, question_of, (int) W, (int) O);

    for (const Weights::Evidence& e : w.evidence) {
        p.ln(memory, W, e.memory_norm_w, e.memory_norm_b, mx, W, N, W);
        p.memory_kv(e.attn, N);
        p.ln(r, W, e.query_norm_w, e.query_norm_b, x, W, O, W);
        p.thin(x, W, e.attn.in_w, e.attn.in_b, qb, W, O, W, W, 0);
        p.attend(qb, W, kv, 2 * W, kv + W, 2 * W, O, N, ob, e.attn.in_b + 2 * W);
        p.thin(ob, W, e.attn.out_w, e.attn.out_b, r, W, O, W, W, kAccumulate);
        p.ln(r, W, e.ff_norm_w, e.ff_norm_b, x, W, O, W);
        p.thin(x, W, e.ff0_w, e.ff0_b, hb, F, O, F, W, kGelu);
        p.thin(hb, F, e.ff3_w, e.ff3_b, r, W, O, W, F, kAccumulate);
    }

    // fields: question + LayerNorm(option summary) + global + type
    p.thin(qvec, Dh, w.question_proj, nullptr, base, W, Q, W, Dh, 0);
    option_summary_kernel<<<(unsigned) Q, kBlock, (size_t) S.widest * 4, stream>>>(r, base, p.d<int>(L.first), x,
                                                                                  (int) W);
    p.ln(x, W, w.summary_norm_w, w.summary_norm_b, fields, W, Q, W);
    p.thin(glob, Dh, w.global_proj, nullptr, g, W, 1, W, Dh, 0);
    fields_kernel<<<grid_for(Q * W), kBlock, 0, stream>>>(fields, base, g, w.type_emb, p.d<int>(L.type), (int) W,
                                                          (int) Q);

    // the decoder layers (norm first): self-attention among the fields, cross-attention over the raw memory, FFN
    to_bf16_kernel<<<grid_for(N * W), kBlock, 0, stream>>>(memory, mx, N * W);
    for (const Weights::Decoder& dl : w.decoder) {
        p.ln(fields, W, dl.norm1_w, dl.norm1_b, x, W, Q, W);
        p.thin(x, W, dl.self.in_w, dl.self.in_b, qb, 3 * W, Q, 3 * W, W, 0);
        p.attend(qb, 3 * W, qb + W, 3 * W, qb + 2 * W, 3 * W, Q, Q, ob, nullptr);
        p.thin(ob, W, dl.self.out_w, dl.self.out_b, fields, W, Q, W, W, kAccumulate);
        p.ln(fields, W, dl.norm2_w, dl.norm2_b, x, W, Q, W);
        p.thin(x, W, dl.cross.in_w, dl.cross.in_b, qb, W, Q, W, W, 0);
        p.memory_kv(dl.cross, N);
        p.attend(qb, W, kv, 2 * W, kv + W, 2 * W, Q, N, ob, dl.cross.in_b + 2 * W);
        p.thin(ob, W, dl.cross.out_w, dl.cross.out_b, fields, W, Q, W, W, kAccumulate);
        p.ln(fields, W, dl.norm3_w, dl.norm3_b, x, W, Q, W);
        p.thin(x, W, dl.lin1_w, dl.lin1_b, hb, F, Q, F, W, kGelu);
        p.thin(hb, F, dl.lin2_w, dl.lin2_b, fields, W, Q, W, F, kAccumulate);
    }
    p.ln(fields, W, w.field_norm_w, w.field_norm_b, fields, W, Q, W);

    // scoring
    const ScoreArgs sa{r, fields, means, lex, question_of, w.option_norm_w, w.option_norm_b, feats, partial,
                       (int) W, (int) Dh, (int) Q, (int) O, prior_scale_, joint_scale_, gate_};
    score_features_kernel<<<(unsigned) O, kBlock, 0, stream>>>(sa);
    p.thin(feats, 4 * W, w.scorer0_w, w.scorer0_b, hb, W, O, W, 4 * W, kGelu);
    score_finish_kernel<<<(unsigned) O, kBlock, 0, stream>>>(hb, w.scorer3_w, w.scorer3_b, partial, gate_, dlogits,
                                                             (int) W);

    float* hl = S.h<float>(L.h_logits);
    cudaMemcpyAsync(hl, dlogits, (size_t) (O * 4), cudaMemcpyDeviceToHost, stream);
    const cudaError_t se = cudaStreamSynchronize(stream);
    if (!p.done(err)) return false;
    if (se != cudaSuccess) {
        err = std::string("clef head: ") + cudaGetErrorString(se);
        return false;
    }
    const int* first = S.h<int>(L.first - L.spans);
    logits.assign((size_t) Q, {});
    for (int64_t q = 0; q < Q; ++q) logits[(size_t) q].assign(hl + first[q], hl + first[q + 1]);
    return true;
}

}  // namespace basalt::prefill
