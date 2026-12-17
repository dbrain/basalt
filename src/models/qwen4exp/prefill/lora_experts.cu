// src/models/qwen4exp/prefill/lora_experts.cu - the adapter's routed products (lora_kernels.hpp): every tile of a
// layer's expert rows in one launch per step, the rank-wide factors decoded from their codes as they are read, so no
// expert's factors are expanded per read.  The down products of E4M3 and NVFP4 factors run on the tensor cores (WMMA,
// FP16 in, FP32 accumulate); the up products and the SwiGLU with the gate/up delta on the CUDA cores.
#include "basalt/models/qwen4exp/prefill/lora_kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <mma.h>

#include <algorithm>

namespace basalt::prefill::lora {

namespace {

constexpr int BK = 32;   // the down product's reduction step

template <Dtype DT> __device__ __forceinline__ float code_at(const uint8_t* codes, const uint8_t* blocks, int64_t row,
                                                              int64_t col, int64_t cols) {
    if constexpr (DT == Dtype::F8E4M3) return e4m3_value(codes[row * cols + col]);
    else return code_value(DT, codes, blocks, row, col, cols);
}

__device__ __forceinline__ float x_at(const __half* x, int64_t i) { return __half2float(x[i]); }
__device__ __forceinline__ float x_at(const float* x, int64_t i) { return x[i]; }
__device__ __forceinline__ float x_at(const __nv_bfloat16* x, int64_t i) { return __bfloat162float(x[i]); }
// a launch over a tile table cut on the device: blocks past its count (`n_dev`) have no tile
__device__ __forceinline__ bool past(const int32_t* n_dev) { return n_dev != nullptr && (int) blockIdx.x >= *n_dev; }
__device__ __forceinline__ void y_st(float* y, float v) { *y = v; }
__device__ __forceinline__ void y_st(__nv_bfloat16* y, float v) { *y = __float2bfloat16_rn(v); }
template <bool STORE> __device__ __forceinline__ void y2_upd(float* y, float a, float b) {
    float2 v = make_float2(a, b);
    if constexpr (!STORE) {
        const float2 o = *(const float2*) y;
        v.x += o.x;
        v.y += o.y;
    }
    *(float2*) y = v;
}
template <bool STORE> __device__ __forceinline__ void y2_upd(__nv_bfloat16* y, float a, float b) {
    if constexpr (!STORE) {
        const float2 o = __bfloat1622float2(*(const __nv_bfloat162*) y);
        a += o.x;
        b += o.y;
    }
    *(__nv_bfloat162*) y = __floats2bfloat162_rn(a, b);
}

// One block per tile, 8 x (RANK / 4) threads, each 4 rows x 4 ranks of the tile's kTileRows x RANK outputs.
template <Dtype DT, class XT, int RANK>
__global__ void __launch_bounds__(8 * (RANK / 4)) down_kernel(const ExpertTile* __restrict__ tiles,
                                                             const ExpertFactors* __restrict__ f, const XT* __restrict__ X,
                                                             int64_t ldx, const int32_t* __restrict__ src, int64_t K,
                                                             const float* __restrict__ tails, float* __restrict__ tmp,
                                                             const int32_t* __restrict__ n_dev) {
    constexpr int NT = 8 * (RANK / 4), R = kTileRows;
    if (past(n_dev)) return;
    const ExpertTile t = tiles[blockIdx.x];
    const ExpertFactors ef = f[t.expert];
    if (ef.a == nullptr) return;
    __shared__ float xs[R][BK + 1];
    __shared__ float as[RANK][BK + 1];
    __shared__ int32_t rows_src[R];
    const int tid = (int) threadIdx.x, ty = tid / (RANK / 4), tx = tid % (RANK / 4);
    for (int r = tid; r < R; r += NT) {
        const int64_t at = (int64_t) t.row0 + r;
        rows_src[r] = r < t.rows ? (int32_t) (src != nullptr ? src[at] : at) : -1;
    }
    __syncthreads();
    float acc[4][4] = {};
    for (int64_t k0 = 0; k0 < K; k0 += BK) {
        for (int i = tid; i < R * BK; i += NT) {
            const int r = i / BK, k = i % BK;
            const int32_t s = rows_src[r];
            xs[r][k] = s >= 0 ? x_at(X, (int64_t) s * ldx + k0 + k) : 0.0f;
        }
        for (int i = tid; i < RANK * BK; i += NT) {
            const int j = i / BK, k = i % BK;
            as[j][k] = code_at<DT>(ef.a, ef.a_block, j, k0 + k, K);
        }
        __syncthreads();
#pragma unroll 8
        for (int k = 0; k < BK; ++k) {
            float a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = xs[4 * ty + i][k];
#pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = as[4 * tx + j][k];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }
    float inv = 1.0f;
    if (tails != nullptr && t.q >= 0) {
        const float d = tails[4 * t.expert + 2];
        inv = d != 0.0f ? 1.0f / d : 0.0f;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int r = 4 * ty + i;
        if (r >= t.rows) continue;
        float* y = tmp + ((int64_t) t.row0 + r) * RANK;
#pragma unroll
        for (int j = 0; j < 4; ++j) y[4 * tx + j] = acc[i][j] * ef.a_scale[4 * tx + j] * inv;
    }
}

constexpr int kUpCols = 256;

// One block per (tile, 256 columns), a thread per column: its B row in registers, then every row of the tile.
template <Dtype DT, int RANK, bool STORE, class YT>
__global__ void __launch_bounds__(kUpCols) up_kernel(const ExpertTile* __restrict__ tiles, const ExpertFactors* __restrict__ f,
                                                    const float* __restrict__ tmp, int64_t out, int64_t split,
                                                    const float* __restrict__ group_tail, float* __restrict__ tails_out,
                                                    YT* __restrict__ Y, int64_t ldy, const int32_t* __restrict__ n_dev) {
    if (past(n_dev)) return;
    const ExpertTile t = tiles[blockIdx.x];
    if (tails_out != nullptr && group_tail != nullptr && blockIdx.y == 0 && threadIdx.x < 4)
        tails_out[4 * t.expert + threadIdx.x] = group_tail[4 * t.q + threadIdx.x];
    const ExpertFactors ef = f[t.expert];
    // two adjacent columns a thread (out and ldy are even: one 8- or 4-byte access per row for both)
    const int64_t o = 2 * ((int64_t) blockIdx.y * kUpCols + threadIdx.x);
    if (ef.a == nullptr) {   // no factors: no delta (a stored row is zeroed)
        if (STORE && o < out)
            for (int r = 0; r < t.rows; ++r) {
                y_st(Y + ((int64_t) t.row0 + r) * ldy + o, 0.0f);
                y_st(Y + ((int64_t) t.row0 + r) * ldy + o + 1, 0.0f);
            }
        return;
    }
    __shared__ float ts[kTileRows][RANK];
    for (int i = (int) threadIdx.x; i < kTileRows * RANK; i += kUpCols) {
        const int r = i / RANK;
        ts[r][i % RANK] = r < t.rows ? tmp[((int64_t) t.row0 + r) * RANK + i % RANK] : 0.0f;
    }
    __syncthreads();
    if (o >= out) return;
    float b0[RANK], b1[RANK];
#pragma unroll
    for (int j = 0; j < RANK; ++j) {
        b0[j] = code_at<DT>(ef.b, ef.b_block, o, j, RANK);
        b1[j] = code_at<DT>(ef.b, ef.b_block, o + 1, j, RANK);
    }
    float s0 = ef.b_scale[o], s1 = ef.b_scale[o + 1];
    if (group_tail != nullptr) {
        const float d = group_tail[4 * t.q + (o < split ? 0 : 1)];
        s0 = d != 0.0f ? s0 / d : 0.0f;
        s1 = d != 0.0f ? s1 / d : 0.0f;
    }
    for (int r = 0; r < t.rows; ++r) {
        float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
        for (int j = 0; j < RANK; j += 4) {
            const float4 v = *(const float4*) &ts[r][j];
            a0 = fmaf(v.x, b0[j], a0); a1 = fmaf(v.x, b1[j], a1);
            a0 = fmaf(v.y, b0[j + 1], a0); a1 = fmaf(v.y, b1[j + 1], a1);
            a0 = fmaf(v.z, b0[j + 2], a0); a1 = fmaf(v.z, b1[j + 2], a1);
            a0 = fmaf(v.w, b0[j + 3], a0); a1 = fmaf(v.w, b1[j + 3], a1);
        }
        YT* y = Y + ((int64_t) t.row0 + r) * ldy + o;
        y2_upd<STORE>(y, a0 * s0, a1 * s1);
    }
}

// The down product on the tensor cores (FP16 inputs, FP32 accumulation): a tile's 32 rows x RANK in 16 x 16 fragments, a
// warp each.  The codes of E4M3 and NVFP4 factors are exact in FP16 (their row scales are applied after); X is FP16 already
// (the gate/up input) or H rounded to it.
constexpr int kBkw = 64, kPadH = 8;

// 8 consecutive inputs of a row as FP16 (one 16-byte load of FP16 X, two of FP32 H)
__device__ __forceinline__ uint4 x8(const __half* x, int64_t i) { return *(const uint4*) (x + i); }
__device__ __forceinline__ uint4 x8(const float* x, int64_t i) {
    const float4 a = *(const float4*) (x + i), b = *(const float4*) (x + i + 4);
    uint4 r;
    __half2* h = (__half2*) &r;
    h[0] = __floats2half2_rn(a.x, a.y); h[1] = __floats2half2_rn(a.z, a.w);
    h[2] = __floats2half2_rn(b.x, b.y); h[3] = __floats2half2_rn(b.z, b.w);
    return r;
}
__device__ __forceinline__ uint4 x8(const __nv_bfloat16* x, int64_t i) {
    const uint4 v = *(const uint4*) (x + i);
    const __nv_bfloat162* b = (const __nv_bfloat162*) &v;
    uint4 r;
    __half2* h = (__half2*) &r;
#pragma unroll
    for (int k = 0; k < 4; ++k) h[k] = __float22half2_rn(__bfloat1622float2(b[k]));
    return r;
}
// 8 consecutive codes of a factor row as FP16 (E4M3: one 8-byte load)
template <Dtype DT> __device__ __forceinline__ uint4 a8(const uint8_t* codes, const uint8_t* blocks, int64_t row, int64_t col,
                                                        int64_t cols) {
    uint4 r;
    __half2* h = (__half2*) &r;
    if constexpr (DT == Dtype::F8E4M3) {
        const uint8_t* p = codes + row * cols + col;
        uint2 v;
        if (((uintptr_t) p & 7) == 0) v = *(const uint2*) p;   // the codes sit where the file put them: not always aligned
        else for (int i = 0; i < 8; ++i) ((uint8_t*) &v)[i] = p[i];
        const uint8_t* b = (const uint8_t*) &v;
#pragma unroll
        for (int i = 0; i < 4; ++i) h[i] = __floats2half2_rn(e4m3_value(b[2 * i]), e4m3_value(b[2 * i + 1]));
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i)
            h[i] = __floats2half2_rn(code_at<DT>(codes, blocks, row, col + 2 * i, cols),
                                     code_at<DT>(codes, blocks, row, col + 2 * i + 1, cols));
    }
    return r;
}

template <Dtype DT, class XT, int RANK>
__global__ void __launch_bounds__(64 * (RANK / 16)) down_tc_kernel(const ExpertTile* __restrict__ tiles,
                                                                  const ExpertFactors* __restrict__ f,
                                                                  const XT* __restrict__ X, int64_t ldx,
                                                                  const int32_t* __restrict__ src, int64_t K,
                                                                  const float* __restrict__ tails, float* __restrict__ tmp,
                                                                  const int32_t* __restrict__ n_dev) {
    namespace wm = nvcuda::wmma;
    if (past(n_dev)) return;
    constexpr int R = kTileRows, WN = RANK / 16, NT = 64 * WN, LD = kBkw + kPadH, C8 = kBkw / 8;
    constexpr int NX = (R * C8 + NT - 1) / NT, NA = (RANK * C8 + NT - 1) / NT;   // 16-byte chunks per thread and step
    const ExpertTile t = tiles[blockIdx.x];
    const ExpertFactors ef = f[t.expert];
    if (ef.a == nullptr) return;
    __shared__ __align__(32) __half xs[R][LD];
    __shared__ __align__(32) __half as[RANK][LD];
    __shared__ __align__(32) float out[R][RANK + 4];
    __shared__ int32_t rows_src[R];
    const int tid = (int) threadIdx.x, w = tid / 32, wr = w / WN, wc = w % WN;
    for (int r = tid; r < R; r += NT) {
        const int64_t at = (int64_t) t.row0 + r;
        rows_src[r] = r < t.rows ? (int32_t) (src != nullptr ? src[at] : at) : -1;
    }
    __syncthreads();
    uint4 xv[NX], av[NA];   // the next step's chunks, loaded while this step's run on the tensor cores
    auto load = [&](int64_t k0) {
#pragma unroll
        for (int i = 0; i < NX; ++i) {
            const int c = tid + i * NT, r = c / C8;
            if (r >= R) continue;
            const int32_t s = rows_src[r];
            xv[i] = s >= 0 ? x8(X, (int64_t) s * ldx + k0 + 8 * (c % C8)) : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int i = 0; i < NA; ++i) {
            const int c = tid + i * NT, j = c / C8;
            if (j < RANK) av[i] = a8<DT>(ef.a, ef.a_block, j, k0 + 8 * (c % C8), K);
        }
    };
    wm::fragment<wm::accumulator, 16, 16, 16, float> acc;
    wm::fill_fragment(acc, 0.0f);
    load(0);
    for (int64_t k0 = 0; k0 < K; k0 += kBkw) {
#pragma unroll
        for (int i = 0; i < NX; ++i) {
            const int c = tid + i * NT;
            if (c / C8 < R) *(uint4*) &xs[c / C8][8 * (c % C8)] = xv[i];
        }
#pragma unroll
        for (int i = 0; i < NA; ++i) {
            const int c = tid + i * NT;
            if (c / C8 < RANK) *(uint4*) &as[c / C8][8 * (c % C8)] = av[i];
        }
        __syncthreads();
        if (k0 + kBkw < K) load(k0 + kBkw);
#pragma unroll
        for (int kk = 0; kk < kBkw; kk += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> a;
            wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> b;
            wm::load_matrix_sync(a, &xs[16 * wr][kk], LD);
            wm::load_matrix_sync(b, &as[16 * wc][kk], LD);
            wm::mma_sync(acc, a, b, acc);
        }
        __syncthreads();
    }
    wm::store_matrix_sync(&out[16 * wr][16 * wc], acc, RANK + 4, wm::mem_row_major);
    __syncthreads();
    float inv = 1.0f;
    if (tails != nullptr && t.q >= 0) {
        const float d = tails[4 * t.expert + 2];
        inv = d != 0.0f ? 1.0f / d : 0.0f;
    }
    for (int i = tid; i < R * RANK; i += NT) {
        const int r = i / RANK, j = i % RANK;
        if (r < t.rows) tmp[((int64_t) t.row0 + r) * RANK + j] = out[r][j] * ef.a_scale[j] * inv;
    }
}

// An MMQ group's SwiGLU with the adapter's gate/up delta (mmq::swiglu's arithmetic on the tail-scaled products plus the
// delta, which is in those units): H[r][c] = g / (1 + exp(-g)) * u * s_down, g = GU[r][c] s_gate + dg, u = GU[r][FF + c]
// s_up + du, d = b_scale B tmp[r].  One block per (tile, 128 columns), a thread per column: its two B rows in registers.
constexpr int kSwCols = 128;
template <Dtype DT, int RANK>
__global__ void __launch_bounds__(kSwCols) swiglu_kernel(const ExpertTile* __restrict__ tiles, const ExpertFactors* __restrict__ f,
                                                        const float* __restrict__ tmp, int64_t ff,
                                                        const float* __restrict__ group_tail, float* __restrict__ tails_out,
                                                        const float* __restrict__ GU, float* __restrict__ H) {
    const ExpertTile t = tiles[blockIdx.x];
    float4 s = make_float4(1.0f, 1.0f, 1.0f, 0.0f);
    if (group_tail != nullptr) {
        s = *(const float4*) (group_tail + 4 * t.q);
        if (tails_out != nullptr && blockIdx.y == 0 && threadIdx.x == 0) *(float4*) (tails_out + 4 * t.expert) = s;
    }
    const ExpertFactors ef = f[t.expert];
    __shared__ float ts[kTileRows][RANK];
    if (ef.a != nullptr)
        for (int i = (int) threadIdx.x; i < kTileRows * RANK; i += kSwCols) {
            const int r = i / RANK;
            ts[r][i % RANK] = r < t.rows ? tmp[((int64_t) t.row0 + r) * RANK + i % RANK] : 0.0f;
        }
    __syncthreads();
    const int64_t c = (int64_t) blockIdx.y * kSwCols + threadIdx.x;
    if (c >= ff) return;
    float bg[RANK], bu[RANK];
    float sg = 0.0f, su = 0.0f;
    if (ef.a != nullptr) {
#pragma unroll
        for (int j = 0; j < RANK; ++j) {
            bg[j] = code_at<DT>(ef.b, ef.b_block, c, j, RANK);
            bu[j] = code_at<DT>(ef.b, ef.b_block, ff + c, j, RANK);
        }
        sg = ef.b_scale[c];
        su = ef.b_scale[ff + c];
    } else {
#pragma unroll
        for (int j = 0; j < RANK; ++j) bg[j] = bu[j] = 0.0f;
    }
    for (int r = 0; r < t.rows; ++r) {
        float dg = 0.0f, du = 0.0f;
#pragma unroll
        for (int j = 0; j < RANK; j += 4) {
            const float4 v = *(const float4*) &ts[r][j];
            dg = fmaf(v.x, bg[j], dg); du = fmaf(v.x, bu[j], du);
            dg = fmaf(v.y, bg[j + 1], dg); du = fmaf(v.y, bu[j + 1], du);
            dg = fmaf(v.z, bg[j + 2], dg); du = fmaf(v.z, bu[j + 2], du);
            dg = fmaf(v.w, bg[j + 3], dg); du = fmaf(v.w, bu[j + 3], du);
        }
        const int64_t row = (int64_t) t.row0 + r;
        const float g = GU[row * 2 * ff + c] * s.x + dg * sg, u = GU[row * 2 * ff + ff + c] * s.y + du * su;
        H[row * ff + c] = g / (1.0f + __expf(-g)) * u * s.z;
    }
}

template <Dtype DT, class XT>
bool launch_down_tc(const ExpertTile* tiles, int n, const ExpertFactors* f, const XT* X, int64_t ldx, const int32_t* src,
                    int64_t K, int64_t rank, const float* tails, float* tmp, cudaStream_t s, const int32_t* nd) {
    if (K % kBkw != 0) return false;
    switch (rank) {
    case 16: down_tc_kernel<DT, XT, 16><<<n, 64, 0, s>>>(tiles, f, X, ldx, src, K, tails, tmp, nd); return true;
    case 32: down_tc_kernel<DT, XT, 32><<<n, 128, 0, s>>>(tiles, f, X, ldx, src, K, tails, tmp, nd); return true;
    case 64: down_tc_kernel<DT, XT, 64><<<n, 256, 0, s>>>(tiles, f, X, ldx, src, K, tails, tmp, nd); return true;
    default: return false;
    }
}

template <Dtype DT>
bool launch_swiglu(const ExpertTile* tiles, int n, const ExpertFactors* f, const float* tmp, int64_t rank, int64_t ff,
                   const float* group_tail, float* tails_out, const float* GU, float* H, cudaStream_t s) {
    const dim3 grid((unsigned) n, (unsigned) ((ff + kSwCols - 1) / kSwCols));
    switch (rank) {
    case 16: swiglu_kernel<DT, 16><<<grid, kSwCols, 0, s>>>(tiles, f, tmp, ff, group_tail, tails_out, GU, H); return true;
    case 32: swiglu_kernel<DT, 32><<<grid, kSwCols, 0, s>>>(tiles, f, tmp, ff, group_tail, tails_out, GU, H); return true;
    case 64: swiglu_kernel<DT, 64><<<grid, kSwCols, 0, s>>>(tiles, f, tmp, ff, group_tail, tails_out, GU, H); return true;
    default: return false;
    }
}

template <Dtype DT, class XT>
bool launch_down(const ExpertTile* tiles, int n, const ExpertFactors* f, const XT* X, int64_t ldx, const int32_t* src,
                 int64_t K, int64_t rank, const float* tails, float* tmp, cudaStream_t s, const int32_t* nd) {
    switch (rank) {
    case 16: down_kernel<DT, XT, 16><<<n, 32, 0, s>>>(tiles, f, X, ldx, src, K, tails, tmp, nd); return true;
    case 32: down_kernel<DT, XT, 32><<<n, 64, 0, s>>>(tiles, f, X, ldx, src, K, tails, tmp, nd); return true;
    case 64: down_kernel<DT, XT, 64><<<n, 128, 0, s>>>(tiles, f, X, ldx, src, K, tails, tmp, nd); return true;
    default: return false;
    }
}

template <Dtype DT, bool STORE, class YT>
bool launch_up(const ExpertTile* tiles, int n, const ExpertFactors* f, const float* tmp, int64_t rank, int64_t out,
               int64_t split, const float* group_tail, float* tails_out, YT* Y, int64_t ldy, cudaStream_t s, const int32_t* nd) {
    if (out % 2 != 0 || ldy % 2 != 0) return false;   // two columns a thread
    const dim3 grid((unsigned) n, (unsigned) std::max<int64_t>(1, (out + 2 * kUpCols - 1) / (2 * kUpCols)));
    switch (rank) {
    case 16: up_kernel<DT, 16, STORE, YT><<<grid, kUpCols, 0, s>>>(tiles, f, tmp, out, split, group_tail, tails_out, Y, ldy, nd); return true;
    case 32: up_kernel<DT, 32, STORE, YT><<<grid, kUpCols, 0, s>>>(tiles, f, tmp, out, split, group_tail, tails_out, Y, ldy, nd); return true;
    case 64: up_kernel<DT, 64, STORE, YT><<<grid, kUpCols, 0, s>>>(tiles, f, tmp, out, split, group_tail, tails_out, Y, ldy, nd); return true;
    default: return false;
    }
}

template <Dtype DT, class YT>
bool up_y(const ExpertTile* tiles, int n, const ExpertFactors* f, const float* tmp, int64_t rank, int64_t out, int64_t split,
          const float* group_tail, float* tails_out, YT* Y, int64_t ldy, cudaStream_t s, bool store, const int32_t* nd) {
    return store ? launch_up<DT, true, YT>(tiles, n, f, tmp, rank, out, split, group_tail, tails_out, Y, ldy, s, nd)
                 : launch_up<DT, false, YT>(tiles, n, f, tmp, rank, out, split, group_tail, tails_out, Y, ldy, s, nd);
}

template <Dtype DT, class XT>
bool down_xt(const ExpertTile* tiles, int n, const ExpertFactors* f, const XT* X, int64_t ldx, const int32_t* src, int64_t K,
             int64_t rank, const float* tails, float* tmp, cudaStream_t s, const int32_t* nd) {
    // BF16 codes need not fit FP16's range: they stay on the FP32 tiles
    const bool tc = DT != Dtype::BF16 && K % kBkw == 0;
    return tc ? launch_down_tc<DT>(tiles, n, f, X, ldx, src, K, rank, tails, tmp, s, nd)
              : launch_down<DT>(tiles, n, f, X, ldx, src, K, rank, tails, tmp, s, nd);
}

template <Dtype DT>
bool down_x(const ExpertTile* tiles, int n, const ExpertFactors* f, const void* X, Elem xt, int64_t ldx, const int32_t* src,
            int64_t K, int64_t rank, const float* tails, float* tmp, cudaStream_t s, const int32_t* nd) {
    if (xt == Elem::F16) return down_xt<DT>(tiles, n, f, (const __half*) X, ldx, src, K, rank, tails, tmp, s, nd);
    if (xt == Elem::F32) return down_xt<DT>(tiles, n, f, (const float*) X, ldx, src, K, rank, tails, tmp, s, nd);
    if (xt == Elem::BF16) return down_xt<DT>(tiles, n, f, (const __nv_bfloat16*) X, ldx, src, K, rank, tails, tmp, s, nd);
    return false;
}

// One block: expert e's rows [off[e], off[e + 1]) cut into tiles of kTileRows, in expert order, their count to *n
__global__ void cut_kernel(const int32_t* __restrict__ off, int E, ExpertTile* __restrict__ tiles, int32_t* __restrict__ n,
                           int cap) {
    extern __shared__ int32_t first[];   // E + 1
    for (int e = (int) threadIdx.x; e < E; e += (int) blockDim.x)
        first[e + 1] = (off[e + 1] - off[e] + kTileRows - 1) / kTileRows;
    __syncthreads();
    if (threadIdx.x == 0) {
        first[0] = 0;
        for (int e = 0; e < E; ++e) first[e + 1] += first[e];
        *n = min(first[E], cap);
    }
    __syncthreads();
    for (int e = (int) threadIdx.x; e < E; e += (int) blockDim.x) {
        const int32_t r0 = off[e], rows = off[e + 1] - r0;
        for (int k = 0, t = first[e]; k < rows && t < cap; k += kTileRows, ++t) tiles[t] = {e, r0 + k, min(kTileRows, rows - k), 0};
    }
}

}  // namespace

namespace {
constexpr int kTailBatch = 128;
struct TailArgs {
    const uint8_t* blob[kTailBatch];
    int32_t expert[kTailBatch];
    int n;
    size_t off;
};
__global__ void tails_kernel(const TailArgs a, float* __restrict__ tails) {
    const int i = (int) threadIdx.x;
    if (i >= a.n) return;
    const float* s = (const float*) (a.blob[i] + a.off);
    float* d = tails + 4 * a.expert[i];
    d[0] = s[0]; d[1] = s[1]; d[2] = s[2]; d[3] = s[3];
}
}  // namespace

void expert_tails(const uint8_t* const* blobs, const int32_t* experts, int n, size_t tail_off, float* tails, cudaStream_t stream) {
    for (int i0 = 0; i0 < n; i0 += kTailBatch) {
        TailArgs a{};
        a.n = std::min(kTailBatch, n - i0);
        a.off = tail_off;
        for (int i = 0; i < a.n; ++i) {
            a.blob[i] = blobs[i0 + i];
            a.expert[i] = experts[i0 + i];
        }
        tails_kernel<<<1, kTailBatch, 0, stream>>>(a, tails);
    }
}

void expert_swiglu(Dtype dt, const ExpertTile* tiles, int n_tiles, const ExpertFactors* f, const float* tmp, int64_t rank,
                   int64_t ff, const float* group_tail, float* tails_out, const float* GU, float* H, cudaStream_t stream) {
    if (n_tiles <= 0) return;
    switch (dt) {
    case Dtype::F8E4M3: launch_swiglu<Dtype::F8E4M3>(tiles, n_tiles, f, tmp, rank, ff, group_tail, tails_out, GU, H, stream); break;
    case Dtype::NVFP4: launch_swiglu<Dtype::NVFP4>(tiles, n_tiles, f, tmp, rank, ff, group_tail, tails_out, GU, H, stream); break;
    case Dtype::BF16: launch_swiglu<Dtype::BF16>(tiles, n_tiles, f, tmp, rank, ff, group_tail, tails_out, GU, H, stream); break;
    }
}

void expert_down(Dtype dt, const ExpertTile* tiles, int n_tiles, const ExpertFactors* f, const void* X, Elem xt, int64_t ldx,
                 const int32_t* src, int64_t k_in, int64_t rank, const float* tails, float* tmp, cudaStream_t stream,
                 const int32_t* n_dev) {
    if (n_tiles <= 0 || k_in % BK != 0) return;
    switch (dt) {
    case Dtype::F8E4M3: down_x<Dtype::F8E4M3>(tiles, n_tiles, f, X, xt, ldx, src, k_in, rank, tails, tmp, stream, n_dev); break;
    case Dtype::NVFP4: down_x<Dtype::NVFP4>(tiles, n_tiles, f, X, xt, ldx, src, k_in, rank, tails, tmp, stream, n_dev); break;
    case Dtype::BF16: down_x<Dtype::BF16>(tiles, n_tiles, f, X, xt, ldx, src, k_in, rank, tails, tmp, stream, n_dev); break;
    }
}

void expert_cut_tiles(const int32_t* off, int n_expert, ExpertTile* tiles, int32_t* n, int cap, cudaStream_t stream) {
    cut_kernel<<<1, 256, (size_t) (n_expert + 1) * sizeof(int32_t), stream>>>(off, n_expert, tiles, n, cap);
}

void expert_up16(Dtype dt, const ExpertTile* tiles, int n_tiles, const ExpertFactors* f, const float* tmp, int64_t rank,
                 int64_t out, uint16_t* Y, int64_t ldy, cudaStream_t stream, bool store, const int32_t* n_dev) {
    if (n_tiles <= 0) return;
    __nv_bfloat16* y = (__nv_bfloat16*) Y;
    switch (dt) {
    case Dtype::F8E4M3: up_y<Dtype::F8E4M3>(tiles, n_tiles, f, tmp, rank, out, out, nullptr, nullptr, y, ldy, stream, store, n_dev); break;
    case Dtype::NVFP4: up_y<Dtype::NVFP4>(tiles, n_tiles, f, tmp, rank, out, out, nullptr, nullptr, y, ldy, stream, store, n_dev); break;
    case Dtype::BF16: up_y<Dtype::BF16>(tiles, n_tiles, f, tmp, rank, out, out, nullptr, nullptr, y, ldy, stream, store, n_dev); break;
    }
}

void expert_up(Dtype dt, const ExpertTile* tiles, int n_tiles, const ExpertFactors* f, const float* tmp, int64_t rank,
               int64_t out, int64_t split, const float* group_tail, float* tails_out, float* Y, int64_t ldy,
               cudaStream_t stream, bool store, const int32_t* n_dev) {
    if (n_tiles <= 0) return;
    switch (dt) {
    case Dtype::F8E4M3: up_y<Dtype::F8E4M3>(tiles, n_tiles, f, tmp, rank, out, split, group_tail, tails_out, Y, ldy, stream, store, n_dev); break;
    case Dtype::NVFP4: up_y<Dtype::NVFP4>(tiles, n_tiles, f, tmp, rank, out, split, group_tail, tails_out, Y, ldy, stream, store, n_dev); break;
    case Dtype::BF16: up_y<Dtype::BF16>(tiles, n_tiles, f, tmp, rank, out, split, group_tail, tails_out, Y, ldy, stream, store, n_dev); break;
    }
}

}  // namespace basalt::prefill::lora