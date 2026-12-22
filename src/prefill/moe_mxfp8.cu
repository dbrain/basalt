// src/prefill/moe_mxfp8.cu - see include/basalt/prefill/moe_mxfp8.hpp.
#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/prefill/mxfp8_scale.cuh"

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>

#include "basalt/log.hpp"

namespace basalt::prefill::mxfp8 {
namespace {

constexpr int kTileTokens = 64;
constexpr int kBlockTiles = 2;
constexpr int kBT = kBlockTiles * kTileTokens;   // 128 tokens per CTA
constexpr int kBR = 128;                         // 128 weight rows per CTA (64 gate + 64 up for SWIGLU)
constexpr int kBK = 128;                         // 128 K per stage (= 1 block_mxfp8 = 4 x k32 MMA)
constexpr int kGroupTiles = 4;                 // the plain grid's row tiles a wave shares (gemm_kernel)
constexpr int kThreads = 256;                    // 8 warps: 2 (tokens) x 4 (weight rows)
constexpr int kNS = 2;                           // double-buffered cp.async stages
constexpr int kBlockBytes = 132;                 // sizeof(block_mxfp8): 4 UE8M0 + 128 E4M3
constexpr int kBRowStride = 144;                 // 16B-aligned staging per weight row (covers pad <= 12 + 132)
constexpr int kACodeBytes = kBT * kBK;           // 16384 B
constexpr int kAScaleBytes = kBT * 4;            // 512 B (1 uint32_t = 4 UE8M0 per row)
constexpr int kAStage = kACodeBytes + kAScaleBytes;
constexpr int kBStage = kBR * kBRowStride;       // 18432 B
// The MXFP8 weights' pipeline (gemm_kernel's non-W4 instances): 8 consumer warps on the MMAs, 2 producer warps issuing the
// copies, a ring of kHalves slots each holding half a k-tile (64 K) and paired full / empty mbarriers, so no warp waits
// for another at a CTA barrier and copies run up to two k-tiles ahead. A slot: A codes [128 tokens][64] (16-byte chunks
// XOR-swizzled by row), the tile's A scales (in even halves), and each weight row's half block as the 16-byte segments
// that cover it (80 B: the first half is 4 scale bytes + 64 codes, the second 64 codes, either up to 15 B in).
constexpr int kConsumers = 256;
constexpr int kProducers = 64;
constexpr int kThreadsP = kConsumers + kProducers;
constexpr int kHalves = 5;
constexpr int kHalfK = kBK / 2;
constexpr int kSlotA = kBT * kHalfK;                     // 8192 B
constexpr int kSlotASc = kBT * 4;                        // 512 B
constexpr int kBHalfStride = 80;
constexpr int kSlotB = kBR * kBHalfStride;               // a tile of the slot, in bytes
constexpr int kSlot = kSlotA + kSlotASc + kSlotB;        // 18944 B
constexpr int kSmemBytesP = kHalves * kSlot + 2 * kHalves * 8;   // 94800 B
static_assert(kSlot % 16 == 0 && kSlotA % 16 == 0 && (kSlotA + kSlotASc) % 16 == 0);
// One weight matrix in place (the dense products) with K a multiple of 512, so that rows and scale rows are 16-byte strided:
// the tensor memory accelerator (TMA) copies whole tiles, far cheaper than per-thread copies of short rows. 96 tokens x 128
// rows a CTA, 3 full k-tile stages: A [96][128] in the 128-byte swizzle (swa's layout), each weight row's block from 16
// bytes below it (144 B, zeros past the row's end), and 16 bytes of A scales a row (4 k-tiles) in a ring of 2. One
// producer lane issues the copies; 8 consumer warps (2 x 48 tokens, 4 x 32 rows) run the same MMAs in the same order.
constexpr int kBTt = 96;
[[maybe_unused]] constexpr int kTileT = 48;
[[maybe_unused]] constexpr int kGroupTilesT = 8;          // the TMA grid's row tiles a wave shares (measured: 8 > 4 > 2)
constexpr int kThreadsT = kConsumers + 32;
constexpr int kTStages = 3;
constexpr int kTAStage = kBTt * kBK;                     // 12288 B
constexpr int kTBRow = 144;
constexpr int kTBStage = kBR * kTBRow;                   // 18432 B
constexpr int kTStage = kTAStage + kTBStage;             // 30720 B
constexpr int kTScale = kBTt * 16;                       // 1536 B
constexpr int kSmemBytesT = 1024 + kTStages * kTStage + 2 * kTScale + (2 * kTStages + 4) * 8;   // 96336 B
static_assert(kTStage % 1024 == 0 && kTAStage % 128 == 0 && (kTAStage + 64 * kTBRow) % 128 == 0);
struct TmaMaps {
    CUtensorMap a, sc, b;
};
// MXFP4 weights (ggml block_mxfp4: a UE8M0 scale, then 16 bytes of E2M1 pairs, value j low nibble of byte j and value
// j + 16 its high nibble): a stage's 4 blocks a row land raw, and the MMA takes them as E2M1 (kind::mxf8f6f4 with B
// in E2M1, a code in bits 5..2 of its byte): the k32 step's b0 (values 4t..4t+3) and b1 (values 16+4t..16+4t+3) are the
// low and high nibbles of the same 4 bytes, each moved into place by a shift and a mask.
constexpr int kB4Block = 17;
constexpr int kB4Row = 4 * kB4Block;                      // 68 B a row a stage
constexpr int kB4RowStride = 80;                         // 16B-aligned staging including up to 12B before a row
constexpr int kB4CmRowStride = 76;                       // column-major weights' tile row: 4 scales, 64 B of codes, 8 B pad
constexpr int kB4Stage = kBR * kB4RowStride;             // holds kBR * kB4CmRowStride too
constexpr int kTileTokensW4 = 48;
constexpr int kBlockTilesW4 = 2;
constexpr int kBT4 = kBlockTilesW4 * kTileTokensW4;      // 96 tokens per CTA
static_assert(kBT == kBlockTokens, "non-W4 block tokens must match the header's kBlockTokens");
static_assert(kBT4 == kBlockTokensW4, "W4 block tokens must match the header's kBlockTokensW4");
constexpr int kACodeBytes4 = kBT4 * kBK;                 // 12288 B
constexpr int kAScaleBytes4 = kBT4 * 4;                  // 384 B (1 uint32_t = 4 UE8M0 per row)
constexpr int kAStage4 = kACodeBytes4 + kAScaleBytes4;
constexpr int kNS4 = 2;
constexpr int kSmemBytes4 = kNS4 * (kAStage4 + kB4Stage);   // 45824 B

void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill mxfp8: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__device__ __forceinline__ unsigned smem_addr(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void cp_async4(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ int swa(int rr, int lb) { return rr * kBK + (lb ^ ((rr & 7) << 4)); }
// A half-slot row is 64 B (4 chunks): chunk c of row r at chunk c ^ ((r >> 1) & 3), so ldmatrix's 8 rows hit 8 bank groups
[[maybe_unused]] __device__ __forceinline__ int swh(int rr, int chunk) { return rr * kHalfK + ((chunk ^ ((rr >> 1) & 3)) << 4); }
[[maybe_unused]] __device__ __forceinline__ void mbar_init(uint64_t* b, unsigned count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(smem_addr(b)), "r"(count) : "memory");
}
[[maybe_unused]] __device__ __forceinline__ void mbar_arrive(uint64_t* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(smem_addr(b)) : "memory");
}
// arrives once this thread's earlier cp.async copies have landed
[[maybe_unused]] __device__ __forceinline__ void mbar_cp_arrive(uint64_t* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" ::"r"(smem_addr(b)) : "memory");
}
[[maybe_unused]] __device__ __forceinline__ void mbar_expect(uint64_t* b, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(smem_addr(b)), "r"(bytes) : "memory");
}
[[maybe_unused]] __device__ __forceinline__ void tma2d(void* dst, const CUtensorMap* m, int x, int y, uint64_t* b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
                 ::"r"(smem_addr(dst)), "l"(m), "r"(x), "r"(y), "r"(smem_addr(b)) : "memory");
#else
    (void) dst, (void) m, (void) x, (void) y, (void) b;
#endif
}
[[maybe_unused]] __device__ __forceinline__ void mbar_wait(uint64_t* b, unsigned parity) {
    asm volatile("{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n"
                 ::"r"(smem_addr(b)), "r"(parity) : "memory");
}

// B's type: E4M3, or E2M1 (a code in bits 5..2 of each byte, the rest zero).
template <int KS, bool BF4 = false>
__device__ __forceinline__ void mma_mxfp8(float* c, const unsigned* a, unsigned b0, unsigned b1, unsigned sfa,
                                          unsigned sfb) {
    constexpr unsigned short kBid = (unsigned short) KS;
    constexpr unsigned short kTid = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1000
    (void) c, (void) a, (void) b0, (void) b1, (void) sfa, (void) sfb, (void) kBid, (void) kTid;   // step_f16 in its place
#else
    if constexpr (BF4) {
        // Each lane supplies one scale in its low byte. The K step selects the lane within the group.
        constexpr unsigned short scale_byte = 0, scale_lane = KS;
        asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
                       "r"(sfa), "h"(kBid), "h"(kTid), "r"(sfb), "h"(scale_byte), "h"(scale_lane));
    } else
        asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
                       "r"(sfa), "h"(kBid), "h"(kTid), "r"(sfb), "h"(kBid), "h"(kTid));
#endif
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 1000
// An older peer card (PEER_ADA, PEER_AMPERE) has no FP8 tensor cores: the same W4A8 block product on two f16 k16 MMAs.
// An E4M3 code's magnitude bits in f16's exponent and mantissa are its value times 2^-8, an E2M1 code's its value times
// 2^-14, subnormals included, so both operands are exact and cost shifts alone; the sum of a 32-value block is the same
// number the block-scaled MMA scales, up to its FP32 accumulation. The k of a fragment are split into bytes 0, 1 and
// 2, 3 of each word, alike in both operands.
constexpr float kF16Codes = 4194304.0f;   // 2^22
template <int HI> __device__ __forceinline__ uint32_t byte_pair(uint32_t w) { return __byte_perm(w, 0u, HI ? 0x4342u : 0x4140u); }
template <int HI> __device__ __forceinline__ uint32_t e4m3_f16(uint32_t w) {
    const uint32_t x = byte_pair<HI>(w);
    return ((x << 8) & 0x80008000u) | ((x << 7) & 0x3F803F80u);
}
template <int HI> __device__ __forceinline__ uint32_t e2m1_f16(uint32_t w) {   // codes in bits 5..2 of each byte
    const uint32_t x = byte_pair<HI>(w);
    return ((x << 10) & 0x80008000u) | ((x << 7) & 0x0E000E00u);
}
// UE8M0: 2^(u - 127), 0 as 2^-127, the NaN code as 0 (as the caller masks it for the block-scaled MMA)
__device__ __forceinline__ float ue8m0(uint32_t u) {
    return u == 0xFFu ? 0.0f : u == 0u ? __uint_as_float(0x00400000u) : __uint_as_float(u << 23);
}
__device__ __forceinline__ void mma_f16(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#define BASALT_MXFP8_F16 1
#endif

// ---------------------------------------------------------------------------------------- planning & quantizer

__global__ void plan_blocks_kernel(const int32_t* __restrict__ bounds, int n, int32_t* __restrict__ blk_off,
                                   int block_tokens) {
    __shared__ int32_t bs[1024];
    const int j = threadIdx.x;
    const int cnt = j < n ? bounds[j + 1] - bounds[j] : 0;
    bs[j] = (cnt + block_tokens - 1) / block_tokens;
    __syncthreads();
    for (int o = 1; o < (int) blockDim.x; o <<= 1) {
        const int32_t v = j >= o ? bs[j - o] : 0;
        __syncthreads();
        bs[j] += v;
        __syncthreads();
    }
    if (j < n) blk_off[j + 1] = bs[j];
    if (j == 0) blk_off[0] = 0;
}

__device__ __forceinline__ float fast_tanh(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    float t, e, d, r;
    asm("mul.rn.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(x));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
    asm("add.rn.ftz.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    return r;
}

// GELU in its tanh form, as the decode path's grouped experts
__device__ __forceinline__ float gelu_tanh(float g) {
    return 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g)));
}

// One warp's 128 contiguous elements of row r (4 MXFP8 32-element blocks, 4 elements a lane) as E4M3 codes and UE8M0
// block scales: packed uint32_t (4x E4M3) stores and one coalesced uint32_t (4x UE8M0) scale store a warp.
__device__ __forceinline__ void store_mxfp8_4(float4 v, int64_t r, int64_t cols, int g, int lane, uint8_t* __restrict__ codes,
                                              uint8_t* __restrict__ scales) {
    const int col = (g << 7) + (lane << 2);
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int m = 4; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));

    float inv;
    const uint8_t sb = block_scale(amax, inv);

    const uint16_t p0 = (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(v.x * inv, v.y * inv), __NV_SATFINITE, __NV_E4M3);
    const uint16_t p1 = (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(v.z * inv, v.w * inv), __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<uint32_t*>(codes + r * cols + col) = (uint32_t) p0 | ((uint32_t) p1 << 16);

    const uint32_t s0 = __shfl_sync(0xffffffffu, (uint32_t) sb, 0);
    const uint32_t s1 = __shfl_sync(0xffffffffu, (uint32_t) sb, 8);
    const uint32_t s2 = __shfl_sync(0xffffffffu, (uint32_t) sb, 16);
    const uint32_t s3 = __shfl_sync(0xffffffffu, (uint32_t) sb, 24);
    if (lane == 0) {
        *reinterpret_cast<uint32_t*>(scales + r * (cols >> 5) + (g << 2)) =
            s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

// One warp processes 128 contiguous elements of a row via vectorized float4 / uint2 loads.
// `first` / `end` (device): only rows [*first, *end), block x being row *first + x; null: rows [0, rows).
// `ids` (device, optional): row r reads row ids[r] of x.
template <typename T>
__global__ void quantize_mxfp8_kernel(const T* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                                      uint8_t* __restrict__ codes, uint8_t* __restrict__ scales,
                                      const int32_t* __restrict__ first, const int32_t* __restrict__ end,
                                      const int32_t* __restrict__ ids) {
    const int gpr = (int) (cols >> 7);   // 128-element groups per row
    const int64_t r = (int64_t) blockIdx.x + (first ? (int64_t) *first : 0);
    const int g = (int) blockIdx.y * (blockDim.x >> 5) + (int) (threadIdx.x >> 5);
    if (r >= (end ? (int64_t) *end : rows) || g >= gpr) return;
    const int lane = threadIdx.x & 31;
    const int col = (g << 7) + (lane << 2);
    const int64_t src = ids ? (int64_t) ids[r] : r;

    float4 v;
    if constexpr (sizeof(T) == 4) {
        v = *reinterpret_cast<const float4*>(x + src * ld + col);
    } else {
        const uint2 raw = *reinterpret_cast<const uint2*>(x + src * ld + col);
        const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        v = make_float4(lo.x, lo.y, hi.x, hi.y);
    }
    store_mxfp8_4(v, r, cols, g, lane, codes, scales);
}

// The clamped SwiGLU of the prompt path's dense FFN (llama.cpp's MMQ quantizer's clamped_swiglu_val, fast exp), each row's
// n_ff values then quantized as quantize_mxfp8_kernel quantizes a row: gate [rows][2 n_ff] (gate, then up) when up is
// null, else gate and up [rows][n_ff].
__global__ void swiglu_clamped_mxfp8_kernel(const float* __restrict__ gate, const float* __restrict__ up, int64_t rows,
                                            int64_t n_ff, float limit, uint8_t* __restrict__ codes,
                                            uint8_t* __restrict__ scales) {
    const int gpr = (int) (n_ff >> 7);
    const int64_t r = blockIdx.x;
    const int g = (int) blockIdx.y * (blockDim.x >> 5) + (int) (threadIdx.x >> 5);
    if (r >= rows || g >= gpr) return;
    const int lane = threadIdx.x & 31;
    const int col = (g << 7) + (lane << 2);
    const float4 gv = *reinterpret_cast<const float4*>(gate + r * (up ? n_ff : 2 * n_ff) + col);
    const float4 uv = up ? *reinterpret_cast<const float4*>(up + r * n_ff + col)
                         : *reinterpret_cast<const float4*>(gate + r * 2 * n_ff + n_ff + col);
    const auto h = [limit](float gx, float ux) {
        gx = fminf(gx, limit);
        ux = fminf(fmaxf(ux, -limit), limit);
        return __fdiv_rn(gx, 1.0f + __expf(-gx)) * ux;
    };
    store_mxfp8_4(make_float4(h(gv.x, uv.x), h(gv.y, uv.y), h(gv.z, uv.z), h(gv.w, uv.w)), r, n_ff, g, lane, codes, scales);
}

// ---------------------------------------------------------------------------------------- GEMM

struct GemmArgs {
    const uint8_t* base;
    const unsigned long long* blobs;
    size_t stride, w_off;
    const uint8_t* a_codes;
    const uint8_t* a_scales;
    const int32_t *bounds, *blk_off, *ids, *dst_ids, *dst_tok;
    const float* dst_weights;
    float* dst;
    uint16_t* dst_f16;
    int64_t ld_dst;
    int n, w_cols, half, row_tiles;
    float gate_softcap, up_softcap;
    bool gelu;
    uint8_t* mx_codes;   // the plain product's squared-ReLU rows as MXFP8 planes (codes, then scales), in place of dst
    uint8_t* mx_scales;
    float relu2_cap;
    float relu2_inv;   // 1 / relu2_cap when that is exact (a power of two), else 0: a product in place of the divide
};

template <bool SWIGLU>
__device__ __forceinline__ int b_row(int rb, int sr, int half) {
    return SWIGLU ? (sr < 64 ? rb * 64 + sr : half + rb * 64 + (sr - 64)) : rb * kBR + sr;
}
template <bool SWIGLU>
__device__ __forceinline__ int b_tile_row(int warp_n, int r) {
    return SWIGLU ? (r < 2 ? warp_n * 16 + r * 8 : 64 + warp_n * 16 + (r - 2) * 8) : warp_n * 32 + r * 8;
}

// Column-major MXFP4 weights (Product::colmajor_w4): group cg of 32 columns is at cg * (w_rows * 17) - the w_rows
// rows' UE8M0 scales, then its 32 columns of w_rows / 2 bytes, byte ch * 32 + k of a column holding row ch * 64 + k's
// E2M1 code (low nibble) and row ch * 64 + 32 + k's (high). A stage's weights come through registers: a thread loads 16
// bytes of the tile's 64 in columns m and m + 16 of one group (32 rows' nibble pairs), the first warp the scales, and
// cm_store writes them transposed into a [128 rows][4 scales | 4 x 16 B of pairs] tile, the bytes of the row-major
// blocks in the order the MMA reads them, so the products are those of the row-major layout bit for bit.
struct CmRegs {
    uint4 a, b, sc;
};
__device__ __forceinline__ uint4 ld_cg_u4(const void* p) {
    uint4 r;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ void cm_load(CmRegs& r, const uint8_t* w_src, int64_t w_rows, int kt, int rb) {
    const int t = threadIdx.x, gi = t >> 6, m = (t >> 2) & 15, part = t & 3;
    const size_t gbytes = (size_t) w_rows * kB4Block, cstride = (size_t) w_rows / 2;
    const uint8_t* col = w_src + (size_t) (kt * 4 + gi) * gbytes + (size_t) w_rows + (size_t) rb * 64 + part * 16;
    r.a = ld_cg_u4(col + (size_t) m * cstride);
    r.b = ld_cg_u4(col + (size_t) (m + 16) * cstride);
    if (t < 32) r.sc = ld_cg_u4(w_src + (size_t) (kt * 4 + (t >> 3)) * gbytes + (size_t) rb * kBR + (t & 7) * 16);
}
// Byte row_in_4 of the word held by lanes base_lane + {0, 1, 2, 3} * stride, gathered into one word.
__device__ __forceinline__ uint32_t cm_xpose4(uint32_t v, int base_lane, int stride, int row_in_4) {
    const uint32_t v0 = __shfl_sync(0xffffffffu, v, base_lane);
    const uint32_t v1 = __shfl_sync(0xffffffffu, v, base_lane + stride);
    const uint32_t v2 = __shfl_sync(0xffffffffu, v, base_lane + 2 * stride);
    const uint32_t v3 = __shfl_sync(0xffffffffu, v, base_lane + 3 * stride);
    const uint32_t sel = 0x0040u + (uint32_t) row_in_4 * 0x0011u;
    return __byte_perm(__byte_perm(v0, v1, sel), __byte_perm(v2, v3, sel), 0x5410u);
}
// Every thread of the block takes part (warp shuffles), live warp or not.
__device__ __forceinline__ void cm_store(const CmRegs& r, uint8_t* bs) {
    const int t = threadIdx.x, lane = t & 31;
    const int gi = t >> 6, m = (t >> 2) & 15, mg = m >> 2, m2 = m & 3, part = t & 3;
    const int row0 = (part >> 1) * 64 + (part & 1) * 16 + m2;
    const int col_off = 4 + gi * 16 + mg * 4;
    const int base_lane = lane & ~12;
    const uint32_t A[4] = {r.a.x, r.a.y, r.a.z, r.a.w}, B[4] = {r.b.x, r.b.y, r.b.z, r.b.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        // a row's byte: column m's code low, column m + 16's high; four adjacent columns transposed into one word
        const uint32_t lo = (A[w] & 0x0F0F0F0Fu) | ((B[w] & 0x0F0F0F0Fu) << 4);
        const uint32_t hi = ((A[w] >> 4) & 0x0F0F0F0Fu) | (B[w] & 0xF0F0F0F0u);
        *reinterpret_cast<uint32_t*>(bs + (row0 + 4 * w) * kB4CmRowStride + col_off) = cm_xpose4(lo, base_lane, 4, m2);
        *reinterpret_cast<uint32_t*>(bs + (row0 + 32 + 4 * w) * kB4CmRowStride + col_off) = cm_xpose4(hi, base_lane, 4, m2);
    }
    if (t < 32) {
        const uint32_t S[4] = {r.sc.x, r.sc.y, r.sc.z, r.sc.w};
        const int gi_s = t >> 3, blk_s = t & 7;
#pragma unroll
        for (int w = 0; w < 4; ++w)
            *reinterpret_cast<uint32_t*>(bs + (blk_s * 16 + 4 * w + gi_s) * kB4CmRowStride) = cm_xpose4(S[w], blk_s, 8, gi_s);
    }
}

template <bool GATHER, bool SWIGLU, bool W4, bool CM = false, bool Sectors = false>
__device__ __forceinline__ void load_stage(int stage, int kt, uint8_t* smem, const int32_t* tok_s, int ntiles,
                                           int brow0, int cnt, int first, const uint8_t* a_codes,
                                           const uint8_t* a_scales, int w_cols, const uint8_t* w_src,
                                           size_t row_bytes, int rb, int half) {
    constexpr int Tile = W4 ? kTileTokensW4 : kTileTokens;
    constexpr int ACodeBytes = W4 ? kACodeBytes4 : kACodeBytes;
    constexpr int AStage = W4 ? kAStage4 : kAStage;
    constexpr int NS = W4 ? kNS4 : kNS;
    constexpr int BStage = W4 ? kB4Stage : kBStage;
    uint8_t* as = smem + stage * AStage;
    uint8_t* bs = smem + NS * AStage + stage * BStage;
    const int n_rows = ntiles * Tile;
    static_assert((W4 ? kBT4 : kBT) * 8 % kThreads == 0);
#pragma unroll
    for (int j = 0; j < (W4 ? kBT4 : kBT) * 8 / kThreads; ++j) {
        const int i = threadIdx.x + j * kThreads;
        if (i >= n_rows * 8) break;
        const int r = i >> 3, q = i & 7;
        const int src_row = GATHER ? tok_s[r] : (brow0 + (first + r < cnt ? r : 0));
        cp_async16(as + swa(r, q << 4), a_codes + (size_t) src_row * (size_t) w_cols + (size_t) kt * kBK + (q << 4));
    }
    if ((int) threadIdx.x < n_rows) {
        const int r = threadIdx.x;
        const int src_row = GATHER ? tok_s[r] : (brow0 + (first + r < cnt ? r : 0));
        cp_async4(as + ACodeBytes + r * 4, a_scales + (size_t) src_row * (size_t) (w_cols >> 5) + (size_t) kt * 4);
    }
    if constexpr (CM) return;   // the weights come through registers (cm_load / cm_store)
    if constexpr (Sectors) {
        static_assert(W4 && !SWIGLU && !GATHER && !CM);
        static_assert(kThreads == 256 && kBR == 128 && kBK == 128 && kB4Stage >= 8704);
        // Two 64-row tiles, four blocks each. Split the 64-byte source
        // lines into 32-row warp tiles. Lay out the two halves of each
        // quartet 128 bytes apart, keeping one word per bank and lane.
#pragma unroll
        for (int i = threadIdx.x; i < 512; i += 256) {
            const int tile = i >> 8, ks = (i >> 6) & 3;
            const uint8_t* src = w_src + (2 * rb + tile) * 139264 + (ks & 1) * 69632;
            const int b = 2 * kt + (ks >> 1);
            const int offset = tile * 4096 + (i & 2) * 1024 + 512 * ks
                             + (i & 32) * 4 + (i & 16) * 16 + (i & 12) * 8 + (i & 1) * 16;
            // Consecutive 16-byte stores alternate between two 32-row tiles.
            // Swap 64-byte halves for the second tile to cover all 32 banks.
            cp_async16(bs + (offset ^ ((i & 2) * 32)), src + 4096 + 1024 * b + 16 * (i & 63));
        }
        if (threadIdx.x < 32) {
            const int i = threadIdx.x, tile = i >> 3, ks = (i >> 1) & 3;
            const uint8_t* src = w_src + (2 * rb + (tile >> 1)) * 139264 + (ks & 1) * 69632;
            cp_async16(bs + 8192 + 16 * i, src + 64 * (2 * kt + (ks >> 1)) + 32 * (tile & 1) + 16 * (i & 1));
        }
        return;
    }
    // A 68- or 132-byte slice starts 0, 4, 8 or 12 bytes into a 16-byte segment.
    // Both ends of the whole matrix are aligned, so all segments stay inside it.
    constexpr int stride = W4 ? kB4RowStride : kBRowStride;
    constexpr int copies = stride / 16;
    for (int i = threadIdx.x; i < kBR * copies; i += kThreads) {
        const int row = i / copies, part = i - row * copies;
        const uint8_t* src = w_src + (size_t) b_row<SWIGLU>(rb, row, half) * row_bytes +
                             (size_t) kt * (W4 ? kB4Row : kBlockBytes);
        const uint8_t* src_al = reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(src) & ~(uintptr_t) 15);
        cp_async16(bs + row * stride + part * 16, src_al + part * 16);
    }
}

// The epilogue: a warp's accumulators (rows warp_m * Tile + ..., columns warp_n * 32 + ...) to the outputs.
template <bool SWIGLU, bool W4, int MT, int Tile>
__device__ __forceinline__ void store_tile(const GemmArgs& a, const float (&acc)[MT][4][4], const bool (&mt_live)[MT], int warp_m,
                                           int warp_n, int group, int tig, int first, int cnt, int brow0, int rb) {
    const int base_m = warp_m * Tile + group;
    if constexpr (SWIGLU) {
        const bool scg = a.gate_softcap > 0.0f, scu = a.up_softcap > 0.0f;
        const float cg = a.gate_softcap, cu = a.up_softcap;
        const float inv_cg = scg ? 1.0f / cg : 0.0f, inv_cu = scu ? 1.0f / cu : 0.0f;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {

            if constexpr (W4) {
                if (!mt_live[mt]) continue;
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                if (first + lr >= cnt) continue;
                const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const int col = rb * 64 + warp_n * 16 + r * 8 + 2 * tig;
                    const float g0 = acc[mt][r][2 * h], g1 = acc[mt][r][2 * h + 1];
                    const float u0 = acc[mt][r + 2][2 * h], u1 = acc[mt][r + 2][2 * h + 1];
                    float v0, v1;
                    if (a.gelu) {
                        v0 = __fmul_rn(gelu_tanh(g0), u0);
                        v1 = __fmul_rn(gelu_tanh(g1), u1);
                    } else {
                        const float gc0 = scg ? cg * fast_tanh(g0 * inv_cg) : g0;
                        const float gc1 = scg ? cg * fast_tanh(g1 * inv_cg) : g1;
                        const float uc0 = scu ? cu * fast_tanh(u0 * inv_cu) : u0;
                        const float uc1 = scu ? cu * fast_tanh(u1 * inv_cu) : u1;
                        v0 = __fmul_rn(__fmul_rn(gc0, fast_sigmoid(g0)), uc0);
                        v1 = __fmul_rn(__fmul_rn(gc1, fast_sigmoid(g1)), uc1);
                    }
                    if (a.dst_f16)
                        *reinterpret_cast<__half2*>(a.dst_f16 + out_row * a.ld_dst + col) = __floats2half2_rn(v0, v1);
                    else
                        *reinterpret_cast<float2*>(a.dst + out_row * a.ld_dst + col) = make_float2(v0, v1);
                }
            }
        }
    } else if (a.mx_codes) {
        // A warp's 32 columns of a row are one MXFP8 block, spread over the 4 lanes of its group (8 values each):
        // the block's amax over those lanes, then each lane's codes, and lane 0 of the group the scale (the same
        // codes and scale as relu2 followed by quantize_tokens).
        const float cap = a.relu2_cap, inv = a.relu2_inv;
        const int64_t F = (int64_t) a.row_tiles * kBR;
        const int blk = rb * (kBR / 32) + warp_n;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {

            if constexpr (W4) {
                if (!mt_live[mt]) continue;
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                const bool row_live = first + lr < cnt;
                float v[8];
                float amax = 0.0f;
#pragma unroll
                for (int r = 0; r < 4; ++r)
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const float c = fmaxf(cap * tanhf(inv != 0.0f ? acc[mt][r][2 * h + e] * inv : acc[mt][r][2 * h + e] / cap), 0.0f);
                        v[2 * r + e] = c * c;
                        amax = fmaxf(amax, v[2 * r + e]);
                    }
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                if (!row_live) continue;
                float inv;
                const uint8_t sb = block_scale(amax, inv);
                const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
                uint8_t* row = a.mx_codes + out_row * F + rb * kBR + warp_n * 32 + 2 * tig;
#pragma unroll
                for (int r = 0; r < 4; ++r)
                    *reinterpret_cast<uint16_t*>(row + r * 8) = (uint16_t) __nv_cvt_float2_to_fp8x2(
                        make_float2(v[2 * r] * inv, v[2 * r + 1] * inv), __NV_SATFINITE, __NV_E4M3);
                if (tig == 0) a.mx_scales[out_row * (F >> 5) + blk] = sb;
            }
        }
    } else if (a.dst_weights) {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            if constexpr (W4) {
                if (!mt_live[mt]) continue;
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                if (first + lr >= cnt) continue;
                const int64_t tok = (int64_t) a.dst_tok[brow0 + lr];
                const int64_t wi = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
                const float wt = a.dst_weights[wi];
                float* dst_r = a.dst + tok * a.ld_dst;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int col = rb * kBR + warp_n * 32 + r * 8 + 2 * tig;
                    atomicAdd(dst_r + col + 0, acc[mt][r][2 * h] * wt);
                    atomicAdd(dst_r + col + 1, acc[mt][r][2 * h + 1] * wt);
                }
            }
        }
    } else {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {

            if constexpr (W4) {
                if (!mt_live[mt]) continue;
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lr = base_m + mt * 16 + h * 8;
                if (first + lr >= cnt) continue;
                const int64_t out_row = a.dst_ids ? (int64_t) a.dst_ids[brow0 + lr] : (int64_t) (brow0 + lr);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int col = rb * kBR + warp_n * 32 + r * 8 + 2 * tig;
                    const float v0 = acc[mt][r][2 * h], v1 = acc[mt][r][2 * h + 1];
                    if (a.dst_f16)
                        *reinterpret_cast<__half2*>(a.dst_f16 + out_row * a.ld_dst + col) = __floats2half2_rn(v0, v1);
                    else
                        *reinterpret_cast<float2*>(a.dst + out_row * a.ld_dst + col) = make_float2(v0, v1);
                }
            }
        }
    }
}

template <bool GATHER, bool SWIGLU, bool W4, bool CM = false, bool Sectors = false>
__global__ __launch_bounds__(W4 ? kThreads : kThreadsP, W4 ? 2 : 1) void gemm_kernel(const GemmArgs a) {
    static_assert(!CM || (W4 && !SWIGLU), "column-major weights: MXFP4, the plain product");
    constexpr int BT = W4 ? kBT4 : kBT;
    constexpr int Tile = W4 ? kTileTokensW4 : kTileTokens;
    constexpr int BlockTiles = W4 ? kBlockTilesW4 : kBlockTiles;
    constexpr int MT = Tile / 16;
    static_assert(!W4 || (MT >= 1 && MT <= 3), "W4 LiveMT dispatch covers 1..3 16-token steps per tile");
    constexpr int ACodeBytes = W4 ? kACodeBytes4 : kACodeBytes;
    constexpr int AStage = W4 ? kAStage4 : kAStage;
    constexpr int NS = W4 ? kNS4 : kNS;
    constexpr int BStage = W4 ? kB4Stage : kBStage;
    extern __shared__ __align__(1024) uint8_t smem[];
    __shared__ int32_t tok_s[BT];

    // W4 tasks are one 1D grid in expert-major order, row tile outer and token block inner: each row tile's
    // weight slice stays hot across an expert's token blocks.
    const int rt = a.row_tiles;
    // The plain grid goes out in groups of kGroupTiles row tiles, token blocks outer within a group: a wave of CTAs shares a
    // few weight tiles (L2) in place of every token block streaming all of a weight wider than L2 from DRAM. Each output
    // tile is still one CTA's, in the same K order.
    int key, rb_sw = 0;
    if constexpr (W4) {
        key = (int) blockIdx.x;
    } else {
        const int nb = (int) gridDim.y;
        const int lin = (int) blockIdx.y * (int) gridDim.x + (int) blockIdx.x;
        const int grp = lin / (kGroupTiles * nb);
        const int gsize = min(kGroupTiles, rt - grp * kGroupTiles);
        const int w = lin - grp * kGroupTiles * nb;
        rb_sw = grp * kGroupTiles + w % gsize;
        key = w / gsize;
    }
    if (key >= (W4 ? a.blk_off[a.n] * rt : a.blk_off[a.n])) return;
    int lo = 0, hi = a.n;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if ((W4 ? a.blk_off[mid] * rt : a.blk_off[mid]) <= key) lo = mid; else hi = mid;
    }
    const int j = lo;
    int tp, rb;
    if constexpr (W4) {
        const int nb = a.blk_off[j + 1] - a.blk_off[j];
        const int local = key - a.blk_off[j] * rt;
        rb = local / nb;
        tp = local - rb * nb;
    } else {
        tp = key - a.blk_off[j];
        rb = rb_sw;
    }
    const int cnt = a.bounds[j + 1] - a.bounds[j];
    const int first = tp * BT;
    if (first >= cnt) return;
    const int ntiles = min(BlockTiles, (cnt - first + Tile - 1) / Tile);
    const int nkt = a.w_cols / kBK;
    const size_t row_bytes = (size_t) nkt * (W4 ? kB4Row : kBlockBytes);
    const uint8_t* w_src = (a.blobs ? (const uint8_t*) a.blobs[j] : a.base + (size_t) j * a.stride) + a.w_off;
    const int brow0 = a.bounds[j] + first;

    if constexpr (GATHER) {
        if ((int) threadIdx.x < ntiles * Tile)
            tok_s[threadIdx.x] = a.ids[brow0 + (first + (int) threadIdx.x < cnt ? (int) threadIdx.x : 0)];
        __syncthreads();
    }

    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int warp_m = warp >> 2, warp_n = warp & 3;   // 2 token tiles x 4 row quarters
    const bool live = warp_m < ntiles;
    const int group = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = ((lane >> 4) & 1) * 16;
    const int sfa_row = ((lane & 1) << 3) | group;


    bool mt_live[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
        mt_live[mt] = true;
        if constexpr (W4) mt_live[mt] = first + warp_m * Tile + mt * 16 < cnt;
    }
    unsigned b_base_mod16[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int sr = b_tile_row<SWIGLU>(warp_n, r) + group;
        const uint8_t* base_row = w_src + (size_t) b_row<SWIGLU>(rb, sr, a.half) * row_bytes;
        b_base_mod16[r] = (unsigned) (reinterpret_cast<uintptr_t>(base_row) & 15u);
    }
#ifdef BASALT_MXFP8_F16
    // the rows whose scales this lane applies (2 tig, 2 tig + 1) start at other bytes of a segment than the one it loads
    unsigned f_base_mod16[4][2];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const int sr = b_tile_row<SWIGLU>(warp_n, r) + 2 * tig + e;
            const uint8_t* base_row = w_src + (size_t) b_row<SWIGLU>(rb, sr, a.half) * row_bytes;
            f_base_mod16[r][e] = (unsigned) (reinterpret_cast<uintptr_t>(base_row) & 15u);
        }
#endif

    float acc[MT][4][4] = {};
    if constexpr (!W4) {
#ifdef BASALT_MXFP8_F16
        return;   // not reached: run() takes MXFP8 weights on sm_100 and newer only
#else
        uint64_t* full = reinterpret_cast<uint64_t*>(smem + kHalves * kSlot);
        uint64_t* empty = full + kHalves;
        const int n_rows = ntiles * Tile;
        if (threadIdx.x == 0) {
#pragma unroll
            for (int i = 0; i < kHalves; ++i) {
                mbar_init(full + i, kProducers);
                mbar_init(empty + i, 32 * 4 * ntiles);
            }
        }
        __syncthreads();
        const int nh = 2 * nkt;
        if (threadIdx.x >= kConsumers) {
            const int pl = (int) threadIdx.x - kConsumers;
            // B: copy j is segment (pl + 64 j) % 5 of row (pl + 64 j) / 5; A: chunk pl % 4 of row pl / 4 + 16 j.
            constexpr int kBCopies = kBR * 5 / kProducers, kACopies = kBT * 4 / kProducers;
            constexpr int kSCopies = kBT / kProducers;
            static_assert(kBR * 5 % kProducers == 0 && kBT * 4 % kProducers == 0 && kBT % kProducers == 0);
            const uint8_t* bsrc[kBCopies];
            int bdst[kBCopies], bseg[kBCopies];
#pragma unroll
            for (int j = 0; j < kBCopies; ++j) {
                const int idx = pl + kProducers * j, row = idx / 5;
                bseg[j] = idx - row * 5;
                bdst[j] = kSlotA + kSlotASc + row * kBHalfStride + bseg[j] * 16;
                bsrc[j] = w_src + (size_t) b_row<SWIGLU>(rb, row, a.half) * row_bytes;
            }
            const uint8_t* asrc[kACopies];
            const uint8_t* ssrc[kSCopies];
#pragma unroll
            for (int j = 0; j < kACopies; ++j) {
                const int r = (pl >> 2) + kProducers / 4 * j, rr = r < n_rows ? r : 0;
                const int src_row = GATHER ? tok_s[rr] : (brow0 + (first + rr < cnt ? rr : 0));
                asrc[j] = a.a_codes + (size_t) src_row * (size_t) a.w_cols + (pl & 3) * 16;
            }
#pragma unroll
            for (int j = 0; j < kSCopies; ++j) {
                const int r = pl + kProducers * j, rr = r < n_rows ? r : 0;
                const int src_row = GATHER ? tok_s[rr] : (brow0 + (first + rr < cnt ? rr : 0));
                ssrc[j] = a.a_scales + (size_t) src_row * (size_t) (a.w_cols >> 5);
            }
            int slot = 0;
            unsigned ph = 0;
            for (int h = 0; h < nh; ++h) {
                if (h >= kHalves) mbar_wait(empty + slot, ph ^ 1u);
                const int kt = h >> 1, hf = h & 1;
                uint8_t* sl = smem + slot * kSlot;
                const size_t koff = (size_t) kt * kBK + (size_t) hf * kHalfK;
#pragma unroll
                for (int j = 0; j < kACopies; ++j) {
                    const int r = (pl >> 2) + kProducers / 4 * j;
                    if (r < n_rows) cp_async16(sl + swh(r, pl & 3), asrc[j] + koff);
                }
                if (!hf) {
#pragma unroll
                    for (int j = 0; j < kSCopies; ++j) {
                        const int r = pl + kProducers * j;
                        if (r < n_rows) cp_async4(sl + kSlotA + r * 4, ssrc[j] + (size_t) kt * 4);
                    }
                }
#pragma unroll
                for (int j = 0; j < kBCopies; ++j) {
                    // the first half [S, S + 68) needs all 5 segments from S rounded down; the second [S + 68, S + 132)
                    // its 5th only when S + 68 is not 16-byte aligned (else it would read past the block)
                    const uint8_t* p = bsrc[j] + (size_t) kt * kBlockBytes + (hf ? 68 : 0);
                    const uint8_t* al = reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(p) & ~(uintptr_t) 15);
                    if (!hf || bseg[j] < 4 || al != p) cp_async16(sl + bdst[j], al + bseg[j] * 16);
                }
                mbar_cp_arrive(full + slot);
                if (++slot == kHalves) slot = 0, ph ^= 1u;
            }
            cp_wait<0>();
            return;
        }
        if (!live) return;
        int slot = 0;
        unsigned ph = 0;
        for (int kt = 0; kt < nkt; ++kt) {
            unsigned sfa[MT], sfb[4];
            const uint8_t* bp[4];
            auto step = [&]<int KS>(const uint8_t* sl) {
                unsigned af[MT][4];
#pragma unroll
                for (int mt = 0; mt < MT; ++mt)
                    ldsm4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                          smem_addr(sl + swh(warp_m * Tile + mt * 16 + a_row, (KS & 1) * 2 + (a_col >> 4))));
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const uint8_t* q = bp[r] + KS * 32;
                    const unsigned b0 = *reinterpret_cast<const uint32_t*>(q + 4 * tig);
                    const unsigned b1 = *reinterpret_cast<const uint32_t*>(q + 16 + 4 * tig);
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt)
                        mma_mxfp8<KS>(acc[mt][r], af[mt], b0, b1, sfa[mt], sfb[r]);
                }
            };
            mbar_wait(full + slot, ph);
            {
                const uint8_t* sl = smem + slot * kSlot;
                const uint32_t* asc = reinterpret_cast<const uint32_t*>(sl + kSlotA);
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) sfa[mt] = asc[warp_m * Tile + mt * 16 + sfa_row];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int sr = b_tile_row<SWIGLU>(warp_n, r) + group;
                    const int pad = (int) ((b_base_mod16[r] + kt * kBlockBytes) & 15u);
                    const uint8_t* p = sl + kSlotA + kSlotASc + sr * kBHalfStride + pad;
                    const unsigned v = *reinterpret_cast<const uint32_t*>(p);
                    sfb[r] = v & ~__vcmpeq4(v, 0xffffffffu);
                    bp[r] = p + 4;
                }
                step.template operator()<0>(sl);
                step.template operator()<1>(sl);
            }
            mbar_arrive(empty + slot);
            if (++slot == kHalves) slot = 0, ph ^= 1u;
            mbar_wait(full + slot, ph);
            {
                const uint8_t* sl = smem + slot * kSlot;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int sr = b_tile_row<SWIGLU>(warp_n, r) + group;
                    const int pad = (int) ((b_base_mod16[r] + kt * kBlockBytes + 68) & 15u);
                    bp[r] = sl + kSlotA + kSlotASc + sr * kBHalfStride + pad - 64;   // so that step KS reads + KS * 32
                }
                step.template operator()<2>(sl);
                step.template operator()<3>(sl);
            }
            mbar_arrive(empty + slot);
            if (++slot == kHalves) slot = 0, ph ^= 1u;
        }
#endif
    } else {
    static_assert(NS == 2);
#pragma unroll
    for (int s0 = 0; s0 < NS - 1; ++s0) {
        if (s0 < nkt)
            load_stage<GATHER, SWIGLU, W4, CM, Sectors>(s0, s0, smem, tok_s, ntiles, brow0, cnt, first,
                                                        a.a_codes, a.a_scales, a.w_cols, w_src, row_bytes, rb, a.half);
        cp_commit();
    }
    // Column-major weights: stage 0's into its tile now; stage kt + 1's loads are in flight across stage kt's MMAs and
    // written into the other tile after them (its last reads were before this stage's barrier, the next after the next).
    const int64_t w_rows_all = (int64_t) a.row_tiles * kBR;
    [[maybe_unused]] CmRegs cm;
    if constexpr (CM) {
        cm_load(cm, w_src, w_rows_all, 0, rb);
        cm_store(cm, smem + NS * AStage);
    }

    for (int kt = 0; kt < nkt; ++kt) {
        // The same barrier covers the copies into this stage and the last reads from the other one.
        cp_wait<0>();
        __syncthreads();
        if (kt + 1 < nkt) {
            load_stage<GATHER, SWIGLU, W4, CM, Sectors>((kt + 1) % NS, kt + 1, smem, tok_s, ntiles, brow0, cnt, first,
                                                        a.a_codes, a.a_scales, a.w_cols, w_src, row_bytes, rb, a.half);
            cp_commit();
            if constexpr (CM) cm_load(cm, w_src, w_rows_all, kt + 1, rb);
        }

        if (live) {
            const int st = kt % NS;
            const uint8_t* as = smem + st * AStage;
            const uint8_t* bs = smem + NS * AStage + st * BStage;
            const uint32_t* asc = reinterpret_cast<const uint32_t*>(as + ACodeBytes);

            auto compute = [&]<int LiveMT>() {
                unsigned sfa[LiveMT];
#pragma unroll
                for (int mt = 0; mt < LiveMT; ++mt) sfa[mt] = asc[warp_m * Tile + mt * 16 + sfa_row];

                unsigned sfb[4];
                const uint8_t* bp[4];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int sr = b_tile_row<SWIGLU>(warp_n, r) + group;
                    const int pad = (CM || Sectors) ? 0 : (int) ((b_base_mod16[r] + kt * (W4 ? kB4Row : kBlockBytes)) & 15u);
                    [[maybe_unused]] const uint8_t* p = bs + sr * (CM ? kB4CmRowStride : (W4 ? kB4RowStride : kBRowStride)) + pad;
                    if constexpr (Sectors) {
                        const uint8_t* scales = bs + 8192 + warp_n * 128 + (sr & 31);
                        bp[r] = bs + warp_n * 2048 + 32 * (tig ^ ((warp_n & 1) * 2)) + 4 * group;
                        const unsigned v = scales[32 * tig];
                        sfb[r] = v == 255u ? 0u : v;
                    } else if constexpr (CM) {   // the row's four scales, then its four blocks' 16 bytes of pairs
                        bp[r] = p + 4;
                        const unsigned v = p[tig];
                        sfb[r] = v == 255u ? 0u : v;
                    } else if constexpr (W4) {   // one raw block's scale per lane
                        bp[r] = p;
                        const unsigned v = p[tig * kB4Block];
                        sfb[r] = v == 255u ? 0u : v;
                    } else {
                        bp[r] = p + 4;
                        const unsigned v = *reinterpret_cast<const uint32_t*>(p);
                        sfb[r] = v & ~__vcmpeq4(v, 0xffffffffu);
                    }
                }
#ifdef BASALT_MXFP8_F16
                // the scales of this lane's own two rows (group, group + 8) and two columns (2 tig, 2 tig + 1)
                uint32_t ua[LiveMT][2], ub[4][2];
#pragma unroll
                for (int mt = 0; mt < LiveMT; ++mt)
#pragma unroll
                    for (int h = 0; h < 2; ++h) ua[mt][h] = asc[warp_m * Tile + mt * 16 + h * 8 + group];
#pragma unroll
                for (int r = 0; r < 4; ++r)
#pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const int pad = CM ? 0 : (int) ((f_base_mod16[r][e] + kt * kB4Row) & 15u);
                        const uint8_t* p = bs + (b_tile_row<SWIGLU>(warp_n, r) + 2 * tig + e) * (CM ? kB4CmRowStride : kB4RowStride) + pad;
                        ub[r][e] = CM ? *reinterpret_cast<const uint32_t*>(p)   // the four blocks' scales side by side
                                 : W4 ? (uint32_t) p[0] | (uint32_t) p[kB4Block] << 8 | (uint32_t) p[2 * kB4Block] << 16 |
                                            (uint32_t) p[3 * kB4Block] << 24
                                      : 0u;
                    }
                (void) sfa;
#endif

                auto step = [&]<int KS>() {
                    unsigned af[LiveMT][4];
#pragma unroll
                    for (int mt = 0; mt < LiveMT; ++mt)
                        ldsm4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                              smem_addr(as + swa(warp_m * Tile + mt * 16 + a_row, KS * 32 + a_col)));
#ifdef BASALT_MXFP8_F16
                    uint32_t fa[LiveMT][2][4];
                    float xa[LiveMT][2];
#pragma unroll
                    for (int mt = 0; mt < LiveMT; ++mt) {
#pragma unroll
                        for (int i = 0; i < 4; ++i) fa[mt][0][i] = e4m3_f16<0>(af[mt][i]), fa[mt][1][i] = e4m3_f16<1>(af[mt][i]);
#pragma unroll
                        for (int h = 0; h < 2; ++h) xa[mt][h] = ue8m0((ua[mt][h] >> (8 * KS)) & 0xFFu) * kF16Codes;
                    }
#endif
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        unsigned b0, b1;
                        if constexpr (Sectors) {
                            const uint32_t* w = reinterpret_cast<const uint32_t*>(bp[r] + 512 * KS);
                            const int perm = r & 1 ? 0x7632 : 0x5410;
                            const uint32_t x = __byte_perm(w[0], w[32], perm);
                            const uint32_t y = __byte_perm(w[64], w[96], perm);
                            const unsigned shift = r < 2 ? 0 : 4;
                            b0 = ((x >> shift) & 0x0F0F0F0Fu) << 2;
                            b1 = ((y >> shift) & 0x0F0F0F0Fu) << 2;
                        } else if constexpr (CM) {   // bytes 4t..4t+3 of block KS's pairs, word-aligned in the tile
                            const uint32_t x = *reinterpret_cast<const uint32_t*>(bp[r] + KS * 16 + 4 * tig);
                            b0 = (x & 0x0F0F0F0Fu) << 2;
                            b1 = (x >> 2) & 0x3C3C3C3Cu;
                        } else if constexpr (W4) {   // bytes 4t..4t+3 of block KS's pairs (from a 4-byte-aligned row: funnel two words)
                            constexpr int kOff = (KS * kB4Block + 1) & 3;
                            const uint32_t* w = reinterpret_cast<const uint32_t*>(bp[r] + KS * kB4Block + 1 - kOff + 4 * tig);
                            const uint32_t x = kOff ? __funnelshift_r(w[0], w[1], 8 * kOff) : w[0];
                            b0 = (x & 0x0F0F0F0Fu) << 2;   // E2M1 codes where the MMA reads them: bits 5..2
                            b1 = (x >> 2) & 0x3C3C3C3Cu;
                        } else {
                            const uint8_t* q = bp[r] + KS * 32;
                            b0 = *reinterpret_cast<const uint32_t*>(q + 4 * tig);
                            b1 = *reinterpret_cast<const uint32_t*>(q + 16 + 4 * tig);
                        }
#ifdef BASALT_MXFP8_F16
                        const uint32_t b00 = e2m1_f16<0>(b0), b01 = e2m1_f16<0>(b1), b10 = e2m1_f16<1>(b0), b11 = e2m1_f16<1>(b1);
                        const float xb[2] = {ue8m0((ub[r][0] >> (8 * KS)) & 0xFFu), ue8m0((ub[r][1] >> (8 * KS)) & 0xFFu)};
#pragma unroll
                        for (int mt = 0; mt < LiveMT; ++mt) {
                            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            mma_f16(d, fa[mt][0], b00, b01);
                            mma_f16(d, fa[mt][1], b10, b11);
#pragma unroll
                            for (int h = 0; h < 2; ++h)
#pragma unroll
                                for (int e = 0; e < 2; ++e) acc[mt][r][2 * h + e] += d[2 * h + e] * xa[mt][h] * xb[e];
                        }
#else
#pragma unroll
                        for (int mt = 0; mt < LiveMT; ++mt)
                            mma_mxfp8<KS, W4>(acc[mt][r], af[mt], b0, b1, sfa[mt], sfb[r]);
#endif
                    }
                };
                step.template operator()<0>();
                step.template operator()<1>();
                step.template operator()<2>();
                step.template operator()<3>();
            };
            if constexpr (W4) {
                if constexpr (MT == 1) compute.template operator()<1>();
                else if constexpr (MT == 2) {
                    if (mt_live[1]) compute.template operator()<2>();
                    else compute.template operator()<1>();
                } else {
                    if (mt_live[2]) compute.template operator()<MT>();
                    else if (mt_live[1]) compute.template operator()<2>();
                    else compute.template operator()<1>();
                }
            } else {
                compute.template operator()<MT>();
            }
        }
        if constexpr (CM) {
            if (kt + 1 < nkt) cm_store(cm, smem + NS * AStage + ((kt + 1) % NS) * BStage);
        }
    }

    }

    if (!live) return;

    store_tile<SWIGLU, W4, MT, Tile>(a, acc, mt_live, warp_m, warp_n, group, tig, first, cnt, brow0, rb);
}

// The TMA path, persistent: each CTA takes tiles blockIdx.x, + gridDim.x, ... of the grouped order (as gemm_kernel's grid),
// so the producer fetches the next tile's first stages while the consumers store the last one.
template <bool SWIGLU>
__global__ __launch_bounds__(kThreadsT, 1) void gemm_tma_kernel(const GemmArgs a, const __grid_constant__ TmaMaps tm) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    extern __shared__ __align__(1024) uint8_t smem[];
    uint8_t* sbase = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(smem) + 1023) & ~(uintptr_t) 1023);
    uint8_t* scb = sbase + kTStages * kTStage;
    uint64_t* full = reinterpret_cast<uint64_t*>(scb + 2 * kTScale);
    uint64_t* empty = full + kTStages;
    uint64_t* sfull = empty + kTStages;
    uint64_t* sempty = sfull + 2;
    constexpr int MT = kTileT / 16;
    const int rt = a.row_tiles;
    const int cnt = a.bounds[1] - a.bounds[0];
    const int nb = (cnt + kBTt - 1) / kBTt;
    const int ntot = rt * nb;
    const int nkt = a.w_cols / kBK;
    const auto tile_of = [&](int t, int& rb, int& tp) {
        const int grp = t / (kGroupTilesT * nb);
        const int gsize = min(kGroupTilesT, rt - grp * kGroupTilesT);
        const int w = t - grp * kGroupTilesT * nb;
        rb = grp * kGroupTilesT + w % gsize;
        tp = w / gsize;
    };
    if (threadIdx.x == 0) {
#pragma unroll
        for (int i = 0; i < kTStages; ++i) {
            mbar_init(full + i, 1);
            mbar_init(empty + i, kConsumers);
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            mbar_init(sfull + i, 1);
            mbar_init(sempty + i, kConsumers);
        }
        asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int s = 0, g = 0;   // the stage ring's position and the scale ring's group count, alike in producer and consumers
    unsigned ph = 0;
    if (warp == kConsumers / 32) {
        if (lane != 0) return;
        for (int t = blockIdx.x; t < ntot; t += gridDim.x) {
            int rb, tp;
            tile_of(t, rb, tp);
            const int brow0 = a.bounds[0] + tp * kBTt;
            // the stage's weight rows as 2 boxes of 64 (SWIGLU: the gate's and the up's)
            const int by0 = SWIGLU ? rb * 64 : rb * kBR, by1 = SWIGLU ? a.half + rb * 64 : rb * kBR + 64;
            for (int kt = 0; kt < nkt; ++kt) {
                mbar_wait(empty + s, ph ^ 1u);   // passes at once on the ring's first lap
                if ((kt & 3) == 0) {
                    const int sc = g & 1;
                    mbar_wait(sempty + sc, ((g >> 1) & 1) ^ 1u);
                    mbar_expect(sfull + sc, kTScale);
                    tma2d(scb + sc * kTScale, &tm.sc, kt * 4, brow0, sfull + sc);
                    ++g;
                }
                uint8_t* st = sbase + s * kTStage;
                mbar_expect(full + s, kTStage);
                tma2d(st, &tm.a, kt * kBK, brow0, full + s);
                const int bx = (kt * kBlockBytes) & ~15;
                tma2d(st + kTAStage, &tm.b, bx, by0, full + s);
                tma2d(st + kTAStage + 64 * kTBRow, &tm.b, bx, by1, full + s);
                if (++s == kTStages) s = 0, ph ^= 1u;
            }
        }
        return;
    }
    const int warp_m = warp >> 2, warp_n = warp & 3;   // 2 x 48 tokens x 4 x 32 rows
    const int group = lane >> 2, tig = lane & 3;
    const int a_row = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_col = ((lane >> 4) & 1) * 16;
    const int sfa_row = ((lane & 1) << 3) | group;
    bool mt_live[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) mt_live[mt] = true;
    for (int t = blockIdx.x; t < ntot; t += gridDim.x) {
        int rb, tp;
        tile_of(t, rb, tp);
        const int first = tp * kBTt;
        const int brow0 = a.bounds[0] + first;
        const bool live = warp_m < (cnt - first + kTileT - 1) / kTileT;
        float acc[MT][4][4] = {};
        for (int kt = 0; kt < nkt; ++kt) {
            const int sc = (g - ((kt & 3) != 0)) & 1;
            if ((kt & 3) == 0) {
                mbar_wait(sfull + (g & 1), (g >> 1) & 1);
                ++g;
            }
            mbar_wait(full + s, ph);
            if (live) {
                const uint8_t* as = sbase + s * kTStage;
                const uint8_t* bs = as + kTAStage;
                const uint8_t* scp = scb + ((g - 1) & 1) * kTScale + (kt & 3) * 4;
                unsigned sfa[MT], sfb[4];
                const uint8_t* bp[4];
#pragma unroll
                for (int mt = 0; mt < MT; ++mt)
                    sfa[mt] = *reinterpret_cast<const uint32_t*>(scp + (warp_m * kTileT + mt * 16 + sfa_row) * 16);
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const uint8_t* p = bs + (b_tile_row<SWIGLU>(warp_n, r) + group) * kTBRow + ((kt * kBlockBytes) & 15);
                    const unsigned v = *reinterpret_cast<const uint32_t*>(p);
                    sfb[r] = v & ~__vcmpeq4(v, 0xffffffffu);
                    bp[r] = p + 4;
                }
                auto step = [&]<int KS>() {
                    unsigned af[MT][4];
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt)
                        ldsm4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                              smem_addr(as + swa(warp_m * kTileT + mt * 16 + a_row, KS * 32 + a_col)));
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const uint8_t* q = bp[r] + KS * 32;
                        const unsigned b0 = *reinterpret_cast<const uint32_t*>(q + 4 * tig);
                        const unsigned b1 = *reinterpret_cast<const uint32_t*>(q + 16 + 4 * tig);
#pragma unroll
                        for (int mt = 0; mt < MT; ++mt) mma_mxfp8<KS>(acc[mt][r], af[mt], b0, b1, sfa[mt], sfb[r]);
                    }
                };
                step.template operator()<0>();
                step.template operator()<1>();
                step.template operator()<2>();
                step.template operator()<3>();
            }
            mbar_arrive(empty + s);
            if ((kt & 3) == 3 || kt == nkt - 1) mbar_arrive(sempty + sc);
            if (++s == kTStages) s = 0, ph ^= 1u;
        }
        if (live) store_tile<SWIGLU, false, MT, kTileT>(a, acc, mt_live, warp_m, warp_n, group, tig, first, cnt, brow0, rb);
    }
#else
    (void) a, (void) tm;   // not reached: run() takes the TMA path on sm_100 and newer only
#endif
}

}  // namespace

size_t act_bytes(int64_t rows, int64_t cols) { return scale_off(rows, cols) + (size_t) rows * (size_t) (cols >> 5); }

static void plan_blocks_for(const int32_t* bounds, int n, int32_t* blk_off, void* stream, const char* name,
                            int block_tokens) {
    if (n <= 0 || n > 1024) {
        basalt::log::error("basalt", "prefill mxfp8: %s n=%d", name, n);
        std::exit(1);
    }
    int p2 = 1;
    while (p2 < n) p2 <<= 1;
    plan_blocks_kernel<<<1, p2, 0, (cudaStream_t) stream>>>(bounds, n, blk_off, block_tokens);
    ck("plan_blocks");
}

void plan_blocks(const int32_t* bounds, int n, int32_t* blk_off, void* stream) {
    plan_blocks_for(bounds, n, blk_off, stream, "plan_blocks", kBT);
}

void plan_blocks_w4(const int32_t* bounds, int n, int32_t* blk_off, void* stream) {
    plan_blocks_for(bounds, n, blk_off, stream, "plan_blocks_w4", kBT4);
}

void quantize_tokens(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols % 128 != 0) {
        basalt::log::error("basalt", "prefill mxfp8: quantize_tokens cols %lld", (long long) cols);
        std::exit(1);
    }
    const int gpr = (int) (cols >> 7);
    const int threads = gpr <= 32 ? gpr * 32 : 256;
    const dim3 grid((unsigned) rows, (unsigned) (gpr <= 32 ? 1 : (gpr + 7) / 8));
    auto* codes = static_cast<uint8_t*>(act);
    quantize_mxfp8_kernel<float><<<grid, threads, 0, (cudaStream_t) stream>>>(
        x, rows, cols, ld, codes, codes + scale_off(rows, cols), nullptr, nullptr, nullptr);
    ck("quantize_tokens");
}

void quantize_f16(const uint16_t* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols % 128 != 0) {
        basalt::log::error("basalt", "prefill mxfp8: quantize_f16 cols %lld", (long long) cols);
        std::exit(1);
    }
    const int gpr = (int) (cols >> 7);
    const int threads = gpr <= 32 ? gpr * 32 : 256;
    const dim3 grid((unsigned) rows, (unsigned) (gpr <= 32 ? 1 : (gpr + 7) / 8));
    auto* codes = static_cast<uint8_t*>(act);
    quantize_mxfp8_kernel<uint16_t><<<grid, threads, 0, (cudaStream_t) stream>>>(
        x, rows, cols, ld, codes, codes + scale_off(rows, cols), nullptr, nullptr, nullptr);
    ck("quantize_f16");
}

void quantize_range(const float* x, int64_t cols, int64_t ld, void* act, int64_t act_rows, const int32_t* first,
                    const int32_t* end, int64_t max_rows, void* stream) {
    if (max_rows <= 0) return;
    if (cols % 128 != 0) {
        basalt::log::error("basalt", "prefill mxfp8: quantize_range cols %lld", (long long) cols);
        std::exit(1);
    }
    const int gpr = (int) (cols >> 7);
    const int threads = gpr <= 32 ? gpr * 32 : 256;
    const dim3 grid((unsigned) max_rows, (unsigned) (gpr <= 32 ? 1 : (gpr + 7) / 8));
    auto* codes = static_cast<uint8_t*>(act);
    quantize_mxfp8_kernel<float><<<grid, threads, 0, (cudaStream_t) stream>>>(
        x, act_rows, cols, ld, codes, codes + scale_off(act_rows, cols), first, end, nullptr);
    ck("quantize_range");
}

void quantize_rows(const float* x, const int32_t* ids, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols % 128 != 0) {
        basalt::log::error("basalt", "prefill mxfp8: quantize_rows cols %lld", (long long) cols);
        std::exit(1);
    }
    const int gpr = (int) (cols >> 7);
    const int threads = gpr <= 32 ? gpr * 32 : 256;
    const dim3 grid((unsigned) rows, (unsigned) (gpr <= 32 ? 1 : (gpr + 7) / 8));
    auto* codes = static_cast<uint8_t*>(act);
    quantize_mxfp8_kernel<float><<<grid, threads, 0, (cudaStream_t) stream>>>(
        x, rows, cols, ld, codes, codes + scale_off(rows, cols), nullptr, nullptr, ids);
    ck("quantize_rows");
}

void swiglu_clamped_quantize(const float* gate, const float* up, int64_t rows, int64_t n_ff, float limit, void* act,
                             void* stream) {
    if (rows <= 0) return;
    if (n_ff % 128 != 0) {
        basalt::log::error("basalt", "prefill mxfp8: swiglu_clamped_quantize n_ff %lld", (long long) n_ff);
        std::exit(1);
    }
    const int gpr = (int) (n_ff >> 7);
    const int threads = gpr <= 32 ? gpr * 32 : 256;
    const dim3 grid((unsigned) rows, (unsigned) (gpr <= 32 ? 1 : (gpr + 7) / 8));
    auto* codes = static_cast<uint8_t*>(act);
    swiglu_clamped_mxfp8_kernel<<<grid, threads, 0, (cudaStream_t) stream>>>(gate, up, rows, n_ff, limit, codes,
                                                                             codes + scale_off(rows, n_ff));
    ck("swiglu_clamped_quantize");
}

namespace {
__global__ void write_table_kernel(const BlobTable t, unsigned long long* __restrict__ dst) {
    if ((int) threadIdx.x < t.n) dst[threadIdx.x] = (unsigned long long) (uintptr_t) t.blob[threadIdx.x];
}
}  // namespace

void write_table(const BlobTable& t, unsigned long long* dst, void* stream) {
    if (t.n <= 0) return;
    if (t.n > kTableMax) {
        basalt::log::error("basalt", "prefill mxfp8: write_table n=%d", t.n);
        std::exit(1);
    }
    write_table_kernel<<<1, kTableMax, 0, (cudaStream_t) stream>>>(t, dst);
    ck("write_table");
}

namespace {
using EncodeTiled = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                 const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                 CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
EncodeTiled encode_tiled() {
    static const EncodeTiled fn = [] {
        void* f = nullptr;
        cudaDriverEntryPointQueryResult q{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &f, 12000, cudaEnableDefault, &q) != cudaSuccess ||
            q != cudaDriverEntryPointSuccess)
            f = nullptr;
        return reinterpret_cast<EncodeTiled>(f);
    }();
    return fn;
}
// A 2D byte tensor [h][w] (rows w bytes apart), copied in boxes of [bh][bw]
bool tensor_map(CUtensorMap* m, const void* base, uint64_t w, uint64_t h, uint32_t bw, uint32_t bh, bool swizzle) {
    const cuuint64_t dims[2] = {w, h}, strides[1] = {w};
    const cuuint32_t box[2] = {bw, bh}, step[2] = {1, 1};
    return encode_tiled()(m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(base), dims, strides, box, step,
                          CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_NONE,
                          CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}
// The TMA path: one weight matrix read in place, K a multiple of 512 (16-byte row strides), 16-byte aligned planes.
bool tma_path(const Product& p, const uint8_t* w, const uint8_t* codes, const uint8_t* scales) {
    const auto al = [](const void* q) { return (reinterpret_cast<uintptr_t>(q) & 15u) == 0; };
    return !p.w_mxfp4 && p.n == 1 && !p.ids && !p.blobs && p.w_cols % 512 == 0 && p.act_rows > 0 &&
           p.act_rows < (int64_t(1) << 31) && al(w) && al(codes) && al(scales) && encode_tiled() != nullptr;
}
bool runs_mxfp8_weights() {
    int dev = 0, major = 0;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    return major >= 10;
}
}  // namespace

void run(const Product& p, void* stream) {
    if (p.blocks <= 0 || p.n <= 0) return;
    if (!p.w_mxfp4 && !runs_mxfp8_weights()) {
        basalt::log::error("basalt", "prefill mxfp8: MXFP8 weights need the FP8 tensor cores of sm_100 or newer");
        std::exit(1);
    }
    if (p.down_sectors && (p.colmajor_w4 || !p.w_mxfp4 || p.swiglu || p.ids || p.relu2_act ||
                           p.w_rows != 768 || p.w_cols != 4096)) {
        basalt::log::error("basalt", "prefill mxfp8: bad resident MXFP4 down product");
        std::exit(1);
    }
    if (p.w_rows % kBR != 0 || p.w_cols % kBK != 0 || p.n > 1024) {
        basalt::log::error("basalt", "prefill mxfp8: bad shape [%lld x %lld] n=%d",
                           (long long) p.w_rows, (long long) p.w_cols, p.n);
        std::exit(1);
    }
    static std::atomic<bool> raised[64];
    int dev = 0;
    cudaGetDevice(&dev);
    if (!raised[dev].load(std::memory_order_acquire)) {
        auto opt = [](auto fn) {
            if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytesP) != cudaSuccess) {
                basalt::log::error("basalt", "prefill mxfp8: shared-memory opt-in failed");
                std::exit(1);
            }
        };
        opt(gemm_kernel<true, true, false>);
        opt(gemm_kernel<false, true, false>);
        opt(gemm_kernel<true, false, false>);
        opt(gemm_kernel<false, false, false>);
        for (auto fn : {gemm_tma_kernel<false>, gemm_tma_kernel<true>})
            if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytesT) != cudaSuccess) {
                basalt::log::error("basalt", "prefill mxfp8: shared-memory opt-in failed");
                std::exit(1);
            }
        if (cudaFuncSetAttribute(gemm_kernel<true, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes4) !=
                cudaSuccess ||
            cudaFuncSetAttribute(gemm_kernel<false, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes4) !=
                cudaSuccess ||
            cudaFuncSetAttribute(gemm_kernel<true, false, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 kSmemBytes4) != cudaSuccess ||
            cudaFuncSetAttribute(gemm_kernel<false, false, true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 kSmemBytes4) != cudaSuccess ||
            cudaFuncSetAttribute(gemm_kernel<false, false, true, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 kSmemBytes4) != cudaSuccess) {
            basalt::log::error("basalt", "prefill mxfp8: shared-memory opt-in failed");
            std::exit(1);
        }
        raised[dev].store(true, std::memory_order_release);
    }
    GemmArgs a{};
    a.base = p.base;
    a.blobs = p.blobs;
    a.stride = p.stride;
    a.w_off = p.w_off;
    a.a_codes = static_cast<const uint8_t*>(p.act);
    a.a_scales = a.a_codes + scale_off(p.act_rows, p.w_cols);
    a.bounds = p.bounds;
    a.blk_off = p.blk_off;
    a.ids = p.ids;
    a.dst_ids = p.dst_ids;
    a.dst_tok = p.dst_tok;
    a.dst_weights = p.dst_weights;
    a.dst = p.dst;
    a.dst_f16 = p.dst_f16;
    a.ld_dst = p.ld_dst;
    a.n = p.n;
    a.w_cols = (int) p.w_cols;
    a.half = (int) (p.w_rows / 2);
    a.row_tiles = (int) (p.w_rows / kBR);
    a.gate_softcap = p.gate_softcap;
    a.up_softcap = p.up_softcap;
    a.gelu = p.gelu;
    if (p.dst_weights && (!p.dst_tok || p.swiglu || p.relu2_act || p.dst_f16 || !p.dst)) {
        basalt::log::error("basalt", "prefill mxfp8: weighted scatter-add takes plain FP32 dst + dst_tok");
        std::exit(1);
    }
    if (p.relu2_act) {
        if (p.swiglu) {
            basalt::log::error("basalt", "prefill mxfp8: the squared-ReLU planes take the plain product");
            std::exit(1);
        }
        a.mx_codes = static_cast<uint8_t*>(p.relu2_act);
        a.mx_scales = a.mx_codes + scale_off(p.relu2_rows, p.w_rows);
        a.relu2_cap = p.relu2_cap;
        {   // x * (1 / cap) rounds as x / cap exactly when cap is a power of two
            int ex = 0;
            const float m = std::frexp(p.relu2_cap, &ex);
            a.relu2_inv = p.relu2_cap > 0.0f && m == 0.5f ? 1.0f / p.relu2_cap : 0.0f;
        }
    }
    const dim3 grid((unsigned) (p.w_rows / kBR), (unsigned) p.blocks);
    cudaStream_t s = (cudaStream_t) stream;
    const uint8_t* w = p.base + p.w_off;
    if (tma_path(p, w, a.a_codes, a.a_scales)) {
        TmaMaps tm;
        const int64_t row_bytes = p.w_cols / kBK * kBlockBytes;
        if (!tensor_map(&tm.a, a.a_codes, (uint64_t) p.w_cols, (uint64_t) p.act_rows, kBK, kBTt, true) ||
            !tensor_map(&tm.sc, a.a_scales, (uint64_t) (p.w_cols / 32), (uint64_t) p.act_rows, 16, kBTt, false) ||
            !tensor_map(&tm.b, w, (uint64_t) row_bytes, (uint64_t) p.w_rows, kTBRow, 64, false)) {
            basalt::log::error("basalt", "prefill mxfp8: tensor map encoding failed");
            std::exit(1);
        }
        // one CTA an SM, at most one a tile (p.blocks bounds the 128-token blocks, so 4/3 of it the 96-token ones)
        static std::atomic<int> sms[64];
        if (sms[dev].load(std::memory_order_relaxed) == 0) {
            int n = 0;
            cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
            sms[dev].store(n, std::memory_order_relaxed);
        }
        const int64_t tiles = a.row_tiles * ((p.blocks * kBT + kBTt - 1) / kBTt);
        const dim3 tgrid((unsigned) std::min<int64_t>(tiles, sms[dev].load(std::memory_order_relaxed)));
        if (p.swiglu) gemm_tma_kernel<true><<<tgrid, kThreadsT, kSmemBytesT, s>>>(a, tm);
        else          gemm_tma_kernel<false><<<tgrid, kThreadsT, kSmemBytesT, s>>>(a, tm);
        ck("run");
        return;
    }
    if (p.colmajor_w4 && !p.w_mxfp4) {
        basalt::log::error("basalt", "prefill mxfp8: column-major weights take MXFP4 blocks");
        std::exit(1);
    }
    if (p.w_mxfp4) {
        if (p.swiglu) {
            basalt::log::error("basalt", "prefill mxfp8: MXFP4 weights take the plain product");
            std::exit(1);
        }
        // The column-major and sector layouts load weights 16 bytes at a time.
        if ((p.colmajor_w4 || p.down_sectors) &&
            (p.w_off % 16 != 0 || (!p.blobs && (p.stride % 16 != 0 || reinterpret_cast<uintptr_t>(p.base) % 16 != 0)))) {
            basalt::log::error("basalt", "prefill mxfp8: packed MXFP4 weights take 16-byte aligned matrices");
            std::exit(1);
        }
        const dim3 wgrid((unsigned) (p.blocks * a.row_tiles));
        if (p.down_sectors) {
            gemm_kernel<false, false, true, false, true><<<wgrid, kThreads, kSmemBytes4, s>>>(a);
        } else if (p.colmajor_w4) {
            if (p.ids) gemm_kernel<true, false, true, true><<<wgrid, kThreads, kSmemBytes4, s>>>(a);
            else       gemm_kernel<false, false, true, true><<<wgrid, kThreads, kSmemBytes4, s>>>(a);
        } else if (p.ids) {
            gemm_kernel<true, false, true><<<wgrid, kThreads, kSmemBytes4, s>>>(a);
        } else {
            gemm_kernel<false, false, true><<<wgrid, kThreads, kSmemBytes4, s>>>(a);
        }
    }
    else if (p.ids && p.swiglu)  gemm_kernel<true, true, false><<<grid, kThreadsP, kSmemBytesP, s>>>(a);
    else if (!p.ids && p.swiglu) gemm_kernel<false, true, false><<<grid, kThreadsP, kSmemBytesP, s>>>(a);
    else if (p.ids && !p.swiglu) gemm_kernel<true, false, false><<<grid, kThreadsP, kSmemBytesP, s>>>(a);
    else                         gemm_kernel<false, false, false><<<grid, kThreadsP, kSmemBytesP, s>>>(a);
    ck("run");
}

}  // namespace basalt::prefill::mxfp8
