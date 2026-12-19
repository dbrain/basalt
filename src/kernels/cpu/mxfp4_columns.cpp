// src/kernels/cpu/mxfp4_columns.cpp - see mxfp4_columns.hpp. The arithmetic is mxfp4_avx2_rows.inc's, turned around: there a
// row keeps eight float lanes for its even blocks and eight for its odd ones, each lane taking four neighbouring columns'
// integer sum times (token scale x block scale); here a lane is a vector over the band's rows, so the same sums, products
// and additions run in the same order, and a lane whose four values are zero would have added +0.
#include "basalt/kernels/cpu/mxfp4_columns.hpp"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "basalt/ggml/ggml_common.h"

#include "basalt/kernels/cpu/expert_layout.hpp"

#include <bit>
#include <cstring>
#include <immintrin.h>

namespace basalt::kernels::cpu {
namespace {

constexpr int kVecs = kMxColBand / 8;                        // float vectors over a band's rows
constexpr size_t kGroup = (size_t) kMxColBand + 32 * 64;     // a band's scales and 32 columns
constexpr int kMaxGroups = 16384 / 32;
constexpr int kAhead = 3;                                    // groups the prefetch runs ahead

alignas(32) constexpr int8_t kValues[32] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
                                            0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int) h))); }

// the half E8M0 scales of eight rows (kE8m0Lut of mxfp4_avx2_rows.inc)
inline __m256 scales8(const uint8_t* e) {
    const __m256i x = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*) e));
    const __m256i one = _mm256_set1_epi32(1);
    const __m256i big = _mm256_slli_epi32(_mm256_sub_epi32(x, one), 23);
    const __m256i tiny = _mm256_sllv_epi32(_mm256_set1_epi32(0x00200000), x);
    return _mm256_castsi256_ps(_mm256_blendv_epi8(big, tiny, _mm256_cmpgt_epi32(_mm256_set1_epi32(2), x)));
}

// One lane: the band's integer sums of up to four columns times their values, into the lane's accumulators.
inline void lane(const uint8_t* cols, uint32_t on, const uint8_t* y, const __m256* ds, __m256* acc) {
    const __m256i values = _mm256_load_si256((const __m256i*) kValues);
    const __m256i low = _mm256_set1_epi8(0x0f);
    const __m256i ya = _mm256_set1_epi16((short) (y[0] | y[1] << 8)), yb = _mm256_set1_epi16((short) (y[2] | y[3] << 8));
    for (int half = 0; half < 2; ++half) {   // 32 bytes of each column: rows 32 half .. and 64 + 32 half ..
        __m256i c[4];
        for (int k = 0; k < 4; ++k)
            c[k] = on >> k & 1 ? _mm256_load_si256((const __m256i*) (cols + 64 * k + 32 * half)) : _mm256_setzero_si256();
        for (int hi = 0; hi < 2; ++hi) {
            __m256i w[4];
            for (int k = 0; k < 4; ++k)
                w[k] = _mm256_shuffle_epi8(values, _mm256_and_si256(hi ? _mm256_srli_epi16(c[k], 4) : c[k], low));
            __m256i p = _mm256_setzero_si256(), q = p;
            if (on & 3u) {
                p = _mm256_maddubs_epi16(ya, _mm256_unpacklo_epi8(w[0], w[1]));
                q = _mm256_maddubs_epi16(ya, _mm256_unpackhi_epi8(w[0], w[1]));
            }
            if (on & 12u) {
                p = _mm256_add_epi16(p, _mm256_maddubs_epi16(yb, _mm256_unpacklo_epi8(w[2], w[3])));
                q = _mm256_add_epi16(q, _mm256_maddubs_epi16(yb, _mm256_unpackhi_epi8(w[2], w[3])));
            }
            const __m128i part[4] = {_mm256_castsi256_si128(p), _mm256_castsi256_si128(q), _mm256_extracti128_si256(p, 1),
                                     _mm256_extracti128_si256(q, 1)};
            const int v0 = 8 * hi + 4 * half;
            for (int k = 0; k < 4; ++k)
                acc[v0 + k] = _mm256_fmadd_ps(ds[v0 + k], _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(part[k])), acc[v0 + k]);
        }
    }
}

struct alignas(32) Acc {
    __m256 v[2][8][kVecs];   // [even or odd block][lane][rows]
};

}  // namespace

bool mxfp4_columns_fits(int rows, int n) noexcept {
    return cpu_avx2_ok() && rows > 0 && rows % kMxColBand == 0 && n > 0 && n % 64 == 0 && n <= 32 * kMaxGroups;
}

void mxfp4_columns_build(const uint8_t* w, size_t row_bytes, int rows, int n, uint8_t* dst) {
    const int groups = n / 32;
    for (int b = 0; b < rows / kMxColBand; ++b)
        for (int g = 0; g < groups; ++g) {
            uint8_t* o = dst + ((size_t) b * groups + g) * kGroup;
            uint8_t* cols = o + kMxColBand;
            std::memset(cols, 0, 32 * 64);
            for (int r = 0; r < kMxColBand; ++r) {
                const uint8_t* blk = w + ((size_t) b * kMxColBand + r) * row_bytes + (size_t) g * 17;   // e, then 16 bytes
                o[r] = blk[0];
                const int sh = r < 64 ? 0 : 4, k = r & 63;
                for (int i = 0; i < 16; ++i) {
                    cols[64 * i + k] |= (uint8_t) ((blk[1 + i] & 15) << sh);
                    cols[64 * (16 + i) + k] |= (uint8_t) ((blk[1 + i] >> 4) << sh);
                }
            }
        }
}

void mxfp4_columns_down(const uint8_t* cols, int n, const void* const* act, int nt, float* const* out, int r0, int r1) {
    static_assert(sizeof(block_mxfp4) == 17 && sizeof(block_q8_0) == 34);
    const int groups = n / 32;
    thread_local uint32_t on[kMaxGroups][kMxColMaxT];
    thread_local uint32_t any[kMaxGroups];
    const block_q8_0* y[kMxColMaxT];
    for (int t = 0; t < nt; ++t) y[t] = (const block_q8_0*) act[t];
    const __m256i zero = _mm256_setzero_si256();
    for (int g = 0; g < groups; ++g) {
        any[g] = 0;
        for (int t = 0; t < nt; ++t) {
            const __m256i q = _mm256_loadu_si256((const __m256i*) y[t][g].qs);
            any[g] |= on[g][t] = ~(uint32_t) _mm256_movemask_epi8(_mm256_cmpeq_epi8(q, zero));
        }
    }
    const auto fetch = [&](const uint8_t* band, int g) {
        uint32_t m = any[g];
        if (!m) return;
        const uint8_t* o = band + (size_t) g * kGroup;
        _mm_prefetch((const char*) o, _MM_HINT_T0);
        _mm_prefetch((const char*) o + 64, _MM_HINT_T0);
        for (; m; m &= m - 1) _mm_prefetch((const char*) o + kMxColBand + 64 * std::countr_zero(m), _MM_HINT_T0);
    };
    thread_local Acc acc[kMxColMaxT];
    for (int r = r0; r < r1; r += kMxColBand) {
        const uint8_t* band = cols + (size_t) (r / kMxColBand) * groups * kGroup;
        for (int t = 0; t < nt; ++t) std::memset((void*) &acc[t], 0, sizeof(Acc));
        for (int g = 0; g < kAhead && g < groups; ++g) fetch(band, g);
        for (int g = 0; g < groups; ++g) {
            if (g + kAhead < groups) fetch(band, g + kAhead);
            if (!any[g]) continue;
            const uint8_t* o = band + (size_t) g * kGroup;
            __m256 sv[kVecs], ds[kVecs];
            for (int k = 0; k < kVecs; ++k) sv[k] = scales8(o + 8 * k);
            for (int t = 0; t < nt; ++t) {
                const uint32_t m = on[g][t];
                if (!m) continue;
                const __m256 dv = _mm256_set1_ps(h2f(y[t][g].d));
                for (int k = 0; k < kVecs; ++k) ds[k] = _mm256_mul_ps(dv, sv[k]);
                const uint8_t* q = (const uint8_t*) y[t][g].qs;
                for (int l = 0; l < 8; ++l)
                    if (const uint32_t four = m >> (4 * l) & 15u)
                        lane(o + kMxColBand + 256 * l, four, q + 4 * l, ds, acc[t].v[g & 1][l]);
            }
        }
        for (int t = 0; t < nt; ++t)
            for (int k = 0; k < kVecs; ++k) {   // hsum8(even + odd), its additions in its order
                __m256 x[8];
                for (int l = 0; l < 8; ++l) x[l] = _mm256_add_ps(acc[t].v[0][l][k], acc[t].v[1][l][k]);
                const __m256 a = _mm256_add_ps(_mm256_add_ps(x[4], x[0]), _mm256_add_ps(x[6], x[2]));
                const __m256 b = _mm256_add_ps(_mm256_add_ps(x[5], x[1]), _mm256_add_ps(x[7], x[3]));
                _mm256_storeu_ps(out[t] + r + 8 * k, _mm256_add_ps(a, b));
            }
    }
}

}  // namespace basalt::kernels::cpu
