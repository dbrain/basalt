// include/basalt/kernels/cpu/mxfp4_columns.hpp - an MXFP4 expert's down matrix stored by column, for a hidden row that is
// mostly zeros (a squared ReLU's): only the columns of its nonzero values are read from RAM. Same size as the rows, and
// bitwise the rows' products (mxfp4_256_down_rows).
//
// Layout: bands of kMxColBand output rows; in a band, for each 32 columns (a block of the rows), the band's kMxColBand
// scale bytes, then the 32 columns, a cache line each: byte k holds row k (low nibble) and row k + 64 (high nibble).
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels::cpu {

inline constexpr int kMxColBand = 128;
/// Tokens of a job at most: past it the tokens' nonzero columns together are most of the matrix, and the rows are faster.
inline constexpr int kMxColMaxT = 3;

constexpr size_t mxfp4_columns_bytes(int rows, int n) {
    return (size_t) (rows / kMxColBand) * (size_t) (n / 32) * (size_t) (kMxColBand + 32 * 64);
}

#if defined(__x86_64__) || defined(_M_X64)

/// Whether a down matrix of `rows` rows of `n` values can be stored by column on this CPU.
bool mxfp4_columns_fits(int rows, int n) noexcept;
/// The columns of the rows at `w` (`row_bytes` apart) into `dst` (mxfp4_columns_bytes, 64-byte aligned).
void mxfp4_columns_build(const uint8_t* w, size_t row_bytes, int rows, int n, uint8_t* dst);
/// out[t][r] = w_r . a[t] for rows [r0, r1), both multiples of kMxColBand; a[t]: Q8_0 blocks with no negative value;
/// nt <= kMxColMaxT.
void mxfp4_columns_down(const uint8_t* cols, int n, const void* const* act, int nt, float* const* out, int r0, int r1);
/// The same products, bit for bit, read from an expert blob whose own down matrix [rows][n] is by column
/// (mxfp4_permute_down_colmajor); any nt. Less work a column than the FP32 rows (mxfp4_256_sparse_down_rows): four
/// columns' codes are summed as integers.
void mxfp4_columns_tier_down(const uint8_t* w, int rows, int n, const void* const* act, int nt, float* const* out, int r0, int r1);

#else

inline bool mxfp4_columns_fits(int, int) noexcept { return false; }
inline void mxfp4_columns_build(const uint8_t*, size_t, int, int, uint8_t*) {}
inline void mxfp4_columns_down(const uint8_t*, int, const void* const*, int, float* const*, int, int) {}
inline void mxfp4_columns_tier_down(const uint8_t*, int, int, const void* const*, int, float* const*, int, int) {}

#endif

}  // namespace basalt::kernels::cpu
