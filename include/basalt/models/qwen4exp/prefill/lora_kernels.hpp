// include/basalt/models/qwen4exp/prefill/lora_kernels.hpp - the adapter's kernels (prefill/lora.hpp): the factors
// dequantized for cuBLAS (lora.cu), and the routed experts' products that read the factors' codes in place
// (lora_experts.cu).
#pragma once

#include "basalt/models/qwen4exp/prefill/lora.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace basalt::prefill::lora {

/// One matrix dequantized for a product: dst[r][c] = code_value(r, c) * row_scale[r] / div(r) as `out` (F16, BF16 or
/// F32), rows `ld_dst` elements apart.  `div` (device, may be null): div[0] for rows below `div_split`, div[1] from it
/// on (0 gives 0).
struct DqJob {
    const uint8_t* codes = nullptr;
    const uint8_t* blocks = nullptr;
    const float* row_scale = nullptr;
    void* dst = nullptr;
    const float* div = nullptr;
    int64_t ld_dst = 0;
    int32_t rows = 0, cols = 0, div_split = 0x7fffffff;
    Dtype dtype = Dtype::F8E4M3;
    Elem out = Elem::BF16;
};
void dequant(const DqJob* jobs, int n, cudaStream_t stream);
/// `n` values from FP32 to BF16 (to nearest, ties to even).
void f32_to_bf16(const float* in, uint16_t* out, int64_t n, cudaStream_t stream);

/// The routed products over `n_tiles` tiles (device) of one layer's experts, the factors `f` (device, one per expert; a
/// null `a` skips the expert) decoded from their codes as they are read; `rank` 16, 32 or 64.  Down: tmp[r][j] = (1 / div)
/// a_scale[j] sum_k X[x(r)][k] A[j][k], x(r) = src[r] with `src`, else r; X FP16 or FP32 rows `ldx` apart, k_in a
/// multiple of 32; div the expert's tails[e].z with `tails`.  tmp rows `rank` floats apart, by absolute row.  E4M3 and
/// NVFP4 factors over k_in a multiple of 64 on the tensor cores (X rounded to FP16), else FP32 tiles.
void expert_down(Dtype dt, const ExpertTile* tiles, int n_tiles, const ExpertFactors* f, const void* X, Elem xt, int64_t ldx,
                 const int32_t* src, int64_t k_in, int64_t rank, const float* tails, float* tmp, cudaStream_t stream,
                 const int32_t* n_dev = nullptr);
/// A tile table cut on the device (expert_cut_tiles): `n_tiles` is its capacity, `n_dev` (device) its count.
/// Expert e's rows [off[e], off[e + 1]) (device, n_expert + 1) as tiles of kTileRows in expert order (q 0), at most `cap`.
void expert_cut_tiles(const int32_t* off, int n_expert, ExpertTile* tiles, int32_t* n, int cap, cudaStream_t stream);
/// expert_up's product into BF16 rows Y, without group tails.
void expert_up16(Dtype dt, const ExpertTile* tiles, int n_tiles, const ExpertFactors* f, const float* tmp, int64_t rank,
                 int64_t out, uint16_t* Y, int64_t ldy, cudaStream_t stream, bool store, const int32_t* n_dev = nullptr);
/// Up: Y[r][o] += b_scale[o] / div(o) sum_j tmp[r][j] B[o][j] for o < out (`store`: = in place of +=), Y FP32 rows
/// `ldy` apart; div(o) the tile's group tail (`group_tail` + 4 q) x below column `split`, y from it on (0 gives 0;
/// null: 1).  With `tails_out`, each expert's group tail is kept there (4 floats per expert) for its down product.  The
/// down product's `tails` divide only tiles of q >= 0 (a CPU row's H carries no tail).
void expert_up(Dtype dt, const ExpertTile* tiles, int n_tiles, const ExpertFactors* f, const float* tmp, int64_t rank,
               int64_t out, int64_t split, const float* group_tail, float* tails_out, float* Y, int64_t ldy,
               cudaStream_t stream, bool store = false, const int32_t* n_dev = nullptr);
/// The SwiGLU of the tiles' rows with the gate/up delta: H[r][c] = g / (1 + exp(-g)) u s_down, g = GU[r][c] s_gate +
/// b_scale[c] B[c] . tmp[r], u = GU[r][ff + c] s_up + b_scale[ff + c] B[ff + c] . tmp[r] (s the tile's group tail, 1
/// without `group_tail`; an expert without factors gets the plain SwiGLU); GU rows 2 ff apart, H rows ff apart.  With
/// `tails_out`, each expert's group tail is kept there.
void expert_swiglu(Dtype dt, const ExpertTile* tiles, int n_tiles, const ExpertFactors* f, const float* tmp, int64_t rank,
                   int64_t ff, const float* group_tail, float* tails_out, const float* GU, float* H, cudaStream_t stream);
/// tails[4 experts[i] ..] = the 16 bytes at blobs[i] + tail_off, i < n (device blobs, host tables).
void expert_tails(const uint8_t* const* blobs, const int32_t* experts, int n, size_t tail_off, float* tails, cudaStream_t stream);

}  // namespace basalt::prefill::lora
