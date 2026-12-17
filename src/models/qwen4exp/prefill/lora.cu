// src/models/qwen4exp/prefill/lora.cu - the adapter's dense kernels (lora_kernels.hpp): the factors dequantized for
// cuBLAS, and the rank rows' cast to BF16.
#include "basalt/models/qwen4exp/prefill/lora_kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>

namespace basalt::prefill::lora {

namespace {
constexpr int kDqBatch = 32;   // jobs per launch: the batch travels in the kernel's parameters (32 x 72 bytes)
struct DqBatch {
    int n;
    DqJob j[kDqBatch];
};

__global__ void __launch_bounds__(256) dequant_kernel(const DqBatch b) {
    const DqJob& j = b.j[blockIdx.y];
    const int64_t total = (int64_t) j.rows * j.cols;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (int64_t) gridDim.x * blockDim.x) {
        const int64_t r = i / j.cols, c = i - r * j.cols;
        float v = code_value(j.dtype, j.codes, j.blocks, r, c, j.cols) * j.row_scale[r];
        if (j.div != nullptr) {
            const float d = j.div[r < (int64_t) j.div_split ? 0 : 1];
            v = d != 0.0f ? v / d : 0.0f;
        }
        const int64_t at = r * j.ld_dst + c;
        if (j.out == Elem::F32) ((float*) j.dst)[at] = v;
        else if (j.out == Elem::BF16) ((__nv_bfloat16*) j.dst)[at] = __float2bfloat16_rn(v);
        else ((__half*) j.dst)[at] = __float2half_rn(v);
    }
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        out[i] = __float2bfloat16_rn(in[i]);
}

unsigned blocks_for(int64_t n) { return (unsigned) std::max<int64_t>(1, std::min<int64_t>((n + 255) / 256, 4096)); }
}  // namespace

void dequant(const DqJob* jobs, int n, cudaStream_t stream) {
    for (int at = 0; at < n; at += kDqBatch) {
        DqBatch b;
        b.n = std::min(kDqBatch, n - at);
        int64_t most = 0;
        for (int i = 0; i < b.n; ++i) {
            b.j[i] = jobs[at + i];
            most = std::max<int64_t>(most, (int64_t) b.j[i].rows * b.j[i].cols);
        }
        if (most <= 0) continue;
        dequant_kernel<<<dim3(blocks_for(most), (unsigned) b.n), 256, 0, stream>>>(b);
    }
}

void f32_to_bf16(const float* in, uint16_t* out, int64_t n, cudaStream_t stream) {
    if (n > 0) f32_to_bf16_kernel<<<blocks_for(n), 256, 0, stream>>>(in, (__nv_bfloat16*) out, n);
}

}  // namespace basalt::prefill::lora