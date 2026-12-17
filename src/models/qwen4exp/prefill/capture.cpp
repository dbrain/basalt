// src/models/qwen4exp/prefill/capture.cpp - a capture read's final hidden rows: the output hyper-connection's read of
// every row of the chunk, copied to the host for PrefillRequest::hidden or added to the Clef head's read on the device.
#include "basalt/kernels/fp8_gemm.hpp"
#include "run.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/models/qwen4exp/prefill/clef_head.hpp"
#include "basalt/prefill/i8_gemm.hpp"
#include <string>

namespace basalt::prefill {
using namespace detail;

// The block drafter's last-layer tap (layer.cpp) computes the same read over a chunk's last rows only.  R holds the
// chunk's final rows (the last half wrote them, no fused read follows the last layer); the region and the mixed rows
// are free.
bool Prefill::Run::Chunk::capture_hidden() {
    const core::WeightRef *hn = m.wt->find("output_hc_norm.weight"), *hd = m.wt->find("output_hc_down.weight"),
                          *hu = m.wt->find("output_hc_up.weight");
    if (hn == nullptr || hd == nullptr || hu == nullptr) {
        err = "prefill: the hidden-state capture needs output_hc_norm, output_hc_down and output_hc_up";
        return false;
    }
    const int64_t nt = T;
    uint16_t* rb = m.Rb;
    const bool f8 = hd->fp8_scales != nullptr;
    const bool bf = !f8 && hd->i8 == nullptr;
    if (bf && !output_hc_bf16_scratch(m.xn16, m.lo16, m.gated)) {
        err = "prefill: the hidden-state capture needs the BF16 hc scratch, which a pack with int8 or FP8 hc matrices and "
              "BF16 output_hc does not have";
        return false;
    }
    lora::read_timer().begin(lora::kHidden, m.cs);
    // output_hc has no inject matrix; m.mixed_bf is a valid device dummy for w_inj (m.inj is dead)
    if (f8)
        hc_read_f8(rb, nullptr, m.inj, (const float*) hn->data, m.mixed_bf, EPS, m.grs, (uint8_t*) m.gemm.i8_plane(),
                   i8::plane_scales(m.gemm.i8_plane(), nt, D), nt, m.cs);
    else if (bf)
        hc_read(rb, nullptr, m.inj, (const float*) hn->data, m.mixed_bf, EPS, m.grs, m.xn16, nullptr, nullptr, nt, m.cs);
    else
        hc_read(rb, nullptr, m.inj, (const float*) hn->data, m.mixed_bf, EPS, m.grs, nullptr, (int8_t*) m.gemm.i8_plane(),
                i8::plane_scales(m.gemm.i8_plane(), nt, D), nt, m.cs);
    if (f8) {
        basalt::kernels::Fp8A8Gemm fg;
        fg.x = (const uint8_t*) m.gemm.i8_plane();
        fg.x_scales = i8::plane_scales(m.gemm.i8_plane(), nt, D);
        fg.w = (const uint8_t*) hd->data;
        fg.w_scales = (const uint16_t*) hd->fp8_scales;
        fg.rows = (int) LR;
        fg.k = (int) D;
        fg.tokens = (int) nt;
        basalt::kernels::fp8_a8_gemm_f32(fg, m.lo, m.cs);
    } else if (bf) {
        if (!bf16_proj(m.gemm, hd, m.xn16, m.lo, nt, "output_hc_down.weight", err)) return false;
        gr_silu(m.lo, m.lo16, nt, m.cs);
    } else {
        const Gemm::I8Out o{hd->i8, hd->i8_scales, LR, m.lo, 0};
        m.gemm.i8_multi(nullptr, 2, nt, D, &o, 1);
    }
    float* mx = m.mixed;
    if (bf)
        up_mix(m.gemm, (const uint16_t*) hu->data, m.lo16, m.gated, (const uint16_t*) rb, m.grs, (const float*) hn->data, mx,
               m.mixed_bf, m.mixed_h, nt, m.cs);
    else if (f8)
        gr_up_mix_f8(m.lo, (uint8_t*) m.gemm.i8_plane(), i8::plane_scales(m.gemm.i8_plane(), nt, LR), (const uint8_t*) hu->data,
                     (const uint16_t*) hu->fp8_scales, rb, m.grs, (const float*) hn->data, mx, m.mixed_bf, m.mixed_h, nt, m.cs);
    else
        gr_up_mix_q(m.lo, (int8_t*) m.gemm.i8_plane(), i8::plane_scales(m.gemm.i8_plane(), nt, LR), (const int8_t*) hu->i8,
                    (const float*) hu->i8_scales, rb, m.grs, (const float*) hn->data, mx, m.mixed_bf, m.mixed_h, nt, m.cs);
    if (m.head != nullptr) {   // the head reduces the rows on the stream: m.mixed is free again after its kernels
        if (!m.head->add_rows(m.cs, mx, p0, nt, err)) return false;
        lora::read_timer().end(lora::kHidden, m.cs);
        return true;
    }
    // into page-locked memory on the stream: the chunk's end (Chunk::finish) appends the rows once the stream is idle
    const size_t floats = (size_t) (nt * N);
    if (m.hid_pinned_floats < floats) {
        if (m.hid_pinned != nullptr) cudaFreeHost(m.hid_pinned);
        m.hid_pinned = nullptr;
        m.hid_pinned_floats = 0;
        if (cudaHostAlloc((void**) &m.hid_pinned, floats * sizeof(float), cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            m.hid_pinned = nullptr;
            err = "prefill: the hidden-state capture: no page-locked memory for its rows";
            return false;
        }
        m.hid_pinned_floats = floats;
    }
    if (cudaMemcpyAsync(m.hid_pinned, mx, floats * sizeof(float), cudaMemcpyDeviceToHost, m.cs) != cudaSuccess) {
        err = std::string("prefill: the hidden-state capture: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    m.hid_pending = nt;
    lora::read_timer().end(lora::kHidden, m.cs);
    return true;
}

}  // namespace basalt::prefill
