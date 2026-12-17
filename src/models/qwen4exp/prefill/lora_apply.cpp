// src/models/qwen4exp/prefill/lora_apply.cpp - where an adapter read's deltas go (prefill/lora.hpp): a projection's rows
// after its product (the projections that read one input stacked), and a layer's routed rows (gate/up in each MMQ
// group's SwiGLU or the FP4 gate/up product, down before the combine).
#include "experts.hpp"
#include "basalt/models/qwen4exp/prefill/lora.hpp"

#include <vector>

namespace basalt::prefill {
using namespace detail;

bool Prefill::Run::Chunk::lora_dense(int64_t layer, const void* X, lora::Elem xt, int64_t ldx,
                                     std::initializer_list<lora::DenseOut> outs) {
    return lora::adapter().dense(layer, X, xt, ldx, T, outs.begin(), (int) outs.size(), m.cs, err);
}

bool Prefill::Run::Chunk::Experts::Group::lora_begin() {
    // the GPU's experts in walk order (run j is order[j], its place in its MMQ group j % MMQ_GROUP), then the CPU's
    std::vector<lora::ExpertRun> runs;
    runs.reserve(order.size() + (size_t) n_cpu);
    for (size_t j = 0; j < order.size(); ++j) {
        const int32_t e = order[j];
        runs.push_back({e, m.off[(size_t) e], m.cnt[(size_t) e], (int32_t) (j % MMQ_GROUP)});
    }
    for (int32_t e = 0; e < m.g->n_expert && !on_cpu.empty(); ++e)
        if (on_cpu[(size_t) e]) runs.push_back({e, m.off[(size_t) e], m.cnt[(size_t) e], -1});
    if (!lora::adapter().experts_begin(l, runs.data(), (int) runs.size(), m.mixed_h, m.src_dev, m.GU, m.cs, err, fp4_l))
        return false;
    if (rows_cpu <= 0) return true;
    // the CPU rows' gate/up deltas (their GU rows) to the host on the CPU share's stream, which its thread waits for
    if (!m.cpu_s && cudaStreamCreateWithFlags(&m.cpu_s, cudaStreamNonBlocking) != cudaSuccess) {
        err = "prefill: cannot create the CPU experts' stream";
        return false;
    }
    const size_t want = (size_t) rows_cpu;
    if (m.cpu_lora_n < want) {
        cudaStreamSynchronize(m.cpu_s);
        if (m.cpu_gu) cudaFreeHost(m.cpu_gu);
        if (m.cpu_h) cudaFreeHost(m.cpu_h);
        m.cpu_gu = m.cpu_h = nullptr;
        m.cpu_lora_n = 0;
        const size_t cap = want * 2;   // headroom: few reallocations
        if (cudaHostAlloc((void**) &m.cpu_gu, cap * 2 * FF * sizeof(float), cudaHostAllocDefault) != cudaSuccess ||
            cudaHostAlloc((void**) &m.cpu_h, cap * FF * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
            err = "prefill: cannot allocate the CPU experts' adapter rows";
            return false;
        }
        m.cpu_lora_n = cap;
    }
    if (m.cpu_ev_gu_in == nullptr && cudaEventCreateWithFlags(&m.cpu_ev_gu_in, cudaEventDisableTiming) != cudaSuccess) {
        err = "prefill: cannot create the CPU experts' adapter event";
        return false;
    }
    const int64_t r0c = T * K - rows_cpu;
    cudaEventRecord(m.cpu_ev_gu_in, m.cs);
    cudaStreamWaitEvent(m.cpu_s, m.cpu_ev_gu_in, 0);
    cudaMemcpyAsync(m.cpu_gu, m.GU + (size_t) r0c * 2 * FF, want * 2 * FF * sizeof(float), cudaMemcpyDeviceToHost, m.cpu_s);
    return true;
}

bool Prefill::Run::Chunk::Experts::Group::lora_swiglu(size_t j0, size_t j) {
    // an NVFP4 expert's tail {s_gate, s_up, s_down, 0} is applied outside its rows: the SwiGLU scales the products by it,
    // and the adapter's delta joins them after
    const float* sc = lay.native && lay.fmt[(size_t) l].tail != 0 ? grp_scales(m.grp_d) : nullptr;
    return lora::adapter().experts_swiglu(l, (int) j0, (int) j + 1, sc, m.GU, m.H, m.cs, err);
}

}  // namespace basalt::prefill