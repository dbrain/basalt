// src/models/qwen4exp/serve/capture.cpp - a capture read (PrefillRequest::adapter / hidden): the prompt path in the adapter
// layout on slot 0, its timing line and /metrics facts, and its failure.
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/prefill/lora.hpp"
#include "session.hpp"

#include <chrono>
#include <cstdio>

namespace basalt::models::qwen4exp::serve {

// A capture read runs on one card, in the prompt path's loan from the expert cache: its layout (the adapter layout,
// prefill/layout.cpp) is laid out again for it, which a prompt path with buffers of its own (no loan) cannot do.
std::string Session::capture_refusal(bool adapter) const {
    if (e_.multi_gpu || !e_.stages.empty()) return "a capture read runs on one card (no layer split)";
    if (e_.peer.valid()) return "a capture read runs without a peer card";
    if (e_.pf_parts.size() != 1 || e_.pf_parts[0].first < 0)
        return "a capture read needs the prompt path's loan from the expert cache (its buffers are its own here)";
    if (adapter && !basalt::prefill::lora::adapter().loaded()) return "this engine was started without --adapter";
    if (std::string why = basalt::prefill::Prefill::adapter_read_refusal(); !why.empty()) return why;
    // the adapter layout's smallest chunk must fit the loan planned for the configured chunk (PromptRead::lend)
    const auto& p = e_.pf_parts[0];
    bool fits = false;
    {
        const basalt::prefill::Prefill::AdapterLayoutScope sized(true);
        fits = e_.part_slots(p, 256) <= p.cache->slots() - p.first;
    }
    if (!fits) return "the prompt path's loan holds no chunk of the adapter layout";
    return {};
}

// The loan lays the prompt path out again when its layout is of the other kind (PromptRead::lend), so captures in a row
// keep theirs and the next other read switches back.
void Engine::capture_begin(const basalt::model::PrefillRequest& r, CaptureMark& at) {
    basalt::prefill::Prefill::set_adapter_layout(true);
    sp.set_adapter_read(r.adapter, r.hidden);
    basalt::prefill::lora::read_timer().reset(true);
    capture_read_ = true;
    at.t0 = std::chrono::steady_clock::now();
    const basalt::prefill::PrefillStats& s = sp.stats();
    at.chunks = s.chunks;
    at.experts_streamed = s.experts_streamed;
    at.adapter_streamed = basalt::prefill::lora::adapter().streamed_bytes();
}

void Engine::capture_end() {
    sp.set_adapter_read(false, nullptr);
    basalt::prefill::Prefill::set_adapter_layout(false);
    basalt::prefill::lora::read_timer().reset(false);
    capture_read_ = false;
    after_capture_ = true;
}

// The GPU phases are CUDA events on the prompt stream summed over the read's layers and chunks (lora::read_timer; the
// stream is idle once the read returns): base is what is left of the layers' time after the adapter's work, the waits
// for a layer's staged factors and the hidden rows' capture.
void Engine::capture_report(int64_t tokens, const CaptureMark& at) {
    namespace L = basalt::prefill::lora;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - at.t0).count();
    const basalt::prefill::PrefillStats& s = sp.stats();
    const int64_t chunks = s.chunks - at.chunks;
    const uint64_t staged = L::adapter().streamed_bytes() - at.adapter_streamed;
    double ph[L::kPhaseCount] = {};
    const bool timed = L::read_timer().on() && L::read_timer().collect(ph);
    const double routed = ph[L::kXBegin] + ph[L::kXSwiglu] + ph[L::kXDown];
    const double dense = ph[L::kDequant] + ph[L::kDown] + ph[L::kUp];
    const double base = ph[L::kLayers] - dense - routed - ph[L::kCopyWait] - ph[L::kHidden];
    const L::Adapter& ad = L::adapter();
    ++capture_reads_;
    char gpu[400] = "GPU phases not timed";
    if (timed)
        std::snprintf(gpu, sizeof gpu, "GPU: layers %.1f ms = base %.1f + dense lora %.1f (dequant %.1f, down %.1f, up %.1f) + "
                      "routed lora %.1f (gate/up down %.1f, swiglu %.1f, down %.1f) + copy-wait %.1f + hidden %.1f",
                      ph[L::kLayers], base, dense, ph[L::kDequant], ph[L::kDown], ph[L::kUp], routed, ph[L::kXBegin],
                      ph[L::kXSwiglu], ph[L::kXDown], ph[L::kCopyWait], ph[L::kHidden]);
    basalt::log::info("basalt serve", "capture read: %lld tokens, %lld chunk%s, %.1f ms (layout switch %.1f ms); %s; "
                      "adapter %.0f MiB staged, %.0f MiB resident; experts streamed %lld",
                      (long long) tokens, (long long) chunks, chunks == 1 ? "" : "s", ms, relayout_ms_, gpu,
                      (double) staged / 1048576.0, (double) ad.resident_bytes() / 1048576.0,
                      (long long) (s.experts_streamed - at.experts_streamed));
    std::printf("INFO capture_reads=%lld capture_last_ms=%.1f adapter_last_staged_mib=%.1f adapter_heat_rows=%.0f\n",
                (long long) capture_reads_, ms, (double) staged / 1048576.0, ad.heat_rows());
}

// A refusal before the read's kernels (the loan, the adapter's staging) or a failure among them leaves the engine
// serving: the slot's state was nothing to keep.  Only a CUDA context that no longer runs work is the engine's end.
int Engine::capture_failed(int b, std::string& e) {
    const cudaError_t se = cudaDeviceSynchronize();
    if (se != cudaSuccess) {
        e += std::string("; the device after it: ") + cudaGetErrorString(se);
        return 1;
    }
    (void) cudaGetLastError();
    std::string ze;
    if (!zero_slot(b, ze)) {
        e += "; zeroing slot " + std::to_string(b) + " after it: " + ze;
        return 1;
    }
    basalt::log::warn("basalt serve", "a capture read failed (%s): refused, slot %d zeroed", e.c_str(), b);
    return 2;
}

}  // namespace basalt::models::qwen4exp::serve
