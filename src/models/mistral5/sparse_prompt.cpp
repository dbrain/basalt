// src/models/mistral5/sparse_prompt.cpp - see sparse_prompt.hpp.
#include "models/mistral5/sparse_prompt.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/memcpy_batch.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/platform/memory.hpp"
#include "models/mistral5/experts.hpp"

#include <algorithm>
#include <cstdio>
#include <stdexcept>

namespace basalt::models::mistral5 {
namespace cpu = kernels::cpu;

namespace {
constexpr double kJobMs = 0.11, kRowMs = 0.014;   // an expert's blob read from RAM by the pool; a row's products
constexpr double kGain = 0.25;                    // how far one layer's timing moves a rate
void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("sparse prompt: ") + what + ": " + cudaGetErrorString(e));
}
double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}
}  // namespace

SparsePrompt::~SparsePrompt() {
    for (void* p : {(void*) h_ids_, (void*) h_lat_, (void*) h_out_})
        if (p) cudaFreeHost(p);
    if (acts_) platform::free_aligned(acts_);
    for (cudaEvent_t e : {copied_, t0_, t1_})
        if (e) cudaEventDestroy(e);
}

int SparsePrompt::slots(int rows, int most) { return std::min(most, 64 + rows / 32); }

uint64_t SparsePrompt::bytes(int rows) const {
    const Geometry& g = m_.geo();
    return 2ull * rows * g.n_used * 4 + (uint64_t) kCpuPairs * (4 + (uint64_t) g.n_latent * 4) + (8ull << 20);
}

bool SparsePrompt::begin(int rows, PromptBuffers& bufs, uint8_t* staging, int slots, cudaStream_t copy, std::string& err) {
    const Geometry& g = m_.geo();
    const size_t P = (size_t) kMaxRows * g.n_used;
    if (!h_ids_) {
        act_stride_ = (cpu::kNativeActBytes + 63) / 64 * 64;
        const bool ok = cudaHostAlloc((void**) &h_ids_, (3 * P + kCpuPairs) * 4, cudaHostAllocDefault) == cudaSuccess &&
                        cudaHostAlloc((void**) &h_lat_, (size_t) kMaxRows * g.n_latent * 4, cudaHostAllocDefault) == cudaSuccess &&
                        cudaHostAlloc((void**) &h_out_, (size_t) kCpuPairs * g.n_latent * 4, cudaHostAllocDefault) == cudaSuccess &&
                        (acts_ = (uint8_t*) platform::alloc_aligned((size_t) kMaxRows * act_stride_, 64)) != nullptr &&
                        cudaEventCreateWithFlags(&copied_, cudaEventDisableTiming) == cudaSuccess &&
                        cudaEventCreate(&t0_) == cudaSuccess && cudaEventCreate(&t1_) == cudaSuccess;
        if (!ok) {
            cudaGetLastError();
            err = "cannot pin the short prompt path's buffers";
            return false;
        }
        h_card_ = h_ids_ + P, h_stage_ = h_card_ + P, h_dst_ = h_stage_ + P;    }
    bool ok = true;
    const auto a = [&](size_t b) { return bufs.take(b, ok); };
    ids_card_ = (int32_t*) a((size_t) rows * g.n_used * 4);
    ids_stage_ = (int32_t*) a((size_t) rows * g.n_used * 4);
    cpu_dst_ = (int32_t*) a((size_t) kCpuPairs * 4);
    cpu_rows_ = (float*) a((size_t) kCpuPairs * g.n_latent * 4);
    if (!ok) {
        cudaGetLastError();
        err = "no room for the short prompt path";
        return false;
    }
    staging_ = staging, slots_ = slots, rows_ = rows, copy_ = copy;
    count_.assign((size_t) g.n_expert, 0), slot_.assign((size_t) g.n_expert, -1), job_of_.assign((size_t) g.n_expert, -1);
    up_h_.assign((size_t) g.n_expert, 0), dn_h_.assign((size_t) g.n_expert, 0);
    quant_.assign((size_t) rows, 0);
    tot_card_ = tot_stage_ = tot_cpu_ = tot_copied_ = tot_cpu_experts_ = tot_layers_ = 0;
    tot_bus_ms_ = tot_cpu_ms_ = 0;
    timed_ = 0;
    layer_ = -1;
    active_ = true;
    return true;
}

double SparsePrompt::cpu_cost(int n) const { return cpu_scale_ * ((n + cpu::MAXT - 1) / cpu::MAXT * kJobMs + n * kRowMs); }

void SparsePrompt::experts(int l, const float* lat, const void* xq_lat, const int32_t* ids, int rows, const ExpertBufs& eb,
                           const unsigned long long* up, const unsigned long long* dn, float* out, cudaStream_t st) {
    const Geometry& g = m_.geo();
    core::ExpertTier* tier = m_.tier();
    const int NE = g.n_expert, k = g.n_used, LT = g.n_latent, n = rows * k;
    kernels::NativeExpertLayout L = kernels::native_expert_layout(39, 39, LT, g.n_ff_exp);
    kernels::native_expert_gateless(L, g.clamp);
    out_ = out;
    ck(cudaMemcpyAsync(h_ids_, ids, (size_t) n * 4, cudaMemcpyDeviceToHost, st), "the choices");
    ck(cudaMemcpyAsync(h_lat_, lat, (size_t) rows * LT * 4, cudaMemcpyDeviceToHost, st), "the latent rows");
    ck(cudaStreamSynchronize(st), "the choices");
    if (timed_ > 0) {   // the layer before's copies have landed: what one cost
        float ms = 0.f;
        if (cudaEventElapsedTime(&ms, t0_, t1_) == cudaSuccess && ms > 0.f) {
            bus_ms_ += kGain * (ms / timed_ - bus_ms_);
            tot_bus_ms_ += ms;
        } else {
            cudaGetLastError();
        }
        timed_ = 0;
    }
    layer_ = l;
    std::fill(count_.begin(), count_.end(), 0);
    for (int p = 0; p < n; ++p)
        if (h_ids_[p] >= 0) ++count_[(size_t) h_ids_[p]];
    busy_.clear();
    constexpr int kCard = -2, kCpu = -1;
    for (int e = 0; e < NE; ++e) {
        slot_[(size_t) e] = kCard;
        const uint8_t* dev = tier->locate(l, e).dev;
        up_h_[(size_t) e] = (unsigned long long) (uintptr_t) dev;
        dn_h_[(size_t) e] = dev ? up_h_[(size_t) e] + L.down_off : 0;
        if (count_[(size_t) e] == 0 || dev) continue;
        if (!tier->host_blob(l, e))
            throw std::runtime_error("sparse prompt: expert " + std::to_string(e) + " of layer " + std::to_string(l) + " has no place to read from");
        slot_[(size_t) e] = kCpu;
        busy_.push_back({e, count_[(size_t) e]});
    }
    std::stable_sort(busy_.begin(), busy_.end(), [](const Busy& a, const Busy& b) { return a.n > b.n; });
    // the split: copies from the busiest down until they take as long as the pool's share behind them
    double cpu_ms = 0.0;
    int cpu_pairs = 0;
    for (const Busy& b : busy_) cpu_ms += cpu_cost(b.n), cpu_pairs += b.n;
    int nc = 0;
    while (nc < (int) busy_.size() && (cpu_pairs > kCpuPairs || (nc + 1) * bus_ms_ <= cpu_ms)) {
        cpu_ms -= cpu_cost(busy_[(size_t) nc].n), cpu_pairs -= busy_[(size_t) nc].n;
        ++nc;
    }
    for (int i = 0; i < nc; ++i) slot_[(size_t) busy_[(size_t) i].e] = i;

    // the pairs: the card's, then the pool's rows
    int n_card = 0;
    n_cpu_ = 0, next_job_ = 0;
    jobs_.clear();
    std::fill(job_of_.begin(), job_of_.end(), -1);
    std::fill(quant_.begin(), quant_.end(), 0);
    for (int p = 0; p < n; ++p) {
        const int e = h_ids_[p];
        h_card_[p] = -1;
        if (e < 0) continue;
        const int s = slot_[(size_t) e];
        if (s == kCard) {
            h_card_[p] = e;
            ++n_card;
        } else if (s == kCpu) {
            int& j = job_of_[(size_t) e];
            if (j < 0 || jobs_[(size_t) j].nt == cpu::MAXT) {
                j = (int) jobs_.size();
                jobs_.emplace_back();
                jobs_.back().blob = tier->host_blob(l, e);
            }
            const int r = p / k;
            cpu::ExpertJobMulti& job = jobs_[(size_t) j];
            job.nact[job.nt] = acts_ + (size_t) r * act_stride_;
            job.out[job.nt++] = h_out_ + (size_t) n_cpu_ * LT;
            h_dst_[n_cpu_++] = p;
            quant_[(size_t) r] = 1;
        }
    }
    if (n_card > 0) {
        ck(cudaMemcpyAsync(ids_card_, h_card_, (size_t) n * 4, cudaMemcpyHostToDevice, st), "the card's pairs");
        expert_products(g, eb, up, dn, xq_lat, rows, ids_card_, rows, n_card, out, st, tier->sparse_down(), tier->fmt(l).down_sectors);
    }

    // the first staging's worth of copies starts now; their products run in finish(), behind the mixer, which needs no copy
    n_copy_ = nc, n_rows_ = rows, xq_lat_ = xq_lat, eb_ = &eb, up_ = up, dn_ = dn;
    if (nc > 0) {
        ck(cudaEventRecord(t0_, copy_), "timing");
        copy_in(0);
        ck(cudaEventRecord(t1_, copy_), "timing");
        timed_ = std::min(nc, slots_);
    }
    tot_card_ += n_card, tot_cpu_ += n_cpu_, tot_copied_ += nc, tot_cpu_experts_ += (int64_t) busy_.size() - nc, ++tot_layers_;

    if (jobs_.empty()) return;
    cpu_t0_ = std::chrono::steady_clock::now();
    cpu_want_ = cpu_ms;
    const cpu::NativeFmt& f = tier->fmt(l);
    for (int r = 0; r < rows; ++r)
        if (quant_[(size_t) r]) cpu::native_quant_act(f, h_lat_ + (size_t) r * LT, acts_ + (size_t) r * act_stride_);
    pump(false);
}

// Experts [c0, c0 + slots_) of the layer's copied ones into the staging.
void SparsePrompt::copy_in(int c0) {
    core::ExpertTier* tier = m_.tier();
    const uint64_t slot = m_.stage_slot(), bytes = m_.pack().experts[(size_t) layer_].blob_bytes;
    bool pinned = true;
    dst_.clear(), src_.clear(), len_.clear();
    for (int i = c0; i < std::min(n_copy_, c0 + slots_); ++i) {
        const int e = busy_[(size_t) i].e;
        dst_.push_back(staging_ + (size_t) (i - c0) * slot);
        src_.push_back(tier->host_blob(layer_, e));
        len_.push_back(bytes);
        pinned = pinned && tier->pinned_blob(layer_, e) != nullptr;
    }
    if (!pinned || !core::memcpy_batch_async(dst_, src_, len_, copy_))
        for (size_t i = 0; i < dst_.size(); ++i) ck(cudaMemcpyAsync(dst_[i], src_[i], len_[i], cudaMemcpyHostToDevice, copy_), "an expert");
    ck(cudaEventRecord(copied_, copy_), "the copies");
}

// The copied experts' products, a staging's worth at a time.
void SparsePrompt::copied_products(cudaStream_t st) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert, n = n_rows_ * g.n_used;
    kernels::NativeExpertLayout L = kernels::native_expert_layout(39, 39, g.n_latent, g.n_ff_exp);
    kernels::native_expert_gateless(L, g.clamp);
    for (int c0 = 0; c0 < n_copy_; c0 += slots_) {
        const int c1 = std::min(n_copy_, c0 + slots_);
        if (c0 > 0) {   // the round before's slots and pair list are read no more
            ck(cudaStreamSynchronize(st), "the staging");
            copy_in(c0);
        }
        for (int i = c0; i < c1; ++i) {
            const int e = busy_[(size_t) i].e;
            up_h_[(size_t) e] = (unsigned long long) (uintptr_t) (staging_ + (size_t) (i - c0) * m_.stage_slot());
            dn_h_[(size_t) e] = up_h_[(size_t) e] + L.down_off;
        }
        int pairs = 0;
        for (int p = 0; p < n; ++p) {
            const int e = h_ids_[p], s = e >= 0 ? slot_[(size_t) e] : -1;
            h_stage_[p] = s >= c0 && s < c1 ? e : -1;
            pairs += h_stage_[p] >= 0;
        }
        // pageable memory: taken before the calls return
        ck(cudaMemcpyAsync((void*) up_, up_h_.data(), (size_t) NE * 8, cudaMemcpyHostToDevice, st), "the table");
        ck(cudaMemcpyAsync((void*) dn_, dn_h_.data(), (size_t) NE * 8, cudaMemcpyHostToDevice, st), "the table");
        ck(cudaMemcpyAsync(ids_stage_, h_stage_, (size_t) n * 4, cudaMemcpyHostToDevice, st), "the copied pairs");
        ck(cudaStreamWaitEvent(st, copied_, 0), "the copies");
        expert_products(g, *eb_, up_, dn_, xq_lat_, n_rows_, ids_stage_, n_rows_, pairs, out_, st, m_.tier()->sparse_down(),
                        m_.tier()->fmt(layer_).down_sectors);
        tot_stage_ += pairs;
    }
    n_copy_ = 0;
}

// The pool's batches, kMaxSplitMulti jobs each: one left running, or all of them joined.
void SparsePrompt::pump(bool wait) {
    cpu::ExpertPool* pool = m_.tier()->pool();
    const cpu::NativeFmt& f = m_.tier()->fmt(layer_);
    for (;;) {
        if (running_) {
            pool->finish_split_multi_native();
            running_ = false;
        }
        const int nj = std::min(cpu::ExpertPool::kMaxSplitMulti, (int) jobs_.size() - next_job_);
        if (nj <= 0) return;
        running_ = pool->start_split_multi_native(f, jobs_.data() + next_job_, nj);
        next_job_ += nj;
        if (!wait) return;
    }
}

void SparsePrompt::end() {
    if (running_) m_.tier()->pool()->finish_split_multi_native();   // an error between the two halves
    running_ = false, active_ = false;
    jobs_.clear();
}

void SparsePrompt::finish(cudaStream_t st) {
    if (layer_ < 0) return;
    copied_products(st);
    if (jobs_.empty()) return;
    const Geometry& g = m_.geo();
    pump(true);
    const double ms = ms_since(cpu_t0_);
    tot_cpu_ms_ += ms;
    if (cpu_want_ > 0.0) cpu_scale_ = std::clamp(cpu_scale_ * (1.0 + kGain * (ms / cpu_want_ - 1.0)), 0.2, 20.0);
    ck(cudaMemcpyAsync(cpu_rows_, h_out_, (size_t) n_cpu_ * g.n_latent * 4, cudaMemcpyHostToDevice, st), "the pool's rows");
    ck(cudaMemcpyAsync(cpu_dst_, h_dst_, (size_t) n_cpu_ * 4, cudaMemcpyHostToDevice, st), "the pool's rows");
    scatter_rows(cpu_rows_, cpu_dst_, n_cpu_, g.n_latent, out_, st);
    jobs_.clear();
    // the next layer's host buffers are these: it synchronizes the stream before it writes them
}

std::string SparsePrompt::summary() const {
    const double L = std::max<int64_t>(1, tot_layers_);
    char b[320];
    std::snprintf(b, sizeof b, "%lld layers of sparse experts: pairs a layer %.0f card, %.0f copied, %.0f pool; experts %.1f copied "
                  "(%.2f ms), %.1f pool (%.2f ms); %.3f ms a copy, pool scale %.2f", (long long) tot_layers_, tot_card_ / L, tot_stage_ / L,
                  tot_cpu_ / L, tot_copied_ / L, tot_bus_ms_ / L, tot_cpu_experts_ / L, tot_cpu_ms_ / L, bus_ms_, cpu_scale_);
    return b;
}

}  // namespace basalt::models::mistral5
