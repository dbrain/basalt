// src/models/mistral5/sparse_prompt.hpp - the routed experts of a short prompt chunk: a chunk of a few thousand rows sends
// most experts off the card only a few rows each, so copying every one of them in costs far more than their products.
// Here a layer's choices are read back first; of the RAM experts they name, the busiest are copied to the staging and
// run on the card, and the CPU pool computes the rest meanwhile, split so that both end together (by the rates the
// layers before measured). An expert no row chose costs nothing. The card's own and a second card's go as in a long chunk.
#pragma once

#include "models/mistral5/prompt.hpp"

#include "basalt/kernels/cpu/pool.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

class SparsePrompt {
public:
    static constexpr int kMaxRows = 8192;        // the widest chunk read this way
    static constexpr int kCpuPairs = 8192;       // the pairs of a layer the CPU takes at most

    explicit SparsePrompt(Mistral5Model& m) : m_(m) {}
    ~SparsePrompt();
    /// The staging slots a chunk of `rows` rows opens, of `most` experts a layer has off the card.
    static int slots(int rows, int most);
    /// Its device bytes beside the staging.
    uint64_t bytes(int rows) const;
    /// For chunks of up to `rows` rows: device buffers through `a`, its pinned ones kept from read to read.
    bool begin(int rows, std::vector<void*>& bufs, uint8_t* staging, int slots, cudaStream_t copy, std::string& err);
    void end();
    bool active() const { return active_; }

    /// Layer `l`'s pairs of `ids` (device, a second card's already -1) over the latent rows `lat` and their planes `xq_lat`:
    /// the card's products queued on `st`, the copies and the CPU's share started. finish(), once the block's mixer is
    /// queued, queues the copied experts' products and joins the CPU's rows into `out`; `eb` is free in between.
    void experts(int l, const float* lat, const void* xq_lat, const int32_t* ids, int rows, const ExpertBufs& eb,
                 const unsigned long long* up, const unsigned long long* dn, float* out, cudaStream_t st);
    void finish(cudaStream_t st);
    /// Where the pairs went since begin, for the log.
    std::string summary() const;

private:
    struct Busy {
        int e, n;
    };
    double cpu_cost(int n) const;
    void pump(bool wait);
    void copy_in(int c0);
    void copied_products(cudaStream_t st);

    Mistral5Model& m_;
    bool active_ = false;
    cudaStream_t copy_ = nullptr;
    uint8_t* staging_ = nullptr;
    int slots_ = 0, rows_ = 0;
    // device
    int32_t *ids_card_ = nullptr, *ids_stage_ = nullptr, *cpu_dst_ = nullptr;
    float* cpu_rows_ = nullptr;
    // pinned, for kMaxRows rows
    int32_t *h_ids_ = nullptr, *h_card_ = nullptr, *h_stage_ = nullptr, *h_dst_ = nullptr;
    float *h_lat_ = nullptr, *h_out_ = nullptr;
    std::vector<unsigned long long> up_h_, dn_h_;   // a layer's tables
    float* out_ = nullptr;
    const void* xq_lat_ = nullptr;
    const ExpertBufs* eb_ = nullptr;
    const unsigned long long *up_ = nullptr, *dn_ = nullptr;
    int n_copy_ = 0, n_rows_ = 0;
    uint8_t* acts_ = nullptr;
    size_t act_stride_ = 0;
    cudaEvent_t copied_ = nullptr, t0_ = nullptr, t1_ = nullptr;
    // a layer's
    std::vector<Busy> busy_;
    std::vector<int32_t> count_, slot_, job_of_;
    std::vector<uint8_t> quant_;
    std::vector<kernels::cpu::ExpertJobMulti> jobs_;
    int layer_ = -1, n_cpu_ = 0, next_job_ = 0;
    bool running_ = false;
    std::vector<void*> dst_;
    std::vector<const void*> src_;
    std::vector<size_t> len_;
    // the rates: ms an expert copied, and the scale of cpu_cost, from the layers before
    double bus_ms_ = 0.28, cpu_scale_ = 1.0, cpu_want_ = 0.0;
    int timed_ = 0;
    std::chrono::steady_clock::time_point cpu_t0_{};
    int64_t tot_card_ = 0, tot_stage_ = 0, tot_cpu_ = 0, tot_copied_ = 0, tot_cpu_experts_ = 0, tot_layers_ = 0;
    double tot_bus_ms_ = 0, tot_cpu_ms_ = 0;
};

}  // namespace basalt::models::mistral5
