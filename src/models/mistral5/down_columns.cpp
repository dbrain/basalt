// src/models/mistral5/down_columns.cpp - see down_columns.hpp.
#include "models/mistral5/down_columns.hpp"

#include "basalt/kernels/cpu/mxfp4_columns.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "models/mistral5/pack.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <iterator>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace basalt::models::mistral5 {
namespace cpu = kernels::cpu;

namespace {
// The CPU's expert work by routed layer (distinct experts a decode visit computes, over the mean), measured with
// BASALT_M5_CPU_STATS on the quick test and five agents (2026-12-21, live placement and kLayerSlotWeights): the early layers
// route widely and miss the cards far more often (layers 0-5 are 46% of the CPU's experts).
constexpr float kLayerColumnWeights[28] = {2.43f, 2.53f, 2.34f, 1.86f, 2.21f, 1.62f, 0.93f, 0.77f, 1.13f, 0.52f,
                                           0.57f, 0.53f, 0.71f, 0.58f, 0.80f, 0.26f, 0.81f, 0.47f, 1.03f, 0.92f,
                                           0.75f, 0.39f, 0.50f, 0.50f, 0.53f, 0.58f, 0.68f, 1.05f};

// `total` copies shared out by `weight`, no layer above its `cap`: what a capped layer cannot take goes to the others.
std::vector<int> share_out(const std::vector<double>& weight, const std::vector<int>& cap, int64_t total) {
    const size_t n = weight.size();
    std::vector<int> q(n, 0);
    std::vector<bool> fixed(n, false);
    for (bool again = true; again;) {
        again = false;
        int64_t left = total;
        double ws = 0;
        for (size_t i = 0; i < n; ++i) {
            if (fixed[i]) left -= q[i];
            else ws += weight[i];
        }
        if (left <= 0 || ws <= 0) break;
        for (size_t i = 0; i < n; ++i)
            if (!fixed[i] && (double) left * weight[i] / ws >= cap[i]) q[i] = cap[i], fixed[i] = true, again = true;
        if (again) continue;
        for (size_t i = 0; i < n; ++i)
            if (!fixed[i]) q[i] = (int) ((double) left * weight[i] / ws);
    }
    return q;
}
}  // namespace

int& down_columns_gib() {
    static int gib = -1;
    return gib;
}

DownColumns::~DownColumns() {
    if (mem_) platform::free_aligned(mem_);
}

void DownColumns::make(const Pack& pack, const core::ExpertTier& tier, int fd, int gib) {
    const Geometry& g = pack.geo;
    const int F = g.n_ff_exp, H = g.n_latent;
    if (gib == 0 || !cpu::mxfp4_columns_fits(H, F)) return;
    const size_t up = (size_t) F * (H / 32) * 17, row = (size_t) (F / 32) * 17, rows = row * H;
    const size_t one = cpu::mxfp4_columns_bytes(H, F);
    const uint64_t room = platform::ram_budget(nullptr, /*pinned=*/false);
    const uint64_t budget = std::min<uint64_t>(room, gib < 0 ? room / 2 : (uint64_t) gib << 30);
    const int layers = g.n_moe;   // the drafter's stay by row: the CPU runs few of them
    // The CPU's work spreads over a layer's experts about evenly whatever their rank (the cards' places follow recent use: a
    // second card's homes go to RAM as others take their slots), but very unevenly over the layers: the copies go to the
    // layers by kLayerColumnWeights, each up to all of its experts.
    std::vector<std::vector<int>> cand((size_t) layers);
    // in the profile's order from the first rank the cards seldom hold (up to half of what the cards hold a layer), the
    // hottest last: a layer with fewer copies than RAM experts leaves those out
    const int first = std::min(g.n_expert, (int) (tier.gpu_slots() / (int64_t) pack.experts.size() / 2));
    for (int l = 0; l < layers; ++l)
        for (int k = 0; k < g.n_expert; ++k) {
            const int e = tier.profile_expert(l, (first + k) % g.n_expert);
            if (e >= 0 && e < g.n_expert) cand[(size_t) l].push_back(e);
        }
    std::vector<double> weight((size_t) layers, 1.0);
    std::vector<int> cap((size_t) layers);
    int64_t all = 0;
    for (int l = 0; l < layers; ++l) {
        if (layers == (int) std::size(kLayerColumnWeights)) weight[(size_t) l] = kLayerColumnWeights[l];
        cap[(size_t) l] = (int) cand[(size_t) l].size();
        all += cap[(size_t) l];
    }
    const std::vector<int> quota = share_out(weight, cap, (int64_t) std::min<uint64_t>(budget / one, (uint64_t) all));
    std::vector<std::pair<int, int>> todo;   // (layer, expert)
    for (int l = 0; l < layers; ++l)
        for (int k = 0; k < quota[(size_t) l]; ++k) todo.emplace_back(l, cand[(size_t) l][(size_t) k]);
    const int n_todo = (int) todo.size();
    if (n_todo == 0) return;
    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t bytes = (uint64_t) n_todo * one;
    if (!(mem_ = (uint8_t*) platform::alloc_aligned(bytes, 2u << 20))) {
        basalt::log::warn("basalt mistral5", "no RAM for %.1f GiB of experts by column: the CPU reads whole rows", (double) bytes / (double) (1u << 30));
        return;
    }
    platform::advise_hugepages(mem_, bytes);   // single lines of it are read: one TLB entry a 2 MiB
    n_expert_ = (size_t) g.n_expert;
    at_.assign(n_expert_ * layers, nullptr);
    std::atomic<int> next{0}, failed{0};
    std::vector<std::thread> th;
    for (unsigned i = 0; i < std::max(1u, std::thread::hardware_concurrency()); ++i)
        th.emplace_back([&] {
            std::vector<uint8_t> buf;
            for (int j; (j = next.fetch_add(1)) < n_todo;) {
                const int l = todo[(size_t) j].first, e = todo[(size_t) j].second;
                const ExpertLayer& el = pack.experts[(size_t) l];
                const uint8_t* src = tier.host_blob(l, e);
                if (src) src += up;
                else {
                    buf.resize(rows);
                    if (!platform::pread_all(fd, buf.data(), rows, pack.experts_range.offset + el.offset + (uint64_t) e * el.blob_bytes + up)) {
                        failed.fetch_add(1);
                        continue;
                    }
                    src = buf.data();
                }
                uint8_t* dst = mem_ + (size_t) j * one;
                cpu::mxfp4_columns_build(src, row, H, F, dst);
                at_[(size_t) l * n_expert_ + e] = dst;
            }
        });
    for (std::thread& t : th) t.join();
    std::string per;
    for (int l = 0; l < layers; ++l) per += " " + std::to_string(quota[(size_t) l]);
    basalt::log::info("basalt mistral5", "experts by column for the CPU: %.1f GiB of RAM, %d of the %lld experts%s, made in %.1f s; "
                      "a layer:%s", (double) bytes / (double) (1u << 30), n_todo, (long long) all,
                      failed ? " (some could not be read)" : "", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                      per.c_str());
}

}  // namespace basalt::models::mistral5
