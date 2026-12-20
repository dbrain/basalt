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
#include <thread>

namespace basalt::models::mistral5 {
namespace cpu = kernels::cpu;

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
    const int n = (int) std::min<uint64_t>(budget / one / layers, (uint64_t) g.n_expert);
    if (n == 0) return;
    const auto t0 = std::chrono::steady_clock::now();
    // a partial set leaves out the hottest ranks, which the cards hold: up to half of what the cards hold a layer
    const int first = std::min(g.n_expert - n, (int) (tier.gpu_slots() / (int64_t) pack.experts.size() / 2));
    const uint64_t bytes = (uint64_t) n * layers * one;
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
            for (int j; (j = next.fetch_add(1)) < n * layers;) {
                const int l = j / n, e = tier.profile_expert(l, first + j % n);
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
    basalt::log::info("basalt mistral5", "experts by column for the CPU: %.1f GiB of RAM, %d of %d a layer%s, made in %.1f s",
                      (double) bytes / (double) (1u << 30), n, g.n_expert, failed ? " (some could not be read)" : "",
                      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}

}  // namespace basalt::models::mistral5
