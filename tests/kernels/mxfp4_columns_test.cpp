// tests/kernels/mxfp4_columns_test.cpp - an MXFP4 down matrix stored by column (mxfp4_columns.hpp) against its rows, bit for
// bit, over random weights (every scale byte that decodes finite, the denormal ones too) and activations of every density.
// --bench [threads]: both from RAM, an expert never read twice in a row.
#include "basalt/kernels/cpu/mxfp4_avx2.hpp"
#include "basalt/kernels/cpu/mxfp4_avx512.hpp"   // the tier's permute
#include "basalt/kernels/cpu/mxfp4_columns.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

namespace cpu = basalt::kernels::cpu;

namespace {

constexpr int kRowsN = 768, kColsN = 4096;
constexpr size_t kRowBytes = kColsN / 32 * 17;

std::vector<uint8_t> activation(std::mt19937& rng, double density) {
    std::vector<uint8_t> a((size_t) kColsN / 32 * 34);
    std::uniform_real_distribution<double> u(0, 1);
    for (int b = 0; b < kColsN / 32; ++b) {
        const uint16_t d = (uint16_t) (0x2000 + rng() % 0x1800);   // a positive half
        std::memcpy(a.data() + (size_t) b * 34, &d, 2);
        const bool empty = u(rng) < 0.05;
        for (int i = 0; i < 32; ++i) a[(size_t) b * 34 + 2 + (size_t) i] = !empty && u(rng) < density ? (uint8_t) (1 + rng() % 127) : 0;
    }
    return a;
}

int parity() {
    std::mt19937 rng(7);
    std::vector<uint8_t> w(kRowBytes * kRowsN);
    for (size_t i = 0; i < w.size(); ++i) w[i] = (uint8_t) rng();
    for (size_t i = 0; i < w.size(); i += 17) w[i] = i % 5 == 0 ? (uint8_t) (rng() % 4) : (uint8_t) (100 + rng() % 40);
    const size_t bytes = cpu::mxfp4_columns_bytes(kRowsN, kColsN);
    uint8_t* c = (uint8_t*) std::aligned_alloc(64, bytes);
    cpu::mxfp4_columns_build(w.data(), kRowBytes, kRowsN, kColsN, c);
    std::vector<uint8_t> tier = w;
    cpu::mxfp4_permute_down_colmajor(tier.data(), kRowsN, kColsN);
    int bad = 0;
    constexpr int kWide = 8;   // the tier's kernel takes any number of tokens
    for (const double density : {0.0, 0.02, 0.16, 0.5, 1.0})
        for (int nt = 1; nt <= kWide; ++nt) {
            std::vector<std::vector<uint8_t>> a;
            std::vector<std::vector<float>> x((size_t) nt, std::vector<float>(kRowsN, 1.f)), y = x;
            const void* ap[kWide];
            float *xp[kWide], *yp[kWide];
            for (int t = 0; t < nt; ++t) a.push_back(activation(rng, density));
            for (int t = 0; t < nt; ++t) ap[t] = a[(size_t) t].data(), xp[t] = x[(size_t) t].data(), yp[t] = y[(size_t) t].data();
            cpu::mxfp4_256_down_rows(w.data(), kRowBytes, kColsN, ap, nt, xp, 0, kRowsN);
            for (int r = 0; r < kRowsN; r += cpu::kMxColBand)
                cpu::mxfp4_columns_tier_down(tier.data(), kRowsN, kColsN, ap, nt, yp, r, r + cpu::kMxColBand);
            for (int t = 0; t < nt; ++t)
                if (std::memcmp(xp[t], yp[t], kRowsN * 4) != 0) {
                    ++bad;
                    std::printf("tier blob, density %.2f, %d tokens, token %d: MISMATCH (%g, %g)\n", density, nt, t, xp[t][0], yp[t][0]);
                }
        }
    for (const double density : {0.0, 0.02, 0.16, 0.5, 1.0})
        for (int nt = 1; nt <= cpu::kMxColMaxT; ++nt) {
            std::vector<std::vector<uint8_t>> a;
            std::vector<std::vector<float>> x((size_t) nt, std::vector<float>(kRowsN, 1.f)), y = x;
            const void* ap[cpu::kMxColMaxT];
            float *xp[cpu::kMxColMaxT], *yp[cpu::kMxColMaxT];
            for (int t = 0; t < nt; ++t) a.push_back(activation(rng, density));
            for (int t = 0; t < nt; ++t) ap[t] = a[(size_t) t].data(), xp[t] = x[(size_t) t].data(), yp[t] = y[(size_t) t].data();
            cpu::mxfp4_256_down_rows(w.data(), kRowBytes, kColsN, ap, nt, xp, 0, kRowsN);
            cpu::mxfp4_columns_down(c, kColsN, ap, nt, yp, 0, cpu::kMxColBand);   // in two calls, as the pool's parts
            cpu::mxfp4_columns_down(c, kColsN, ap, nt, yp, cpu::kMxColBand, kRowsN);
            for (int t = 0; t < nt; ++t) {
                const bool same = std::memcmp(xp[t], yp[t], kRowsN * 4) == 0;
                bad += !same;
                if (!same) std::printf("density %.2f, %d tokens, token %d: MISMATCH (%g, %g)\n", density, nt, t, xp[t][0], yp[t][0]);
            }
        }
    std::free(c);
    std::printf("mxfp4 columns: %s\n", bad ? "FAILED" : "bitwise the rows");
    return bad != 0;
}

void bench(int threads) {
    constexpr int kWide = 8;
    constexpr int kExperts = 600;   // 1 GB a side: nothing stays cached
    std::mt19937 rng(3);
    const size_t rb = kRowBytes * kRowsN, cb = cpu::mxfp4_columns_bytes(kRowsN, kColsN);
    uint8_t* w = (uint8_t*) std::aligned_alloc(4096, (rb * kExperts + 4095) / 4096 * 4096);
    uint8_t* c = (uint8_t*) std::aligned_alloc(4096, (cb * kExperts + 4095) / 4096 * 4096);
    for (size_t i = 0; i < rb; ++i) w[i] = i % 17 ? (uint8_t) rng() : (uint8_t) 120;
    for (int e = 1; e < kExperts; ++e) std::memcpy(w + rb * e, w, rb);
    const auto b0 = std::chrono::steady_clock::now();
    for (int e = 0; e < kExperts; ++e) cpu::mxfp4_columns_build(w + rb * e, kRowBytes, kRowsN, kColsN, c + cb * e);
    std::printf("build: %.3f ms an expert, one thread\n", std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - b0).count() / kExperts);
    uint8_t* m = (uint8_t*) std::aligned_alloc(4096, (rb * kExperts + 4095) / 4096 * 4096);
    std::memcpy(m, w, rb);
    cpu::mxfp4_permute_down_colmajor(m, kRowsN, kColsN);
    for (int e = 1; e < kExperts; ++e) std::memcpy(m + rb * e, m, rb);
    for (int nt = 1; nt <= kWide; ++nt) {
        std::vector<std::vector<uint8_t>> a;
        const void* ap[kWide];
        for (int t = 0; t < nt; ++t) a.push_back(activation(rng, 0.16));
        for (int t = 0; t < nt; ++t) ap[t] = a[(size_t) t].data();
        for (int side = 0; side < 3; ++side) {
            if (side == 1 && nt > cpu::kMxColMaxT) continue;
            std::atomic<int> next{0};
            const auto t0 = std::chrono::steady_clock::now();
            std::vector<std::thread> th;
            for (int i = 0; i < threads; ++i)
                th.emplace_back([&] {
                    std::vector<float> o((size_t) kRowsN * kWide);
                    float* op[kWide];
                    for (int t = 0; t < kWide; ++t) op[t] = o.data() + (size_t) t * kRowsN;
                    for (int j; (j = next.fetch_add(1)) < kExperts * 6;) {
                        const int e = j / 6, r0 = j % 6 * cpu::kMxColBand, r1 = r0 + cpu::kMxColBand;
                        if (side == 2) cpu::mxfp4_columns_tier_down(m + rb * e, kRowsN, kColsN, ap, nt, op, r0, r1);
                        else if (side) cpu::mxfp4_columns_down(c + cb * e, kColsN, ap, nt, op, r0, r1);
                        else cpu::mxfp4_256_down_rows(w + rb * e, kRowBytes, kColsN, ap, nt, op, r0, r1);
                    }
                });
            for (auto& t : th) t.join();
            std::printf("%d tokens, %s: %.1f us an expert's down half\n", nt, side == 2 ? "tier   " : side ? "columns" : "rows   ",
                        std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kExperts);
        }
    }
    std::free(w);
    std::free(c);
    std::free(m);
}

}  // namespace

int main(int argc, char** argv) {
    if (!cpu::mxfp4_columns_fits(kRowsN, kColsN)) {
        std::printf("mxfp4 columns: not on this CPU\n");
        return 0;
    }
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        bench(argc > 2 ? std::atoi(argv[2]) : 6);
        return 0;
    }
    return parity();
}
