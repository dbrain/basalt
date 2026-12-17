// tests/models/qwen4exp/prefill/prefill_hc8_mix_test.cpp - the prompt path's hc half on the matrices' hc8 copies
// (int8, one FP16 scale per 32 values of a row): hc_read_q8, Gemm::hc8_q8 and gr_up_mix_hc8 at the 2048-wide shape
// against the path they replace (hc_read's BF16 image, the copies dequantized to BF16 for cuBLAS, gr_up_mix) and a
// double-precision reference on the copies' exact values (GPU, synthetic rows, no model):
//
//   1. the row scales and injection logits bitwise those of hc_read; the q8 image of the normed rows q8::quantize's
//      rounding of a CPU recomputation of them (scales exact, codes within one step);
//   2. the down product against the double product of the kernel's own q8 image (fp32 rounding only), and both paths'
//      down and mix outputs against the double reference from the FP32 normed rows: the int8 path within a bound
//      justified by its rounding (an int8 step per 32 values, against BF16's 8 bits) and not far from the BF16 path's;
//   3. a token's outputs do not depend on the chunk width or on its place in it (bitwise);
//   4. unless --no-bench: us per half for both paths.
//
//     build/prefill_hc8_mix_test [--no-bench] [--down FILE --up FILE]   (raw BF16 [256][8192] and [8192][256] matrices,
//                                                                        e.g. a pack's blk.N.hc_attn_down / _up)
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include "basalt/prefill/i8_gemm.hpp"
#include "basalt/prefill/q8_gemm.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace P = basalt::prefill;
namespace K = basalt::kernels;

namespace {

constexpr int N = 2048, HC = 4, D = N * HC, LR = 256;
constexpr float EPS = 1e-6f;
int g_fail = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) { std::printf("FAIL: %s\n", what.c_str()); ++g_fail; }
}
uint16_t bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
float f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
float f16f(uint16_t h) { return __half2float(__ushort_as_half(h)); }
template <class T> T* dev(const std::vector<T>& h) {
    T* p = nullptr;
    cudaMalloc((void**) &p, h.size() * sizeof(T));
    cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return p;
}
template <class T> T* dev(size_t n) {
    T* p = nullptr;
    cudaMalloc((void**) &p, n * sizeof(T));
    cudaMemset(p, 0, n * sizeof(T));
    return p;
}
template <class T> std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}
bool load(const std::string& path, std::vector<uint16_t>& out, size_t n) {
    std::ifstream f(path, std::ios::binary);
    out.resize(n);
    return (bool) f.read((char*) out.data(), (std::streamsize) (n * 2));
}
double silu(double x) { return x / (1.0 + std::exp(-x)); }
double sigm(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// max abs and rms error against a reference, and the reference's rms
struct Err {
    double mx = 0, se = 0, sr = 0;
    size_t n = 0;
    void add(double got, double ref) {
        const double e = got - ref;
        mx = std::max(mx, std::fabs(e));
        se += e * e;
        sr += ref * ref;
        ++n;
    }
    double rms() const { return std::sqrt(se / std::max<size_t>(n, 1)); }
    double rel() const { return std::sqrt(se / std::max(sr, 1e-300)); }
};

struct Bufs {
    uint16_t *R, *wi, *xn16, *lo16, *m16, *mh;
    float *wn, *inj, *rs, *lo, *mixed, *inj2, *rs2, *lo2, *mixed2, *gated;
    void* plane;
    size_t plane_bytes;
};

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    bool bench = true;
    std::string down_path, up_path;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--no-bench") bench = false;
        else if (a == "--down" && i + 1 < argc) down_path = argv[++i];
        else if (a == "--up" && i + 1 < argc) up_path = argv[++i];
    }
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) { std::printf("no CUDA device: skipped\n"); return 77; }
    basalt::models::qwen4exp::active_shape_index_ref() = basalt::models::qwen4exp::kA3bShape;
    const int64_t T = 2048;
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.f, 1.f);

    // the matrices: a pack's, or random rows with a spread of row and block magnitudes
    std::vector<uint16_t> wd_h, wu_h;
    if (!down_path.empty() || !up_path.empty()) {
        if (!load(down_path, wd_h, (size_t) LR * D) || !load(up_path, wu_h, (size_t) D * LR)) {
            std::printf("FAIL: cannot read --down / --up\n");
            return 1;
        }
        std::printf("matrices: %s, %s\n", down_path.c_str(), up_path.c_str());
    } else {
        wd_h.resize((size_t) LR * D);
        wu_h.resize((size_t) D * LR);
        for (size_t r = 0; r < (size_t) LR; ++r) {
            const float rsc = 0.01f * std::exp(0.5f * nd(rng));
            for (size_t k = 0; k < (size_t) D; ++k) wd_h[r * D + k] = bf16(rsc * nd(rng) * ((k % 97) == 0 ? 8.0f : 1.0f));
        }
        for (size_t r = 0; r < (size_t) D; ++r) {
            const float rsc = 0.05f * std::exp(0.5f * nd(rng));
            for (size_t k = 0; k < (size_t) LR; ++k) wu_h[r * LR + k] = bf16(rsc * nd(rng));
        }
    }
    uint16_t* wd_d = dev(wd_h);
    uint16_t* wu_d = dev(wu_h);
    const void* kd = K::hc8_adopt(wd_d, LR, D);
    const void* ku = K::hc8_adopt(wu_d, D, LR);
    cudaDeviceSynchronize();
    cudaFree(wd_d);
    cudaFree(wu_d);
    K::Hc8View vd, vu;
    if (kd == nullptr || ku == nullptr || !K::hc8_view(kd, vd) || !K::hc8_view(ku, vu)) {
        std::printf("FAIL: hc8_adopt\n");
        return 1;
    }
    // the copies' exact values, q * s
    auto exact = [](const K::Hc8View& v) {
        const std::vector<int8_t> q = host(v.q, (size_t) v.rows * v.cols);
        const std::vector<uint16_t> s = host(v.s, (size_t) v.rows * v.srow);
        std::vector<double> w((size_t) v.rows * v.cols);
        for (int r = 0; r < v.rows; ++r)
            for (int k = 0; k < v.cols; ++k)
                w[(size_t) r * v.cols + k] = (double) q[(size_t) r * v.cols + k] * f16f(s[(size_t) r * v.srow + k / 32]);
        return w;
    };
    const std::vector<double> Wd = exact(vd), Wu = exact(vu);

    // the rows: BF16 residual streams with a few loud channels, the norm and inject weights
    std::vector<uint16_t> R_h((size_t) T * D), wi_h((size_t) HC * D);
    std::vector<float> wn_h(D);
    for (size_t i = 0; i < R_h.size(); ++i) R_h[i] = bf16(nd(rng) * ((i % N) % 211 == 0 ? 30.0f : 1.0f));
    for (auto& x : wn_h) x = 1.0f + 0.2f * nd(rng);
    for (auto& x : wi_h) x = bf16(0.02f * nd(rng));

    std::string err;
    P::Gemm gm;
    if (!gm.init(nullptr, (int64_t) D * LR, err)) { std::printf("FAIL: %s\n", err.c_str()); return 1; }
    Bufs b{};
    b.R = dev(R_h); b.wi = dev(wi_h); b.wn = dev(wn_h);
    b.xn16 = dev<uint16_t>((size_t) T * D); b.lo16 = dev<uint16_t>((size_t) T * LR);
    b.m16 = dev<uint16_t>((size_t) T * N); b.mh = dev<uint16_t>((size_t) T * N);
    b.inj = dev<float>((size_t) T * HC); b.rs = dev<float>((size_t) T * HC); b.lo = dev<float>((size_t) T * LR);
    b.mixed = dev<float>((size_t) T * N); b.inj2 = dev<float>((size_t) T * HC); b.rs2 = dev<float>((size_t) T * HC);
    b.lo2 = dev<float>((size_t) T * LR); b.mixed2 = dev<float>((size_t) T * N); b.gated = dev<float>((size_t) T * D);
    b.plane_bytes = std::max(P::q8::act_bytes(T, D), P::i8::plane_bytes(T, D));
    cudaMalloc(&b.plane, b.plane_bytes);
    gm.bind_i8(b.plane, b.plane_bytes);
    expect(gm.hc8_q8_fits(vd, T) && gm.hc8_scales_fit(vu), "the copies fit the int8 products");

    // the int8 path over rows [r0, r0 + n) as a chunk of their own (its images in the plane, its outputs at their rows)
    auto run_new = [&](int64_t r0, int64_t n, bool keep_image) {
        P::hc_read_q8(b.R + r0 * D, nullptr, b.inj + r0 * HC, b.wn, b.wi, EPS, b.rs + r0 * HC, (int8_t*) b.plane,
                      P::q8::act_scales(b.plane, n, D), P::q8::act_scale_ld(n), n, nullptr);
        if (keep_image) return;
        gm.hc8_q8(vd, b.lo + r0 * LR, n);
        P::gr_up_mix_hc8(b.lo + r0 * LR, (int8_t*) b.plane, P::i8::plane_scales(b.plane, n, LR), vu.q, gm.hc8_scales_t(vu, 1),
                         P::q8::scale_plane_ld(vu.rows), b.R + r0 * D, b.rs + r0 * HC, b.wn, b.mixed + r0 * N,
                         b.m16 + r0 * N, b.mh + r0 * N, n, nullptr);
    };
    // the path it replaces: the BF16 image, the copies dequantized to BF16 for cuBLAS, the fused BF16 up product
    auto run_bf = [&](int64_t n) {
        P::hc_read(b.R, nullptr, b.inj2, b.wn, b.wi, EPS, b.rs2, b.xn16, nullptr, nullptr, n, nullptr);
        gm.bf16_w(b.xn16, (const uint16_t*) kd, b.lo2, n, LR, D);
        P::gr_silu(b.lo2, b.lo16, n, nullptr);
        const uint16_t* w = gm.bf16_rows((const uint16_t*) ku, D, LR);
        if (w == nullptr || !P::gr_up_mix(b.lo16, w, b.R, b.rs2, b.wn, b.mixed2, nullptr, n, nullptr)) {
            gm.bf16_w(b.lo16, (const uint16_t*) ku, b.gated, n, D, LR);
            P::gr_mix_r(b.R, b.rs2, b.wn, b.gated, b.mixed2, nullptr, n, nullptr);
        }
    };

    // ---- 1. the read: the image alone first
    run_new(0, T, true);
    run_bf(T);
    cudaDeviceSynchronize();
    expect(cudaGetLastError() == cudaSuccess, "the reads ran");
    const std::vector<int8_t> xq = host((const int8_t*) b.plane, (size_t) T * D);
    const std::vector<float> xs = host(P::q8::act_scales(b.plane, T, D), (size_t) (D / 32) * P::q8::act_scale_ld(T));
    const std::vector<float> rs = host(b.rs, (size_t) T * HC), rs2 = host(b.rs2, (size_t) T * HC);
    const std::vector<float> inj = host(b.inj, (size_t) T * HC), inj2 = host(b.inj2, (size_t) T * HC);
    expect(std::memcmp(rs.data(), rs2.data(), rs.size() * 4) == 0, "hc_read_q8: row scales bitwise hc_read's");
    expect(std::memcmp(inj.data(), inj2.data(), inj.size() * 4) == 0, "hc_read_q8: injection logits bitwise hc_read's");
    // the normed rows z = R rs w (FP32, the kernel's order) and q8::quantize's rounding of them
    std::vector<float> z((size_t) T * D);
    for (int64_t t = 0; t < T; ++t)
        for (int64_t k = 0; k < D; ++k)
            z[(size_t) (t * D + k)] = f32(R_h[(size_t) (t * D + k)]) * rs[(size_t) (t * HC + k / N)] * wn_h[(size_t) k];
    size_t bad_s = 0, bad_q = 0, far_q = 0;
    for (int64_t t = 0; t < T; ++t)
        for (int64_t kb = 0; kb < D / 32; ++kb) {
            float am = 0.0f;
            for (int j = 0; j < 32; ++j) am = std::max(am, std::fabs(z[(size_t) (t * D + kb * 32 + j)]));
            const float d = am * (1.0f / 127.0f), id = am > 0.0f ? 127.0f / am : 0.0f;
            bad_s += xs[(size_t) (kb * P::q8::act_scale_ld(T) + t)] != d;
            for (int j = 0; j < 32; ++j) {
                const int q = (int) std::nearbyint(z[(size_t) (t * D + kb * 32 + j)] * id);
                const int g = xq[(size_t) (t * D + kb * 32 + j)];
                bad_q += q != g;
                far_q += std::abs(q - g) > 1;
            }
        }
    std::printf("hc_read_q8: %zu of %lld block scales differ, %zu of %lld codes (%zu by more than one step)\n", bad_s,
                (long long) (T * D / 32), bad_q, (long long) (T * D), far_q);
    expect(bad_s == 0, "hc_read_q8: block scales are amax / 127 of the FP32 normed rows");
    expect(far_q == 0 && bad_q * 10000 <= (size_t) (T * D), "hc_read_q8: codes are q8::quantize's (ties aside)");

    // ---- 2. the products and the mix
    run_new(0, T, false);
    cudaDeviceSynchronize();
    expect(cudaGetLastError() == cudaSuccess, "the int8 path ran");
    const std::vector<float> lo = host(b.lo, (size_t) T * LR), lo2 = host(b.lo2, (size_t) T * LR);
    const std::vector<float> mixed = host(b.mixed, (size_t) T * N), mixed2 = host(b.mixed2, (size_t) T * N);
    const std::vector<uint16_t> m16 = host(b.m16, (size_t) T * N), mh = host(b.mh, (size_t) T * N);
    size_t bad16 = 0, badh = 0;
    for (size_t i = 0; i < mixed.size(); ++i) {
        bad16 += m16[i] != bf16(mixed[i]);
        badh += mh[i] != __half_as_ushort(__float2half_rn(mixed[i]));
    }
    expect(bad16 == 0 && badh == 0, "gr_up_mix_hc8: the BF16 and FP16 images are the roundings of the FP32 rows");
    // for scale: the hc_fp8 path's image of the same rows (E4M3, one scale amax / 448 a token, hc_read_f8's rounding)
    Err own_lo, lo_new, lo_bf, lo_e4m3, mix_new, mix_bf;
    for (int64_t t = 0; t < T; t += 37) {
        std::vector<double> lref(LR), lown(LR);
        float tam = 0.0f;
        for (int64_t k = 0; k < D; ++k) tam = std::max(tam, std::fabs(z[(size_t) (t * D + k)]));
        const float f8s = tam / 448.0f, f8i = f8s > 0.0f ? 1.0f / f8s : 0.0f;
        std::vector<double> z8((size_t) D);
        for (int64_t k = 0; k < D; ++k) {
            const __nv_fp8_storage_t c = __nv_cvt_float_to_fp8(z[(size_t) (t * D + k)] * f8i, __NV_SATFINITE, __NV_E4M3);
            z8[(size_t) k] = (double) __half2float(__half(__nv_cvt_fp8_to_halfraw(c, __NV_E4M3))) * f8s;
        }
        for (int r = 0; r < LR; ++r) {
            double s = 0, so = 0, s8 = 0;
            for (int64_t k = 0; k < D; ++k) {
                const double w = Wd[(size_t) r * D + k];
                s += w * z[(size_t) (t * D + k)];
                so += w * (double) xq[(size_t) (t * D + k)] * xs[(size_t) ((k / 32) * P::q8::act_scale_ld(T) + t)];
                s8 += w * z8[(size_t) k];
            }
            lref[r] = s;
            lown[r] = so;
            lo_e4m3.add(s8, s);
            own_lo.add(lo[(size_t) (t * LR + r)], so);
            lo_new.add(lo[(size_t) (t * LR + r)], s);
            lo_bf.add(lo2[(size_t) (t * LR + r)], s);
        }
        std::vector<double> a(LR);
        for (int r = 0; r < LR; ++r) a[r] = silu(lref[r] / HC);
        for (int d = 0; d < N; ++d) {
            double s = 0;
            for (int c = 0; c < HC; ++c) {
                const size_t row = (size_t) c * N + d;
                double g = 0;
                for (int k = 0; k < LR; ++k) g += Wu[row * LR + k] * a[k];
                s += (double) z[(size_t) (t * D) + row] * sigm(g);
            }
            s /= HC;
            mix_new.add(mixed[(size_t) (t * N + d)], s);
            mix_bf.add(mixed2[(size_t) (t * N + d)], s);
        }
    }
    std::printf("down vs double of its own q8 image: max abs %.3g, rel rms %.3g\n", own_lo.mx, own_lo.rel());
    std::printf("down vs double reference: int8 path max abs %.3g rel rms %.3g | BF16 path max abs %.3g rel rms %.3g | "
                "an E4M3 image (hc_fp8's) rel rms %.3g\n",
                lo_new.mx, lo_new.rel(), lo_bf.mx, lo_bf.rel(), lo_e4m3.rel());
    std::printf("mix  vs double reference: int8 path max abs %.3g rel rms %.3g | BF16 path max abs %.3g rel rms %.3g\n",
                mix_new.mx, mix_new.rel(), mix_bf.mx, mix_bf.rel());
    // the q8 product sums exact int32 block dots in FP32: only the FP32 rounding of 256 block terms
    expect(own_lo.rel() < 1e-6, "Gemm::hc8_q8: the double product of its own image to FP32 rounding");
    // The int8 image rounds to a step of amax / 127 per 32 values where BF16 keeps 8 bits of each value, so the down
    // product's error is several times the BF16 path's (a block that holds a loud channel rounds its other 31 values
    // coarsely): bounded here by what the hc_fp8 packs' own fast path, an E4M3 image with one scale a token, gives on
    // the same rows, and by 2% (rms) of the signal; the mix, behind a sigmoid, within 1%.
    expect(lo_new.rel() <= lo_e4m3.rel() && lo_new.rel() < 2e-2, "the int8 path's down product within the E4M3 image's error");
    expect(mix_new.rel() < 1e-2, "the int8 path's mix within 1% (rms) of the double reference");

    // ---- 3. chunk width and place: rows [T / 3, T / 3 + 77) alone
    const int64_t r0 = T / 3, nr = 77;
    std::vector<float> lo_full(lo.begin() + r0 * LR, lo.begin() + (r0 + nr) * LR);
    std::vector<float> mix_full(mixed.begin() + r0 * N, mixed.begin() + (r0 + nr) * N);
    cudaMemset(b.lo, 0, (size_t) T * LR * 4);
    cudaMemset(b.mixed, 0, (size_t) T * N * 4);
    run_new(r0, nr, false);
    cudaDeviceSynchronize();
    const std::vector<float> lo_p = host(b.lo + r0 * LR, (size_t) nr * LR), mix_p = host(b.mixed + r0 * N, (size_t) nr * N);
    expect(std::memcmp(lo_p.data(), lo_full.data(), lo_p.size() * 4) == 0, "hc8 down: a token's bits do not depend on the chunk");
    expect(std::memcmp(mix_p.data(), mix_full.data(), mix_p.size() * 4) == 0, "hc8 mix: a token's bits do not depend on the chunk");

    // ---- 4. time per half
    if (bench) {
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0);
        cudaEventCreate(&e1);
        for (int which = 0; which < 2; ++which) {
            for (int i = 0; i < 3; ++i) which ? run_bf(T) : run_new(0, T, false);
            cudaEventRecord(e0);
            for (int i = 0; i < 20; ++i) which ? run_bf(T) : run_new(0, T, false);
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            float ms = 0;
            cudaEventElapsedTime(&ms, e0, e1);
            std::printf("%s T=%lld: %.1f us per hc half (read, down, up and mix)\n", which ? "BF16 path" : "int8 path",
                        (long long) T, ms * 1000.0 / 20);
        }
    }
    if (g_fail) { std::printf("%d failure(s)\n", g_fail); return 1; }
    std::printf("ok\n");
    return 0;
}
