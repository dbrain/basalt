// tests/models/qwen4exp/prefill/prefill_lora_gemm_test.cpp - the adapter's products (prefill/lora.hpp: Adapter::dense on
// the tensor cores, the routed experts' experts_begin / _swiglu / _down and the FP4 walks' steps, the dequant kernel) on a
// synthetic adapter file of a tiny two-layer model (GPU, no model):
//
//   1. dequant: E4M3, NVFP4 and BF16 codes with their row scales and tail divisors, into F16, BF16 and FP32, against
//      code_value on the CPU (exact up to the output type's rounding);
//   2. dense: a stacked pair (an E4M3 qkv into BF16 rows, an NVFP4 z into FP32 rows) over FP16 input rows, and a BF16
//      attn_q over BF16 rows, against a double reference: max |error| within 2% of the largest delta (the GEMM path
//      rounds the stacked rank rows and B to BF16, and FP16 inputs' A to FP16);
//   3. routed experts: a group of four (one without rows, one the CPU's), gate/up E4M3 and down NVFP4, NVFP4 tails,
//      gathered rows, the base product's rows written between the steps as MMQ does, the group's SwiGLU with the deltas,
//      against a double reference (1e-4; down 2e-3: H rounded to FP16 for the tensor cores);
//   4. the FP4 walks: the group walk's whole gate/up deltas (FP32), the fused walk's (tiles cut on the device, BF16) and
//      its down step from BF16 H rows;
//   5. every factor streamed (--adapter-vram-mib 0), half of them resident and all of them resident (a heat file ranks
//      the experts): the same bits each way.
//
//     build/prefill_lora_gemm_test
#include "basalt/models/qwen4exp/prefill/lora.hpp"
#include "basalt/models/qwen4exp/prefill/lora_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <vector>

namespace L = basalt::prefill::lora;

namespace {

int g_fail = 0;
void expect(bool ok, const std::string& what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what.c_str());
        ++g_fail;
    }
}
uint16_t bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
float from_bf16(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint16_t f16(float x) {
    const __half_raw r = __float2half_rn(x);
    return r.x;
}
float from_f16(uint16_t u) {
    __half_raw r;
    r.x = u;
    return __half2float(__half(r));
}
template <class T> T* dev(const std::vector<T>& h) {
    T* d = nullptr;
    cudaMalloc((void**) &d, h.size() * sizeof(T));
    cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    return d;
}
template <class T> std::vector<T> host(const T* d, size_t n) {
    std::vector<T> h(n);
    cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost);
    return h;
}
uint64_t up256(uint64_t x) { return (x + 255) / 256 * 256; }

// the tiny model: layer 0 GDN, layer 1 attention
constexpr int64_t EMBD = 64, CONV = 96, VALUE = 48, VH = 4, QOUT = 128, KVOUT = 32, ATTN_IN = 64, SFF = 32, FF = 64, NE = 4,
                  KUSED = 2;
L::ModelDims dims() {
    L::ModelDims d;
    d.n_layers = 2;
    d.embd = EMBD;
    d.conv = CONV;
    d.value = VALUE;
    d.v_heads = VH;
    d.q_out = QOUT;
    d.kv_out = KVOUT;
    d.attn_in = ATTN_IN;
    d.shared_ff = SFF;
    d.ff = FF;
    d.n_expert = NE;
    d.k_used = KUSED;
    d.qsa = {0, 1};
    return d;
}

// One tensor of the file, its codes random (small values), its matrices decoded for the reference
struct Tensor {
    std::string name, kind;
    L::Dtype dt;
    int64_t rank, in, out, E;
    std::vector<uint8_t> part[6];   // A, A_scale, A_block, B, B_scale, B_block (bytes)
    // decoded: A [E][rank][in], B [E][out][rank]
    double a(int64_t e, int64_t j, int64_t k) const { return value(0, e, j, k, rank, in); }
    double b(int64_t e, int64_t o, int64_t j) const { return value(3, e, o, j, out, rank); }
    double value(int p, int64_t e, int64_t r, int64_t c, int64_t rows, int64_t cols) const {
        const uint8_t* codes = part[p].data() + e * L::code_bytes(dt, rows, cols);
        const uint8_t* blocks = dt == L::Dtype::NVFP4 ? part[p + 2].data() + e * L::block_bytes(dt, rows, cols) : nullptr;
        float scale;
        std::memcpy(&scale, part[p + 1].data() + (size_t) (e * rows + r) * 4, 4);
        return (double) L::code_value(dt, codes, blocks, r, c, cols) * (double) scale;
    }
};
void fill_codes(L::Dtype dt, std::vector<uint8_t>& codes, std::vector<uint8_t>& blocks, int64_t n_mat, int64_t rows,
                int64_t cols, std::mt19937& rng) {
    codes.resize((size_t) (n_mat * L::code_bytes(dt, rows, cols)));
    blocks.resize((size_t) (n_mat * L::block_bytes(dt, rows, cols)));
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    if (dt == L::Dtype::F8E4M3) {
        for (auto& v : codes) {
            do v = (uint8_t) (rng() & 0xff); while ((v & 0x7f) == 0x7f);
            if (((v >> 3) & 15) > 9) v = (uint8_t) (v & 0x87);
        }
    } else if (dt == L::Dtype::NVFP4) {
        for (auto& v : codes) v = (uint8_t) (rng() & 0xff);
        for (auto& v : blocks) v = (uint8_t) (((4 + rng() % 4) << 3) | (rng() & 7));   // 2^-3 .. 2^0 * 1.x
    } else {
        for (size_t i = 0; i < codes.size(); i += 2) {
            const uint16_t b = bf16(u(rng));
            codes[i] = (uint8_t) (b & 0xff);
            codes[i + 1] = (uint8_t) (b >> 8);
        }
    }
}
Tensor make(const std::string& name, const std::string& kind, L::Dtype dt, int64_t rank, int64_t in, int64_t out, int64_t E,
            std::mt19937& rng) {
    Tensor t{name, kind, dt, rank, in, out, E, {}};
    std::uniform_real_distribution<float> pos(0.25f, 2.0f);
    fill_codes(dt, t.part[0], t.part[2], E, rank, in, rng);
    fill_codes(dt, t.part[3], t.part[5], E, out, rank, rng);
    const auto scales = [&](std::vector<uint8_t>& p, int64_t n, float div) {
        p.resize((size_t) n * 4);
        for (int64_t i = 0; i < n; ++i) {
            const float s = pos(rng) / div;
            std::memcpy(p.data() + i * 4, &s, 4);
        }
    };
    scales(t.part[1], E * rank, 16.0f);
    scales(t.part[4], E * out, 8.0f);
    return t;
}
std::string write_file(const std::vector<Tensor>& ts, const std::string& path) {
    const char* keys[6] = {"A", "A_scale", "A_block", "B", "B_scale", "B_block"};
    std::string j = "{\"format\": \"basalt-lora-v1\", \"source\": \"prefill_lora_gemm_test\", \"tensors\": {";
    uint64_t at = 0;
    std::vector<std::pair<uint64_t, const std::vector<uint8_t>*>> blobs;
    for (size_t i = 0; i < ts.size(); ++i) {
        const Tensor& t = ts[i];
        j += std::string(i ? ", " : "") + "\"" + t.name + "\": {\"kind\": \"" + t.kind + "\", \"dtype\": \"" +
             L::dtype_name(t.dt) + "\", \"rank\": " + std::to_string(t.rank) + ", \"in\": " + std::to_string(t.in) +
             ", \"out\": " + std::to_string(t.out);
        if (t.kind == "experts") j += ", \"n_expert\": " + std::to_string(t.E);
        for (int p = 0; p < 6; ++p) {
            if (t.part[p].empty()) continue;
            j += std::string(", \"") + keys[p] + "\": {\"offset\": " + std::to_string(at) + ", \"bytes\": " +
                 std::to_string(t.part[p].size()) + "}";
            blobs.emplace_back(at, &t.part[p]);
            at = up256(at + t.part[p].size());
        }
        j += "}";
    }
    j += "}}";
    std::vector<uint8_t> f(16);
    std::memcpy(f.data(), "BSLTLORA", 8);
    const uint32_t ver = 1, hl = (uint32_t) j.size();
    std::memcpy(f.data() + 8, &ver, 4);
    std::memcpy(f.data() + 12, &hl, 4);
    f.insert(f.end(), j.begin(), j.end());
    const size_t base = (size_t) up256(f.size());
    f.resize(base + (size_t) at, 0);
    for (const auto& [off, b] : blobs) std::memcpy(f.data() + base + off, b->data(), b->size());
    std::ofstream o(path, std::ios::binary | std::ios::trunc);
    o.write((const char*) f.data(), (std::streamsize) f.size());
    return path;
}

void test_dequant(std::mt19937& rng) {
    const int64_t rows = 24, cols = 48, ld = 52;
    const L::Elem outs[3] = {L::Elem::F16, L::Elem::BF16, L::Elem::F32};
    const L::Dtype dts[3] = {L::Dtype::F8E4M3, L::Dtype::NVFP4, L::Dtype::BF16};
    const std::vector<float> div = {2.0f, 0.0f};   // rows below 10 halved, the rest zeroed (a zero tail gives 0)
    float* ddiv = dev(div);
    for (L::Dtype dt : dts) {
        std::vector<uint8_t> codes, blocks;
        fill_codes(dt, codes, blocks, 1, rows, cols, rng);
        std::vector<float> rs((size_t) rows);
        for (auto& v : rs) v = 0.5f + (float) (rng() % 100) / 50.0f;
        uint8_t* dc = dev(codes);
        uint8_t* db = blocks.empty() ? nullptr : dev(blocks);
        float* drs = dev(rs);
        for (L::Elem ot : outs) {
            const size_t bytes = (size_t) (rows * ld) * L::elem_bytes(ot);
            void* dst = nullptr;
            cudaMalloc(&dst, bytes);
            cudaMemset(dst, 0, bytes);
            L::DqJob j;
            j.codes = dc;
            j.blocks = db;
            j.row_scale = drs;
            j.dst = dst;
            j.ld_dst = ld;
            j.rows = (int32_t) rows;
            j.cols = (int32_t) cols;
            j.dtype = dt;
            j.out = ot;
            j.div = ddiv;
            j.div_split = 10;
            L::dequant(&j, 1, nullptr);
            expect(cudaDeviceSynchronize() == cudaSuccess, "dequant ran");
            std::vector<uint8_t> h = host((const uint8_t*) dst, bytes);
            int bad = 0;
            for (int64_t r = 0; r < rows; ++r)
                for (int64_t c = 0; c < cols; ++c) {
                    float want = L::code_value(dt, codes.data(), blocks.data(), r, c, cols) * rs[(size_t) r];
                    want = r < 10 ? want / 2.0f : 0.0f;
                    const size_t i = (size_t) (r * ld + c);
                    float got;
                    if (ot == L::Elem::F32) std::memcpy(&got, h.data() + i * 4, 4);
                    else {
                        uint16_t b;
                        std::memcpy(&b, h.data() + i * 2, 2);
                        got = ot == L::Elem::BF16 ? from_bf16(b) : from_f16(b);
                        want = ot == L::Elem::BF16 ? from_bf16(bf16(want)) : from_f16(f16(want));
                    }
                    bad += got != want;
                }
            expect(bad == 0, std::string("dequant ") + L::dtype_name(dt) + " into " +
                                 (ot == L::Elem::F32 ? "F32" : ot == L::Elem::BF16 ? "BF16" : "F16") + ": " +
                                 std::to_string(bad) + " values off");
            cudaFree(dst);
        }
        cudaFree(dc);
        if (db) cudaFree(db);
        cudaFree(drs);
    }
    cudaFree(ddiv);
}

// the largest |got - ref| over the largest |ref - base| (the delta's scale), less `round` |ref| per value (the output
// rows' own rounding: 2^-8 for BF16 rows, 0 for FP32)
double rel_err(const std::vector<double>& got, const std::vector<double>& ref, const std::vector<double>& base,
               double round = 0.0) {
    double e = 0, d = 1e-30;
    for (size_t i = 0; i < ref.size(); ++i) {
        e = std::max(e, std::fabs(got[i] - ref[i]) - round * std::fabs(ref[i]));
        d = std::max(d, std::fabs(ref[i] - base[i]));
    }
    return std::max(e, 0.0) / d;
}
constexpr double kBf16Round = 1.0 / 256.0;

struct Outputs {
    std::vector<double> qkv, z, q, gu, h, dm;   // the rows after the deltas (h: the GPU rows' SwiGLU)
};

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("no CUDA device: skipped\n");
        return 77;
    }
    std::mt19937 rng(4321);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    test_dequant(rng);

    const int64_t R_QKV = 16, R_Z = 16, R_Q = 32, R_GU = 16, R_DN = 16;
    std::vector<Tensor> ts;
    ts.push_back(make("blk.0.attn_qkv.weight", "dense", L::Dtype::F8E4M3, R_QKV, EMBD, CONV, 1, rng));
    ts.push_back(make("blk.0.attn_gate.weight", "dense", L::Dtype::NVFP4, R_Z, EMBD, VALUE, 1, rng));
    ts.push_back(make("blk.0.ffn_gate_up_exps.weight", "experts", L::Dtype::F8E4M3, R_GU, EMBD, 2 * FF, NE, rng));
    ts.push_back(make("blk.0.ffn_down_exps.weight", "experts", L::Dtype::NVFP4, R_DN, FF, EMBD, NE, rng));
    ts.push_back(make("blk.1.attn_q.weight", "dense", L::Dtype::BF16, R_Q, EMBD, QOUT, 1, rng));
    const Tensor &tqkv = ts[0], &tz = ts[1], &tgu = ts[2], &tdn = ts[3], &tq = ts[4];
    const std::filesystem::path dir = std::filesystem::temp_directory_path();
    const std::string path = write_file(ts, (dir / "prefill_lora_gemm_test.bslora").string());
    const std::string heat = (dir / "prefill_lora_gemm_test.heat").string();
    {   // expert 2 of layer 0 hottest, then 0
        std::ofstream h(heat, std::ios::trunc);
        h << "basalt-adapter-heat 1 2 4\n5 0 9 1\n0 0 0 0\n";
    }

    // the inputs
    const int64_t T = 37, LDX = 72, LDQKV = 100, LDZ = 48, LDQ = 128;
    std::vector<uint16_t> x16((size_t) (T * LDX)), xb((size_t) (T * EMBD));
    for (auto& v : x16) v = f16(u(rng));
    for (auto& v : xb) v = bf16(u(rng));
    std::vector<uint16_t> qkv0((size_t) (T * LDQKV));
    std::vector<float> z0((size_t) (T * LDZ)), q0((size_t) (T * LDQ));
    for (auto& v : qkv0) v = bf16(u(rng));
    for (auto& v : z0) v = u(rng);
    for (auto& v : q0) v = u(rng);
    // the group: 40 tokens, 80 rows, experts 0..3 with rows [0, 20), [20, 45), none, [45, 80)
    const int64_t TOK = 40, ROWS = 80;
    const int64_t r0s[4] = {0, 20, 45, 45}, nrs[4] = {20, 25, 0, 35};
    std::vector<uint16_t> tok16((size_t) (TOK * EMBD));
    for (auto& v : tok16) v = f16(u(rng));
    std::vector<int32_t> src((size_t) ROWS);
    for (auto& v : src) v = (int32_t) (rng() % TOK);
    std::vector<float> tails = {1.5f, 0.75f, 2.0f, 0.0f, 1.0f, 1.25f, 0.5f, 0.0f,
                                3.0f, 1.0f, 1.0f, 0.0f, 0.8f, 1.6f, 4.0f, 0.0f};
    std::vector<float> gu_base((size_t) (ROWS * 2 * FF)), h_rows((size_t) (ROWS * FF)), dm0((size_t) (ROWS * EMBD));
    for (auto& v : gu_base) v = u(rng);
    for (auto& v : h_rows) v = u(rng);
    for (auto& v : dm0) v = u(rng);

    // the reference
    Outputs ref;
    std::vector<double> qkv_b, z_b, q_b, gu_b, dm_b, h_b;
    // the FP4 walks': every row's whole gate/up delta (unscaled), and down with every row's H divided by its s_down
    std::vector<double> d_all((size_t) (ROWS * 2 * FF), 0.0), dm_f;
    {
        ref.qkv.resize(qkv0.size());
        ref.z.resize(z0.size());
        ref.q.resize(q0.size());
        for (size_t i = 0; i < qkv0.size(); ++i) ref.qkv[i] = from_bf16(qkv0[i]);
        for (size_t i = 0; i < z0.size(); ++i) ref.z[i] = z0[i];
        for (size_t i = 0; i < q0.size(); ++i) ref.q[i] = q0[i];
        qkv_b = ref.qkv;
        z_b = ref.z;
        q_b = ref.q;
        const auto dense_ref = [&](const Tensor& t, const std::function<double(int64_t, int64_t)>& x, std::vector<double>& y,
                                   int64_t ldy) {
            for (int64_t r = 0; r < T; ++r) {
                std::vector<double> tmp((size_t) t.rank, 0.0);
                for (int64_t j = 0; j < t.rank; ++j)
                    for (int64_t k = 0; k < t.in; ++k) tmp[(size_t) j] += t.a(0, j, k) * x(r, k);
                for (int64_t o = 0; o < t.out; ++o) {
                    double acc = 0;
                    for (int64_t j = 0; j < t.rank; ++j) acc += t.b(0, o, j) * tmp[(size_t) j];
                    y[(size_t) (r * ldy + o)] += acc;
                }
            }
        };
        const auto xh = [&](int64_t r, int64_t k) { return (double) from_f16(x16[(size_t) (r * LDX + k)]); };
        const auto xbf = [&](int64_t r, int64_t k) { return (double) from_bf16(xb[(size_t) (r * EMBD + k)]); };
        dense_ref(tqkv, xh, ref.qkv, LDQKV);
        dense_ref(tz, xh, ref.z, LDZ);
        dense_ref(tq, xbf, ref.q, LDQ);
        ref.gu.assign(gu_base.begin(), gu_base.end());
        ref.dm.assign(dm0.begin(), dm0.end());
        ref.h.assign((size_t) (ROWS * FF), 0.0);
        gu_b = ref.gu;
        dm_b = ref.dm;
        h_b = ref.h;
        dm_f = ref.dm;
        for (int e = 0; e < 4; ++e)
            for (int64_t r = r0s[e]; r < r0s[e] + nrs[e]; ++r) {
                const float* tl = tails.data() + 4 * e;
                std::vector<double> t1((size_t) R_GU, 0.0), t2((size_t) R_DN, 0.0);
                for (int64_t j = 0; j < R_GU; ++j)
                    for (int64_t k = 0; k < EMBD; ++k)
                        t1[(size_t) j] += tgu.a(e, j, k) * (double) from_f16(tok16[(size_t) (src[(size_t) r] * EMBD + k)]);
                const bool cpu = e == 3;   // the CPU's rows: the delta alone, no tails
                std::vector<double> d2((size_t) (2 * FF));
                for (int64_t o = 0; o < 2 * FF; ++o) {
                    double acc = 0;
                    for (int64_t j = 0; j < R_GU; ++j) acc += tgu.b(e, o, j) * t1[(size_t) j];
                    d2[(size_t) o] = acc;
                    d_all[(size_t) (r * 2 * FF + o)] = acc;
                    if (cpu) ref.gu[(size_t) (r * 2 * FF + o)] = acc;
                }
                if (!cpu)   // the SwiGLU of the tail-scaled products plus the delta, times s_down
                    for (int64_t c = 0; c < FF; ++c) {
                        const double gg = gu_base[(size_t) (r * 2 * FF + c)] * (double) tl[0] + d2[(size_t) c];
                        const double uu = gu_base[(size_t) (r * 2 * FF + FF + c)] * (double) tl[1] + d2[(size_t) (FF + c)];
                        ref.h[(size_t) (r * FF + c)] = gg / (1.0 + std::exp(-gg)) * uu * (double) tl[2];
                    }
                std::vector<double> t2f((size_t) R_DN, 0.0);
                for (int64_t j = 0; j < R_DN; ++j) {
                    for (int64_t k = 0; k < FF; ++k) t2[(size_t) j] += tdn.a(e, j, k) * (double) h_rows[(size_t) (r * FF + k)];
                    t2f[(size_t) j] = tl[2] != 0 ? t2[(size_t) j] / tl[2] : 0.0;
                    if (!cpu) t2[(size_t) j] = t2f[(size_t) j];
                }
                for (int64_t o = 0; o < EMBD; ++o) {
                    double acc = 0;
                    for (int64_t j = 0; j < R_DN; ++j) acc += tdn.b(e, o, j) * t2f[(size_t) j];
                    dm_f[(size_t) (r * EMBD + o)] += acc;
                }
                for (int64_t o = 0; o < EMBD; ++o) {
                    double acc = 0;
                    for (int64_t j = 0; j < R_DN; ++j) acc += tdn.b(e, o, j) * t2[(size_t) j];
                    ref.dm[(size_t) (r * EMBD + o)] += acc;
                }
            }
    }

    // device inputs
    uint16_t* dx16 = dev(x16);
    uint16_t* dxb = dev(xb);
    uint16_t* dtok = dev(tok16);
    int32_t* dsrc = dev(src);
    float* dtails = dev(tails);
    float* dh = dev(h_rows);
    cudaStream_t s = nullptr;
    cudaStreamCreate(&s);
    // the GPU's group in walk order (expert e at place e, its tail at dtails + 4 e), and expert 3's rows the CPU's (q -1:
    // their whole gate/up delta stored unscaled, their H unscaled)
    const L::ExpertRun runs[4] = {{0, (int32_t) r0s[0], (int32_t) nrs[0], 0}, {1, (int32_t) r0s[1], (int32_t) nrs[1], 1},
                                  {2, (int32_t) r0s[2], (int32_t) nrs[2], 2}, {3, (int32_t) r0s[3], (int32_t) nrs[3], -1}};
    const int64_t GPU_ROWS = r0s[3];

    // the GEMM path at three residencies
    // none, the dense factors and the heat's hottest expert's (2), all
    const uint64_t budgets[3] = {0, 28u << 10, 1u << 30};
    std::vector<Outputs> got;
    for (uint64_t budget : budgets) {
        L::Adapter* ad = new L::Adapter;   // never freed, as the process's adapter is not
        L::LoadOptions lo;
        lo.max_tokens = 64;
        lo.vram_bytes = budget;
        lo.heat_path = heat;
        std::string err;
        expect(ad->load(path, dims(), lo, err), "load (budget " + std::to_string(budget) + "): " + err);
        if (!ad->loaded()) break;
        std::printf("budget %llu: %llu bytes resident, %lld of %lld experts' factors, %llu streamed per read\n",
                    (unsigned long long) budget, (unsigned long long) ad->resident_bytes(), (long long) ad->resident_experts(),
                    (long long) ad->expert_units(), (unsigned long long) ad->streamed_bytes_per_read());
        uint16_t* dqkv = dev(qkv0);
        float* dz = dev(z0);
        float* dq = dev(q0);
        float* dgu = nullptr;
        cudaMalloc((void**) &dgu, gu_base.size() * 4);
        float* ddm = dev(dm0);
        float* dhs = nullptr;
        cudaMalloc((void**) &dhs, (size_t) (ROWS * FF) * 4);
        cudaMemset(dhs, 0, (size_t) (ROWS * FF) * 4);
        L::read_timer().reset(true);
        bool ok = ad->begin_chunk(s, err) && ad->begin_layer(0, 2, s, err);
        const L::DenseOut gdn[2] = {{L::kQkv, dqkv, L::Elem::BF16, LDQKV}, {L::kGateZ, dz, L::Elem::F32, LDZ}};
        ok = ok && ad->dense(0, dx16, L::Elem::F16, LDX, T, gdn, 2, s, err);
        ok = ok && ad->experts_begin(0, runs, 4, dtok, dsrc, dgu, s, err);
        // the base gate/up product writes the GPU's GU rows (as MMQ's does between the steps), then the deltas
        ok = ok && cudaMemcpyAsync(dgu, gu_base.data(), (size_t) (GPU_ROWS * 2 * FF) * 4, cudaMemcpyHostToDevice, s) == cudaSuccess;
        ok = ok && ad->experts_swiglu(0, 0, 3, dtails, dgu, dhs, s, err);
        ok = ok && ad->experts_down(0, dh, ddm, s, err);   // the down step over given H rows
        ad->end_layer(0, s);
        ok = ok && ad->begin_layer(1, 2, s, err);
        const L::DenseOut attn[1] = {{L::kQ, dq, L::Elem::F32, LDQ}};
        ok = ok && ad->dense(1, dxb, L::Elem::BF16, EMBD, T, attn, 1, s, err);
        ad->end_layer(1, s);
        expect(ok, "the GEMM path's calls: " + err);
        expect(cudaStreamSynchronize(s) == cudaSuccess, "the GEMM path ran");
        double ph[L::kPhaseCount];
        expect(L::read_timer().collect(ph), "the timer's events read");
        Outputs o;
        for (uint16_t v : host(dqkv, qkv0.size())) o.qkv.push_back(from_bf16(v));
        for (float v : host(dz, z0.size())) o.z.push_back(v);
        for (float v : host(dq, q0.size())) o.q.push_back(v);
        for (float v : host(dgu, gu_base.size())) o.gu.push_back(v);
        for (float v : host(dhs, (size_t) (ROWS * FF))) o.h.push_back(v);
        for (float v : host(ddm, dm0.size())) o.dm.push_back(v);
        const double eq = rel_err(o.qkv, ref.qkv, qkv_b, kBf16Round), ez = rel_err(o.z, ref.z, z_b), eqq = rel_err(o.q, ref.q, q_b),
                     egu = rel_err(o.gu, ref.gu, gu_b), eh = rel_err(o.h, ref.h, h_b), edm = rel_err(o.dm, ref.dm, dm_b);
        std::printf("budget %llu: max error / max delta: qkv %.2e (BF16 rows) z %.2e q %.2e gate/up (CPU rows) %.2e SwiGLU "
                    "%.2e down %.2e\n", (unsigned long long) budget, eq, ez, eqq, egu, eh, edm);
        expect(eq < 2e-2 && ez < 2e-2 && eqq < 2e-2, "dense deltas against the reference");
        expect(egu < 1e-4, "the CPU rows' gate/up deltas against the reference");
        expect(eh < 1e-4, "the SwiGLU with the gate/up deltas against the reference");
        expect(edm < 2e-3, "down deltas against the reference (H rounded to FP16 for the tensor cores)");
        got.push_back(std::move(o));
        {   // the FP4 walks: the group walk's whole gate/up deltas (FP32), the fused walk's (tiles cut on the device, BF16
            // deltas, the down step from BF16 H into BF16 rows, every tile's H divided by its expert's s_down)
            float* fgu = nullptr;
            cudaMalloc((void**) &fgu, gu_base.size() * 4);
            cudaMemsetAsync(fgu, 0, gu_base.size() * 4, s);
            ok = ad->begin_layer(0, 1, s, err) && ad->experts_begin(0, runs, 4, dtok, dsrc, fgu, s, err, true);
            const std::vector<int32_t> off = {(int32_t) r0s[0], (int32_t) r0s[1], (int32_t) r0s[2], (int32_t) r0s[3], (int32_t) ROWS};
            int32_t* doff = dev(off);
            std::vector<uint16_t> zero16((size_t) (ROWS * 2 * FF), 0), h16((size_t) (ROWS * FF)), dm16((size_t) (ROWS * EMBD));
            for (size_t i = 0; i < h16.size(); ++i) h16[i] = bf16(h_rows[i]);
            for (size_t i = 0; i < dm16.size(); ++i) dm16[i] = bf16(dm0[i]);
            uint16_t* dd16 = dev(zero16);
            uint16_t* dh16 = dev(h16);
            uint16_t* ddm16 = dev(dm16);
            ok = ok && ad->experts_begin_dev(0, doff, dtok, dsrc, dd16, ROWS, s, err);
            // the blobs' tails: four 16-byte "blobs" holding the experts' scales
            float* dblob = dev(tails);
            const uint8_t* blobs[4];
            const int32_t ex[4] = {0, 1, 2, 3};
            for (int e = 0; e < 4; ++e) blobs[e] = (const uint8_t*) (dblob + 4 * e);
            ad->experts_tails(blobs, ex, 4, 0, s);
            ok = ok && ad->experts_down16(0, dh16, ddm16, s, err);
            ad->end_layer(0, s);
            expect(ok && cudaStreamSynchronize(s) == cudaSuccess, "the FP4 walks' steps ran: " + err);
            std::vector<double> g32, g16, gdm, h_b16;
            for (float v : host(fgu, gu_base.size())) g32.push_back(v);
            for (uint16_t v : host(dd16, zero16.size())) g16.push_back(from_bf16(v));
            for (uint16_t v : host(ddm16, dm16.size())) gdm.push_back(from_bf16(v));
            const std::vector<double> zb((size_t) (ROWS * 2 * FF), 0.0);
            const double e32 = rel_err(g32, d_all, zb), e16 = rel_err(g16, d_all, zb, kBf16Round),
                         edf = rel_err(gdm, dm_f, dm_b, kBf16Round);
            std::printf("budget %llu: FP4 walks: gate/up deltas %.2e (group) %.2e (fused, BF16) down %.2e (fused, BF16)\n",
                        (unsigned long long) budget, e32, e16, edf);
            expect(e32 < 1e-4, "the group walk's gate/up deltas against the reference");
            expect(e16 < 2e-2, "the fused walk's gate/up deltas against the reference");
            expect(edf < 2e-2, "the fused walk's down deltas against the reference");
        }
    }
    if (got.size() == 3) {
        bool same = true;
        for (int k = 1; k < 3; ++k)
            same = same && got[(size_t) k].qkv == got[0].qkv && got[(size_t) k].z == got[0].z &&
                   got[(size_t) k].q == got[0].q && got[(size_t) k].gu == got[0].gu && got[(size_t) k].h == got[0].h &&
                   got[(size_t) k].dm == got[0].dm;
        expect(same, "streamed, half resident and resident factors give the same bits");
    }
    std::filesystem::remove(path);
    std::filesystem::remove(heat);
    if (g_fail) {
        std::printf("%d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("prefill_lora_gemm_test: ok\n");
    return 0;
}