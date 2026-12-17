// tests/models/qwen4exp/prefill/prefill_lora_file_test.cpp - the adapter file (prefill/lora_file.hpp) without a GPU:
//
//   1. a well-formed file in memory parses: names, layers, roles, shapes, offsets and the data base;
//   2. every malformed header is refused with a message: magic, version, JSON, format, kind, unknown suffix, duplicate,
//      part sizes, unaligned offsets, parts past the end;
//   3. check_dims: GDN roles on attention layers and the reverse, a wrong width, a wrong expert count;
//   4. e4m3_value over all 256 codes against the E4M3 formula (and a few named values), e2m1_value over its 16, and
//      code_value's NVFP4 nibble and block order and BF16 byte order;
//   5. the dtypes: nvfp4 and bf16 tensors parse at their sizes, and a missing or misplaced block part, a width off the
//      16-grid and an unknown dtype are refused;
//   6. plan_residency (dense first, then experts by heat, as many as fit), the heat file's round trip and refusals, and
//      the heat an expert profile seeds.
//
//     build/prefill_lora_file_test
#include "basalt/models/qwen4exp/prefill/lora_file.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <cstdint>
#include <cstdio>
#include <cstring>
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

uint64_t up256(uint64_t x) { return (x + 255) / 256 * 256; }

// One tensor of a synthetic file: its JSON (offsets laid out from `at`, which moves past its parts)
struct Spec {
    std::string name, kind = "dense";
    int64_t rank = 4, in = 16, out = 8, n_expert = 1;
    std::string dtype = "";   // "" writes no dtype (the default, f8e4m3)
};
std::string part_json(const char* key, uint64_t off, uint64_t bytes) {
    return std::string("\"") + key + "\": {\"offset\": " + std::to_string(off) + ", \"bytes\": " + std::to_string(bytes) + "}";
}
std::string tensor_json(const Spec& s, uint64_t& at) {
    const L::Dtype dt = s.dtype == "nvfp4" ? L::Dtype::NVFP4 : s.dtype == "bf16" ? L::Dtype::BF16 : L::Dtype::F8E4M3;
    const uint64_t E = (uint64_t) s.n_expert, r = (uint64_t) s.rank;
    const uint64_t sz[6] = {E * L::code_bytes(dt, s.rank, s.in), E * r * 4, E * L::block_bytes(dt, s.rank, s.in),
                            E * L::code_bytes(dt, s.out, s.rank), E * (uint64_t) s.out * 4,
                            E * L::block_bytes(dt, s.out, s.rank)};
    const char* keys[6] = {"A", "A_scale", "A_block", "B", "B_scale", "B_block"};
    std::string j = "\"" + s.name + "\": {\"kind\": \"" + s.kind + "\", \"rank\": " + std::to_string(s.rank) +
                    ", \"in\": " + std::to_string(s.in) + ", \"out\": " + std::to_string(s.out);
    if (!s.dtype.empty()) j += ", \"dtype\": \"" + s.dtype + "\"";
    if (s.kind == "experts") j += ", \"n_expert\": " + std::to_string(s.n_expert);
    for (int i = 0; i < 6; ++i) {
        if ((i == 2 || i == 5) && dt != L::Dtype::NVFP4) continue;
        j += ", " + part_json(keys[i], at, sz[i]);
        at = up256(at + sz[i]);
    }
    return j + "}";
}
// magic, version, header_len, the JSON, padding to 256, then `data` bytes
std::vector<uint8_t> file_of(const std::string& json, uint64_t data, uint32_t version = 1, const char* magic = "BSLTLORA") {
    std::vector<uint8_t> f(16);
    std::memcpy(f.data(), magic, 8);
    const uint32_t hl = (uint32_t) json.size();
    for (int i = 0; i < 4; ++i) {
        f[8 + i] = (uint8_t) (version >> (8 * i));
        f[12 + i] = (uint8_t) (hl >> (8 * i));
    }
    f.insert(f.end(), json.begin(), json.end());
    f.resize(up256(f.size()) + data, 0);
    return f;
}
std::string header_json(const std::vector<Spec>& specs, uint64_t& data) {
    std::string j = "{\"format\": \"basalt-lora-v1\", \"source\": \"test\", \"tensors\": {";
    data = 0;
    for (size_t i = 0; i < specs.size(); ++i) j += (i ? ", " : "") + tensor_json(specs[i], data);
    return j + "}}";
}
// the file of these tensors (the header first: it fixes the data size file_of pads to)
std::vector<uint8_t> file_for(const std::vector<Spec>& specs) {
    uint64_t data = 0;
    const std::string j = header_json(specs, data);
    return file_of(j, data);
}
bool parses(const std::vector<uint8_t>& f, L::FileHeader& h, std::string& err) {
    return L::parse_header(f.data(), f.size(), f.size(), h, err);
}
// a header that must be refused, with a message
void refused(const std::vector<uint8_t>& f, const std::string& what) {
    L::FileHeader h;
    std::string err;
    const bool ok = parses(f, h, err);
    expect(!ok && !err.empty(), "refused: " + what + (ok ? " (parsed)" : ""));
}

// the dims of a tiny two-layer model: layer 0 GDN, layer 1 attention
L::ModelDims dims() {
    L::ModelDims d;
    d.n_layers = 2;
    d.embd = 16;
    d.conv = 40;
    d.value = 24;
    d.v_heads = 4;
    d.q_out = 32;
    d.kv_out = 8;
    d.attn_in = 16;
    d.shared_ff = 12;
    d.ff = 6;
    d.n_expert = 3;
    d.k_used = 2;
    d.qsa = {0, 1};
    return d;
}

void test_parse() {
    const std::vector<Spec> specs = {{"blk.0.attn_qkv.weight", "dense", 4, 16, 40},
                                     {"blk.1.attn_q.weight", "dense", 2, 16, 32},
                                     {"blk.1.ffn_gate_up_exps.weight", "experts", 3, 16, 12, 3}};
    uint64_t data = 0;
    const std::string j = header_json(specs, data);
    const std::vector<uint8_t> f = file_of(j, data);
    L::FileHeader h;
    std::string err;
    expect(L::header_bytes(f.data(), f.size()) == 16 + j.size(), "header_bytes");
    expect(parses(f, h, err), "a well-formed file parses: " + err);
    expect(h.version == 1 && h.source == "test", "version and source");
    expect(h.data_base == up256(16 + j.size()), "data base");
    expect(h.tensors.size() == 3, "three tensors");
    bool qkv = false, q = false, gu = false;
    for (const L::TensorEntry& t : h.tensors) {
        if (t.name == "blk.0.attn_qkv.weight")
            qkv = t.layer == 0 && t.role == L::kQkv && t.rank == 4 && t.in == 16 && t.out == 40 && t.n_expert == 1 &&
                  t.a.offset == 0 && t.a.bytes == 4 * 16 && t.a_scale.offset == 256 && t.a_scale.bytes == 16;
        if (t.name == "blk.1.attn_q.weight") q = t.layer == 1 && t.role == L::kQ && t.rank == 2 && t.out == 32;
        if (t.name == "blk.1.ffn_gate_up_exps.weight")
            gu = t.role == L::kExpGateUp && t.n_expert == 3 && t.a.bytes == 3u * 3 * 16 && t.b.bytes == 3u * 12 * 3 &&
                 t.b_scale.bytes == 3u * 12 * 4;
    }
    expect(qkv && q && gu, "the tensors' fields");
    expect(L::check_dims(h, dims(), err), "check_dims accepts the model's widths: " + err);
    // a file cut one byte inside its last part is refused (file_of pads past the last part, so cut at its end)
    uint64_t last_end = 0;
    for (const L::TensorEntry& t : h.tensors)
        for (const L::Part* p : {&t.a, &t.a_scale, &t.b, &t.b_scale}) last_end = std::max(last_end, p->offset + p->bytes);
    std::vector<uint8_t> shorter = f;
    shorter.resize((size_t) (h.data_base + last_end - 1));
    refused(shorter, "a part past the end");
    std::vector<uint8_t> exact = f;
    exact.resize((size_t) (h.data_base + last_end));
    expect(parses(exact, h, err), "a file that ends at its last part's end parses: " + err);
}

void test_refusals() {
    uint64_t data = 0;
    const std::vector<Spec> one = {{"blk.0.attn_qkv.weight", "dense", 4, 16, 40}};
    const std::string j = header_json(one, data);
    refused(file_of(j, data, 1, "BSLTLORX"), "bad magic");
    refused(file_of(j, data, 2), "version 2");
    refused(file_of("{\"format\": \"basalt-lora-v1\", \"tensors\": {", data), "truncated JSON");
    refused(file_of("{\"format\": \"other\", \"tensors\": {}}", data), "another format");
    refused(file_of("{\"format\": \"basalt-lora-v1\", \"tensors\": {}}", data), "no tensors");
    {
        refused(file_for({{"blk.0.attn_qkv.weight", "experts", 4, 16, 40, 1}}), "experts kind on a dense role");
        refused(file_for({{"blk.0.ffn_down_exps.weight", "dense", 4, 6, 16}}), "dense kind on an experts role");
        refused(file_for({{"blk.0.token_embd.weight", "dense", 4, 16, 40}}), "an unknown suffix");
        refused(file_for({{"layer.0.attn_qkv.weight", "dense", 4, 16, 40}}), "no blk. prefix");
        refused(file_for({{"blk.0.attn_qkv.weight", "dense", 0, 16, 40}}), "rank 0");
    }
    {   // the same name twice (the JSON parser keeps both members)
        uint64_t at = 0;
        const std::string t1 = tensor_json(one[0], at);
        const std::string t2 = tensor_json(one[0], at);
        const std::string jj = "{\"format\": \"basalt-lora-v1\", \"tensors\": {" + t1 + ", " + t2 + "}}";
        L::FileHeader h;
        std::string err;
        const std::vector<uint8_t> f = file_of(jj, at);
        // a parser that keeps one of two same-named members leaves one tensor: either way never two
        const bool ok = parses(f, h, err);
        expect(!ok || h.tensors.size() == 1, "a name twice is refused or kept once");
    }
    {   // A's bytes not its shape's
        std::string bad = j;
        const std::string from = "\"bytes\": 64}", to = "\"bytes\": 65}";
        const size_t at = bad.find(from);
        expect(at != std::string::npos, "the A part's bytes in the JSON");
        if (at != std::string::npos) bad.replace(at, from.size(), to);
        refused(file_of(bad, data + 256), "A's bytes not its shape's");
    }
    {   // an offset off the 256 grid
        std::string bad = j;
        const std::string from = "\"offset\": 256,", to = "\"offset\": 260,";
        const size_t at = bad.find(from);
        expect(at != std::string::npos, "the A_scale part's offset in the JSON");
        if (at != std::string::npos) bad.replace(at, from.size(), to);
        refused(file_of(bad, data + 256), "an unaligned offset");
    }
}

void test_dims() {
    L::FileHeader h;
    std::string err;
    const auto parsed = [&](const std::vector<Spec>& s) {
        err.clear();
        return parses(file_for(s), h, err);
    };
    expect(parsed({{"blk.1.attn_qkv.weight", "dense", 4, 16, 40}}) && !L::check_dims(h, dims(), err),
           "a GDN role on an attention layer is refused");
    expect(parsed({{"blk.0.attn_k.weight", "dense", 4, 16, 8}}) && !L::check_dims(h, dims(), err),
           "an attention role on a GDN layer is refused");
    expect(parsed({{"blk.0.attn_gate.weight", "dense", 4, 16, 25}}) && !L::check_dims(h, dims(), err),
           "a wrong out width is refused");
    expect(parsed({{"blk.2.ffn_up_shexp.weight", "dense", 4, 16, 12}}) && !L::check_dims(h, dims(), err),
           "a layer past the model is refused");
    expect(parsed({{"blk.0.ffn_down_exps.weight", "experts", 4, 6, 16, 4}}) && !L::check_dims(h, dims(), err),
           "a wrong expert count is refused");
    expect(parsed({{"blk.0.ssm_out.weight", "dense", 4, 24, 16}, {"blk.0.ssm_alpha.weight", "dense", 1, 16, 4},
                   {"blk.1.attn_output.weight", "dense", 4, 16, 16}, {"blk.1.ffn_down_shexp.weight", "dense", 4, 12, 16},
                   {"blk.0.ffn_down_exps.weight", "experts", 2, 6, 16, 3}}) &&
               L::check_dims(h, dims(), err),
           "the model's widths are accepted: " + err);
}

void test_e4m3() {
    int bad = 0;
    for (int c = 0; c < 256; ++c) {
        const float v = L::e4m3_value((uint8_t) c);
        const int s = c >> 7, e = (c >> 3) & 15, m = c & 7;
        if (e == 15 && m == 7) {
            bad += !std::isnan(v);
            continue;
        }
        const double mag = e == 0 ? (m / 8.0) * std::ldexp(1.0, -6) : (1.0 + m / 8.0) * std::ldexp(1.0, e - 7);
        const double want = s ? -mag : mag;
        if ((double) v != want) {
            if (bad < 8) std::printf("  e4m3 0x%02x: %.9g, expected %.9g\n", c, (double) v, want);
            ++bad;
        }
    }
    expect(bad == 0, "e4m3_value over all 256 codes");
    expect(L::e4m3_value(0x38) == 1.0f && L::e4m3_value(0xb8) == -1.0f && L::e4m3_value(0x7e) == 448.0f &&
               L::e4m3_value(0x01) == std::ldexp(1.0f, -9) && L::e4m3_value(0x00) == 0.0f,
           "e4m3_value named values (1, -1, 448, 2^-9, 0)");
}


void test_e2m1_and_codes() {
    const float want[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    int bad = 0;
    for (int c = 0; c < 16; ++c) bad += L::e2m1_value((uint8_t) c) != (c & 8 ? -want[c & 7] : want[c & 7]);
    expect(bad == 0, "e2m1_value over its 16 codes");
    // NVFP4: a row of 32 values = 16 code bytes and 2 block scales; value 2i is byte i's low nibble
    uint8_t codes[2 * 16] = {}, blocks[2 * 2] = {};
    codes[0] = 0x21;        // row 0: value 0 = code 1 (0.5), value 1 = code 2 (1.0)
    codes[8] = 0x0f;        // row 0: value 16 = code 15 (-6), in block 1
    codes[16 + 15] = 0x70;  // row 1: value 31 = code 7 (6), value 30 = 0
    blocks[0] = 0x38;       // row 0 block 0: 1.0
    blocks[1] = 0x40;       // row 0 block 1: 2.0
    blocks[3] = 0xb8;       // row 1 block 1: the sign bit is ignored: 1.0
    expect(L::code_value(L::Dtype::NVFP4, codes, blocks, 0, 0, 32) == 0.5f &&
               L::code_value(L::Dtype::NVFP4, codes, blocks, 0, 1, 32) == 1.0f &&
               L::code_value(L::Dtype::NVFP4, codes, blocks, 0, 16, 32) == -12.0f &&
               L::code_value(L::Dtype::NVFP4, codes, blocks, 1, 31, 32) == 6.0f &&
               L::code_value(L::Dtype::NVFP4, codes, blocks, 1, 30, 32) == 0.0f,
           "code_value: NVFP4 nibbles, blocks and rows");
    const uint8_t bf[4] = {0x80, 0x3f, 0x40, 0xc0};   // 1.0, -3.0 (little endian)
    expect(L::code_value(L::Dtype::BF16, bf, nullptr, 0, 0, 2) == 1.0f &&
               L::code_value(L::Dtype::BF16, bf, nullptr, 0, 1, 2) == -3.0f,
           "code_value: BF16 bytes");
}

void test_dtypes() {
    L::FileHeader h;
    std::string err;
    const std::vector<Spec> ok = {{"blk.0.attn_qkv.weight", "dense", 16, 16, 40, 1, "nvfp4"},
                                  {"blk.0.attn_gate.weight", "dense", 4, 16, 24, 1, "bf16"},
                                  {"blk.0.ffn_down_exps.weight", "experts", 16, 6, 16, 3, "f8e4m3"}};
    const std::vector<uint8_t> f = file_for(ok);
    expect(parses(f, h, err), "nvfp4, bf16 and explicit f8e4m3 tensors parse: " + err);
    bool fp4 = false, bf = false;
    for (const L::TensorEntry& t : h.tensors) {
        if (t.name == "blk.0.attn_qkv.weight")
            fp4 = t.dtype == L::Dtype::NVFP4 && t.a.bytes == 16u * 16 / 2 && t.a_block.bytes == 16u * 16 / 16 &&
                  t.b.bytes == 40u * 16 / 2 && t.b_block.bytes == 40u * 16 / 16 && t.one_bytes(L::kBBlock) == 40;
        if (t.name == "blk.0.attn_gate.weight")
            bf = t.dtype == L::Dtype::BF16 && t.a.bytes == 4u * 16 * 2 && t.b.bytes == 24u * 4 * 2;
    }
    expect(fp4 && bf, "the dtypes' part sizes");
    refused(file_for({{"blk.0.attn_qkv.weight", "dense", 16, 24, 40, 1, "nvfp4"}}), "nvfp4 with in off the 16-grid");
    refused(file_for({{"blk.0.attn_qkv.weight", "dense", 8, 16, 40, 1, "nvfp4"}}), "nvfp4 with rank off the 16-grid");
    refused(file_for({{"blk.0.attn_qkv.weight", "dense", 4, 16, 40, 1, "fp6"}}), "an unknown dtype");
    {   // nvfp4 without its block parts: the f8e4m3 part list under an nvfp4 dtype
        uint64_t data = 0;
        std::string j = header_json({{"blk.0.attn_qkv.weight", "dense", 16, 16, 40}}, data);
        const size_t at = j.find("\"out\": 40");
        j.insert(at + 9, ", \"dtype\": \"nvfp4\"");
        refused(file_of(j, data), "nvfp4 without block scales");
    }
    {   // block parts on an f8e4m3 tensor
        uint64_t data = 0;
        std::string j = header_json({{"blk.0.attn_qkv.weight", "dense", 16, 16, 40, 1, "nvfp4"}}, data);
        const std::string dt = ", \"dtype\": \"nvfp4\"";
        j.erase(j.find(dt), dt.size());
        refused(file_of(j, data), "block scales on an f8e4m3 tensor");
    }
}

void test_residency_and_heat() {
    // 2 layers x 3 experts; dense units of 100 and 50 bytes, expert units of 10
    std::vector<L::Unit> u = {{0, L::kQkv, -1, 100}, {1, L::kQ, -1, 50}};
    for (int64_t l = 0; l < 2; ++l)
        for (int32_t e = 0; e < 3; ++e) u.push_back({l, -1, e, 10});
    std::vector<double> heat = {1, 5, 0, 7, 0, 2};   // [layer][expert]: (1, 0) hottest, then (0, 1), (1, 2), (0, 0)
    const auto picked = [&](uint64_t budget) {
        const std::vector<char> r = L::plan_residency(u, heat, 3, budget);
        std::string s;
        for (char c : r) s += c ? '1' : '0';
        return s;
    };
    expect(picked(0) == "00000000", "no budget: nothing resident");
    expect(picked(149) == "10110101", "149 bytes: the first dense unit (not the second), then the four hottest experts");
    expect(picked(160) == "11000100", "160 bytes: both dense units, then the hottest expert");
    expect(picked(170) == "11010100", "170 bytes: the two hottest experts");
    expect(picked(190) == "11110101", "190 bytes: the four hottest experts");
    expect(picked(60) == "01000100", "60 bytes: the dense unit that fits, then the hottest expert");
    expect(picked(1000) == "11111111", "a budget past everything");
    // the heat file's round trip
    const std::string path = (std::filesystem::temp_directory_path() / "prefill_lora_file_test.heat").string();
    std::string err;
    expect(L::write_heat(path, 2, 3, heat, err), "write_heat: " + err);
    std::vector<double> back;
    expect(L::read_heat(path, 2, 3, back, err) && back == heat, "read_heat reads what write_heat wrote: " + err);
    expect(!L::read_heat(path, 2, 4, back, err), "read_heat refuses another shape");
    {
        std::ofstream f(path, std::ios::trunc);
        f << "basalt-adapter-heat 1 2 3\n1 2 3\n4 5\n";
    }
    expect(!L::read_heat(path, 2, 3, back, err), "read_heat refuses a short table");
    std::filesystem::remove(path);
    expect(!L::read_heat(path, 2, 3, back, err), "read_heat: no file");
    const std::vector<double> seed = L::heat_from_profile({{1, 2}, {0, 0}, {5, 0}, {1, 2}}, 2, 3);
    expect(seed.size() == 6 && seed[5] == 1.0 && seed[0] == 0.75 && seed[1] == 0.0, "heat_from_profile ranks by place");
}

}  // namespace

int main() {
    test_parse();
    test_refusals();
    test_dims();
    test_e4m3();
    test_e2m1_and_codes();
    test_dtypes();
    test_residency_and_heat();
    if (g_fail) {
        std::printf("%d failure(s)\n", g_fail);
        return 1;
    }
    std::printf("prefill_lora_file_test: ok\n");
    return 0;
}