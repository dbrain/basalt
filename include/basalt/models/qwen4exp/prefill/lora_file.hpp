// include/basalt/models/qwen4exp/prefill/lora_file.hpp - a LoRA adapter's file (basalt-lora-v1, Clef-2's decision adapter's
// format): its header, its checks against the model's widths, the codes' values, and the plan of which factors stay on
// the card with the heat file that ranks them.  Host code only; the loaded adapter is lora.hpp's.
//
// The file, little endian: "BSLTLORA", u32 version (1), u32 header_len, header_len bytes of JSON, zero padding to a
// 256-byte boundary (the data base).  JSON: {"format": "basalt-lora-v1", "source": ..., "tensors": {NAME: {"kind": "dense"
// | "experts", "dtype": "f8e4m3" (default) | "nvfp4" | "bf16", "rank": r, "in": K, "out": O, "n_expert": E (experts),
// "A": {"offset", "bytes"}, "A_scale": {...}, "B": {...}, "B_scale": {...}, and with nvfp4 "A_block": {...}, "B_block":
// {...}}}}, offsets from the data base, each 256-aligned.  A is [E][r][K] row-major and B [E][O][r]; A_scale [E][r] and
// B_scale [E][O] are f32 row scales (a value is its code's times its row's scale).  The codes by dtype:
//   f8e4m3  one E4M3 byte per value;
//   bf16    two bytes per value (a BF16, little endian);
//   nvfp4   Model Optimizer's NVFP4 rows (the layout tools/convert/checkpoint.py reads): values in blocks of 16 along a
//           row (a row's width a multiple of 16), the codes [E][rows][width / 2] with value 2i in the low nibble of byte i
//           and 2i + 1 in the high one (E2M1: sign, 2 exponent bits of bias 1, 1 mantissa bit), the block scales
//           ("A_block", "B_block") [E][rows][width / 16] UE4M3 bytes (an E4M3 code, its sign bit ignored); the f32 row
//           scale is the second level (Model Optimizer's per-tensor scale, here per row).
// Rows and columns in the pack's order (the GGUF order): no re-layout here.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#if defined(__CUDACC__)
#define BASALT_LORA_HD __host__ __device__
#else
#define BASALT_LORA_HD
#endif

namespace basalt::prefill::lora {

constexpr char kMagic[8] = {'B', 'S', 'L', 'T', 'L', 'O', 'R', 'A'};
constexpr uint32_t kVersion = 1;
constexpr uint64_t kAlign = 256;

/// The projections an adapter may carry, by the GGUF suffix after "blk.L.".
enum Role : int {
    kQkv,         ///< attn_qkv.weight (GDN q, k and v rows)
    kGateZ,       ///< attn_gate.weight (GDN z)
    kAlpha,       ///< ssm_alpha.weight
    kBeta,        ///< ssm_beta.weight
    kSsmOut,      ///< ssm_out.weight
    kQ,           ///< attn_q.weight (q and gate halves per head)
    kK,           ///< attn_k.weight
    kV,           ///< attn_v.weight
    kOut,         ///< attn_output.weight
    kShGate,      ///< ffn_gate_shexp.weight
    kShUp,        ///< ffn_up_shexp.weight
    kShDown,      ///< ffn_down_shexp.weight
    kExpGateUp,   ///< ffn_gate_up_exps.weight (per expert: gate rows, then up rows)
    kExpDown,     ///< ffn_down_exps.weight
    kRoleCount
};
/// "attn_qkv.weight" and so on; nullptr past kRoleCount.
const char* role_suffix(int role);
/// Whether the role is a routed experts' tensor (kind "experts").
inline bool role_experts(int role) { return role == kExpGateUp || role == kExpDown; }

/// How a tensor's codes are stored (the header's "dtype").
enum class Dtype : int { F8E4M3 = 0, NVFP4 = 1, BF16 = 2 };
/// "f8e4m3", "nvfp4", "bf16".
const char* dtype_name(Dtype dt);
/// The bytes of the codes of a [rows][cols] matrix, and of its NVFP4 block scales (0 for the other dtypes).
inline uint64_t code_bytes(Dtype dt, int64_t rows, int64_t cols) {
    const uint64_t n = (uint64_t) rows * (uint64_t) cols;
    return dt == Dtype::NVFP4 ? n / 2 : dt == Dtype::BF16 ? 2 * n : n;
}
inline uint64_t block_bytes(Dtype dt, int64_t rows, int64_t cols) {
    return dt == Dtype::NVFP4 ? (uint64_t) rows * (uint64_t) cols / 16 : 0;
}

/// A tensor's parts.
enum PartId : int { kA, kAScale, kABlock, kB, kBScale, kBBlock, kPartCount };
/// A part's key in the header: "A", "A_scale", ...
const char* part_key(int id);

struct Part {
    uint64_t offset = 0, bytes = 0;   ///< from the data base
};
struct TensorEntry {
    std::string name;
    int64_t layer = -1;
    int role = -1;
    Dtype dtype = Dtype::F8E4M3;
    int64_t rank = 0, in = 0, out = 0, n_expert = 1;
    Part a, a_scale, a_block, b, b_scale, b_block;   ///< the blocks: NVFP4 only
    const Part& part(int id) const {
        const Part* p[kPartCount] = {&a, &a_scale, &a_block, &b, &b_scale, &b_block};
        return *p[id];
    }
    /// One expert's bytes of part `id` (the whole part of a dense tensor).
    uint64_t one_bytes(int id) const;
};
struct FileHeader {
    uint32_t version = 0;
    uint64_t data_base = 0;   ///< the header's end rounded up to kAlign
    std::string source;
    std::vector<TensorEntry> tensors;
};

/// The bytes the header takes from the start of the file (16 + header_len), or 0 when `n` < 16 or the magic is not
/// the adapter's.
uint64_t header_bytes(const uint8_t* data, size_t n);
/// The header of an adapter file of `file_bytes` bytes whose first `n` bytes (at least header_bytes) are `data`: the
/// names, kinds, dtypes and shapes, and every part's offset (aligned), size (exactly its shape's) and extent (inside the
/// file).
bool parse_header(const uint8_t* data, size_t n, uint64_t file_bytes, FileHeader& out, std::string& err);

/// The model's widths an adapter is checked against (filled from the geometry at load).
struct ModelDims {
    int64_t n_layers = 0, embd = 0;
    int64_t conv = 0, value = 0, v_heads = 0;          ///< GDN: qkv rows, z rows (= ssm_out's input), alpha/beta rows
    int64_t q_out = 0, kv_out = 0, attn_in = 0;       ///< attention: q (with its gate halves), k and v, o's input
    int64_t shared_ff = 0, ff = 0, n_expert = 0, k_used = 0;
    std::vector<char> qsa;                              ///< per layer: an attention layer (else GDN)
};
/// Every tensor's role fits its layer's mixer and its in, out (and expert count) are the model's.
bool check_dims(const FileHeader& h, const ModelDims& d, std::string& err);

/// One E4M3 code (sign, 4 exponent bits of bias 7, 3 mantissa bits; S.1111.111 is NaN) as a float: the kernels' and
/// the tests' decoding.
inline BASALT_LORA_HD float e4m3_value(uint8_t v) {
    const uint32_t sign = (uint32_t) (v & 0x80u) << 24, e = (v >> 3) & 15u, m = v & 7u;
    uint32_t bits;
    if (e == 15u && m == 7u) {
        bits = sign | 0x7fc00000u;
    } else if (e != 0u) {
        bits = sign | ((e + 120u) << 23) | (m << 20);
    } else if (m == 0u) {
        bits = sign;
    } else {   // a subnormal: m * 2^-9, normalised
        const uint32_t sh = m >= 4u ? 2u : m >= 2u ? 1u : 0u;
        bits = sign | ((118u + sh) << 23) | ((m << (23u - sh)) & 0x7fffffu);
    }
#if defined(__CUDA_ARCH__)
    return __uint_as_float(bits);
#else
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
#endif
}
/// One E2M1 code (its low 4 bits: sign, 2 exponent bits of bias 1, 1 mantissa bit): +-{0, 0.5, 1, 1.5, 2, 3, 4, 6}.
inline BASALT_LORA_HD float e2m1_value(uint8_t v) {
    const uint32_t m = v & 7u;
    // m 0..1: m / 2 (the subnormals); else (2 + m % 2) * 2^(m / 2 - 2)
    const float mag = m < 2u ? 0.5f * (float) m : (float) (2u + (m & 1u)) * 0.25f * (float) (1u << (m >> 1));
    return (v & 8u) ? -mag : mag;
}
/// Value (row, col) of a [rows][cols] matrix's codes (and NVFP4 block scales), before its row scale.
inline BASALT_LORA_HD float code_value(Dtype dt, const uint8_t* codes, const uint8_t* blocks, int64_t row, int64_t col,
                                       int64_t cols) {
    const int64_t i = row * cols + col;
    if (dt == Dtype::F8E4M3) return e4m3_value(codes[i]);
    if (dt == Dtype::BF16) {
        const uint32_t bits = ((uint32_t) codes[2 * i] | ((uint32_t) codes[2 * i + 1] << 8)) << 16;
#if defined(__CUDA_ARCH__)
        return __uint_as_float(bits);
#else
        float f;
        std::memcpy(&f, &bits, sizeof f);
        return f;
#endif
    }
    const uint8_t byte = codes[i >> 1];
    return e2m1_value((i & 1) ? (uint8_t) (byte >> 4) : (uint8_t) (byte & 15u)) *
           e4m3_value((uint8_t) (blocks[i >> 4] & 0x7fu));
}

/// The residency plan's unit: a dense tensor (expert -1), or both routed tensors' factors of one expert of a layer.
struct Unit {
    int64_t layer = 0;
    int role = -1;          ///< the dense role, -1 for an expert's unit
    int32_t expert = -1;
    uint64_t bytes = 0;     ///< on the card, every part 256-aligned
};
/// Which units are resident under `budget` bytes: the dense units first (a read needs every one of them), in order, each
/// that fits; then the experts' units by `heat` (n_layers x n_expert, descending; ties by layer, then expert), each that
/// fits.  1: resident.
std::vector<char> plan_residency(const std::vector<Unit>& units, const std::vector<double>& heat, int64_t n_expert,
                                 uint64_t budget);

/// The heat file (--clef-adapter-heat): "basalt-adapter-heat 1 <n_layers> <n_expert>\n", then one line per layer of n_expert
/// routed-row counts.  read: false (with `err`) when absent or of another shape.
bool read_heat(const std::string& path, int64_t n_layers, int64_t n_expert, std::vector<double>& heat, std::string& err);
bool write_heat(const std::string& path, int64_t n_layers, int64_t n_expert, const std::vector<double>& heat,
                std::string& err);
/// A heat table from an expert profile's ranking ((layer, expert) pairs, hottest first): each ranked pair a value in
/// (0, 1] by rank, so any routed row a capture read counts outweighs the seed.
std::vector<double> heat_from_profile(const std::vector<std::pair<int32_t, int32_t>>& ranked, int64_t n_layers,
                                      int64_t n_expert);

}  // namespace basalt::prefill::lora
