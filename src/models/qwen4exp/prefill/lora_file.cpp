// src/models/qwen4exp/prefill/lora_file.cpp - the adapter file's header, its checks against the model, the residency plan
// and its heat file (see include/basalt/models/qwen4exp/prefill/lora_file.hpp).
#include "basalt/models/qwen4exp/prefill/lora_file.hpp"

#include "basalt/core/model_file.hpp"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>

namespace basalt::prefill::lora {

namespace {
constexpr const char* kSuffix[kRoleCount] = {
    "attn_qkv.weight",       "attn_gate.weight",      "ssm_alpha.weight",     "ssm_beta.weight",
    "ssm_out.weight",        "attn_q.weight",         "attn_k.weight",        "attn_v.weight",
    "attn_output.weight",    "ffn_gate_shexp.weight", "ffn_up_shexp.weight",  "ffn_down_shexp.weight",
    "ffn_gate_up_exps.weight", "ffn_down_exps.weight"};
constexpr const char* kPartKey[kPartCount] = {"A", "A_scale", "A_block", "B", "B_scale", "B_block"};

uint64_t al(uint64_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

uint32_t u32_at(const uint8_t* p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

// a non-negative integer member, or -1
int64_t int_member(const basalt::core::Json& o, const char* key) {
    const basalt::core::Json* v = o.get(key);
    if (v == nullptr || v->type != basalt::core::Json::Type::Int || v->neg) return -1;
    return v->u > (uint64_t) std::numeric_limits<int64_t>::max() ? -1 : (int64_t) v->u;
}

bool part_of(const basalt::core::Json& t, const char* key, Part& p, const std::string& name, std::string& err) {
    const basalt::core::Json* v = t.get(key);
    const int64_t off = v != nullptr && v->is_object() ? int_member(*v, "offset") : -1;
    const int64_t bytes = v != nullptr && v->is_object() ? int_member(*v, "bytes") : -1;
    if (off < 0 || bytes < 0) {
        err = name + "." + key + ": expected {\"offset\": N, \"bytes\": N}";
        return false;
    }
    p.offset = (uint64_t) off;
    p.bytes = (uint64_t) bytes;
    return true;
}

// "blk.<layer>.<suffix>": the layer and the role, or false
bool split_name(const std::string& name, int64_t& layer, int& role) {
    if (name.rfind("blk.", 0) != 0) return false;
    size_t i = 4;
    int64_t l = 0;
    while (i < name.size() && name[i] >= '0' && name[i] <= '9' && l < (1 << 20)) l = l * 10 + (name[i++] - '0');
    if (i == 4 || i >= name.size() || name[i] != '.') return false;
    const std::string suffix = name.substr(i + 1);
    for (int r = 0; r < kRoleCount; ++r)
        if (suffix == kSuffix[r]) {
            layer = l;
            role = r;
            return true;
        }
    return false;
}
}  // namespace

const char* role_suffix(int role) { return role >= 0 && role < kRoleCount ? kSuffix[role] : nullptr; }

const char* part_key(int id) { return id >= 0 && id < kPartCount ? kPartKey[id] : "?"; }

const char* dtype_name(Dtype dt) {
    switch (dt) {
    case Dtype::F8E4M3: return "f8e4m3";
    case Dtype::NVFP4: return "nvfp4";
    case Dtype::BF16: return "bf16";
    }
    return "?";
}

uint64_t TensorEntry::one_bytes(int id) const {
    switch (id) {
    case kA: return code_bytes(dtype, rank, in);
    case kAScale: return (uint64_t) rank * 4;
    case kABlock: return block_bytes(dtype, rank, in);
    case kB: return code_bytes(dtype, out, rank);
    case kBScale: return (uint64_t) out * 4;
    case kBBlock: return block_bytes(dtype, out, rank);
    default: return 0;
    }
}

uint64_t header_bytes(const uint8_t* data, size_t n) {
    if (data == nullptr || n < 16 || std::memcmp(data, kMagic, sizeof kMagic) != 0) return 0;
    return 16 + (uint64_t) u32_at(data + 12);
}

bool parse_header(const uint8_t* data, size_t n, uint64_t file_bytes, FileHeader& out, std::string& err) {
    out = FileHeader{};
    const uint64_t hb = header_bytes(data, n);
    if (hb == 0) {
        err = "not an adapter file (no BSLTLORA magic)";
        return false;
    }
    out.version = u32_at(data + 8);
    if (out.version != kVersion) {
        err = "adapter file version " + std::to_string(out.version) + ", this engine reads " + std::to_string(kVersion);
        return false;
    }
    if (hb > n || hb > file_bytes) {
        err = "the adapter file's header (" + std::to_string(hb) + " bytes) passes its end";
        return false;
    }
    out.data_base = al(hb);
    basalt::core::Json j;
    if (!basalt::core::parse_json((const char*) data + 16, (size_t) (hb - 16), j, err)) {
        err = "the adapter file's header: " + err;
        return false;
    }
    const basalt::core::Json* fmt = j.get("format");
    if (!j.is_object() || fmt == nullptr || !fmt->is_string() || fmt->s != "basalt-lora-v1") {
        err = "the adapter file's header is not basalt-lora-v1";
        return false;
    }
    if (const basalt::core::Json* s = j.get("source"); s != nullptr && s->is_string()) out.source = s->s;
    const basalt::core::Json* ts = j.get("tensors");
    if (ts == nullptr || !ts->is_object() || ts->members.empty()) {
        err = "the adapter file names no tensors";
        return false;
    }
    std::set<std::pair<int64_t, int>> seen;
    for (const auto& [name, t] : ts->members) {
        TensorEntry e;
        e.name = name;
        if (!split_name(name, e.layer, e.role)) {
            err = name + ": not a projection an adapter may carry";
            return false;
        }
        if (!seen.insert({e.layer, e.role}).second) {
            err = name + ": named twice";
            return false;
        }
        if (!t.is_object()) {
            err = name + ": expected an object";
            return false;
        }
        const basalt::core::Json* kind = t.get("kind");
        const bool experts = kind != nullptr && kind->is_string() && kind->s == "experts";
        if (kind == nullptr || !kind->is_string() || (!experts && kind->s != "dense") || experts != role_experts(e.role)) {
            err = name + ": kind must be \"" + std::string(role_experts(e.role) ? "experts" : "dense") + "\"";
            return false;
        }
        if (const basalt::core::Json* dt = t.get("dtype"); dt != nullptr) {
            if (!dt->is_string() || (dt->s != "f8e4m3" && dt->s != "nvfp4" && dt->s != "bf16")) {
                err = name + ": dtype must be \"f8e4m3\", \"nvfp4\" or \"bf16\"";
                return false;
            }
            e.dtype = dt->s == "nvfp4" ? Dtype::NVFP4 : dt->s == "bf16" ? Dtype::BF16 : Dtype::F8E4M3;
        }
        e.rank = int_member(t, "rank");
        e.in = int_member(t, "in");
        e.out = int_member(t, "out");
        e.n_expert = experts ? int_member(t, "n_expert") : 1;
        if (e.rank <= 0 || e.in <= 0 || e.out <= 0 || e.n_expert <= 0 || e.rank > 4096 || e.in > (1 << 20) ||
            e.out > (1 << 20) || e.n_expert > 4096) {
            err = name + ": rank, in, out" + std::string(experts ? " and n_expert" : "") + " must be positive (and sane)";
            return false;
        }
        const bool fp4 = e.dtype == Dtype::NVFP4;
        if (fp4 && (e.in % 16 != 0 || e.rank % 16 != 0)) {   // A's rows are `in` wide, B's `rank`: blocks of 16
            err = name + ": an nvfp4 tensor's in and rank are multiples of 16";
            return false;
        }
        if (!part_of(t, "A", e.a, name, err) || !part_of(t, "A_scale", e.a_scale, name, err) ||
            !part_of(t, "B", e.b, name, err) || !part_of(t, "B_scale", e.b_scale, name, err))
            return false;
        if (fp4 && (!part_of(t, "A_block", e.a_block, name, err) || !part_of(t, "B_block", e.b_block, name, err)))
            return false;
        if (!fp4 && (t.get("A_block") != nullptr || t.get("B_block") != nullptr)) {
            err = name + ": block scales belong to an nvfp4 tensor only";
            return false;
        }
        const uint64_t E = (uint64_t) e.n_expert;
        for (int id = 0; id < kPartCount; ++id) {
            const Part& p = e.part(id);
            const uint64_t want = E * e.one_bytes(id);
            if ((id == kABlock || id == kBBlock) && !fp4) continue;
            if (p.bytes != want) {
                err = name + "." + kPartKey[id] + ": " + std::to_string(p.bytes) + " bytes, its shape holds " +
                      std::to_string(want);
                return false;
            }
            if (p.offset % kAlign != 0) {
                err = name + "." + kPartKey[id] + ": offset " + std::to_string(p.offset) + " is not 256-aligned";
                return false;
            }
            if (p.offset > file_bytes || out.data_base + p.offset > file_bytes ||
                p.bytes > file_bytes - out.data_base - p.offset) {
                err = name + "." + kPartKey[id] + ": passes the file's end";
                return false;
            }
        }
        out.tensors.push_back(std::move(e));
    }
    return true;
}

bool check_dims(const FileHeader& h, const ModelDims& d, std::string& err) {
    for (const TensorEntry& t : h.tensors) {
        if (t.layer < 0 || t.layer >= d.n_layers) {
            err = t.name + ": the model has " + std::to_string(d.n_layers) + " layers";
            return false;
        }
        const bool qsa = (size_t) t.layer < d.qsa.size() && d.qsa[(size_t) t.layer] != 0;
        int64_t in = 0, out = 0;
        int mixer = 0;   // 1: a GDN layer's, 2: an attention layer's, 0: every layer's
        switch (t.role) {
        case kQkv: in = d.embd; out = d.conv; mixer = 1; break;
        case kGateZ: in = d.embd; out = d.value; mixer = 1; break;
        case kAlpha:
        case kBeta: in = d.embd; out = d.v_heads; mixer = 1; break;
        case kSsmOut: in = d.value; out = d.embd; mixer = 1; break;
        case kQ: in = d.embd; out = d.q_out; mixer = 2; break;
        case kK:
        case kV: in = d.embd; out = d.kv_out; mixer = 2; break;
        case kOut: in = d.attn_in; out = d.embd; mixer = 2; break;
        case kShGate:
        case kShUp: in = d.embd; out = d.shared_ff; break;
        case kShDown: in = d.shared_ff; out = d.embd; break;
        case kExpGateUp: in = d.embd; out = 2 * d.ff; break;
        case kExpDown: in = d.ff; out = d.embd; break;
        default: err = t.name + ": unknown role"; return false;
        }
        if ((mixer == 1 && qsa) || (mixer == 2 && !qsa)) {
            err = t.name + ": layer " + std::to_string(t.layer) + " is " + (qsa ? "an attention" : "a GDN") + " layer";
            return false;
        }
        if (t.in != in || t.out != out) {
            err = t.name + ": " + std::to_string(t.out) + " x " + std::to_string(t.in) + ", the model's is " +
                  std::to_string(out) + " x " + std::to_string(in);
            return false;
        }
        if (role_experts(t.role) && (t.n_expert != d.n_expert || d.n_expert <= 0)) {
            err = t.name + ": " + std::to_string(t.n_expert) + " experts, the model has " + std::to_string(d.n_expert);
            return false;
        }
        if (role_experts(t.role) && t.rank > 256) {   // a group's step sizes its work area by the widest rank
            err = t.name + ": an experts' rank above 256";
            return false;
        }
    }
    return true;
}

// ---- the residency plan and its heat

std::vector<char> plan_residency(const std::vector<Unit>& units, const std::vector<double>& heat, int64_t n_expert,
                                 uint64_t budget) {
    std::vector<char> res(units.size(), 0);
    uint64_t used = 0;
    const auto take = [&](size_t i) {
        if (units[i].bytes <= budget - used) {
            res[i] = 1;
            used += units[i].bytes;
        }
    };
    std::vector<size_t> experts;
    for (size_t i = 0; i < units.size(); ++i) {
        if (units[i].expert < 0) take(i);
        else experts.push_back(i);
    }
    const auto heat_of = [&](size_t i) {
        const size_t at = (size_t) (units[i].layer * n_expert + units[i].expert);
        return at < heat.size() ? heat[at] : 0.0;
    };
    std::stable_sort(experts.begin(), experts.end(), [&](size_t a, size_t b) {
        const double ha = heat_of(a), hb = heat_of(b);
        if (ha != hb) return ha > hb;
        if (units[a].layer != units[b].layer) return units[a].layer < units[b].layer;
        return units[a].expert < units[b].expert;
    });
    for (size_t i : experts) take(i);
    return res;
}

bool read_heat(const std::string& path, int64_t n_layers, int64_t n_expert, std::vector<double>& heat, std::string& err) {
    std::ifstream f(path);
    if (!f) {
        err = "cannot open " + path;
        return false;
    }
    std::string magic;
    int version = 0;
    int64_t nl = 0, ne = 0;
    if (!(f >> magic >> version >> nl >> ne) || magic != "basalt-adapter-heat" || version != 1) {
        err = path + " is not a basalt-adapter-heat 1 file";
        return false;
    }
    if (nl != n_layers || ne != n_expert) {
        err = path + " is for " + std::to_string(nl) + " x " + std::to_string(ne) + " experts, the model has " +
              std::to_string(n_layers) + " x " + std::to_string(n_expert);
        return false;
    }
    std::vector<double> h((size_t) (n_layers * n_expert));
    for (double& v : h)
        if (!(f >> v) || !(v >= 0.0)) {
            err = path + ": a count is missing or negative";
            return false;
        }
    heat = std::move(h);
    return true;
}

bool write_heat(const std::string& path, int64_t n_layers, int64_t n_expert, const std::vector<double>& heat,
                std::string& err) {
    if ((int64_t) heat.size() != n_layers * n_expert) {
        err = "the heat table's shape";
        return false;
    }
    const std::string part = path + ".part";
    {
        std::ofstream f(part, std::ios::trunc);
        if (!f) {
            err = "cannot write " + part;
            return false;
        }
        f << "basalt-adapter-heat 1 " << n_layers << " " << n_expert << "\n";
        char num[32];
        for (int64_t l = 0; l < n_layers; ++l) {
            for (int64_t e = 0; e < n_expert; ++e) {
                std::snprintf(num, sizeof num, "%s%.17g", e ? " " : "", heat[(size_t) (l * n_expert + e)]);
                f << num;
            }
            f << "\n";
        }
        if (!f.flush()) {
            err = "cannot write " + part;
            return false;
        }
    }
    std::error_code ec;
    std::filesystem::rename(part, path, ec);
    if (ec) {
        err = "cannot rename " + part + ": " + ec.message();
        return false;
    }
    return true;
}

std::vector<double> heat_from_profile(const std::vector<std::pair<int32_t, int32_t>>& ranked, int64_t n_layers,
                                      int64_t n_expert) {
    std::vector<double> h((size_t) (n_layers * n_expert), 0.0);
    const double n = (double) ranked.size();
    for (size_t r = 0; r < ranked.size(); ++r) {
        const auto [l, e] = ranked[r];
        if (l < 0 || l >= n_layers || e < 0 || e >= n_expert) continue;
        double& v = h[(size_t) (l * n_expert + e)];
        v = std::max(v, (n - (double) r) / n);
    }
    return h;
}

}  // namespace basalt::prefill::lora
