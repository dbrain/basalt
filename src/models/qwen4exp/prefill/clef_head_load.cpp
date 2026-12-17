// src/models/qwen4exp/prefill/clef_head_load.cpp - Clef-2's head on the host side of the device: its files read and its
// weights uploaded, the per-read workspace, the warm-up read and the option tokens' lexical rows.
#include "clef_head_impl.hpp"

#include "basalt/core/model_file.hpp"

#include <cublas_v2.h>

#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>

namespace basalt::prefill {

namespace {

using clef_impl::kThinK;

float bf16_bits_to_float(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

bool read_text(const std::string& path, std::string& out, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot open " + path;
        return false;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

}  // namespace

ClefHead::ClefHead() : s_(std::make_unique<Scratch>()), embed_(std::make_unique<Embed>()) {}

ClefHead::~ClefHead() {
    if (blas_ != nullptr) cublasDestroy(static_cast<cublasHandle_t>(blas_));
    if (w_ && w_->base != nullptr) cudaFree(w_->base);
}

std::unique_ptr<ClefHead> ClefHead::load(const std::string& dir, int device, std::string& err) {
    std::unique_ptr<ClefHead> h(new ClefHead());
    std::string text;
    if (!read_text(dir + "/joint_head_config.json", text, err) || !parse_clef_config(text.data(), text.size(), h->cfg_, err))
        return nullptr;
    const ClefConfig& c = h->cfg_;
    // the FP32 products step K by kThinK, and every width is some product's K
    for (const int64_t k : {c.hidden, c.width, c.feedforward})
        if (k % kThinK != 0) {
            err = "clef head: widths must be multiples of " + std::to_string(kThinK) + " (hidden " +
                  std::to_string(c.hidden) + ", width " + std::to_string(c.width) + ", feedforward " +
                  std::to_string(c.feedforward) + ")";
            return nullptr;
        }

    const std::string st_path = dir + "/joint_head.safetensors";
    auto st = platform::MappedFile::open_ro(st_path, &err);
    if (!st) return nullptr;
    const uint8_t* p = st->data();
    uint64_t hlen = 0;
    if (st->size() >= 8) std::memcpy(&hlen, p, 8);
    if (st->size() < 8 || hlen > st->size() - 8) {
        err = st_path + ": not a safetensors file";
        return nullptr;
    }
    core::Json hdr;
    if (!core::parse_json(reinterpret_cast<const char*>(p) + 8, hlen, hdr, err) || !hdr.is_object()) {
        err = st_path + ": header: " + (err.empty() ? "expected an object" : err);
        return nullptr;
    }
    const uint8_t* data = p + 8 + hlen;
    const uint64_t data_bytes = st->size() - 8 - hlen;

    // name -> (bytes in the file, the expected shape); placed in one device allocation in name order
    struct Want {
        std::vector<int64_t> shape;
        const uint8_t* src = nullptr;
        int64_t bytes = 0, offset = 0;
    };
    std::map<std::string, Want> want;
    const int64_t W = c.width, Dh = c.hidden, F = c.feedforward;
    const auto need = [&](const std::string& name, std::vector<int64_t> shape) { want[name].shape = std::move(shape); };
    need("hidden_norm.weight", {Dh});
    need("hidden_norm.bias", {Dh});
    for (const char* n : {"memory_projection", "option_context_projection", "option_lexical_projection",
                          "option_question_projection", "question_projection", "global_projection"})
        need(std::string(n) + ".weight", {W, Dh});
    for (const char* n : {"option_summary_norm", "field_norm", "option_norm"}) {
        need(std::string(n) + ".weight", {W});
        need(std::string(n) + ".bias", {W});
    }
    need("type_embedding.weight", {3, W});
    need("residual_scorer.0.weight", {W, 4 * W});
    need("residual_scorer.0.bias", {W});
    need("residual_scorer.3.weight", {1, W});
    need("residual_scorer.3.bias", {1});
    for (const char* n : {"prior_logit_scale", "joint_logit_scale", "residual_gate"}) need(n, {});
    const auto need_attn = [&](const std::string& p) {
        need(p + ".in_proj_weight", {3 * W, W});
        need(p + ".in_proj_bias", {3 * W});
        need(p + ".out_proj.weight", {W, W});
        need(p + ".out_proj.bias", {W});
    };
    const auto need_ffn = [&](const std::string& a, const std::string& b) {
        need(a + ".weight", {F, W});
        need(a + ".bias", {F});
        need(b + ".weight", {W, F});
        need(b + ".bias", {W});
    };
    for (int64_t i = 0; i < c.routing_layers; ++i) {
        const std::string pre = "evidence_layers." + std::to_string(i);
        need_attn(pre + ".attention");
        for (const char* n : {"memory_norm", "query_norm", "feedforward_norm"}) {
            need(pre + "." + n + ".weight", {W});
            need(pre + "." + n + ".bias", {W});
        }
        need_ffn(pre + ".feedforward.0", pre + ".feedforward.3");
    }
    for (int64_t i = 0; i < c.layers; ++i) {
        const std::string pre = "layers." + std::to_string(i);
        need_attn(pre + ".self_attn");
        need_attn(pre + ".multihead_attn");
        for (const char* n : {"norm1", "norm2", "norm3"}) {
            need(pre + "." + n + ".weight", {W});
            need(pre + "." + n + ".bias", {W});
        }
        need_ffn(pre + ".linear1", pre + ".linear2");
    }

    int64_t total = 0;
    for (auto& [name, wt] : want) {
        const core::Json* t = hdr.get(name);
        if (t == nullptr || !t->is_object()) {
            err = st_path + ": no tensor " + name;
            return nullptr;
        }
        const core::Json* dt = t->get("dtype");
        const core::Json* sh = t->get("shape");
        const core::Json* off = t->get("data_offsets");
        if (dt == nullptr || !dt->is_string() || dt->s != "BF16") {
            err = st_path + ": " + name + ": expected BF16";
            return nullptr;
        }
        bool ok = sh != nullptr && sh->is_array() && sh->items.size() == wt.shape.size();
        int64_t elems = 1;
        for (size_t i = 0; ok && i < wt.shape.size(); ++i) {
            ok = sh->items[i].type == core::Json::Type::Int && (int64_t) sh->items[i].u == wt.shape[i] && !sh->items[i].neg;
            elems *= wt.shape[i];
        }
        if (!ok) {
            std::string s;
            for (const int64_t d : wt.shape) s += (s.empty() ? "" : ", ") + std::to_string(d);
            err = st_path + ": " + name + ": expected shape [" + s + "]";
            return nullptr;
        }
        if (off == nullptr || !off->is_array() || off->items.size() != 2 ||
            off->items[0].type != core::Json::Type::Int || off->items[1].type != core::Json::Type::Int ||
            off->items[0].neg || off->items[1].neg || off->items[0].u > off->items[1].u ||
            off->items[1].u > data_bytes || off->items[1].u - off->items[0].u != (uint64_t) elems * 2) {
            err = st_path + ": " + name + ": data_offsets do not hold its shape";
            return nullptr;
        }
        wt.src = data + off->items[0].u;
        wt.bytes = elems * 2;
        wt.offset = total;
        total += align_up(wt.bytes);
    }

    const auto scalar = [&](const char* name) {
        uint16_t b;
        std::memcpy(&b, want[name].src, 2);
        return bf16_bits_to_float(b);
    };
    const float log100 = std::log(100.0f);
    h->prior_scale_ = std::exp(std::min(scalar("prior_logit_scale"), log100));
    h->joint_scale_ = std::exp(std::min(scalar("joint_logit_scale"), log100));
    h->gate_ = 1.0f / (1.0f + std::exp(-scalar("residual_gate")));

    const std::string emb_path = dir + "/lm_head.bf16";
    auto emb = platform::MappedFile::open_ro(emb_path, &err);
    if (!emb) return nullptr;
    if (emb->size() == 0 || emb->size() % (uint64_t) (Dh * 2) != 0) {
        err = emb_path + ": " + std::to_string(emb->size()) + " bytes, not whole BF16 rows of " + std::to_string(Dh);
        return nullptr;
    }
    h->vocab_ = (int64_t) (emb->size() / (uint64_t) (Dh * 2));
    h->embed_->file = std::move(*emb);

    h->device_ = device;
    cudaError_t ce = cudaSetDevice(device);
    void* base = nullptr;
    if (ce == cudaSuccess) ce = cudaMalloc(&base, (size_t) total);
    if (ce != cudaSuccess) {
        err = std::string("clef head: device memory for the weights (") + std::to_string(total >> 20) + " MiB): " +
              cudaGetErrorString(ce);
        return nullptr;
    }
    h->w_ = std::make_unique<Weights>();
    h->w_->base = base;
    h->weight_bytes_ = (size_t) total;
    for (const auto& [name, wt] : want) {
        ce = cudaMemcpy(static_cast<uint8_t*>(base) + wt.offset, wt.src, (size_t) wt.bytes, cudaMemcpyHostToDevice);
        if (ce != cudaSuccess) {
            err = "clef head: upload of " + name + ": " + cudaGetErrorString(ce);
            return nullptr;
        }
    }
    const auto at = [&](const std::string& name) {
        return reinterpret_cast<const bf16*>(static_cast<uint8_t*>(base) + want.at(name).offset);
    };
    Weights& w = *h->w_;
    w.hidden_norm_w = at("hidden_norm.weight");
    w.hidden_norm_b = at("hidden_norm.bias");
    w.memory_proj = at("memory_projection.weight");
    w.opt_context = at("option_context_projection.weight");
    w.opt_lexical = at("option_lexical_projection.weight");
    w.opt_question = at("option_question_projection.weight");
    w.question_proj = at("question_projection.weight");
    w.global_proj = at("global_projection.weight");
    w.summary_norm_w = at("option_summary_norm.weight");
    w.summary_norm_b = at("option_summary_norm.bias");
    w.type_emb = at("type_embedding.weight");
    w.field_norm_w = at("field_norm.weight");
    w.field_norm_b = at("field_norm.bias");
    w.option_norm_w = at("option_norm.weight");
    w.option_norm_b = at("option_norm.bias");
    w.scorer0_w = at("residual_scorer.0.weight");
    w.scorer0_b = at("residual_scorer.0.bias");
    w.scorer3_w = at("residual_scorer.3.weight");
    w.scorer3_b = at("residual_scorer.3.bias");
    const auto attn = [&](const std::string& p) {
        return Weights::Attn{at(p + ".in_proj_weight"), at(p + ".in_proj_bias"), at(p + ".out_proj.weight"),
                             at(p + ".out_proj.bias")};
    };
    for (int64_t i = 0; i < c.routing_layers; ++i) {
        const std::string pre = "evidence_layers." + std::to_string(i);
        w.evidence.push_back({attn(pre + ".attention"), at(pre + ".memory_norm.weight"), at(pre + ".memory_norm.bias"),
                              at(pre + ".query_norm.weight"), at(pre + ".query_norm.bias"),
                              at(pre + ".feedforward_norm.weight"), at(pre + ".feedforward_norm.bias"),
                              at(pre + ".feedforward.0.weight"), at(pre + ".feedforward.0.bias"),
                              at(pre + ".feedforward.3.weight"), at(pre + ".feedforward.3.bias")});
    }
    for (int64_t i = 0; i < c.layers; ++i) {
        const std::string pre = "layers." + std::to_string(i);
        w.decoder.push_back({attn(pre + ".self_attn"), attn(pre + ".multihead_attn"), at(pre + ".norm1.weight"),
                             at(pre + ".norm1.bias"), at(pre + ".norm2.weight"), at(pre + ".norm2.bias"),
                             at(pre + ".norm3.weight"), at(pre + ".norm3.bias"), at(pre + ".linear1.weight"),
                             at(pre + ".linear1.bias"), at(pre + ".linear2.weight"), at(pre + ".linear2.bias")});
    }

    cublasHandle_t blas = nullptr;
    if (cublasCreate(&blas) != CUBLAS_STATUS_SUCCESS) {
        err = "clef head: cublasCreate failed";
        return nullptr;
    }
    h->blas_ = blas;
    return h;
}

size_t ClefHead::workspace_bytes(int64_t rows, int64_t questions, int64_t options) const {
    const Scratch::Layout L = Scratch::layout(cfg_, rows, questions, options);
    return (size_t) (L.total + L.h_total);
}

bool ClefHead::reserve(int64_t rows, int64_t questions, int64_t options, std::string& err) {
    const Scratch::Layout& c = s_->cap;
    if (s_->dev != nullptr && rows <= c.rows && questions <= c.questions && options <= c.options) return true;
    const Scratch::Layout L = Scratch::layout(cfg_, std::max(rows, c.rows), std::max(questions, c.questions),
                                              std::max(options, c.options));
    s_->free();
    cudaError_t ce = cudaMalloc((void**) &s_->dev, (size_t) L.total);
    if (ce == cudaSuccess) ce = cudaMallocHost((void**) &s_->host, (size_t) L.h_total);
    if (ce != cudaSuccess) {
        s_->free();
        err = "clef head: workspace for " + std::to_string(L.rows) + " rows (" + std::to_string(L.total >> 20) +
              " MiB): " + cudaGetErrorString(ce);
        return false;
    }
    s_->cap = L;
    return true;
}

void ClefHead::release_workspace() { s_->free(); }

bool ClefHead::prepare(int64_t rows, int64_t questions, int64_t options, int64_t warm_rows, std::string& err) {
    if (cudaSetDevice(device_) != cudaSuccess) {
        err = std::string("clef head: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    rows = std::max<int64_t>(rows, 8);
    questions = std::max<int64_t>(questions, 1);
    options = std::max<int64_t>(options, 2);
    warm_rows = std::min(std::max<int64_t>(warm_rows, 8), rows);
    if (!reserve(rows, questions, options, err)) return false;
    base_rows_ = rows;
    base_questions_ = questions;
    base_options_ = options;
    // one choice of two one-token options over zero rows: every kernel and GEMM shape class of a read runs once
    ClefSpec spec;
    ClefQuestion q;
    q.type = 1;
    q.span = ClefSpan{0, 2};
    q.options = {ClefSpan{2, 3}, ClefSpan{3, 4}};
    spec.questions.push_back(q);
    const std::vector<int32_t> ids((size_t) warm_rows, 0);
    const size_t bytes = (size_t) (warm_rows * cfg_.hidden) * sizeof(float);
    float* hidden = nullptr;
    cudaStream_t st = nullptr;
    cudaError_t ce = cudaMalloc((void**) &hidden, bytes);
    if (ce == cudaSuccess) ce = cudaMemset(hidden, 0, bytes);
    if (ce == cudaSuccess) ce = cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
    bool ok = ce == cudaSuccess;
    if (!ok) err = std::string("clef head: the warm-up read: ") + cudaGetErrorString(ce);
    std::vector<std::vector<float>> logits;
    if (ok) ok = run(st, hidden, warm_rows, ids.data(), spec, logits, err);
    if (st != nullptr) cudaStreamDestroy(st);
    if (hidden != nullptr) cudaFree(hidden);
    (void) cudaGetLastError();
    return ok;
}

bool ClefHead::trim(std::string& err) {
    const Scratch::Layout& c = s_->cap;
    if (base_rows_ == 0 || s_->dev == nullptr ||
        (c.rows <= base_rows_ && c.questions <= base_questions_ && c.options <= base_options_))
        return true;
    s_->free();
    return reserve(base_rows_, base_questions_, base_options_, err);
}

bool ClefHead::lexical_rows(const int32_t* ids, const ClefSpec& spec, float* out, std::string& err) const {
    const int64_t Dh = cfg_.hidden;
    const uint16_t* table = reinterpret_cast<const uint16_t*>(embed_->file.data());
    int64_t o = 0;
    for (const ClefQuestion& q : spec.questions)
        for (const ClefSpan& sp : q.options) {
            float* row = out + o++ * Dh;
            std::fill(row, row + Dh, 0.0f);
            for (int32_t t = sp.begin; t < sp.end; ++t) {
                const int32_t id = ids[t];
                if (id < 0 || id >= vocab_) {
                    err = "clef head: token " + std::to_string(id) + " at row " + std::to_string(t) +
                          " is outside the vocabulary of " + std::to_string(vocab_);
                    return false;
                }
                const uint16_t* e = table + (int64_t) id * Dh;
                for (int64_t i = 0; i < Dh; ++i) row[i] += bf16_bits_to_float(e[i]);
            }
            const float n = (float) (sp.end - sp.begin);
            for (int64_t i = 0; i < Dh; ++i) row[i] /= n;
        }
    return true;
}

}  // namespace basalt::prefill
