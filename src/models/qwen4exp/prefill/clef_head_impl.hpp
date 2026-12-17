// src/models/qwen4exp/prefill/clef_head_impl.hpp - what clef_head_load.cpp (the weights' upload, the workspace) and
// clef_head.cu (the forward pass) share: the device tensors, the workspace's layout and the head's constants.
#pragma once

#include "basalt/models/qwen4exp/prefill/clef_head.hpp"
#include "basalt/platform/mapped_file.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace basalt::prefill {

namespace clef_impl {
using bf16 = __nv_bfloat16;
constexpr int64_t kAlign = 256;   // bytes, every tensor and workspace region
// the FP32 products' K step (thin_kernel): every width of the head is some product's K, so a multiple of it
constexpr int kThinK = 256;
inline int64_t align_up(int64_t v) { return (v + kAlign - 1) / kAlign * kAlign; }
}  // namespace clef_impl

using clef_impl::bf16;
using clef_impl::align_up;

struct ClefHead::Weights {
    void* base = nullptr;   // one allocation holding every tensor
    struct Attn {
        const bf16 *in_w, *in_b, *out_w, *out_b;   // in_proj [3W][W] (q, k, v rows) and its bias; out_proj
    };
    struct Evidence {
        Attn attn;
        const bf16 *memory_norm_w, *memory_norm_b, *query_norm_w, *query_norm_b, *ff_norm_w, *ff_norm_b;
        const bf16 *ff0_w, *ff0_b, *ff3_w, *ff3_b;
    };
    struct Decoder {
        Attn self, cross;
        const bf16 *norm1_w, *norm1_b, *norm2_w, *norm2_b, *norm3_w, *norm3_b;
        const bf16 *lin1_w, *lin1_b, *lin2_w, *lin2_b;
    };
    const bf16 *hidden_norm_w, *hidden_norm_b, *memory_proj;
    const bf16 *opt_context, *opt_lexical, *opt_question, *question_proj, *global_proj;
    const bf16 *summary_norm_w, *summary_norm_b, *type_emb, *field_norm_w, *field_norm_b, *option_norm_w, *option_norm_b;
    const bf16 *scorer0_w, *scorer0_b, *scorer3_w, *scorer3_b;
    std::vector<Evidence> evidence;
    std::vector<Decoder> decoder;
};

struct ClefHead::Embed {
    platform::MappedFile file;
};

// The workspace: regions of one device allocation and one pinned host buffer, laid out for capacities of rows, questions
// and options.
struct ClefHead::Scratch {
    struct Layout {
        int64_t rows = 0, questions = 0, options = 0;
        // device byte offsets
        int64_t memory, mx, kv, scores, means, lex, r, x, qb, ob, hb, base, fields, g, feats, partial, logits;
        int64_t spans, question_of, first, type, total;
        // pinned: the ints (spans, question_of, first, type), then the lexical rows, then the logits
        int64_t h_ints, h_lex, h_logits, h_total;
    };
    static Layout layout(const ClefConfig& c, int64_t rows, int64_t questions, int64_t options) {
        Layout L;
        L.rows = rows;
        L.questions = questions;
        L.options = options;
        const int64_t W = c.width, Dh = c.hidden, F = c.feedforward;
        const int64_t R = std::max(questions, options), nspan = questions + options + 1;
        int64_t at = 0;
        const auto take = [&](int64_t bytes) {
            const int64_t o = at;
            at += align_up(std::max<int64_t>(bytes, 1));
            return o;
        };
        L.memory = take(rows * W * 4);
        L.mx = take(rows * W * 2);
        L.kv = take(rows * std::max(2 * W * 4, Dh * 2));   // also a chunk's BF16 LayerNormed hidden rows, before K/V
        L.scores = take(c.heads * R * std::max(rows, questions) * 4);
        L.means = take(nspan * Dh * 4);
        L.lex = take(options * Dh * 4);
        L.r = take(options * W * 4);
        L.x = take(R * W * 4);
        L.qb = take(R * 3 * W * 4);
        L.ob = take(R * W * 4);
        L.hb = take(R * std::max(F, W) * 4);
        L.base = take(questions * W * 4);
        L.fields = take(questions * W * 4);
        L.g = take(W * 4);
        L.feats = take(options * 4 * W * 4);
        L.partial = take(options * 4);
        L.logits = take(options * 4);
        L.spans = take(nspan * 8);
        L.question_of = take(options * 4);
        L.first = take((questions + 1) * 4);
        L.type = take(questions * 4);
        L.total = at;
        L.h_ints = 0;
        L.h_lex = align_up(L.total - L.spans);   // the int regions keep their device spacing, one copy moves them all
        L.h_logits = L.h_lex + align_up(options * Dh * 4);
        L.h_total = L.h_logits + align_up(options * 4);
        return L;
    }
    Layout cap{};
    // the read begun and not yet finished
    bool open = false;
    int64_t rows = 0, next = 0, questions = 0, options = 0;
    int widest = 0;
    uint8_t* dev = nullptr;
    uint8_t* host = nullptr;   // pinned
    ~Scratch() { free(); }
    void free() {
        if (dev != nullptr) cudaFree(dev);
        if (host != nullptr) cudaFreeHost(host);
        dev = nullptr;
        host = nullptr;
        cap = Layout{};
        open = false;
    }
    template <class T> T* d(int64_t off) const { return reinterpret_cast<T*>(dev + off); }
    template <class T> T* h(int64_t off) const { return reinterpret_cast<T*>(host + off); }
};

}  // namespace basalt::prefill
