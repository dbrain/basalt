// include/basalt/models/qwen4exp/prefill/clef_head.hpp - Clef-2's joint schema head on the GPU: one logit per option
// of every schema question, from the final hidden rows of an adapter read (Cloudflare's JointSchemaHead in FP32 semantics).
//
// A read of a joint prompt leaves N final hidden rows (after the model's last RMSNorm) on the device.  The head
// normalizes them, projects them to a 1024-wide memory, lets each option's query attend over that memory in two evidence
// layers, builds one field per question and runs four decoder layers (self-attention among the fields, cross-attention
// over the memory), then scores every option against its field.  The work over N rows runs on the tensor cores in BF16
// with FP32 accumulation (the hidden rows' projection to the memory and the memory's keys and values per attention
// layer); the work over the few option and field rows runs in FP32 against the BF16 weights, which is the reference's
// own arithmetic.  The rounding of the N-row activations to BF16 moves a logit by under 1e-3 on Clef-2's fixtures.
//
// The head's directory holds joint_head.safetensors (BF16), joint_head_config.json and lm_head.bf16, the backbone's
// output embedding as raw BF16 rows [vocab][hidden]: only the rows of option tokens are read (mapped, gathered per
// request on the host and averaged there), so the 1 GB table never reaches the device.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::core {
struct Json;
}

namespace basalt::prefill {

/// The most options a question of a request may have (the engine refuses more; the head itself takes more).
constexpr int kClefMaxOptions = 64;

/// [begin, end) of prompt rows.
struct ClefSpan {
    int32_t begin = 0, end = 0;
};

/// One schema field: its type (0 noul, 1 choice, 2 score; the head's type embedding), the rows of its instruction text
/// and those of each allowed option's text, in the order the logits come back.
struct ClefQuestion {
    int type = 0;
    ClefSpan span;
    std::vector<ClefSpan> options;
};

struct ClefSpec {
    std::vector<ClefQuestion> questions;
    int64_t option_count() const;
};

/// Parses {"questions": [{"type": t, "span": [a, b], "options": [[a, b], ...]}, ...]} (the spans encode() reports).
/// Shape and types only; `check_clef_spec` checks the spans against a read.
bool parse_clef_spec(const char* text, size_t n, ClefSpec& out, std::string& err);
/// The same from an already parsed document (an object with a "questions" member).
bool clef_spec_from_json(const basalt::core::Json& doc, ClefSpec& out, std::string& err);
/// Every question has a type the head knows and at least one option, and every span is non-empty and inside [0, rows).
bool check_clef_spec(const ClefSpec& spec, int64_t rows, std::string& err);

/// joint_head_config.json.  "dropout" is read past (inference).
struct ClefConfig {
    int64_t hidden = 0, width = 0, heads = 0, feedforward = 0, routing_layers = 0, layers = 0;
};
bool parse_clef_config(const char* text, size_t n, ClefConfig& out, std::string& err);

class ClefHead {
public:
    ~ClefHead();
    ClefHead(const ClefHead&) = delete;
    ClefHead& operator=(const ClefHead&) = delete;

    /// Reads the head in `dir` and uploads its weights to `device` (which becomes current).  nullptr with `err`
    /// on a missing or malformed file, a tensor of the wrong shape or type, or a failed allocation.
    static std::unique_ptr<ClefHead> load(const std::string& dir, int device, std::string& err);

    const ClefConfig& config() const { return cfg_; }
    int64_t vocab() const { return vocab_; }
    size_t weight_bytes() const { return weight_bytes_; }
    /// The device scratch a read of `rows` rows with `options` options over `questions` fields takes (it is kept and
    /// grown, never shrunk; `release_workspace` returns it).
    size_t workspace_bytes(int64_t rows, int64_t questions, int64_t options) const;
    bool reserve(int64_t rows, int64_t questions, int64_t options, std::string& err);
    void release_workspace();
    /// At load: the workspace for reads of up to `rows` rows, `questions` fields and `options` options reserved before
    /// the card's free memory is shared out, then one read of `warm_rows` dummy rows, so the first request does not pay
    /// for loading the head's kernels and cuBLAS's.  A bigger read grows the workspace; `trim` goes back to this one.
    bool prepare(int64_t rows, int64_t questions, int64_t options, int64_t warm_rows, std::string& err);
    bool trim(std::string& err);

    /// The logits of every question's options (`logits[q][o]`, the order of `spec`).  `hidden`: the read's final
    /// hidden rows [rows][hidden] FP32 on this head's device, untouched; `ids`: the read's `rows` token ids on the
    /// host.  Runs on `stream` and returns once the logits are on the host; the head's buffers are its own, so reads
    /// must not overlap.  False with `err` on a spec that fails `check_clef_spec`, an option token outside the
    /// vocabulary, or a CUDA or cuBLAS failure.  `begin`, `add_rows` over all rows and `finish`.
    bool run(cudaStream_t stream, const float* hidden, int64_t rows, const int32_t* ids, const ClefSpec& spec,
             std::vector<std::vector<float>>& logits, std::string& err);

    /// `run` for a read whose hidden rows arrive in chunks, as the prompt path makes them: `begin` takes the spec, the
    /// row count and the ids (checked, uploaded with the option tokens' lexical rows); `add_rows` each chunk in order,
    /// rows [row0, row0 + n) FP32 on the device, which reduces them into the memory and the span means, so the chunk's
    /// buffer may be overwritten by work queued after it on `stream`; `finish` the rest, once every row is in.  One
    /// stream for the three.  A failed call ends the read (begin again).
    bool begin(cudaStream_t stream, int64_t rows, const int32_t* ids, const ClefSpec& spec, std::string& err);
    bool add_rows(cudaStream_t stream, const float* hidden, int64_t row0, int64_t n, std::string& err);
    bool finish(cudaStream_t stream, std::vector<std::vector<float>>& logits, std::string& err);

    struct Weights;   // device pointers into the uploaded tensors (clef_head.cu)
    struct Scratch;   // the device workspace, its pinned staging and the read in progress
    struct Pass;      // one call's launches

private:
    ClefHead();
    bool lexical_rows(const int32_t* ids, const ClefSpec& spec, float* out, std::string& err) const;

    ClefConfig cfg_;
    int device_ = 0;
    int64_t vocab_ = 0;
    size_t weight_bytes_ = 0;
    int64_t base_rows_ = 0, base_questions_ = 0, base_options_ = 0;   ///< prepare's workspace
    float prior_scale_ = 0, joint_scale_ = 0, gate_ = 0;   ///< exp(min(s, log 100)) and the residual gate's sigmoid
    std::unique_ptr<Weights> w_;
    std::unique_ptr<Scratch> s_;
    struct Embed;
    std::unique_ptr<Embed> embed_;   ///< the mapped lm_head rows
    void* blas_ = nullptr;           ///< cublasHandle_t
};

/// The engine's head (--clef-head), loaded with the model; null when there is none.
ClefHead* clef_head();
void set_clef_head(std::unique_ptr<ClefHead> head);

}  // namespace basalt::prefill