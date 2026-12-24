// include/basalt/models/qwen4exp/prefill/lora.hpp - a LoRA adapter on the prompt path's projections (Clef-2's decision
// adapter, the file lora_file.hpp describes) loaded for the engine's reads: a share of its factors resident on the card
// (chosen by heat), the rest page-locked on the host and staged per layer through a ring of slots, and the products
// that add y += B (A x) to a projection's output rows.  Only reads that ask for it run it (Prefill::set_adapter_read);
// every other read and every decode window never touches it.
#pragma once

#include "basalt/models/qwen4exp/prefill/lora_file.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace basalt::prefill::lora {

/// One matrix pair's device parts (a dense tensor's, or one routed expert's), valid between begin_layer(layer) and
/// end_layer(layer) when streamed.
struct Factor {
    const uint8_t* a = nullptr;
    const uint8_t* a_block = nullptr;
    const float* a_scale = nullptr;
    const uint8_t* b = nullptr;
    const uint8_t* b_block = nullptr;
    const float* b_scale = nullptr;
    Dtype dtype = Dtype::F8E4M3;
    int64_t rank = 0, in = 0, out = 0;
    bool ok() const { return a != nullptr; }
};

/// GPU time of an adapter read's phases, summed over its layers and chunks: CUDA events on the prompt stream, never a
/// sync of their own (collect once the stream is idle).
enum Phase : int { kLayers, kDequant, kDown, kUp, kXBegin, kXSwiglu, kXDown, kCopyWait, kHidden, kPhaseCount };
class Timer {
public:
    Timer() = default;
    Timer(const Timer&) = delete;
    Timer& operator=(const Timer&) = delete;
    /// Starts a read's timing (`on`), or turns it off; either way the spans recorded so far are dropped.
    void reset(bool on);
    bool on() const { return on_; }
    void begin(Phase p, cudaStream_t s);
    void end(Phase p, cudaStream_t s);
    /// The phases' sums in ms (every recorded event must have completed); false when an event's read failed.
    bool collect(double ms[kPhaseCount]);

private:
    int record(cudaStream_t s);
    bool on_ = false;
    std::vector<cudaEvent_t> pool_;   // created as needed, kept for the next read
    size_t used_ = 0;
    int open_[kPhaseCount] = {};
    struct Span {
        Phase p;
        int a, b;
    };
    std::vector<Span> spans_;
};
/// The process's timer of adapter reads (the prompt path on the main card).
Timer& read_timer();

/// --adapter's settings.
struct LoadOptions {
    int64_t max_tokens = 8192;      ///< --clef-adapter-chunk: the longest chunk an adapter read runs
    uint64_t vram_bytes = 0;        ///< --clef-adapter-vram-mib: the factors kept on the card
    std::string heat_path;          ///< --clef-adapter-heat: read at load, written at exit
    std::vector<std::pair<int32_t, int32_t>> seed;   ///< the expert profile's ranking: the heat when the file is absent
    int ring = 3;                   ///< staging slots: a layer computes while the next ring - 1 upload
};

/// Element types of the products' rows.
enum class Elem { F16, BF16, F32 };
inline size_t elem_bytes(Elem t) { return t == Elem::F32 ? 4 : 2; }

/// One output of a dense delta: role `role`'s rows of Y (`ldy` elements apart, 0: the tensor's out width).
struct DenseOut {
    int role = -1;
    void* y = nullptr;
    Elem yt = Elem::BF16;
    int64_t ldy = 0;
};
/// A run of at most kTileRows rows of one routed expert: rows [row0, row0 + rows) of GU, H and Dm (absolute), `q` the
/// expert's place in its MMQ group (where the group keeps its tail scales), or -1 for rows the CPU computes.
struct ExpertTile {
    int32_t expert = 0, row0 = 0, rows = 0, q = 0;
};
/// A routed expert's rows in a layer, as experts_begin takes them: [row0, row0 + rows), `q` as ExpertTile's.
struct ExpertRun {
    int32_t expert = 0, row0 = 0, rows = 0, q = 0;
};
constexpr int kTileRows = 32;
/// One routed expert's matrix pair on the card, as the routed products' table holds it (null `a`: none).
struct ExpertFactors {
    const uint8_t* a = nullptr;
    const uint8_t* a_block = nullptr;
    const float* a_scale = nullptr;
    const uint8_t* b = nullptr;
    const uint8_t* b_block = nullptr;
    const float* b_scale = nullptr;
};

/// The loaded adapter.  On the card: the resident factors, `ring` staging slots of the largest layer's streamed bytes
/// (layer l in slot l % ring, the next layers' uploads on a copy stream of their own while l computes), a work area a
/// projection's factors are dequantized into right before their products, the products' scratch for `max_tokens`
/// tokens, and a cuBLAS handle with its workspace.  In page-locked host memory: the streamed factors, each layer's in one
/// run, so a layer's upload is one copy.  One per process, on the card that loaded it (the main card).
class Adapter {
public:
    Adapter() = default;
    Adapter(const Adapter&) = delete;
    Adapter& operator=(const Adapter&) = delete;
    /// Reads `path` and checks it against `d`; allocates everything it holds (call before the expert cache is sized).
    bool load(const std::string& path, const ModelDims& d, const LoadOptions& o, std::string& err);
    bool loaded() const { return loaded_; }
    /// The longest chunk a read with the adapter may run.
    int64_t max_tokens() const { return max_tokens_; }
    uint64_t host_bytes() const { return host_bytes_; }
    uint64_t device_bytes() const { return device_bytes_; }
    uint64_t resident_bytes() const { return resident_bytes_; }
    uint64_t streamed_bytes_per_read() const { return stream_total_; }
    size_t tensor_count() const { return n_tensors_; }
    int64_t resident_experts() const { return resident_experts_; }
    int64_t expert_units() const { return expert_units_; }
    /// What the reads so far staged, and the routed rows they counted (the heat).
    uint64_t streamed_bytes() const { return streamed_; }
    double heat_rows() const { return heat_rows_; }
    /// The heat (routed rows per layer and expert, as loaded plus this run's) to --clef-adapter-heat; true without one.
    bool save_heat(std::string& err) const;
    /// Layer `layer`'s tensor `role` (expert `expert` of an experts' tensor) on the card; !ok(): none.
    Factor factor(int64_t layer, int role, int64_t expert = 0) const;
    /// Before layer `layer`'s kernels on `cs`: its streamed factors are queued into their slot (unless the slot holds
    /// them), and so are the next ring - 1 layers' below `end`, each after the kernels that last read its slot; `cs`
    /// waits for layer `layer`'s (timed as kCopyWait).
    bool begin_layer(int64_t layer, int64_t end, cudaStream_t cs, std::string& err);
    /// After layer `layer`'s last kernel on `cs`: its slot may be written again.
    void end_layer(int64_t layer, cudaStream_t cs);
    /// A chunk of an adapter read starts on `cs` (the products' cuBLAS handle is bound to it).
    bool begin_chunk(cudaStream_t cs, std::string& err);

    /// The deltas of the dense `outs` of layer `layer`, which all read the T rows X (`ldx` elements apart): their A
    /// factors stacked into one product over X, then each B into its rows.  Roles the adapter lacks are skipped.
    bool dense(int64_t layer, const void* X, Elem xt, int64_t ldx, int64_t T, const DenseOut* outs, int n_outs,
               cudaStream_t cs, std::string& err);
    /// A layer's routed deltas, in three steps around its MMQ groups (the model's widths N = embd, FF = ff); the factors
    /// are read where they are (E4M3, NVFP4 or BF16 codes), never expanded.
    ///   begin:   after the routing, before the first group: the layer's `runs` (host; the GPU's in walk order, run j for
    ///            order[j], then the CPU's, q -1), the gate/up down products of every row from its token's row of X
    ///            (FP16 [tokens][N], row -> token `src`, device); a CPU row's whole gate/up delta (unscaled: the CPU's
    ///            products carry their tail scales) into its GU row, for the host;
    ///   swiglu:  in place of the SwiGLU of the group order[j0, j1) (mmq::swiglu's, after its gate/up product): H (FP32
    ///            [rows][FF]) from GU (FP32 [rows][2 FF]) with the up products added to the tail-scaled gate and up
    ///            values, the group's tail scales `tail` (device, {s_gate, s_up, s_down, -} per place in the group;
    ///            null: none);
    ///   down:    after the layer's last group, every row's H in place (a CPU row's its SwiGLU rows): H (FP32 [rows][FF],
    ///            s_down folded into the GPU's rows when their groups had tails) through down's factors, added into Dm
    ///            (FP32 [rows][N]).
    ///   (an FP4 group walk, `store_all`: every row's whole gate/up delta, unscaled, into its GU row, which the FP4
    ///   gate/up product adds to its tail-scaled values in place of the swiglu step; the walk's tail scales by
    ///   experts_tails)
    bool experts_begin(int64_t layer, const ExpertRun* runs, int n, const uint16_t* X, const int32_t* src, float* GU,
                       cudaStream_t cs, std::string& err, bool store_all = false);
    /// The streamed walk's fused FP4 experts (rows grouped by expert on the device, expert e's [off[e], off[e + 1]),
    /// `off` device): the tiles cut on the device, the gate/up down products and every row's whole gate/up delta
    /// (unscaled, BF16 rows of 2 FF at `delta16`, `rows` of them) for the fused gate/up product to add; then down from
    /// its BF16 H rows into its BF16 down rows (Dm16).  The routed rows' heat is not counted on this walk.
    bool experts_begin_dev(int64_t layer, const int32_t* off, const uint16_t* X, const int32_t* src, uint16_t* delta16,
                           int64_t rows, cudaStream_t cs, std::string& err);
    bool experts_down16(int64_t layer, const uint16_t* H, uint16_t* Dm16, cudaStream_t cs, std::string& err);
    /// The FP4 walks' experts `experts` [n]: their blobs' tail scales {s_gate, s_up, s_down, -} (at `tail_off`) kept
    /// for the down step, which divides the GPU rows' H by s_down.
    void experts_tails(const uint8_t* const* blobs, const int32_t* experts, int n, size_t tail_off, cudaStream_t cs);
    bool experts_swiglu(int64_t layer, int j0, int j1, const float* tail, const float* GU, float* H, cudaStream_t cs,
                        std::string& err);
    bool experts_down(int64_t layer, const float* H, float* Dm, cudaStream_t cs, std::string& err);

private:
    struct Loc {
        bool resident = false;
        uint64_t off[kPartCount] = {};   ///< from the resident area, or from the layer's staging slot
    };
    struct Tensor {
        bool present = false;
        Dtype dtype = Dtype::F8E4M3;
        int64_t rank = 0, in = 0, out = 0, n_expert = 0;
        std::vector<Loc> loc;   ///< one, or one per expert
    };
    struct Blas;
    /// The cuBLAS handle and its workspace (lora_gemm.cpp).
    static Blas* blas_make(uint64_t& device_bytes, std::string& err);
    /// The products' work area, scratch, routed tables and cuBLAS, sized from the loaded tensors (lora_gemm.cpp).
    bool products_load(const LoadOptions& o, std::string& err);
    bool stage(int64_t layer, std::string& err);
    uint8_t* work_take(uint64_t bytes);

    bool loaded_ = false;
    ModelDims dims_;
    std::vector<std::vector<Tensor>> layers_;   // [layer][role]
    std::vector<uint64_t> stream_bytes_, stream_host_;   // per layer: streamed bytes, their offset in host_
    uint64_t stream_total_ = 0, resident_bytes_ = 0, host_bytes_ = 0, device_bytes_ = 0;
    int64_t resident_experts_ = 0, expert_units_ = 0;
    size_t n_tensors_ = 0;
    uint8_t* host_ = nullptr;
    uint8_t* resident_ = nullptr;
    std::vector<uint8_t*> slot_;
    std::vector<int64_t> slot_layer_;
    std::vector<cudaEvent_t> copied_, used_;
    cudaStream_t copy_ = nullptr;
    // the products: the dequantized factors (work_), the rank-wide rows (scratch_), cuBLAS
    uint8_t* work_ = nullptr;
    uint64_t work_bytes_ = 0, work_at_ = 0;
    uint8_t* scratch_ = nullptr;
    uint64_t scratch_bytes_ = 0;
    int64_t dense_tile_ = 0;
    Blas* blas_ = nullptr;
    // the routed products: every layer's experts' factors (n_layers x n_expert each, device), the layer's tiles (mapped
    // page-locked memory, tiles_d_ its device address; xl_first_[j]: order[j]'s first), the tail scales the groups had,
    // per expert (device)
    ExpertFactors* xf_gu_ = nullptr;
    ExpertFactors* xf_dn_ = nullptr;
    ExpertTile* tiles_h_ = nullptr;
    ExpertTile* tiles_d_ = nullptr;
    int64_t tiles_cap_ = 0, xl_tiles_ = 0, xl_layer_ = -1;
    std::vector<int64_t> xl_first_;
    float* tails_d_ = nullptr;
    bool xl_tails_ = false;
    // the fused walk's tile table, cut on the device (after the tails in their allocation), and its count
    ExpertTile* tiles_dev_ = nullptr;
    int32_t* tiles_n_ = nullptr;
    int64_t max_tokens_ = 0;
    std::vector<double> heat_;   // the file's (or the seed's) plus this run's rows
    std::string heat_path_;
    uint64_t streamed_ = 0;
    double heat_rows_ = 0;
};
/// The process's adapter (empty until load).
Adapter& adapter();

}  // namespace basalt::prefill::lora
