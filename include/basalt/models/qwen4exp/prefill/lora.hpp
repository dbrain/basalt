// include/basalt/models/qwen4exp/prefill/lora.hpp - a LoRA adapter on the prompt path's projections (Clef-2's decision
// adapter, the file lora_file.hpp describes) loaded for the engine's reads: a share of its factors resident on the card
// (chosen by heat), the rest page-locked on the host and staged per layer through a ring of slots.  Only reads that ask
// for it use it; every other read and every decode window never touches it.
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

/// --adapter's settings.
struct LoadOptions {
    int64_t max_tokens = 8192;      ///< --adapter-chunk: the longest chunk an adapter read runs
    uint64_t vram_bytes = 0;        ///< --adapter-vram-mib: the factors kept on the card
    std::string heat_path;          ///< --adapter-heat: read at load (and written at exit once reads count rows)
    std::vector<std::pair<int32_t, int32_t>> seed;   ///< the expert profile's ranking: the heat when the file is absent
    int ring = 3;                   ///< staging slots: a layer computes while the next ring - 1 upload
};

/// The loaded adapter.  On the card: the resident factors and `ring` staging slots of the largest layer's streamed bytes
/// (layer l in slot l % ring, the next layers' uploads on a copy stream of their own while l computes).  In page-locked
/// host memory: the streamed factors, each layer's in one run, so a layer's upload is one copy.  One per process, on the
/// card that loaded it (the main card).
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
    /// What the reads so far staged.
    uint64_t streamed_bytes() const { return streamed_; }
    /// Layer `layer`'s tensor `role` (expert `expert` of an experts' tensor) on the card; !ok(): none.
    Factor factor(int64_t layer, int role, int64_t expert = 0) const;
    /// Before layer `layer`'s kernels on `cs`: its streamed factors are queued into their slot (unless the slot holds
    /// them), and so are the next ring - 1 layers' below `end`, each after the kernels that last read its slot; `cs`
    /// waits for layer `layer`'s.
    bool begin_layer(int64_t layer, int64_t end, cudaStream_t cs, std::string& err);
    /// After layer `layer`'s last kernel on `cs`: its slot may be written again.
    void end_layer(int64_t layer, cudaStream_t cs);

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
    bool stage(int64_t layer, std::string& err);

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
    int64_t max_tokens_ = 0;
    std::vector<double> heat_;   // the file's (or the seed's)
    std::string heat_path_;
    uint64_t streamed_ = 0;
};
/// The process's adapter (empty until load).
Adapter& adapter();

}  // namespace basalt::prefill::lora
