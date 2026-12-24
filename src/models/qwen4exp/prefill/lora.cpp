// src/models/qwen4exp/prefill/lora.cpp - the adapter reads' timer, and the loaded adapter's factors: resident on the
// card, or page-locked on the host and staged per layer (see include/basalt/models/qwen4exp/prefill/lora.hpp).
#include "basalt/models/qwen4exp/prefill/lora.hpp"

#include "basalt/log.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>

namespace basalt::prefill::lora {

namespace {
uint64_t al(uint64_t v) { return (v + kAlign - 1) / kAlign * kAlign; }
}  // namespace

// ---- the timer

void Timer::reset(bool on) {
    on_ = on;
    used_ = 0;
    spans_.clear();
    for (int& o : open_) o = -1;
}

int Timer::record(cudaStream_t s) {
    if (used_ == pool_.size()) {
        cudaEvent_t ev = nullptr;
        if (cudaEventCreate(&ev) != cudaSuccess) {
            (void) cudaGetLastError();
            on_ = false;   // no more events: this read's timing stops (the read goes on)
            return -1;
        }
        pool_.push_back(ev);
    }
    if (cudaEventRecord(pool_[used_], s) != cudaSuccess) {
        (void) cudaGetLastError();
        on_ = false;
        return -1;
    }
    return (int) used_++;
}

void Timer::begin(Phase p, cudaStream_t s) {
    if (on_) open_[p] = record(s);
}

void Timer::end(Phase p, cudaStream_t s) {
    if (!on_ || open_[p] < 0) return;
    const int b = record(s);
    if (b >= 0) spans_.push_back({p, open_[p], b});
    open_[p] = -1;
}

bool Timer::collect(double ms[kPhaseCount]) {
    for (int i = 0; i < kPhaseCount; ++i) ms[i] = 0.0;
    for (const Span& s : spans_) {
        float t = 0.0f;
        if (cudaEventElapsedTime(&t, pool_[(size_t) s.a], pool_[(size_t) s.b]) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        ms[s.p] += t;
    }
    return true;
}

Timer& read_timer() {
    static Timer t;
    return t;
}

// ---- the loaded adapter

bool Adapter::load(const std::string& path, const ModelDims& d, const LoadOptions& o, std::string& err) {
    if (loaded()) {
        err = "an adapter is loaded already";
        return false;
    }
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        err = "cannot open " + path;
        return false;
    }
    struct Closer {
        std::FILE* f;
        ~Closer() { std::fclose(f); }
    } closer{f};
    std::error_code ec;
    const uint64_t file_bytes = (uint64_t) std::filesystem::file_size(path, ec);
    if (ec) {
        err = "cannot size " + path;
        return false;
    }
    uint8_t head[16];
    if (file_bytes < 16 || std::fread(head, 1, 16, f) != 16) {
        err = path + " is too short for an adapter file";
        return false;
    }
    const uint64_t hb = header_bytes(head, 16);
    if (hb == 0 || hb > file_bytes || hb > (64u << 20)) {
        err = path + ": not an adapter file (or its header passes its end)";
        return false;
    }
    std::vector<uint8_t> hbuf((size_t) hb);
    std::memcpy(hbuf.data(), head, 16);
    if (hb > 16 && std::fread(hbuf.data() + 16, 1, (size_t) (hb - 16), f) != (size_t) (hb - 16)) {
        err = path + ": short read of the header";
        return false;
    }
    FileHeader h;
    if (!parse_header(hbuf.data(), hbuf.size(), file_bytes, h, err)) return false;
    if (!check_dims(h, d, err)) return false;
    if (o.max_tokens <= 0 || o.ring < 2) {
        err = "the adapter's chunk must be positive and its ring at least 2 slots";
        return false;
    }
    const int64_t L = d.n_layers, E = std::max<int64_t>(d.n_expert, 1);

    // the tensors, and the residency plan's units
    std::vector<std::vector<Tensor>> layers((size_t) L, std::vector<Tensor>(kRoleCount));
    std::vector<std::vector<const TensorEntry*>> entry((size_t) L, std::vector<const TensorEntry*>(kRoleCount, nullptr));
    for (const TensorEntry& t : h.tensors) {
        Tensor& x = layers[(size_t) t.layer][(size_t) t.role];
        x.present = true;
        x.dtype = t.dtype;
        x.rank = t.rank;
        x.in = t.in;
        x.out = t.out;
        x.n_expert = t.n_expert;
        x.loc.resize((size_t) t.n_expert);
        entry[(size_t) t.layer][(size_t) t.role] = &t;
    }
    const auto one_dev = [](const TensorEntry& t) {
        uint64_t b = 0;
        for (int id = 0; id < kPartCount; ++id) b += al(t.one_bytes(id));
        return b;
    };
    std::vector<Unit> units;
    for (int64_t l = 0; l < L; ++l) {
        for (int r = 0; r < kRoleCount; ++r)
            if (!role_experts(r) && entry[(size_t) l][(size_t) r] != nullptr)
                units.push_back({l, r, -1, one_dev(*entry[(size_t) l][(size_t) r])});
        uint64_t per_expert = 0;
        for (int r : {(int) kExpGateUp, (int) kExpDown})
            if (entry[(size_t) l][(size_t) r] != nullptr) per_expert += one_dev(*entry[(size_t) l][(size_t) r]);
        if (per_expert > 0)
            for (int64_t e = 0; e < E; ++e) units.push_back({l, -1, (int32_t) e, per_expert});
    }
    std::vector<double> heat((size_t) (L * E), 0.0);
    std::string heat_from = "none";
    if (!o.heat_path.empty()) {
        std::string he;
        if (read_heat(o.heat_path, L, E, heat, he)) {
            heat_from = o.heat_path;
        } else {
            if (std::filesystem::exists(o.heat_path))
                basalt::log::warn("basalt", "--clef-adapter-heat %s not used: %s", o.heat_path.c_str(), he.c_str());
            if (!o.seed.empty()) {
                heat = heat_from_profile(o.seed, L, E);
                heat_from = "the expert profile";
            }
        }
    } else if (!o.seed.empty()) {
        heat = heat_from_profile(o.seed, L, E);
        heat_from = "the expert profile";
    }
    const std::vector<char> res = plan_residency(units, heat, E, o.vram_bytes);

    // where every part goes: the resident area, or its layer's run of streamed bytes (the same offset in a staging slot)
    std::vector<uint64_t> stream_bytes((size_t) L, 0);
    uint64_t res_at = 0;
    int64_t res_experts = 0, n_expert_units = 0;
    for (size_t u = 0; u < units.size(); ++u) {
        const Unit& un = units[u];
        const bool r = res[u] != 0;
        if (un.expert >= 0) {
            ++n_expert_units;
            res_experts += r;
        }
        for (int role = 0; role < kRoleCount; ++role) {
            if (un.expert < 0 ? role != un.role : !role_experts(role)) continue;
            const TensorEntry* t = entry[(size_t) un.layer][(size_t) role];
            if (t == nullptr) continue;
            Loc& loc = layers[(size_t) un.layer][(size_t) role].loc[(size_t) std::max<int32_t>(un.expert, 0)];
            loc.resident = r;
            uint64_t& at = r ? res_at : stream_bytes[(size_t) un.layer];
            for (int id = 0; id < kPartCount; ++id) {
                const uint64_t b = t->one_bytes(id);
                if (b == 0) continue;
                loc.off[id] = at;
                at += al(b);
            }
        }
    }
    std::vector<uint64_t> stream_host((size_t) L, 0);
    uint64_t stream_total = 0;
    for (int64_t l = 0; l < L; ++l) {
        stream_host[(size_t) l] = stream_total;
        stream_total += stream_bytes[(size_t) l];
    }
    const uint64_t slot_bytes = *std::max_element(stream_bytes.begin(), stream_bytes.end());

    // the host image of the streamed factors (page-locked: a layer's upload is a copy-engine transfer beside the compute)
    // and the resident ones' image on its way to the card
    void* host = nullptr;
    if (stream_total > 0 && cudaHostAlloc(&host, (size_t) stream_total, cudaHostAllocPortable) != cudaSuccess) {
        (void) cudaGetLastError();
        err = "cannot pin " + std::to_string(stream_total >> 20) + " MiB of host memory for the adapter";
        return false;
    }
    struct HostFree {
        void* p;
        ~HostFree() {
            if (p) cudaFreeHost(p);
        }
    } host_free{host};
    std::vector<uint8_t> rimg((size_t) res_at);
    // the parts in file order, each read once and its experts' slices put where they go
    std::vector<std::pair<const TensorEntry*, int>> parts;
    for (const TensorEntry& t : h.tensors)
        for (int id = 0; id < kPartCount; ++id)
            if (t.one_bytes(id) > 0) parts.emplace_back(&t, id);
    std::sort(parts.begin(), parts.end(), [](const auto& a, const auto& b) {
        return a.first->part(a.second).offset < b.first->part(b.second).offset;
    });
    std::vector<uint8_t> buf;
    uint64_t pos = hb;   // the file position
    for (const auto& [t, id] : parts) {
        const Part& p = t->part(id);
        const uint64_t at = h.data_base + p.offset;
        if (at < pos) {
            err = t->name + "." + part_key(id) + ": the file's parts overlap";
            return false;
        }
        for (uint64_t skip = at - pos; skip > 0;) {   // the padding before it, read and dropped (no seek past 2 GiB)
            uint8_t pad[4096];
            const size_t k = (size_t) std::min<uint64_t>(skip, sizeof pad);
            if (std::fread(pad, 1, k, f) != k) {
                err = path + ": short read";
                return false;
            }
            skip -= k;
        }
        buf.resize((size_t) p.bytes);
        if (std::fread(buf.data(), 1, buf.size(), f) != buf.size()) {
            err = path + ": short read of " + t->name + "." + part_key(id);
            return false;
        }
        pos = at + p.bytes;
        const uint64_t one = t->one_bytes(id);
        const Tensor& x = layers[(size_t) t->layer][(size_t) t->role];
        for (int64_t e = 0; e < t->n_expert; ++e) {
            const Loc& loc = x.loc[(size_t) e];
            uint8_t* dst = loc.resident ? rimg.data() + loc.off[id]
                                        : (uint8_t*) host + stream_host[(size_t) t->layer] + loc.off[id];
            std::memcpy(dst, buf.data() + (size_t) e * one, (size_t) one);
        }
    }
    buf = {};

    // the card's share
    std::vector<uint8_t*> slots((size_t) o.ring, nullptr);
    std::vector<cudaEvent_t> ev((size_t) (2 * o.ring), nullptr);
    uint8_t* resident = nullptr;
    cudaStream_t copy = nullptr;
    bool ok = res_at == 0 || cudaMalloc((void**) &resident, (size_t) res_at) == cudaSuccess;
    for (size_t s = 0; ok && slot_bytes > 0 && s < slots.size(); ++s)
        ok = cudaMalloc((void**) &slots[s], (size_t) slot_bytes) == cudaSuccess;
    ok = ok && cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking) == cudaSuccess;
    for (size_t i = 0; ok && i < ev.size(); ++i) ok = cudaEventCreateWithFlags(&ev[i], cudaEventDisableTiming) == cudaSuccess;
    if (ok && res_at > 0) ok = cudaMemcpy(resident, rimg.data(), (size_t) res_at, cudaMemcpyHostToDevice) == cudaSuccess;
    if (!ok) {
        const cudaError_t e = cudaGetLastError();
        for (cudaEvent_t x : ev)
            if (x) cudaEventDestroy(x);
        if (copy) cudaStreamDestroy(copy);
        for (uint8_t* s : slots)
            if (s) cudaFree(s);
        if (resident) cudaFree(resident);
        err = std::string("the adapter's device buffers: ") + cudaGetErrorString(e);
        return false;
    }
    rimg = {};
    dims_ = d;
    layers_ = std::move(layers);
    stream_bytes_ = std::move(stream_bytes);
    stream_host_ = std::move(stream_host);
    stream_total_ = stream_total;
    resident_bytes_ = res_at;
    resident_experts_ = res_experts;
    expert_units_ = n_expert_units;
    host_ = (uint8_t*) host;
    host_free.p = nullptr;
    host_bytes_ = stream_total;
    resident_ = resident;
    slot_ = std::move(slots);
    slot_layer_.assign(slot_.size(), -1);
    copied_.assign(ev.begin(), ev.begin() + o.ring);
    used_.assign(ev.begin() + o.ring, ev.end());
    copy_ = copy;
    max_tokens_ = o.max_tokens;
    heat_ = std::move(heat);
    heat_path_ = o.heat_path;
    n_tensors_ = h.tensors.size();
    device_bytes_ = res_at + (slot_bytes > 0 ? (uint64_t) o.ring * slot_bytes : 0);
    loaded_ = true;   // factor() answers from here on: the products' tables are built from it
    if (!products_load(o, err)) {
        loaded_ = false;   // the buffers stay with the process, as a loaded adapter's do
        return false;
    }
    basalt::log::info("basalt", "adapter %s: %zu tensors%s%s; %.0f MiB on the card: %.0f MiB resident (%lld of %lld "
                      "experts' factors, heat from %s), %d x %.1f MiB staging, %.1f MiB work, %.1f MiB scratch for "
                      "chunks of %lld; %.0f MiB pinned, streamed per read",
                      path.c_str(), n_tensors_, h.source.empty() ? "" : " from ", h.source.c_str(),
                      (double) device_bytes_ / 1048576.0, (double) res_at / 1048576.0, (long long) res_experts,
                      (long long) n_expert_units, heat_from.c_str(), slot_bytes > 0 ? o.ring : 0,
                      (double) slot_bytes / 1048576.0, (double) work_bytes_ / 1048576.0,
                      (double) scratch_bytes_ / 1048576.0, (long long) o.max_tokens, (double) stream_total / 1048576.0);
    return true;
}

Factor Adapter::factor(int64_t layer, int role, int64_t expert) const {
    Factor f;
    if (!loaded() || layer < 0 || (size_t) layer >= layers_.size() || role < 0 || role >= kRoleCount) return f;
    const Tensor& t = layers_[(size_t) layer][(size_t) role];
    if (!t.present || expert < 0 || (size_t) expert >= t.loc.size()) return f;
    const Loc& l = t.loc[(size_t) expert];
    const uint8_t* base = l.resident ? resident_ : slot_.empty() ? nullptr : slot_[(size_t) layer % slot_.size()];
    if (base == nullptr) return f;
    const bool fp4 = t.dtype == Dtype::NVFP4;
    f.a = base + l.off[kA];
    f.a_scale = (const float*) (base + l.off[kAScale]);
    f.a_block = fp4 ? base + l.off[kABlock] : nullptr;
    f.b = base + l.off[kB];
    f.b_scale = (const float*) (base + l.off[kBScale]);
    f.b_block = fp4 ? base + l.off[kBBlock] : nullptr;
    f.dtype = t.dtype;
    f.rank = t.rank;
    f.in = t.in;
    f.out = t.out;
    return f;
}

bool Adapter::stage(int64_t layer, std::string& err) {
    const uint64_t bytes = stream_bytes_[(size_t) layer];
    if (bytes == 0) return true;   // every factor of the layer is resident: its slot is not touched
    const size_t s = (size_t) layer % slot_.size();
    if (slot_layer_[s] == layer) return true;   // the slot holds it already (the bytes never change)
    slot_layer_[s] = -1;
    if (cudaStreamWaitEvent(copy_, used_[s], 0) != cudaSuccess ||
        cudaMemcpyAsync(slot_[s], host_ + stream_host_[(size_t) layer], (size_t) bytes, cudaMemcpyHostToDevice, copy_) !=
            cudaSuccess ||
        cudaEventRecord(copied_[s], copy_) != cudaSuccess) {
        err = std::string("adapter staging: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    slot_layer_[s] = layer;
    streamed_ += bytes;
    return true;
}

bool Adapter::begin_layer(int64_t layer, int64_t end, cudaStream_t cs, std::string& err) {
    if (!loaded() || layer < 0 || (size_t) layer >= layers_.size()) {
        err = "adapter: no layer " + std::to_string(layer);
        return false;
    }
    if (!stage(layer, err)) return false;
    // the next layers' uploads, each into a slot whose last reader (the layer ring slots before) has been queued
    for (int64_t k = 1; k < (int64_t) slot_.size(); ++k)
        if (layer + k < std::min<int64_t>(end, (int64_t) layers_.size()) && !stage(layer + k, err)) return false;
    if (stream_bytes_[(size_t) layer] == 0) return true;
    Timer& tm = read_timer();
    tm.begin(kCopyWait, cs);
    if (cudaStreamWaitEvent(cs, copied_[(size_t) layer % slot_.size()], 0) != cudaSuccess) {
        err = "adapter: the wait for layer " + std::to_string(layer) + "'s factors failed";
        return false;
    }
    tm.end(kCopyWait, cs);
    return true;
}

void Adapter::end_layer(int64_t layer, cudaStream_t cs) {
    if (loaded() && layer >= 0 && (size_t) layer < stream_bytes_.size() && stream_bytes_[(size_t) layer] > 0)
        (void) cudaEventRecord(used_[(size_t) layer % slot_.size()], cs);
}

bool Adapter::save_heat(std::string& err) const {
    if (!loaded() || heat_path_.empty()) return true;
    return write_heat(heat_path_, dims_.n_layers, std::max<int64_t>(dims_.n_expert, 1), heat_, err);
}

Adapter& adapter() {
    static Adapter a;   // never freed: the process ends with it (its device memory goes with the context)
    return a;
}

}  // namespace basalt::prefill::lora
