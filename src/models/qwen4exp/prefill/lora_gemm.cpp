// src/models/qwen4exp/prefill/lora_gemm.cpp - the adapter's products (prefill/lora.hpp).  Dense, on the tensor cores: a
// projection's factors dequantized into the work area right before them, then cuBLAS: the A factors of every projection
// that reads one input stacked into one BF16/FP16 product, its FP32 rows rounded to BF16, each B into its own rows.
// Routed experts, per layer: the rows cut into tiles of one expert each, and a launch per step over all of them
// (lora_experts.cu) that reads the factors' codes in place.
#include "basalt/models/qwen4exp/prefill/lora.hpp"
#include "basalt/models/qwen4exp/prefill/lora_kernels.hpp"

#include <cublas_v2.h>

#include <algorithm>
#include <vector>

namespace basalt::prefill::lora {

namespace {
cudaDataType_t cuda_type(Elem t) { return t == Elem::F16 ? CUDA_R_16F : t == Elem::BF16 ? CUDA_R_16BF : CUDA_R_32F; }
cublasComputeType_t compute_of(Elem t) { return t == Elem::F32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F; }
uint64_t al(uint64_t v) { return (v + kAlign - 1) / kAlign * kAlign; }
template <class T> T* at_row(T* base, int64_t row, int64_t ld, Elem t) {
    return (T*) ((uint8_t*) base + (size_t) row * (size_t) ld * elem_bytes(t));
}
}  // namespace

struct Adapter::Blas {
    cublasHandle_t h = nullptr;
    void* ws = nullptr;
    size_t ws_bytes = 0;
    cudaStream_t bound = nullptr;

    bool bind(cudaStream_t cs, std::string& err) {
        if (bound == cs) return true;
        // setting the stream drops a workspace set before it
        if (cublasSetStream(h, cs) != CUBLAS_STATUS_SUCCESS || cublasSetWorkspace(h, ws, ws_bytes) != CUBLAS_STATUS_SUCCESS) {
            err = "adapter: cuBLAS refused its stream or workspace";
            return false;
        }
        bound = cs;
        return true;
    }
    // Y[rows][n] (ldy) (+)= X[rows][k] (ldx) . W[n][k]^T (ldw), X and W of type `t`, Y of `yt`
    bool gemm(Elem t, const void* W, int64_t ldw, const void* X, int64_t ldx, void* Y, Elem yt, int64_t ldy, int64_t rows,
              int64_t n, int64_t k, float beta, std::string& err) {
        if (rows <= 0 || n <= 0 || k <= 0) return true;
        const float alpha = 1.0f;
        const cublasStatus_t st = cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, (int) n, (int) rows, (int) k, &alpha, W,
                                               cuda_type(t), (int) ldw, X, cuda_type(t), (int) ldx, &beta, Y, cuda_type(yt),
                                               (int) ldy, compute_of(t), CUBLAS_GEMM_DEFAULT);
        if (st != CUBLAS_STATUS_SUCCESS) {
            err = "adapter: cublasGemmEx " + std::to_string(n) + " x " + std::to_string(rows) + " x " + std::to_string(k) +
                  " failed (" + std::to_string((int) st) + ")";
            return false;
        }
        return true;
    }
};

Adapter::Blas* Adapter::blas_make(uint64_t& device_bytes, std::string& err) {
    Blas* b = new Blas;
    b->ws_bytes = 8u << 20;
    bool ok = cublasCreate(&b->h) == CUBLAS_STATUS_SUCCESS;
    ok = ok && cudaMalloc(&b->ws, b->ws_bytes) == cudaSuccess;
    if (!ok) {
        (void) cudaGetLastError();
        if (b->ws) cudaFree(b->ws);
        if (b->h) cublasDestroy(b->h);
        delete b;
        err = "the adapter's cuBLAS handle or workspace";
        return nullptr;
    }
    device_bytes = b->ws_bytes;
    return b;
}

bool Adapter::products_load(const LoadOptions& o, std::string& err) {
    const int64_t L = dims_.n_layers, E = std::max<int64_t>(dims_.n_expert, 1);
    // the work area holds one input's stacked A factors (as wide as an FP32 input's) and their B factors in BF16; the
    // scratch the stacked rank rows of a tile of tokens, and the routed products' FP32 rank rows by absolute row
    uint64_t work_dense = 0, rank_dense = 0;
    int64_t r_gu = 0, r_dn = 0;
    static const std::vector<std::vector<int>> kInputs = {{kQkv, kGateZ}, {kAlpha, kBeta}, {kSsmOut}, {kQ, kK, kV},
                                                          {kOut}, {kShGate, kShUp}, {kShDown}};
    for (int64_t l = 0; l < L; ++l) {
        const std::vector<Tensor>& lt = layers_[(size_t) l];
        for (const std::vector<int>& group : kInputs) {
            uint64_t rsum = 0, in = 0, bbytes = 0;
            for (int role : group)
                if (const Tensor& t = lt[(size_t) role]; t.present) {
                    rsum += (uint64_t) t.rank;
                    in = (uint64_t) t.in;
                    bbytes += al((uint64_t) t.out * (uint64_t) t.rank * 2);
                }
            work_dense = std::max(work_dense, al(rsum * in * 4) + bbytes);
            rank_dense = std::max(rank_dense, rsum);
        }
        if (lt[kExpGateUp].present) r_gu = std::max(r_gu, lt[kExpGateUp].rank);
        if (lt[kExpDown].present) r_dn = std::max(r_dn, lt[kExpDown].rank);
    }
    for (const int64_t r : {r_gu, r_dn})
        if (r != 0 && r != 16 && r != 32 && r != 64) {
            err = "the adapter's routed experts have rank " + std::to_string(r) + " (the routed products take 16, 32 or 64)";
            return false;
        }
    const uint64_t work_bytes = std::max<uint64_t>(kAlign, work_dense);
    const int64_t tile = std::min<int64_t>(o.max_tokens, 2048);
    const uint64_t rows_max = (uint64_t) o.max_tokens * (uint64_t) std::max<int64_t>(dims_.k_used, 1);
    const uint64_t scratch_dense = al((uint64_t) tile * rank_dense * 4) + al((uint64_t) tile * rank_dense * 2);
    const uint64_t scratch_experts = al(rows_max * (uint64_t) std::max(r_gu, r_dn) * 4);
    const uint64_t scratch_bytes = std::max<uint64_t>({kAlign, scratch_dense, scratch_experts});
    // every expert's tiles: kTileRows rows each, and a short one per expert
    const int64_t tiles_cap = (int64_t) (rows_max / kTileRows) + E + 1;
    const size_t xf_n = (size_t) (L * E);

    uint8_t* work = nullptr;
    uint8_t* scratch = nullptr;
    ExpertFactors* xf = nullptr;   // gate/up's then down's table
    ExpertTile* tiles_h = nullptr;
    ExpertTile* tiles_d = nullptr;
    float* tails = nullptr;
    // the tiles in mapped page-locked memory, read in place by the kernels: a copy on the prompt stream would queue behind
    // the expert blobs the copy engine holds
    bool ok = cudaMalloc((void**) &xf, 2 * xf_n * sizeof(ExpertFactors)) == cudaSuccess &&
              cudaHostAlloc((void**) &tiles_h, (size_t) tiles_cap * sizeof(ExpertTile),
                            cudaHostAllocPortable | cudaHostAllocMapped) == cudaSuccess &&
              cudaHostGetDevicePointer((void**) &tiles_d, tiles_h, 0) == cudaSuccess &&
              cudaMalloc((void**) &tails, (size_t) E * 16 + (size_t) tiles_cap * sizeof(ExpertTile) + 16) == cudaSuccess &&
              cudaMalloc((void**) &work, (size_t) work_bytes) == cudaSuccess &&
              cudaMalloc((void**) &scratch, (size_t) scratch_bytes) == cudaSuccess;
    std::string be;
    uint64_t blas_bytes = 0;
    Blas* blas = ok ? blas_make(blas_bytes, be) : nullptr;
    if (!ok || blas == nullptr) {
        const cudaError_t e = cudaGetLastError();
        if (scratch) cudaFree(scratch);
        if (work) cudaFree(work);
        if (tails) cudaFree(tails);
        if (tiles_h) cudaFreeHost(tiles_h);
        if (xf) cudaFree(xf);
        err = std::string("the adapter's product buffers: ") + (be.empty() ? cudaGetErrorString(e) : be.c_str());
        return false;
    }
    // the routed products' tables: an expert's factors sit at fixed places (resident, or in its layer's staging slot)
    std::vector<ExpertFactors> xh(2 * xf_n);
    for (int64_t l = 0; l < L; ++l)
        for (int64_t e = 0; e < E; ++e)
            for (int k = 0; k < 2; ++k) {
                const Factor fc = factor(l, k == 0 ? kExpGateUp : kExpDown, e);
                if (!fc.ok()) continue;
                xh[(size_t) k * xf_n + (size_t) (l * E + e)] = {fc.a, fc.a_block, fc.a_scale, fc.b, fc.b_block, fc.b_scale};
            }
    if (cudaMemcpy(xf, xh.data(), xh.size() * sizeof(ExpertFactors), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = std::string("the adapter's routed factor table: ") + cudaGetErrorString(cudaGetLastError());
        return false;   // the buffers stay with the process, as a loaded adapter's do
    }
    work_ = work;
    work_bytes_ = work_bytes;
    scratch_ = scratch;
    scratch_bytes_ = scratch_bytes;
    dense_tile_ = tile;
    blas_ = blas;
    xf_gu_ = xf;
    xf_dn_ = xf + xf_n;
    tiles_h_ = tiles_h;
    tiles_d_ = tiles_d;
    tiles_cap_ = tiles_cap;
    tails_d_ = tails;
    tiles_dev_ = (ExpertTile*) ((uint8_t*) tails + (size_t) E * 16);
    tiles_n_ = (int32_t*) (tiles_dev_ + tiles_cap);
    device_bytes_ += work_bytes + scratch_bytes + blas_bytes + 2 * xf_n * sizeof(ExpertFactors) + (uint64_t) E * 16 +
                     (uint64_t) tiles_cap * sizeof(ExpertTile) + 16;
    return true;
}

uint8_t* Adapter::work_take(uint64_t bytes) {
    if (work_at_ + al(bytes) > work_bytes_) return nullptr;
    uint8_t* p = work_ + work_at_;
    work_at_ += al(bytes);
    return p;
}

bool Adapter::begin_chunk(cudaStream_t cs, std::string& err) {
    if (!loaded()) return true;
    return blas_->bind(cs, err);
}

bool Adapter::dense(int64_t layer, const void* X, Elem xt, int64_t ldx, int64_t T, const DenseOut* outs, int n_outs,
                    cudaStream_t cs, std::string& err) {
    struct One {
        const DenseOut* o;
        Factor f;
        int64_t off = 0;   // its columns in the stacked rows
        void* b = nullptr;
    };
    std::vector<One> v;
    int64_t R = 0;
    for (int i = 0; i < n_outs; ++i) {
        const Factor f = factor(layer, outs[i].role);
        if (!f.ok()) continue;
        if (!v.empty() && f.in != v.front().f.in) {
            err = "adapter: layer " + std::to_string(layer) + "'s stacked projections read rows of different widths";
            return false;
        }
        v.push_back({&outs[i], f, R});
        R += f.rank;
    }
    if (v.empty() || T <= 0) return true;
    if (!blas_->bind(cs, err)) return false;
    const int64_t K = v.front().f.in, tile = dense_tile_;
    Timer& tm = read_timer();
    // the factors: A stacked in X's type, each B in BF16
    work_at_ = 0;
    uint8_t* A = work_take((uint64_t) R * (uint64_t) K * elem_bytes(xt));
    std::vector<DqJob> jobs;
    for (One& o : v) {
        o.b = work_take((uint64_t) o.f.out * (uint64_t) o.f.rank * 2);
        if (A == nullptr || o.b == nullptr) {
            err = "adapter: layer " + std::to_string(layer) + "'s factors do not fit the work area";
            return false;
        }
        DqJob a;
        a.codes = o.f.a;
        a.blocks = o.f.a_block;
        a.row_scale = o.f.a_scale;
        a.dst = A + (size_t) o.off * (size_t) K * elem_bytes(xt);
        a.ld_dst = K;
        a.rows = (int32_t) o.f.rank;
        a.cols = (int32_t) K;
        a.dtype = o.f.dtype;
        a.out = xt;
        DqJob b = a;
        b.codes = o.f.b;
        b.blocks = o.f.b_block;
        b.row_scale = o.f.b_scale;
        b.dst = o.b;
        b.ld_dst = o.f.rank;
        b.rows = (int32_t) o.f.out;
        b.cols = (int32_t) o.f.rank;
        b.out = Elem::BF16;
        jobs.push_back(a);
        jobs.push_back(b);
    }
    tm.begin(kDequant, cs);
    dequant(jobs.data(), (int) jobs.size(), cs);
    tm.end(kDequant, cs);
    float* tmp32 = (float*) scratch_;
    uint16_t* tmp16 = (uint16_t*) (scratch_ + al((uint64_t) tile * (uint64_t) R * 4));
    for (int64_t t0 = 0; t0 < T; t0 += tile) {
        const int64_t rows = std::min(tile, T - t0);
        tm.begin(kDown, cs);
        if (!blas_->gemm(xt, A, K, at_row(X, t0, ldx, xt), ldx, tmp32, Elem::F32, R, rows, R, K, 0.0f, err)) return false;
        tm.end(kDown, cs);
        tm.begin(kUp, cs);
        f32_to_bf16(tmp32, tmp16, rows * R, cs);
        for (const One& o : v) {
            const int64_t ldy = o.o->ldy > 0 ? o.o->ldy : o.f.out;
            if (!blas_->gemm(Elem::BF16, o.b, o.f.rank, tmp16 + o.off, R, at_row(o.o->y, t0, ldy, o.o->yt), o.o->yt, ldy,
                             rows, o.f.out, o.f.rank, 1.0f, err))
                return false;
        }
        tm.end(kUp, cs);
    }
    return true;
}

bool Adapter::experts_begin(int64_t layer, const ExpertRun* runs, int n, const uint16_t* X, const int32_t* src, float* GU,
                            cudaStream_t cs, std::string& err, bool store_all) {
    xl_layer_ = layer;
    xl_tiles_ = 0;
    xl_tails_ = false;
    xl_first_.assign((size_t) std::max(n, 0) + 1, 0);
    int64_t cpu_tile0 = -1;
    if (n <= 0) return true;
    const int64_t E = std::max<int64_t>(dims_.n_expert, 1);
    for (int j = 0; j < n; ++j) {
        const ExpertRun& u = runs[j];
        if (u.expert < 0 || u.expert >= E || u.rows < 0) {
            err = "adapter: layer " + std::to_string(layer) + ": a routed expert's rows out of range";
            return false;
        }
        if (u.q < 0 && cpu_tile0 < 0) cpu_tile0 = xl_tiles_;
        heat_[(size_t) (layer * E + u.expert)] += (double) u.rows;   // the heat: rows each expert's factors served
        heat_rows_ += (double) u.rows;
        for (int32_t r = 0; r < u.rows; r += kTileRows) {
            if (xl_tiles_ == tiles_cap_) {
                err = "adapter: layer " + std::to_string(layer) + "'s routed rows outgrew the tile table";
                return false;
            }
            tiles_h_[xl_tiles_++] = {u.expert, u.row0 + r, std::min<int32_t>(kTileRows, u.rows - r), u.q};
        }
        xl_first_[(size_t) j + 1] = xl_tiles_;
    }
    // the kernels read the tiles in place (mapped): the table is written again only after the next layer's routing, which
    // the prompt path waits for on the host, so after this layer's kernels have run
    if (xl_tiles_ == 0) return true;
    const Tensor& gu = layers_[(size_t) layer][kExpGateUp];
    if (!gu.present) {
        if (store_all) cpu_tile0 = 0;   // every row's delta is read: all zero
        if (cpu_tile0 >= 0) {   // the CPU's rows take a zero delta
            const int64_t r0 = tiles_h_[cpu_tile0].row0, r1 = tiles_h_[xl_tiles_ - 1].row0 + tiles_h_[xl_tiles_ - 1].rows;
            if (cudaMemsetAsync(GU + r0 * 2 * dims_.ff, 0, (size_t) ((r1 - r0) * 2 * dims_.ff) * sizeof(float), cs) !=
                cudaSuccess) {
                err = "adapter: the CPU rows' gate/up deltas";
                return false;
            }
        }
        return true;
    }
    Timer& tm = read_timer();
    tm.begin(kXBegin, cs);
    float* tmp = (float*) scratch_;
    expert_down(gu.dtype, tiles_d_, (int) xl_tiles_, xf_gu_ + layer * E, X, Elem::F16, dims_.embd, src, dims_.embd, gu.rank,
                nullptr, tmp, cs);
    if (store_all) {   // the FP4 walk: every row's whole delta, unscaled, for its gate/up product to add
        tm.end(kXBegin, cs);
        tm.begin(kXSwiglu, cs);
        expert_up(gu.dtype, tiles_d_, (int) xl_tiles_, xf_gu_ + layer * E, tmp, gu.rank, 2 * dims_.ff, dims_.ff, nullptr,
                  nullptr, GU, 2 * dims_.ff, cs, true);
        tm.end(kXSwiglu, cs);
        return true;
    }
    if (cpu_tile0 >= 0)   // the CPU's rows: their whole delta, unscaled, into their GU rows (no product writes them)
        expert_up(gu.dtype, tiles_d_ + cpu_tile0, (int) (xl_tiles_ - cpu_tile0), xf_gu_ + layer * E, tmp, gu.rank,
                  2 * dims_.ff, dims_.ff, nullptr, nullptr, GU, 2 * dims_.ff, cs, true);
    tm.end(kXBegin, cs);
    return true;
}

bool Adapter::experts_begin_dev(int64_t layer, const int32_t* off, const uint16_t* X, const int32_t* src, uint16_t* delta16,
                                int64_t rows, cudaStream_t cs, std::string& err) {
    xl_layer_ = layer;
    xl_tiles_ = 0;
    xl_tails_ = false;
    const int64_t E = std::max<int64_t>(dims_.n_expert, 1), FF = dims_.ff;
    const int cap = (int) tiles_cap_;
    expert_cut_tiles(off, (int) E, tiles_dev_, tiles_n_, cap, cs);
    const Tensor& gu = layers_[(size_t) layer][kExpGateUp];
    if (!gu.present) {
        if (cudaMemsetAsync(delta16, 0, (size_t) rows * 2 * FF * sizeof(uint16_t), cs) != cudaSuccess) {
            err = "adapter: the fused walk's gate/up deltas";
            return false;
        }
        return true;
    }
    Timer& tm = read_timer();
    float* tmp = (float*) scratch_;
    tm.begin(kXBegin, cs);
    expert_down(gu.dtype, tiles_dev_, cap, xf_gu_ + layer * E, X, Elem::F16, dims_.embd, src, dims_.embd, gu.rank, nullptr, tmp,
                cs, tiles_n_);
    tm.end(kXBegin, cs);
    tm.begin(kXSwiglu, cs);
    expert_up16(gu.dtype, tiles_dev_, cap, xf_gu_ + layer * E, tmp, gu.rank, 2 * FF, delta16, 2 * FF, cs, true, tiles_n_);
    tm.end(kXSwiglu, cs);
    return true;
}

bool Adapter::experts_down16(int64_t layer, const uint16_t* H, uint16_t* Dm16, cudaStream_t cs, std::string& err) {
    if (layer != xl_layer_) {
        err = "adapter: the down step outside its layer's routed rows";
        return false;
    }
    const Tensor& dn = layers_[(size_t) layer][kExpDown];
    if (!dn.present) return true;
    const int64_t E = std::max<int64_t>(dims_.n_expert, 1), N = dims_.embd, FF = dims_.ff;
    const int cap = (int) tiles_cap_;
    float* tmp = (float*) scratch_;
    Timer& tm = read_timer();
    tm.begin(kXDown, cs);
    expert_down(dn.dtype, tiles_dev_, cap, xf_dn_ + layer * E, H, Elem::BF16, FF, nullptr, FF, dn.rank,
                xl_tails_ ? tails_d_ : nullptr, tmp, cs, tiles_n_);
    expert_up16(dn.dtype, tiles_dev_, cap, xf_dn_ + layer * E, tmp, dn.rank, N, Dm16, N, cs, false, tiles_n_);
    tm.end(kXDown, cs);
    return true;
}

void Adapter::experts_tails(const uint8_t* const* blobs, const int32_t* experts, int n, size_t tail_off, cudaStream_t cs) {
    if (n <= 0) return;
    expert_tails(blobs, experts, n, tail_off, tails_d_, cs);
    xl_tails_ = true;
}

bool Adapter::experts_swiglu(int64_t layer, int j0, int j1, const float* tail, const float* GU, float* H, cudaStream_t cs,
                             std::string& err) {
    if (layer != xl_layer_ || j0 < 0 || j1 >= (int) xl_first_.size() || j1 < j0) {
        err = "adapter: a group's SwiGLU outside its layer's routed rows";
        return false;
    }
    const int64_t t0 = xl_first_[(size_t) j0], nt = xl_first_[(size_t) j1] - t0;
    if (nt <= 0) return true;
    const Tensor& gu = layers_[(size_t) layer][kExpGateUp];
    const int64_t E = std::max<int64_t>(dims_.n_expert, 1);
    xl_tails_ = xl_tails_ || tail != nullptr;
    Timer& tm = read_timer();
    tm.begin(kXSwiglu, cs);
    // without gate/up factors every expert's factors are null in the table: the plain SwiGLU (rank 32 sizes the launch)
    expert_swiglu(gu.present ? gu.dtype : Dtype::F8E4M3, tiles_d_ + t0, (int) nt, xf_gu_ + layer * E,
                  (const float*) scratch_, gu.present ? gu.rank : 32, dims_.ff, tail, tails_d_, GU, H, cs);
    tm.end(kXSwiglu, cs);
    return true;
}

bool Adapter::experts_down(int64_t layer, const float* H, float* Dm, cudaStream_t cs, std::string& err) {
    if (layer != xl_layer_) {
        err = "adapter: the down step outside its layer's routed rows";
        return false;
    }
    const Tensor& dn = layers_[(size_t) layer][kExpDown];
    if (!dn.present || xl_tiles_ == 0) return true;
    const int64_t E = std::max<int64_t>(dims_.n_expert, 1), N = dims_.embd, FF = dims_.ff;
    float* tmp = (float*) scratch_;   // the gate/up rank rows are dead: the last group has run
    Timer& tm = read_timer();
    tm.begin(kXDown, cs);
    expert_down(dn.dtype, tiles_d_, (int) xl_tiles_, xf_dn_ + layer * E, H, Elem::F32, FF, nullptr, FF, dn.rank,
                xl_tails_ ? tails_d_ : nullptr, tmp, cs);
    expert_up(dn.dtype, tiles_d_, (int) xl_tiles_, xf_dn_ + layer * E, tmp, dn.rank, N, N, nullptr, nullptr, Dm, N, cs);
    tm.end(kXDown, cs);
    return true;
}

}  // namespace basalt::prefill::lora