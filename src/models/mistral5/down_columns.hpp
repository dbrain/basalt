// src/models/mistral5/down_columns.hpp - a second copy in RAM of the experts' down matrices, by column
// (kernels/cpu/mxfp4_columns.hpp): the squared ReLU leaves about one inner value in six nonzero, so the CPU pool reads a
// sixth of a down matrix where the rows are read whole, and its RAM bandwidth is what decode waits on. The copies are the
// same for a run: the experts of a layer in the profile's order from the first rank the cards seldom hold.
#pragma once

#include "basalt/core/expert_tier.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

struct Pack;

/// --expert-columns-gib N, set while the flags are read. N > 0: the tier keeps the experts by row and this second copy is
/// made. Else the tier keeps its one copy by column where it can (ExpertTier::sparse_down); where it cannot, -1 (auto)
/// makes a second copy in half of the RAM still free and 0 makes none.
int& down_columns_gib();

class DownColumns {
public:
    DownColumns() = default;
    ~DownColumns();
    DownColumns(const DownColumns&) = delete;
    DownColumns& operator=(const DownColumns&) = delete;

    /// Makes the copies that fit `gib` (down_columns_gib) from the tier's RAM, or from the file (`fd`) for an expert a card
    /// holds alone. Copies that cannot be made are left out, with a line in the log: the rows serve those experts.
    void make(const Pack& pack, const core::ExpertTier& tier, int fd, int gib);
    /// The columns of (layer, e); null: none.
    const uint8_t* find(int layer, int e) const {
        const size_t i = (size_t) layer * n_expert_ + e;
        return i < at_.size() ? at_[i] : nullptr;
    }

private:
    uint8_t* mem_ = nullptr;
    size_t n_expert_ = 0;
    std::vector<const uint8_t*> at_;   // [layer * n_expert + e]
};

}  // namespace basalt::models::mistral5
