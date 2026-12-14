// Adapted from btllib, Copyright (c) 2020 British Columbia Cancer Agency Branch.
// All rights reserved. Licensed under GPL-3.0.

#include "seqwin/minimizer.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include <nthash/nthash.hpp>

namespace seqwin::internal {
namespace {

/**
 * @brief Update the window minimum and emit it if its position has advanced.
 */
void calc_minimizer(
    const std::vector<Minimizer>& hashed_kmers_buffer,
    const Minimizer*& min_current,
    std::size_t idx,
    std::ptrdiff_t& min_idx_left,
    std::ptrdiff_t& min_idx_right,
    std::ptrdiff_t& min_pos_prev,
    std::size_t w,
    std::vector<Minimizer>& minimizers
) {
    min_idx_left = static_cast<std::ptrdiff_t>(idx + 1 - w);
    min_idx_right = static_cast<std::ptrdiff_t>(idx + 1);

    const auto buffer_size = hashed_kmers_buffer.size();
    const auto& min_left = hashed_kmers_buffer[static_cast<std::size_t>(min_idx_left) % buffer_size];
    const auto& min_right = hashed_kmers_buffer[idx % buffer_size];

    if (min_current == nullptr || min_current->pos < min_left.pos) {
        min_current = &min_left;
        for (std::ptrdiff_t i = min_idx_left; i < min_idx_right; ++i) {
            const auto& min_i = hashed_kmers_buffer[static_cast<std::size_t>(i) % buffer_size];
            if (min_i.min_hash <= min_current->min_hash) {
                min_current = &min_i;
            }
        }
    } else if (min_right.min_hash <= min_current->min_hash) {
        min_current = &min_right;
    }

    if (
        static_cast<std::ptrdiff_t>(min_current->pos) > min_pos_prev &&
        min_current->min_hash != std::numeric_limits<std::uint64_t>::max()
    ) {
        min_pos_prev = static_cast<std::ptrdiff_t>(min_current->pos);
        minimizers.push_back(*min_current);
    }
}

} // namespace

std::vector<Minimizer> minimize_sequence(
    const std::string& seq,
    std::size_t k,
    std::size_t w
) {
    if (k > seq.size() || w > seq.size() - k + 1) {
        return {};
    }

    std::vector<Minimizer> minimizers;
    minimizers.reserve(2 * (seq.size() - k + 1) / w);

    std::vector<Minimizer> hashed_kmers_buffer(w + 1);
    std::ptrdiff_t min_idx_left = -1;
    std::ptrdiff_t min_idx_right = -1;
    std::ptrdiff_t min_pos_prev = -1;
    const Minimizer* min_current = nullptr;

    std::size_t idx = 0;
    for (nthash::NtHash nh(seq, 2, static_cast<std::uint16_t>(k)); nh.roll(); ++idx) {
        auto& hk = hashed_kmers_buffer[idx % hashed_kmers_buffer.size()];
        hk = Minimizer{
            nh.hashes()[0],
            nh.hashes()[1],
            nh.get_pos(),
            nh.get_forward_hash() <= nh.get_reverse_hash()
        };

        if (idx + 1 >= w) {
            calc_minimizer(
                hashed_kmers_buffer,
                min_current,
                idx,
                min_idx_left,
                min_idx_right,
                min_pos_prev,
                w,
                minimizers
            );
        }
    }

    return minimizers;
}

} // namespace seqwin::internal
