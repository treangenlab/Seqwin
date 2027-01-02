#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

#include <nthash/nthash.hpp>

#include "seqwin/array.hpp"

namespace seqwin::utils {

/**
 * @brief A selected k-mer in a window.
 */
struct Minimizer {
    /** Output hash of the selected k-mer. */
    std::uint64_t hash;
    /** Zero-based starting position of the k-mer in the input sequence. */
    std::uint32_t pos;
};

/**
 * @brief Select the rightmost minimum in each window of `w` valid k-mers.
 *
 * Preserve the minimizer selection semantics of btllib, skipping invalid k-mers
 * without resetting the window. Use the first canonical ntHash value for selection
 * and compute the second hash only when emitting a minimizer.
 *
 * Reuse the internal buffers across sequences.
 */
class MinimizerGenerator {
public:
    /**
     * @brief Set the sketch parameters.
     *
     * @param k K-mer length.
     * @param w Number of valid k-mers per window.
     * @pre `k` and `w` are positive and `k` fits in `std::uint16_t`.
     */
    MinimizerGenerator(std::size_t k, std::size_t w) noexcept
        : k_(static_cast<std::uint16_t>(k))
        , w_(w)
        , multiplier_(1ULL ^ (static_cast<std::uint64_t>(k) * 0x90b45d39fb6da1faULL))
    {}

    /**
     * @brief Emit minimizers in sequence order, once per position.
     *
     * @param sequence Input sequence.
     * @param emit Callback receiving the output hash and 0-based sequence position.
     * @pre The sequence length fits in `std::uint32_t`.
     */
    template <typename Emit>
    void for_each(
        const std::string& sequence,
        Emit&& emit
    ) {
        if (k_ > sequence.size() || w_ > sequence.size() - k_ + 1) {
            return;
        }

        nthash::NtHash nh(sequence, 1, k_);
        if (w_ == 1) {
            while (nh.roll()) {
                const auto first_hash = nh.hashes()[0];
                emit(second_hash(first_hash), static_cast<std::uint32_t>(nh.get_pos()));
            }
            return;
        }

        if (buffer_.empty()) {
            buffer_ = Array<Candidate>(w_);
        }
        std::size_t slot = 0;
        std::size_t best_slot = 0;
        std::uint64_t best_hash = std::numeric_limits<std::uint64_t>::max();
        std::uint32_t previous_pos = std::numeric_limits<std::uint32_t>::max();

        // Advance the window only when ntHash returns a valid k-mer
        for (std::size_t idx = 0; nh.roll(); ++idx) {
            const auto first_hash = nh.hashes()[0];
            buffer_[slot] = Candidate{first_hash, static_cast<std::uint32_t>(nh.get_pos())};

            if (first_hash <= best_hash) {
                best_hash = first_hash;
                best_slot = slot;
            } else if (idx >= w_ && slot == best_slot) {
                // The previous minimum was overwritten
                // Scan the window from oldest to newest to select the rightmost minimum
                best_hash = std::numeric_limits<std::uint64_t>::max();
                for (std::size_t i = slot + 1; i < w_; ++i) {
                    if (buffer_[i].first_hash <= best_hash) {
                        best_hash = buffer_[i].first_hash;
                        best_slot = i;
                    }
                }
                for (std::size_t i = 0; i <= slot; ++i) {
                    if (buffer_[i].first_hash <= best_hash) {
                        best_hash = buffer_[i].first_hash;
                        best_slot = i;
                    }
                }
            }
            slot = slot + 1 == w_ ? 0 : slot + 1;

            if (idx + 1 >= w_) {
                const auto pos = buffer_[best_slot].pos;
                if (pos != previous_pos) {
                    previous_pos = pos;
                    emit(second_hash(best_hash), pos);
                }
            }
        }
    }

    /**
     * @brief Emit non-empty batches of minimizers in sequence order.
     *
     * The batch view is valid only for the duration of the callback.
     *
     * @param sequence Input sequence.
     * @param emit Callback receiving a view of the minimizer batch.
     * @pre `sequence` meets the length requirement of `for_each()`.
     */
    template <typename Emit>
    void for_each_batch(
        const std::string& sequence,
        Emit&& emit
    ) {
        if (batch_.empty()) {
            batch_ = Array<Minimizer>(batch_capacity);
        }
        const ArrayView<Minimizer> batch = batch_;
        std::size_t size = 0;
        for_each(sequence, [&](std::uint64_t hash, std::uint32_t pos) {
            batch_[size++] = Minimizer{hash, pos};
            if (size == batch_capacity) {
                emit(batch.first(size));
                size = 0;
            }
        });
        if (size != 0) {
            emit(batch.first(size));
        }
    }

private:
    static constexpr std::size_t batch_capacity = 1024;

    /**
     * @brief Selection hash and position of a k-mer in the window.
     */
    struct Candidate {
        std::uint64_t first_hash;
        std::uint32_t pos;
    };

    /**
     * @brief Derive the second ntHash v2 value from the first.
     */
    std::uint64_t second_hash(std::uint64_t first_hash) const noexcept {
        const std::uint64_t h = first_hash * multiplier_;
        return h ^ (h >> 27);
    }

    std::uint16_t k_;
    std::size_t w_;
    std::uint64_t multiplier_;
    Array<Candidate> buffer_;
    Array<Minimizer> batch_;
};

} // namespace seqwin::utils
