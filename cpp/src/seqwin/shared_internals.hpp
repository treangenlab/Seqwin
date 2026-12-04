#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "seqwin/array.hpp"
#include "utils/thread_pool.hpp"

namespace seqwin::internal {

/**
 * @brief Half-open numerical index range [start, stop).
 */
template <typename T>
struct IndexRange {
    T start;
    T stop;
};

/**
 * @brief Stable parallel LSD radix sort over an unsigned integral key.
 *
 * Sorts `values` in place, skipping digits that are uniform across all keys.
 * Sorting an `Array<T>` may change its allocation, invalidating pointers,
 * references, and iterators to its elements.
 *
 * Use `ThreadPool(1)` to execute synchronously on the calling thread.
 *
 * Requirements:
 * @li `Container` provides mutable `data()` and `size()`.
 * @li Elements are default-constructible and copy-assignable.
 * @li Keys are unsigned integral values of up to 64 bits, excluding `bool`.
 *
 * @tparam RadixBits Number of key bits per pass, from 1 to 16 (default 16).
 * @tparam Container Mutable contiguous container type.
 * @tparam KeyFn Key-extractor type accepted by `std::invoke`.
 * @param values Container to sort in place.
 * @param key Extractor returning the unsigned key for an element.
 * @param ascending If `true`, sort in ascending key order; otherwise sort in descending key order.
 * @param pool Thread pool.
 */
template <std::size_t RadixBits = 16, typename Container, typename KeyFn>
void lsd_radix_sort(
    Container& values,
    KeyFn key,
    bool ascending,
    ThreadPool& pool
) {
    static_assert(RadixBits >= 1 && RadixBits <= 16, "Radix width must be between 1 and 16 bits");
    using T = std::remove_pointer_t<decltype(values.data())>;
    using KeyType = std::remove_cv_t<std::remove_reference_t<
        std::invoke_result_t<KeyFn&, const T&>
    >>;
    static_assert(std::is_integral_v<KeyType>, "Radix-sort keys must be integral");
    static_assert(std::is_unsigned_v<KeyType>, "Radix-sort keys must be unsigned");
    static_assert(!std::is_same_v<KeyType, bool>, "Radix-sort keys must not be bool");
    static constexpr std::size_t key_bits = std::numeric_limits<KeyType>::digits;
    static_assert(key_bits <= 64, "Radix-sort keys must fit in 64 bits");

    const std::size_t n = values.size();
    if (n < 2) {
        return;
    }

    static constexpr std::size_t max_bucket_count = std::size_t{1} << std::min(RadixBits, key_bits);
    auto* src = values.data();
    const std::size_t n_chunks = std::min(pool.size(), n);
    Array<std::size_t> counts(n_chunks * max_bucket_count, 0);
    Array<KeyType> chunk_ors(n_chunks);
    Array<KeyType> chunk_ands(n_chunks);

    // Identify varying bits while counting the first digit
    pool.parallel_for_chunks(n, [&](std::size_t start, std::size_t stop, std::size_t chunk_id) {
        auto* local_counts = counts.data() + chunk_id * max_bucket_count;
        KeyType local_or = 0;
        KeyType local_and = std::numeric_limits<KeyType>::max();
        for (std::size_t i = start; i < stop; ++i) {
            const auto value = std::invoke(key, static_cast<const T&>(src[i]));
            local_or |= value;
            local_and &= value;
            ++local_counts[static_cast<std::size_t>(value & (max_bucket_count - 1))];
        }
        chunk_ors[chunk_id] = local_or;
        chunk_ands[chunk_id] = local_and;
    });

    KeyType key_or = 0;
    KeyType key_and = std::numeric_limits<KeyType>::max();
    for (std::size_t chunk_id = 0; chunk_id < n_chunks; ++chunk_id) {
        key_or |= chunk_ors[chunk_id];
        key_and &= chunk_ands[chunk_id];
    }
    const KeyType varying_bits = key_or ^ key_and;
    if (varying_bits == 0) {
        return;
    }
    std::size_t effective_key_bits = 0;
    for (auto bits = varying_bits; bits != 0; bits >>= 1) {
        ++effective_key_bits;
    }

    Array<T> buf(n);
    auto* dst = buf.data();
    for (std::size_t shift = 0; shift < effective_key_bits; shift += RadixBits) {
        // The first histogram uses the full digit even if fewer bits vary
        const auto remaining_bits = shift == 0 ? key_bits : effective_key_bits - shift;
        const auto bucket_count = std::size_t{1} << std::min(RadixBits, remaining_bits);
        const std::uint64_t bucket_mask = bucket_count - 1;
        if (((varying_bits >> shift) & bucket_mask) == 0) {
            continue;
        }
        if (shift != 0) {
            std::fill_n(counts.data(), n_chunks * bucket_count, 0);
            pool.parallel_for_chunks(n, [&](std::size_t start, std::size_t stop, std::size_t chunk_id) {
                auto* local_counts = counts.data() + chunk_id * bucket_count;
                for (std::size_t i = start; i < stop; ++i) {
                    const auto value = std::invoke(key, static_cast<const T&>(src[i]));
                    const auto bucket = (value >> shift) & bucket_mask;
                    ++local_counts[static_cast<std::size_t>(bucket)];
                }
            });
        }

        // Assign offsets in input chunk order to preserve stability within each bucket
        std::size_t cursor = 0;
        for (std::size_t bucket_i = 0; bucket_i < bucket_count; ++bucket_i) {
            const auto bucket = ascending ? bucket_i : bucket_count - bucket_i - 1;
            for (std::size_t chunk_id = 0; chunk_id < n_chunks; ++chunk_id) {
                auto& value = counts[chunk_id * bucket_count + bucket];
                const auto count = value;
                value = cursor;
                cursor += count;
            }
        }

        pool.parallel_for_chunks(n, [&](std::size_t start, std::size_t stop, std::size_t chunk_id) {
            auto* local_offsets = counts.data() + chunk_id * bucket_count;
            for (std::size_t i = start; i < stop; ++i) {
                const auto bucket = (std::invoke(key, static_cast<const T&>(src[i])) >> shift) & bucket_mask;
                const auto dst_i = local_offsets[static_cast<std::size_t>(bucket)]++;
                dst[dst_i] = src[i];
            }
        });

        std::swap(src, dst);
    }
    if (src == buf.data()) {
        if constexpr (std::is_same_v<Container, Array<T>>) {
            values.swap(buf);
        } else {
            std::copy_n(src, n, values.data());
        }
    }
}

/**
 * @brief Stable parallel LSD radix sort over an unsigned integral key in ascending order.
 *
 * @tparam RadixBits Number of key bits per pass, from 1 to 16 (default 16).
 */
template <std::size_t RadixBits = 16, typename Container, typename KeyFn>
void lsd_radix_sort(
    Container& values,
    KeyFn key,
    ThreadPool& pool
) {
    lsd_radix_sort<RadixBits>(values, key, true, pool);
}

/**
 * @brief Stable parallel LSD radix sort of unsigned integral values in ascending order.
 *
 * @tparam RadixBits Number of key bits per pass, from 1 to 16 (default 16).
 */
template <std::size_t RadixBits = 16, typename Container>
void lsd_radix_sort(
    Container& values,
    ThreadPool& pool
) {
    const auto identity = [](const auto& value) -> const auto& {
        return value;
    };
    lsd_radix_sort<RadixBits>(values, identity, true, pool);
}

/**
 * @brief Stable serial LSD radix sort over an unsigned integral key in ascending order.
 *
 * @tparam RadixBits Number of key bits per pass, from 1 to 16 (default 16).
 */
template <std::size_t RadixBits = 16, typename Container, typename KeyFn>
void lsd_radix_sort(
    Container& values,
    KeyFn key
) {
    ThreadPool pool(1);
    lsd_radix_sort<RadixBits>(values, key, true, pool);
}

} // namespace seqwin::internal
