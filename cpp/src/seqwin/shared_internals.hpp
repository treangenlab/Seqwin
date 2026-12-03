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
 * @brief Stable parallel LSD radix sort over an unsigned 64-bit key.
 *
 * Sorts `values` in place according to the key returned by `key`.
 * Use `ThreadPool(1)` to execute synchronously on the calling thread.
 *
 * Requirements:
 * @li `Container` provides mutable `data()` and `size()`.
 * @li Elements are default-constructible and copy-assignable.
 * @li Keys are unsigned 64-bit integral values.
 *
 * @tparam RadixBits Number of key bits per pass, from 1 to 16 (default 16).
 * @tparam Container Mutable contiguous container type.
 * @tparam KeyFn Key-extractor type accepted by `std::invoke`.
 * @param values Container to sort in place.
 * @param key Extractor returning the unsigned 64-bit key for an element.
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
    static_assert(sizeof(KeyType) == 8, "Radix-sort keys must be exactly 64 bits");
    static_assert(std::numeric_limits<KeyType>::digits == 64, "Radix-sort keys must be exactly 64 bits");

    const std::size_t n = values.size();
    if (n < 2) {
        return;
    }

    static constexpr std::size_t bucket_count = std::size_t{1} << RadixBits;
    static constexpr std::uint64_t bucket_mask = bucket_count - 1;

    Array<T> buf(n);
    auto* src = values.data();
    auto* dst = buf.data();
    const std::size_t n_chunks = std::min(pool.size(), n);
    // Zeroed before every radix pass
    Array<std::size_t> counts(n_chunks * bucket_count);

    for (std::size_t shift = 0; shift < 64; shift += RadixBits) {
        std::fill(counts.begin(), counts.end(), 0);

        pool.parallel_for_chunks(n, [&](std::size_t start, std::size_t stop, std::size_t chunk_id) {
            auto* local_counts = counts.data() + chunk_id * bucket_count;
            for (std::size_t i = start; i < stop; ++i) {
                const auto bucket = (std::invoke(key, static_cast<const T&>(src[i])) >> shift) & bucket_mask;
                ++local_counts[static_cast<std::size_t>(bucket)];
            }
        });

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
        std::copy_n(src, n, values.data());
    }
}

/**
 * @brief Stable parallel LSD radix sort over an unsigned 64-bit key in ascending order.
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
 * @brief Stable parallel LSD radix sort of unsigned 64-bit scalar values in ascending order.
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
 * @brief Stable serial LSD radix sort over an unsigned 64-bit key in ascending order.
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
