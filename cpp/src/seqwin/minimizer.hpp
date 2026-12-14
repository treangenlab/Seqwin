#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace seqwin::internal {

/**
 * @brief Selected k-mer with separate hashes for window selection and graph nodes.
 */
struct Minimizer {
    std::uint64_t min_hash = 0;
    std::uint64_t out_hash = 0;
    std::size_t pos = 0;
    bool forward = false;
};

/**
 * @brief Select the rightmost minimum in each window of w valid k-mers.
 *
 * Emit each selected position once, in sequence order.
 */
std::vector<Minimizer> minimize_sequence(
    const std::string& seq,
    std::size_t k,
    std::size_t w
);

} // namespace seqwin::internal
