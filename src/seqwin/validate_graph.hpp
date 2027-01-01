#pragma once

#include <cstddef>

#include "seqwin/graph.hpp"

namespace seqwin::internal {

/**
 * @brief Validate structural and content invariants of graph arrays.
 * Throws `std::invalid_argument` if a checked invariant is violated.
 *
 * Basic validation checks:
 * @li Array lengths and corresponding node and assembly dimensions.
 * @li Initial zero sentinels and applicable terminal offset values.
 * @li Assembly count within the uint32 range.
 *
 * Full validation additionally checks:
 * @li Strictly increasing `nodes.offsets` and nondecreasing `record_offsets` and `node_offsets`.
 * @li Strictly increasing node hashes.
 * @li Valid `Kmer::record_idx` values and nondecreasing `(record_idx, pos)` within each node.
 * @li Positive node prevalences bounded by assembly and occurrence counts.
 * @li Equality between the prevalence sum and assembly membership count.
 * @li Valid and strictly increasing node indices within each assembly.
 * @li Absence of node memberships in assemblies without FASTA records.
 * @li Valid, canonically ordered edge endpoints.
 * @li Positive edge weights bounded by assembly count and endpoint prevalences.
 * @li Nonincreasing edge weights and strictly increasing endpoint pairs within each weight.
 *
 * Full validation does not verify:
 * @li Exact correspondence between k-mer occurrences, node prevalences,
 *     and assembly memberships.
 * @li Uniqueness of edge endpoint pairs across different weights.
 * @li K-mer positions, hashes, or edge weights against the original sequences.
 */
void validate_graph(
    const GraphView& graph,
    bool full = false,
    std::size_t n_cpu = 1
);

} // namespace seqwin::internal
