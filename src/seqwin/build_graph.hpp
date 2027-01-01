#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "seqwin/graph_storage.hpp"

namespace seqwin::internal {

/**
 * @brief Construct a complete `GraphHeap` from input assemblies.
 *
 * `build_worker_graph()` constructs a `WorkerGraph` for each contiguous assembly range.
 * `merge_worker_graphs()` merges these worker graphs into globally indexed arrays.
 *
 * In low-memory mode, `recompute_kmers()` materializes `Nodes::kmers`
 * using the `KmerMaps` returned by `merge_worker_graphs()`.
 *
 * `build_assembly_nodes()` constructs `GraphHeap::assembly_nodes`, `GraphHeap::node_offsets`,
 * and `Nodes::prevalences` after all k-mers have been materialized.
 */
GraphHeap build_graph(
    const std::vector<std::string>& assembly_paths,
    std::size_t kmerlen,
    std::size_t windowsize,
    std::size_t n_cpu,
    bool low_memory
);

} // namespace seqwin::internal
