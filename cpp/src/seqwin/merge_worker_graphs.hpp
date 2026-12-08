#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <utility>

#include <ankerl/unordered_dense.h>

#include "seqwin/array.hpp"
#include "seqwin/build_worker_graph.hpp"
#include "seqwin/graph.hpp"
#include "utils/thread_pool.hpp"

namespace seqwin::internal {

using KmerMap = ankerl::unordered_dense::map<
    std::uint64_t,
    std::size_t,
    ankerl::unordered_dense::hash<std::uint64_t>,
    std::equal_to<std::uint64_t>,
    std::allocator<std::pair<std::uint64_t, std::size_t>>,
    ankerl::unordered_dense::bucket_type::group_big
>;

/**
 * @brief Per-worker maps from a k-mer hash to its offset in `Nodes::kmers`.
 *
 * Each worker/hash pair owns a disjoint segment inside `Nodes::kmers`.
 * During low-memory k-mer recomputing, these offsets are advanced as write cursors.
 */
using KmerMaps = Array<KmerMap>;

/**
 * @brief Merge worker-local k-mer graphs into a globally indexed graph.
 *
 * Unlike worker graphs, the merged graph has globally unique nodes sorted by hash,
 * edges with node indices as endpoints, and global FASTA record indices.
 *
 * In standard mode, materializes `graph.nodes.kmers`.
 * In low-memory mode, returns per-worker k-mer maps for second-pass recomputation.
 *
 * Global graph arrays are output directly in `graph`.
 * Edges are merged before k-mer materialization or map construction to reduce peak memory.
 * Worker-local arrays are released as they are consumed.
 */
KmerMaps merge_worker_graphs(
    Array<WorkerGraph>& graphs,
    std::size_t n_assemblies,
    Graph& graph,
    ThreadPool& pool,
    bool low_memory
);

} // namespace seqwin::internal
