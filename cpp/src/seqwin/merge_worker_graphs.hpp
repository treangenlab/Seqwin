#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <utility>

#include <ankerl/huge_page_allocator.h>
#include <ankerl/unordered_dense.h>

#include "seqwin/array.hpp"
#include "seqwin/build_worker_graph.hpp"
#include "seqwin/graph.hpp"
#include "utils/thread_pool.hpp"

namespace seqwin::internal {

/** Number of bits reserved for worker ID in `WorkerNodeLM`. */
inline constexpr unsigned worker_id_bits = 16;
/** Maximum number of logical workers representable by `WorkerNodeLM`. */
inline constexpr std::size_t max_workers = std::size_t{1} << worker_id_bits;

using KmerMap = ankerl::unordered_dense::huge_page::map<
    std::uint64_t,
    std::size_t,
    ankerl::unordered_dense::hash<std::uint64_t>,
    std::equal_to<std::uint64_t>,
    ankerl::unordered_dense::bucket_type::group_big
>;

/**
 * @brief Per-worker maps from a k-mer hash to its offset in `Nodes::kmers`.
 *
 * Each worker/hash pair owns a disjoint range inside `Nodes::kmers`.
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
 * Edges are merged before k-mer materialization or map construction to reduce peak memory.
 * Worker-local arrays are released as they are consumed.
 *
 * Final graph arrays are output directly in `graph`.
 */
KmerMaps merge_worker_graphs(
    Array<WorkerGraph>& graphs,
    std::size_t n_assemblies,
    Graph& graph,
    ThreadPool& pool,
    bool low_memory
);

} // namespace seqwin::internal
