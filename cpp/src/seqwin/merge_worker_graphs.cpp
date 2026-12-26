#include "seqwin/merge_worker_graphs.hpp"

#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "seqwin/array.hpp"
#include "seqwin/build_worker_graph.hpp"
#include "seqwin/graph.hpp"
#include "utils/logging.hpp"
#include "utils/radix_sort.hpp"
#include "utils/thread_pool.hpp"

namespace seqwin::internal {
namespace {

/**
 * @brief Low-memory worker node materialized from a `WorkerGraph::nodes` entry.
 *
 * K-mer count and worker ID share a packed 64-bit representation,
 * using 48 and 16 bits, respectively.
 */
struct WorkerNode {
    WorkerNode() noexcept = default;

    WorkerNode(
        std::uint64_t hash_,
        std::size_t count_,
        std::size_t worker_id_
    )
        : hash(hash_),
          packed_(pack(count_, worker_id_))
    {}

    /** Hash value of the k-mers represented by this node. */
    std::uint64_t hash;
    /** Number of k-mers represented by this node. */
    std::size_t count() const noexcept {
        return static_cast<std::size_t>(packed_ >> worker_id_bits);
    }
    /** ID of the originating logical worker. */
    std::size_t worker_id() const noexcept {
        return static_cast<std::size_t>(packed_ & worker_mask);
    }

private:
    static constexpr unsigned count_bits = 64 - worker_id_bits;
    static constexpr std::uint64_t count_max = (std::uint64_t{1} << count_bits) - 1;
    static constexpr std::uint64_t worker_mask = (std::uint64_t{1} << worker_id_bits) - 1;

    static std::uint64_t pack(
        std::size_t count,
        std::size_t worker_id
    ) {
        if (count > count_max) {
            throw std::overflow_error("Worker-node k-mer count exceeds 48-bit range");
        }
        return
            (static_cast<std::uint64_t>(count) << worker_id_bits) |
            static_cast<std::uint64_t>(worker_id);
    }
    std::uint64_t packed_;
};

/**
 * @brief Standard worker node materialized from a `WorkerGraph::nodes` entry.
 *
 * `offset` and `count()` define a range in `WorkerGraph::kmers`.
 */
struct WorkerNodeStd : WorkerNode {
    WorkerNodeStd() noexcept = default;

    WorkerNodeStd(
        std::uint64_t hash_,
        std::size_t offset_,
        std::size_t count_,
        std::size_t worker_id_
    )
        : WorkerNode(hash_, count_, worker_id_),
          offset(offset_)
    {}

    /** Offset into `WorkerGraph::kmers` for this node. */
    std::size_t offset;
};

static_assert(std::is_default_constructible_v<WorkerNode>);
static_assert(std::is_copy_assignable_v<WorkerNode>);
static_assert(std::is_trivially_copyable_v<WorkerNode>);
static_assert(std::is_default_constructible_v<WorkerNodeStd>);
static_assert(std::is_copy_assignable_v<WorkerNodeStd>);
static_assert(std::is_trivially_copyable_v<WorkerNodeStd>);

/**
 * @brief Worker edge materialized from a `WorkerGraph::edges` entry.
 *
 * Endpoints start as hashes and are converted in place to global node indices.
 * The weight can aggregate contributions from multiple workers.
 */
struct WorkerEdge {
    /** First endpoint hash or global node index. */
    std::uint64_t first;
    /** Second endpoint hash or global node index. */
    std::uint64_t second;
    /** Number of assemblies where the endpoints are adjacent. */
    std::size_t weight;
};

/**
 * @brief Metadata for one contiguous chunk of sorted worker nodes.
 */
struct NodeChunk {
    /** Start of this chunk in `worker_nodes`. Might be in the middle of a hash run. */
    std::size_t start = 0;
    /** End of this chunk in `worker_nodes`. */
    std::size_t stop = 0;
    /** Output offset into `Nodes::hashes` and `Nodes::offsets`. */
    std::size_t node_offset = 0;
    /** Number of final nodes whose hash runs start in this chunk. */
    std::size_t node_count = 0;
    /** Output offset into `Nodes::kmers`. */
    std::size_t kmer_offset = 0;
    /** Number of k-mers represented by the nodes in this chunk. */
    std::size_t kmer_count = 0;
    /** Number of worker nodes from each worker in this chunk. */
    Array<std::size_t> worker_counts;
};

/**
 * @brief Metadata for one contiguous chunk of sorted worker edges.
 */
struct EdgeChunk {
    /** Start of this chunk in `worker_edges`. Might be in the middle of a run. */
    std::size_t start = 0;
    /**
     * Number of valid compacted edges stored starting at `start`.
     * Edges later in the chunk are stale after compaction.
     */
    std::size_t compact_count = 0;
    /** Output offset into the final edge array. */
    std::size_t offset = 0;
    /** True if the first compacted edge was merged into an earlier chunk. */
    bool skip_first = false;
};

/**
 * @brief Merge worker-local FASTA record offsets.
 */
Array<std::uint32_t> merge_record_offsets(
    Array<WorkerGraph>& graphs,
    std::size_t n_assemblies
) {
    if (graphs.size() == 1) {
        // No worker ran for empty input, but the final graph requires a zero sentinel
        if (n_assemblies == 0) {
            return Array<std::uint32_t>(1, 0);
        }
        return std::move(graphs[0].record_offsets);
    }

    // Record index offsets by assembly
    Array<std::uint32_t> record_offsets(n_assemblies + 1);
    record_offsets.front() = 0;
    std::uint32_t total_records = 0;
    for (auto& graph : graphs) {
        auto& offsets = graph.record_offsets;

        const auto base = total_records;
        if (offsets.back() > std::numeric_limits<std::uint32_t>::max() - total_records) {
            throw std::runtime_error("Total number of FASTA records exceeds uint32 range");
        }
        total_records += offsets.back();

        for (std::size_t i = 1; i < offsets.size(); ++i) {
            record_offsets[graph.assembly_start + i] = base + offsets[i];
        }
        offsets.reset();
    }
    return record_offsets;
}

/**
 * @brief Materialize worker-local nodes and edges into contiguous arrays in worker order.
 *
 * Worker-local segmented storage is released as it is consumed.
 */
template <typename WorkerNodeT>
std::pair<Array<WorkerNodeT>, Array<WorkerEdge>> materialize_worker_arrays(
    Array<WorkerGraph>& graphs,
    utils::ThreadPool& pool
) {
    static constexpr bool low_memory = std::same_as<WorkerNodeT, WorkerNode>;

    Array<std::size_t> node_offsets(graphs.size() + 1);
    Array<std::size_t> edge_offsets(graphs.size() + 1);
    node_offsets.front() = 0;
    edge_offsets.front() = 0;
    for (std::size_t i = 0; i < graphs.size(); ++i) {
        node_offsets[i + 1] = node_offsets[i] + graphs[i].nodes.size();
        edge_offsets[i + 1] = edge_offsets[i] + graphs[i].edges.size();
    }
    Array<WorkerNodeT> worker_nodes(node_offsets.back());
    Array<WorkerEdge> worker_edges(edge_offsets.back());

    pool.parallel_for(graphs.size(), [&](std::size_t worker_id) {
        auto& graph = graphs[worker_id];
        const auto node_offset = node_offsets[worker_id];
        const auto edge_offset = edge_offsets[worker_id];

        if constexpr (low_memory) {
            consume_segments(graph.nodes, [&](std::size_t i, const auto& node) {
                const auto& [hash, count] = node;
                worker_nodes[node_offset + i] = WorkerNode{hash, count, worker_id};
            });
        } else {
            // Recover k-mer counts from consecutive starting offsets
            std::size_t next_offset = graph.n_kmers;
            consume_segments(graph.nodes, [&](std::size_t i, const auto& node) {
                const auto& [hash, offset] = node;
                worker_nodes[node_offset + i] = WorkerNodeStd{
                    hash, offset, next_offset - offset, worker_id
                };
                next_offset = offset;
            });
        }
        consume_segments(graph.edges, [&](std::size_t i, const auto& edge) {
            const auto& [key, value] = edge;
            worker_edges[edge_offset + i] = WorkerEdge{key.first, key.second, value.weight};
        });
    });

    return {std::move(worker_nodes), std::move(worker_edges)};
}

/**
 * @brief Sort worker nodes by hash and compute node chunk metadata.
 *
 * Also builds `Nodes::hashes` to allow early edge merging and reduce peak memory.
 * This requires an additional scan over `worker_nodes`.
 */
template <typename WorkerNodeT>
Array<NodeChunk> prepare_node_chunks(
    Array<WorkerNodeT>& worker_nodes,
    std::size_t n_workers,
    Array<std::uint64_t>& hashes,
    utils::ThreadPool& pool
) {
    if (worker_nodes.empty()) {
        hashes.reset();
        return {};
    }
    static constexpr bool low_memory = std::same_as<WorkerNodeT, WorkerNode>;

    // Stable sort keeps each hash run in worker order
    // Workers process assembly ranges in order, so the k-mers of
    // each final node are ordered by global FASTA record index
    utils::lsd_radix_sort(worker_nodes, &WorkerNodeT::hash, pool);
    const auto n_chunks = std::min(pool.size(), worker_nodes.size());
    Array<NodeChunk> chunks(n_chunks);

    pool.parallel_for_chunks(worker_nodes.size(), [&](
        std::size_t start, std::size_t stop, std::size_t chunk_id
    ) {
        NodeChunk chunk;
        chunk.start = start;
        chunk.stop = stop;
        if constexpr (low_memory) {
            chunk.worker_counts = Array<std::size_t>(n_workers, 0);
        }
        for (std::size_t i = start; i < stop; ++i) {
            const auto& worker_node = worker_nodes[i];
            if constexpr (low_memory) {
                ++chunk.worker_counts[worker_node.worker_id()];
            }
            if (i == 0 || worker_nodes[i - 1].hash != worker_node.hash) {
                ++chunk.node_count;
            }
            chunk.kmer_count += worker_node.count();
        }
        chunks[chunk_id] = std::move(chunk);
    });

    // Prefixing k-mer counts keeps kmer_offset correct even when a hash run crosses chunks
    std::size_t node_cursor = 0;
    std::size_t kmer_cursor = 0;
    for (auto& chunk : chunks) {
        chunk.node_offset = node_cursor;
        chunk.kmer_offset = kmer_cursor;
        node_cursor += chunk.node_count;
        kmer_cursor += chunk.kmer_count;
    }

    hashes = Array<std::uint64_t>(node_cursor);
    pool.parallel_for(n_chunks, [&](std::size_t chunk_id) {
        const auto& chunk = chunks[chunk_id];
        std::size_t node_cursor = chunk.node_offset;
        for (std::size_t i = chunk.start; i < chunk.stop; ++i) {
            if (i == 0 || worker_nodes[i - 1].hash != worker_nodes[i].hash) {
                hashes[node_cursor++] = worker_nodes[i].hash;
            }
        }
        if (node_cursor != chunk.node_offset + chunk.node_count) {
            throw std::logic_error("Merge chunk produced unexpected node count");
        }
    });
    return chunks;
}

/**
 * @brief Build `Nodes::offsets` and process each worker node.
 *
 * Used for both standard and low-memory modes.
 * Requires non-empty chunks. Callers handle empty graphs.
 */
template <typename WorkerNodeT, typename VisitWorkerNode>
void merge_node_chunks(
    const Array<WorkerNodeT>& worker_nodes,
    const Array<NodeChunk>& chunks,
    Nodes& nodes,
    utils::ThreadPool& pool,
    VisitWorkerNode&& visit_worker_node
) {
    nodes.offsets = Array<std::size_t>(nodes.size() + 1);

    pool.parallel_for(chunks.size(), [&](std::size_t chunk_id) {
        const auto& chunk = chunks[chunk_id];
        std::size_t node_cursor = chunk.node_offset;
        std::size_t kmer_cursor = chunk.kmer_offset;

        for (std::size_t i = chunk.start; i < chunk.stop; ++i) {
            const auto& worker_node = worker_nodes[i];
            if (i == 0 || worker_nodes[i - 1].hash != worker_node.hash) {
                nodes.offsets[node_cursor++] = kmer_cursor;
            }
            visit_worker_node(worker_node, kmer_cursor, chunk_id);
            kmer_cursor += worker_node.count();
        }
        if (node_cursor != chunk.node_offset + chunk.node_count) {
            throw std::logic_error("Merge chunk produced unexpected node count");
        }
        if (kmer_cursor != chunk.kmer_offset + chunk.kmer_count) {
            throw std::logic_error("Merge chunk produced unexpected k-mer count");
        }
    });
    nodes.offsets[nodes.size()] = chunks.back().kmer_offset + chunks.back().kmer_count;
}

/**
 * @brief Call `merge_node_chunks` and materialize `Nodes::kmers` for standard mode.
 *
 * Returns an empty `KmerMaps` for consistency with the low-memory overload.
 * The memory of `worker_nodes` and `WorkerGraph::kmers` is released before returning.
 */
KmerMaps merge_nodes(
    Array<WorkerNodeStd>& worker_nodes,
    const Array<NodeChunk>& chunks,
    Array<WorkerGraph>& graphs,
    Graph& graph,
    utils::ThreadPool& pool
) {
    utils::log(utils::LogLevel::DEBUG, "- Merging worker nodes and materializing k-mers...");
    auto& nodes = graph.nodes;
    const auto& record_offsets = graph.record_offsets;

    if (worker_nodes.empty()) {
        nodes.kmers.reset();
        nodes.offsets = Array<std::size_t>(1, 0);
        return {};
    }

    nodes.kmers = Array<Kmer>(chunks.back().kmer_offset + chunks.back().kmer_count);
    merge_node_chunks(worker_nodes, chunks, nodes, pool, [&](
        const WorkerNodeStd& worker_node,
        std::size_t kmer_cursor,
        std::size_t
    ) {
        const auto& worker_graph = graphs[worker_node.worker_id()];
        const auto record_offset = record_offsets[worker_graph.assembly_start];
        const auto* begin = worker_graph.kmers.data() + worker_node.offset;
        std::transform(
            begin,
            begin + worker_node.count(),
            nodes.kmers.data() + kmer_cursor,
            [record_offset](Kmer kmer) {
                kmer.record_idx += record_offset;
                return kmer;
            }
        );
    });

    worker_nodes.reset();
    for (auto& worker_graph : graphs) {
        worker_graph.kmers.reset();
    }
    return {};
}

/**
 * @brief Call `merge_node_chunks` and build `KmerMaps` for low-memory mode.
 *
 * The memory of `worker_nodes` is released before returning.
 */
KmerMaps merge_nodes(
    Array<WorkerNode>& worker_nodes,
    Array<NodeChunk>& chunks,
    const Array<WorkerGraph>& graphs,
    Graph& graph,
    utils::ThreadPool& pool
) {
    utils::log(utils::LogLevel::DEBUG, "- Merging worker nodes and constructing k-mer maps...");
    auto& nodes = graph.nodes;

    const std::size_t n_workers = graphs.size();
    KmerMaps kmer_maps(n_workers);
    if (worker_nodes.empty()) {
        nodes.offsets = Array<std::size_t>(1, 0);
        return kmer_maps;
    }
    using MapEntries = KmerMap::value_container_type;

    // Dense key/value pairs for each KmerMap
    Array<MapEntries> map_entries(n_workers);
    pool.parallel_for(n_workers, [&](std::size_t worker_id) {
        map_entries[worker_id].resize(graphs[worker_id].n_nodes);
    });

    // Convert per-chunk worker counts to write cursors into map_entries
    for (std::size_t worker_id = 0; worker_id < n_workers; ++worker_id) {
        std::size_t cursor = 0;
        for (auto& chunk : chunks) {
            auto& chunk_cursor = chunk.worker_counts[worker_id];
            const auto count = chunk_cursor;
            chunk_cursor = cursor;
            cursor += count;
        }
        if (cursor != graphs[worker_id].n_nodes) {
            throw std::logic_error("K-mer map entry count does not match worker node count");
        }
    }

    merge_node_chunks(worker_nodes, chunks, nodes, pool, [&](
        const WorkerNode& worker_node,
        std::size_t kmer_cursor,
        std::size_t chunk_id
    ) {
        const auto worker_id = worker_node.worker_id();
        auto& cursor = chunks[chunk_id].worker_counts[worker_id];
        map_entries[worker_id][cursor++] = {worker_node.hash, kmer_cursor};
    });
    worker_nodes.reset();

    // Adopt the populated dense arrays and build bucket metadata
    pool.parallel_for(n_workers, [&](std::size_t worker_id) {
        auto& entries = map_entries[worker_id];
        if (!entries.empty()) {
            kmer_maps[worker_id].replace_unique(std::move(entries));
        }
    });
    return kmer_maps;
}

/**
 * @brief Convert worker edge endpoints from hashes to node indices, and aggregate weights.
 *
 * `hashes` must contain unique node hashes in ascending order (the final node order).
 * The memory of `worker_edges` is released before returning.
 */
Array<Edge> merge_edges(
    Array<WorkerEdge>& worker_edges,
    const Array<std::uint64_t>& hashes,
    utils::ThreadPool& pool
) {
    if (worker_edges.empty()) {
        return {};
    }
    const auto convert_endpoint = [&](
        std::uint64_t endpoint,
        const std::uint64_t*& hash
    ) {
        while (hash != hashes.end() && *hash < endpoint) {
            ++hash;
        }
        if (hash == hashes.end() || *hash != endpoint) {
            throw std::logic_error("Worker edge endpoint hash does not match a node");
        }
        return static_cast<std::size_t>(hash - hashes.begin());
    };

    // Convert second endpoints to node indices
    utils::lsd_radix_sort(worker_edges, &WorkerEdge::second, pool);
    pool.parallel_for_chunks(worker_edges.size(), [&](
        std::size_t start, std::size_t stop, std::size_t
    ) {
        auto* begin = worker_edges.data() + start;
        const auto* end = worker_edges.data() + stop;
        const auto* hash = std::ranges::lower_bound(hashes, begin->second);

        for (auto* edge = begin; edge != end; ++edge) {
            edge->second = convert_endpoint(edge->second, hash);
        }
    });

    // Duplicate edges are contiguous after sorting by the first endpoint
    utils::lsd_radix_sort(worker_edges, &WorkerEdge::first, pool);
    // Convert first endpoints and compact duplicate runs in each chunk, in parallel
    // Runs crossing chunk boundaries are handled later
    Array<EdgeChunk> chunks(std::min(pool.size(), worker_edges.size()));
    pool.parallel_for_chunks(worker_edges.size(), [&](
        std::size_t start, std::size_t stop, std::size_t chunk_id
    ) {
        auto* begin = worker_edges.data() + start;
        const auto* end = worker_edges.data() + stop;
        const auto* hash = std::ranges::lower_bound(hashes, begin->first);

        // Compacted edges are written to the prefix of this chunk
        auto* write = begin;
        for (const auto* read = begin; read != end; ++read) {
            const auto node_idx = convert_endpoint(read->first, hash);
            if (
                write != begin &&
                write[-1].first == node_idx &&
                write[-1].second == read->second
            ) {
                write[-1].weight += read->weight;
            } else {
                *write++ = WorkerEdge{
                    node_idx, read->second, read->weight
                };
            }
        }
        chunks[chunk_id].start = start;
        chunks[chunk_id].compact_count = write - begin;
    });

    // Merge duplicate runs crossing chunk boundaries
    // Now we only care about the first EdgeChunk::compact_count edges of each chunk
    // Edges after that are stale
    std::size_t n_edges = 0;
    WorkerEdge* previous = nullptr;
    for (auto& chunk : chunks) {
        // If the first edge in this chunk is a duplicate,
        // fold its weight into the last edge of an earlier chunk
        auto& first = worker_edges[chunk.start];
        if (
            previous &&
            previous->first == first.first &&
            previous->second == first.second
        ) {
            previous->weight += first.weight;
            chunk.skip_first = true;
        }
        chunk.offset = n_edges;
        const std::size_t skip = chunk.skip_first;
        n_edges += chunk.compact_count - skip;

        // If this chunk contains only a continuation of a duplicate run, keep
        // previous at the earlier owner so the run can span many chunks.
        if (chunk.compact_count > skip) {
            previous = &worker_edges[chunk.start + chunk.compact_count - 1];
        }
    }

    Array<Edge> edges(n_edges);
    pool.parallel_for(chunks.size(), [&](std::size_t chunk_id) {
        const auto& chunk = chunks[chunk_id];
        const std::size_t skip = chunk.skip_first;

        const auto* begin = worker_edges.data() + chunk.start;
        std::transform(
            begin + skip,
            begin + chunk.compact_count,
            edges.data() + chunk.offset,
            [](const WorkerEdge& edge) {
                return Edge{
                    .first = static_cast<std::size_t>(edge.first),
                    .second = static_cast<std::size_t>(edge.second),
                    .weight = edge.weight
                };
            }
        );
    });
    worker_edges.reset();

    // Sort by descending weight, bounded by the uint32 assembly count
    utils::lsd_radix_sort(edges, [](const Edge& edge) noexcept {
        return static_cast<std::uint32_t>(edge.weight);
    }, false, pool);
    return edges;
}

/**
 * @brief Merge worker graphs using the node type for the selected mode.
 */
template <typename WorkerNodeT>
KmerMaps merge_worker_graphs_impl(
    Array<WorkerGraph>& graphs,
    Graph& graph,
    utils::ThreadPool& pool
) {
    utils::log(utils::LogLevel::DEBUG, "- Materializing worker nodes and edges...");
    auto [worker_nodes, worker_edges] = materialize_worker_arrays<WorkerNodeT>(graphs, pool);

    utils::log(utils::LogLevel::DEBUG, "- Preparing to merge worker nodes...");
    auto chunks = prepare_node_chunks(worker_nodes, graphs.size(), graph.nodes.hashes, pool);
    utils::logf(utils::LogLevel::DEBUG, "- Found {:L} unique nodes", graph.nodes.size());

    // Merge edges as soon as `Nodes::hashes` is built to reduce peak memory
    utils::log(utils::LogLevel::DEBUG, "- Merging worker edges...");
    graph.edges = merge_edges(worker_edges, graph.nodes.hashes, pool);
    utils::logf(utils::LogLevel::DEBUG, "- Found {:L} unique edges", graph.edges.size());

    return merge_nodes(worker_nodes, chunks, graphs, graph, pool);
}

} // namespace

KmerMaps merge_worker_graphs(
    Array<WorkerGraph>& graphs,
    std::size_t n_assemblies,
    Graph& graph,
    utils::ThreadPool& pool,
    bool low_memory
) {
    graph.record_offsets = merge_record_offsets(graphs, n_assemblies);
    if (low_memory) {
        return merge_worker_graphs_impl<WorkerNode>(graphs, graph, pool);
    }
    return merge_worker_graphs_impl<WorkerNodeStd>(graphs, graph, pool);
}

} // namespace seqwin::internal
