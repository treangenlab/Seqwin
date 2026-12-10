#include "seqwin/merge_worker_graphs.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "seqwin/array.hpp"
#include "seqwin/build_worker_graph.hpp"
#include "seqwin/graph.hpp"
#include "seqwin/shared_internals.hpp"
#include "utils/logging.hpp"
#include "utils/thread_pool.hpp"

namespace seqwin::internal {
namespace {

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
     * Entries later in the chunk are stale after compaction.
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
    for (auto& worker_graph : graphs) {
        auto& local_offsets = worker_graph.record_offsets;

        const auto base = total_records;
        if (local_offsets.back() > std::numeric_limits<std::uint32_t>::max() - total_records) {
            throw std::runtime_error("Total number of FASTA records exceeds uint32 range");
        }
        total_records += local_offsets.back();

        for (std::size_t i = 1; i < local_offsets.size(); ++i) {
            record_offsets[worker_graph.assembly_start + i] = base + local_offsets[i];
        }
        local_offsets.reset();
    }
    return record_offsets;
}

/**
 * @brief Concatenate worker-local graph arrays in worker order.
 *
 * The materializer consumes each worker's entries and releases their segments.
 */
template <typename T, typename Entries, typename Materialize>
Array<T> concat_worker_arrays(
    Array<WorkerGraph>& graphs,
    Entries WorkerGraph::* member,
    ThreadPool& pool,
    Materialize&& materialize
) {
    if (graphs.empty()) {
        return {};
    }

    Array<std::size_t> offsets(graphs.size() + 1);
    offsets.front() = 0;
    for (std::size_t i = 0; i < graphs.size(); ++i) {
        offsets[i + 1] = offsets[i] + (graphs[i].*member).size();
    }
    Array<T> out(offsets.back());

    pool.parallel_for(graphs.size(), [&](std::size_t worker_id) {
        auto& graph = graphs[worker_id];
        auto& entries = graph.*member;
        if (!entries.empty()) {
            materialize(
                graph,
                entries,
                out.data() + offsets[worker_id],
                worker_id
            );
        }
    });

    return out;
}

/**
 * @brief Sort worker-local nodes, compute node chunk metadata, and build `Nodes::hashes`.
 */
template <typename WorkerNodeT>
Array<NodeChunk> prepare_node_chunks(
    Array<WorkerNodeT>& worker_nodes,
    Nodes& nodes,
    std::size_t n_workers,
    ThreadPool& pool
) {
    if (worker_nodes.empty()) {
        nodes.hashes.reset();
        return {};
    }
    static constexpr bool low_memory = std::is_same_v<WorkerNodeT, WorkerNodeLM>;

    lsd_radix_sort(worker_nodes, &WorkerNodeT::hash, pool);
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

    nodes.hashes = Array<std::uint64_t>(node_cursor);
    pool.parallel_for(n_chunks, [&](std::size_t chunk_id) {
        const auto& chunk = chunks[chunk_id];
        std::size_t node_cursor = chunk.node_offset;
        for (std::size_t i = chunk.start; i < chunk.stop; ++i) {
            if (i == 0 || worker_nodes[i - 1].hash != worker_nodes[i].hash) {
                nodes.hashes[node_cursor++] = worker_nodes[i].hash;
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
    ThreadPool& pool,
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
 * @brief Call `merge_node_chunks` and build `Nodes::kmers` for standard mode.
 *
 * The memory of `worker_nodes` and `WorkerGraph::kmers` is released before returning.
 */
void merge_nodes(
    Array<WorkerNode>& worker_nodes,
    const Array<NodeChunk>& chunks,
    Nodes& nodes,
    const Array<std::uint32_t>& record_offsets,
    Array<WorkerGraph>& graphs,
    ThreadPool& pool
) {
    if (worker_nodes.empty()) {
        nodes.kmers.reset();
        nodes.offsets = Array<std::size_t>(1, 0);
        return;
    }

    nodes.kmers = Array<Kmer>(chunks.back().kmer_offset + chunks.back().kmer_count);
    merge_node_chunks(worker_nodes, chunks, nodes, pool, [&](
        const WorkerNode& worker_node,
        std::size_t kmer_cursor,
        std::size_t
    ) {
        const auto& worker_graph = graphs[worker_node.worker_id()];
        const auto& local_kmers = worker_graph.kmers;
        const auto record_offset = record_offsets[worker_graph.assembly_start];
        const auto* begin = local_kmers.data() + worker_node.offset;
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
}

/**
 * @brief Call `merge_node_chunks` and build `KmerMaps` for low-memory mode.
 *
 * The memory of `worker_nodes` is released before returning.
 */
KmerMaps merge_nodes_lm(
    Array<WorkerNodeLM>& worker_nodes,
    Array<NodeChunk>& chunks,
    Nodes& nodes,
    const Array<WorkerGraph>& graphs,
    ThreadPool& pool
) {
    const std::size_t n_workers = graphs.size();
    KmerMaps kmer_maps(n_workers);
    if (worker_nodes.empty()) {
        nodes.offsets = Array<std::size_t>(1, 0);
        return kmer_maps;
    }
    using MapEntries = KmerMap::value_container_type;

    // Dense key/value arrays for each KmerMap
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
            throw std::logic_error("Worker-node scatter count does not match worker graph");
        }
    }

    merge_node_chunks(worker_nodes, chunks, nodes, pool, [&](
        const WorkerNodeLM& worker_node,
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
 * @brief Convert worker-local edge endpoints from hashes to node indices, and merge duplicates.
 *
 * `hashes` must contain the unique node hashes in ascending order (the final node order).
 * The memory of `worker_edges` is released before returning.
 */
Array<Edge> merge_edges(
    Array<WorkerEdge>& worker_edges,
    const Array<std::uint64_t>& hashes,
    ThreadPool& pool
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
            throw std::logic_error("Edge endpoint does not correspond to a node");
        }
        return static_cast<std::size_t>(hash - hashes.begin());
    };

    // Convert second endpoints to node indices
    lsd_radix_sort(worker_edges, &WorkerEdge::second, pool);
    pool.parallel_for_chunks(worker_edges.size(), [&](
        std::size_t start, std::size_t stop, std::size_t
    ) {
        auto* begin = worker_edges.data() + start;
        const auto* end = worker_edges.data() + stop;
        const auto* hash = std::lower_bound(hashes.begin(), hashes.end(), begin->second);

        for (auto* edge = begin; edge != end; ++edge) {
            edge->second = convert_endpoint(edge->second, hash);
        }
    });

    // Duplicate edges are contiguous after the second sort
    lsd_radix_sort(worker_edges, &WorkerEdge::first, pool);
    // Convert first endpoints and compact duplicate runs in each chunk, in parallel
    // Runs crossing chunk boundaries are handled later
    Array<EdgeChunk> chunks(std::min(pool.size(), worker_edges.size()));
    pool.parallel_for_chunks(worker_edges.size(), [&](
        std::size_t start, std::size_t stop, std::size_t chunk_id
    ) {
        auto* begin = worker_edges.data() + start;
        const auto* end = worker_edges.data() + stop;
        const auto* hash = std::lower_bound(hashes.begin(), hashes.end(), begin->first);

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
    // Entries after that are stale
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
                    static_cast<std::size_t>(edge.first),
                    static_cast<std::size_t>(edge.second),
                    edge.weight
                };
            }
        );
    });
    worker_edges.reset();

    // Sort by descending weight, bounded by the uint32 assembly count
    lsd_radix_sort(edges, [](const Edge& edge) noexcept {
        return static_cast<std::uint32_t>(edge.weight);
    }, false, pool);
    return edges;
}

} // namespace

KmerMaps merge_worker_graphs(
    Array<WorkerGraph>& graphs,
    std::size_t n_assemblies,
    Graph& graph,
    ThreadPool& pool,
    bool low_memory
) {
    graph.record_offsets = merge_record_offsets(graphs, n_assemblies);

    log_python(LogLevel::DEBUG, "- Preparing to merge worker nodes...");
    Array<WorkerNode> worker_nodes;
    Array<WorkerNodeLM> worker_nodes_lm;
    Array<NodeChunk> chunks;
    if (low_memory) {
        worker_nodes_lm = concat_worker_arrays<WorkerNodeLM>(
            graphs,
            &WorkerGraph::nodes,
            pool,
            [](auto&, auto& entries, WorkerNodeLM* out, std::size_t worker_id) {
                consume_segments(entries, [&](std::size_t i, const auto& entry) {
                    const auto& [hash, count] = entry;
                    out[i] = WorkerNodeLM{hash, count, worker_id};
                });
            }
        );
        chunks = prepare_node_chunks(worker_nodes_lm, graph.nodes, graphs.size(), pool);
    } else {
        worker_nodes = concat_worker_arrays<WorkerNode>(
            graphs,
            &WorkerGraph::nodes,
            pool,
            [](const auto& graph, auto& entries, WorkerNode* out, std::size_t worker_id) {
                std::size_t next_offset = graph.n_kmers;
                consume_segments(entries, [&](std::size_t i, const auto& entry) {
                    const auto& [hash, offset] = entry;
                    out[i] = WorkerNode{hash, offset, next_offset - offset, worker_id};
                    next_offset = offset;
                });
            }
        );
        chunks = prepare_node_chunks(worker_nodes, graph.nodes, graphs.size(), pool);
    }
    log_python(LogLevel::DEBUG, "- Found ", graph.nodes.size(), " unique nodes");

    // Edges are merged before nodes to reduce peak memory
    log_python(LogLevel::DEBUG, "- Merging worker edges...");
    auto worker_edges = concat_worker_arrays<WorkerEdge>(
        graphs,
        &WorkerGraph::edges,
        pool,
        [](auto&, auto& entries, WorkerEdge* out, std::size_t) {
            consume_segments(entries, [&](std::size_t i, const auto& entry) {
                const auto& [key, state] = entry;
                out[i] = WorkerEdge{key.first, key.second, state.weight};
            });
        }
    );
    graph.edges = merge_edges(worker_edges, graph.nodes.hashes, pool);
    log_python(LogLevel::DEBUG, "- Found ", graph.edges.size(), " unique edges");

    if (low_memory) {
        log_python(LogLevel::DEBUG, "- Merging worker nodes and constructing k-mer maps...");
        return merge_nodes_lm(worker_nodes_lm, chunks, graph.nodes, graphs, pool);
    }
    log_python(LogLevel::DEBUG, "- Merging worker nodes and materializing minimizers...");
    merge_nodes(worker_nodes, chunks, graph.nodes, graph.record_offsets, graphs, pool);
    return {};
}

} // namespace seqwin::internal
