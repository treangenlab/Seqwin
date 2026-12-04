#include "seqwin/build.hpp"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>
#include <btllib/minimizer.hpp>

#include "seqwin/array.hpp"
#include "seqwin/build_internals.hpp"
#include "seqwin/shared_internals.hpp"
#include "utils/fasta_reader.hpp"
#include "utils/logging.hpp"
#include "utils/memory.hpp"
#include "utils/thread_pool.hpp"

namespace seqwin {
namespace internal {
namespace {

constexpr std::size_t plain_fasta_seq_len_per_byte = 1;
constexpr std::size_t gz_fasta_seq_len_per_byte = 4;

bool ends_with(
    std::string_view text,
    std::string_view suffix
) {
    return text.size() >= suffix.size() && std::equal(
        suffix.rbegin(), suffix.rend(), text.rbegin(),
        [](unsigned char left, unsigned char right) {
            return std::tolower(left) == std::tolower(right);
        }
    );
}

std::size_t estimate_minimizer_count(
    const std::vector<std::string>& assembly_paths,
    std::size_t assembly_start,
    std::size_t assembly_stop,
    std::size_t windowsize
) {
    // Reserve-only heuristic, not correctness-critical
    if (windowsize == std::numeric_limits<std::size_t>::max()) {
        return 0;
    }
    std::size_t est_total_seq_len = 0;
    for (std::size_t assembly_idx = assembly_start; assembly_idx < assembly_stop; ++assembly_idx) {
        const auto& assembly_path = assembly_paths[assembly_idx];
        const std::size_t seq_len_per_byte = ends_with(assembly_path, ".gz")
            ? gz_fasta_seq_len_per_byte
            : plain_fasta_seq_len_per_byte;
        std::error_code ec;
        const auto file_bytes = std::filesystem::file_size(assembly_path, ec);
        if (ec) {
            continue;
        }
        est_total_seq_len += static_cast<std::size_t>(file_bytes * seq_len_per_byte);
    }
    return (2 * est_total_seq_len) / (windowsize + 1);
}

struct RawKmer {
    std::uint64_t hash;
    Kmer kmer;
};

/** Maps nodes to their k-mer occurrence counts. */
using NodeMap = ankerl::unordered_dense::segmented_map<
    std::uint64_t,
    std::size_t,
    ankerl::unordered_dense::hash<std::uint64_t>,
    std::equal_to<std::uint64_t>,
    std::allocator<std::pair<std::uint64_t, std::size_t>>,
    ankerl::unordered_dense::bucket_type::big
>;

using EdgeKey = std::pair<std::uint64_t, std::uint64_t>;

struct EdgeState {
    std::uint32_t weight = 0;
    std::uint32_t last_seen_assembly = std::numeric_limits<std::uint32_t>::max();
};

using EdgeMap = ankerl::unordered_dense::segmented_map<
    EdgeKey,
    EdgeState,
    ankerl::unordered_dense::hash<EdgeKey>,
    std::equal_to<EdgeKey>,
    std::allocator<std::pair<EdgeKey, EdgeState>>,
    ankerl::unordered_dense::bucket_type::big
>;

/**
 * @brief Build the worker-local portion of a minimizer graph.
 *
 * In standard mode, materializes worker-local `kmers` (grouped by hash).
 * In low-memory mode, skips k-mer materialization and records only the node metadata
 * needed for second-pass k-mer recomputation.
 */
WorkerGraph build_worker(
    const std::vector<std::string>& assembly_paths,
    std::size_t kmerlen,
    std::size_t windowsize,
    std::size_t assembly_start,
    std::size_t assembly_stop,
    std::size_t worker_id,
    bool low_memory
) {
    // Estimate total minimizer count in all assemblies
    const auto n_minimizers_est = estimate_minimizer_count(
        assembly_paths,
        assembly_start,
        assembly_stop,
        windowsize
    );
    std::vector<RawKmer> raw_kmers;
    if (!low_memory) {
        raw_kmers.reserve(n_minimizers_est);
    }

    WorkerGraph graph;
    graph.record_offsets = Array<std::uint32_t>(assembly_stop - assembly_start + 1);
    graph.record_offsets.front() = 0;
    graph.assembly_start = assembly_start;
    graph.assembly_stop = assembly_stop;
    std::uint32_t record_idx = 0;
    NodeMap node_map;
    EdgeMap edge_map;

    for (std::size_t assembly_idx = assembly_start; assembly_idx < assembly_stop; ++assembly_idx) {
        const auto assembly_idx_u32 = static_cast<std::uint32_t>(assembly_idx);
        auto records = read_fasta(assembly_paths[assembly_idx]);

        if (records.size() > std::numeric_limits<std::uint32_t>::max() - record_idx) {
            throw std::runtime_error("Total number of FASTA records exceeds uint32 range");
        }
        for (const auto& record : records) {
            if (record.sequence.size() > std::numeric_limits<std::uint32_t>::max()) {
                throw std::runtime_error(
                    "Sequence length exceeds uint32 range for record " +
                    record.id + " in assembly " + assembly_paths[assembly_idx]);
            }

            // Generate minimizers for the current record
            const auto mins = btllib::minimize_sequence(record.sequence, kmerlen, windowsize);
            for (const auto& m : mins) {
                if (!low_memory) {
                    raw_kmers.push_back(RawKmer{
                        m.out_hash,
                        Kmer{static_cast<std::uint32_t>(m.pos), record_idx}
                    });
                }
                // Add this minimizer to an existing node, or create a new node
                auto node_it = node_map.try_emplace(m.out_hash, 0).first;
                ++node_it->second;
                ++graph.n_kmers;
            }
            ++record_idx;

            // Current record is too short for an edge
            if (mins.size() < 2) {
                continue;
            }
            // Add undirected edges
            for (std::size_t i = 0; i + 1 < mins.size(); ++i) {
                auto u = mins[i].out_hash;
                auto v = mins[i + 1].out_hash;
                if (v < u) {
                    std::swap(u, v);
                }
                const EdgeKey key{u, v};
                auto edge_it = edge_map.try_emplace(key).first;
                if (edge_it->second.last_seen_assembly != assembly_idx_u32) {
                    ++edge_it->second.weight;
                    edge_it->second.last_seen_assembly = assembly_idx_u32;
                }
            }
        }
        graph.record_offsets[assembly_idx - assembly_start + 1] = record_idx;
    }

    // Materialize edges first to reduce peak memory
    graph.edges = Array<WorkerEdge>(edge_map.size());
    std::size_t edge_i = 0;
    for (const auto& [key, state] : edge_map) {
        graph.edges[edge_i++] = WorkerEdge{key.first, key.second, state.weight};
    }
    EdgeMap{}.swap(edge_map);

    graph.n_nodes = node_map.size();
    std::size_t node_i = 0;
    if (low_memory) {
        graph.nodes_lm = Array<WorkerNodeLM>(graph.n_nodes);
        for (const auto& [hash, count] : node_map) {
            graph.nodes_lm[node_i++] = WorkerNodeLM{hash, count, worker_id};
        }
    } else {
        graph.nodes = Array<WorkerNode>(graph.n_nodes);
        graph.kmers = Array<Kmer>(graph.n_kmers);

        // Repurpose node_map counts as k-mer offsets,
        // then use them as write cursors during scattering
        std::size_t offset = 0;
        for (auto& [hash, node_val] : node_map) {
            const std::size_t count = node_val;
            graph.nodes[node_i++] = WorkerNode{hash, offset, count, worker_id};
            node_val = offset;
            offset += count;
        }
        if (offset != graph.n_kmers) {
            throw std::logic_error("Node k-mer counts do not sum to graph.n_kmers");
        }

        for (const auto& rk : raw_kmers) {
            auto node_it = node_map.find(rk.hash);
            if (node_it == node_map.end()) {
                throw std::logic_error(
                    "Standard-mode k-mer scattering found an unknown minimizer hash"
                );
            }
            graph.kmers[node_it->second++] = rk.kmer;
        }
        std::vector<RawKmer>().swap(raw_kmers);
    }
    NodeMap{}.swap(node_map);

    return graph;
}

/**
 * @brief Recompute k-mers for a merged graph in low-memory mode.
 *
 * Replays each worker's assemblies, recomputes minimizers, and writes them directly
 * into their final `Nodes::kmers` positions using the per-worker k-mer maps.
 */
Array<Kmer> recompute_kmers(
    const std::vector<std::string>& assembly_paths,
    std::size_t kmerlen,
    std::size_t windowsize,
    const Array<WorkerGraph>& graphs,
    const Array<std::uint32_t>& record_offsets,
    KmerMaps& kmer_maps,
    ThreadPool& pool
) {
    if (kmer_maps.size() != graphs.size()) {
        throw std::logic_error("Low-memory k-mer map count does not match worker graph count");
    }

    std::size_t total_kmers = 0;
    for (const auto& graph : graphs) {
        total_kmers += graph.n_kmers;
    }
    Array<Kmer> kmers(total_kmers);

    pool.parallel_for(graphs.size(), [&](std::size_t worker_id) {
        const auto& graph = graphs[worker_id];
        auto& hash_to_cursor = kmer_maps[worker_id];
        for (
            std::size_t assembly_idx = graph.assembly_start;
            assembly_idx < graph.assembly_stop;
            ++assembly_idx
        ) {
            auto records = read_fasta(assembly_paths[assembly_idx]);
            std::uint32_t record_idx = record_offsets[assembly_idx];

            for (const auto& record : records) {
                if (record.sequence.size() > std::numeric_limits<std::uint32_t>::max()) {
                    throw std::runtime_error(
                        "Sequence length exceeds uint32 range for record " +
                        record.id + " in assembly " + assembly_paths[assembly_idx]);
                }

                const auto mins = btllib::minimize_sequence(
                    record.sequence,
                    kmerlen,
                    windowsize
                );
                for (const auto& m : mins) {
                    auto cursor_it = hash_to_cursor.find(m.out_hash);
                    if (cursor_it == hash_to_cursor.end()) {
                        throw std::runtime_error(
                            "Low-memory minimizer recomputation found an unknown minimizer hash"
                        );
                    }
                    auto& cursor = cursor_it->second;
                    kmers[cursor++] = Kmer{static_cast<std::uint32_t>(m.pos), record_idx};
                }
                ++record_idx;
            }
        }
        KmerMap{}.swap(hash_to_cursor);
    });

    return kmers;
}

/**
 * @brief Build the assembly-to-node index and calculate `Nodes::prevalences`.
 *
 * The resulting node indices are unique and strictly ascending within each
 * assembly, with assembly ranges described by `Graph::node_offsets`.
 */
void build_assembly_nodes(Graph& graph, ThreadPool& pool) {
    if (graph.record_offsets.empty()) {
        throw std::logic_error("Graph record offsets must not be empty");
    }
    const std::size_t n_assemblies = graph.record_offsets.size() - 1;
    const std::size_t n_nodes = graph.nodes.size();
    graph.nodes.prevalences = Array<std::uint32_t>(n_nodes);

    // Map global record_idx to assembly_idx
    Array<std::uint32_t> record_to_assembly(graph.record_offsets.back());
    pool.parallel_for(n_assemblies, [&](std::size_t assembly_idx) {
        std::fill(
            record_to_assembly.begin() + graph.record_offsets[assembly_idx],
            record_to_assembly.begin() + graph.record_offsets[assembly_idx + 1],
            static_cast<std::uint32_t>(assembly_idx)
        );
    });

    // Partition the node-index range into contiguous chunks for parallel processing
    const std::size_t n_chunks = std::min(pool.size(), n_nodes);

    // First pass: each chunk counts its assigned nodes in each assembly
    // This matrix is reused as disjoint output cursors in the second pass
    Array<std::size_t> assembly_counts(n_chunks * n_assemblies);
    pool.parallel_for_chunks(n_nodes, [&](
        std::size_t start, std::size_t stop, std::size_t chunk_id
    ) {
        auto* chunk_counts = assembly_counts.data() + chunk_id * n_assemblies;
        std::fill_n(chunk_counts, n_assemblies, 0);
        for (std::size_t node_idx = start; node_idx < stop; ++node_idx) {
            const auto* begin = graph.nodes.kmers.data() + graph.nodes.offsets[node_idx];
            const auto* end = graph.nodes.kmers.data() + graph.nodes.offsets[node_idx + 1];
            std::uint32_t previous_assembly = std::numeric_limits<std::uint32_t>::max();
            std::uint32_t prevalence = 0;

            for (const auto* kmer = begin; kmer != end; ++kmer) {
                const auto assembly_idx = record_to_assembly[kmer->record_idx];
                if (assembly_idx != previous_assembly) {
                    ++chunk_counts[assembly_idx];
                    ++prevalence;
                    previous_assembly = assembly_idx;
                }
            }
            graph.nodes.prevalences[node_idx] = prevalence;
        }
    });

    // Build node_offsets and convert assembly_counts to output cursors
    Array<std::size_t> node_offsets(n_assemblies + 1);
    node_offsets.front() = 0;

    std::size_t global_offset = 0;
    for (std::size_t assembly_idx = 0; assembly_idx < n_assemblies; ++assembly_idx) {
        for (std::size_t chunk_id = 0; chunk_id < n_chunks; ++chunk_id) {
            auto& value = assembly_counts[chunk_id * n_assemblies + assembly_idx];
            const auto count = value;
            value = global_offset;
            global_offset += count;
        }
        node_offsets[assembly_idx + 1] = global_offset;
    }

    // Second pass: each chunk writes node indices into its reserved range in each assembly
    // Chunk ranges follow node-index order, so each assembly slice is strictly ascending
    Array<std::size_t> assembly_nodes(global_offset);
    pool.parallel_for(n_nodes, [&](std::size_t node_idx, std::size_t chunk_id) {
        auto* chunk_cursors = assembly_counts.data() + chunk_id * n_assemblies;
        const auto* begin = graph.nodes.kmers.data() + graph.nodes.offsets[node_idx];
        const auto* end = graph.nodes.kmers.data() + graph.nodes.offsets[node_idx + 1];
        std::uint32_t previous_assembly = std::numeric_limits<std::uint32_t>::max();

        for (const auto* kmer = begin; kmer != end; ++kmer) {
            const auto assembly_idx = record_to_assembly[kmer->record_idx];
            if (assembly_idx != previous_assembly) {
                assembly_nodes[chunk_cursors[assembly_idx]++] = node_idx;
                previous_assembly = assembly_idx;
            }
        }
    });

    graph.assembly_nodes = std::move(assembly_nodes);
    graph.node_offsets = std::move(node_offsets);
}

} // namespace
} // namespace internal

Graph build(
    const std::vector<std::string>& assembly_paths,
    std::size_t kmerlen,
    std::size_t windowsize,
    std::size_t n_cpu,
    bool low_memory
) {
    if (kmerlen < 5 || kmerlen > std::numeric_limits<std::uint16_t>::max()) {
        throw std::invalid_argument("kmerlen must be between 5 and 65535");
    }
    if (windowsize == 0) {
        throw std::invalid_argument("windowsize must be greater than zero");
    }
    if (assembly_paths.size() > std::numeric_limits<std::uint32_t>::max()) {
        throw std::runtime_error("Number of input assemblies exceeds uint32 range");
    }

    const auto n_assemblies = assembly_paths.size();
    const std::size_t n_workers = std::min(
        std::max<std::size_t>(1, n_cpu),
        std::max<std::size_t>(1, n_assemblies)
    );
    if (n_workers > internal::WorkerNodeLM::max_workers) {
        throw std::runtime_error("Number of workers exceeds worker-node range");
    }

    internal::ThreadPool pool(n_workers);
    Array<internal::WorkerGraph> graphs(n_workers);

    pool.parallel_for_chunks(n_assemblies, [&](
        std::size_t start, std::size_t stop, std::size_t worker_id
    ) {
        graphs[worker_id] = internal::build_worker(
            assembly_paths,
            kmerlen,
            windowsize,
            start,
            stop,
            worker_id,
            low_memory
        );
    });
    // Release retained allocator pages of destroyed worker maps
    internal::trim_heap();

    Graph graph;
    auto kmer_maps = internal::merge_worker_graphs(
        graphs,
        n_assemblies,
        graph,
        pool,
        low_memory
    );
    internal::trim_heap();

    if (low_memory) {
        log_python("- Recomputing minimizers for low-memory mode...");
        graph.nodes.kmers = internal::recompute_kmers(
            assembly_paths,
            kmerlen,
            windowsize,
            graphs,
            graph.record_offsets,
            kmer_maps,
            pool
        );
    }
    internal::trim_heap();

    log_python("- Building assembly-to-node index...");
    internal::build_assembly_nodes(graph, pool);
    internal::trim_heap();

    return graph;
}

} // namespace seqwin
