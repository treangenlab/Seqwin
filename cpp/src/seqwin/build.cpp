#include "seqwin/build.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <btllib/minimizer.hpp>

#include "seqwin/array.hpp"
#include "seqwin/build_worker_graph.hpp"
#include "seqwin/graph.hpp"
#include "seqwin/merge_worker_graphs.hpp"
#include "utils/fasta_reader.hpp"
#include "utils/logging.hpp"
#include "utils/memory.hpp"
#include "utils/thread_pool.hpp"

namespace seqwin {
namespace internal {
namespace {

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
    graph.node_offsets = Array<std::size_t>(n_assemblies + 1);
    graph.node_offsets.front() = 0;

    std::size_t global_offset = 0;
    for (std::size_t assembly_idx = 0; assembly_idx < n_assemblies; ++assembly_idx) {
        for (std::size_t chunk_id = 0; chunk_id < n_chunks; ++chunk_id) {
            auto& value = assembly_counts[chunk_id * n_assemblies + assembly_idx];
            const auto count = value;
            value = global_offset;
            global_offset += count;
        }
        graph.node_offsets[assembly_idx + 1] = global_offset;
    }

    // Second pass: each chunk writes node indices into its reserved range in each assembly
    // Chunk ranges follow node-index order, so each assembly slice is strictly ascending
    graph.assembly_nodes = Array<std::size_t>(global_offset);
    pool.parallel_for(n_nodes, [&](std::size_t node_idx, std::size_t chunk_id) {
        auto* chunk_cursors = assembly_counts.data() + chunk_id * n_assemblies;
        const auto* begin = graph.nodes.kmers.data() + graph.nodes.offsets[node_idx];
        const auto* end = graph.nodes.kmers.data() + graph.nodes.offsets[node_idx + 1];
        std::uint32_t previous_assembly = std::numeric_limits<std::uint32_t>::max();

        for (const auto* kmer = begin; kmer != end; ++kmer) {
            const auto assembly_idx = record_to_assembly[kmer->record_idx];
            if (assembly_idx != previous_assembly) {
                graph.assembly_nodes[chunk_cursors[assembly_idx]++] = node_idx;
                previous_assembly = assembly_idx;
            }
        }
    });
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
    log_python("Building minimizer graph from ", n_assemblies, " assemblies...");
    log_python("- Parameters: k=", kmerlen, ", w=", windowsize, ", workers=", n_workers);
    if (low_memory) {
        log_python("- Low-memory mode enabled (two-pass minimizer computation)");
    }

    Array<internal::WorkerGraph> graphs(n_workers);
    log_python("- Building worker graphs...");
    pool.parallel_for_chunks(n_assemblies, [&](
        std::size_t start, std::size_t stop, std::size_t worker_id
    ) {
        graphs[worker_id] = internal::build_worker_graph(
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
    for (std::size_t worker_id = 0; worker_id < graphs.size(); ++worker_id) {
        const auto& worker_graph = graphs[worker_id];
        if (worker_graph.record_offsets.empty()) {
            continue;
        }
        log_python(
            LogLevel::DEBUG,
            "- Worker ", worker_id,
            ": assemblies=", worker_graph.assembly_stop - worker_graph.assembly_start,
            ", records=", worker_graph.record_offsets.back(),
            ", minimizers=", worker_graph.n_kmers,
            ", nodes=", worker_graph.n_nodes,
            ", edges=", worker_graph.edges.size()
        );
    }

    Graph graph;
    log_python(n_workers == 1 ? "- Finalizing graph..." : "- Merging worker graphs...");
    auto kmer_maps = internal::merge_worker_graphs(
        graphs,
        n_assemblies,
        graph,
        pool,
        low_memory
    );
    internal::trim_heap();

    if (low_memory) {
        log_python("- Recomputing minimizers from input assemblies...");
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

    log_python("- Building assembly-to-node index and calculating node prevalences...");
    internal::build_assembly_nodes(graph, pool);
    internal::trim_heap();

    log_python("- Graph contains ", graph.nodes.kmers.size(), " minimizers");
    log_python("- Graph contains ", graph.nodes.size(), " nodes (unique minimizer hashes)");
    log_python("- Graph contains ", graph.edges.size(), " weighted edges");
    return graph;
}

} // namespace seqwin
