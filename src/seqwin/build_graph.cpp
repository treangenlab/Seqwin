#include "seqwin/graph.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "seqwin/array.hpp"
#include "seqwin/build_worker_graph.hpp"
#include "seqwin/graph_storage.hpp"
#include "seqwin/merge_worker_graphs.hpp"
#include "utils/logging.hpp"
#include "utils/minimizer.hpp"
#include "utils/thread_pool.hpp"

namespace seqwin {
namespace {

/**
 * @brief Recompute k-mers for a merged graph in low-memory mode.
 *
 * Replays each worker's assemblies, recomputes k-mers, and writes them directly
 * into their final `Nodes::kmers` positions, consuming the per-worker k-mer maps.
 */
Array<Kmer> recompute_kmers(
    const std::vector<std::string>& assembly_paths,
    std::size_t kmerlen,
    std::size_t windowsize,
    internal::KmerMaps kmer_maps,
    const Array<internal::WorkerGraph>& graphs,
    const internal::GraphHeap& graph,
    utils::ThreadPool& pool
) {
    if (kmer_maps.size() != graphs.size()) {
        throw std::logic_error("Low-memory k-mer map count does not match worker graph count");
    }

    Array<Kmer> kmers(graph.nodes.offsets.back());
    pool.parallel_for(graphs.size(), [&](std::size_t worker_id) {
        const auto& worker_graph = graphs[worker_id];
        auto hash_to_cursor = std::move(kmer_maps[worker_id]);
        internal::traverse_assemblies(
            assembly_paths,
            kmerlen,
            windowsize,
            worker_graph.assembly_start,
            worker_graph.assembly_stop,
            graph.record_offsets[worker_graph.assembly_start],
            [&](std::size_t assembly_idx,
                std::uint32_t record_idx,
                const std::string& sequence,
                utils::MinimizerGenerator& generator
            ) {
                if (record_idx >= graph.record_offsets[assembly_idx + 1]) {
                    throw std::runtime_error(
                        "Low-memory k-mer recomputation found a different FASTA record range in " +
                        assembly_paths[assembly_idx]
                    );
                }
                generator.for_each_batch(sequence, [&](ArrayView<utils::Minimizer> batch) {
                    for (const auto& m : batch) {
                        auto it = hash_to_cursor.find(m.hash);
                        if (it == hash_to_cursor.end()) {
                            throw std::runtime_error(
                                "Low-memory k-mer recomputation found an unknown k-mer hash"
                            );
                        }
                        kmers[it->second++] = Kmer{m.pos, record_idx};
                    }
                });
            },
            [&](std::size_t assembly_idx, std::uint32_t record_stop) {
                if (record_stop != graph.record_offsets[assembly_idx + 1]) {
                    throw std::runtime_error(
                        "Low-memory k-mer recomputation found a different FASTA record range in " +
                        assembly_paths[assembly_idx]
                    );
                }
            }
        );
    });

    return kmers;
}

/**
 * @brief Build the assembly-to-node index and calculate `Nodes::prevalences`.
 *
 * The resulting node indices are unique and strictly ascending within each
 * assembly, with assembly ranges described by `GraphHeap::node_offsets`.
 *
 * Requires k-mers within each node to be ordered by record index.
 */
void build_assembly_nodes(
    internal::GraphHeap& graph,
    utils::ThreadPool& pool
) {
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

    // Visit each assembly containing the given node exactly once
    const auto visit_node_assemblies = [&](
        std::size_t node_idx,
        auto&& visit_assembly
    ) {
        const auto* begin = graph.nodes.kmers.data() + graph.nodes.offsets[node_idx];
        const auto* end = graph.nodes.kmers.data() + graph.nodes.offsets[node_idx + 1];
        std::uint32_t previous_assembly = std::numeric_limits<std::uint32_t>::max();

        for (const auto* kmer = begin; kmer != end; ++kmer) {
            const auto assembly_idx = record_to_assembly[kmer->record_idx];
            if (assembly_idx != previous_assembly) {
                visit_assembly(assembly_idx);
                previous_assembly = assembly_idx;
            }
        }
    };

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
            std::uint32_t prevalence = 0;

            visit_node_assemblies(node_idx, [&](std::uint32_t assembly_idx) {
                ++chunk_counts[assembly_idx];
                ++prevalence;
            });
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

        visit_node_assemblies(node_idx, [&](std::uint32_t assembly_idx) {
            graph.assembly_nodes[chunk_cursors[assembly_idx]++] = node_idx;
        });
    });
}

} // namespace

Graph Graph::build(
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
    if (n_workers > internal::max_workers) {
        throw std::runtime_error("Number of workers exceeds worker-node range");
    }
    utils::ThreadPool pool(n_workers);
    logger::info("Building minimizer graph from {:L} assemblies...", n_assemblies);
    logger::info("- Parameters: k={:L}, w={:L}, workers={:L}", kmerlen, windowsize, n_workers);
    if (low_memory) {
        logger::info("- Low-memory mode enabled (two-pass minimizer computation)");
    }

    Array<internal::WorkerGraph> graphs(n_workers);
    logger::info("- Building worker graphs...");
    pool.parallel_for_chunks(n_assemblies, [&](
        std::size_t start, std::size_t stop, std::size_t worker_id
    ) {
        graphs[worker_id] = internal::build_worker_graph(
            assembly_paths,
            kmerlen,
            windowsize,
            start,
            stop,
            low_memory
        );
    });
    for (std::size_t worker_id = 0; worker_id < graphs.size(); ++worker_id) {
        const auto& worker_graph = graphs[worker_id];
        if (worker_graph.record_offsets.empty()) {
            continue;
        }
        logger::debug(
            "- Worker {:L}: assemblies={:L}, records={:L}, minimizers={:L}, nodes={:L}, edges={:L}",
            worker_id,
            worker_graph.assembly_stop - worker_graph.assembly_start,
            worker_graph.record_offsets.back(),
            worker_graph.n_kmers,
            worker_graph.n_nodes,
            worker_graph.edges.size()
        );
    }

    internal::GraphHeap graph;
    logger::info("{}", n_workers == 1
        ? "- Finalizing graph..."
        : "- Merging worker graphs...");
    auto kmer_maps = internal::merge_worker_graphs(
        graphs,
        n_assemblies,
        graph,
        pool,
        low_memory
    );

    if (low_memory) {
        logger::info("- Recomputing minimizers from input assemblies...");
        graph.nodes.kmers = recompute_kmers(
            assembly_paths,
            kmerlen,
            windowsize,
            std::move(kmer_maps),
            graphs,
            graph,
            pool
        );
    }

    logger::info("- Building assembly-to-node index and calculating node prevalences...");
    build_assembly_nodes(graph, pool);

    logger::info("- Graph contains {:L} minimizers", graph.nodes.kmers.size());
    logger::info("- Graph contains {:L} nodes (unique minimizer hashes)", graph.nodes.size());
    logger::info("- Graph contains {:L} weighted edges", graph.edges.size());
    return Graph(std::make_unique<Storage>(std::move(graph)));
}

} // namespace seqwin
