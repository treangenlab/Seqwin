#include "seqwin/build_worker_graph.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <ankerl/huge_page_allocator.h>
#include <ankerl/unordered_dense.h>

#include "seqwin/array.hpp"
#include "seqwin/graph.hpp"
#include "seqwin/minimizer.hpp"
#include "utils/fasta_reader.hpp"

namespace seqwin::internal {
namespace {

/**
 * @brief Temporary k-mer before grouping by node.
 */
struct RawKmer {
    std::uint64_t hash;
    Kmer kmer;

    RawKmer() noexcept = default;

    RawKmer(
        std::uint64_t hash_,
        std::uint32_t pos,
        std::uint32_t record_idx
    ) noexcept
        : hash(hash_), kmer{pos, record_idx}
    {}
};

/**
 * @brief Segmented buffer of k-mers in input order.
 */
using RawKmers = ankerl::unordered_dense::segmented_vector<
    RawKmer,
    ankerl::unordered_dense::huge_page_allocator<RawKmer>,
    segment_size
>;

} // namespace

WorkerGraph build_worker_graph(
    const std::vector<std::string>& assembly_paths,
    std::size_t kmerlen,
    std::size_t windowsize,
    std::size_t assembly_start,
    std::size_t assembly_stop,
    bool low_memory
) {
    WorkerGraph graph;
    graph.record_offsets = Array<std::uint32_t>(assembly_stop - assembly_start + 1);
    graph.record_offsets.front() = 0;
    graph.assembly_start = assembly_start;
    graph.assembly_stop = assembly_stop;

    // Accumulate the worker-local graph
    MinimizerGenerator generator(kmerlen, windowsize);
    RawKmers raw_kmers;
    NodeMap node_map;
    EdgeMap edge_map;
    std::uint32_t record_idx = 0;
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

            // Compute k-mers for the current record
            std::uint64_t previous_hash = 0;
            bool has_previous = false;
            generator.for_each_batch(record.sequence, [&](ArrayView<Minimizer> batch) {
                for (const auto& m : batch) {
                    if (!low_memory) {
                        raw_kmers.emplace_back(m.hash, m.pos, record_idx);
                    }
                    // Count k-mers by hash
                    auto node_it = node_map.try_emplace(m.hash, 0).first;
                    ++node_it->second;
                    ++graph.n_kmers;
                }

                // Add undirected edges between consecutive k-mers
                for (const auto& m : batch) {
                    if (has_previous) {
                        const EdgeKey key = std::minmax(previous_hash, m.hash);
                        auto edge_it = edge_map.try_emplace(key).first;
                        // Count each edge at most once per assembly
                        if (edge_it->second.last_seen_assembly != assembly_idx_u32) {
                            ++edge_it->second.weight;
                            edge_it->second.last_seen_assembly = assembly_idx_u32;
                        }
                    }
                    previous_hash = m.hash;
                    has_previous = true;
                }
            });
            ++record_idx;
        }
        graph.record_offsets[assembly_idx - assembly_start + 1] = record_idx;
    }
    graph.n_nodes = node_map.size();
    // Release edge_map buckets first to reduce peak memory
    graph.edges = std::move(edge_map).extract_and_release();

    // Materialize k-mers in standard mode before releasing node_map buckets
    if (!low_memory) {
        // Repurpose node_map counts as exclusive end offsets for scattering
        std::size_t offset = 0;
        for (auto& entry : node_map) {
            offset += entry.second;
            entry.second = offset;
        }
        if (offset != graph.n_kmers) {
            throw std::logic_error("Node k-mer counts do not sum to graph.n_kmers");
        }

        // Backward scattering to preserve k-mer order and release tail segments
        graph.kmers = Array<Kmer>(graph.n_kmers);
        consume_segments(raw_kmers, [&](std::size_t, const RawKmer& rk) {
            auto node_it = node_map.find(rk.hash);
            if (node_it == node_map.end()) {
                throw std::logic_error(
                    "Standard-mode k-mer scattering found an unknown k-mer hash"
                );
            }
            graph.kmers[--node_it->second] = rk.kmer;
        });
    }
    // node_map stores starting offsets in standard mode and counts in low-memory mode
    graph.nodes = std::move(node_map).extract_and_release();

    return graph;
}

} // namespace seqwin::internal
