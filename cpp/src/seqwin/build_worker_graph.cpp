#include "seqwin/build_worker_graph.hpp"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <ankerl/huge_page_allocator.h>
#include <ankerl/unordered_dense.h>
#include <btllib/minimizer.hpp>

#include "seqwin/array.hpp"
#include "seqwin/graph.hpp"
#include "utils/fasta_reader.hpp"

namespace seqwin::internal {
namespace {

constexpr std::size_t segment_size = 16 * 1024 * 1024;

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

using RawKmers = ankerl::unordered_dense::segmented_vector<
    RawKmer,
    ankerl::unordered_dense::huge_page_allocator<RawKmer>,
    segment_size
>;

using NodeMap = ankerl::unordered_dense::huge_page::segmented_map<
    std::uint64_t, // K-mer hash
    std::size_t, // Occurrence count
    ankerl::unordered_dense::hash<std::uint64_t>,
    std::equal_to<std::uint64_t>,
    ankerl::unordered_dense::bucket_type::group_big,
    segment_size
>;

using EdgeKey = std::pair<std::uint64_t, std::uint64_t>;

struct EdgeState {
    std::uint32_t weight = 0;
    std::uint32_t last_seen_assembly = std::numeric_limits<std::uint32_t>::max();
};

using EdgeMap = ankerl::unordered_dense::huge_page::segmented_map<
    EdgeKey,
    EdgeState,
    ankerl::unordered_dense::hash<EdgeKey>,
    std::equal_to<EdgeKey>,
    ankerl::unordered_dense::bucket_type::group_big,
    segment_size
>;

/**
 * @brief Consume segmented entries backwards, releasing each
 * segment immediately after processing its entries.
 */
template <typename T, typename Allocator, std::size_t SegmentSize, typename Consume>
void consume_segments(
    ankerl::unordered_dense::segmented_vector<T, Allocator, SegmentSize>& entries,
    Consume&& consume
) {
    while (!entries.empty()) {
        const auto [data, count] = entries.last_segment();
        const std::size_t start = entries.size() - count;
        for (std::size_t i = count; i > 0; --i) {
            consume(start + i - 1, data[i - 1]);
        }
        entries.resize(start);
        entries.release_unused_segments();
    }
}

} // namespace

WorkerGraph build_worker_graph(
    const std::vector<std::string>& assembly_paths,
    std::size_t kmerlen,
    std::size_t windowsize,
    std::size_t assembly_start,
    std::size_t assembly_stop,
    std::size_t worker_id,
    bool low_memory
) {
    WorkerGraph graph;
    graph.record_offsets = Array<std::uint32_t>(assembly_stop - assembly_start + 1);
    graph.record_offsets.front() = 0;
    graph.assembly_start = assembly_start;
    graph.assembly_stop = assembly_stop;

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

            // Generate minimizers for the current record
            const auto mins = btllib::minimize_sequence(record.sequence, kmerlen, windowsize);
            for (const auto& m : mins) {
                if (!low_memory) {
                    raw_kmers.emplace_back(
                        m.out_hash, static_cast<std::uint32_t>(m.pos), record_idx
                    );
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

    // For low-memory mode, release node_map buckets immediately
    // For standard mode, release after k-mer scattering
    NodeMap::value_container_type node_entries;
    graph.n_nodes = node_map.size();
    if (low_memory) {
        node_entries = std::move(node_map).extract_and_release();
    }

    // Materialize edges first to reduce peak memory
    auto edge_entries = std::move(edge_map).extract_and_release();
    graph.edges = Array<WorkerEdge>(edge_entries.size());
    consume_segments(edge_entries, [&](std::size_t i, const auto& entry) {
        const auto& [key, state] = entry;
        graph.edges[i] = WorkerEdge{key.first, key.second, state.weight};
    });

    // K-mer scattering for standard mode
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

        // Backward scattering to preserve occurrence order and release tail segments
        graph.kmers = Array<Kmer>(graph.n_kmers);
        consume_segments(raw_kmers, [&](std::size_t, const RawKmer& rk) {
            auto node_it = node_map.find(rk.hash);
            if (node_it == node_map.end()) {
                throw std::logic_error(
                    "Standard-mode k-mer scattering found an unknown minimizer hash"
                );
            }
            graph.kmers[--node_it->second] = rk.kmer;
        });
        node_entries = std::move(node_map).extract_and_release();
    }

    // Materialize nodes after releasing map buckets
    if (low_memory) {
        graph.nodes_lm = Array<WorkerNodeLM>(graph.n_nodes);
        consume_segments(node_entries, [&](std::size_t i, const auto& entry) {
            const auto& [hash, count] = entry;
            graph.nodes_lm[i] = WorkerNodeLM{hash, count, worker_id};
        });
    } else {
        // After k-mer scattering, node_entries stores the starting offset for each node
        graph.nodes = Array<WorkerNode>(graph.n_nodes);
        std::size_t next_offset = graph.n_kmers;
        consume_segments(node_entries, [&](std::size_t i, const auto& entry) {
            const auto& [hash, offset] = entry;
            graph.nodes[i] = WorkerNode{hash, offset, next_offset - offset, worker_id};
            next_offset = offset;
        });
    }

    return graph;
}

} // namespace seqwin::internal
