#include "seqwin/build_worker_graph.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>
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

constexpr std::size_t plain_fasta_seq_len_per_byte = 1;
constexpr std::size_t gz_fasta_seq_len_per_byte = 4;
constexpr std::size_t map_segment_size = 16 * 1024 * 1024;

struct RawKmer {
    std::uint64_t hash;
    Kmer kmer;
};

using NodeMap = ankerl::unordered_dense::huge_page::segmented_map<
    std::uint64_t, // K-mer hash
    std::size_t, // Occurrence count
    ankerl::unordered_dense::hash<std::uint64_t>,
    std::equal_to<std::uint64_t>,
    ankerl::unordered_dense::bucket_type::group_big,
    map_segment_size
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
    map_segment_size
>;

/**
 * @brief Estimate total minimizer count in all assemblies.
 * Reserve-only heuristics, not correctness-critical.
 */
std::size_t estimate_minimizer_count(
    const std::vector<std::string>& assembly_paths,
    std::size_t assembly_start,
    std::size_t assembly_stop,
    std::size_t windowsize
) {
    if (windowsize == std::numeric_limits<std::size_t>::max()) {
        return 0;
    }
    std::size_t est_total_seq_len = 0;
    for (std::size_t assembly_idx = assembly_start; assembly_idx < assembly_stop; ++assembly_idx) {
        const auto& assembly_path = assembly_paths[assembly_idx];
        const std::size_t seq_len_per_byte = is_gzip_fasta(assembly_path)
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
    std::vector<RawKmer> raw_kmers;
    if (!low_memory) {
        raw_kmers.reserve(estimate_minimizer_count(
            assembly_paths,
            assembly_start,
            assembly_stop,
            windowsize
        ));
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

    // Release node_map buckets for low-memory mode
    graph.n_nodes = node_map.size();
    NodeMap::value_container_type node_entries;
    if (low_memory) {
        node_entries = std::move(node_map).extract();
        NodeMap{}.swap(node_map);
    }
    // Materialize edges first to reduce peak memory
    auto edge_entries = std::move(edge_map).extract();
    EdgeMap{}.swap(edge_map);
    graph.edges = Array<WorkerEdge>(edge_entries.size());
    std::size_t edge_i = 0;
    for (const auto& [key, state] : edge_entries) {
        graph.edges[edge_i++] = WorkerEdge{key.first, key.second, state.weight};
    }
    EdgeMap::value_container_type{}.swap(edge_entries);

    // Materialize nodes
    std::size_t node_i = 0;
    if (low_memory) {
        graph.nodes_lm = Array<WorkerNodeLM>(graph.n_nodes);
        for (const auto& [hash, count] : node_entries) {
            graph.nodes_lm[node_i++] = WorkerNodeLM{hash, count, worker_id};
        }
        NodeMap::value_container_type{}.swap(node_entries);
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
        NodeMap{}.swap(node_map);
        std::vector<RawKmer>().swap(raw_kmers);
    }

    return graph;
}

} // namespace seqwin::internal
