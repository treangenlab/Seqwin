#include "seqwin/graph.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "utils/thread_pool.hpp"

namespace seqwin {
namespace {

using Err = std::invalid_argument;

template <typename T>
void validate_offset_start(
    ArrayView<T> offsets,
    const char* name
) {
    if (offsets.empty()) {
        throw Err(std::string("Graph array '") + name + "' must not be empty");
    }
    if (offsets.front() != 0) {
        throw Err(std::string("Graph array '") + name + "' must start at zero");
    }
}

void validate_basic(const GraphView& graph) {
    const auto& nodes = graph.nodes;
    if (nodes.prevalences.size() != nodes.size()) {
        throw Err("Graph arrays 'prevalences' and 'hashes' must have equal lengths");
    }
    validate_offset_start(nodes.offsets, "offsets");
    if (nodes.offsets.size() - 1 != nodes.size()) {
        throw Err("Graph array 'offsets' length must equal n_nodes + 1");
    }
    if (nodes.offsets.back() != nodes.kmers.size()) {
        throw Err("Graph array 'offsets' must end at len(kmers)");
    }
    validate_offset_start(graph.record_offsets, "record_offsets");
    validate_offset_start(graph.node_offsets, "node_offsets");
    if (graph.node_offsets.size() != graph.record_offsets.size()) {
        throw Err("Graph arrays 'node_offsets' and 'record_offsets' must have equal lengths");
    }
    if (graph.node_offsets.back() != graph.assembly_nodes.size()) {
        throw Err("Graph array 'node_offsets' must end at len(assembly_nodes)");
    }
    if (graph.node_offsets.size() - 1 > std::numeric_limits<std::uint32_t>::max()) {
        throw Err("Number of graph assemblies exceeds uint32 range");
    }
}

void validate_offsets(
    const GraphView& graph,
    std::size_t n_assemblies,
    utils::ThreadPool& pool
) {
    const auto offsets = graph.nodes.offsets;
    pool.parallel_for(graph.nodes.size(), [&](std::size_t i) {
        if (offsets[i] >= offsets[i + 1]) {
            throw Err("Graph array 'offsets' must be strictly increasing");
        }
    });
    pool.parallel_for(n_assemblies, [&](std::size_t i) {
        if (graph.record_offsets[i] > graph.record_offsets[i + 1]) {
            throw Err("Graph array 'record_offsets' must be nondecreasing");
        }
        if (graph.node_offsets[i] > graph.node_offsets[i + 1]) {
            throw Err("Graph array 'node_offsets' must be nondecreasing");
        }
    });
}

void validate_nodes(
    const GraphView& graph,
    std::size_t n_assemblies,
    utils::ThreadPool& pool
) {
    const auto& nodes = graph.nodes;
    const auto n_records = graph.record_offsets.back();
    const auto n_memberships = graph.assembly_nodes.size();
    const char* sum_error = "Sum of node prevalences must equal len(assembly_nodes)";
    std::vector<std::size_t> sums(std::min(pool.size(), nodes.size()), 0);

    pool.parallel_for_chunks(nodes.size(), [&](
        std::size_t start, std::size_t stop, std::size_t chunk_id
    ) {
        std::size_t sum = 0;
        for (std::size_t i = start; i < stop; ++i) {
            if (i > 0 && nodes.hashes[i - 1] >= nodes.hashes[i]) {
                throw Err("Graph array 'hashes' must be strictly increasing");
            }
            const auto begin = nodes.offsets[i];
            const auto end = nodes.offsets[i + 1];
            const auto prevalence = nodes.prevalences[i];
            if (prevalence == 0 || prevalence > n_assemblies) {
                throw Err("Node prevalence must be positive and at most the number of assemblies");
            }
            if (prevalence > end - begin) {
                throw Err("Node prevalence exceeds its number of k-mer occurrences");
            }
            // Bound each partial sum by the expected total before adding
            if (prevalence > n_memberships - sum) {
                throw Err(sum_error);
            }
            sum += prevalence;
            for (std::size_t j = begin; j < end; ++j) {
                const auto& kmer = nodes.kmers[j];
                if (kmer.record_idx >= n_records) {
                    throw Err("K-mer record_idx is outside 'record_offsets'");
                }
                if (j > begin) {
                    const auto& prev = nodes.kmers[j - 1];
                    if (
                        std::tie(kmer.record_idx, kmer.pos) <
                        std::tie(prev.record_idx, prev.pos)
                    ) {
                        throw Err("K-mers within each node must be ordered by (record_idx, pos)");
                    }
                }
            }
        }
        sums[chunk_id] = sum;
    });

    std::size_t remaining = n_memberships;
    for (const auto sum : sums) {
        if (sum > remaining) {
            throw Err(sum_error);
        }
        remaining -= sum;
    }
    if (remaining != 0) {
        throw Err(sum_error);
    }
}

void validate_assembly_nodes(
    const GraphView& graph,
    std::size_t n_assemblies,
    utils::ThreadPool& pool
) {
    pool.parallel_for(n_assemblies, [&](std::size_t i) {
        const auto begin = graph.node_offsets[i];
        const auto end = graph.node_offsets[i + 1];
        if (begin != end && graph.record_offsets[i] == graph.record_offsets[i + 1]) {
            throw Err("Assemblies with no FASTA records must have no node memberships");
        }
        for (std::size_t j = begin; j < end; ++j) {
            const auto node_idx = graph.assembly_nodes[j];
            if (node_idx >= graph.nodes.size()) {
                throw Err("Graph array 'assembly_nodes' contains an out-of-bounds node index");
            }
            if (j > begin && graph.assembly_nodes[j - 1] >= node_idx) {
                throw Err("Graph array 'assembly_nodes' must be strictly increasing within each assembly");
            }
        }
    });
}

void validate_edges(
    const GraphView& graph,
    std::size_t n_assemblies,
    utils::ThreadPool& pool
) {
    const auto& nodes = graph.nodes;
    pool.parallel_for(graph.edges.size(), [&](std::size_t i) {
        const auto& edge = graph.edges[i];
        if (edge.first >= nodes.size() || edge.second >= nodes.size()) {
            throw Err("Graph array 'edges' contains an out-of-bounds endpoint");
        }
        if (edge.first > edge.second) {
            throw Err("Graph edge endpoints must satisfy first <= second");
        }
        if (edge.weight == 0 || edge.weight > n_assemblies) {
            throw Err("Edge weight must be positive and at most the number of assemblies");
        }
        if (
            edge.weight > nodes.prevalences[edge.first] ||
            edge.weight > nodes.prevalences[edge.second]
        ) {
            throw Err("Edge weight exceeds an endpoint's prevalence");
        }
        if (i > 0) {
            const auto& prev = graph.edges[i - 1];
            if (edge.weight > prev.weight) {
                throw Err("Graph edges must be sorted by descending weight");
            }
            if (
                edge.weight == prev.weight &&
                std::tie(edge.first, edge.second) <= std::tie(prev.first, prev.second)
            ) {
                throw Err("Graph edge endpoint pairs must be strictly ascending within each weight");
            }
        }
    });
}

} // namespace

namespace internal {

void validate_graph(
    const GraphView& graph,
    bool full,
    std::size_t n_cpu
) {
    validate_basic(graph);
    if (!full) {
        return;
    }
    const auto n_assemblies = graph.record_offsets.size() - 1;
    const auto max_work_items = std::max({graph.nodes.size(), n_assemblies, graph.edges.size()});
    utils::ThreadPool pool(std::min(n_cpu, max_work_items));
    validate_offsets(graph, n_assemblies, pool);
    validate_nodes(graph, n_assemblies, pool);
    validate_assembly_nodes(graph, n_assemblies, pool);
    validate_edges(graph, n_assemblies, pool);
}

} // namespace internal

void Graph::validate(bool full, std::size_t n_cpu) const {
    internal::validate_graph(view(), full, n_cpu);
}

} // namespace seqwin
