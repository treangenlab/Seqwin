#pragma once

#include <cstddef>
#include <cstdint>

#include "seqwin/array.hpp"

namespace seqwin {

/**
 * @brief Location metadata for a selected k-mer.
 *
 * K-mers are selected from input sequences using a sketching method (e.g., minimizers).
 */
struct Kmer {
    /** 0-based position of the k-mer within its FASTA record. */
    std::uint32_t pos;
    /** 0-based global index of the FASTA record. */
    std::uint32_t record_idx;
};

/**
 * @brief Parallel arrays representing nodes in the final k-mer graph.
 *
 * Each node represents a unique k-mer hash. Nodes are ordered by ascending hash.
 *
 * The arrays share the same node indices. For node `i`,
 * `kmers[offsets[i]:offsets[i + 1]]` contains its k-mer occurrences,
 * `prevalences[i]` is its assembly prevalence, and `hashes[i]` is its hash.
 */
struct Nodes {
    /** K-mer occurrences grouped by node, ordered by record index and position. */
    Array<Kmer> kmers;
    /** Cumulative offsets into `kmers` by node, including the final sentinel. */
    Array<std::size_t> offsets;
    /** Number of assemblies containing each node's k-mer. */
    Array<std::uint32_t> prevalences;
    /** Unique k-mer hashes in strictly ascending order. */
    Array<std::uint64_t> hashes;

    std::size_t size() const noexcept {
        return hashes.size();
    }
};

/**
 * @brief Weighted, undirected edge between two graph nodes.
 * Endpoints are node indices into the graph's node arrays.
 */
struct Edge {
    /** Index of the smaller endpoint. */
    std::size_t first;
    /** Index of the larger endpoint. */
    std::size_t second;
    /** Number of assemblies where the endpoints are adjacent. */
    std::size_t weight;
};

/**
 * @brief Container for a k-mer graph.
 *
 * Each node represents a unique k-mer hash, and edges connect adjacent k-mers in the
 * input sequences. The graph does not depend on how k-mers are selected. K-mer sketching
 * methods with a local guarantee can use the same graph representation.
 */
struct Graph {
    /** Node arrays sharing the same node indices. */
    Nodes nodes;
    /** Endpoints are node indices; sorted by descending weight, then ascending endpoints. */
    Array<Edge> edges;
    /** Cumulative global FASTA record offsets by assembly, including the final sentinel. */
    Array<std::uint32_t> record_offsets;
    /**
     * Unique node indices grouped by assembly.
     * For assembly `i`, `assembly_nodes[node_offsets[i]:node_offsets[i + 1]]`
     * contains unique nodes present in that assembly, in ascending node-index order.
     */
    Array<std::size_t> assembly_nodes;
    /** Cumulative offsets into `assembly_nodes` by assembly, including the final sentinel. */
    Array<std::size_t> node_offsets;
};

} // namespace seqwin
