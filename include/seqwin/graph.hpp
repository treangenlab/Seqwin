#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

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
 * @brief Read-only, non-owning view of the parallel node arrays.
 *
 * For node `i`, `kmers[offsets[i]:offsets[i + 1]]` contains its k-mer occurrences,
 * `prevalences[i]` is its assembly prevalence, and `hashes[i]` is its hash.
 */
struct NodesView {
    /** K-mer occurrences grouped by node, ordered by record index and position. */
    ArrayView<Kmer> kmers;
    /** Cumulative offsets into `kmers` by node, including the final sentinel. */
    ArrayView<std::size_t> offsets;
    /** Number of assemblies containing each node's k-mer. */
    ArrayView<std::uint32_t> prevalences;
    /** Unique k-mer hashes in strictly ascending order. */
    ArrayView<std::uint64_t> hashes;

    std::size_t size() const noexcept {
        return hashes.size();
    }
};

/**
 * @brief Read-only, non-owning view of a k-mer graph.
 */
struct GraphView {
    /** Node arrays sharing the same node indices. */
    NodesView nodes;
    /** Endpoints are node indices; sorted by descending weight, then ascending endpoints. */
    ArrayView<Edge> edges;
    /** Cumulative global FASTA record offsets by assembly, including the final sentinel. */
    ArrayView<std::uint32_t> record_offsets;
    /**
     * Unique node indices grouped by assembly.
     * For assembly `i`, `assembly_nodes[node_offsets[i]:node_offsets[i + 1]]`
     * contains unique nodes present in that assembly, in ascending node-index order.
     */
    ArrayView<std::size_t> assembly_nodes;
    /** Cumulative offsets into `assembly_nodes` by assembly, including the final sentinel. */
    ArrayView<std::size_t> node_offsets;
};

/**
 * @brief Move-only owner of a heap-backed or read-only memory-mapped k-mer graph.
 *
 * Each node represents a unique k-mer hash, and edges connect adjacent k-mers in the
 * input sequences. K-mer sketching methods with a local guarantee can use the same
 * graph representation.
 */
class Graph {
public:
    /**
     * @brief Build a minimizer graph from plain or gzipped assembly FASTA files.
     *
     * Low-memory mode recomputes minimizers in a second pass to reduce peak memory.
     */
    static Graph build(
        const std::vector<std::string>& assembly_paths,
        std::size_t kmerlen,
        std::size_t windowsize,
        std::size_t n_cpu = 1,
        bool low_memory = false
    );

    /**
     * @brief Load a graph from a directory of NPY files using read-only memory mapping.
     *
     * The mapped files must remain unchanged while the graph is in use.
     * Runs basic validation by default and optionally runs full validation.
     */
    static Graph load(
        const std::filesystem::path& path,
        bool full = false,
        std::size_t n_cpu = 1
    );

    /**
     * @brief Save a heap-backed graph as NPY files in an existing directory.
     * Existing graph files are overwritten.
     */
    void save(const std::filesystem::path& path) const;

    /**
     * @brief Validate graph invariants, throwing `std::invalid_argument` on failure.
     *
     * Basic validation checks array lengths and offset sentinels in constant time.
     * Full validation scans graph contents and checks basic cross-array consistency.
     */
    void validate(bool full = false, std::size_t n_cpu = 1) const;

    /**
     * @brief Borrow the graph arrays without copying them.
     *
     * The view remains valid while the storage is owned, including after transferring
     * ownership by moving the graph. A moved-from graph returns an empty view.
     */
    GraphView view() const & noexcept;
    GraphView view() const && = delete;

    ~Graph();
    Graph(Graph&&) noexcept;
    Graph& operator=(Graph&&) noexcept;
    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;

private:
    struct Storage;
    std::unique_ptr<Storage> storage_;

    explicit Graph(std::unique_ptr<Storage> storage);
};

} // namespace seqwin
