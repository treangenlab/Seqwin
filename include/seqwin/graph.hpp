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
 * @brief Location of a selected k-mer in an input sequence.
 *
 * K-mers are selected from input sequences using a sketching method (e.g., minimizers).
 */
struct Kmer {
    /** 0-based start position of the k-mer within its FASTA record. */
    std::uint32_t pos;
    /** 0-based global FASTA record index across all input assemblies. */
    std::uint32_t record_idx;
};

/**
 * @brief Weighted, undirected edge between two graph nodes.
 *
 * Endpoints are stored in canonical order (`first <= second`).
 */
struct Edge {
    /** First endpoint node index. */
    std::size_t first;
    /** Second endpoint node index. */
    std::size_t second;
    /** Number of assemblies where the endpoints are adjacent. */
    std::size_t weight;
};

/**
 * @brief Parallel node arrays.
 */
struct NodesView {
    /** K-mer occurrences grouped by node, ordered by record index and position. */
    ArrayView<Kmer> kmers;
    /** Cumulative k-mer offsets by node, ending at `kmers.size()`. */
    ArrayView<std::size_t> offsets;
    /** Number of assemblies containing each node's k-mer. */
    ArrayView<std::uint32_t> prevalences;
    /** Unique k-mer hashes in strictly ascending order. */
    ArrayView<std::uint64_t> hashes;

    /**
     * @return Number of graph nodes.
     */
    std::size_t size() const noexcept {
        return hashes.size();
    }
};

/**
 * @brief Read-only, non-owning view of a k-mer graph.
 */
struct GraphView {
    /**
     * @brief Read-only, non-owning view of the parallel node arrays.
     *
     * For node `i`, `kmers[offsets[i]:offsets[i + 1]]` contains its k-mer occurrences,
     * `prevalences[i]` is its assembly prevalence, and `hashes[i]` is its hash.
     */
    NodesView nodes;
    /** Edges sorted by descending weight, then ascending endpoint indices. */
    ArrayView<Edge> edges;
    /** Cumulative FASTA record offsets by assembly, ending at the total record count. */
    ArrayView<std::uint32_t> record_offsets;
    /**
     * @brief Unique node indices grouped by assembly.
     *
     * For assembly `i`, `assembly_nodes[node_offsets[i]:node_offsets[i + 1]]`
     * contains its node indices in ascending order.
     */
    ArrayView<std::size_t> assembly_nodes;
    /** Cumulative node membership offsets by assembly, ending at `assembly_nodes.size()`. */
    ArrayView<std::size_t> node_offsets;
};

/**
 * @brief Move-only owner of a heap-backed or read-only memory-mapped k-mer graph.
 *
 * Each node represents a unique k-mer hash. Edges connect consecutive selected k-mers within
 * a FASTA record and are weighted by the number of assemblies containing the adjacency.
 *
 * K-mer sketching methods with a local guarantee can use the same graph representation.
 */
class Graph {
public:
    /**
     * @brief Build a minimizer graph from assembly FASTA files.
     *
     * Low-memory mode recomputes minimizers in a second pass to reduce peak memory usage.
     * Input files must remain unchanged between passes.
     *
     * @param assembly_paths Paths to plain or gzipped FASTA files, in assembly order.
     * @param kmerlen K-mer length, between 5 and 65535 inclusive.
     * @param windowsize Window size for minimizer sketch, greater than zero.
     * @param n_cpu Maximum number of workers to use.
     * @param low_memory Enable low-memory construction.
     * @return A heap-backed graph.
     * @throws std::invalid_argument If sketch parameters are invalid or an input file contains
     * malformed FASTA or gzip data.
     * @throws std::overflow_error If construction exceeds a supported numerical limit.
     * @throws std::runtime_error If decompression fails unexpectedly or low-memory recomputation
     * finds inconsistent input.
     * @throws std::filesystem::filesystem_error If a FASTA file operation fails.
     */
    static Graph build(
        const std::vector<std::string>& assembly_paths,
        std::size_t kmerlen,
        std::size_t windowsize,
        std::size_t n_cpu = 4,
        bool low_memory = false
    );

    /**
     * @brief Load a graph from NPY files using read-only memory mapping.
     *
     * The mapped files must remain unchanged while the graph is in use.
     * Runs basic validation by default and optionally runs full validation.
     *
     * @param path Directory containing the graph's NPY files.
     * @param full Enable full validation.
     * @param n_cpu Maximum number of workers for full validation.
     * @return A memory-mapped graph.
     * @throws std::invalid_argument If the NPY data or graph contents are invalid.
     * @throws std::filesystem::filesystem_error If an NPY file cannot be mapped.
     */
    static Graph load(
        const std::filesystem::path& path,
        bool full = false,
        std::size_t n_cpu = 1
    );

    /**
     * @brief Borrow the graph arrays without copying them.
     *
     * The view remains valid while the underlying storage is owned,
     * including after ownership is transferred by moving the graph.
     *
     * @return A read-only graph view, or an empty view for a moved-from graph.
     */
    GraphView view() const & noexcept;
    GraphView view() const && = delete;

    /**
     * @brief Save a heap-backed graph as NPY files in an existing directory.
     *
     * Existing graph files are overwritten.
     *
     * @param path Existing output directory.
     * @throws std::invalid_argument If the graph is memory-mapped or moved-from.
     * @throws std::filesystem::filesystem_error If the output directory is unavailable
     * or an NPY file cannot be opened, written, or closed.
     */
    void save(const std::filesystem::path& path) const;

    /**
     * @brief Validate graph invariants.
     *
     * Basic validation checks array lengths and boundary offsets in constant time.
     * Full validation additionally checks array contents and selected cross-array invariants.
     *
     * @param full Enable full validation.
     * @param n_cpu Maximum number of workers for full validation.
     * @throws std::invalid_argument If a checked invariant is violated or the graph is moved-from.
     */
    void validate(bool full = false, std::size_t n_cpu = 1) const;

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
