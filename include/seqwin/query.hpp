#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "seqwin/array.hpp"
#include "seqwin/graph.hpp"
#include "seqwin/signature.hpp"

namespace seqwin {

/**
 * @brief Represented by node indices of the original graph.
 */
using Subgraph = std::vector<std::size_t>;

/**
 * @brief See the Python `Config` class for individual parameter descriptions.
 */
struct QueryConfig {
    std::size_t kmerlen;
    std::size_t windowsize;
    double tar_weight;
    double neg_rank;
    std::size_t min_len;
    std::optional<std::size_t> max_len;
    double edge_weight_th_mul;
    std::optional<std::size_t> n_tar_th;
    std::optional<std::size_t> n_neg_th;
    std::size_t min_nodes_floor;
    std::optional<std::size_t> max_nodes_cap;
    double consec_kmer_mul;
    std::size_t n_cpu;
    std::optional<std::string> fasta_path;
    std::optional<std::string> csv_path;
};

/**
 * @brief Graph node retained by edge pruning.
 *
 * A node is retained if it is an endpoint of at least one retained edge.
 */
struct RetainedNode {
    /** Node index in the original graph. */
    std::size_t idx;
    /** Target prevalence (number of target assemblies containing this node's k-mer). */
    std::uint32_t n_tar;
    /** Non-target prevalence (number of non-target assemblies containing this node's k-mer). */
    std::uint32_t n_neg;
};

/**
 * @brief Results of querying the k-mer graph for a target group.
 *
 * Includes retained nodes and edges, generated subgraphs, extracted signatures,
 * assembly group sizes, and query thresholds.
 *
 * Retained nodes and edges follow their original order.
 */
struct QueryResults {
    /** Nodes that are endpoints of at least one retained edge. */
    Array<RetainedNode> nodes;
    /** Edges with sufficient weight and target prevalence at either endpoint. */
    std::vector<Edge> edges;
    /** Subgraphs represented by node indices of the original graph. */
    std::vector<Subgraph> subgraphs;
    /**
     * Valid signatures extracted from the subgraphs, in subgraph order.
     *
     * Not every subgraph yields a valid signature.
     * `Signature::subgraph_idx` identifies the corresponding subgraph.
     */
    std::vector<Signature> signatures;
    /** Number of target assemblies. */
    std::size_t total_tar;
    /** Number of non-target assemblies. */
    std::size_t total_neg;
    /** Graph edge weight threshold. */
    double edge_weight_th;
    /** Minimum mean target prevalence of a subgraph. */
    std::size_t n_tar_th;
    /** Maximum mean non-target prevalence of a subgraph. */
    std::size_t n_neg_th;
    /** Minimum number of nodes for a subgraph. */
    std::size_t min_nodes;
    /** Maximum number of nodes for a subgraph. */
    std::optional<std::size_t> max_nodes;
};

/**
 * @brief Query the k-mer graph for target-specific signatures.
 *
 * @pre The caller ensures that the graph is valid and that its underlying storage
 * remains valid and unchanged throughout the query.
 */
QueryResults query(
    const GraphView& graph,
    const std::vector<std::string>& assembly_paths,
    ArrayView<bool> is_targets,
    const QueryConfig& config
);

} // namespace seqwin
