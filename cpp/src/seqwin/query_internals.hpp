#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "seqwin/array.hpp"
#include "seqwin/graph.hpp"
#include "seqwin/query.hpp"
#include "utils/thread_pool.hpp"

namespace seqwin::internal {

/**
 * @brief Half-open numerical index range [start, stop).
 */
template <typename T>
struct IndexRange {
    T start;
    T stop;
};

/**
 * @brief Memory-efficient storage for accessing node target prevalence.
 *
 * Store the prevalence of each node in the smaller assembly group using
 * the narrowest safe counter type. Derive target prevalence from total
 * and non-target prevalence when necessary.
 */
class TargetPrevalences {
public:
    template <typename Counter>
    TargetPrevalences(
        Array<Counter>&& counts,
        bool count_targets,
        ArrayView<std::uint32_t> prevalences
    )
        : counts_(std::move(counts))
        , count_targets_(count_targets)
        , prevalences_(prevalences)
    {}

    /**
     * @brief Accept a function `fn` that needs access to node `n_tar`.
     *
     * The caller provides `fn`, which takes the `n_tar` accessor as its sole argument.
     * The accessor is selected once based on the counter type and stored assembly group.
     */
    template <typename Fn>
    void with(Fn&& fn) const {
        std::visit(
            [&](const auto& counts) {
                if (count_targets_) {
                    fn([&](std::size_t node_idx) -> std::size_t {
                        return counts[node_idx];
                    });
                } else {
                    fn([&](std::size_t node_idx) -> std::size_t {
                        const std::size_t n_neg = counts[node_idx];
                        if (n_neg > prevalences_[node_idx]) {
                            throw std::invalid_argument("Node n_neg exceeds prevalence");
                        }
                        return prevalences_[node_idx] - n_neg;
                    });
                }
            },
            counts_
        );
    }

    void reset() noexcept {
        std::visit([](auto& counts) { counts.reset(); }, counts_);
    }

private:
    std::variant<
        Array<std::uint8_t>,
        Array<std::uint16_t>,
        Array<std::uint32_t>
    > counts_;
    bool count_targets_;
    ArrayView<std::uint32_t> prevalences_;
};

/**
 * @brief Undirected graph stored as CSR adjacency lists.
 * Nodes are represented by compact indices.
 */
class GraphTopology {
public:
    GraphTopology(
        std::vector<std::size_t>&& offsets,
        Array<std::size_t>&& neighbors
    )
        : offsets_(std::move(offsets))
        , neighbors_(std::move(neighbors))
    {
        if (offsets_.empty()) {
            throw std::invalid_argument("Graph topology offsets must not be empty");
        }
        if (offsets_.front() != 0) {
            throw std::invalid_argument("Graph topology offsets must start with 0");
        }
        if (offsets_.back() != neighbors_.size()) {
            throw std::invalid_argument(
                "Final graph topology offset must equal the number of neighbors"
            );
        }
    }

    std::size_t size() const noexcept {
        return offsets_.empty() ? 0 : offsets_.size() - 1;
    }

    ArrayView<std::size_t> neighbors(std::size_t node_idx) const {
        if (neighbors_.empty()) {
            return {};
        }
        const auto start = offsets_[node_idx];
        return ArrayView<std::size_t>(neighbors_).subspan(
            start, offsets_[node_idx + 1] - start
        );
    }

    void reset() noexcept {
        std::vector<std::size_t>().swap(offsets_);
        neighbors_.reset();
    }

private:
    std::vector<std::size_t> offsets_;
    Array<std::size_t> neighbors_;
};

/**
 * @brief Calculate the target prevalence of each graph node.
 *
 * Count nodes in the smaller assembly group using the narrowest safe
 * counter type to reduce memory usage.
 */
TargetPrevalences calculate_target_prevalences(
    ArrayView<std::uint32_t> prevalences,
    ArrayView<std::size_t> assembly_nodes,
    ArrayView<std::size_t> node_offsets,
    ArrayView<bool> is_targets,
    std::size_t total_tar,
    std::size_t total_neg,
    utils::ThreadPool& pool
);

/**
 * @brief Prune edges, determine the target prevalence threshold, and construct CSR
 * adjacency lists.
 *
 * An edge is retained only if its weight and the target prevalence of at least one
 * endpoint exceed `edge_weight_th`.
 *
 * If `n_tar_th` is not provided, interpolate between the mean target presence of
 * retained nodes and `total_tar`, using `tar_weight`.
 *
 * The mean is taken over k-mer presences in target assemblies rather than unique graph
 * nodes. A node with target prevalence `n_tar` contributes `n_tar` presences, each with
 * a value of `n_tar`. Repeated occurrences within an assembly are counted only once.
 *
 * See Section 2.4 of the Seqwin publication for the statistical motivation.
 *
 * Retained nodes, edges, and the threshold are stored in `results`.
 */
GraphTopology prune_graph(
    ArrayView<Edge> edges,
    ArrayView<std::uint32_t> prevalences,
    const TargetPrevalences& target_prevalences,
    std::size_t total_tar,
    std::size_t total_neg,
    double edge_weight_th,
    double tar_weight,
    std::optional<std::size_t> n_tar_th,
    QueryResults& results,
    utils::ThreadPool& pool
);

/**
 * @brief Greedily grow disjoint subgraphs from eligible seeds.
 *
 * A seed must satisfy both target and non-target prevalence thresholds. During expansion,
 * prioritize nodes with high target prevalence and low non-target prevalence.
 *
 * A node is accepted only if it keeps the subgraph's mean prevalences within the limits.
 *
 * Subgraphs satisfying the size limits are stored in `results`.
 */
void grow_subgraphs(
    const GraphTopology& graph,
    const Array<RetainedNode>& nodes,
    std::size_t total_tar,
    std::int64_t n_tar_th,
    std::int64_t n_neg_th,
    std::size_t min_nodes,
    std::optional<std::size_t> max_nodes,
    QueryResults& results
);

/**
 * @brief Extract a signature from each subgraph in parallel.
 *
 * Return valid signatures in subgraph order. Write signature sequences
 * and metadata to FASTA and CSV if output paths are provided.
 */
std::vector<Signature> extract_signatures(
    const std::vector<Subgraph>& subgraphs,
    ArrayView<Kmer> kmers,
    ArrayView<std::size_t> offsets,
    ArrayView<std::uint32_t> record_offsets,
    const std::vector<std::string>& assembly_paths,
    ArrayView<bool> is_targets,
    std::size_t total_tar,
    std::size_t kmerlen,
    std::size_t windowsize,
    std::size_t min_len,
    double consec_kmer_mul,
    const std::optional<std::string>& fasta_path,
    const std::optional<std::string>& csv_path,
    utils::ThreadPool& pool
);

} // namespace seqwin::internal
