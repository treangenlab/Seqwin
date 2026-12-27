#include "seqwin/query_internals.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include "seqwin/array.hpp"
#include "seqwin/query.hpp"
#include "utils/logging.hpp"
#include "utils/radix_sort.hpp"
#include "utils/thread_pool.hpp"

namespace seqwin::internal {
namespace {

/**
 * @brief Calculate the target or non-target prevalence of each graph node.
 *
 * Partition the node index range across worker threads. Each worker uses binary search
 * on sorted assembly node indices to count nodes within its assigned range.
 */
template <typename Counter>
TargetPrevalences build_target_prevalences(
    ArrayView<std::uint32_t> prevalences,
    ArrayView<std::size_t> assembly_nodes,
    ArrayView<std::size_t> node_offsets,
    ArrayView<bool> is_targets,
    bool count_targets,
    utils::ThreadPool& pool
) {
    // Group consecutive assemblies in the selected group into index ranges
    std::vector<IndexRange<std::uint32_t>> group_ranges;
    for (std::uint32_t assembly_idx = 0; assembly_idx < is_targets.size(); ++assembly_idx) {
        if (is_targets[assembly_idx] == count_targets) {
            if (group_ranges.empty() || group_ranges.back().stop != assembly_idx) {
                group_ranges.push_back({assembly_idx, assembly_idx + 1});
            } else {
                group_ranges.back().stop = assembly_idx + 1;
            }
        }
    }
    Array<Counter> counts(prevalences.size());
    pool.parallel_for_chunks(
        prevalences.size(), [&](std::size_t node_start, std::size_t node_stop, std::size_t
    ) {
        std::fill(
            counts.begin() + node_start,
            counts.begin() + node_stop,
            Counter{0}
        );
        for (const auto& [start, stop] : group_ranges) {
            for (std::size_t assembly_idx = start; assembly_idx < stop; ++assembly_idx) {
                if (node_offsets[assembly_idx] == node_offsets[assembly_idx + 1]) {
                    continue;
                }
                const auto* begin = assembly_nodes.data() + node_offsets[assembly_idx];
                const auto* end = assembly_nodes.data() + node_offsets[assembly_idx + 1];
                const auto* worker_begin = std::lower_bound(begin, end, node_start);
                const auto* worker_end = std::lower_bound(worker_begin, end, node_stop);
                for (const auto* node = worker_begin; node != worker_end; ++node) {
                    ++counts[*node];
                }
            }
        }
    });
    return TargetPrevalences(std::move(counts), count_targets, prevalences);
}

} // namespace

TargetPrevalences calculate_target_prevalences(
    ArrayView<std::uint32_t> prevalences,
    ArrayView<std::size_t> assembly_nodes,
    ArrayView<std::size_t> node_offsets,
    ArrayView<bool> is_targets,
    std::size_t total_tar,
    std::size_t total_neg,
    utils::ThreadPool& pool
) {
    // The smaller assembly group is counted using the narrowest safe counter type
    const bool count_targets = total_tar <= total_neg;
    const std::size_t group_size = count_targets ? total_tar : total_neg;
    if (group_size <= std::numeric_limits<std::uint8_t>::max()) {
        return build_target_prevalences<std::uint8_t>(
            prevalences, assembly_nodes, node_offsets, is_targets, count_targets, pool
        );
    }
    if (group_size <= std::numeric_limits<std::uint16_t>::max()) {
        return build_target_prevalences<std::uint16_t>(
            prevalences, assembly_nodes, node_offsets, is_targets, count_targets, pool
        );
    }
    return build_target_prevalences<std::uint32_t>(
        prevalences, assembly_nodes, node_offsets, is_targets, count_targets, pool
    );
}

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
) {
    // One endpoint occurrence of a retained edge
    // Used for building the CSR adjacency lists (offsets and neighbors)
    struct Endpoint {
        // Original graph node represented by this endpoint
        std::size_t node;
        // Index in the flattened edge array
        // The first endpoint has even index; the second endpoint has odd index
        std::size_t idx;
    };

    // Scan the prefix of edges (sorted by weight)
    // Keep edges with sufficient weight and target prevalence
    results.edges.clear();
    // Weights and prevalences should be strictly greater than edge_weight_th
    const std::size_t th = static_cast<std::size_t>(edge_weight_th);
    // Store each retained edge as two endpoint records
    std::vector<Endpoint> endpoints;
    target_prevalences.with([&](const auto& n_tar_at) {
        for (const auto& edge : edges) {
            if (edge.weight <= th) {
                break;
            }
            if (edge.first >= prevalences.size() || edge.second >= prevalences.size()) {
                throw std::invalid_argument("Edge endpoint does not correspond to a node");
            }
            if (n_tar_at(edge.first) > th || n_tar_at(edge.second) > th) {
                const auto n_retained = results.edges.size();
                results.edges.push_back(edge);
                endpoints.push_back({edge.first, n_retained * 2});
                endpoints.push_back({edge.second, n_retained * 2 + 1});
            }
        }
    });
    utils::lsd_radix_sort<11>(endpoints, &Endpoint::node, pool);

    // Offsets into the neighbors array
    std::vector<std::size_t> offsets;
    offsets.reserve(std::min(prevalences.size(), endpoints.size()) + 1);
    // Map endpoint indices to indices of retained nodes
    Array<std::size_t> node_indices(endpoints.size());
    for (std::size_t i = 0; i < endpoints.size(); ++i) {
        if (i == 0 || endpoints[i].node != endpoints[i - 1].node) {
            offsets.push_back(i);
        }
        node_indices[endpoints[i].idx] = offsets.size() - 1;
    }
    offsets.push_back(endpoints.size());

    // The sorted endpoints array is parallel to neighbors
    // For each endpoint, recover the index of the opposite endpoint
    Array<std::size_t> neighbors(endpoints.size());
    pool.parallel_for(endpoints.size(), [&](std::size_t i) {
        neighbors[i] = node_indices[endpoints[i].idx ^ 1];
    });
    node_indices.reset();

    // Populate QueryResults::nodes and calculate n_tar_th
    std::size_t sum_n_tar = 0;
    double sum_presence = 0.0;
    results.nodes = Array<RetainedNode>(offsets.size() - 1);
    target_prevalences.with([&](const auto& n_tar_at) {
        for (std::size_t i = 0; i < results.nodes.size(); ++i) {
            const auto node_idx = endpoints[offsets[i]].node;
            const std::size_t n_tar = n_tar_at(node_idx);
            const auto prevalence = prevalences[node_idx];
            if (n_tar > prevalence || n_tar > total_tar) {
                throw std::invalid_argument("Retained node n_tar is invalid");
            }
            const std::size_t n_neg = prevalence - n_tar;
            if (n_neg > total_neg) {
                throw std::invalid_argument("Retained node n_neg exceeds total_neg");
            }
            results.nodes[i] = RetainedNode{
                .idx = node_idx,
                .n_tar = static_cast<std::uint32_t>(n_tar),
                .n_neg = static_cast<std::uint32_t>(n_neg)
            };
            if (!n_tar_th) {
                sum_n_tar += n_tar;
                // Each of the n_tar presences contributes n_tar to the sum
                sum_presence += n_tar * n_tar;
            }
        }
    });
    std::vector<Endpoint>().swap(endpoints);

    if (n_tar_th) {
        results.n_tar_th = *n_tar_th;
    } else if (sum_n_tar == 0) {
        results.n_tar_th = 0;
    } else {
        const double mean_presence = sum_presence / sum_n_tar;
        const double total = total_tar;
        const double threshold = (1.0 - tar_weight) * mean_presence + tar_weight * total;
        results.n_tar_th = static_cast<std::size_t>(
            std::clamp(std::ceil(threshold), 0.0, total)
        );
    }

    return GraphTopology(
        std::move(offsets),
        std::move(neighbors)
    );
}

void grow_subgraphs(
    const GraphTopology& graph,
    const Array<RetainedNode>& nodes,
    std::size_t total_tar,
    std::int64_t n_tar_th,
    std::int64_t n_neg_th,
    std::size_t min_nodes,
    std::optional<std::size_t> max_nodes,
    QueryResults& results
) {
    struct FrontierNode {
        double max_score;
        double sum_score;
        std::size_t node;
    };
    const auto lower_priority = [](const FrontierNode& left, const FrontierNode& right) {
        return std::tie(left.max_score, left.sum_score, left.node) >
               std::tie(right.max_score, right.sum_score, right.node);
    };
    // Reuse heap storage across seeds
    std::vector<FrontierNode> frontier;

    // Nodes encountered in the current seed expansion are labeled with seed_epoch
    // Nodes accepted in any of the subgraphs are labeled with used
    Array<std::uint16_t> seen(nodes.size(), 0);
    // Epoch for the current seed expansion, reset before reaching used
    std::uint16_t seed_epoch = 0;
    constexpr auto used = std::numeric_limits<std::uint16_t>::max();

    std::size_t n_seeds = 0;
    const auto n_absence_th = total_tar - n_tar_th;
    const double n_absence_th_inv = n_absence_th == 0 ? 0.0 : 1.0 / n_absence_th;
    const double n_neg_th_inv = n_neg_th == 0 ? 0.0 : 1.0 / n_neg_th;
    const std::size_t max_nodes_value = max_nodes.value_or(
        std::numeric_limits<std::size_t>::max()
    );
    for (std::size_t seed = 0; seed < nodes.size(); ++seed) {
        if (nodes[seed].n_tar < n_tar_th || nodes[seed].n_neg > n_neg_th) {
            continue;
        }
        ++n_seeds;
        if (seen[seed] == used) {
            continue;
        }

        if (++seed_epoch == used) {
            for (auto& state : seen) {
                if (state != used) {
                    state = 0;
                }
            }
            seed_epoch = 1;
        }
        Subgraph subgraph{seed};
        seen[seed] = seed_epoch;
        std::int64_t tar_budget = nodes[seed].n_tar - n_tar_th;
        std::int64_t neg_budget = n_neg_th - nodes[seed].n_neg;

        const auto add_neighbors = [&](std::size_t node) {
            for (const auto neighbor : graph.neighbors(node)) {
                if (seen[neighbor] == used || seen[neighbor] == seed_epoch) {
                    continue;
                }
                seen[neighbor] = seed_epoch;
                const double n_absence = total_tar - nodes[neighbor].n_tar;
                const double n_neg = nodes[neighbor].n_neg;
                if (
                    (n_absence_th == 0 && n_absence != 0.0) ||
                    (n_neg_th == 0 && n_neg != 0.0)
                ) {
                    continue;
                }
                const double a = n_absence * n_absence_th_inv;
                const double b = n_neg * n_neg_th_inv;
                frontier.push_back({std::max(a, b), a + b, neighbor});
                std::push_heap(frontier.begin(), frontier.end(), lower_priority);
            }
        };
        if (max_nodes_value > 1) {
            add_neighbors(seed);
        }

        while (!frontier.empty()) {
            std::pop_heap(frontier.begin(), frontier.end(), lower_priority);
            const auto candidate = frontier.back();
            frontier.pop_back();

            const auto& node = nodes[candidate.node];
            const auto new_tar_budget = tar_budget + (node.n_tar - n_tar_th);
            const auto new_neg_budget = neg_budget + (n_neg_th - node.n_neg);
            if (new_tar_budget < 0 || new_neg_budget < 0) {
                continue;
            }
            subgraph.push_back(candidate.node);
            if (subgraph.size() == max_nodes_value) {
                break;
            }
            tar_budget = new_tar_budget;
            neg_budget = new_neg_budget;
            add_neighbors(candidate.node);
        }
        frontier.clear();

        // Output subgraphs using node indices from the original graph
        if (subgraph.size() >= min_nodes) {
            for (auto& node : subgraph) {
                seen[node] = used;
                node = nodes[node].idx;
            }
            results.subgraphs.push_back(std::move(subgraph));
        }
    }
    logger::info("- Found {:L} eligible seed nodes", n_seeds);
}

} // namespace seqwin::internal
