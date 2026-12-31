#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <limits>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <vector>

#include "fixtures.hpp"
#include "seqwin/graph_io.hpp"
#include "seqwin/query.hpp"
#include "seqwin/query_internals.hpp"

namespace seqwin::test {
namespace {

struct QuerySample {
    Graph graph = sample_graph();
    std::vector<std::string> paths = std::vector<std::string>(5);
    std::array<bool, 5> targets{true, false, true, false, true};
    QueryConfig config = query_config();

    QuerySample() {
        validate_graph(graph.view(), true);
        config.n_tar_th = 2;
        config.n_neg_th = 2;
    }

    QueryResults run() const {
        return query(graph.view(), paths, targets, config);
    }
};

auto node_fields(const RetainedNode& n) {
    return std::tie(n.idx, n.n_tar, n.n_neg);
}

auto edge_fields(const Edge& e) {
    return std::tie(e.first, e.second, e.weight);
}

auto signature_fields(const Signature& s) {
    return std::tie(s.subgraph_idx, s.n_tar, s.assembly_idx, s.record_idx,
                    s.start, s.stop, s.n_kmers, s.n_repeats);
}

} // namespace

TEST_CASE_METHOD(QuerySample, "Prevalences count assemblies even with repeated occurrences", "[query]") {
    SECTION("More targets than non-targets") {
        const auto result = run();
        CHECK(result.total_tar == 3);
        CHECK(result.total_neg == 2);
        const RetainedNode expected[]{
            {1, 3, 0}, {2, 3, 0}, {3, 3, 1}, {4, 2, 2}, {5, 2, 2}, {6, 0, 2}, {7, 0, 2}
        };
        CHECK(std::ranges::equal(result.nodes, expected, {}, node_fields, node_fields));
    }
    SECTION("Two nonadjacent targets") {
        targets[2] = false;
        const auto result = run();
        CHECK(result.total_tar == 2);
        CHECK(result.total_neg == 3);
        const RetainedNode expected[]{
            {1, 2, 1}, {2, 2, 1}, {3, 2, 2}, {4, 2, 2}, {5, 2, 2}, {6, 0, 2}, {7, 0, 2}
        };
        CHECK(std::ranges::equal(result.nodes, expected, {}, node_fields, node_fields));
    }
}

TEST_CASE_METHOD(QuerySample, "Pruning requires sufficient weight and one qualifying endpoint", "[query]") {
    SECTION("Edge weight must strictly exceed the threshold") {
        config.edge_weight_th_mul = 1.0 / 3;
        const auto result = run();
        CHECK(result.edge_weight_th == 1);
        // 5-6 only ties the threshold. Neither endpoint of 0-6 occurs in a target.
        const Edge expected[]{{4, 5, 4}, {1, 2, 3}, {2, 3, 3}, {5, 7, 2}};
        CHECK(std::ranges::equal(result.edges, expected, {}, edge_fields, edge_fields));
        CHECK(std::ranges::equal(result.nodes, std::array{1, 2, 3, 4, 5, 7}, {}, &RetainedNode::idx));
    }
    SECTION("Even the heaviest edge fails if both target counts only tie") {
        config.edge_weight_th_mul = 2.0 / 3;
        const auto result = run();
        CHECK(result.edge_weight_th == 2);
        const Edge expected[]{{1, 2, 3}, {2, 3, 3}};
        CHECK(std::ranges::equal(result.edges, expected, {}, edge_fields, edge_fields));
    }
}

TEST_CASE_METHOD(QuerySample, "Automatic thresholds use target presences and eligible ranks", "[query]") {
    config.n_tar_th.reset();
    config.n_neg_th.reset();
    config.tar_weight = 0;
    // Three nodes occur in three targets each and two in two targets each.
    // The presence-weighted mean is 35/13. Eligible non-target counts are 0, 0, 1.
    SECTION("Median") {
        const auto result = run();
        CHECK(result.n_tar_th == 3);
        CHECK(result.n_neg_th == 0);
        CHECK(result.subgraphs == std::vector<Subgraph>{{1, 2}});
    }
    SECTION("Highest rank") {
        config.neg_rank = 1;
        const auto result = run();
        CHECK(result.n_neg_th == 1);
        CHECK(result.subgraphs == std::vector<Subgraph>{{1, 2, 3}});
    }
}

TEST_CASE_METHOD(QuerySample, "Explicit thresholds and size limits constrain subgraphs", "[query]") {
    SECTION("Prevalence limits exclude non-target neighbors") {
        config.n_neg_th = 0;
        const auto result = run();
        CHECK(result.n_tar_th == 2);
        CHECK(result.n_neg_th == 0);
        CHECK(result.subgraphs == std::vector<Subgraph>{{1, 2}});
    }
    SECTION("A node cap splits growth and discards the singleton") {
        config.max_nodes_cap = 2;
        const auto result = run();
        CHECK(result.max_nodes == 2);
        CHECK(result.subgraphs == std::vector<Subgraph>{{1, 2}, {4, 5}});
    }
    SECTION("Length bounds use a gap of two for a three-k-mer window") {
        config.windowsize = 3;
        config.min_len = 4;
        config.max_len = 5;
        const auto result = run();
        CHECK(result.min_nodes == 3);
        CHECK(result.max_nodes == 3);
        CHECK(result.subgraphs == std::vector<Subgraph>{{1, 2, 3}});
    }
}

TEST_CASE("Frontier priority determines which node fills the last subgraph slot", "[query]") {
    const auto grow = [](RetainedNode first, RetainedNode second) {
        // Seed 10 is adjacent to both candidates, which are listed in reverse index order.
        const auto nodes = array<RetainedNode>({{10, 8, 0}, first, second});
        QueryResults results;
        internal::grow_subgraphs(
            internal::GraphTopology({0, 2, 3, 4}, array<std::size_t>({2, 1, 0, 0})),
            nodes, 8, 4, 4, 2, 2, results
        );
        return results.subgraphs;
    };
    SECTION("Lower maximum normalized score wins despite a higher sum") {
        // Node 30 has scores (0.75, 0.75), while node 20 has (1, 0).
        CHECK(grow({20, 4, 0}, {30, 5, 3}) == std::vector<Subgraph>{{10, 30}});
    }
    SECTION("Lower sum breaks a tie in the maximum score") {
        // Both maxima are 0.75. Node 30 occurs in fewer non-target assemblies.
        CHECK(grow({20, 5, 3}, {30, 5, 1}) == std::vector<Subgraph>{{10, 30}});
    }
    SECTION("Lower node index breaks a tie in both scores") {
        // Swapping the normalized scores (0.75, 0.25) preserves both priorities.
        CHECK(grow({20, 5, 1}, {30, 7, 3}) == std::vector<Subgraph>{{10, 20}});
    }
}

TEST_CASE("Subgraph growth leaves rejected and unclaimed nodes available to later seeds", "[query]") {
    Array<RetainedNode> nodes;
    std::size_t min_nodes = 2;
    std::vector<Subgraph> expected;
    SECTION("A rejected candidate leaves room for another neighbor") {
        // Node 20 ranks ahead of 30 but exceeds seed 10's non-target budget.
        // Seed 40 can accept 20 and reaches 10 through it, which is already claimed.
        nodes = array<RetainedNode>({{10, 8, 4}, {20, 5, 5}, {30, 2, 4}, {40, 8, 0}});
        expected = {{10, 30}, {40, 20}};
    }
    SECTION("An undersized expansion releases all of its tentative members") {
        // Seeds 10 and 30 can pair up but neither can afford 20's target deficit.
        // Seed 40 has enough surplus to cross 20 and recover both nodes.
        nodes = array<RetainedNode>({{10, 4, 4}, {20, 3, 4}, {30, 4, 4}, {40, 8, 4}});
        min_nodes = 3;
        expected = {{40, 20, 10, 30}};
    }

    // The undirected path is 30 -- 10 -- 20 -- 40.
    QueryResults results;
    internal::grow_subgraphs(
        internal::GraphTopology({0, 2, 4, 5, 6}, array<std::size_t>({1, 2, 0, 3, 0, 1})),
        nodes, 8, 4, 4, min_nodes, std::nullopt, results
    );
    CHECK(results.subgraphs == expected);
}

TEST_CASE_METHOD(QuerySample, "Representative selection combines forward and reverse support", "[query]") {
    config.n_tar_th = 3;
    SECTION("First longest run in the majority orientation supplies coordinates") {
        const auto result = run();
        REQUIRE(result.signatures.size() == 1);
        const auto& sig = result.signatures.front();
        // 123, 321, 321 agree up to reversal. Assembly 2 also has a shorter first run.
        CHECK(sig.subgraph_idx == 0);
        CHECK(sig.n_tar == 3);
        CHECK(sig.assembly_idx == 2);
        CHECK(sig.record_idx == 1);
        CHECK(sig.start == 8);
        CHECK(sig.stop == 15);
        CHECK(sig.n_kmers == 3);
        CHECK(sig.n_repeats == 2);
    }
    SECTION("A supported shorter order beats a longer individual run") {
        // Separate node 3 from its neighbors in records 0 and 6. The two runs
        // 12 and 21 together score 4, beating record 10's single 321 run.
        const auto first = graph.nodes.offsets[3];
        graph.nodes.kmers[first].pos = 12;
        graph.nodes.kmers[first + 2].pos = 1;
        REQUIRE_NOTHROW(validate_graph(graph.view(), true));
        const auto result = run();
        REQUIRE(result.signatures.size() == 1);
        CHECK(result.signatures.front().n_tar == 2);
        CHECK(result.signatures.front().n_kmers == 2);
    }
}

TEST_CASE_METHOD(QuerySample, "Parallel queries preserve ordered results across components", "[query]") {
    const auto serial = run();
    REQUIRE(serial.subgraphs == std::vector<Subgraph>{{1, 2, 3}, {4, 5}});
    REQUIRE(serial.signatures.size() == 2);
    config.n_cpu = 3;
    QueryResults parallel;
    SECTION("Heap-backed graph") {
        parallel = run();
    }
    SECTION("Memory-mapped graph") {
        TempDir dir;
        save_graph(graph, dir.path(""));
        const auto mapped = load_graph(dir.path(""));
        parallel = query(mapped.view(), paths, targets, config);
    }
    CHECK(std::ranges::equal(serial.nodes, parallel.nodes, {}, node_fields, node_fields));
    CHECK(std::ranges::equal(serial.edges, parallel.edges, {}, edge_fields, edge_fields));
    CHECK(parallel.subgraphs == serial.subgraphs);
    CHECK(std::ranges::equal(serial.signatures, parallel.signatures, {}, signature_fields, signature_fields));
    CHECK(parallel.total_tar == serial.total_tar);
    CHECK(parallel.total_neg == serial.total_neg);
    CHECK(parallel.edge_weight_th == serial.edge_weight_th);
    CHECK(parallel.n_tar_th == serial.n_tar_th);
    CHECK(parallel.n_neg_th == serial.n_neg_th);
    CHECK(parallel.min_nodes == serial.min_nodes);
    CHECK(parallel.max_nodes == serial.max_nodes);
}

TEST_CASE_METHOD(QuerySample, "Query rejects invalid assembly groups and settings", "[query]") {
    SECTION("Wrong number of paths") { paths.pop_back(); }
    SECTION("Wrong number of labels") {
        CHECK_THROWS_AS(query(graph.view(), paths, ArrayView<bool>(targets).first(4), config),
                        std::invalid_argument);
        return;
    }
    SECTION("No targets") { targets.fill(false); }
    SECTION("No non-targets") { targets.fill(true); }
    SECTION("Zero window") { config.windowsize = 0; }
    SECTION("Invalid quantile") { config.neg_rank = 1.1; }
    SECTION("Invalid weight") { config.tar_weight = -0.1; }
    SECTION("Nonfinite gap") { config.consec_kmer_mul = std::numeric_limits<double>::infinity(); }
    SECTION("Impossible prevalence") { config.n_tar_th = 4; }
    SECTION("Inverted size limits") { config.max_nodes_cap = 1; }
    SECTION("Unpaired outputs") { config.csv_path = "unused.csv"; }
    CHECK_THROWS_AS(run(), std::invalid_argument);
}

TEST_CASE_METHOD(QuerySample, "Queries fail when no subgraph or signature survives", "[query]") {
    SECTION("No eligible edges") { config.edge_weight_th_mul = 1; }
    SECTION("No sufficiently large component") { config.min_nodes_floor = 4; }
    SECTION("All representative runs are singletons") { config.consec_kmer_mul = 0.5; }
    CHECK_THROWS_AS(run(), std::runtime_error);
}

} // namespace seqwin::test
