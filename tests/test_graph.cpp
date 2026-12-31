#include <catch2/catch_test_macros.hpp>

#include <filesystem>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "fixtures.hpp"
#include "seqwin/graph.hpp"
#include "seqwin/graph_io.hpp"

namespace seqwin::test {

TEST_CASE("Moving a graph transfers storage and views borrow every array", "[graph]") {
    STATIC_REQUIRE_FALSE(std::is_copy_constructible_v<Graph>);
    STATIC_REQUIRE_FALSE(std::is_copy_assignable_v<Graph>);
    auto source = sample_graph();
    const auto* kmers = source.nodes.kmers.data();
    const auto* edges = source.edges.data();
    Graph moved(std::move(source));
    REQUIRE(moved.nodes.kmers.data() == kmers);
    Graph owner;
    owner = std::move(moved);
    REQUIRE(owner.edges.data() == edges);
    REQUIRE(owner.nodes.kmers.data() == kmers);

    const auto view = owner.view();
    CHECK(view.nodes.kmers.data() == owner.nodes.kmers.data());
    CHECK(view.nodes.offsets.data() == owner.nodes.offsets.data());
    CHECK(view.nodes.prevalences.data() == owner.nodes.prevalences.data());
    CHECK(view.nodes.hashes.data() == owner.nodes.hashes.data());
    CHECK(view.edges.data() == owner.edges.data());
    CHECK(view.record_offsets.data() == owner.record_offsets.data());
    CHECK(view.assembly_nodes.data() == owner.assembly_nodes.data());
    CHECK(view.node_offsets.data() == owner.node_offsets.data());
    CHECK_NOTHROW(validate_graph(view, true, 3));
}

TEST_CASE("Moving a mapped graph preserves borrowed arrays", "[graph]") {
    STATIC_REQUIRE_FALSE(std::is_copy_constructible_v<GraphMmap>);
    STATIC_REQUIRE_FALSE(std::is_copy_assignable_v<GraphMmap>);
    STATIC_REQUIRE_FALSE(std::is_invocable_v<
        decltype(save_graph), const GraphMmap&, const std::filesystem::path&
    >);
    TempDir dir;
    save_graph(sample_graph(), dir.path(""));
    auto source = load_graph(dir.path(""));
    const auto view = source.view();
    GraphMmap moved(std::move(source));
    source = std::move(moved);
    CHECK(source.view().nodes.kmers.data() == view.nodes.kmers.data());
    CHECK(source.view().edges.data() == view.edges.data());
    CHECK_NOTHROW(validate_graph(view, true));
}

TEST_CASE("Graph I/O rejects invalid directories, arrays and graph contents", "[graph]") {
    TempDir dir;
    auto graph = sample_graph();
    CHECK_THROWS_AS(save_graph(graph, dir.path("missing")), std::invalid_argument);
    save_graph(graph, dir.path(""));
    SECTION("Malformed header") {
        dir.write("edges.npy", "invalid header");
        CHECK_THROWS_AS(load_graph(dir.path("")), std::invalid_argument);
    }
    SECTION("Truncated payload") {
        const auto path = dir.path("node_offsets.npy");
        std::filesystem::resize_file(path, std::filesystem::file_size(path) - 1);
        CHECK_THROWS_AS(load_graph(dir.path("")), std::invalid_argument);
    }
    SECTION("Full validation rejects duplicate hashes") {
        graph.nodes.hashes[1] = graph.nodes.hashes[0];
        save_graph(graph, dir.path(""));
        CHECK_NOTHROW(load_graph(dir.path("")));
        CHECK_THROWS_AS(load_graph(dir.path(""), true, 2), std::invalid_argument);
    }
}

TEST_CASE("Empty graphs retain offset sentinels even without assemblies", "[graph]") {
    Graph graph;
    graph.nodes.offsets = array<std::size_t>({0});
    SECTION("No assemblies") {
        graph.record_offsets = array<std::uint32_t>({0});
        graph.node_offsets = array<std::size_t>({0});
    }
    SECTION("Empty assembly followed by records without nodes") {
        graph.record_offsets = array<std::uint32_t>({0, 0, 2});
        graph.node_offsets = array<std::size_t>({0, 0, 0});
    }
    CHECK_NOTHROW(validate_graph(graph.view()));
    CHECK_NOTHROW(validate_graph(graph.view(), true));
}

TEST_CASE("Basic validation rejects inconsistent lengths and sentinels", "[graph]") {
    auto graph = sample_graph();
    SECTION("Missing prevalence") { graph.nodes.prevalences.reset(); }
    SECTION("Wrong node offset count") { graph.nodes.offsets = array<std::size_t>({0, 27}); }
    SECTION("Missing record sentinel") { graph.record_offsets.reset(); }
    SECTION("Mismatched assembly counts") { graph.node_offsets = array<std::size_t>({0, 24}); }
    SECTION("Nonzero k-mer start") { graph.nodes.offsets.front() = 1; }
    SECTION("Nonzero record start") { graph.record_offsets.front() = 1; }
    SECTION("Nonzero membership start") { graph.node_offsets.front() = 1; }
    SECTION("Wrong occurrence total") { --graph.nodes.offsets.back(); }
    SECTION("Wrong membership total") { ++graph.node_offsets.back(); }
    CHECK_THROWS_AS(validate_graph(graph.view()), std::invalid_argument);
    CHECK_THROWS_AS(validate_graph(graph.view(), true), std::invalid_argument);
}

TEST_CASE("Full validation checks ordering, bounds and cross-array consistency", "[graph]") {
    auto graph = sample_graph();
    auto& nodes = graph.nodes;
    SECTION("Empty node") { nodes.offsets[1] = 0; }
    SECTION("Decreasing record offsets") { graph.record_offsets[2] = 1; }
    SECTION("Decreasing membership offsets") { graph.node_offsets[2] = 4; }
    SECTION("Duplicate hashes") { nodes.hashes[1] = nodes.hashes[0]; }
    SECTION("Occurrences out of order") { std::swap(nodes.kmers[0], nodes.kmers[1]); }
    SECTION("Unknown record") { nodes.kmers.back().record_idx = graph.record_offsets.back(); }
    SECTION("Zero prevalence") { nodes.prevalences[0] = 0; }
    SECTION("More assemblies than occurrences") { ++nodes.prevalences[0]; }
    SECTION("Prevalence sum differs from membership count") { ++nodes.prevalences[1]; }
    SECTION("Membership without records") { graph.record_offsets[1] = 0; }
    SECTION("Repeated membership") { graph.assembly_nodes[1] = graph.assembly_nodes[0]; }
    SECTION("Unknown member") { graph.assembly_nodes.back() = nodes.size(); }
    SECTION("Unknown endpoint") { graph.edges.back().second = nodes.size(); }
    SECTION("Reversed endpoints") { std::swap(graph.edges[0].first, graph.edges[0].second); }
    SECTION("Zero weight") { graph.edges.back().weight = 0; }
    SECTION("Weight exceeds prevalence") { ++graph.edges[0].weight; }
    SECTION("Increasing weight") { std::swap(graph.edges[0], graph.edges[1]); }
    SECTION("Tied edges out of order") { std::swap(graph.edges[1], graph.edges[2]); }
    CHECK_NOTHROW(validate_graph(graph.view()));
    CHECK_THROWS_AS(validate_graph(graph.view(), true, 3), std::invalid_argument);
}

} // namespace seqwin::test
