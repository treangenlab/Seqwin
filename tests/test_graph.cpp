#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "fixtures.hpp"
#include "seqwin/graph.hpp"
#include "seqwin/graph_storage.hpp"
#include "utils/npy.hpp"

namespace seqwin::test {
namespace {

struct GraphSample {
    TempDir dir;
    Graph graph = Graph::build({dir.write("sample.fa", ">sample\nAAAAAC\n")}, 5, 1);
};

} // namespace

TEST_CASE_METHOD(GraphSample, "Moving a graph preserves borrowed arrays", "[graph]") {
    STATIC_REQUIRE_FALSE(std::is_copy_constructible_v<Graph>);
    STATIC_REQUIRE_FALSE(std::is_copy_assignable_v<Graph>);
    for (bool mapped : {false, true}) {
        CAPTURE(mapped);
        if (mapped) {
            graph.save(dir.path(""));
            graph = Graph::load(dir.path(""));
        }
        const auto borrowed = graph.view();
        Graph moved(std::move(graph));
        CHECK(moved.view().nodes.kmers.data() == borrowed.nodes.kmers.data());
        CHECK(graph.view().nodes.offsets.empty());
        CHECK_THROWS_AS(graph.validate(), std::invalid_argument);
        CHECK_THROWS_AS(graph.save(dir.path("")), std::invalid_argument);
        graph = std::move(moved);

        const auto view = graph.view();
        CHECK(view.nodes.kmers.data() == borrowed.nodes.kmers.data());
        CHECK(view.nodes.offsets.data() == borrowed.nodes.offsets.data());
        CHECK(view.nodes.prevalences.data() == borrowed.nodes.prevalences.data());
        CHECK(view.nodes.hashes.data() == borrowed.nodes.hashes.data());
        CHECK(view.edges.data() == borrowed.edges.data());
        CHECK(view.record_offsets.data() == borrowed.record_offsets.data());
        CHECK(view.assembly_nodes.data() == borrowed.assembly_nodes.data());
        CHECK(view.node_offsets.data() == borrowed.node_offsets.data());
        CHECK_NOTHROW(internal::validate_graph(borrowed, true, 3));
    }
}

TEST_CASE_METHOD(GraphSample, "Graph I/O rejects invalid directories, arrays and graph contents", "[graph]") {
    CHECK_THROWS_AS(graph.save(dir.path("missing")), std::filesystem::filesystem_error);
    graph.save(dir.path(""));
    SECTION("Malformed header") {
        dir.write("edges.npy", "invalid header");
        CHECK_THROWS_AS(Graph::load(dir.path("")), std::invalid_argument);
    }
    SECTION("Truncated payload") {
        const auto path = dir.path("node_offsets.npy");
        std::filesystem::resize_file(path, std::filesystem::file_size(path) - 1);
        CHECK_THROWS_AS(Graph::load(dir.path("")), std::invalid_argument);
    }
    SECTION("Full validation rejects duplicate hashes") {
        const auto hashes = graph.view().nodes.hashes;
        REQUIRE(hashes.size() == 2);
        npy::write<std::uint64_t>(dir.path("hashes.npy"), std::array{hashes[0], hashes[0]});
        CHECK_NOTHROW(Graph::load(dir.path("")));
        CHECK_THROWS_AS(Graph::load(dir.path(""), true, 2), std::invalid_argument);
    }
}

TEST_CASE("Empty graphs retain offset sentinels even without assemblies", "[graph]") {
    internal::GraphHeap graph;
    graph.nodes.offsets = array<std::size_t>({0});
    SECTION("No assemblies") {
        graph.record_offsets = array<std::uint32_t>({0});
        graph.node_offsets = array<std::size_t>({0});
    }
    SECTION("Empty assembly followed by records without nodes") {
        graph.record_offsets = array<std::uint32_t>({0, 0, 2});
        graph.node_offsets = array<std::size_t>({0, 0, 0});
    }
    CHECK_NOTHROW(internal::validate_graph(graph.view()));
    CHECK_NOTHROW(internal::validate_graph(graph.view(), true));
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
    CHECK_THROWS_AS(internal::validate_graph(graph.view()), std::invalid_argument);
    CHECK_THROWS_AS(internal::validate_graph(graph.view(), true), std::invalid_argument);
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
    CHECK_NOTHROW(internal::validate_graph(graph.view()));
    CHECK_THROWS_AS(internal::validate_graph(graph.view(), true, 3), std::invalid_argument);
}

} // namespace seqwin::test
