#include <catch2/catch_test_macros.hpp>
#include <zlib.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <ranges>
#include <stdexcept>
#include <string>
#include <vector>

#include "fixtures.hpp"
#include "seqwin/build_worker_graph.hpp"
#include "seqwin/graph.hpp"

namespace seqwin::test {
namespace {

void check_graph(const Graph& actual_graph, const Graph& expected_graph) {
    const auto actual = actual_graph.view();
    const auto expected = expected_graph.view();
    CHECK(std::ranges::equal(actual.nodes.hashes, expected.nodes.hashes));
    CHECK(std::ranges::equal(actual.nodes.offsets, expected.nodes.offsets));
    CHECK(std::ranges::equal(actual.nodes.prevalences, expected.nodes.prevalences));
    CHECK(std::ranges::equal(actual.record_offsets, expected.record_offsets));
    CHECK(std::ranges::equal(actual.node_offsets, expected.node_offsets));
    CHECK(std::ranges::equal(actual.assembly_nodes, expected.assembly_nodes));
    REQUIRE(actual.nodes.kmers.size() == expected.nodes.kmers.size());
    for (std::size_t i = 0; i < actual.nodes.kmers.size(); ++i) {
        CAPTURE(i);
        CHECK(actual.nodes.kmers[i].pos == expected.nodes.kmers[i].pos);
        CHECK(actual.nodes.kmers[i].record_idx == expected.nodes.kmers[i].record_idx);
    }
    REQUIRE(actual.edges.size() == expected.edges.size());
    for (std::size_t i = 0; i < actual.edges.size(); ++i) {
        CAPTURE(i);
        CHECK(actual.edges[i].first == expected.edges[i].first);
        CHECK(actual.edges[i].second == expected.edges[i].second);
        CHECK(actual.edges[i].weight == expected.edges[i].weight);
    }
}

} // namespace

TEST_CASE("Build groups occurrences and counts each adjacency once per assembly", "[build]") {
    TempDir dir;
    // A = AAAAA, B = AAAAC (reverse complement GTTTT).
    // The paths are AAB | BA, AB, A. There is no B-B edge across records.
    const auto graph = Graph::build({
        dir.write("one.fa", ">first\nAAAAAAC\n>second\nGTTTTT\n"),
        dir.write("two.fa", ">third\nAAAAAC\n"),
        dir.write("three.fa", ">fourth\nAAAAA\n")
    }, 5, 1);
    const auto view = graph.view();
    const auto& nodes = view.nodes;
    REQUIRE_NOTHROW(graph.validate(true));
    REQUIRE(nodes.size() == 2);
    REQUIRE(nodes.kmers.size() == 8);
    CHECK(nodes.hashes[0] < nodes.hashes[1]);

    // Identify A by the first record's position zero, independent of hash values.
    const std::size_t a = nodes.kmers.front().pos == 0 ? 0 : 1;
    const auto check_node = [&](std::size_t node, std::initializer_list<Kmer> expected) {
        const auto occurrences = nodes.kmers.subspan(
            nodes.offsets[node], nodes.offsets[node + 1] - nodes.offsets[node]
        );
        CHECK(std::ranges::equal(occurrences, expected, [](Kmer x, Kmer y) {
            return x.pos == y.pos && x.record_idx == y.record_idx;
        }));
    };
    check_node(a, {{0, 0}, {1, 0}, {1, 1}, {0, 2}, {0, 3}});
    check_node(1 - a, {{2, 0}, {0, 1}, {1, 2}});
    CHECK(nodes.prevalences[a] == 3);
    CHECK(nodes.prevalences[1 - a] == 2);
    CHECK(std::ranges::equal(view.record_offsets, std::array{0, 2, 3, 4}));
    CHECK(std::ranges::equal(view.node_offsets, std::array{0, 2, 4, 5}));
    CHECK(std::ranges::equal(view.assembly_nodes, array<std::size_t>({0, 1, 0, 1, a})));
    REQUIRE(view.edges.size() == 2);
    CHECK(view.edges[0].first == 0);
    CHECK(view.edges[0].second == 1);
    CHECK(view.edges[0].weight == 2);
    CHECK(view.edges[1].first == a);
    CHECK(view.edges[1].second == a);
    CHECK(view.edges[1].weight == 1);
}

TEST_CASE("Build respects short records and rightmost ties at the window boundary", "[build]") {
    TempDir dir;
    const auto short_path = dir.write("short.fa", ">short\nAAAA\n>two-kmers\nAAAAAA\n");
    const auto empty = Graph::build({short_path}, 5, 3);
    CHECK_NOTHROW(empty.validate(true));
    CHECK(empty.view().nodes.size() == 0);
    CHECK(std::ranges::equal(empty.view().record_offsets, std::array{0, 2}));

    const auto path = dir.write("ties.fa", ">one-window\nAAAAAAA\n>two-windows\nAAAAAAAA\n");
    const auto graph = Graph::build({short_path, path}, 5, 3);
    REQUIRE_NOTHROW(graph.validate(true));
    const auto view = graph.view();
    REQUIRE(view.nodes.size() == 1);
    CHECK(std::ranges::equal(view.node_offsets, std::array{0, 0, 1}));
    const auto kmers = view.nodes.kmers;
    REQUIRE(kmers.size() == 3);
    CHECK(kmers[0].record_idx == 2);
    CHECK(kmers[0].pos == 2);
    CHECK(kmers[1].record_idx == 3);
    CHECK(kmers[1].pos == 2);
    CHECK(kmers[2].record_idx == 3);
    CHECK(kmers[2].pos == 3);
    REQUIRE(view.edges.size() == 1);
    CHECK(view.edges[0].first == view.edges[0].second);
    CHECK(view.edges[0].weight == 1);
}

TEST_CASE("Build preserves occurrences and edges across minimizer batches", "[build]") {
    TempDir dir;
    constexpr std::uint32_t batch_size = 1024;
    constexpr std::size_t kmerlen = 5;
    // A one-k-mer window emits every position. The first record has one full
    // batch of AAAAA followed by AAAAC. Their adjacency crosses the batch boundary.
    const std::vector<std::string> paths{dir.write(
        "batches.fa", ">long\n" + std::string(batch_size + kmerlen - 1, 'A') +
                          "C\n>short\nAAAAC\n"
    )};
    const auto graph = Graph::build(paths, kmerlen, 1);
    REQUIRE_NOTHROW(graph.validate(true));
    const auto view = graph.view();
    const auto& nodes = view.nodes;
    REQUIRE(nodes.size() == 2);
    REQUIRE(nodes.kmers.size() == batch_size + 2);
    CHECK(std::ranges::equal(view.record_offsets, std::array{0, 2}));

    const std::size_t a = nodes.kmers.front().pos == 0 ? 0 : 1;
    const std::size_t b = 1 - a;
    const auto a_kmers = nodes.kmers.subspan(nodes.offsets[a], nodes.offsets[a + 1] - nodes.offsets[a]);
    CHECK(std::ranges::equal(a_kmers, std::views::iota(std::uint32_t{0}, batch_size), {}, &Kmer::pos));
    CHECK(std::ranges::all_of(a_kmers, [](Kmer kmer) { return kmer.record_idx == 0; }));
    const auto b_kmers = nodes.kmers.subspan(nodes.offsets[b], nodes.offsets[b + 1] - nodes.offsets[b]);
    REQUIRE(b_kmers.size() == 2);
    CHECK(b_kmers[0].pos == batch_size);
    CHECK(b_kmers[0].record_idx == 0);
    CHECK(b_kmers[1].pos == 0);
    CHECK(b_kmers[1].record_idx == 1);

    // The two AAAAC occurrences straddle a record boundary and cannot form an edge.
    REQUIRE(view.edges.size() == 2);
    CHECK(std::ranges::any_of(view.edges, [a](Edge edge) {
        return edge.first == a && edge.second == a && edge.weight == 1;
    }));
    CHECK(std::ranges::any_of(view.edges, [](Edge edge) {
        return edge.first == 0 && edge.second == 1 && edge.weight == 1;
    }));
    check_graph(Graph::build(paths, kmerlen, 1, 1, true), graph);
}

TEST_CASE("Segment consumption visits each element in reverse index order", "[build]") {
    constexpr std::size_t segment_elements = 4;
    using Segments = ankerl::unordered_dense::segmented_vector<
        std::size_t, std::allocator<std::size_t>, segment_elements * sizeof(std::size_t)
    >;
    // Empty, one full segment, two full segments, and two full plus a partial.
    for (const auto size : {std::size_t{0}, segment_elements, 2 * segment_elements,
                           2 * segment_elements + 1}) {
        CAPTURE(size);
        Segments values;
        for (std::size_t i = 0; i < size; ++i) {
            values.emplace_back(i + 10);
        }
        auto remaining = size;
        internal::consume_segments(values, [&](std::size_t index, std::size_t value) {
            REQUIRE(remaining > 0);
            --remaining;
            CHECK(index == remaining);
            CHECK(value == remaining + 10);
        });
        CHECK(remaining == 0);
        CHECK(values.empty());
    }
}

TEST_CASE("Gzip and plain FASTA yield the same graph", "[build]") {
    TempDir dir;
    const std::string text = ">a description\r\nACGT\r\nATGGA\r\n>b\r\nTTGCTAG";
    const auto plain = dir.write("plain.fa", text);
    const auto compressed = dir.path("compressed.fa.gz");
    auto file = gzopen(compressed.c_str(), "wb");
    REQUIRE(file != nullptr);
    const auto bytes = gzwrite(file, text.data(), static_cast<unsigned>(text.size()));
    const auto status = gzclose(file);
    REQUIRE(status == Z_OK);
    REQUIRE(bytes == static_cast<int>(text.size()));
    const auto expected = Graph::build({plain}, 5, 1);
    REQUIRE(expected.view().nodes.kmers.size() == 8);
    check_graph(Graph::build({compressed}, 5, 1), expected);
}

TEST_CASE("Build rejects invalid sketch parameters and unreadable or malformed input", "[build]") {
    CHECK_THROWS_AS(Graph::build({}, 4, 1), std::invalid_argument);
    CHECK_THROWS_AS(Graph::build({}, 65536, 1), std::invalid_argument);
    CHECK_THROWS_AS(Graph::build({}, 5, 0), std::invalid_argument);

    TempDir dir;
    const auto valid = dir.write("valid.fa", ">ok\nACGTAC\n");
    CHECK_THROWS_AS(
        Graph::build({valid, dir.path("missing.fa")}, 5, 1, 2),
        std::filesystem::filesystem_error
    );
    CHECK_THROWS_AS(Graph::build({dir.write("header.fa", "ACGTAC\n")}, 5, 1), std::invalid_argument);
    CHECK_THROWS_AS(Graph::build({dir.write("empty.fa", ">id\n")}, 5, 1), std::invalid_argument);
}

TEST_CASE("Uneven worker partitions and low-memory replay preserve the entire graph", "[build]") {
    TempDir dir;
    const std::vector<std::string> paths{
        dir.write("a.fa", ">a\nAGCTGACATCGT\n>b\nGATTACAG\n"),
        dir.write("b.fa", ">c\nAGCTGACATCGT\n"),
        dir.write("c.fa", ">d\nGATTACAG\n>e\nAGCTGACATCAT\n"),
        dir.write("d.fa", ">f\nACG\n"),
        dir.write("e.fa", ">g\nAGCTGACATCGT\n>h\nTCTCGACATCGT\n")
    };
    const auto baseline = Graph::build(paths, 5, 2, 1, false);
    REQUIRE_NOTHROW(baseline.validate(true));
    REQUIRE_FALSE(baseline.view().edges.empty());
    check_graph(Graph::build(paths, 5, 2, 3, false), baseline);
    check_graph(Graph::build(paths, 5, 2, 1, true), baseline);
    check_graph(Graph::build(paths, 5, 2, 3, true), baseline);
}

} // namespace seqwin::test
