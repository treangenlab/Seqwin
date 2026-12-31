#include <catch2/catch_test_macros.hpp>

#include <array>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "fixtures.hpp"
#include "seqwin/build.hpp"
#include "seqwin/graph_io.hpp"
#include "seqwin/query.hpp"

namespace seqwin::test {
namespace {

std::string read_output(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    REQUIRE(input.is_open());
    return std::string(std::istreambuf_iterator<char>(input), {});
}

} // namespace

TEST_CASE("A shared target record survives construction, validation and query", "[pipeline]") {
    TempDir dir;
    const std::vector<std::string> paths{
        dir.write("a.fa", ">shared\nAACCGTTA\n>background\nCCCCCC\n"),
        dir.write("b.fa", ">background\nCCCCCC\n"),
        dir.write("c.fa", ">shared\nAACCGTTA\n")
    };
    const std::array targets{true, false, true};
    auto config = query_config();
    config.n_tar_th = 2;
    config.n_cpu = 2;
    const auto graph = build(paths, config.kmerlen, config.windowsize, config.n_cpu);
    REQUIRE_NOTHROW(validate_graph(graph.view(), true));
    CHECK(graph.nodes.size() == 5);

    save_graph(graph, dir.path(""));
    const auto mapped = load_graph(dir.path(""), true, config.n_cpu);
    const auto result = query(mapped.view(), paths, targets, config);
    REQUIRE(result.subgraphs.size() == 1);
    CHECK(result.subgraphs.front().size() == 4);
    REQUIRE(result.signatures.size() == 1);
    const auto& sig = result.signatures.front();
    CHECK(sig.assembly_idx == 0);
    CHECK(sig.n_tar == 2);
    CHECK(sig.start == 0);
    CHECK(sig.stop == 8);
    CHECK(sig.n_kmers == 4);
}

TEST_CASE("FASTA and CSV describe the returned signature and its source interval", "[pipeline]") {
    TempDir dir;
    const std::vector<std::string> paths{
        dir.write("a.fa", ">background\nCCCCCC\n"),
        dir.write("b.fa", ">short\nAC\n>marker,1 description\nNNaacc\ngttaNN\n"),
        dir.write("c.fa", ">background\nCCCCCC\n")
    };
    const std::array targets{true, true, false};
    auto config = query_config();
    config.fasta_path = dir.path("signatures.fa");
    config.csv_path = dir.path("metadata.csv");
    const auto graph = build(paths, config.kmerlen, config.windowsize);
    const auto result = query(graph.view(), paths, targets, config);
    REQUIRE(result.signatures.size() == 1);
    const auto& sig = result.signatures.front();
    CHECK(sig.assembly_idx == 1);
    CHECK(sig.record_idx == 1);
    CHECK(sig.start == 2);
    CHECK(sig.stop == 10);
    CHECK(sig.n_tar == 1);
    CHECK(result.total_tar == 2);
    CHECK(sig.n_kmers == 4);
    CHECK(sig.n_repeats == 1);

    CHECK(read_output(*config.fasta_path) == ">1-marker,1-2:10\nAACCGTTA\n");
    CHECK(read_output(*config.csv_path) ==
          "fasta_header,length,f_tar,n_kmers,n_repeats\n"
          "\"1-marker,1-2:10\",8,0.5,4,1\n");
}

TEST_CASE("Signature FASTA wraps at 80 bases and CSV escapes quoted record IDs", "[pipeline]") {
    TempDir dir;
    const std::string first_line = std::string(79, 'A') + 'C';
    const std::string tail = "GTTACGA";
    const std::vector<std::string> paths{
        dir.write("target.fa", ">marker,\"A\"\n" + first_line + tail + "\n"),
        dir.write("background.fa", ">short\nACGT\n")
    };
    const std::array targets{true, false};
    auto config = query_config();
    // Each of the eight 80-mers has its first C at a different position.
    config.kmerlen = 80;
    config.fasta_path = dir.path("wrapped.fa");
    config.csv_path = dir.path("quoted.csv");
    const auto graph = build(paths, config.kmerlen, config.windowsize);
    const auto result = query(graph.view(), paths, targets, config);
    REQUIRE(result.signatures.size() == 1);
    const auto& signature = result.signatures.front();
    CHECK(signature.stop - signature.start == first_line.size() + tail.size());

    CHECK(read_output(*config.fasta_path) == ">0-marker,\"A\"-0:87\n" + first_line + "\n" + tail + "\n");
    CHECK(read_output(*config.csv_path) ==
          "fasta_header,length,f_tar,n_kmers,n_repeats\n"
          "\"0-marker,\"\"A\"\"-0:87\",87,1,8,1\n");
}

} // namespace seqwin::test
