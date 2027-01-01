#include "seqwin/graph_storage.hpp"

#include <cstddef>
#include <filesystem>
#include <stdexcept>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <variant>

#include "utils/npy.hpp"

namespace seqwin {

static_assert(sizeof(std::size_t) == 8, "Seqwin graph NPY format requires an 8-byte std::size_t");

static_assert(std::is_trivially_copyable_v<Kmer>);
static_assert(std::is_standard_layout_v<Kmer>);
static_assert(sizeof(Kmer) == 8);
static_assert(offsetof(Kmer, pos) == 0);
static_assert(offsetof(Kmer, record_idx) == 4);

template <>
struct npy::Dtype<Kmer> {
    static constexpr std::string_view descr = "[('pos', '<u4'), ('record_idx', '<u4')]";
};

static_assert(std::is_trivially_copyable_v<Edge>);
static_assert(std::is_standard_layout_v<Edge>);
static_assert(sizeof(Edge) == 24);
static_assert(offsetof(Edge, first) == 0);
static_assert(offsetof(Edge, second) == 8);
static_assert(offsetof(Edge, weight) == 16);

template <>
struct npy::Dtype<Edge> {
    static constexpr std::string_view descr =
        "[('first', '<u8'), ('second', '<u8'), ('weight', '<u8')]";
};

namespace internal {

GraphMmap::GraphMmap(const std::filesystem::path& path)
    : kmers_(path / "kmers.npy")
    , offsets_(path / "offsets.npy")
    , prevalences_(path / "prevalences.npy")
    , hashes_(path / "hashes.npy")
    , edges_(path / "edges.npy")
    , record_offsets_(path / "record_offsets.npy")
    , assembly_nodes_(path / "assembly_nodes.npy")
    , node_offsets_(path / "node_offsets.npy")
{}

GraphView GraphMmap::view() const & noexcept {
    return {
        .nodes = {
            .kmers = kmers_.view(),
            .offsets = offsets_.view(),
            .prevalences = prevalences_.view(),
            .hashes = hashes_.view()
        },
        .edges = edges_.view(),
        .record_offsets = record_offsets_.view(),
        .assembly_nodes = assembly_nodes_.view(),
        .node_offsets = node_offsets_.view()
    };
}

} // namespace internal

Graph::Storage::Storage(internal::GraphHeap&& heap)
    : graph_(std::move(heap))
{}

Graph::Storage::Storage(internal::GraphMmap&& mmap)
    : graph_(std::move(mmap))
{}

GraphView Graph::Storage::view() const & noexcept {
    return std::visit(
        [](const auto& graph) {
            return graph.view();
        },
        graph_
    );
}

void Graph::Storage::save(const std::filesystem::path& path) const {
    const auto* graph = std::get_if<internal::GraphHeap>(&graph_);
    if (!graph) {
        throw std::invalid_argument("Cannot save a memory-mapped graph");
    }
    std::error_code error;
    const auto status = std::filesystem::status(path, error);
    if (error) {
        throw std::filesystem::filesystem_error("Unable to inspect graph directory", path, error);
    }
    if (!std::filesystem::exists(status)) {
        throw std::filesystem::filesystem_error(
            "Graph output directory does not exist", path,
            std::make_error_code(std::errc::no_such_file_or_directory)
        );
    }
    if (!std::filesystem::is_directory(status)) {
        throw std::filesystem::filesystem_error(
            "Invalid graph output directory", path,
            std::make_error_code(std::errc::not_a_directory)
        );
    }
    const auto view = graph->view();
    npy::write(path / "kmers.npy", view.nodes.kmers);
    npy::write(path / "offsets.npy", view.nodes.offsets);
    npy::write(path / "prevalences.npy", view.nodes.prevalences);
    npy::write(path / "hashes.npy", view.nodes.hashes);
    npy::write(path / "edges.npy", view.edges);
    npy::write(path / "record_offsets.npy", view.record_offsets);
    npy::write(path / "assembly_nodes.npy", view.assembly_nodes);
    npy::write(path / "node_offsets.npy", view.node_offsets);
}

} // namespace seqwin
