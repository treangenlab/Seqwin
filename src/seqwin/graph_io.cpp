#include "seqwin/graph_io.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string_view>
#include <type_traits>

#include "utils/array_mmap.hpp"
#include "utils/npy.hpp"

namespace seqwin {
namespace utils {

static_assert(sizeof(std::size_t) == 8, "Seqwin graph I/O requires a 64-bit platform");

static_assert(std::is_trivially_copyable_v<Kmer>);
static_assert(std::is_standard_layout_v<Kmer>);
static_assert(sizeof(Kmer) == 8);
static_assert(offsetof(Kmer, pos) == 0);
static_assert(offsetof(Kmer, record_idx) == 4);

template <>
struct NpyDtype<Kmer> {
    static constexpr std::string_view descr = "[('pos', '<u4'), ('record_idx', '<u4')]";
};

static_assert(std::is_trivially_copyable_v<Edge>);
static_assert(std::is_standard_layout_v<Edge>);
static_assert(sizeof(Edge) == 24);
static_assert(offsetof(Edge, first) == 0);
static_assert(offsetof(Edge, second) == 8);
static_assert(offsetof(Edge, weight) == 16);

template <>
struct NpyDtype<Edge> {
    static constexpr std::string_view descr =
        "[('first', '<u8'), ('second', '<u8'), ('weight', '<u8')]";
};

} // namespace utils

struct GraphMmap::Storage {
    utils::ArrayMmap<Kmer> kmers;
    utils::ArrayMmap<std::size_t> offsets;
    utils::ArrayMmap<std::uint32_t> prevalences;
    utils::ArrayMmap<std::uint64_t> hashes;
    utils::ArrayMmap<Edge> edges;
    utils::ArrayMmap<std::uint32_t> record_offsets;
    utils::ArrayMmap<std::size_t> assembly_nodes;
    utils::ArrayMmap<std::size_t> node_offsets;

    explicit Storage(const std::filesystem::path& path)
        : kmers(path / "kmers.npy")
        , offsets(path / "offsets.npy")
        , prevalences(path / "prevalences.npy")
        , hashes(path / "hashes.npy")
        , edges(path / "edges.npy")
        , record_offsets(path / "record_offsets.npy")
        , assembly_nodes(path / "assembly_nodes.npy")
        , node_offsets(path / "node_offsets.npy")
    {}
};

GraphMmap::GraphMmap(const std::filesystem::path& path)
    : storage_(std::make_unique<Storage>(path))
{}

GraphMmap::~GraphMmap() = default;
GraphMmap::GraphMmap(GraphMmap&&) noexcept = default;
GraphMmap& GraphMmap::operator=(GraphMmap&&) noexcept = default;

GraphView GraphMmap::view() const & noexcept {
    if (!storage_) {
        return {};
    }
    return {
        .nodes = {
            .kmers = storage_->kmers.view(),
            .offsets = storage_->offsets.view(),
            .prevalences = storage_->prevalences.view(),
            .hashes = storage_->hashes.view()
        },
        .edges = storage_->edges.view(),
        .record_offsets = storage_->record_offsets.view(),
        .assembly_nodes = storage_->assembly_nodes.view(),
        .node_offsets = storage_->node_offsets.view()
    };
}

void save_graph(
    const Graph& graph,
    const std::filesystem::path& path
) {
    if (!std::filesystem::is_directory(path)) {
        throw std::invalid_argument("Expected an existing graph directory: " + path.string());
    }
    const auto view = graph.view();
    utils::write_npy(path / "kmers.npy", view.nodes.kmers);
    utils::write_npy(path / "offsets.npy", view.nodes.offsets);
    utils::write_npy(path / "prevalences.npy", view.nodes.prevalences);
    utils::write_npy(path / "hashes.npy", view.nodes.hashes);
    utils::write_npy(path / "edges.npy", view.edges);
    utils::write_npy(path / "record_offsets.npy", view.record_offsets);
    utils::write_npy(path / "assembly_nodes.npy", view.assembly_nodes);
    utils::write_npy(path / "node_offsets.npy", view.node_offsets);
}

GraphMmap load_graph(
    const std::filesystem::path& path,
    bool full,
    std::size_t n_cpu
) {
    GraphMmap graph(path);
    validate_graph(graph.view(), full, n_cpu);
    return graph;
}

} // namespace seqwin
