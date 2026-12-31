#include "seqwin/graph.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>

#include "seqwin/graph_storage.hpp"
#include "utils/npy.hpp"

namespace seqwin {

static_assert(sizeof(std::size_t) == 8, "Seqwin graph I/O requires a 64-bit platform");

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

internal::GraphMmap::GraphMmap(const std::filesystem::path& path)
    : kmers_(path / "kmers.npy")
    , offsets_(path / "offsets.npy")
    , prevalences_(path / "prevalences.npy")
    , hashes_(path / "hashes.npy")
    , edges_(path / "edges.npy")
    , record_offsets_(path / "record_offsets.npy")
    , assembly_nodes_(path / "assembly_nodes.npy")
    , node_offsets_(path / "node_offsets.npy")
{}

GraphView internal::GraphMmap::view() const & noexcept {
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

Graph::Graph(std::unique_ptr<Storage> storage)
    : storage_(std::move(storage))
{}

Graph::~Graph() = default;
Graph::Graph(Graph&&) noexcept = default;
Graph& Graph::operator=(Graph&&) noexcept = default;

GraphView Graph::view() const & noexcept {
    if (!storage_) {
        return {};
    }
    return std::visit(
        [](const auto& graph) {
            return graph.view();
        },
        storage_->graph
    );
}

void Graph::save(const std::filesystem::path& path) const {
    if (!storage_) {
        throw std::invalid_argument("Cannot save a moved-from graph");
    }
    const auto* graph = std::get_if<internal::GraphHeap>(&storage_->graph);
    if (!graph) {
        throw std::invalid_argument("Cannot save a memory-mapped graph");
    }
    if (!std::filesystem::is_directory(path)) {
        throw std::invalid_argument("Expected an existing graph directory: " + path.string());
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

Graph Graph::load(
    const std::filesystem::path& path,
    bool full,
    std::size_t n_cpu
) {
    Graph graph(std::make_unique<Storage>(path));
    graph.validate(full, n_cpu);
    return graph;
}

} // namespace seqwin
