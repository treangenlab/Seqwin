#include "seqwin/graph.hpp"

#include <cstddef>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "seqwin/build_graph.hpp"
#include "seqwin/graph_storage.hpp"
#include "seqwin/validate_graph.hpp"

namespace seqwin {

Graph::Graph(std::unique_ptr<Storage> storage)
    : storage_(std::move(storage))
{}

Graph::~Graph() = default;
Graph::Graph(Graph&&) noexcept = default;
Graph& Graph::operator=(Graph&&) noexcept = default;

Graph Graph::build(
    const std::vector<std::string>& assembly_paths,
    std::size_t kmerlen,
    std::size_t windowsize,
    std::size_t n_cpu,
    bool low_memory
) {
    return Graph(std::make_unique<Storage>(
        internal::build_graph(assembly_paths, kmerlen, windowsize, n_cpu, low_memory)
    ));
}

Graph Graph::load(
    const std::filesystem::path& path,
    bool full,
    std::size_t n_cpu
) {
    Graph graph(std::make_unique<Storage>(
        internal::GraphMmap(path)
    ));
    graph.validate(full, n_cpu);
    return graph;
}

GraphView Graph::view() const & noexcept {
    if (!storage_) {
        return {};
    }
    return storage_->view();
}

void Graph::save(const std::filesystem::path& path) const {
    if (!storage_) {
        throw std::invalid_argument("Cannot save a moved-from graph");
    }
    storage_->save(path);
}

void Graph::validate(
    bool full,
    std::size_t n_cpu
) const {
    if (!storage_) {
        throw std::invalid_argument("Cannot validate a moved-from graph");
    }
    internal::validate_graph(storage_->view(), full, n_cpu);
}

} // namespace seqwin
