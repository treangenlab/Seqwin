#pragma once

#include <cstddef>
#include <filesystem>
#include <memory>

#include "seqwin/graph.hpp"

namespace seqwin {

/**
 * @brief Move-only owner of a read-only, memory-mapped graph.
 *
 * The mapped files must remain unchanged while the graph is in use.
 */
class GraphMmap {
public:
    ~GraphMmap();
    GraphMmap(const GraphMmap&) = delete;
    GraphMmap& operator=(const GraphMmap&) = delete;
    GraphMmap(GraphMmap&&) noexcept;
    GraphMmap& operator=(GraphMmap&&) noexcept;

    /**
     * @brief Return a read-only, non-owning view of the memory-mapped graph.
     *
     * No arrays are copied. The underlying storage must remain valid and
     * unchanged for the lifetime of the view.
     */
    GraphView view() const & noexcept;
    GraphView view() const && = delete;

private:
    struct Storage;
    std::unique_ptr<Storage> storage_;

    explicit GraphMmap(const std::filesystem::path& path);
    friend GraphMmap load_graph(const std::filesystem::path&, bool, std::size_t);
};

/**
 * @brief Save the graph arrays as NPY files in an existing directory.
 * Existing graph files are overwritten.
 */
void save_graph(
    const Graph& graph,
    const std::filesystem::path& path
);

/**
 * @brief Load a graph from a directory of NPY files using read-only memory mapping.
 * The mapped files must remain unchanged while the graph is in use.
 *
 * Runs basic graph validation by default and optionally runs full validation.
 */
GraphMmap load_graph(
    const std::filesystem::path& path,
    bool full = false,
    std::size_t n_cpu = 1
);

} // namespace seqwin
