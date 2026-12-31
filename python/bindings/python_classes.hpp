#pragma once

#include <cstddef>
#include <filesystem>
#include <variant>

#include <pybind11/pybind11.h>

#include "seqwin/graph_io.hpp"

namespace seqwin::bindings {

/** Python module path used by public classes. */
inline constexpr char public_module[] = "seqwin.core";

/**
 * @brief Provide the Python-facing graph over heap-backed or memory-mapped storage.
 *
 * Native algorithms access graph arrays through read-only views.
 */
class GraphPython {
public:
    explicit GraphPython(Graph&& graph);

    /**
     * Return a unified, non-owning graph view for downstream C++ processing,
     * independent of the underlying storage backend.
     */
    GraphView view() const &;
    GraphView view() const && = delete;

    /**
     * Save a heap-backed graph as NPY files in an existing directory.
     * Existing files are overwritten.
     */
    void save(const std::filesystem::path& path) const;

    /** Validate graph storage with `seqwin::validate_graph()`. */
    void validate(
        bool full = false,
        std::size_t n_cpu = 1
    ) const;

    /** Load and validate a graph from NPY files using read-only memory mapping. */
    static GraphPython load(
        const std::filesystem::path& path,
        bool full = false,
        std::size_t n_cpu = 1
    );

private:
    explicit GraphPython(GraphMmap&& graph);
    std::variant<Graph, GraphMmap> storage_;
};

void bind_python_classes(pybind11::module_& module);

} // namespace seqwin::bindings
