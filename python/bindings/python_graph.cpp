#include "bindings/python_classes.hpp"

#include <cstddef>
#include <filesystem>
#include <stdexcept>
#include <utility>
#include <variant>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl/filesystem.h>

#include "bindings/python_bindings.hpp"
#include "seqwin/build.hpp"

namespace py = pybind11;

namespace seqwin::bindings {

GraphPython::GraphPython(Graph&& graph)
    : storage_(std::move(graph))
{}

GraphPython::GraphPython(GraphMmap&& graph)
    : storage_(std::move(graph))
{}

GraphView GraphPython::view() const & {
    return std::visit(
        [](const auto& graph) {
            return graph.view();
        },
        storage_
    );
}

void GraphPython::save(const std::filesystem::path& path) const {
    const auto* graph = std::get_if<Graph>(&storage_);
    if (!graph) {
        throw std::invalid_argument("Cannot save a memory-mapped graph");
    }
    py::gil_scoped_release release;
    seqwin::save_graph(*graph, path);
}

void GraphPython::validate(
    bool full,
    std::size_t n_cpu
) const {
    py::gil_scoped_release release;
    seqwin::validate_graph(view(), full, n_cpu);
}

GraphPython GraphPython::load(
    const std::filesystem::path& path,
    bool full,
    std::size_t n_cpu
) {
    py::gil_scoped_release release;
    return GraphPython(seqwin::load_graph(path, full, n_cpu));
}

void bind_python_graph(py::module_& module) {
    py::class_<NodesNumpy>(module, "Nodes")
        .def("__len__", &NodesNumpy::size)
        .def_readonly("kmers", &NodesNumpy::kmers)
        .def_readonly("offsets", &NodesNumpy::offsets)
        .def_readonly("prevalences", &NodesNumpy::prevalences)
        .def_readonly("hashes", &NodesNumpy::hashes)
        .attr("__module__") = public_module;

    py::class_<GraphPython>(module, "Graph")
        .def(py::init(
            [](const py::sequence& assembly_paths,
               std::size_t kmerlen,
               std::size_t windowsize,
               std::size_t n_cpu,
               bool low_memory
            ) {
                const auto paths = normalize_paths(assembly_paths);
                Graph graph;
                {
                    py::gil_scoped_release release;
                    graph = build(paths, kmerlen, windowsize, n_cpu, low_memory);
                }
                return GraphPython(std::move(graph));
            }),
            py::arg("assembly_paths"),
            py::arg("kmerlen"),
            py::arg("windowsize"),
            py::arg("n_cpu") = 4,
            py::arg("low_memory") = false
        )
        .def_property_readonly("nodes", [](py::object self) {
            const auto& graph = self.cast<const GraphPython&>();
            const auto nodes = graph.view().nodes;
            return NodesNumpy{
                .kmers = to_numpy(nodes.kmers, self),
                .offsets = to_numpy(nodes.offsets, self),
                .prevalences = to_numpy(nodes.prevalences, self),
                .hashes = to_numpy(nodes.hashes, self)
            };
        })
        .def_property_readonly("edges", [](py::object self) {
            const auto& graph = self.cast<const GraphPython&>();
            return to_numpy(graph.view().edges, self);
        })
        .def_property_readonly("record_offsets", [](py::object self) {
            const auto& graph = self.cast<const GraphPython&>();
            return to_numpy(graph.view().record_offsets, self);
        })
        .def_property_readonly("assembly_nodes", [](py::object self) {
            const auto& graph = self.cast<const GraphPython&>();
            return to_numpy(graph.view().assembly_nodes, self);
        })
        .def_property_readonly("node_offsets", [](py::object self) {
            const auto& graph = self.cast<const GraphPython&>();
            return to_numpy(graph.view().node_offsets, self);
        })
        .def("save", &GraphPython::save, py::arg("path"))
        .def("validate", &GraphPython::validate,
            py::arg("full") = false,
            py::arg("n_cpu") = 1
        )
        .def_static("load", &GraphPython::load,
            py::arg("path"),
            py::arg("full") = false,
            py::arg("n_cpu") = 1
        )
        .attr("__module__") = public_module;
}

} // namespace seqwin::bindings
