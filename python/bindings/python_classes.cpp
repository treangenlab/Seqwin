#include "bindings/python_classes.hpp"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include "bindings/python_bindings.hpp"
#include "seqwin/array.hpp"
#include "seqwin/build.hpp"
#include "seqwin/query.hpp"

namespace py = pybind11;

namespace seqwin::bindings {
namespace {

constexpr int pickle_version = 1;

static_assert(std::is_trivially_copyable_v<seqwin::RetainedNode>);
static_assert(std::is_standard_layout_v<seqwin::RetainedNode>);
static_assert(sizeof(seqwin::RetainedNode) == 16);
static_assert(offsetof(seqwin::RetainedNode, idx) == 0);
static_assert(offsetof(seqwin::RetainedNode, n_tar) == 8);
static_assert(offsetof(seqwin::RetainedNode, n_neg) == 12);
static_assert(
    std::endian::native == std::endian::little,
    "Seqwin pickle format requires a little-endian platform"
);

struct NodesNumpy {
    py::array kmers;
    py::array offsets;
    py::array prevalences;
    py::array hashes;

    std::size_t size() const noexcept {
        return hashes.size();
    }
};

template <typename T>
py::bytes array_to_bytes(ArrayView<T> array) {
    static_assert(std::is_trivially_copyable_v<T>);
    if (array.empty()) {
        return py::bytes();
    }
    return py::bytes(
        // py::bytes only accepts const char*
        reinterpret_cast<const char*>(array.data()),
        static_cast<py::ssize_t>(array.size_bytes())
    );
}

template <typename Container>
Container bytes_to_array(const py::bytes& value, const char* name) {
    using T = typename Container::value_type;
    static_assert(std::is_trivially_copyable_v<T>);
    char* bytes = nullptr;
    py::ssize_t size = 0;
    if (PyBytes_AsStringAndSize(value.ptr(), &bytes, &size) != 0) {
        throw py::error_already_set();
    }
    if (size % sizeof(T) != 0) {
        throw std::runtime_error(
            std::string("Invalid QueryResults pickle: ") + name +
            " byte length is not a multiple of the record size"
        );
    }
    Container result(size / sizeof(T));
    if (size != 0) {
        std::memcpy(result.data(), bytes, size);
    }
    return result;
}

} // namespace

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

void bind_python_classes(py::module_& module) {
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
                py::gil_scoped_release release;
                return GraphPython(
                    build(paths, kmerlen, windowsize, n_cpu, low_memory)
                );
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

    py::class_<QueryResults>(module, "QueryResults")
        .def_property_readonly("nodes", [](py::object self) {
            const auto& results = self.cast<const QueryResults&>();
            return to_numpy(results.nodes, self);
        })
        .def_property_readonly("edges", [](py::object self) {
            const auto& results = self.cast<const QueryResults&>();
            return to_numpy(results.edges, self);
        })
        .def_readonly("subgraphs", &QueryResults::subgraphs)
        .def_property_readonly("signatures", [](py::object self) {
            const auto& results = self.cast<const QueryResults&>();
            py::tuple signatures(results.signatures.size());
            for (std::size_t i = 0; i < results.signatures.size(); ++i) {
                signatures[i] = py::cast(
                    &results.signatures[i], py::return_value_policy::reference_internal, self
                );
            }
            return signatures;
        })
        .def_readonly("total_tar", &QueryResults::total_tar)
        .def_readonly("total_neg", &QueryResults::total_neg)
        .def_readonly("edge_weight_th", &QueryResults::edge_weight_th)
        .def_readonly("n_tar_th", &QueryResults::n_tar_th)
        .def_readonly("n_neg_th", &QueryResults::n_neg_th)
        .def_readonly("min_nodes", &QueryResults::min_nodes)
        .def_readonly("max_nodes", &QueryResults::max_nodes)
        .def(py::pickle(
            [](const QueryResults& value) {
                return py::make_tuple(
                    pickle_version,
                    array_to_bytes<RetainedNode>(value.nodes),
                    array_to_bytes<Edge>(value.edges),
                    value.subgraphs,
                    value.signatures,
                    value.total_tar,
                    value.total_neg,
                    value.edge_weight_th,
                    value.n_tar_th,
                    value.n_neg_th,
                    value.min_nodes,
                    value.max_nodes
                );
            },
            [](const py::tuple& state) {
                if (state.size() != 12 || state[0].cast<int>() != pickle_version) {
                    throw std::runtime_error("Invalid QueryResults pickle state or version");
                }
                return QueryResults{
                    .nodes = bytes_to_array<Array<RetainedNode>>(state[1].cast<py::bytes>(), "nodes"),
                    .edges = bytes_to_array<std::vector<Edge>>(state[2].cast<py::bytes>(), "edges"),
                    .subgraphs = state[3].cast<std::vector<Subgraph>>(),
                    .signatures = state[4].cast<std::vector<Signature>>(),
                    .total_tar = state[5].cast<std::size_t>(),
                    .total_neg = state[6].cast<std::size_t>(),
                    .edge_weight_th = state[7].cast<double>(),
                    .n_tar_th = state[8].cast<std::size_t>(),
                    .n_neg_th = state[9].cast<std::size_t>(),
                    .min_nodes = state[10].cast<std::size_t>(),
                    .max_nodes = state[11].cast<std::optional<std::size_t>>()
                };
            }
        ))
        .attr("__module__") = public_module;

    py::class_<Signature>(module, "Signature")
        .def_readonly("subgraph_idx", &Signature::subgraph_idx)
        .def_readonly("n_tar", &Signature::n_tar)
        .def_readonly("assembly_idx", &Signature::assembly_idx)
        .def_readonly("record_idx", &Signature::record_idx)
        .def_readonly("start", &Signature::start)
        .def_readonly("stop", &Signature::stop)
        .def_readonly("n_kmers", &Signature::n_kmers)
        .def_readonly("n_repeats", &Signature::n_repeats)
        .def(py::pickle(
            [](const Signature& value) {
                return py::make_tuple(
                    pickle_version,
                    value.subgraph_idx,
                    value.n_tar,
                    value.assembly_idx,
                    value.record_idx,
                    value.start,
                    value.stop,
                    value.n_kmers,
                    value.n_repeats
                );
            },
            [](const py::tuple& state) {
                if (state.size() != 9 || state[0].cast<int>() != pickle_version) {
                    throw std::runtime_error("Invalid Signature pickle state or version");
                }
                return Signature{
                    .subgraph_idx = state[1].cast<std::size_t>(),
                    .n_tar = state[2].cast<std::size_t>(),
                    .assembly_idx = state[3].cast<std::size_t>(),
                    .record_idx = state[4].cast<std::size_t>(),
                    .start = state[5].cast<std::size_t>(),
                    .stop = state[6].cast<std::size_t>(),
                    .n_kmers = state[7].cast<std::size_t>(),
                    .n_repeats = state[8].cast<std::size_t>()
                };
            }
        ))
        .attr("__module__") = public_module;
}

} // namespace seqwin::bindings
