#include "bindings/python_classes.hpp"

#include <bit>
#include <cstddef>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "bindings/python_bindings.hpp"
#include "seqwin/array.hpp"
#include "seqwin/query.hpp"

namespace py = pybind11;

namespace seqwin::bindings {
namespace {

// Define an explicit, versioned binary format
constexpr int pickle_version = 1;

static_assert(sizeof(std::size_t) == 8, "Seqwin requires a 64-bit platform");
static_assert(std::is_trivially_copyable_v<seqwin::RetainedNode>);
static_assert(std::is_standard_layout_v<seqwin::RetainedNode>);
static_assert(sizeof(seqwin::RetainedNode) == 16);
static_assert(offsetof(seqwin::RetainedNode, idx) == 0);
static_assert(offsetof(seqwin::RetainedNode, n_tar) == 8);
static_assert(offsetof(seqwin::RetainedNode, n_neg) == 12);
static_assert(std::is_trivially_copyable_v<seqwin::Edge>);
static_assert(std::is_standard_layout_v<seqwin::Edge>);
static_assert(sizeof(seqwin::Edge) == 24);
static_assert(offsetof(seqwin::Edge, first) == 0);
static_assert(offsetof(seqwin::Edge, second) == 8);
static_assert(offsetof(seqwin::Edge, weight) == 16);
static_assert(sizeof(double) == 8);
static_assert(std::numeric_limits<double>::is_iec559);

void check_pickle_endianness() {
    if constexpr (std::endian::native != std::endian::little) {
        throw std::runtime_error("Seqwin pickle format requires a little-endian platform");
    }
}

template <typename T>
py::bytes array_to_bytes(ArrayView<T> array) {
    static_assert(std::is_trivially_copyable_v<T>);
    check_pickle_endianness();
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
    check_pickle_endianness();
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

void bind_python_classes(py::module_& module) {
    bind_python_graph(module);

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
