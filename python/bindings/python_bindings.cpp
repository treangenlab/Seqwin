#include "bindings/python_bindings.hpp"

#include <cerrno>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include "seqwin/graph.hpp"
#include "seqwin/query.hpp"
#include "utils/fasta_reader.hpp"
#include "utils/logging.hpp"

namespace py = pybind11;

namespace seqwin::bindings {
namespace {

void translate_filesystem_error(std::exception_ptr exception) {
    if (!exception) {
        return;
    }
    try {
        std::rethrow_exception(exception);
    } catch (const std::filesystem::filesystem_error& error) {
        const auto& path = error.path1().native();
        const auto size = static_cast<Py_ssize_t>(path.size());
#ifdef _WIN32
        auto filename = py::reinterpret_steal<py::object>(
            PyUnicode_FromWideChar(path.data(), size)
        );
#else
        auto filename = py::reinterpret_steal<py::object>(
            PyUnicode_DecodeFSDefaultAndSize(path.data(), size)
        );
#endif
        if (!filename) {
            return;
        }
#ifdef _WIN32
        if (error.code().category() == std::system_category()) {
            PyErr_SetExcFromWindowsErrWithFilenameObject(
                PyExc_OSError,
                error.code().value(),
                filename.ptr()
            );
            return;
        }
#endif
        errno = error.code().value();
        PyErr_SetFromErrnoWithFilenameObject(PyExc_OSError, filename.ptr());
    }
}

std::string normalize_path(const py::handle& path) {
    auto normalized = py::reinterpret_steal<py::object>(PyOS_FSPath(path.ptr()));
    if (!normalized) {
        throw py::error_already_set();
    }
    return normalized.cast<std::string>();
}

/**
 * @brief A reusable collection of assembly paths for native C++ calls.
 *
 * Paths are normalized using `os.fspath()` and stored as C++ strings,
 * avoiding repeated conversions.
 */
class AssemblyPaths {
public:
    explicit AssemblyPaths(const py::sequence& paths)
        : paths_(normalize_paths(paths))
    {}

    const std::vector<std::string>& paths() const noexcept {
        return paths_;
    }

private:
    std::vector<std::string> paths_;
};

} // namespace

std::vector<std::string> normalize_paths(const py::handle& assembly_paths) {
    if (
        py::isinstance<py::str>(assembly_paths) ||
        py::isinstance<py::bytes>(assembly_paths) ||
        !py::isinstance<py::sequence>(assembly_paths)
    ) {
        throw py::type_error("assembly_paths must be a sequence of str or os.PathLike[str] paths");
    }
    const auto sequence = py::reinterpret_borrow<py::sequence>(assembly_paths);
    std::vector<std::string> paths;
    paths.reserve(sequence.size());
    for (const auto& path : sequence) {
        paths.push_back(normalize_path(path));
    }
    return paths;
}

} // namespace seqwin::bindings

using namespace seqwin::bindings;

PYBIND11_MODULE(_native, m) {
    py::register_local_exception_translator(&translate_filesystem_error);

    PYBIND11_NUMPY_DTYPE(seqwin::Kmer, pos, record_idx);
    PYBIND11_NUMPY_DTYPE(seqwin::RetainedNode, idx, n_tar, n_neg);
    PYBIND11_NUMPY_DTYPE(seqwin::Edge, first, second, weight);

    py::tuple names(seqwin::METADATA_NAMES.size());
    for (std::size_t i = 0; i < seqwin::METADATA_NAMES.size(); ++i) {
        names[i] = py::str(std::string(seqwin::METADATA_NAMES[i]));
    }
    m.attr("_METADATA_NAMES") = std::move(names);

    py::class_<AssemblyPaths>(m, "AssemblyPaths")
        .def(py::init<const py::sequence&>(), py::arg("assembly_paths"))
        .def("__len__", [](const AssemblyPaths& paths) {
            return paths.paths().size();
        })
        .attr("__module__") = public_module;

    py::class_<seqwin::utils::FastaRecord>(m, "FastaRecord")
        .def_readonly("id", &seqwin::utils::FastaRecord::id)
        .def_readonly("sequence", &seqwin::utils::FastaRecord::sequence)
        .attr("__module__") = public_module;

    bind_python_classes(m);

    m.def("_config_logger",
        [](const std::optional<std::filesystem::path>& file, int level) {
            seqwin::logger::configure(file, static_cast<seqwin::logger::Level>(level));
        },
        py::arg("file") = py::none(),
        py::arg("level") = static_cast<int>(seqwin::logger::Level::INFO)
    );

    m.def("_log",
        [](int level, std::string_view message) {
            seqwin::logger::write(static_cast<seqwin::logger::Level>(level), message);
        },
        py::arg("level"),
        py::arg("message")
    );

    m.def("read_fasta",
        [](const py::object& path) {
            const auto assembly_path = normalize_path(path);
            py::gil_scoped_release release;
            return seqwin::utils::read_fasta(assembly_path);
        },
        py::arg("path")
    );
    m.attr("read_fasta").attr("__module__") = public_module;

    m.def("_query_native",
        [](const seqwin::Graph& graph,
           py::object assembly_paths,
           NumpyArray<bool> is_targets,
           std::size_t kmerlen,
           std::size_t windowsize,
           double tar_weight,
           double neg_rank,
           std::size_t min_len,
           std::optional<std::size_t> max_len,
           double edge_weight_th_mul,
           std::optional<std::size_t> n_tar_th,
           std::optional<std::size_t> n_neg_th,
           std::size_t min_nodes_floor,
           std::optional<std::size_t> max_nodes_cap,
           double consec_kmer_mul,
           std::size_t n_cpu,
           const std::optional<std::string>& fasta_path,
           const std::optional<std::string>& csv_path
        ) {
            const auto graph_view = graph.view();

            std::vector<std::string> normalized;
            const auto& paths = py::isinstance<AssemblyPaths>(assembly_paths)
                ? assembly_paths.cast<const AssemblyPaths&>().paths()
                : (normalized = normalize_paths(assembly_paths));

            validate_numpy<bool>(is_targets, "is_targets");
            const auto is_targets_view = view_numpy<bool>(is_targets);

            seqwin::QueryConfig config{
                .kmerlen = kmerlen,
                .windowsize = windowsize,
                .tar_weight = tar_weight,
                .neg_rank = neg_rank,
                .min_len = min_len,
                .max_len = max_len,
                .edge_weight_th_mul = edge_weight_th_mul,
                .n_tar_th = n_tar_th,
                .n_neg_th = n_neg_th,
                .min_nodes_floor = min_nodes_floor,
                .max_nodes_cap = max_nodes_cap,
                .consec_kmer_mul = consec_kmer_mul,
                .n_cpu = n_cpu,
                .fasta_path = fasta_path,
                .csv_path = csv_path
            };

            py::gil_scoped_release release;
            return seqwin::query(
                graph_view,
                paths,
                is_targets_view,
                config
            );
        },
        py::arg("graph"),
        py::arg("assembly_paths"),
        py::arg("is_targets").noconvert(),
        py::arg("kmerlen"),
        py::arg("windowsize"),
        py::arg("tar_weight"),
        py::arg("neg_rank"),
        py::arg("min_len"),
        py::arg("max_len"),
        py::arg("edge_weight_th_mul"),
        py::arg("n_tar_th"),
        py::arg("n_neg_th"),
        py::arg("min_nodes_floor"),
        py::arg("max_nodes_cap"),
        py::arg("consec_kmer_mul"),
        py::arg("n_cpu") = 1,
        py::arg("fasta_path") = py::none(),
        py::arg("csv_path") = py::none()
    );

}
