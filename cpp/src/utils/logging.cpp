#include "utils/logging.hpp"

#include <pybind11/pybind11.h>

namespace py = pybind11;

namespace seqwin::internal {

void append_grouped_integer(
    std::ostream& message,
    std::string digits
) {
    const auto start = digits.front() == '-' ? 1u : 0u;
    for (auto pos = digits.size(); pos > start + 3; pos -= 3) {
        digits.insert(pos - 3, 1, ',');
    }
    message << digits;
}

void emit_python_log(
    LogLevel level,
    const std::string& message
) {
    py::gil_scoped_acquire acquire;

    py::object logging = py::module_::import("logging");
    py::object logger = logging.attr("getLogger")("seqwin");

    logger.attr("log")(static_cast<int>(level), message);
}

} // namespace seqwin::internal
