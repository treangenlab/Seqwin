#pragma once

#include <cstddef>

#include "seqwin/graph.hpp"

namespace seqwin::internal {

void validate_graph(
    const GraphView& graph,
    bool full = false,
    std::size_t n_cpu = 1
);

} // namespace seqwin::internal
