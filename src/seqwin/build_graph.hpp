#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "seqwin/graph_storage.hpp"

namespace seqwin::internal {

GraphHeap build_graph(
    const std::vector<std::string>& assembly_paths,
    std::size_t kmerlen,
    std::size_t windowsize,
    std::size_t n_cpu,
    bool low_memory
);

} // namespace seqwin::internal
