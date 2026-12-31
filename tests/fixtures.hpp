#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>

#include "seqwin/graph_storage.hpp"
#include "seqwin/query.hpp"

namespace seqwin::internal {

void validate_graph(
    const GraphView& graph,
    bool full = false,
    std::size_t n_cpu = 1
);

} // namespace seqwin::internal

namespace seqwin::test {

class TempDir {
public:
    TempDir() {
        std::random_device random;
        const auto root = std::filesystem::temp_directory_path();
        for (int attempt = 0; attempt < 32; ++attempt) {
            path_ = root / ("seqwin-" + std::to_string(random()));
            if (std::filesystem::create_directory(path_)) {
                return;
            }
        }
        throw std::runtime_error("Could not create a unique test directory");
    }

    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;

    ~TempDir() {
        std::error_code ignored;
        std::filesystem::remove_all(path_, ignored);
    }

    std::string path(const std::string& name) const {
        return (path_ / name).string();
    }

    std::string write(const std::string& name, std::string_view text) const {
        std::ofstream out;
        out.exceptions(std::ios::failbit | std::ios::badbit);
        out.open(path(name), std::ios::binary);
        out << text;
        out.close();
        return path(name);
    }

private:
    std::filesystem::path path_;
};

template <typename T>
Array<T> array(std::initializer_list<T> values) {
    Array<T> result(values.size());
    std::ranges::copy(values, result.begin());
    return result;
}

// Each line is an assembly. Bars separate FASTA records, digits are node IDs.
//   123 | 45
//   06  | 3 | 457
//   1   | 321       (the second record's run starts at position 8)
//   06  | 457 | 65
//   321 | 45
inline internal::GraphHeap sample_graph() {
    return {
        .nodes = {
            .kmers = array<Kmer>({
                {0, 2}, {0, 7},
                {0, 0}, {0, 5}, {10, 6}, {2, 10},
                {1, 0}, {9, 6}, {1, 10},
                {2, 0}, {0, 3}, {8, 6}, {0, 10},
                {0, 1}, {0, 4}, {0, 8}, {0, 11},
                {1, 1}, {1, 4}, {1, 8}, {1, 9}, {1, 11},
                {1, 2}, {1, 7}, {0, 9},
                {2, 4}, {2, 8}
            }),
            .offsets = array<std::size_t>({0, 2, 6, 9, 13, 17, 22, 25, 27}),
            .prevalences = array<std::uint32_t>({2, 3, 3, 4, 4, 4, 2, 2}),
            .hashes = array<std::uint64_t>({10, 20, 30, 40, 50, 60, 70, 80})
        },
        .edges = array<Edge>({{4, 5, 4}, {1, 2, 3}, {2, 3, 3}, {0, 6, 2}, {5, 7, 2}, {5, 6, 1}}),
        .record_offsets = array<std::uint32_t>({0, 2, 5, 7, 10, 12}),
        .assembly_nodes = array<std::size_t>({
            1, 2, 3, 4, 5,
            0, 3, 4, 5, 6, 7,
            1, 2, 3,
            0, 4, 5, 6, 7,
            1, 2, 3, 4, 5
        }),
        .node_offsets = array<std::size_t>({0, 5, 11, 14, 19, 24})
    };
}

inline QueryConfig query_config() {
    return {
        .kmerlen = 5,
        .windowsize = 1,
        .tar_weight = 0.5,
        .neg_rank = 0.5,
        .min_len = 0,
        .max_len = std::nullopt,
        .edge_weight_th_mul = 0,
        .n_tar_th = 1,
        .n_neg_th = 0,
        .min_nodes_floor = 2,
        .max_nodes_cap = std::nullopt,
        .consec_kmer_mul = 1,
        .n_cpu = 1,
        .fasta_path = std::nullopt,
        .csv_path = std::nullopt
    };
}

} // namespace seqwin::test
