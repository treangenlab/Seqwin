#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <utility>
#include <variant>

#include "seqwin/graph.hpp"
#include "utils/array_mmap.hpp"

namespace seqwin {
namespace internal {

struct Nodes {
    Array<Kmer> kmers;
    Array<std::size_t> offsets;
    Array<std::uint32_t> prevalences;
    Array<std::uint64_t> hashes;

    std::size_t size() const noexcept {
        return hashes.size();
    }
};

struct GraphHeap {
    Nodes nodes;
    Array<Edge> edges;
    Array<std::uint32_t> record_offsets;
    Array<std::size_t> assembly_nodes;
    Array<std::size_t> node_offsets;

    GraphView view() const & noexcept {
        return {
            .nodes = {
                .kmers = nodes.kmers,
                .offsets = nodes.offsets,
                .prevalences = nodes.prevalences,
                .hashes = nodes.hashes
            },
            .edges = edges,
            .record_offsets = record_offsets,
            .assembly_nodes = assembly_nodes,
            .node_offsets = node_offsets
        };
    }
    GraphView view() const && = delete;
};

class GraphMmap {
public:
    explicit GraphMmap(const std::filesystem::path& path);

    GraphView view() const & noexcept;
    GraphView view() const && = delete;

private:
    utils::ArrayMmap<Kmer> kmers_;
    utils::ArrayMmap<std::size_t> offsets_;
    utils::ArrayMmap<std::uint32_t> prevalences_;
    utils::ArrayMmap<std::uint64_t> hashes_;
    utils::ArrayMmap<Edge> edges_;
    utils::ArrayMmap<std::uint32_t> record_offsets_;
    utils::ArrayMmap<std::size_t> assembly_nodes_;
    utils::ArrayMmap<std::size_t> node_offsets_;
};

} // namespace internal

struct Graph::Storage {
    std::variant<internal::GraphHeap, internal::GraphMmap> graph;

    explicit Storage(internal::GraphHeap&& heap)
        : graph(std::move(heap))
    {}

    explicit Storage(const std::filesystem::path& path)
        : graph(std::in_place_type<internal::GraphMmap>, path)
    {}
};

} // namespace seqwin
