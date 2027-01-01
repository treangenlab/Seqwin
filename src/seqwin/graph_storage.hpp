#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <variant>

#include "seqwin/graph.hpp"
#include "utils/array_mmap.hpp"

namespace seqwin {
namespace internal {

/**
 * @brief Owning counterpart of `NodesView` used during graph construction.
 *
 * `merge_worker_graphs()` populates `hashes` and `offsets`.
 * `kmers` is materialized by `merge_worker_graphs()` in standard mode
 * or by `recompute_kmers()` in low-memory mode.
 * `build_assembly_nodes()` computes `prevalences`.
 */
struct Nodes {
    Array<Kmer> kmers;
    Array<std::size_t> offsets;
    Array<std::uint32_t> prevalences;
    Array<std::uint64_t> hashes;

    std::size_t size() const noexcept {
        return hashes.size();
    }
};

/**
 * @brief Mutable graph representation used by `build_graph()`.
 *
 * Arrays are populated in place.
 * The completed `GraphHeap` is moved into `Graph::Storage` by `Graph::build()`.
 *
 * `view()` does not require the graph to be fully constructed or validated.
 */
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

/**
 * @brief Read-only, memory-mapped counterpart of `GraphHeap`.
 *
 * Each array is backed by a separate `utils::ArrayMmap` instance,
 * which validates the NPY file and owns its read-only mapping.
 *
 * `view()` references the mapped payloads directly.
 */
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

/**
 * @brief Private storage representation of `Graph`.
 * Holds either a `GraphHeap` or a `GraphMmap`.
 */
struct Graph::Storage {
    explicit Storage(internal::GraphHeap&& heap);
    explicit Storage(internal::GraphMmap&& mmap);

    GraphView view() const & noexcept;
    GraphView view() const && = delete;

    /**
     * @brief Serialize the `GraphHeap` alternative of `graph_`.
     *
     * Rejects `GraphMmap` to prevent overwriting its own mmap files.
     */
    void save(const std::filesystem::path& path) const;

private:
    std::variant<internal::GraphHeap, internal::GraphMmap> graph_;
};

} // namespace seqwin
