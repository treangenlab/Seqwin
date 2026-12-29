#pragma once

#include <array>
#include <cstddef>
#include <string_view>

namespace seqwin {

/**
 * @brief Columns in the signature metadata CSV.
 *
 * @li fasta_header: `<Signature::assembly_idx>-<record.id>-<Signature::start>:<Signature::stop>`
 * @li length: `Signature::stop - Signature::start`
 * @li f_tar: `Signature::n_tar / total_tar`
 * @li n_kmers: `Signature::n_kmers`
 * @li n_repeats: `Signature::n_repeats`
 */
inline constexpr std::array<std::string_view, 5> METADATA_NAMES = {
    "fasta_header", "length", "f_tar", "n_kmers", "n_repeats"
};

/**
 * @brief A signature is extracted from a subgraph, represented by a
 * consecutive k-mer run (a.k.a. the representative) found in target assemblies.
 *
 * Each target assembly contributes its longest run of subgraph k-mers.
 * Forward and reversed orders count toward the same canonical order.
 * The representative maximizes the product of run size and the number of supporting target assemblies.
 * Its sequence comes from the first k-mer run in the more frequent orientation.
 */
struct Signature {
    /** Index of the subgraph that produced the signature. */
    std::size_t subgraph_idx;
    /** Number of target assemblies whose longest run matches the representative. */
    std::size_t n_tar;
    /** Index of the assembly containing the representative. */
    std::size_t assembly_idx;
    /** Index of the FASTA record within the assembly. */
    std::size_t record_idx;
    /** 0-based start position in the FASTA record. */
    std::size_t start;
    /** Exclusive stop position in the FASTA record. */
    std::size_t stop;
    /** Size of the longest consecutive k-mer run in the assembly. */
    std::size_t n_kmers;
    /** Number of consecutive k-mer runs found in the assembly. */
    std::size_t n_repeats;
};

} // namespace seqwin
