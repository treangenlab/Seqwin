#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace seqwin::internal {

/**
 * @brief A FASTA record.
 */
struct FastaRecord {
    /** FASTA record ID. */
    std::string id;
    /** FASTA record sequence. */
    std::string sequence;
};

/**
 * @brief Check whether a FASTA path has a case-insensitive `.gz` suffix.
 *
 * @param path Path to a FASTA file.
 * @return True if the path has a `.gz` suffix, ignoring case.
 */
bool is_gzip_fasta(std::string_view path);

/**
 * @brief Read records from a plain-text or gzip-compressed FASTA file.
 *
 * @param path Path to a FASTA or `.gz` FASTA file.
 * @return Vector of parsed FASTA records.
 * @throws `std::runtime_error` If the file cannot be opened or read, or the FASTA format is invalid.
 */
std::vector<FastaRecord> read_fasta(const std::string& path);

} // namespace seqwin::internal
