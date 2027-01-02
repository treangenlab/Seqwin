#pragma once

#include <functional>
#include <string>
#include <vector>

namespace seqwin::utils {

/**
 * @brief A FASTA record.
 */
struct FastaRecord {
    /** Header text immediately after `>` up to the first whitespace. */
    std::string id;
    /** Sequence with whitespace removed and case preserved. */
    std::string sequence;
};

/**
 * @brief Stream records from a plain-text or gzip-compressed FASTA file.
 *
 * Records are visited sequentially in file order without retaining the entire file
 * in memory. Each record is valid only for the duration of the callback unless
 * moved into caller-owned storage.
 *
 * @param path Path to a FASTA or `.gz` FASTA file.
 * @param visit Callback that returns true to continue or false to stop reading.
 * @throws std::invalid_argument If the FASTA or gzip data is malformed or truncated.
 * @throws std::runtime_error If an unexpected gzip library error occurs.
 * @throws std::bad_alloc If zlib reports a memory allocation failure.
 * @throws std::filesystem::filesystem_error If a file operation fails.
 */
void stream_fasta(
    const std::string& path,
    const std::function<bool(FastaRecord&&)>& visit
);

/**
 * @brief Read records from a plain-text or gzip-compressed FASTA file.
 *
 * @param path Path to a FASTA or `.gz` FASTA file.
 * @return Vector of parsed FASTA records.
 * @throws std::invalid_argument If the FASTA or gzip data is malformed or truncated.
 * @throws std::runtime_error If an unexpected gzip library error occurs.
 * @throws std::bad_alloc If zlib reports a memory allocation failure.
 * @throws std::filesystem::filesystem_error If a file operation fails.
 */
std::vector<FastaRecord> read_fasta(const std::string& path);

} // namespace seqwin::utils
