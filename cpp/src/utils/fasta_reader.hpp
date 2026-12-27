#pragma once

#include <functional>
#include <string>
#include <vector>

namespace seqwin::utils {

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
 * @brief Stream records from a plain-text or gzip-compressed FASTA file.
 *
 * Records are visited sequentially in file order without retaining the entire file
 * in memory. Each record is valid only for the duration of the callback unless
 * moved into caller-owned storage.
 *
 * @param path Path to a FASTA or `.gz` FASTA file.
 * @param visit Callback that returns true to continue or false to stop reading.
 * @throws `std::runtime_error` If the file cannot be opened or read, or the FASTA
 * format is invalid.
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
 * @throws `std::runtime_error` If the file cannot be opened or read, or the FASTA
 * format is invalid.
 */
std::vector<FastaRecord> read_fasta(const std::string& path);

} // namespace seqwin::utils
