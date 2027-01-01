#include "utils/fasta_reader.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cstddef>
#include <fstream>
#include <functional>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <zlib.h>

#include "utils/errors.hpp"

namespace seqwin::utils {
namespace {

/** Size of each decompressed chunk read from zlib (256 KiB). */
constexpr std::size_t gz_read_buf_size = 1U << 18;
/** Size of zlib's internal I/O buffer (128 KiB). */
constexpr unsigned gz_internal_buf_size = 1U << 17;

std::string extract_id(std::string_view header) {
    const std::size_t id_stop = header.find_first_of(" \t\n\r\f\v");
    if (id_stop == std::string_view::npos) {
        return std::string(header);
    }
    return std::string(header.substr(0, id_stop));
}

bool is_ascii_whitespace_only(std::string_view text) {
    return text.find_first_not_of(" \t\n\r\f\v") == std::string_view::npos;
}

template<typename NextLine>
void read_fasta_core(
    const std::string& path,
    const std::function<bool(FastaRecord&&)>& visit,
    NextLine&& next_line
) {
    std::string_view line;
    FastaRecord current;
    bool have_current = false;
    std::size_t line_number = 0;
    std::size_t header_line = 0;

    auto finish_record = [&]() {
        if (current.sequence.empty()) {
            throw std::invalid_argument(
                "Invalid FASTA: empty sequence for record '" + current.id + "' in " +
                path + " at line " + std::to_string(header_line)
            );
        }
        return visit(std::move(current));
    };

    while (next_line(line)) {
        ++line_number;
        if (!line.empty() && line.back() == '\r') {
            line.remove_suffix(1);
        }

        if (line.empty()) {
            continue;
        }
        const bool is_header = line[0] == '>';
        if (is_header && have_current && !finish_record()) {
            return;
        }
        if (line.find('\0') != std::string_view::npos) {
            const std::string record = have_current && !is_header
                ? " in sequence for record '" + current.id + "'"
                : "";
            throw std::invalid_argument(
                "Invalid FASTA: embedded null byte" + record + " in " + path +
                " at line " + std::to_string(line_number)
            );
        }
        if (is_ascii_whitespace_only(line)) {
            continue;
        }
        if (is_header) {
            current.id = extract_id(line.substr(1));
            if (current.id.empty()) {
                throw std::invalid_argument(
                    "Invalid FASTA: empty record ID in " + path +
                    " at line " + std::to_string(line_number)
                );
            }
            current.sequence.clear();
            header_line = line_number;
            have_current = true;
            continue;
        }

        if (!have_current) {
            throw std::invalid_argument(
                "Invalid FASTA: sequence encountered before header in " + path +
                " at line " + std::to_string(line_number)
            );
        }

        const auto first_ws = line.find_first_of(" \t\n\r\f\v");
        if (first_ws == std::string::npos) {
            current.sequence.append(line.data(), line.size());
            continue;
        }

        const std::size_t needed = current.sequence.size() + line.size();
        if (needed > current.sequence.capacity()) {
            const std::size_t grown = std::max(current.sequence.capacity() * 2, needed);
            current.sequence.reserve(grown);
        }
        for (char c : line) {
            if (!std::isspace(static_cast<unsigned char>(c))) {
                current.sequence.push_back(c);
            }
        }
    }

    if (have_current) {
        finish_record();
    }
}

void read_plain_fasta(
    const std::string& path,
    const std::function<bool(FastaRecord&&)>& visit
) {
    std::ifstream in;
    errno = 0;
    in.open(path);
    if (!in) {
        const int error_number = errno;
        errors::throw_file_error("Unable to open FASTA", path, error_number);
    }

    std::string line_storage;
    read_fasta_core(path, visit, [&](std::string_view& line) -> bool {
        errno = 0;
        if (!std::getline(in, line_storage)) {
            const int error_number = errno;
            if (in.bad() || !in.eof()) {
                errors::throw_file_error("Unable to read FASTA", path, error_number);
            }
            return false;
        }
        line = line_storage;
        return true;
    });
}

[[noreturn]] void throw_gzip_error(
    const char* operation,
    const std::string& path,
    int status,
    int error_number,
    const char* description
) {
    if (status == Z_MEM_ERROR) {
        throw std::bad_alloc();
    }

    const std::string detail = " (zlib " + std::to_string(status) + "): " +
        (description && *description ? description : "unknown error");
    if (status == Z_ERRNO) {
        const std::string message = operation + detail;
        errors::throw_file_error(message.c_str(), path, error_number);
    }
    const std::string message = std::string(operation) + " for " + path + detail;
    // The gzip read and close APIs use Z_BUF_ERROR for incomplete streams
    if (status == Z_DATA_ERROR || status == Z_BUF_ERROR) {
        throw std::invalid_argument(message);
    }
    throw std::runtime_error(message);
}

void read_gz_fasta(
    const std::string& path,
    const std::function<bool(FastaRecord&&)>& visit
) {
    errno = 0;
    gzFile raw_gz = gzopen(path.c_str(), "rbG");
    const int open_error = errno;
    if (raw_gz == nullptr) {
        if (open_error) {
            errors::throw_file_error("Unable to open gzip FASTA", path, open_error);
        }
        throw std::runtime_error("Unable to open gzip FASTA: " + path);
    }

    std::unique_ptr<gzFile_s, decltype(&gzclose)> gz(raw_gz, &gzclose);
    if (gzbuffer(gz.get(), gz_internal_buf_size) != 0) {
        throw std::runtime_error("Unable to configure gzip buffer: " + path);
    }

    std::array<char, gz_read_buf_size> buf;
    std::string carry;
    std::size_t line_start = 0;
    std::size_t search_start = 0;
    bool at_eof = false;

    auto fill_buffer = [&]() {
        if (at_eof) {
            return;
        }

        errno = 0;
        const int bytes = gzread(
            gz.get(),
            buf.data(),
            static_cast<unsigned int>(buf.size())
        );
        const int read_error = errno;
        int errnum = Z_OK;
        const char* err = gzerror(gz.get(), &errnum);
        if (bytes < 0 || errnum != Z_OK) {
            throw_gzip_error("Unable to read gzip FASTA", path, errnum, read_error, err);
        }
        if (bytes == 0) {
            at_eof = true;
            return;
        }
        carry.append(buf.data(), static_cast<std::size_t>(bytes));
    };

    read_fasta_core(path, visit, [&](std::string_view& line) -> bool {
        for (;;) {
            if (line_start > gz_read_buf_size && line_start >= carry.size() / 2) {
                carry.erase(0, line_start);
                search_start -= line_start;
                line_start = 0;
            }

            const std::size_t nl = carry.find('\n', search_start);
            if (nl != std::string::npos) {
                line = std::string_view(carry.data() + line_start, nl - line_start);
                line_start = nl + 1;
                search_start = line_start;
                return true;
            }

            search_start = carry.size();

            if (at_eof) {
                if (line_start < carry.size()) {
                    line = std::string_view(
                        carry.data() + line_start,
                        carry.size() - line_start
                    );
                    line_start = carry.size();
                    search_start = line_start;
                    return true;
                }
                return false;
            }

            fill_buffer();
            if (line_start > gz_read_buf_size && line_start >= carry.size() / 2) {
                carry.erase(0, line_start);
                search_start -= line_start;
                line_start = 0;
            }
        }
    });
    errno = 0;
    const int status = gzclose(gz.release());
    const int close_error = errno;
    if (status != Z_OK) {
        const char* description = status == Z_BUF_ERROR
            ? "unexpected end of file"
            : zError(status);
        throw_gzip_error("Unable to close gzip FASTA", path, status, close_error, description);
    }
}

bool is_gzip_fasta(std::string_view path) {
    constexpr std::string_view suffix = ".gz";
    return path.size() >= suffix.size() && std::equal(
        suffix.rbegin(), suffix.rend(), path.rbegin(),
        [](unsigned char left, unsigned char right) {
            return std::tolower(left) == std::tolower(right);
        }
    );
}

} // namespace

void stream_fasta(
    const std::string& path,
    const std::function<bool(FastaRecord&&)>& visit
) {
    if (is_gzip_fasta(path)) {
        read_gz_fasta(path, visit);
    } else {
        read_plain_fasta(path, visit);
    }
}

std::vector<FastaRecord> read_fasta(const std::string& path) {
    std::vector<FastaRecord> records;
    stream_fasta(path, [&](FastaRecord&& record) {
        records.push_back(std::move(record));
        return true;
    });
    return records;
}

} // namespace seqwin::utils
