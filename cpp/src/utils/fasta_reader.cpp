#include "utils/fasta_reader.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstddef>
#include <fstream>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <zlib.h>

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
    const std::function<void(FastaRecord&&)>& visit,
    NextLine&& next_line
) {
    std::string_view line;
    FastaRecord current;
    bool have_current = false;
    std::size_t line_number = 0;
    std::size_t header_line = 0;

    auto finish_record = [&]() {
        if (current.sequence.empty()) {
            throw std::runtime_error(
                "Invalid FASTA: empty sequence for record '" + current.id + "' in " +
                path + " at line " + std::to_string(header_line)
            );
        }
        visit(std::move(current));
    };

    while (next_line(line)) {
        ++line_number;
        if (!line.empty() && line.back() == '\r') {
            line.remove_suffix(1);
        }

        if (line.empty()) {
            continue;
        }
        if (line.find('\0') != std::string_view::npos) {
            const std::string record = have_current && line[0] != '>'
                ? " in sequence for record '" + current.id + "'"
                : "";
            throw std::runtime_error(
                "Invalid FASTA: embedded null byte" + record + " in " + path +
                " at line " + std::to_string(line_number)
            );
        }
        if (is_ascii_whitespace_only(line)) {
            continue;
        }
        if (line[0] == '>') {
            if (have_current) {
                finish_record();
            }
            current.id = extract_id(line.substr(1));
            if (current.id.empty()) {
                throw std::runtime_error(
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
            throw std::runtime_error(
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
    const std::function<void(FastaRecord&&)>& visit
) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("Unable to open FASTA: " + path);
    }

    std::string line_storage;
    read_fasta_core(path, visit, [&](std::string_view& line) -> bool {
        if (!std::getline(in, line_storage)) {
            if (in.bad() || !in.eof()) {
                throw std::runtime_error("FASTA read error: " + path);
            }
            return false;
        }
        line = line_storage;
        return true;
    });
}

void read_gz_fasta(
    const std::string& path,
    const std::function<void(FastaRecord&&)>& visit
) {
    gzFile raw_gz = gzopen(path.c_str(), "rbG");
    if (raw_gz == nullptr) {
        throw std::runtime_error("Unable to open gzip FASTA: " + path);
    }

    struct GzCloser {
        void operator()(gzFile_s* f) const noexcept {
            if (f != nullptr) {
                gzclose(reinterpret_cast<gzFile>(f));
            }
        }
    };

    std::unique_ptr<gzFile_s, GzCloser> gz(reinterpret_cast<gzFile_s*>(raw_gz));
    if (gzbuffer(reinterpret_cast<gzFile>(gz.get()), gz_internal_buf_size) != 0) {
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

        const int bytes = gzread(
            reinterpret_cast<gzFile>(gz.get()),
            buf.data(),
            static_cast<unsigned int>(buf.size())
        );
        int errnum = Z_OK;
        const char* err = gzerror(reinterpret_cast<gzFile>(gz.get()), &errnum);
        if (bytes < 0 || errnum != Z_OK) {
            throw std::runtime_error(
                "gzip read error for " + path + " (zlib " + std::to_string(errnum) + "): " +
                (err && *err ? err : "unknown")
            );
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
                std::size_t line_stop = nl;
                if (line_stop > line_start && carry[line_stop - 1] == '\r') {
                    --line_stop;
                }
                line = std::string_view(carry.data() + line_start, line_stop - line_start);
                line_start = nl + 1;
                search_start = line_start;
                return true;
            }

            search_start = carry.size();

            if (at_eof) {
                if (line_start < carry.size()) {
                    std::size_t line_stop = carry.size();
                    if (line_stop > line_start && carry[line_stop - 1] == '\r') {
                        --line_stop;
                    }
                    line = std::string_view(
                        carry.data() + line_start,
                        line_stop - line_start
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
    const int status = gzclose(reinterpret_cast<gzFile>(gz.release()));
    if (status != Z_OK) {
        throw std::runtime_error(
            "gzip close error for " + path + " (zlib " + std::to_string(status) + "): " +
            zError(status)
        );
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
    const std::function<void(FastaRecord&&)>& visit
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
    });
    return records;
}

} // namespace seqwin::utils
