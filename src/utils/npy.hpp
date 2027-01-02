#pragma once

#include <algorithm>
#include <bit>
#include <cerrno>
#include <charconv>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>

#include "utils/errors.hpp"

namespace seqwin::npy {
namespace detail {

static_assert(CHAR_BIT == 8);
static_assert(std::endian::native == std::endian::little, "NPY requires little-endian storage");

inline constexpr std::string_view v1_magic{"\x93NUMPY\x01\x00", 8};
inline constexpr std::size_t preamble_size = v1_magic.size() + 2;
inline constexpr std::size_t alignment = 64;
inline constexpr std::string_view descr_prefix = "{'descr': ";
inline constexpr std::string_view shape_prefix = ", 'fortran_order': False, 'shape': (";
inline constexpr std::string_view shape_suffix = ",), }";

} // namespace detail

/**
 * @brief Metadata of a validated NPY array.
 */
struct Header {
    /** Element count from the one-dimensional shape. */
    std::size_t count;
    /** Byte offset from the start of the file to the payload. */
    std::size_t payload_offset;
};

/**
 * @brief NPY dtype descriptor for the native representation of `T`.
 * Specializations must provide a `descr` literal that matches the element's byte layout.
 *
 * @tparam T Element type represented by the descriptor.
 */
template <typename T>
struct Dtype {
    static_assert(
        std::is_integral_v<T> && std::is_unsigned_v<T> &&
        (sizeof(T) == 4 || sizeof(T) == 8) &&
        std::numeric_limits<T>::digits == sizeof(T) * CHAR_BIT,
        "Unsupported NPY element type"
    );

    /** Python literal for the `descr` field, including quotes for scalar dtypes. */
    static constexpr std::string_view descr = sizeof(T) == 4 ? "'<u4'" : "'<u8'";
};

/**
 * @brief Validate a complete canonical NPY 1.0 file in memory and return its metadata.
 *
 * @tparam T Trivially copyable element type with a supported `Dtype<T>`.
 * @param file Bytes of the complete NPY file, including its payload.
 * @return Element count and byte offset of the payload.
 * @throws std::invalid_argument If the file format, dtype, or size is invalid.
 */
template <typename T>
Header parse_header(std::span<const std::byte> file) {
    static_assert(std::is_trivially_copyable_v<T>, "NPY elements must be trivially copyable");

    const auto magic_size = detail::v1_magic.size();
    if (
        file.size() < detail::preamble_size ||
        std::string_view(reinterpret_cast<const char*>(file.data()), magic_size) !=
            detail::v1_magic
    ) {
        throw std::invalid_argument("Invalid NPY preamble or unsupported version");
    }

    const auto header_length = std::to_integer<std::size_t>(file[magic_size]) |
        (std::to_integer<std::size_t>(file[magic_size + 1]) << 8);
    if (header_length > file.size() - detail::preamble_size) {
        throw std::invalid_argument("Invalid NPY header length");
    }
    const auto payload_offset = detail::preamble_size + header_length;
    if (payload_offset % detail::alignment != 0) {
        throw std::invalid_argument("Invalid NPY payload alignment");
    }

    std::string_view header(
        reinterpret_cast<const char*>(file.data() + detail::preamble_size),
        header_length
    );
    const auto consume = [&](std::string_view prefix) {
        if (!header.starts_with(prefix)) {
            return false;
        }
        header.remove_prefix(prefix.size());
        return true;
    };
    if (
        !consume(detail::descr_prefix) ||
        !consume(Dtype<T>::descr) ||
        !consume(detail::shape_prefix)
    ) {
        throw std::invalid_argument("Invalid NPY header, dtype, or storage order");
    }

    std::size_t count = 0;
    const auto [count_end, error] = std::from_chars(
        header.data(), header.data() + header.size(),
        count
    );
    if (
        error != std::errc{} ||
        (header.front() == '0' && count_end != header.data() + 1)
    ) {
        throw std::invalid_argument("Invalid NPY element count");
    }
    header.remove_prefix(count_end - header.data());
    if (
        !consume(detail::shape_suffix) ||
        header.empty() ||
        header.size() > detail::alignment ||
        header.back() != '\n' ||
        header.substr(0, header.size() - 1).find_first_not_of(' ') != std::string_view::npos
    ) {
        throw std::invalid_argument("Invalid NPY shape or header padding");
    }

    const auto max_payload_size = std::numeric_limits<std::size_t>::max() - payload_offset;
    if (
        count > max_payload_size / sizeof(T) ||
        payload_offset + count * sizeof(T) != file.size()
    ) {
        throw std::invalid_argument("NPY payload size does not match the array shape");
    }
    return {count, payload_offset};
}

/**
 * @brief Write a contiguous array as a canonical NPY 1.0 file.
 *
 * @tparam T Trivially copyable element type with a supported `Dtype<T>`.
 * @param path Destination file path.
 * @param values Elements to serialize in span order.
 * @throws std::length_error If the header exceeds the NPY 1.0 size limit.
 * @throws std::filesystem::filesystem_error If the file cannot be opened, written, or closed.
 */
template <typename T>
void write(
    const std::filesystem::path& path,
    std::span<const T> values
) {
    static_assert(std::is_trivially_copyable_v<T>, "NPY elements must be trivially copyable");

    std::string header = std::format(
        "{}{}{}{}{}",
        detail::descr_prefix,
        Dtype<T>::descr,
        detail::shape_prefix,
        values.size(),
        detail::shape_suffix
    );
    const auto unpadded_size = detail::preamble_size + header.size() + 1;
    const auto alignment = detail::alignment;
    header.append((alignment - unpadded_size % alignment) % alignment, ' ');
    header.push_back('\n');
    if (header.size() > std::numeric_limits<std::uint16_t>::max()) {
        throw std::length_error("NPY header exceeds the version 1.0 size limit");
    }

    const char header_length[] = {
        static_cast<char>(header.size() & 0xff),
        static_cast<char>(header.size() >> 8)
    };
    std::ofstream out;
    errno = 0;
    out.open(path, std::ios::binary);
    if (!out) {
        const int error_number = errno;
        errors::throw_file_error("Unable to open NPY for writing", path, error_number);
    }
    const auto write_chunk = [&](const char* data, std::streamsize size) {
        errno = 0;
        if (!out.write(data, size)) {
            const int error_number = errno;
            errors::throw_file_error("Unable to write NPY", path, error_number);
        }
    };
    write_chunk(detail::v1_magic.data(), detail::v1_magic.size());
    write_chunk(header_length, sizeof(header_length));
    write_chunk(header.data(), header.size());

    // Keep each stream write bounded
    constexpr auto max_chunk_size = std::min<std::uintmax_t>(
        1UL << 30, std::numeric_limits<std::streamsize>::max()
    );
    auto payload = std::as_bytes(values);
    while (!payload.empty()) {
        const auto chunk_size = std::min<std::uintmax_t>(payload.size(), max_chunk_size);
        write_chunk(
            reinterpret_cast<const char*>(payload.data()),
            static_cast<std::streamsize>(chunk_size)
        );
        payload = payload.subspan(static_cast<std::size_t>(chunk_size));
    }
    errno = 0;
    out.close();
    if (!out) {
        const int error_number = errno;
        errors::throw_file_error("Unable to close NPY", path, error_number);
    }
}

} // namespace seqwin::npy
