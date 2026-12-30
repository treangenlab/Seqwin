#pragma once

#include <cstdint>
#include <filesystem>
#include <span>
#include <stdexcept>
#include <system_error>

#include "seqwin/array.hpp"
#include "utils/npy.hpp"
#include "mio/mio.hpp"

namespace seqwin::utils {

/**
 * @brief Move-only owner of a read-only, memory-mapped NPY array.
 */
template <typename T>
class ArrayMmap {
public:
    explicit ArrayMmap(const std::filesystem::path& path) {
        std::error_code error;
        mapping_.map(path.native(), error);
        if (error) {
            throw std::system_error(error, "Unable to map NPY: " + path.string());
        }

        try {
            const std::span file(mapping_.data(), mapping_.size());
            header_ = npy::parse_header<T>(std::as_bytes(file));
        } catch (const std::invalid_argument& e) {
            throw std::invalid_argument(path.string() + ": " + e.what());
        }
        const auto* payload = mapping_.data() + header_.payload_offset;
        if (reinterpret_cast<std::uintptr_t>(payload) % alignof(T) != 0) {
            throw std::invalid_argument("Misaligned NPY payload: " + path.string());
        }
    }

    ArrayMmap(const ArrayMmap&) = delete;
    ArrayMmap& operator=(const ArrayMmap&) = delete;
    ArrayMmap(ArrayMmap&&) noexcept = default;
    ArrayMmap& operator=(ArrayMmap&&) noexcept = default;

    ArrayView<T> view() const & noexcept {
        if (!mapping_.is_open() || header_.count == 0) {
            return {};
        }
        const auto* payload = mapping_.data() + header_.payload_offset;
        return {reinterpret_cast<const T*>(payload), header_.count};
    }
    ArrayView<T> view() const && = delete;

private:
    mio::mmap_source mapping_;
    npy::Header header_;
};

} // namespace seqwin::utils
