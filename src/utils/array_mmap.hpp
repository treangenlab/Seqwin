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
 * @brief Move-only owner of a read-only NPY file mapping.
 *
 * @tparam T Trivially copyable element type with a supported `npy::Dtype<T>`.
 */
template <typename T>
class ArrayMmap {
public:
    /**
     * @brief Map and validate an NPY file.
     *
     * The file must contain a canonical NPY 1.0 array with the dtype expected
     * for `T`. Its contents must remain unchanged while the mapping is in use.
     *
     * @param path Path to the NPY file.
     * @pre The file remains unchanged while the mapping is in use.
     * @throws std::filesystem::filesystem_error If the file cannot be mapped.
     * @throws std::invalid_argument If the NPY data or payload alignment is invalid.
     */
    explicit ArrayMmap(const std::filesystem::path& path) {
        std::error_code error;
        mapping_.map(path.native(), error);
        if (error) {
            throw std::filesystem::filesystem_error("Unable to map NPY", path, error);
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

    /**
     * @brief Borrow the typed payload directly from the mapping.
     *
     * @return Read-only view of the mapped elements.
     */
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
