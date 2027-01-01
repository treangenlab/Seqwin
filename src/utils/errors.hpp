#pragma once

#include <filesystem>
#include <system_error>

namespace seqwin::errors {

/**
 * @brief Report a file operation failure with its path and captured errno.
 *
 * Use the generic I/O error when the operation did not provide an errno value.
 */
[[noreturn]] inline void throw_file_error(
    const char* message,
    const std::filesystem::path& path,
    int error_number
) {
    const auto error = error_number
        ? std::error_code(error_number, std::generic_category())
        : std::make_error_code(std::errc::io_error);

    throw std::filesystem::filesystem_error(message, path, error);
}

} // namespace seqwin::errors
