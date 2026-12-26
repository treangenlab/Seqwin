#pragma once

#include <filesystem>
#include <format>
#include <string_view>
#include <utility>

namespace seqwin::utils {

/**
 * @brief Logging levels matching Python's logging module.
 */
enum class LogLevel {
    DEBUG = 10,
    INFO = 20,
    WARNING = 30,
    ERROR = 40,
    CRITICAL = 50
};

/**
 * @brief Configure console and append-mode file logging.
 *
 * @param file Path to the log file.
 * @param level Minimum logging level.
 * @throws std::filesystem::filesystem_error If the log file cannot be opened.
 */
void config_logger(
    const std::filesystem::path& file,
    LogLevel level = LogLevel::INFO
);

/**
 * @brief Check whether the logging level meets the current threshold.
 */
bool log_enabled(LogLevel level) noexcept;

/**
 * @brief Log a plain message at the given level.
 */
void log(
    LogLevel level,
    std::string_view message
);

/**
 * @brief Log a plain message at the INFO level.
 */
void log(std::string_view message);

/**
 * @brief Format and log a message using type-erased arguments.
 */
void vlogf(
    LogLevel level,
    std::string_view format,
    std::format_args args
);

/**
 * @brief Log a message with a compile-time-checked format string.
 *
 * Use `{:L}` to group integer digits with commas.
 */
template <typename... Args>
void logf(
    LogLevel level,
    std::format_string<Args...> format,
    Args&&... args
) {
    if (log_enabled(level)) {
        vlogf(level, format.get(), std::make_format_args(args...));
    }
}

/**
 * @brief Log a formatted message at the INFO level.
 */
template <typename... Args>
void logf(
    std::format_string<Args...> format,
    Args&&... args
) {
    logf(LogLevel::INFO, format, std::forward<Args>(args)...);
}

} // namespace seqwin::utils
