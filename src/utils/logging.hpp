#pragma once

#include <filesystem>
#include <format>
#include <optional>
#include <string_view>
#include <utility>

namespace seqwin::logger {

/**
 * @brief Logging levels matching Python's logging module.
 */
enum class Level {
    DEBUG = 10,
    INFO = 20,
    WARNING = 30,
    ERROR = 40,
    CRITICAL = 50
};

/**
 * @brief Configure console logging and optional append-mode file logging.
 *
 * @param file Path to the log file, or `std::nullopt` for console-only logging.
 * @param level Minimum logging level.
 * @throws std::filesystem::filesystem_error If the log file cannot be opened.
 */
void configure(
    const std::optional<std::filesystem::path>& file = std::nullopt,
    Level level = Level::INFO
);

/**
 * @brief Check whether the logging level meets the current threshold.
 *
 * @param level Level to test.
 * @return `true` if `level` is at or above the threshold at the time of the check.
 */
bool enabled(Level level) noexcept;

/**
 * @brief Write a literal message if its level meets the current threshold.
 *
 * Prefixes the message with the local timestamp and level name, and appends a newline.
 *
 * @param level Level of the message.
 * @param message Text to log as supplied.
 */
void write(
    Level level,
    std::string_view message
);

namespace detail {

/**
 * @brief Format and log a message using type-erased arguments.
 */
void vlog(
    Level level,
    std::string_view format,
    std::format_args args
);

} // namespace detail

/**
 * @brief Log a message with a compile-time-checked format string.
 *
 * Use `{:L}` to group integer digits with commas.
 *
 * @param level Level of the message.
 * @param format Format string checked against the types of `args`.
 * @param args Values to format.
 * @throws std::format_error If formatting fails.
 */
template <typename... Args>
void log(
    Level level,
    std::format_string<Args...> format,
    Args&&... args
) {
    if (enabled(level)) {
        detail::vlog(level, format.get(), std::make_format_args(args...));
    }
}

/**
 * @brief Log a formatted message at the DEBUG level.
 */
template <typename... Args>
void debug(std::format_string<Args...> format, Args&&... args) {
    log(Level::DEBUG, format, std::forward<Args>(args)...);
}

/**
 * @brief Log a formatted message at the INFO level.
 */
template <typename... Args>
void info(std::format_string<Args...> format, Args&&... args) {
    log(Level::INFO, format, std::forward<Args>(args)...);
}

/**
 * @brief Log a formatted message at the WARNING level.
 */
template <typename... Args>
void warning(std::format_string<Args...> format, Args&&... args) {
    log(Level::WARNING, format, std::forward<Args>(args)...);
}

/**
 * @brief Log a formatted message at the ERROR level.
 */
template <typename... Args>
void error(std::format_string<Args...> format, Args&&... args) {
    log(Level::ERROR, format, std::forward<Args>(args)...);
}

/**
 * @brief Log a formatted message at the CRITICAL level.
 */
template <typename... Args>
void critical(std::format_string<Args...> format, Args&&... args) {
    log(Level::CRITICAL, format, std::forward<Args>(args)...);
}

} // namespace seqwin::logger
