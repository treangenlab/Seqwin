#pragma once

#include <charconv>
#include <ios>
#include <limits>
#include <locale>
#include <ostream>
#include <sstream>
#include <string>
#include <type_traits>

namespace seqwin {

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

namespace utils {

void append_grouped_integer(
    std::ostream& message,
    std::string digits
);

void emit_python_log(
    LogLevel level,
    const std::string& message
);

template <typename T>
void append_log_arg(
    std::ostream& message,
    const T& arg
) {
    if constexpr (
        std::is_integral_v<T> &&
        !std::is_same_v<T, bool> &&
        !std::is_same_v<T, char> &&
        !std::is_same_v<T, signed char> &&
        !std::is_same_v<T, unsigned char>
    ) {
        char digits[std::numeric_limits<T>::digits10 + 2];
        const auto result = std::to_chars(digits, digits + sizeof(digits), arg);
        append_grouped_integer(message, std::string(digits, result.ptr));
    } else {
        message << arg;
    }
}

} // namespace utils

/**
 * @brief Concatenate arguments and log them through Python's logging module.
 *
 * @tparam Args Message argument types.
 * @param level Logging level.
 * @param args Message arguments. Integer quantities are grouped with commas.
 */
template <typename... Args>
void log_python(
    LogLevel level,
    const Args&... args
) {
    std::ostringstream message;
    message.imbue(std::locale::classic());
    message << std::boolalpha;
    (utils::append_log_arg(message, args), ...);
    utils::emit_python_log(level, message.str());
}

/**
 * @brief Log a message at the INFO level.
 *
 * @tparam Args Message argument types.
 * @param args Message arguments.
 */
template <typename... Args>
void log_python(const Args&... args) {
    log_python(LogLevel::INFO, args...);
}

} // namespace seqwin
