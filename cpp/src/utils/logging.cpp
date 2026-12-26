#include "utils/logging.hpp"

#include <atomic>
#include <cerrno>
#include <ctime>
#include <fstream>
#include <iostream>
#include <locale>
#include <mutex>
#include <string>
#include <system_error>

namespace seqwin::utils {
namespace {

std::atomic<LogLevel> min_level{LogLevel::WARNING};
std::mutex output_mutex;
std::ofstream log_file;

class CommaGrouping : public std::numpunct<char> {
    char do_thousands_sep() const override {
        return ',';
    }

    std::string do_grouping() const override {
        return "\3";
    }
};

const std::locale& comma_locale() {
    static const std::locale locale(std::locale::classic(), new CommaGrouping);
    return locale;
}

std::string level_name(LogLevel level) {
    switch (level) {
        case LogLevel::DEBUG: return "DEBUG";
        case LogLevel::INFO: return "INFO";
        case LogLevel::WARNING: return "WARNING";
        case LogLevel::ERROR: return "ERROR";
        case LogLevel::CRITICAL: return "CRITICAL";
    }
    return std::format("Level {}", static_cast<int>(level));
}

/** Called with output_mutex held to serialize access to std::localtime's storage. */
std::string current_timestamp() {
    const auto now = std::time(nullptr);
    const auto* local = std::localtime(&now);
    char timestamp[32];
    if (local && std::strftime(timestamp, sizeof(timestamp), "%Y-%m-%d %H:%M:%S", local)) {
        return timestamp;
    }
    return "0000-00-00 00:00:00";
}

} // namespace

void config_logger(
    const std::filesystem::path& file,
    LogLevel level
) {
    std::lock_guard lock(output_mutex);
    std::ofstream stream;
    errno = 0;
    stream.open(file, std::ios::app);
    if (!stream) {
        const auto error = errno
            ? std::error_code(errno, std::generic_category())
            : std::make_error_code(std::errc::io_error);
        throw std::filesystem::filesystem_error("Could not open log file", file, error);
    }
    log_file.swap(stream);
    min_level.store(level, std::memory_order_relaxed);
}

bool log_enabled(LogLevel level) noexcept {
    return level >= min_level.load(std::memory_order_relaxed);
}

void log(
    LogLevel level,
    std::string_view message
) {
    if (!log_enabled(level)) {
        return;
    }

    std::lock_guard lock(output_mutex);
    if (!log_enabled(level)) {
        return;
    }
    const auto line = std::format(
        "{} | {:<8} | {}\n",
        current_timestamp(),
        level_name(level),
        message
    );
    std::cout << line << std::flush;
    if (log_file.is_open()) {
        log_file << line << std::flush;
    }
}

void log(std::string_view message) {
    log(LogLevel::INFO, message);
}

void vlogf(
    LogLevel level,
    std::string_view format,
    std::format_args args
) {
    if (!log_enabled(level)) {
        return;
    }
    log(level, std::vformat(comma_locale(), format, args));
}

} // namespace seqwin::utils
