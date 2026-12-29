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

namespace seqwin::logger {
namespace {

std::atomic<Level> min_level{Level::INFO};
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

std::string level_name(Level level) {
    switch (level) {
        case Level::DEBUG: return "DEBUG";
        case Level::INFO: return "INFO";
        case Level::WARNING: return "WARNING";
        case Level::ERROR: return "ERROR";
        case Level::CRITICAL: return "CRITICAL";
    }
    return std::format("Level {}", static_cast<int>(level));
}

std::string current_timestamp() {
    const auto now = std::time(nullptr);
    std::tm local;
#ifdef _WIN32
    const bool has_local_time = localtime_s(&local, &now) == 0;
#else
    const bool has_local_time = localtime_r(&now, &local) != nullptr;
#endif
    char timestamp[32];
    if (
        has_local_time &&
        std::strftime(timestamp, sizeof(timestamp), "%Y-%m-%d %H:%M:%S", &local)
    ) {
        return timestamp;
    }
    return "0000-00-00 00:00:00";
}

} // namespace

void configure(
    const std::optional<std::filesystem::path>& file,
    Level level
) {
    std::lock_guard lock(output_mutex);
    std::ofstream stream;
    if (file) {
        errno = 0;
        stream.open(*file, std::ios::app);
        if (!stream) {
            const auto error = errno
                ? std::error_code(errno, std::generic_category())
                : std::make_error_code(std::errc::io_error);
            throw std::filesystem::filesystem_error("Could not open log file", *file, error);
        }
    }
    log_file.swap(stream);
    min_level.store(level, std::memory_order_relaxed);
}

bool enabled(Level level) noexcept {
    return level >= min_level.load(std::memory_order_relaxed);
}

void write(
    Level level,
    std::string_view message
) {
    if (!enabled(level)) {
        return;
    }

    std::lock_guard lock(output_mutex);
    if (!enabled(level)) {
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

namespace detail {

void vlog(
    Level level,
    std::string_view format,
    std::format_args args
) {
    if (!enabled(level)) {
        return;
    }
    write(level, std::vformat(comma_locale(), format, args));
}

} // namespace detail
} // namespace seqwin::logger
