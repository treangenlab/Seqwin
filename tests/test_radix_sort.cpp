#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <vector>

#include "seqwin/array.hpp"
#include "utils/radix_sort.hpp"
#include "utils/threading.hpp"

namespace seqwin::test {

using utils::lsd_radix_sort;

TEST_CASE("Radix sort orders unsigned keys across widths and directions", "[radix_sort]") {
    SECTION("Serial byte keys") {
        std::vector<std::uint8_t> keys{128, 1, 255, 0, 127, 1, 254};
        auto expected = keys;
        std::stable_sort(expected.begin(), expected.end());
        lsd_radix_sort(keys, std::identity{});
        CHECK(keys == expected);
    }
    SECTION("Parallel 64-bit keys with a partial top digit") {
        threading::Pool pool(3);
        const std::uint64_t high = std::uint64_t{1} << 63;
        std::vector<std::uint64_t> keys{
            high + 1, 2048, high, 0, std::numeric_limits<std::uint64_t>::max(),
            2047, 1, high + 2048, 2048, high - 1
        };
        auto expected = keys;
        std::stable_sort(expected.begin(), expected.end(), std::greater{});
        lsd_radix_sort<11>(keys, std::identity{}, false, pool);
        CHECK(keys == expected);
    }
}

TEST_CASE("Equal radix keys keep their original order across worker chunks", "[radix_sort]") {
    struct Record {
        std::uint32_t key;
        std::size_t index;
        bool operator==(const Record&) const = default;
    };
    threading::Pool pool(3);
    for (bool ascending : {true, false}) {
        CAPTURE(ascending);
        std::vector<Record> records;
        for (auto key : {7u, 65537u, 2u, 7u, 7u, 2u, 65537u, 2u, 7u, 65537u, 2u}) {
            records.push_back({key, records.size()});
        }
        auto expected = records;
        std::stable_sort(expected.begin(), expected.end(), [ascending](Record a, Record b) {
            return ascending ? a.key < b.key : a.key > b.key;
        });
        lsd_radix_sort(records, &Record::key, ascending, pool);
        CHECK(records == expected);
    }
}

TEST_CASE("Radix sort handles trivial inputs and skips uniform digits", "[radix_sort]") {
    threading::Pool pool(3);
    const auto check = [&](std::vector<std::uint32_t> expected) {
        Array<std::uint32_t> keys(expected.size());
        std::ranges::copy(expected, keys.begin());
        std::stable_sort(expected.begin(), expected.end());
        lsd_radix_sort(keys, std::identity{}, pool);
        CHECK(std::ranges::equal(keys, expected));
    };
    check({});
    check({42});
    check({9, 9, 9, 9});
    // Only the upper 16 bits vary (one pass), then both digits vary (two passes).
    check({0xFFFF0007, 0x00000007, 0x12340007, 0x80000007});
    check({0xFFFFFFFF, 0x00010000, 0, 0x0000FFFF, 0x80000001});
}

} // namespace seqwin::test
