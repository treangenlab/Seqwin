#include "seqwin/query_internals.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <ios>
#include <limits>
#include <locale>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>

#include "seqwin/array.hpp"
#include "utils/errors.hpp"
#include "utils/fasta_reader.hpp"
#include "utils/logging.hpp"
#include "utils/radix_sort.hpp"
#include "utils/thread_pool.hpp"

namespace seqwin::internal {
namespace {

constexpr std::size_t fasta_width = 80;

/**
 * @brief A contiguous range of target k-mers within one node.
 */
struct KmerRange {
    std::size_t node_idx;
    const Kmer* begin;
    const Kmer* end;
};

/**
 * @brief A k-mer occurrence in a subgraph.
 */
struct SubgraphKmer {
    std::size_t node_idx;
    std::uint32_t record_idx;
    std::uint32_t pos;
};

/**
 * @brief A consecutive k-mer run in the sorted `SubgraphKmer` array.
 *
 * K-mers are consecutive when their positions in the same FASTA
 * record differ by at most the configured maximum gap.
 */
struct KmerRun {
    std::size_t assembly_idx;
    const SubgraphKmer* begin;
    std::size_t n_repeats;
};

/**
 * @brief Target assembly counts and k-mer runs for a canonical k-mer order.
 *
 * A k-mer order and its reverse share the same canonical order,
 * and their counts are combined when scoring canonical orders.
 *
 * Counts and the first encountered run are stored separately for each orientation,
 * so that the representative can be selected from the majority orientation.
 */
struct OrderCount {
    /** Number of target assemblies supporting the forward order. */
    std::size_t forward_count = 0;
    /** Number of target assemblies supporting the reverse order. */
    std::size_t reverse_count = 0;
    /** First k-mer run in the forward orientation. */
    KmerRun first_forward{};
    /** First k-mer run in the reverse orientation. */
    KmerRun first_reverse{};

    /** Number of target assemblies supporting the canonical order. */
    std::size_t count() const noexcept {
        return forward_count + reverse_count;
    }
};

struct OrderHash {
    std::uint64_t operator()(const std::vector<std::size_t>& values) const noexcept {
        std::uint64_t hash = UINT64_C(0xcbf29ce484222325);
        for (const auto value : values) {
            hash ^= ankerl::unordered_dense::hash<std::size_t>{}(value);
            hash *= UINT64_C(0x100000001b3);
        }
        return hash;
    }
};

using OrderMap = ankerl::unordered_dense::map<
    std::vector<std::size_t>,
    OrderCount,
    OrderHash
>;

void write_csv_field(std::ostream& out, std::string_view value) {
    if (value.find_first_of(",\"\r\n") == std::string_view::npos) {
        out << value;
        return;
    }
    out << '"';
    for (const char c : value) {
        if (c == '"') {
            out << '"';
        }
        out << c;
    }
    out << '"';
}

/**
 * @brief Extract a signature from one subgraph.
 *
 * Select the longest consecutive k-mer run from each target assembly.
 * Choose the canonical k-mer order that maximizes the product of run size
 * and the number of supporting target assemblies.
 *
 * Return `std::nullopt` if no valid signature is found.
 */
std::optional<Signature> extract_worker(
    std::size_t subgraph_idx,
    const Subgraph& subgraph,
    ArrayView<Kmer> kmers,
    ArrayView<std::size_t> offsets,
    ArrayView<std::uint32_t> record_offsets,
    const std::vector<IndexRange<std::uint32_t>>& target_ranges,
    std::size_t kmerlen,
    std::size_t windowsize,
    std::size_t min_len,
    double consec_kmer_mul
) {
    // Collect and position-sort all target k-mers included in the subgraph
    std::vector<KmerRange> ranges;
    ranges.reserve(subgraph.size());
    std::size_t n_kmers = 0;
    for (const auto node_idx : subgraph) {
        if (node_idx >= offsets.size() - 1) {
            throw std::invalid_argument("subgraph node index is out of bounds");
        }
        const auto start = offsets[node_idx];
        const auto stop = offsets[node_idx + 1];
        if (start >= stop || stop > kmers.size()) {
            throw std::invalid_argument("Node k-mer range is invalid");
        }
        const auto* begin = kmers.data() + start;
        const auto* end = kmers.data() + stop;
        if (
            begin->record_idx < record_offsets.front() ||
            (end - 1)->record_idx >= record_offsets.back()
        ) {
            throw std::invalid_argument("k-mer record_idx is outside record_offsets");
        }

        // Find intersections with target_ranges using binary search
        for (const auto& [record_start, record_stop] : target_ranges) {
            if (record_start > (end - 1)->record_idx) {
                break;
            }
            if (record_stop <= begin->record_idx) {
                continue;
            }
            const auto* range_begin = std::ranges::lower_bound(
                begin, end, record_start, {}, &Kmer::record_idx
            );
            const auto* range_end = std::ranges::lower_bound(
                range_begin, end, record_stop, {}, &Kmer::record_idx
            );
            if (range_begin != range_end) {
                ranges.push_back({node_idx, range_begin, range_end});
                n_kmers += range_end - range_begin;
            }
            begin = range_end;
            if (begin == end) {
                break;
            }
        }
    }
    if (n_kmers == 0) {
        return std::nullopt;
    }
    // Target k-mers of the current subgraph
    Array<SubgraphKmer> sg_kmers(n_kmers);
    std::size_t kmer_i = 0;
    for (const auto& range : ranges) {
        for (const auto* kmer = range.begin; kmer != range.end; ++kmer) {
            sg_kmers[kmer_i++] = {range.node_idx, kmer->record_idx, kmer->pos};
        }
    }
    std::vector<KmerRange>().swap(ranges);
    utils::lsd_radix_sort<11>(sg_kmers, [](const SubgraphKmer& kmer) noexcept {
        return (std::uint64_t{kmer.record_idx} << 32) | kmer.pos;
    });
    if (sg_kmers.back().record_idx >= record_offsets.back()) {
        throw std::invalid_argument("k-mer record_idx is outside record_offsets");
    }

    // Count the canonical order of the longest k-mer run in each target assembly
    OrderMap order_counts;
    // Reusable storage for the canonical k-mer order of each assembly
    OrderMap::key_type order;
    const double max_gap = consec_kmer_mul * windowsize;
    // Locate the assembly containing the first occurrence, skipping empty assemblies
    std::size_t assembly_idx = std::ranges::upper_bound(
        record_offsets, sg_kmers.front().record_idx
    ) - record_offsets.begin() - 1;
    const auto* sg_kmers_end = sg_kmers.data() + sg_kmers.size();
    for (const auto* begin = sg_kmers.data(); begin < sg_kmers_end;) {
        while (
            assembly_idx + 1 < record_offsets.size() &&
            begin->record_idx >= record_offsets[assembly_idx + 1]
        ) {
            ++assembly_idx;
        }

        // Keep the first longest run and count all runs in this assembly
        const std::size_t record_stop = record_offsets[assembly_idx + 1];
        const auto* best_begin = begin;
        const auto* best_end = begin;
        std::size_t n_repeats = 0;
        while (
            begin < sg_kmers_end &&
            begin->record_idx < record_stop
        ) {
            const auto* end = begin + 1;
            while (
                end < sg_kmers_end &&
                end->record_idx == begin->record_idx &&
                end->pos - (end - 1)->pos <= max_gap
            ) {
                ++end;
            }
            ++n_repeats;

            if (end - begin > best_end - best_begin) {
                best_begin = begin;
                best_end = end;
            }
            begin = end;
        }

        // Add the canonical order of the longest run to order_counts
        order.clear();
        order.reserve(best_end - best_begin);
        for (const auto* kmer = best_begin; kmer != best_end; ++kmer) {
            order.push_back(kmer->node_idx);
        }
        const bool is_forward = std::lexicographical_compare(
            order.begin(), order.end(), order.rbegin(), order.rend()
        );
        if (!is_forward) {
            std::ranges::reverse(order);
        }
        // try_emplace moves the buffer only for a new key
        auto& cnt = order_counts.try_emplace(std::move(order)).first->second;
        // Update canonical-order counts and retain the first run of each orientation
        auto& orientation_count = is_forward ? cnt.forward_count : cnt.reverse_count;
        if (orientation_count == 0) {
            (is_forward ? cnt.first_forward : cnt.first_reverse) =
                {assembly_idx, best_begin, n_repeats};
        }
        ++orientation_count;
    }

    // Choose the highest-scoring canonical order
    // unordered_dense iterates in insertion order when no entries are erased
    // Choose the first encountered order (smaller assembly index) when scores are the same
    auto best_it = order_counts.begin();
    auto best_score = best_it->first.size() * best_it->second.count();
    for (auto it = best_it + 1; it != order_counts.end(); ++it) {
        const auto score = it->first.size() * it->second.count();
        if (score > best_score) {
            best_it = it;
            best_score = score;
        }
    }
    const auto& rep_order = best_it->first;
    const auto& rep_cnt = best_it->second;
    // Reject representatives with only one k-mer
    if (rep_order.size() == 1) {
        return std::nullopt;
    }
    // Reject representatives with duplicate k-mers
    ankerl::unordered_dense::set<std::size_t> unique_kmers;
    unique_kmers.reserve(rep_order.size());
    for (const auto kmer : rep_order) {
        if (!unique_kmers.insert(kmer).second) {
            return std::nullopt;
        }
    }

    // Recover the location from the first run in the majority orientation
    const auto& run = rep_cnt.reverse_count > rep_cnt.forward_count
        ? rep_cnt.first_reverse
        : rep_cnt.first_forward; // Prefer forward on ties
    const std::size_t start = run.begin->pos;
    const std::size_t stop = run.begin[rep_order.size() - 1].pos + kmerlen;
    if (stop - start < min_len) {
        return std::nullopt;
    }

    return Signature{
        .subgraph_idx = subgraph_idx,
        .n_tar = rep_cnt.count(),
        .assembly_idx = run.assembly_idx,
        .record_idx = run.begin->record_idx - record_offsets[run.assembly_idx],
        .start = start,
        .stop = stop,
        .n_kmers = rep_order.size(),
        .n_repeats = run.n_repeats
    };
}

/**
 * @brief Fetch signature sequences and write FASTA and CSV.
 */
void fetch_signature_sequences(
    const std::vector<Signature>& signatures,
    const std::vector<std::string>& assembly_paths,
    const std::string& fasta_path,
    const std::string& csv_path,
    std::size_t total_tar,
    utils::ThreadPool& pool
) {
    struct RequestGroup {
        std::size_t assembly_idx;
        std::vector<std::size_t> signature_indices;
    };

    // Group requests by assembly so that each FASTA file is read only once
    std::vector<RequestGroup> groups;
    groups.reserve(std::min(assembly_paths.size(), signatures.size()));
    ankerl::unordered_dense::map<std::size_t, std::size_t> group_indices;
    group_indices.reserve(std::min(assembly_paths.size(), signatures.size()));

    for (std::size_t i = 0; i < signatures.size(); ++i) {
        const auto assembly_idx = signatures[i].assembly_idx;
        if (assembly_idx >= assembly_paths.size()) {
            throw std::runtime_error("signature assembly index is outside assembly paths");
        }
        auto [it, inserted] = group_indices.try_emplace(assembly_idx, groups.size());
        if (inserted) {
            groups.push_back({assembly_idx, {}});
        }
        groups[it->second].signature_indices.push_back(i);
    }

    // Read different assemblies in parallel and slice each requested sequence interval
    logger::info(
        "- Fetching signature sequences ({:L} assemblies to be loaded)...", groups.size()
    );
    Array<utils::FastaRecord> fasta_records(signatures.size());
    pool.parallel_for(groups.size(), [&](std::size_t group_idx) {
        auto& group = groups[group_idx];
        auto next = group.signature_indices.begin();
        const auto end = group.signature_indices.end();
        std::sort(next, end, [&](std::size_t left, std::size_t right) {
            return signatures[left].record_idx < signatures[right].record_idx;
        });

        std::size_t record_idx = 0;
        utils::stream_fasta(assembly_paths[group.assembly_idx], [&](
            const utils::FastaRecord& record
        ) {
            while (next != end && signatures[*next].record_idx == record_idx) {
                const auto signature_idx = *next;
                const auto& sig = signatures[signature_idx];
                if (sig.start > sig.stop || sig.stop > record.sequence.size()) {
                    throw std::runtime_error("signature sequence bounds are outside assembly FASTA");
                }
                auto& out = fasta_records[signature_idx];
                out.id = std::to_string(sig.assembly_idx) + "-" + record.id + "-" +
                         std::to_string(sig.start) + ":" + std::to_string(sig.stop);
                out.sequence = record.sequence.substr(sig.start, sig.stop - sig.start);
                std::ranges::transform(
                    out.sequence,
                    out.sequence.begin(),
                    [](unsigned char base) {
                        return static_cast<char>(std::toupper(base));
                    }
                );
                ++next;
            }
            ++record_idx;
            return next != end;
        });
        if (next != end) {
            throw std::runtime_error("signature record index is outside assembly FASTA");
        }
    });

    std::ofstream fasta;
    std::ofstream csv;
    const double total_tar_inv = 1.0 / total_tar;
    fasta.exceptions(std::ios::failbit | std::ios::badbit);
    csv.exceptions(std::ios::failbit | std::ios::badbit);

    const auto output = [](
        const std::string& path,
        const char* message,
        auto&& operation
    ) {
        errno = 0;
        try {
            operation();
        } catch (const std::ios_base::failure& error) {
            const int error_number = errno;
            const auto& code = error.code();
            if (
                code &&
                (code.category() == std::generic_category() ||
                 code.category() == std::system_category())
            ) {
                throw std::filesystem::filesystem_error(message, path, code);
            }
            errors::throw_file_error(message, path, error_number);
        }
    };
    output(fasta_path, "Unable to open signature FASTA", [&] {
        fasta.open(fasta_path, std::ios::binary);
    });
    output(csv_path, "Unable to open signature CSV", [&] {
        csv.open(csv_path, std::ios::binary);
    });
    output(csv_path, "Unable to write signature CSV", [&] {
        csv.imbue(std::locale::classic());
        csv << std::setprecision(std::numeric_limits<double>::max_digits10);
        for (std::size_t i = 0; i < METADATA_NAMES.size(); ++i) {
            if (i > 0) {
                csv << ',';
            }
            write_csv_field(csv, METADATA_NAMES[i]);
        }
        csv << '\n';
    });
    for (std::size_t i = 0; i < signatures.size(); ++i) {
        const auto& sig = signatures[i];
        const auto& rec = fasta_records[i];
        output(fasta_path, "Unable to write signature FASTA", [&] {
            fasta << '>' << rec.id << '\n';
            const std::string_view sequence = rec.sequence;
            for (std::size_t pos = 0; pos < sequence.size(); pos += fasta_width) {
                fasta << sequence.substr(pos, fasta_width) << '\n';
            }
        });
        output(csv_path, "Unable to write signature CSV", [&] {
            write_csv_field(csv, rec.id);
            csv << ','
                << sig.stop - sig.start << ','
                << sig.n_tar * total_tar_inv << ','
                << sig.n_kmers << ','
                << sig.n_repeats << '\n';
        });
    }
    output(fasta_path, "Unable to close signature FASTA", [&] { fasta.close(); });
    output(csv_path, "Unable to close signature CSV", [&] { csv.close(); });
    logger::info("- Signature sequences saved as {}", fasta_path);
    logger::info("- Signature metadata saved as {}", csv_path);
}

} // namespace

std::vector<Signature> extract_signatures(
    const std::vector<Subgraph>& subgraphs,
    ArrayView<Kmer> kmers,
    ArrayView<std::size_t> offsets,
    ArrayView<std::uint32_t> record_offsets,
    const std::vector<std::string>& assembly_paths,
    ArrayView<bool> is_targets,
    std::size_t total_tar,
    std::size_t kmerlen,
    std::size_t windowsize,
    std::size_t min_len,
    double consec_kmer_mul,
    const std::optional<std::string>& fasta_path,
    const std::optional<std::string>& csv_path,
    utils::ThreadPool& pool
) {
    if (subgraphs.empty()) {
        return {};
    }

    // Merge adjacent target record intervals before starting the workers
    std::vector<IndexRange<std::uint32_t>> target_ranges;
    for (std::size_t i = 0; i < is_targets.size(); ++i) {
        if (!is_targets[i] || record_offsets[i] == record_offsets[i + 1]) {
            continue;
        }
        if (!target_ranges.empty() && target_ranges.back().stop == record_offsets[i]) {
            target_ranges.back().stop = record_offsets[i + 1];
        } else {
            target_ranges.push_back({record_offsets[i], record_offsets[i + 1]});
        }
    }

    Array<std::optional<Signature>> extracted(subgraphs.size());
    pool.parallel_for(subgraphs.size(), [&](std::size_t subgraph_idx) {
        extracted[subgraph_idx] = extract_worker(
            subgraph_idx,
            subgraphs[subgraph_idx],
            kmers,
            offsets,
            record_offsets,
            target_ranges,
            kmerlen,
            windowsize,
            min_len,
            consec_kmer_mul
        );
    });

    std::vector<Signature> signatures;
    signatures.reserve(subgraphs.size());
    for (auto& signature : extracted) {
        if (signature) {
            signatures.push_back(std::move(*signature));
        }
    }
    if (signatures.empty()) {
        throw std::runtime_error("No valid signatures found in subgraphs");
    }
    logger::info("- Found {:L} valid signatures", signatures.size());

    if (fasta_path && csv_path) {
        fetch_signature_sequences(
            signatures,
            assembly_paths,
            *fasta_path,
            *csv_path,
            total_tar,
            pool
        );
    }
    return signatures;
}

} // namespace seqwin::internal
