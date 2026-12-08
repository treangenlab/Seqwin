# Vendored unordered_dense

Seqwin vendors [ankerl::unordered_dense](https://github.com/martinus/unordered_dense) at base version `v5.4.0`. See [LICENSE](LICENSE) for the upstream MIT license.

## Local Seqwin changes

- `extract_and_release() &&` moves the owning table's value container out with its allocator and current iteration order intact. It does no per-entry copying or moving for the built-in value containers. It immediately releases the index without clearing individual buckets and leaves the table empty and reusable. The upstream `extract() &&` still clears bucket metadata and retains the allocation. Seqwin uses the new API when materializing edges and low-memory nodes, where the index is no longer needed.
- The built-in owning index allocates replacement storage, releases the old index, then value-initializes the new bucket objects before rebuilding the index from the values. Allocation can throw before any index storage or table metadata changes. A compile-time check requires nonthrowing bucket construction so initialization can safely follow release. Explicit construction starts each bucket object's lifetime and initializes its fields under C++17. Custom index containers still use the upstream temporary-container path, which keeps the original index until the replacement is initialized successfully.

With demand-paged `mmap` allocations, the replacement mapping can be created before its pages become resident. Releasing the old mapping before initializing the new one is expected to reduce transient resident set size (RSS) overlap during growth. Seqwin has not measured that effect for this change.

### Progressive segment consumption

- `segmented_vector::last_segment_start()` returns the first element index of the last occupied segment, or zero if the container is empty.
- `segmented_vector::release_unused_segments()` releases tail segments with no live entries and retains the segment pointer vector's capacity. Callers can consume the last segment, resize to its starting index, and release its storage while keeping the remaining entries in place. This lets Seqwin reclaim raw k-mer storage as it fills the destination k-mer array.
- `segmented_vector::shrink_to_fit()` now calls `release_unused_segments()` before requesting that the pointer vector shrink its capacity, preserving its original behavior. Calling `shrink_to_fit()` after every consumed segment can repeatedly reallocate the pointer vector and copy pointers to the remaining segments.
