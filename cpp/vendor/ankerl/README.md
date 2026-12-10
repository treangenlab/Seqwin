# Vendored unordered_dense

Seqwin vendors [ankerl::unordered_dense](https://github.com/martinus/unordered_dense) at base version `v5.4.0`. See [LICENSE](LICENSE) for the upstream MIT license.

## Local Seqwin changes

- `extract_and_release() &&` moves the owning table's value container out with its allocator and current iteration order intact. It does no per-entry copying or moving for the built-in value containers. It immediately releases the index without clearing individual buckets and leaves the table empty and reusable. The upstream `extract() &&` still clears bucket metadata and retains the allocation. Seqwin uses the new API when materializing worker edges and nodes.
- The built-in owning index allocates replacement storage, releases the old index, then value-initializes the new bucket objects before rebuilding the index from the values. Allocation can throw before any index storage or table metadata changes. A compile-time check requires nonthrowing bucket construction so initialization can safely follow release. Explicit construction starts each bucket object's lifetime and initializes its fields under C++17. Custom index containers still use the upstream temporary-container path, which keeps the original index until the replacement is initialized successfully.

With demand-paged `mmap` allocations, the replacement mapping can be created before its pages become resident. Releasing the old mapping before initializing the new one is expected to reduce transient resident set size (RSS) overlap during growth. Seqwin has not measured that effect for this change.

### Dense value replacement

- `replace()` and `replace_unique()` clear bucket metadata only when reusing bucket storage. Fresh bucket storage is already initialized to an empty index.
- `replace_unique()` uses the existing index builder and requires all supplied keys to be unique under the table's key equality relation. Use `replace()` when the input may contain duplicate keys.

### Progressive segment consumption

- `segmented_vector::last_segment()` returns a read-only pointer and live element count for the last occupied segment, even when later segments are reserved. It returns `{nullptr, 0}` when empty. For a nonempty segment, `[data, data + count)` is valid while those elements remain alive at those addresses. Consume the range before resizing away its elements or releasing its storage.
- `segmented_vector::release_unused_segments()` releases tail segments with no live entries and retains the segment pointer vector's capacity. Callers can consume the last segment, resize to its starting index, and release its storage while keeping the remaining entries in place. This lets Seqwin reclaim raw k-mer storage as it fills the destination k-mer array.
- `segmented_vector::shrink_to_fit()` now calls `release_unused_segments()` before requesting that the pointer vector shrink its capacity, preserving its original behavior. Calling `shrink_to_fit()` after every consumed segment can repeatedly reallocate the pointer vector and copy pointers to the remaining segments.
