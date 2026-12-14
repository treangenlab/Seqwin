# Vendored ntHash

Seqwin vendors [BirolLab/ntHash](https://github.com/BirolLab/ntHash) from `master` at commit [`c26bd4572a19de81e30d55042dbd33c1fd21d4b6`](https://github.com/BirolLab/ntHash/commit/c26bd4572a19de81e30d55042dbd33c1fd21d4b6). See [LICENSE](LICENSE) for the upstream MIT license.

Seqwin compiles only `src/kmer.cpp`. The spaced seed implementation in `src/seed.cpp` is unused.

## Local Seqwin changes

`include/nthash/nthash.hpp` includes the headers for `std::string_view` and `ssize_t` explicitly and uses `std::ptrdiff_t` for `ssize_t` on MSVC.
