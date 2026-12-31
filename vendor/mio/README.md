# Vendored mio

Seqwin vendors the single header `single_include/mio/mio.hpp` from
[mio](https://github.com/vimpunk/mio) at revision
`8b6b7d878c89e81614d05edca7936de41ccdd2da`.
See [LICENSE](LICENSE) for the upstream MIT license.

## Local Seqwin changes

- Close the file handle opened by the path overload of `map()` if mapping fails.
  Otherwise the handle is never transferred to the mapping and leaks on failure.
