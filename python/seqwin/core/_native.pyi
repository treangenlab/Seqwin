"""
Type stubs and documentation for the Python bindings of the Seqwin C++ library.
"""

import logging
from collections.abc import Sequence
from os import PathLike

import numpy as np
from numpy.typing import NDArray

# Columns in the signature metadata CSV.
_METADATA_NAMES: tuple[str, ...]

class AssemblyPaths:
    """A reusable collection of assembly paths for native C++ calls.

    Paths are normalized using `os.fspath()` and stored as C++ strings, avoiding repeated conversions.
    """
    def __init__(self, assembly_paths: Sequence[str | PathLike[str]]) -> None:
        """Normalize and store assembly paths for native C++ calls."""
        ...
    def __len__(self) -> int:
        """Number of assembly paths."""
        ...

class FastaRecord:
    """A FASTA record."""
    @property
    def id(self) -> str:
        """FASTA record ID."""
        ...
    @property
    def sequence(self) -> str:
        """FASTA record sequence."""
        ...

class Nodes:
    """Parallel node arrays."""
    def __len__(self) -> int:
        """Number of graph nodes."""
        ...
    @property
    def kmers(self) -> NDArray[np.void]:
        """K-mer occurrences grouped by node, ordered by record index and position.

        Fields:
            pos (uint32): 0-based start position of the k-mer within its FASTA record.
            record_idx (uint32): 0-based global FASTA record index across all input assemblies.
        """
        ...
    @property
    def offsets(self) -> NDArray[np.uintp]:
        """Cumulative k-mer offsets by node, ending at `len(kmers)`."""
        ...
    @property
    def prevalences(self) -> NDArray[np.uint32]:
        """Number of assemblies containing each node's k-mer."""
        ...
    @property
    def hashes(self) -> NDArray[np.uint64]:
        """Unique k-mer hashes in strictly ascending order."""
        ...

class Graph:
    """A Seqwin minimizer graph.

    Each node represents a unique minimizer hash. Edges connect consecutive minimizers within
    a FASTA record and are weighted by the number of assemblies containing the adjacency.

    Graph arrays are read-only, zero-copy NumPy views that keep the underlying graph storage alive.

    Examples:
    ```python
    >>> from pathlib import Path
    >>> from seqwin.core import Graph
    >>> graph = Graph(
    ...     assembly_paths = ['asm1.fasta', 'asm2.fasta'],
    ...     kmerlen = 21,
    ...     windowsize = 200
    ... )
    >>> graph_dir = Path('graph')
    >>> graph_dir.mkdir(exist_ok=True)
    >>> graph.save(graph_dir)
    >>> loaded = Graph.load(graph_dir)
    >>> len(loaded.nodes) == len(graph.nodes)
    True
    ```
    """
    def __init__(
        self,
        assembly_paths: Sequence[str | PathLike[str]],
        kmerlen: int,
        windowsize: int,
        n_cpu: int = 4,
        low_memory: bool = False,
    ) -> None:
        """Build a minimizer graph from assembly FASTA files.

        Low-memory mode recomputes minimizers in a second pass to reduce peak memory usage.
        Input files must remain unchanged between passes.

        Args:
            assembly_paths: Paths to plain or gzipped FASTA files, in assembly order.
            kmerlen: K-mer length, between 5 and 65535 inclusive.
            windowsize: Window size for minimizer sketch, greater than zero.
            n_cpu: Maximum number of workers to use.
            low_memory: Enable low-memory construction.

        Raises:
            ValueError: If sketch parameters are invalid or an input file contains malformed FASTA or gzip data.
            OverflowError: If construction exceeds a supported numerical limit.
            RuntimeError: If decompression fails unexpectedly or low-memory recomputation finds inconsistent input.
            OSError: If a FASTA file operation fails.
        """
        ...
    @property
    def nodes(self) -> Nodes:
        """Read-only NumPy views of the parallel node arrays.

        For node `i`, `kmers[offsets[i]:offsets[i + 1]]` contains its k-mer occurrences,
        `prevalences[i]` is its assembly prevalence, and `hashes[i]` is its hash.
        """
        ...
    @property
    def edges(self) -> NDArray[np.void]:
        """Edges sorted by descending weight, then ascending endpoint indices.

        Endpoints are stored in canonical order (`first <= second`).

        Fields:
            first (uintp): First endpoint node index.
            second (uintp): Second endpoint node index.
            weight (uintp): Number of assemblies where the endpoints are adjacent.
        """
        ...
    @property
    def record_offsets(self) -> NDArray[np.uint32]:
        """Cumulative FASTA record offsets by assembly, ending at the total record count."""
        ...
    @property
    def assembly_nodes(self) -> NDArray[np.uintp]:
        """Unique node indices grouped by assembly.

        For assembly `i`, `assembly_nodes[node_offsets[i]:node_offsets[i + 1]]`
        contains its node indices in ascending order.
        """
        ...
    @property
    def node_offsets(self) -> NDArray[np.uintp]:
        """Cumulative node membership offsets by assembly, ending at `len(assembly_nodes)`.
        """
        ...
    @staticmethod
    def load(
        path: str | PathLike[str],
        full: bool = False,
        n_cpu: int = 1,
    ) -> Graph:
        """Load a graph from NPY files using read-only memory mapping.

        The mapped files must remain unchanged while the graph or any of its array views are in use.
        Runs basic validation by default and optionally runs full validation.

        Args:
            path: Directory containing the graph's NPY files.
            full: Enable full validation.
            n_cpu: Maximum number of workers for full validation.

        Returns:
            A memory-mapped graph.

        Raises:
            ValueError: If the NPY data or graph contents are invalid.
            OSError: If an NPY file cannot be mapped.
        """
        ...
    def save(self, path: str | PathLike[str]) -> None:
        """Save a heap-backed graph as NPY files in an existing directory.

        Existing graph files are overwritten.

        Args:
            path: Existing output directory.

        Raises:
            ValueError: If the graph is memory-mapped.
            OSError: If the output directory is unavailable or an NPY file cannot be opened, written, or closed.
        """
        ...
    def validate(self, full: bool = False, n_cpu: int = 1) -> None:
        """Validate graph invariants.

        Basic validation checks array lengths and boundary offsets in constant time.
        Full validation additionally checks array contents and selected cross-array invariants.

        Args:
            full: Enable full validation.
            n_cpu: Maximum number of workers for full validation.

        Raises:
            ValueError: If a checked invariant is violated.
        """
        ...

class QueryResults:
    """Results of querying the minimizer graph for a target group.

    Includes retained nodes and edges, generated subgraphs, extracted signatures,
    assembly group sizes, and query thresholds.

    Retained nodes and edges follow their original order.
    """
    @property
    def nodes(self) -> NDArray[np.void]:
        """Nodes that are endpoints of at least one retained edge.
            - 'idx' (uintp): Node index in the original graph.
            - 'n_tar' (uint32): Target prevalence (number of target assemblies containing this node's k-mer).
            - 'n_neg' (uint32): Non-target prevalence (number of non-target assemblies containing this node's k-mer).
        """
        ...
    @property
    def edges(self) -> NDArray[np.void]:
        """Edges with sufficient weight and target prevalence at either endpoint."""
        ...
    @property
    def subgraphs(self) -> list[list[int]]:
        """Subgraphs represented by node indices of the original graph."""
        ...
    @property
    def signatures(self) -> tuple[Signature, ...]:
        """Valid signatures extracted from the subgraphs, in subgraph order.

        Not every subgraph yields a valid signature.
        `Signature.subgraph_idx` identifies the corresponding subgraph.
        """
        ...
    @property
    def total_tar(self) -> int:
        """Number of target assemblies."""
        ...
    @property
    def total_neg(self) -> int:
        """Number of non-target assemblies."""
        ...
    @property
    def edge_weight_th(self) -> float:
        """Graph edge weight threshold."""
        ...
    @property
    def n_tar_th(self) -> int:
        """Minimum mean target prevalence of a subgraph."""
        ...
    @property
    def n_neg_th(self) -> int:
        """Maximum mean non-target prevalence of a subgraph."""
        ...
    @property
    def min_nodes(self) -> int:
        """Minimum number of nodes for a subgraph."""
        ...
    @property
    def max_nodes(self) -> int | None:
        """Maximum number of nodes for a subgraph."""
        ...

class Signature:
    """A signature is extracted from a subgraph, represented by a
    consecutive k-mer run (a.k.a. the representative) found in target assemblies.

    Each target assembly contributes its longest run of subgraph k-mers.
    Forward and reversed orders count toward the same canonical order.
    The representative maximizes the number of k-mers times the number of supporting target assemblies.
    Its sequence comes from the first k-mer run in the more frequent orientation.
    """
    @property
    def subgraph_idx(self) -> int:
        """Index of the subgraph that produced the signature."""
        ...
    @property
    def n_tar(self) -> int:
        """Number of target assemblies whose longest run matches the representative."""
        ...
    @property
    def assembly_idx(self) -> int:
        """Index of the assembly containing the representative."""
        ...
    @property
    def record_idx(self) -> int:
        """Index of the FASTA record within the assembly."""
        ...
    @property
    def start(self) -> int:
        """0-based start position in the FASTA record."""
        ...
    @property
    def stop(self) -> int:
        """Exclusive stop position in the FASTA record."""
        ...
    @property
    def n_kmers(self) -> int:
        """Size of the longest consecutive k-mer run in the assembly."""
        ...
    @property
    def n_repeats(self) -> int:
        """Number of consecutive k-mer runs found in the assembly."""
        ...

def _config_logger(
    file: str | PathLike[str] | None = None,
    level: int = logging.INFO
) -> None:
    ...

def _log(level: int, message: str) -> None:
    ...

def read_fasta(path: str | PathLike[str]) -> list[FastaRecord]:
    """Read records from a plain-text or gzip-compressed FASTA file.

    Args:
        path: Path to a FASTA or `.gz` FASTA file.

    Returns:
        A list of parsed FASTA records.

    Raises:
        ValueError: If the FASTA or gzip data is malformed or truncated.
        RuntimeError: If an unexpected gzip library error occurs.
        OSError: If a file operation fails.
    """
    ...

def _query_native(
    graph: Graph,
    assembly_paths: Sequence[str | PathLike[str]] | AssemblyPaths,
    is_targets: NDArray[np.bool_],
    kmerlen: int,
    windowsize: int,
    tar_weight: float,
    neg_rank: float,
    min_len: int,
    max_len: int | None,
    edge_weight_th_mul: float,
    n_tar_th: int | None,
    n_neg_th: int | None,
    min_nodes_floor: int,
    max_nodes_cap: int | None,
    consec_kmer_mul: float,
    n_cpu: int = 1,
    fasta_path: str | None = None,
    csv_path: str | None = None,
) -> QueryResults:
    ...
