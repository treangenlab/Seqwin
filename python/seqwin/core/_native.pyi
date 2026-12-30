"""
Type declarations for the Seqwin C++ extension
"""

import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

# Columns in the signature metadata CSV.
_METADATA_NAMES: tuple[str, ...]

class AssemblyPaths:
    """A reusable collection of assembly paths for native C++ calls.

    Paths are normalized using `os.fspath()` and stored as C++ strings, avoiding repeated conversions.
    """
    def __init__(self, assembly_paths: Sequence[str | Path]) -> None:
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
    """Parallel arrays representing nodes in the final k-mer graph."""
    def __len__(self) -> int:
        """Number of graph nodes."""
        ...
    @property
    def kmers(self) -> NDArray[np.void]:
        """K-mer occurrences grouped by node, ordered by record index and position.
            - 'pos' (uint32): 0-based position of the k-mer within its FASTA record.
            - 'record_idx' (uint32): 0-based global index of the FASTA record.
        """
        ...
    @property
    def offsets(self) -> NDArray[np.uintp]:
        """Cumulative offsets into `kmers` by node, including the final sentinel."""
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
    """The Seqwin minimizer graph class.

    Example usage:
    ```python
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
    `Graph.save()` writes the native graph to NumPy `.npy` files in an existing directory.
    `Graph.load()` loads these files using read-only memory mapping.

    Nodes:
        Each node represents a unique k-mer hash. Nodes are ordered by ascending hash.

        The node arrays share the same node indices. For node `i`,
        `kmers[offsets[i]:offsets[i + 1]]` contains its k-mer occurrences,
        `prevalences[i]` is its assembly prevalence, and `hashes[i]` is its hash.
    ```python
    >>> kmers, offsets = graph.nodes.kmers, graph.nodes.offsets
    >>> prevalences, hashes = graph.nodes.prevalences, graph.nodes.hashes
    >>> node_idx = 0
    >>> node_kmers = kmers[offsets[node_idx]:offsets[node_idx + 1]]
    >>> node_hash = hashes[node_idx]
    >>> node_prevalence = prevalences[node_idx]
    ```

    Edges:
        Each edge connects two nodes by their node indices.
        Edges are undirected and sorted by descending weight.

    FASTA record indices:
        Each k-mer's `record_idx` is a global FASTA record index.
        Use `record_offsets` to recover the assembly index and the original record index of each k-mer.
    ```python
    >>> import numpy as np
    >>> record_offsets = graph.record_offsets
    >>> assembly_indices = np.searchsorted(
    ...     record_offsets,
    ...     kmers['record_idx'],
    ...     side='right',
    ... ) - 1
    >>> record_indices = kmers['record_idx'] - record_offsets[assembly_indices]
    ```

    Assembly-to-node index:
        `assembly_nodes` stores the unique node indices present in each assembly, in ascending node-index order.
        For assembly `i`, `assembly_nodes[node_offsets[i]:node_offsets[i + 1]]` contains its node indices.
    """
    def __init__(
        self,
        assembly_paths: Sequence[str | Path],
        kmerlen: int,
        windowsize: int,
        n_cpu: int = 4,
        low_memory: bool = False,
    ) -> None:
        """Build a minimizer graph.

        Args:
            assembly_paths (Sequence[str | Path]): Paths to input assemblies in FASTA format (plain or gzipped).
            kmerlen (int): K-mer length for minimizer sketch.
            windowsize (int): Window size for minimizer sketch.
            n_cpu (int, optional): Number of worker threads to use. [4]
            low_memory (bool, optional): Recompute minimizers in a second pass to reduce peak memory. [False]
        """
        ...
    @property
    def nodes(self) -> Nodes:
        """Parallel node arrays; the returned object keeps graph storage alive."""
        ...
    @property
    def edges(self) -> NDArray[np.void]:
        """Endpoints are node indices; sorted by descending weight, then ascending endpoints.
            - 'first' (uintp): Index of the smaller endpoint.
            - 'second' (uintp): Index of the larger endpoint.
            - 'weight' (uintp): Number of assemblies where the endpoints are adjacent.
        """
        ...
    @property
    def record_offsets(self) -> NDArray[np.uint32]:
        """Cumulative global FASTA record offsets by assembly, including the final sentinel."""
        ...
    @property
    def assembly_nodes(self) -> NDArray[np.uintp]:
        """Unique node indices grouped by assembly, sorted in ascending order within each assembly."""
        ...
    @property
    def node_offsets(self) -> NDArray[np.uintp]:
        """Cumulative offsets into `assembly_nodes` by assembly, including the final sentinel."""
        ...
    def save(self, path: str | Path) -> None:
        """Save a native graph as a directory of NumPy arrays (`.npy` files).
        Existing files are overwritten.

        Args:
            path (str | Path): Existing directory for the graph files.
        """
        ...
    def validate(self, full: bool = False, n_cpu: int = 1) -> None:
        """Validate graph storage, raising `ValueError` if a graph invariant violation is detected.

        Basic validation checks array lengths and offset sentinels in constant time.

        Full validation scans graph contents and checks basic cross-array consistency.

        The graph's underlying storage must remain valid and unchanged during validation.

        Args:
            full (bool, optional): Scan graph contents in addition to the basic checks. [False]
            n_cpu (int, optional): Number of worker threads to use. [1]
        """
        ...
    @staticmethod
    def _from_numpy(
        *,
        kmers: NDArray[np.void],
        offsets: NDArray[np.uintp],
        prevalences: NDArray[np.uint32],
        hashes: NDArray[np.uint64],
        edges: NDArray[np.void],
        record_offsets: NDArray[np.uint32],
        assembly_nodes: NDArray[np.uintp],
        node_offsets: NDArray[np.uintp],
        full: bool = False,
        n_cpu: int = 1,
    ) -> Graph:
        """Initialize a graph backed by NumPy arrays without copying.

        Input arrays may be writable, but they are treated as read-only.
        Callers must not modify their contents while the graph is in use.

        See `validate()` for the validation options.
        """
        ...
    @staticmethod
    def load(path: str | Path, full: bool = False, n_cpu: int = 1) -> Graph:
        """Load a graph from NumPy files using read-only memory mapping.

        Args:
            path (str | Path): Directory containing the graph's NumPy arrays (`.npy` files).
            full (bool, optional): Scan graph contents in addition to the basic checks. [False]
            n_cpu (int, optional): Number of worker threads to use. [1]

        Returns:
            Graph: A graph backed by read-only NumPy memory maps.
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
    file: str | Path | None = None,
    level: int = logging.INFO
) -> None:
    ...

def _log(level: int, message: str) -> None:
    ...

def read_fasta(path: str | Path) -> list[FastaRecord]:
    """Read records from a plain-text or gzip-compressed FASTA file."""
    ...

def _query_native(
    graph: Graph,
    assembly_paths: Sequence[str | Path] | AssemblyPaths,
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
