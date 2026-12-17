from pathlib import Path

import numpy as np
import pytest

from seqwin.core import Graph

from _query_helpers import KMER_DTYPE, _arrays, _graph


def _small_graph(targets_dir: Path, non_targets_dir: Path) -> Graph:
    return Graph(
        [targets_dir / 'target-1.fasta', non_targets_dir / 'non-target-1.fasta'],
        kmerlen=7,
        windowsize=10,
    )


def test_graph_save_load_round_trip(tmp_path: Path, targets_dir: Path, non_targets_dir: Path) -> None:
    graph = _small_graph(targets_dir, non_targets_dir)
    graph_path = tmp_path / 'graph'
    graph_path.mkdir()
    graph.save(graph_path)

    arrays = _arrays(graph)
    assert {path.name for path in graph_path.iterdir()} == {f'{name}.npy' for name in arrays}
    loaded_graph = Graph.load(graph_path)
    assert len(graph.nodes) == len(loaded_graph.nodes) == len(graph.nodes.hashes) > 0
    loaded = _arrays(loaded_graph)
    for name, array in arrays.items():
        assert loaded[name].dtype == array.dtype
        np.testing.assert_array_equal(loaded[name], array)


def _assert_edges_weight_sorted(edges: np.ndarray) -> None:
    assert np.all(edges['weight'][:-1] >= edges['weight'][1:])
    for weight in np.unique(edges['weight']):
        tied = edges[edges['weight'] == weight]
        endpoints = tied[['first', 'second']].tolist()
        assert endpoints == sorted(endpoints)


def _assert_indexed_edges(nodes: np.ndarray, edges: np.ndarray) -> None:
    assert np.all(edges['first'] < len(nodes))
    assert np.all(edges['second'] < len(nodes))
    assert np.all(edges['first'] <= edges['second'])


def _assert_graph_outputs_equal(expected, actual) -> None:
    expected_arrays = _arrays(expected)
    for name, array in _arrays(actual).items():
        np.testing.assert_array_equal(expected_arrays[name], array)
    _assert_edges_weight_sorted(actual.edges)
    _assert_indexed_edges(actual.nodes.hashes, actual.edges)
    _assert_node_ranges(actual.nodes.kmers, actual.nodes.offsets, actual.nodes.prevalences, actual.nodes.hashes)


def _assert_node_ranges(kmers, offsets, prevalences, hashes) -> None:
    assert kmers.dtype == KMER_DTYPE
    assert offsets.dtype == np.dtype(np.uintp)
    assert prevalences.dtype == np.dtype(np.uint32)
    assert hashes.dtype == np.dtype(np.uint64)
    assert len(offsets) == len(hashes) + 1
    assert len(prevalences) == len(hashes)
    assert offsets[0] == 0
    assert offsets[-1] == len(kmers)
    assert np.all(offsets[:-1] < offsets[1:])
    assert np.all(hashes[:-1] < hashes[1:])
    for start, stop in zip(offsets[:-1], offsets[1:]):
        records = kmers[start:stop]['record_idx']
        assert np.all(records[:-1] <= records[1:])


def test_build_threading_equivalence(targets_dir, non_targets_dir) -> None:
    assembly_paths = [
        targets_dir / 'target-1.fasta',
        targets_dir / 'target-2.fasta',
        non_targets_dir / 'non-target-1.fasta',
        non_targets_dir / 'non-target-2.fasta',
    ]
    single_worker = Graph(assembly_paths, kmerlen=7, windowsize=10, n_cpu=1)
    for n_cpu in (2, 99):
        parallel = Graph(assembly_paths, kmerlen=7, windowsize=10, n_cpu=n_cpu)
        _assert_graph_outputs_equal(single_worker, parallel)


@pytest.mark.parametrize('low_memory', (False, True))
def test_minimizer_ties_gaps_and_record_boundaries(tmp_path: Path, low_memory: bool) -> None:
    assembly = tmp_path / 'assembly.fasta'
    assembly.write_text(
        '>gap\nCCCCCCCCNNNNNaaaaaa\n'
        '>short\nAC\n'
        '>partial\nAAAAANAAAAA\n'
        '>single\nACGTACG\n'
    )
    graph = Graph([assembly], kmerlen=5, windowsize=3, low_memory=low_memory)

    # Rightmost ties select CCCCC at 2 and 3. Both AAAAA windows span the gap.
    assert graph.nodes.hashes.tolist() == [
        5885948463069892943, 16651443883844471704, 17022487547313612817,
    ]
    assert graph.nodes.offsets.tolist() == [0, 2, 3, 5]
    assert graph.nodes.kmers.tolist() == [(2, 0), (3, 0), (0, 3), (13, 0), (14, 0)]
    assert graph.edges.tolist() == [(0, 0, 1), (0, 2, 1), (2, 2, 1)]


def test_minimizer_rescan_prefers_rightmost_tie_after_wraparound(tmp_path: Path) -> None:
    assembly = tmp_path / 'assembly.fasta'
    assembly.write_text('>wrapped\nCCCCCNACGTANAAAAAANCCCCC\n')
    graph = Graph([assembly], kmerlen=5, windowsize=3)

    # When ACGTA expires, the tied AAAAA k-mers occupy slots 2 and 0, in that order.
    assert graph.nodes.kmers.tolist() == [(6, 0), (13, 0)]


@pytest.mark.parametrize('low_memory', (False, True))
@pytest.mark.parametrize('n_c', (1023, 1024))
def test_edges_across_minimizer_batches(tmp_path: Path, n_c: int, low_memory: bool) -> None:
    # The only edge across the batch boundary is AAAAA-AAAAA or CCCCC-AAAAA.
    sequence = 'C' * (n_c + 4) + 'N' + 'A' * (1025 - n_c + 4)
    assembly = tmp_path / 'assembly.fasta'
    assembly.write_text(f'>split\n{sequence}\n>invalid\nNNNNN\n>single\nACGTA\n')
    graph = Graph([assembly], kmerlen=5, windowsize=1, low_memory=low_memory)

    assert graph.nodes.offsets.tolist() == [0, n_c, n_c + 1, 1026]
    np.testing.assert_array_equal(graph.nodes.kmers[:n_c]['pos'], np.arange(n_c))
    assert graph.nodes.kmers[n_c].tolist() == (0, 2)
    assert graph.nodes.kmers[n_c + 1:].tolist() == [(pos, 0) for pos in range(n_c + 5, 1030)]
    edges = [(0, 0, 1), (0, 2, 1)]
    if n_c == 1023:
        edges.append((2, 2, 1))
    assert graph.edges.tolist() == edges


def test_duplicate_edges_across_workers_are_aggregated(tmp_path: Path) -> None:
    assembly_paths = [tmp_path / f'assembly-{i}.fasta' for i in range(2)]
    for path in assembly_paths:
        path.write_text('>record\nACGTTGCATGTCGCATGATGCATGAGAGCT\n')

    single_worker = Graph(assembly_paths, kmerlen=5, windowsize=6, n_cpu=1)
    multiple_workers = Graph(assembly_paths, kmerlen=5, windowsize=6, n_cpu=2)

    assert len(multiple_workers.edges) > 0
    assert np.all(multiple_workers.edges['weight'] == 2)
    assert np.array_equal(multiple_workers.edges, single_worker.edges)
    _assert_edges_weight_sorted(multiple_workers.edges)
    _assert_indexed_edges(multiple_workers.nodes.hashes, multiple_workers.edges)


def test_multi_worker_record_offsets_and_global_record_indices(tmp_path: Path) -> None:
    def write_fasta(path: Path, n_records: int) -> None:
        seq = 'ACGT' * 20
        path.write_text(''.join(f'>r{i}\n{seq}\n' for i in range(n_records)))

    assembly_paths = []
    for i, n_records in enumerate([2, 1, 3, 1]):
        path = tmp_path / f'a{i}.fasta'
        write_fasta(path, n_records)
        assembly_paths.append(path)

    graph = Graph(
        assembly_paths,
        kmerlen=7,
        windowsize=10,
        n_cpu=2,
    )

    assert graph.record_offsets.dtype == np.dtype(np.uint32)
    assert np.array_equal(graph.record_offsets, np.array([0, 2, 3, 6, 7], dtype=np.uint32))
    assert np.array_equal(np.unique(graph.nodes.kmers['record_idx']), np.arange(7, dtype=np.uint32))


def test_build_empty_record_offsets(tmp_path: Path) -> None:
    empty_assembly = tmp_path / 'empty.fasta'
    empty_assembly.write_text('')
    short_assembly = tmp_path / 'short.fasta'
    short_assembly.write_text('>short\nAC\n')

    for assembly_paths, expected_offsets in (
        ([], np.array([0], dtype=np.uint32)),
        ([empty_assembly], np.array([0, 0], dtype=np.uint32)),
        ([empty_assembly] * 3, np.zeros(4, dtype=np.uint32)),
        ([empty_assembly, short_assembly], np.array([0, 0, 1], dtype=np.uint32)),
    ):
        for low_memory in (False, True):
            graph = Graph(
                assembly_paths,
                kmerlen=7,
                windowsize=10,
                n_cpu=2,
                low_memory=low_memory,
            )
            assert len(graph.nodes) == 0
            assert len(graph.nodes.kmers) == 0
            assert len(graph.edges) == 0
            _assert_node_ranges(graph.nodes.kmers, graph.nodes.offsets, graph.nodes.prevalences, graph.nodes.hashes)
            np.testing.assert_array_equal(graph.nodes.offsets, [0])
            assert len(graph.assembly_nodes) == 0
            assert graph.assembly_nodes.dtype == np.dtype(np.uintp)
            assert np.array_equal(graph.node_offsets, np.zeros(len(assembly_paths) + 1, dtype=np.uintp))
            assert graph.record_offsets.dtype == np.dtype(np.uint32)
            assert np.array_equal(graph.record_offsets, expected_offsets)


def test_low_memory_build_matches_standard(tmp_path, targets_dir, non_targets_dir) -> None:
    empty_assembly = tmp_path / 'empty.fasta'
    empty_assembly.write_text('')
    assembly_paths = [
        empty_assembly,
        targets_dir / 'target-1.fasta',
        targets_dir / 'target-2.fasta',
        non_targets_dir / 'non-target-1.fasta',
        non_targets_dir / 'non-target-2.fasta',
        empty_assembly,
    ]
    standard = Graph(
        assembly_paths, kmerlen=7, windowsize=10, n_cpu=1, low_memory=False,
    )

    for n_cpu, low_memory in ((2, False), (99, False), (1, True), (2, True), (99, True)):
        actual = Graph(
            assembly_paths, kmerlen=7, windowsize=10, n_cpu=n_cpu, low_memory=low_memory,
        )
        _assert_graph_outputs_equal(standard, actual)


def test_worker_graph_materialization_across_segments(tmp_path: Path) -> None:
    kmerlen = 31
    # On 64-bit builds, a segment holds 2**20 worker-local nodes or 2**19 worker-local edges.
    n_positions = 2**20 + 32
    # Repeat k-mers from both sides of the node segment boundary within
    # the first worker to exercise scattering and count reconstruction.
    n_shared = 64
    bases = np.frombuffer(b'ACGT', dtype='S1')
    sequence = np.random.default_rng(0).choice(bases, n_positions + kmerlen - 1).tobytes().decode()
    shared = sequence[-(n_shared + kmerlen - 1):]
    first, second = (tmp_path / f'assembly-{i}.fasta' for i in range(2))
    first.write_text(f'>short\nAC\n>long\n{sequence}\n>shared-local\n{shared}\n')
    second.write_text(f'>shared-first\n{shared}\n>shared-last\n{shared}\n')

    standard = Graph([first, second], kmerlen, 1, n_cpu=1)
    # The second assembly adds only occurrences of existing k-mers and edges, so
    # these unique counts also hold for the first worker with two workers.
    nodes = standard.nodes
    assert len(nodes) == n_positions
    assert len(standard.edges) == n_positions - 1
    assert np.all(nodes.hashes[:-1] < nodes.hashes[1:])
    np.testing.assert_array_equal(standard.record_offsets, [0, 3, 5])

    starts = nodes.offsets[:-1]
    long_kmers = nodes.kmers[starts]
    np.testing.assert_array_equal(long_kmers['record_idx'], 1)
    nodes_by_pos = np.argsort(long_kmers['pos'])
    np.testing.assert_array_equal(long_kmers['pos'][nodes_by_pos], np.arange(n_positions))
    shared_nodes = nodes_by_pos[-n_shared:]
    counts = np.ones(n_positions, dtype=np.uintp)
    counts[shared_nodes] = 4
    assert nodes.offsets[0] == 0
    assert nodes.offsets[-1] == len(nodes.kmers)
    np.testing.assert_array_equal(np.diff(nodes.offsets), counts)
    counts[shared_nodes] = 2
    np.testing.assert_array_equal(nodes.prevalences, counts)
    for offset, record_idx in enumerate((2, 3, 4), start=1):
        kmers = nodes.kmers[starts[shared_nodes] + offset]
        np.testing.assert_array_equal(kmers['record_idx'], record_idx)
        np.testing.assert_array_equal(kmers['pos'], np.arange(n_shared))

    u = np.minimum(nodes_by_pos[:-1], nodes_by_pos[1:])
    v = np.maximum(nodes_by_pos[:-1], nodes_by_pos[1:])
    weights = np.ones(n_positions - 1, dtype=np.uintp)
    weights[-(n_shared - 1):] = 2
    order = np.lexsort((v, u, 2 - weights))
    for name, expected in (('first', u), ('second', v), ('weight', weights)):
        np.testing.assert_array_equal(standard.edges[name], expected[order])

    expected_arrays = _arrays(standard)
    for n_cpu, low_memory in ((2, False), (1, True), (2, True)):
        actual = Graph([first, second], kmerlen, 1, n_cpu=n_cpu, low_memory=low_memory)
        for name, array in _arrays(actual).items():
            np.testing.assert_array_equal(array, expected_arrays[name], err_msg=name)


def test_assembly_nodes_match_kmer_memberships(tmp_path: Path) -> None:
    assembly_paths = [tmp_path / f'assembly-{i}.fasta' for i in range(4)]
    assembly_paths[0].write_text('>r0\nACGTACGTACGTACGT\n>r1\nACGTACGTACGTACGT\n')
    assembly_paths[1].write_text('')
    assembly_paths[2].write_text('>short\nAC\n')
    assembly_paths[3].write_text('>r0\nTTTTACGTACGTGGGG\n')

    graph = Graph(assembly_paths, kmerlen=5, windowsize=6, n_cpu=3)
    assert graph.assembly_nodes.dtype == np.dtype(np.uintp)
    assert graph.node_offsets.dtype == np.dtype(np.uintp)
    assert len(graph.node_offsets) == len(assembly_paths) + 1
    assert graph.node_offsets[0] == 0
    assert graph.node_offsets[-1] == len(graph.assembly_nodes)
    assert np.all(graph.node_offsets[:-1] <= graph.node_offsets[1:])
    assert np.all(graph.assembly_nodes < len(graph.nodes.hashes))

    record_assembly = np.empty(int(graph.record_offsets[-1]), dtype=np.uint32)
    for assembly_i in range(len(assembly_paths)):
        record_assembly[
            graph.record_offsets[assembly_i]:graph.record_offsets[assembly_i + 1]
        ] = assembly_i

    expected = [[] for _ in assembly_paths]
    _assert_node_ranges(graph.nodes.kmers, graph.nodes.offsets, graph.nodes.prevalences, graph.nodes.hashes)
    for node_i in range(len(graph.nodes.hashes)):
        start, stop = graph.nodes.offsets[node_i:node_i + 2]
        assemblies = np.unique(record_assembly[
            graph.nodes.kmers['record_idx'][start:stop]
        ])
        assert graph.nodes.prevalences[node_i] == len(assemblies)
        for assembly_i in assemblies:
            expected[int(assembly_i)].append(node_i)

    for assembly_i, expected_nodes in enumerate(expected):
        actual = graph.assembly_nodes[
            graph.node_offsets[assembly_i]:graph.node_offsets[assembly_i + 1]
        ]
        assert np.array_equal(actual, np.asarray(expected_nodes, dtype=np.uintp))
        assert np.all(actual[:-1] < actual[1:])
        assert len(actual) == len(np.unique(actual))


def test_constructor_path_types(targets_dir, non_targets_dir):
    paths = [targets_dir / 'target-1.fasta', non_targets_dir / 'non-target-1.fasta']
    expected = _arrays(Graph(paths, 7, 10))
    for items in (list(map(str, paths)), [str(paths[0]), paths[1]]):
        for name, array in _arrays(Graph(items, 7, 10)).items():
            np.testing.assert_array_equal(array, expected[name])


@pytest.mark.parametrize('mapped', (False, True))
def test_graph_array_ownership_and_readonly(tmp_path, targets_dir, non_targets_dir, mapped, monkeypatch):
    import gc
    import weakref

    graph = _small_graph(targets_dir, non_targets_dir)
    if mapped:
        graph.save(tmp_path)
        original_load = np.load
        mapped_arrays = {}

        def load(path, **kwargs):
            assert kwargs == dict(mmap_mode='r', allow_pickle=False)
            array = original_load(path, **kwargs)
            mapped_arrays[Path(path).stem] = array
            return array

        monkeypatch.setattr(np, 'load', load)
        graph = Graph.load(tmp_path)
    nodes = graph.nodes
    arrays = _arrays(graph)
    expected = {name: array.copy() for name, array in arrays.items()}
    graph_ref = weakref.ref(graph)
    for name, array in arrays.items():
        repeated = _arrays(graph)[name]
        assert np.shares_memory(array, repeated)
        assert not array.flags.writeable
        assert not array.flags.owndata
        if mapped:
            assert array is repeated
            assert array is mapped_arrays[name]
            assert isinstance(array, np.memmap)
            assert array.mode == 'r'
        else:
            assert array.base is graph
        with pytest.raises(ValueError):
            array.setflags(write=True)
        if array.size:
            with pytest.raises(ValueError):
                array[0] = array[0]
    del graph, repeated, array
    gc.collect()
    assert (graph_ref() is None) == mapped
    for name in ('kmers', 'offsets', 'prevalences', 'hashes'):
        np.testing.assert_array_equal(getattr(nodes, name), expected[name])
    del nodes
    gc.collect()
    for name, array in arrays.items():
        np.testing.assert_array_equal(array, expected[name])
    del arrays, array
    gc.collect()
    assert graph_ref() is None  # No ownership cycles.


def test_load_old_fixture(expected_graph):
    graph = Graph.load(expected_graph)
    for name, array in _arrays(graph).items():
        expected = np.load(expected_graph / f'{name}.npy')
        np.testing.assert_array_equal(array, expected)


def test_empty_graph_round_trip(tmp_path):
    graph = Graph([], 7, 10)
    graph.save(tmp_path)
    loaded = Graph.load(tmp_path)
    assert len(graph.nodes) == len(loaded.nodes) == 0
    loaded_arrays = _arrays(loaded)
    for name, array in _arrays(graph).items():
        np.testing.assert_array_equal(array, loaded_arrays[name])


@pytest.mark.parametrize(('name', 'array', 'exception', 'message'), (
    ('kmers', np.empty(9, dtype=np.uint64), TypeError, 'incompatible function arguments'),
    ('kmers', np.empty((1, 1), dtype=KMER_DTYPE), ValueError, 'one-dimensional'),
    ('offsets', np.array([0], dtype=np.uintp), ValueError, 'n_nodes'),
))
def test_graph_rejects_unsafe_array_metadata(name, array, exception, message):
    from _query_helpers import _inputs

    kmers, offsets, prevalences, edges, record_offsets, _ = _inputs()
    arrays = dict(
        kmers=kmers, offsets=offsets, prevalences=prevalences, edges=edges,
        record_offsets=record_offsets,
        assembly_nodes=np.array([0, 1, 2, 3, 0, 1, 2, 2, 2], dtype=np.uintp),
        node_offsets=np.array([0, 4, 7, 8, 9], dtype=np.uintp),
        hashes=np.arange(4, dtype=np.uint64),
    )
    arrays[name] = array

    with pytest.raises(exception, match=message):
        _graph(**arrays)


def test_load_rejects_unsafe_array_metadata(tmp_path, targets_dir, non_targets_dir):
    graph = _small_graph(targets_dir, non_targets_dir)
    graph.save(tmp_path)
    np.save(tmp_path / 'hashes.npy', graph.nodes.hashes.astype(np.uint32), allow_pickle=False)
    with pytest.raises(ValueError, match='has dtype'):
        Graph.load(tmp_path)


@pytest.mark.parametrize('layout', ('strided', 'unaligned'))
def test_graph_rejects_unsafe_numpy_layout(expected_graph, layout):
    if layout == 'strided':
        bad = np.zeros(8, dtype=np.uint64)[::2]
        exception, message = TypeError, 'incompatible function arguments'
    else:
        bad = np.ndarray((4,), dtype=np.uint64, buffer=bytearray(33), offset=1)
        exception, message = ValueError, 'aligned'

    bad.setflags(write=False)
    arrays = _arrays(Graph.load(expected_graph))
    arrays['hashes'] = bad
    with pytest.raises(exception, match=message):
        Graph._from_numpy(**arrays)


@pytest.mark.parametrize('empty', (False, True))
def test_from_numpy_retains_arrays_and_storage(targets_dir, non_targets_dir, empty):
    import gc
    import weakref

    native = Graph([], 7, 10) if empty else _small_graph(targets_dir, non_targets_dir)
    # Views also exercise retention of a NumPy base object after input deletion.
    arrays = {name: array.copy().view() for name, array in _arrays(native).items()}
    expected = {name: array.copy() for name, array in arrays.items()}
    refs = {name: weakref.ref(array) for name, array in arrays.items()}
    graph = Graph._from_numpy(**arrays)
    assert len(graph.nodes) == len(native.nodes) == len(expected['hashes'])
    graph_ref = weakref.ref(graph)
    del native, arrays
    gc.collect()
    returned = _arrays(graph)
    for name, array in returned.items():
        assert array is refs[name]()
        assert array is _arrays(graph)[name]
        if array.size:
            assert np.shares_memory(array, array.base)
    del graph
    gc.collect()
    assert graph_ref() is None
    for name, array in returned.items():
        np.testing.assert_array_equal(array, expected[name])
    del returned, array
    gc.collect()
    assert all(ref() is None for ref in refs.values())
