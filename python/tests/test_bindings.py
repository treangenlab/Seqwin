import errno
import gc
import gzip
import pickle
import sys
import weakref
from operator import attrgetter

import numpy as np
import pytest

from seqwin.config import config_logger
from seqwin.core import AssemblyPaths, Graph, QueryResults, Signature, read_fasta
from seqwin.core._native import _query_native


EDGE = np.dtype([('first', np.uintp), ('second', np.uintp), ('weight', np.uintp)])
NODE = np.dtype([('idx', np.uintp), ('n_tar', np.uint32), ('n_neg', np.uint32)])
GRAPH_DTYPES = {
    'kmers': np.dtype([('pos', np.uint32), ('record_idx', np.uint32)]),
    'offsets': np.uintp,
    'prevalences': np.uint32,
    'hashes': np.uint64,
    'edges': EDGE,
    'record_offsets': np.uint32,
    'assembly_nodes': np.uintp,
    'node_offsets': np.uintp,
}


def _build(paths):
    return Graph(paths, kmerlen=5, windowsize=1, n_cpu=1)


def _arrays(graph):
    nodes = graph.nodes
    return dict(
        kmers=nodes.kmers, offsets=nodes.offsets, prevalences=nodes.prevalences,
        hashes=nodes.hashes, edges=graph.edges, record_offsets=graph.record_offsets,
        assembly_nodes=graph.assembly_nodes, node_offsets=graph.node_offsets,
    )


def _query(graph, paths, **outputs):
    return _query_native(
        graph, paths, np.array([True, False]), kmerlen=5, windowsize=1,
        tar_weight=.5, neg_rank=.2, min_len=0, max_len=None, edge_weight_th_mul=.3,
        n_tar_th=None, n_neg_th=None, min_nodes_floor=3, max_nodes_cap=100,
        consec_kmer_mul=1.5, **outputs,
    )


_signature_fields = attrgetter(
    'subgraph_idx', 'n_tar', 'assembly_idx', 'record_idx', 'start', 'stop', 'n_kmers', 'n_repeats',
)


def _assert_results(actual, expected):
    assert isinstance(actual, QueryResults)
    np.testing.assert_array_equal(actual.nodes, expected.nodes, strict=True)
    np.testing.assert_array_equal(actual.edges, expected.edges, strict=True)
    for field in ('subgraphs', 'total_tar', 'total_neg', 'edge_weight_th',
                  'n_tar_th', 'n_neg_th', 'min_nodes', 'max_nodes'):
        assert getattr(actual, field) == getattr(expected, field)
    assert expected.signatures
    assert isinstance(actual.signatures, tuple)
    for left, right in zip(actual.signatures, expected.signatures, strict=True):
        assert _signature_fields(left) == _signature_fields(right)


def test_mixed_paths_and_reuse(assembly_files, tmp_path):
    class CountingPath:
        calls = 0

        def __fspath__(self):
            self.calls += 1
            return str(assembly_files[0])

    target, negative = assembly_files
    mixed = [str(target), negative]
    graph = _build(mixed)
    counted = CountingPath()
    paths = AssemblyPaths([counted, str(negative)])
    assert len(paths) == 2
    assert counted.calls == 1

    def query_fasta(inputs, name):
        fasta = tmp_path / f'{name}.fa'
        _query(graph, inputs, fasta_path=str(fasta), csv_path=str(tmp_path / f'{name}.csv'))
        return fasta.read_text()

    expected = query_fasta(mixed, 'mixed')
    assert expected
    for name in ('first', 'second'):
        assert query_fasta(paths, name) == expected
    assert counted.calls == 1


def test_rejects_scalar_path(assembly_files):
    with pytest.raises(TypeError, match='sequence'):
        _build(str(assembly_files[0]))


def test_native_log_error_includes_filename(tmp_path):
    log = tmp_path / 'missing' / 'seqwin.log'
    with pytest.raises(OSError) as error:
        config_logger(log)
    assert error.value.filename == str(log)


def test_fasta_open_error_includes_filename(tmp_path):
    path = tmp_path / 'missing.fa.gz'
    with pytest.raises(FileNotFoundError) as error:
        read_fasta(path)
    assert error.value.errno == errno.ENOENT
    assert error.value.filename == str(path)


@pytest.mark.parametrize('truncated', [False, True])
def test_read_fasta_rejects_invalid_gzip(tmp_path, truncated):
    path = tmp_path / 'invalid.fa.gz'
    data = bytearray(gzip.compress(b'>record\nACGTAC\n'))
    if truncated:
        del data[-1:]
    else:
        data[-8] ^= 1    # Corrupt the CRC in the gzip trailer.
    path.write_bytes(data)
    with pytest.raises(ValueError):
        read_fasta(path)


def test_graph_load_error_includes_array_filename(tmp_path):
    directory = tmp_path / 'gráph'
    directory.mkdir()
    with pytest.raises(FileNotFoundError) as error:
        Graph.load(directory)
    assert error.value.errno == errno.ENOENT
    assert error.value.filename == str(directory / 'kmers.npy')
    if sys.platform == 'win32':
        assert error.value.winerror == 2  # ERROR_FILE_NOT_FOUND


@pytest.mark.parametrize('output', ['fasta_path', 'csv_path'])
def test_signature_output_error_includes_filename(assembly_files, tmp_path, output):
    graph = _build(assembly_files)
    path = tmp_path / 'missing' / 'signatures'
    outputs = dict(fasta_path=str(tmp_path / 'signatures.fa'),
                   csv_path=str(tmp_path / 'signatures.csv'))
    outputs[output] = str(path)
    with pytest.raises(FileNotFoundError) as error:
        _query(graph, assembly_files, **outputs)
    assert error.value.errno == errno.ENOENT
    assert error.value.filename == str(path)


def _check_view(view, repeated, dtype):
    assert type(view) is np.ndarray
    assert view.ndim == 1 and view.dtype == dtype
    assert not view.flags.owndata and not view.flags.writeable
    if view.size:
        assert np.shares_memory(view, repeated)
    with pytest.raises(ValueError):
        view.setflags(write=True)


@pytest.mark.parametrize('empty', [False, True])
def test_graph_round_trip(assembly_files, tmp_path, empty):
    graph = _build([] if empty else assembly_files)
    graph.validate()
    graph.save(tmp_path)
    assert {p.name for p in tmp_path.iterdir()} == {f'{name}.npy' for name in GRAPH_DTYPES}
    mapped = Graph.load(str(tmp_path), full=True, n_cpu=2)
    assert len(mapped.nodes) == len(graph.nodes)

    original = _arrays(graph)
    loaded = _arrays(mapped)
    original_again = _arrays(graph)
    loaded_again = _arrays(mapped)
    for name, dtype in GRAPH_DTYPES.items():
        _check_view(original[name], original_again[name], dtype)
        _check_view(loaded[name], loaded_again[name], dtype)
        assert original[name].base is graph
        assert loaded[name].base is mapped
    del original_again, loaded_again

    owners = weakref.ref(graph), weakref.ref(mapped)
    del graph, mapped
    gc.collect()
    assert all(owner() is not None for owner in owners)
    for name in GRAPH_DTYPES:
        np.testing.assert_array_equal(loaded[name], original[name], strict=True)
        numpy_loaded = np.load(tmp_path / f'{name}.npy', allow_pickle=False)
        np.testing.assert_array_equal(numpy_loaded, original[name], strict=True)
    del loaded, original
    gc.collect()
    assert all(owner() is None for owner in owners)


def test_load_rejects_wrong_dtype(assembly_files, tmp_path):
    graph = _build(assembly_files)
    graph.save(tmp_path)
    hashes = tmp_path / 'hashes.npy'
    hashes.write_bytes(hashes.read_bytes().replace(b"'<u8'", b"'<i8'", 1))
    with pytest.raises(ValueError, match='dtype'):
        Graph.load(tmp_path)


def test_query_mapped_graph(assembly_files, tmp_path):
    graph = _build(assembly_files)
    graph.save(str(tmp_path))
    mapped = Graph.load(tmp_path)
    _assert_results(_query(mapped, assembly_files), _query(graph, assembly_files))

    output = tmp_path / 'output'
    output.mkdir()
    with pytest.raises(ValueError, match='memory-mapped'):
        mapped.save(output)


@pytest.mark.parametrize(('name', 'dtype'), [('nodes', NODE), ('edges', EDGE)])
def test_query_result_views(assembly_files, name, dtype):
    results = _query(_build(assembly_files), assembly_files)
    owner = weakref.ref(results)
    view = getattr(results, name)
    _check_view(view, getattr(results, name), dtype)
    expected = view.copy()
    del results
    gc.collect()
    assert owner() is not None
    np.testing.assert_array_equal(view, expected)
    del view
    gc.collect()
    assert owner() is None


def test_pickle_results_and_signature(assembly_files):
    results = _query(_build(assembly_files), assembly_files)
    _assert_results(pickle.loads(pickle.dumps(results)), results)

    signature = results.signatures[0]
    restored = pickle.loads(pickle.dumps(signature))
    assert isinstance(restored, Signature)
    assert _signature_fields(restored) == _signature_fields(signature)
