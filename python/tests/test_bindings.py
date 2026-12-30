import gc
import pickle
import weakref
from operator import attrgetter

import numpy as np
import pytest

from seqwin.config import config_logger
from seqwin.core import AssemblyPaths, Graph, QueryResults, Signature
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


def _check_view(view, repeated, dtype):
    assert view.ndim == 1 and view.dtype == dtype
    assert not view.flags.owndata and not view.flags.writeable
    assert np.shares_memory(view, repeated)
    with pytest.raises(ValueError):
        view.setflags(write=True)


@pytest.mark.parametrize('name', GRAPH_DTYPES)
def test_native_graph_view_keeps_owner_alive(assembly_files, name):
    graph = _build(assembly_files)
    owner = weakref.ref(graph)
    view = _arrays(graph)[name]
    _check_view(view, _arrays(graph)[name], GRAPH_DTYPES[name])
    expected = view.copy()

    del graph
    gc.collect()
    assert owner() is not None
    np.testing.assert_array_equal(view, expected)
    del view
    gc.collect()
    assert owner() is None


def test_numpy_graph_retains_inputs_and_backing_storage(assembly_files):
    expected = _arrays(_build(assembly_files))
    inputs = {name: array.copy().view() for name, array in expected.items()}
    refs = {name: weakref.ref(array) for name, array in inputs.items()}
    graph = Graph._from_numpy(**inputs)
    del inputs
    gc.collect()
    assert all(ref() is not None for ref in refs.values())

    views = _arrays(graph)
    for name, ref in refs.items():
        assert np.shares_memory(views[name], ref())
        assert np.shares_memory(views[name], ref().base)
    del graph
    gc.collect()
    for name in expected:
        np.testing.assert_array_equal(views[name], expected[name], strict=True)
    del views
    gc.collect()
    assert all(ref() is None for ref in refs.values())


@pytest.mark.parametrize(('invalid', 'error'), [
    pytest.param(lambda a: a.astype(np.uint32), TypeError, id='dtype'),
    pytest.param(lambda a: a.reshape(1, -1), ValueError, id='dimension'),
    pytest.param(lambda a: a.repeat(2)[::2], TypeError, id='strided'),
    pytest.param(
        lambda a: np.frombuffer(b'\0' + a.tobytes(), a.dtype, offset=1),
        ValueError, id='misaligned',
    ),
])
def test_rejects_unsafe_numpy_inputs(assembly_files, invalid, error):
    arrays = _arrays(_build(assembly_files))
    arrays['hashes'] = invalid(arrays['hashes'])
    with pytest.raises(error):
        Graph._from_numpy(**arrays)


@pytest.mark.parametrize('empty', [False, True])
def test_graph_round_trip(assembly_files, tmp_path, empty):
    graph = _build([] if empty else assembly_files)
    graph.save(tmp_path)
    assert {p.name for p in tmp_path.iterdir()} == {f'{name}.npy' for name in GRAPH_DTYPES}
    mapped = Graph.load(str(tmp_path))
    assert len(mapped.nodes) == len(graph.nodes)
    loaded = _arrays(mapped)
    repeated = _arrays(mapped)
    del mapped
    for name, original in _arrays(graph).items():
        array = loaded[name]
        assert isinstance(array, np.memmap) and array.mode == 'r'
        assert not array.flags.writeable
        if array.size:
            assert np.shares_memory(array, repeated[name])
        np.testing.assert_array_equal(array, original, strict=True)


def test_load_rejects_wrong_dtype(assembly_files, tmp_path):
    graph = _build(assembly_files)
    graph.save(tmp_path)
    np.save(tmp_path / 'hashes.npy', graph.nodes.hashes.astype(np.uint32))
    with pytest.raises(ValueError, match='dtype'):
        Graph.load(tmp_path)


@pytest.mark.parametrize('mapped', [False, True])
def test_query_numpy_graph(assembly_files, tmp_path, mapped):
    graph = _build(assembly_files)
    if mapped:
        graph.save(tmp_path)
        backed = Graph.load(tmp_path)
    else:
        backed = Graph._from_numpy(**{k: v.copy() for k, v in _arrays(graph).items()})
    _assert_results(_query(backed, assembly_files), _query(graph, assembly_files))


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
