import csv
import gzip
import subprocess
from unittest.mock import Mock

import numpy as np
import pytest

from seqwin import Config
from seqwin.assemblies import Assemblies, get_assemblies
from seqwin.config import RunState


def test_ordered_assemblies(assembly_files):
    paths = list(reversed(assembly_files))
    assemblies = Assemblies(paths, [False, True])
    assert len(assemblies) == 2
    assert assemblies.paths == tuple(paths)
    assert assemblies.is_targets.flags.c_contiguous
    np.testing.assert_array_equal(assemblies.is_targets, np.array([False, True]), strict=True)


@pytest.mark.parametrize('labels', [[True], [[True, False]]])
def test_rejects_mismatched_labels(assembly_files, labels):
    with pytest.raises(ValueError):
        Assemblies(assembly_files, labels)


def test_load_order_and_metadata(tmp_path, path_lists, assembly_files):
    target, negative = assembly_files
    for name in ('z.fa', 'a,1.fna', 'notes.txt'):
        (tmp_path / name).touch()
    (tmp_path / 'nested').mkdir()
    (tmp_path / 'nested' / 'ignored.fa').touch()
    config = Config(tar_paths=path_lists[0], tar_dir=tmp_path, neg_paths=path_lists[1])
    assemblies = get_assemblies(config, RunState(tmp_path))

    assert assemblies.paths == (target, tmp_path / 'a,1.fna', tmp_path / 'z.fa', negative)
    assert assemblies.is_targets.tolist() == [True, True, True, False]
    with (tmp_path / 'assemblies.csv').open(newline='') as source:
        header, *rows = csv.reader(source)
    assert header == ['', 'path', 'is_target']
    entries = zip(rows, assemblies.paths, assemblies.is_targets, strict=True)
    for i, (row, path, flag) in enumerate(entries):
        assert row == [str(i), str(path), str(flag)]


def test_duplicate_across_sources(tmp_path, path_lists, assembly_files):
    config = Config(tar_paths=path_lists[0], neg_dir=assembly_files[0].parent)
    with pytest.raises(RuntimeError, match='Duplicated'):
        get_assemblies(config, RunState(tmp_path))


@pytest.fixture
def process(monkeypatch):
    proc = Mock(returncode=0)
    proc.poll.return_value = None

    def popen(args, *, stdin, stdout, stderr, text):
        assert args[0] == 'makeblastdb'
        assert stdin == subprocess.PIPE and not text
        assert stderr == subprocess.STDOUT
        stdout.write(b'process output\n')
        proc.args = args
        return proc

    monkeypatch.setattr(subprocess, 'Popen', popen)
    return proc


@pytest.mark.parametrize('neg_only', [False, True])
def test_makeblastdb_streams_in_order(tmp_path, process, neg_only):
    first, second, third = tmp_path / 'a.fa', tmp_path / 'b.fa.gz', tmp_path / 'c.fa'
    first.write_bytes(b'>one desc\nAAC\n>two\nGGT')
    second.write_bytes(gzip.compress(b'>three\nTTT\n'))
    third.write_bytes(b'>four\nCCC\n')
    assemblies = Assemblies([first, second, third], [True, False, False])
    db = assemblies.makeblastdb(tmp_path / 'db', neg_only=neg_only, overwrite=False, n_cpu=2)

    assert db == tmp_path / 'db' / ('neg-only' if neg_only else 'all')
    assert process.args[process.args.index('-out') + 1] == db
    expected = b'>1@n@three\nTTT\n>2@n@four\nCCC\n'
    if not neg_only:
        expected = b'>0@y@one desc\nAAC\n>0@y@two\nGGT\n' + expected
    assert b''.join(call.args[0] for call in process.stdin.write.call_args_list) == expected
    process.stdin.close.assert_called_once()
    process.wait.assert_called_once()


def test_worker_failure_reaps_process(tmp_path, process):
    assemblies = Assemblies([tmp_path / 'missing.fa'], [False])
    process.stdin.close.side_effect = BrokenPipeError
    with pytest.raises(FileNotFoundError):
        assemblies.makeblastdb(tmp_path / 'db', neg_only=False, overwrite=False, n_cpu=1)
    process.terminate.assert_called_once()
    process.stdin.close.assert_called_once()
    process.wait.assert_called_once()


def test_makeblastdb_failure_preserves_log(tmp_path, process, assembly_files):
    process.returncode = 2
    assemblies = Assemblies(assembly_files, [True, False])
    with pytest.raises(RuntimeError, match='BLAST'):
        assemblies.makeblastdb(tmp_path / 'db', neg_only=False, overwrite=False, n_cpu=1)
    process.stdin.close.assert_called_once()
    process.wait.assert_called_once()
    assert b'process output' in (tmp_path / 'db' / 'makeblastdb.log').read_bytes()
