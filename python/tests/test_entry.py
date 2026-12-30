import csv
import json
from unittest.mock import Mock

import pytest

from seqwin import Config, Seqwin, load, run
from seqwin.assemblies import Assemblies
from seqwin.core._native import _METADATA_NAMES
from seqwin.evaluation import SignatureMetrics, _METRIC_NAMES


def _assert_signature_csv(seq, columns):
    with (seq.state.working_dir / 'signatures.csv').open(newline='') as source:
        rows = csv.reader(source)
        assert tuple(next(rows)) == columns
        assert sum(1 for _ in rows) == len(seq.signatures)


@pytest.fixture
def local_run(run_prefix, path_lists):
    target, negative = path_lists
    return dict(
        prefix=run_prefix, tar_paths=target, neg_paths=negative,
        kmerlen=5, windowsize=1, min_len=0, n_cpu=1,
    )


def test_download_only(monkeypatch, run_prefix, assembly_files):
    target, _ = assembly_files
    download = Mock(return_value=[target])
    monkeypatch.setattr('seqwin.config.HAS_DATASETS', True)
    monkeypatch.setattr('seqwin.assemblies.download_taxon', download)
    seq = run(Config(prefix=run_prefix, tar_taxa=['123'], api_key='key', download_only=True))

    download.assert_called_once()
    assert download.call_args.kwargs['taxon'] == '123'
    assert download.call_args.kwargs['api_key'] == 'key'
    assert seq.assemblies.paths == (target,)
    assert seq.results is seq.signatures is seq.metrics is None
    assert not (seq.state.working_dir / 'results.seqwin').exists()


def test_working_directory_overwrite(run_prefix):
    options = dict(prefix=run_prefix, title='existing', download_only=True)
    output = run_prefix / 'existing'
    assert run(Config(**options)).state.working_dir == output
    config_file = output / 'config.json'
    assert not json.loads(config_file.read_text())['overwrite']
    with pytest.raises(FileExistsError):
        run(Config(**options))
    run(Config(**options, overwrite=True))
    assert json.loads(config_file.read_text())['overwrite']


@pytest.mark.parametrize(('requested', 'available'), [(False, True), (True, False)])
def test_evaluation_skipped(monkeypatch, local_run, requested, available):
    monkeypatch.setattr('seqwin.entry.HAS_BLAST', available)
    database = Mock()
    monkeypatch.setattr(Assemblies, 'makeblastdb', database)
    seq = run(Config(**local_run, run_blast=requested, save_pickle=False))

    database.assert_not_called()
    assert seq.signatures and seq.metrics is None
    _assert_signature_csv(seq, _METADATA_NAMES)
    assert not (seq.state.working_dir / 'results.seqwin').exists()


def test_evaluated_run_snapshot(monkeypatch, local_run):
    monkeypatch.setattr('seqwin.entry.HAS_BLAST', True)
    database = Mock(return_value=local_run['prefix'] / 'all')
    monkeypatch.setattr(Assemblies, 'makeblastdb', database)
    metric = SignatureMetrics(conservation=.5)
    evaluate = Mock(side_effect=lambda seqs, *args: [metric for _ in seqs])
    monkeypatch.setattr('seqwin.evaluation.eval_signatures', evaluate)

    seq = run(Config(**local_run, run_blast=True))
    database.assert_called_once_with(
        prefix=seq.state.working_dir / 'blastdb', neg_only=False, overwrite=False, n_cpu=1,
    )
    evaluate.assert_called_once()
    assert evaluate.call_args.args[1:] == (database.return_value, 1, 1, 1)
    assert seq.signatures and seq.metrics == (metric,) * len(seq.signatures)
    _assert_signature_csv(seq, (*_METADATA_NAMES, *_METRIC_NAMES))

    restored = load(seq.state.working_dir / 'results.seqwin')
    assert isinstance(restored, Seqwin)
    assert restored.config == seq.config
    assert restored.state == seq.state
    assert restored.metrics == seq.metrics
    assert restored.assemblies.paths == seq.assemblies.paths
    assert restored.assemblies.is_targets.tolist() == [True, False]
    assert isinstance(restored.signatures, tuple) and restored.signatures
    assert [s.stop for s in restored.signatures] == [s.stop for s in seq.signatures]
    with pytest.raises(AttributeError):
        restored.signatures = ()
