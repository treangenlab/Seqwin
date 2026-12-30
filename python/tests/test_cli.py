import csv
import re
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from seqwin import __version__, cli
from seqwin.core import Graph, read_fasta


runner = CliRunner()


def _output(result):
    return re.sub(r'\x1b\[[0-9;]*m', '', result.output)


def test_help():
    result = runner.invoke(cli.app, ['--help'], terminal_width=120)
    assert result.exit_code == 0
    output = _output(result)
    for option in ('--tar-paths', '--neg-dir', '--threads', '--blast', '--save-graph'):
        assert option in output


def test_version():
    result = runner.invoke(cli.app, ['--version'])
    assert result.exit_code == 0
    assert f'Seqwin v{__version__}' in result.output


def test_missing_inputs(tmp_path):
    result = runner.invoke(cli.app, ['--prefix', str(tmp_path)])
    assert result.exit_code == 2
    output = _output(result)
    for option in ('--tar-paths', '--tar-taxa', '--tar-dir'):
        assert option in output
    assert 'tar_paths' not in output and 'Traceback' not in output


@pytest.mark.parametrize(('args', 'options', 'fields'), [
    (['--threads', '0'], ['--threads'], ['n_cpu']),
    (['--min-len', '20', '--max-len', '10'], ['--min-len', '--max-len'], ['min_len', 'max_len']),
])
def test_validation_reports_cli_options(tmp_path, path_lists, args, options, fields):
    target, negative = path_lists
    result = runner.invoke(cli.app, [
        '--tar-paths', str(target), '--neg-paths', str(negative), '--prefix', str(tmp_path), *args,
    ])
    assert result.exit_code == 2
    output = _output(result)
    for option in options:
        assert option in output
    for field in [*fields, 'Traceback']:
        assert field not in output


def test_options_map_to_config(monkeypatch, path_lists, tmp_path):
    run = Mock()
    monkeypatch.setattr(cli, 'run', run)
    target, negative = path_lists
    result = runner.invoke(cli.app, [
        '--tar-paths', str(target), '--neg-paths', str(negative), '--prefix', str(tmp_path),
        '--api-key', 'test-key', '--tar-weight', '0.7', '--neg-rank', '0.35',
        '--blast', '--threads', '2', '--low-memory',
    ])
    assert result.exit_code == 0, result.output
    config, = run.call_args.args
    assert (config.tar_paths, config.neg_paths, config.prefix) == (target, negative, tmp_path)
    assert config.api_key.get_secret_value() == 'test-key'
    assert (config.tar_weight, config.neg_rank) == (.7, .35)
    assert config.run_blast and config.low_memory
    assert config.n_cpu == 2


@pytest.mark.parametrize('mode', ['paths', 'dir'])
def test_local_run(mode, run_prefix, assembly_files, path_lists):
    target, negative = path_lists if mode == 'paths' else [p.parent for p in assembly_files]
    result = runner.invoke(cli.app, [
        f'--tar-{mode}', str(target), f'--neg-{mode}', str(negative),
        '--prefix', str(run_prefix), '--title', mode, '--save-graph',
        '--threads', '1', '--kmerlen', '5', '--windowsize', '1', '--min-len', '0',
    ])
    assert result.exit_code == 0, result.output
    out = run_prefix / mode
    assert len(Graph.load(out / 'graph').nodes) > 0
    records = read_fasta(out / 'signatures.fasta')
    with (out / 'signatures.csv').open(newline='') as source:
        rows = list(csv.DictReader(source))
    assert records
    assert [(row['fasta_header'], int(row['length'])) for row in rows] == [
        (record.id, len(record.sequence)) for record in records
    ]
