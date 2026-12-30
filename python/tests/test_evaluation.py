import csv
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from seqwin import evaluation
from seqwin.core._native import _METADATA_NAMES
from seqwin.evaluation import SignatureMetrics, eval_signatures, eval_signatures_seqwin


ROWS = [
    ['second,"quoted"', '04', '0.33333333333333331', '03', '01'],
    ['first', '4', '0.85', '2', '2'],
]


@pytest.fixture
def signatures(tmp_path):
    fasta = tmp_path / 'signatures.fasta'
    metadata = tmp_path / 'signatures.csv'
    fasta.write_text('>second,"quoted"\nAAAA\n>first\nCCCC\n')
    with metadata.open('w', newline='') as output:
        writer = csv.writer(output)
        writer.writerow(_METADATA_NAMES)
        writer.writerows(ROWS)
    return fasta, metadata


def test_csv_preserves_metadata_and_metric_order(monkeypatch, signatures):
    fasta, metadata = signatures
    metrics = [SignatureMetrics(conservation=.1), SignatureMetrics(conservation=.8)]
    evaluate = Mock(return_value=metrics)
    monkeypatch.setattr(evaluation, 'eval_signatures', evaluate)
    assert eval_signatures_seqwin(fasta, metadata, Path('all'), 2, 3) == metrics
    evaluate.assert_called_once_with(['AAAA', 'CCCC'], Path('all'), 2, 3, 1)

    with metadata.open(newline='') as source:
        header, *rows = csv.reader(source)
    assert header == [*_METADATA_NAMES, *evaluation._METRIC_NAMES]
    assert [row[:len(_METADATA_NAMES)] for row in rows] == ROWS
    assert [float(row[header.index('conservation')]) for row in rows] == [.1, .8]


@pytest.mark.parametrize(('first_record', 'message'), [
    ('', 'counts'),
    ('>other\nAAAA\n', 'header mismatch'),
    ('>second,"quoted"\nAAA\n', 'length mismatch'),
])
def test_mismatch_stops_before_evaluation(monkeypatch, signatures, first_record, message):
    fasta, metadata = signatures
    fasta.write_text(first_record + '>first\nCCCC\n')
    before = metadata.read_bytes()
    evaluate = Mock()
    monkeypatch.setattr(evaluation, 'eval_signatures', evaluate)
    with pytest.raises(ValueError, match=message):
        eval_signatures_seqwin(fasta, metadata, Path('all'), 1, 1)
    evaluate.assert_not_called()
    assert metadata.read_bytes() == before


def test_failed_evaluation_preserves_csv(monkeypatch, signatures):
    fasta, metadata = signatures
    before = metadata.read_bytes()
    monkeypatch.setattr(evaluation, 'blast', Mock(side_effect=RuntimeError('BLAST failed')))
    with pytest.raises(RuntimeError, match='BLAST failed'):
        eval_signatures_seqwin(fasta, metadata, Path('all'), 1, 1)
    assert metadata.read_bytes() == before


def test_best_hits_and_repeats_follow_input_order(monkeypatch):
    hits = np.zeros(8, dtype=evaluation._BLAST_DTYPE)
    hits[['qseqid', 'sseqid', 'bitscore', 'nident', 'mismatch', 'gaps']] = [
        (2, '0@y@other', 15, 3, 1, 0),
        (1, '0@y@lower', 10, 2, 1, 0),
        (1, '3@n@first', 20, 3, 1, 1),
        (1, '0@y@best', 20, 4, 0, 0),
        (1, '3@n@tied', 20, 1, 3, 0),
        (1, '1@y@target', 10, 2, 2, 0),
        (1, '4@n@background', 10, 2, 1, 0),
        (3, '3@n@negative', 10, 2, 1, 1),
    ]
    monkeypatch.setattr(evaluation, 'blast', Mock(return_value=hits))
    missing, both, target, negative = eval_signatures(
        ['AAAA', 'CCCC', 'GGGG', 'TTTT'], Path('all'), 3, 3,
    )
    assert missing == SignatureMetrics() and missing.blast.size == 0
    assert both == SignatureMetrics(
        conservation=.5, f_tar_hits=2 / 3, avg_repeats_tar=1.5, avg_pident_tar=.625,
        divergence=.25, f_neg_hits=2 / 3, avg_repeats_neg=1.5, avg_pident_neg=.5,
    )
    assert both.blast['record_id'].tolist() == ['best', 'target', 'first', 'background']
    assert both.blast['n_hits'].tolist() == [2, 1, 2, 1]
    assert both.blast['avg_nident'].tolist() == [3, 2, 2, 2]
    assert target.conservation == .25
    assert target.blast['record_id'].tolist() == ['other']
    assert negative == SignatureMetrics(
        divergence=1 / 6, f_neg_hits=1 / 3, avg_repeats_neg=1, avg_pident_neg=.5,
    )
    assert negative.blast['record_id'].tolist() == ['negative']


def test_empty_blast_output(monkeypatch):
    monkeypatch.setattr('seqwin.ncbi.run_cmd', Mock(return_value=Mock(stdout='')))
    metrics = eval_signatures(['AAAA', 'CCCC'], Path('all'), 1, 1)
    assert metrics == [SignatureMetrics(), SignatureMetrics()]
    for metric in metrics:
        assert metric.blast.size == 0
        assert metric.blast.dtype == evaluation._BEST_DTYPE
