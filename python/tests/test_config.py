import json

import pytest
from pydantic import ValidationError

from seqwin import Config, __version__


def test_defaults(path_lists):
    target, negative = path_lists
    config = Config(tar_paths=target, neg_paths=negative)
    assert config.title == 'seqwin-out'
    assert config.save_pickle and not config.save_graph
    assert not config.run_blast and not config.low_memory
    assert (config.tar_weight, config.neg_rank) == (.5, .2)
    assert config.n_tar_th is None and config.n_neg_th is None


@pytest.mark.parametrize(('options', 'message'), [
    ({'min_len': 20, 'max_len': 20}, 'max_len'),
    ({'title': '../outside'}, 'title'),
    ({'title': r'parent\child'}, 'title'),
    ({'tar_taxa': [' ']}, 'tar_taxa'),
    ({'tar_weight': -0.1}, 'tar_weight'),
    ({'stringency': .5}, 'extra_forbidden'),
])
def test_invalid_options(path_lists, options, message):
    target, negative = path_lists
    with pytest.raises(ValidationError, match=message):
        Config(tar_paths=target, neg_paths=negative, **options)


def test_input_requirements(assembly_files, monkeypatch):
    target, negative = assembly_files
    with pytest.raises(ValidationError, match='non-target'):
        Config(tar_dir=target.parent)
    with pytest.raises(ValidationError, match='neg_dir'):
        Config(tar_dir=target.parent, neg_dir=negative)
    monkeypatch.setattr('seqwin.config.HAS_DATASETS', False)
    with pytest.raises(ValidationError, match='ncbi-datasets-cli'):
        Config(tar_taxa=['123'], neg_dir=negative.parent)


def test_json_redacts_api_key(tmp_path, path_lists):
    target, negative = path_lists
    config = Config(prefix=tmp_path, tar_paths=target, neg_paths=negative, api_key='test-key')
    text = config.model_dump_json()
    data = json.loads(text)
    assert data['version'] == __version__
    assert data['prefix'] == str(tmp_path)
    assert data['tar_paths'] == str(target)
    assert config.api_key.get_secret_value() == 'test-key'
    assert data['api_key'] == '**********'
    assert 'test-key' not in text
