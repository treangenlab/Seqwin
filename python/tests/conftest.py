import pytest

from seqwin.config import config_logger


@pytest.fixture(scope='session')
def assembly_files(tmp_path_factory):
    root = tmp_path_factory.mktemp('assemblies')
    target = root / 'targets' / 'marker.fa'
    negative = root / 'non-targets' / 'background.fa'
    for path, sequence in [(target, 'AACCGTTA'), (negative, 'CCCCCCCC')]:
        path.parent.mkdir()
        path.write_text(f'>{path.stem}\n{sequence}\n')
    return target, negative


@pytest.fixture(scope='session')
def path_lists(assembly_files):
    lists = []
    for path in assembly_files:
        listing = path.parent.with_suffix('.txt')
        listing.write_text(f'{path.parent.name}/{path.name}\n')
        lists.append(listing)
    return lists


@pytest.fixture
def run_prefix(tmp_path):
    yield tmp_path
    # Close the application log so later native calls cannot write to this run.
    config_logger()
