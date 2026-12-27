"""
Configurations
==============

Seqwin run configurations. Including user/dev configs and internal configs.

Classes:
--------
- Config
- RunState
- WorkingDir
- BlastConfig

Functions:
----------
- config_logger

Attributes:
-----------
- HAS_BLAST (bool)
- HAS_DATASETS (bool)
- WORKINGDIR (WorkingDir)
- BLASTCONFIG (BlastConfig)
"""

__author__ = 'Michael X. Wang'
__license__ = 'GPL 3.0'

import logging, shutil
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path, PurePosixPath, PureWindowsPath
from types import MappingProxyType

from pydantic import BaseModel, SecretStr, ValidationInfo, Field, computed_field, field_validator, model_validator

from .core._native import _config_logger, _log
from .ncbi import Level, Source, Task
from ._version import __version__

HAS_BLAST = (shutil.which("makeblastdb") is not None) and (shutil.which("blastn") is not None)
HAS_DATASETS = shutil.which("datasets") is not None

_INPUT_FILES = ('tar_paths', 'neg_paths')
_INPUT_DIRS = ('tar_dir', 'neg_dir', 'prefix')


class Config(BaseModel):
    """Seqwin configurations.

    Attributes:
        tar_taxa (list[str] | None): Target NCBI taxonomy name(s) / ID(s). Must be exact matches. [None]
        neg_taxa (list[str] | None): Non-target NCBI taxonomy name(s) / ID(s). Must be exact matches. [None]
        tar_paths (Path | None): Text file containing paths to target genome FASTA files, one path per line. Gzipped FASTA is supported. [None]
        neg_paths (Path | None): Text file containing paths to non-target genome FASTA files, one path per line. [None]
        tar_dir (Path | None): Directory containing target genome FASTA files. [None]
        neg_dir (Path | None): Directory containing non-target genome FASTA files. [None]

        prefix (Path): Parent path where the output directory will be created. Use the current working directory by default. [cwd]
        title (str): Name of the output directory created under `prefix`. ['seqwin-out']
        overwrite (bool): If True, overwrite existing output files. [False]
        save_graph (bool): Save the minimizer graph before querying for signatures. [False]
        save_pickle (bool): Save the completed Seqwin instance. [True]

        kmerlen (int): K-mer length. [21]
        windowsize (int): Window size for minimizer sketch. [200]
        tar_weight (float): Weight for estimating the target prevalence threshold (0-1). Higher values favor higher target prevalence. [0.5]
        neg_rank (float): Quantile for estimating the non-target prevalence threshold (0-1). Lower values favor lower non-target prevalence. [0.2]
        min_len (int): Minimum length of output signatures. [200]
        max_len (int | None): Approximate maximum length of output signatures. If None, use `max_nodes_cap` to limit subgraph size. [None]
        run_blast (bool): If True, evaluate signature sequences with BLAST. [False]
        blast_neg_only (bool, deprecated): If True, only include non-target assemblies in the BLAST database. [False]

        edge_weight_th_mul (float): Multiplier of the number of target assemblies for determining the edge weight threshold (0-1). [0.3]
        n_tar_th (int | None): Minimum mean target prevalence of a subgraph. If provided, overrides estimation using `tar_weight`. [None]
        n_neg_th (int | None): Maximum mean non-target prevalence of a subgraph. If provided, overrides estimation using `neg_rank`. [None]
        min_nodes_floor (int): Lower bound for the minimum subgraph size. [3]
        max_nodes_cap (int | None): Maximum subgraph size if `max_len` is None. None for no limit. [100]
        consec_kmer_mul (float): Multiplier of window size for the maximum position difference between consecutive k-mers. [1.5]

        level (Level): NCBI download option. Limit to genomes ≥ this assembly level ('contig' < 'scaffold' < 'chromosome' < 'complete'). ['contig']
        source (Source): NCBI download option. Genome source ('genbank' or 'refseq'). ['genbank']
        annotated (bool): NCBI download option. If True, limit to annotated genomes. [False]
        exclude_mag (bool): NCBI download option. If True, exclude metagenome-assembled genomes (MAGs). [False]
        gzip (bool): NCBI download option. If True, download genome sequences in gzip format. [True]
        api_key (SecretStr | None): NCBI API key passed to the Datasets command-line tools. [None]
        download_only (bool): If True, only download genome sequences without running Seqwin. [False]

        n_cpu (int): Number of parallel processes or threads to use. [4]
        low_memory (bool): If True, reduce peak memory by recomputing minimizers in a second pass. [False]
        verbose (bool): If True, enable debug-level logging. [False]
        version (str): Seqwin version.
    """
    # Inputs
    tar_taxa: list[str] | None = None
    neg_taxa: list[str] | None = None
    tar_paths: Path | None = None
    neg_paths: Path | None = None
    tar_dir: Path | None = None
    neg_dir: Path | None = None

    # Outputs
    prefix: Path = Field(default_factory=Path.cwd) # pass a func for dynamic default
    title: str = 'seqwin-out'
    overwrite: bool = False
    save_graph: bool = False
    save_pickle: bool = True

    # Signature options
    kmerlen: int = Field(default=21, ge=5, le=65535)
    windowsize: int = Field(default=200, ge=1)
    tar_weight: float = Field(default=0.5, ge=0, le=1)
    neg_rank: float = Field(default=0.2, ge=0, le=1)
    min_len: int = Field(default=200, ge=0)
    max_len: int | None = Field(default=None, ge=1)
    run_blast: bool = False
    blast_neg_only: bool = False # NOTE: need to fix when this is turned on

    # Graph query options (not included in CLI)
    edge_weight_th_mul: float = Field(default=0.3, ge=0, le=1)
    n_tar_th: int | None = Field(default=None, ge=0)
    n_neg_th: int | None = Field(default=None, ge=0)
    min_nodes_floor: int = Field(default=3, ge=0)
    max_nodes_cap: int | None = Field(default=100, ge=1)
    consec_kmer_mul: float = Field(default=1.5, gt=0, allow_inf_nan=False)

    # NCBI download options
    level: Level = Level.contig
    source: Source = Source.genbank
    annotated: bool = False
    exclude_mag: bool = False
    gzip: bool = True
    api_key: SecretStr | None = None
    download_only: bool = False

    # Miscellaneous
    n_cpu: int = Field(default=4, ge=1)
    low_memory: bool = False
    verbose: bool = False

    @computed_field
    @cached_property
    def version(self) -> str:
        return __version__

    @field_validator('title', mode='after')
    @classmethod
    def _validate_title(cls, v: str) -> str:
        posix_path = PurePosixPath(v)
        windows_path = PureWindowsPath(v)
        if (
            not v.strip()
            or v in ('.', '..')
            or posix_path.is_absolute()
            or windows_path.is_absolute()
            or windows_path.drive
            or posix_path.parts != (v,)
            or windows_path.parts != (v,)
        ):
            raise ValueError('Title must be a single, nonempty directory name')
        return v

    @field_validator('tar_taxa', 'neg_taxa', mode='after')
    @classmethod
    def _validate_taxa(cls, v: list[str] | None) -> list[str] | None:
        if v is not None and any(not taxon.strip() for taxon in v):
            raise ValueError('Taxonomy names and IDs must not be empty')
        return v

    # resolve all input paths and make sure they exist
    @field_validator(*_INPUT_FILES, *_INPUT_DIRS, mode='before')
    @classmethod
    def _resolve_path(cls, v: Path | None, info: ValidationInfo) -> Path | None:
        if v is None:
            return v
        try:
            path = Path(v).expanduser().resolve(strict=True)
        except OSError:
            raise ValueError(f'Path does not exist or cannot be resolved: {v!r}')

        if info.field_name in _INPUT_FILES:
            if not path.is_file():
                raise ValueError(f'Not a file: {path}')
        elif info.field_name in _INPUT_DIRS:
            if not path.is_dir():
                raise ValueError(f'Not a directory: {path}')
        return path

    @model_validator(mode='after')
    def _check_inputs(self) -> 'Config':
        if (not HAS_DATASETS) and (self.tar_taxa or self.neg_taxa):
            raise ValueError(
                ('ncbi-datasets-cli is not installed. Genomes cannot be downloaded from the '
                'provided taxon names or IDs. Please provide local files instead'))

        if not self.download_only:
            if (self.tar_paths is None) and (self.tar_taxa is None) and (self.tar_dir is None):
                raise ValueError('You must provide at least one target input: tar_paths, tar_taxa, or tar_dir')
            elif (self.neg_paths is None) and (self.neg_taxa is None) and (self.neg_dir is None):
                raise ValueError('You must provide at least one non-target input: neg_paths, neg_taxa, or neg_dir')

        if (self.max_len is not None) and (self.max_len <= self.min_len):
            raise ValueError('max_len must be greater than min_len')

        return self

    model_config = {
        'extra': 'forbid',
        'frozen': True,
        'validate_default': True,
        'hide_input_in_errors': True
    }


@dataclass(slots=True)
class RunState:
    """Runtime variables.

    Attributes:
        working_dir (Path): Working directory, defined by prefix and title.
    """
    working_dir: Path


@dataclass(slots=True, frozen=True)
class WorkingDir:
    """Files and directories under the working directory.

    Attributes:
        log (str): Seqwin log file. ['seqwin.log']
        config (str): The `Config` instance saved as JSON. ['config.json']
        assemblies_dir (str): Directory for downloaded assemblies. ['assemblies']
        assemblies_csv (str): Assembly indices, paths, and is_target saved as CSV. ['assemblies.csv']
        graph (str): Directory of NumPy arrays representing the minimizer graph. ['graph']
        blast_dir (str): Directory for the BLAST database. ['blastdb']
        blast_log (str): Console output of the makeblastdb command, inside `blast_dir`. ['makeblastdb.log']
        signatures_fasta (str): Sequences and coordinates of candidate signatures. ['signatures.fasta']
        signatures_csv (str): Signature metadata and optional evaluation metrics. ['signatures.csv']
        results (str): The `Seqwin` instance (`entry.py`) saved as pickle. ['results.seqwin']
    """
    log: str = 'seqwin.log'
    config: str = 'config.json'
    assemblies_dir: str = 'assemblies'
    assemblies_csv: str = 'assemblies.csv'
    graph: str = 'graph'
    blast_dir: str = 'blastdb'
    blast_log: str = 'makeblastdb.log'
    signatures_fasta: str = 'signatures.fasta'
    signatures_csv: str = 'signatures.csv'
    results: str = 'results.seqwin'


@dataclass(slots=True, frozen=True)
class BlastConfig:
    """Settings for the BLAST commands `makeblastdb` and `blastn`.

    Attributes:
        title_neg_only (str): DB title when created from non-target assemblies only. ['neg-only']
        title_all (str): DB title when created from all assemblies. ['all']
        bool2str (Mapping[bool, str]): Mapping of bool to string. [True -> 'y', False -> 'n']
        str2bool (Mapping[str, bool]): Reversed mapping of bool2str for parsing BLAST outputs. ['y' -> True, 'n' -> False]
        header_sep (str): Separator used in FASTA headers. Should pick a rare char (cannot be '$', BLAST treats it as a special char). ['@']
        task (str): Presets for BLAST parameters ('blastn', 'blastn-short', 'megablast'). ['blastn']
        columns (tuple[str, ...]): Columns to be included in the BLAST TSV output. See `ncbi.py` for more information.
        batch_size (int): Number of query sequences in a single BLAST run. [1000]
    """
    title_neg_only: str = 'neg-only'
    title_all: str = 'all'
    bool2str: Mapping[bool, str] = field( # a dict cannot be used as the default value in a dataclass
        # MappingProxyType is not hashable until python 3.12, so have to use default_factory for compatibility
        default_factory=lambda: MappingProxyType({True: 'y', False: 'n'})
    )
    str2bool: Mapping[str, bool] = field(
        default_factory=lambda: MappingProxyType({'y': True, 'n': False})
    )
    header_sep: str = '@'
    task: Task = Task.blastn
    columns = (
        'qseqid',
        'sseqid',
        'nident',
        'mismatch',
        'gaps',
        'qstart',
        'qend',
        'sstart',
        'send',
        'evalue',
        'bitscore',
        'sseq'
    )
    batch_size: int = 1000


class _NativeLogHandler(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
        try:
            _log(record.levelno, self.format(record))
        except Exception:
            self.handleError(record)


def config_logger(file: Path | None = None, verbose: bool = False) -> None:
    """Route Python's `seqwin` logging messages through the native backend.

    Native C++ logging works independently and defaults to INFO-level console output.

    Args:
        file (Path | None): Optional path to a log file opened in append mode. [None]
        verbose (bool): If True, enable debug-level logging. [False]
    """
    level = logging.DEBUG if verbose else logging.INFO
    _config_logger(file, level)

    logger = logging.getLogger('seqwin')
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)
        handler.close()
    logger.addHandler(_NativeLogHandler())
    logger.setLevel(level)
    logger.propagate = False


# freeze dataclasses
WORKINGDIR = WorkingDir()
BLASTCONFIG = BlastConfig()
