"""
Entry
=====

Seqwin entry point.

Classes:
--------
- Seqwin

Functions:
----------
- run
- load
"""

__author__ = 'Michael X. Wang'
__license__ = 'GPL 3.0'

import logging, pickle
from time import perf_counter
from pathlib import Path

logger = logging.getLogger(__name__)

from .core import Graph, QueryResults, Signature
from .core._native import _query_native
from .assemblies import Assemblies, get_assemblies
from .evaluation import SignatureMetrics, eval_signatures_seqwin
from .utils import print_time_delta, overwrite_warning, overwrite_error, mkdir, file_to_write
from .config import Config, RunState, config_logger, HAS_BLAST, WORKINGDIR


def _build_graph(assemblies: Assemblies, config: Config) -> Graph:
    """Build the minimizer graph.
    """
    logger.info(f'Building minimizer graph from {len(assemblies):,} assemblies...')
    if config.low_memory:
        logger.warning(' - Low-memory mode is enabled; graph construction may take longer')
    tik = perf_counter()

    graph = Graph(
        assembly_paths=assemblies.paths,
        kmerlen=config.kmerlen,
        windowsize=config.windowsize,
        n_cpu=config.n_cpu,
        low_memory=config.low_memory,
    )

    logger.info(f' - Found {len(graph.nodes.kmers):,} minimizers')
    logger.info(f' - Found {len(graph.nodes):,} nodes (unique minimizers)')
    logger.info(f' - Found {len(graph.edges):,} weighted edges')

    print_time_delta(perf_counter() - tik)
    return graph


def _query_graph(
    graph: Graph, assemblies: Assemblies, config: Config, state: RunState
) -> QueryResults:
    """Query the minimizer graph for target-specific signatures.
    """
    logger.info('Querying minimizer graph...')
    tik = perf_counter()

    fasta_path = state.working_dir / WORKINGDIR.signatures_fasta
    csv_path = state.working_dir / WORKINGDIR.signatures_csv
    file_to_write(fasta_path, config.overwrite)
    file_to_write(csv_path, config.overwrite)

    results = _query_native(
        graph=graph,
        assembly_paths=assemblies.paths,
        is_targets=assemblies.is_targets,
        kmerlen=config.kmerlen,
        windowsize=config.windowsize,
        tar_weight=config.tar_weight,
        neg_rank=config.neg_rank,
        min_len=config.min_len,
        max_len=config.max_len,
        edge_weight_th_mul=config.edge_weight_th_mul,
        n_tar_th=config.n_tar_th,
        n_neg_th=config.n_neg_th,
        min_nodes_floor=config.min_nodes_floor,
        max_nodes_cap=config.max_nodes_cap,
        consec_kmer_mul=config.consec_kmer_mul,
        n_cpu=config.n_cpu,
        fasta_path=str(fasta_path),
        csv_path=str(csv_path),
    )

    print_time_delta(perf_counter() - tik)
    return results


class Seqwin:
    """Seqwin run instance.

    Attributes:
        config (Config): See `Config` in `config.py`.
        state (RunState): See `RunState` in `config.py`.
        assemblies (Assemblies): See `Assemblies` in `assemblies.py`.
        results (QueryResults | None): Results of the minimizer graph query.
        signatures (tuple[Signature, ...] | None): Candidate signatures.
        metrics (tuple[SignatureMetrics, ...] | None): Evaluation metrics parallel to `signatures`.
    """
    __module__ = 'seqwin'

    __slots__ = ('config', 'state', 'assemblies', 'results', 'metrics')
    config: Config
    state: RunState
    assemblies: Assemblies
    results: QueryResults | None
    metrics: tuple[SignatureMetrics, ...] | None

    def __init__(self, config: Config) -> None:
        """Initiate a Seqwin run instance.
        1. Create a working directory.
        2. Initialize the logger.
        3. Save config to JSON.
        4. Load all assemblies.

        Args:
            config (Config): See `Config` in `config.py`.
        """
        prefix = config.prefix
        title = config.title
        overwrite = config.overwrite
        n_cpu = config.n_cpu
        version = config.version

        # create working dir, or overwrite the existing one
        working_dir = prefix / title
        try:
            # prefix is validated in config.py
            working_dir.mkdir(parents=False, exist_ok=False)
            created_working_dir = True
        except FileExistsError:
            created_working_dir = False
            # if working_dir exist, it should be a directory
            if working_dir.is_file():
                raise NotADirectoryError(f'Cannot create {working_dir}, since it already exists as a file') from None
            elif not overwrite:
                overwrite_error(working_dir)

        # log to console and file, must happen after working_dir is created
        config_logger(working_dir / WORKINGDIR.log, logging.INFO)

        if created_working_dir:
            logger.info(f'Created output directory {working_dir}')
        else:
            overwrite_warning(working_dir)
        logger.info(f'Running Seqwin v{version}')
        if n_cpu == 1:
            logger.warning('Using only one CPU thread, longer running time is expected')

        # save configs
        config_path = working_dir / WORKINGDIR.config
        file_to_write(config_path, overwrite)
        config_path.write_text(config.model_dump_json(indent=4))
        logger.info(f'Run configurations saved as {config_path}')

        self.config = config
        self.state = RunState(working_dir=working_dir)
        self.assemblies = get_assemblies(config, self.state)
        self.results = None
        self.metrics = None

    @property
    def signatures(self) -> tuple[Signature, ...] | None:
        """Candidate signatures.
        """
        return self.results.signatures if self.results is not None else None

    def run(self) -> None:
        """Build the minimizer graph and query it for candidate signatures.
        """
        config = self.config
        state = self.state
        assemblies = self.assemblies

        overwrite = config.overwrite
        save_graph = config.save_graph
        working_dir = state.working_dir

        graph = _build_graph(assemblies, config)
        if save_graph:
            graph_path = working_dir / WORKINGDIR.graph
            mkdir(graph_path, overwrite=overwrite, verbose=overwrite)
            graph.save(graph_path)
            logger.info(f'Minimizer graph saved as {graph_path}')

        self.results = _query_graph(graph, assemblies, config, state)
        del graph

        if config.run_blast and HAS_BLAST:
            logger.info('Evaluating signatures with BLAST...')
            blastdb = assemblies.makeblastdb(
                prefix=working_dir / WORKINGDIR.blast_dir,
                neg_only=config.blast_neg_only,
                overwrite=overwrite,
                n_cpu=config.n_cpu,
            )
            metrics = eval_signatures_seqwin(
                working_dir / WORKINGDIR.signatures_fasta,
                working_dir / WORKINGDIR.signatures_csv,
                blastdb,
                self.results.total_tar,
                self.results.total_neg,
                config.n_cpu,
            )
            self.metrics = tuple(metrics)
        elif config.run_blast:
            logger.error('NCBI BLAST+ is not installed. Signature evaluation is skipped.')
        else:
            logger.info('Signature evaluation is turned off, skip running BLAST')

        if config.save_pickle:
            results_path = working_dir / WORKINGDIR.results
            file_to_write(results_path, overwrite)
            with results_path.open('wb') as f:
                pickle.dump(self, f, protocol=5)
            logger.info(f'Run instance saved as {results_path}')


def run(config: Config) -> Seqwin:
    """Run Seqwin.

    Args:
        config (Config): See `Config` in `config.py`.

    Returns:
        Seqwin: The Seqwin run instance.
    """
    seqwin = Seqwin(config)
    if not config.download_only:
        seqwin.run()
    return seqwin


def load(path: str | Path) -> Seqwin:
    """Load a Seqwin run instance from file.

    Args:
        path (str | Path): Path to the Seqwin run snapshot (`results.seqwin`).

    Returns:
        Seqwin: The Seqwin run instance.
    """
    if isinstance(path, str):
        path = Path(path)
    with path.open('rb') as f:
        return pickle.load(f)
