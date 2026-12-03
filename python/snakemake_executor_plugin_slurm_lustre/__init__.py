"""Snakemake executor plugin ``slurm-lustre``: runs many small Snakemake jobs
in few Slurm jobs (workers), via the ``slurm-lustre-scheduler`` binary shipped
in the same wheel.

Snakemake discovers the plugin by its package name and reads the module
attributes ``common_settings``, ``ExecutorSettings`` and ``Executor``.
"""

from ._version import __version__
from .executor import Executor
from .settings import ExecutorSettings, common_settings

__all__ = ["Executor", "ExecutorSettings", "__version__", "common_settings"]
