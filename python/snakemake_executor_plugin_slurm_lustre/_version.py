"""The plugin version, taken from the installed distribution's metadata.

maturin sets it from the Rust workspace version, so it equals the version of
the binary in the same wheel.
"""

from importlib.metadata import PackageNotFoundError, version

DIST_NAME = "snakemake-executor-plugin-slurm-lustre"

try:
    __version__: str = version(DIST_NAME)
except PackageNotFoundError:  # running from a source tree without installing
    __version__ = "0+unknown"
