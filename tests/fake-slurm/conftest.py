"""Fixtures of the fake Slurm self-tests.

pytest puts this directory on sys.path (rootdir-less conftest, prepend
import mode), so ``import fake_slurm`` works without installing anything.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from fake_slurm import FakeSlurm

# Slurm seconds per real second in most tests: 1 min walltime = 1 s,
# OverTimeLimit (60 s) = 1 s, KillWait (30 s) = 0.5 s.
FACTOR = 60.0


@pytest.fixture
def fake(tmp_path: Path) -> Iterator[FakeSlurm]:
    fs = FakeSlurm(tmp_path / "fake-slurm", time_factor=FACTOR, seed=1)
    yield fs
    fs.shutdown()
    assert fs.processes() == {}, "fake Slurm processes leaked"


@pytest.fixture
def workdir(tmp_path: Path) -> Path:
    d = tmp_path / "work"
    d.mkdir()
    return d
