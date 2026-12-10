"""End-to-end tests: real Snakemake (the fork 9.27.2+sls2 in CI; stock 9.27.x
works too) with ``--executor slurm-lustre``
against the fake Slurm (tests/fake-slurm) and the real worker binary.

Every test gets its own workflow dir, fake Slurm and TMPDIR under pytest's
tmp dir (set ``--basetemp`` or ``TMPDIR`` to keep it off ``/tmp``). The
fake runs with ``time_factor=1``: the worker's fixed real-time margins
(60 s USR1 margin, grace) need real Slurm minutes; jobs start and end
quickly because the fake's configuring and completing times are small.

Run: ``pytest tests/e2e`` (needs the installed plugin with its binary, or
``SLS_BINARY``).
"""

from __future__ import annotations

import contextlib
import os
import shutil
import signal
import subprocess
import sys
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

FAKE_SLURM_DIR = Path(__file__).resolve().parents[1] / "fake-slurm"
sys.path.insert(0, str(FAKE_SLURM_DIR))

from fake_slurm import FakeSlurm  # noqa: E402

MARK_ENV = "SLS_E2E_MARK"

#: Plugin settings that make the tests fast (seconds, real time).
FAST_SETTINGS: dict[str, Any] = {
    "status-interval": 1,
    "slurm-poll-interval": 1,
    "hold-time": 1,
    "signal-grace": 2,
    "term-lead": 1,
    "walltime-extra": 62,
    "calibration-runs": 0,
    "slurm-cmd-timeout": 20,
}


def _default_sigint() -> None:
    signal.signal(signal.SIGINT, signal.SIG_DFL)


def find_binary() -> Path:
    env = os.environ.get("SLS_BINARY")
    if env:
        return Path(env)
    candidate = Path(sys.prefix) / "bin" / "slurm-lustre-scheduler"
    if candidate.exists():
        return candidate
    found = shutil.which("slurm-lustre-scheduler")
    if found is None:
        pytest.skip("no slurm-lustre-scheduler binary (set SLS_BINARY)")
    return Path(found)


@dataclass
class Result:
    returncode: int
    output: str

    def __str__(self) -> str:
        return f"exit {self.returncode}\n{self.output}"


@dataclass
class Workflow:
    """A workflow directory with a fake Slurm."""

    dir: Path
    fake: FakeSlurm
    binary: Path
    tmp: Path
    mark: str = field(default_factory=lambda: uuid.uuid4().hex)
    runs: int = 0

    def write(self, snakefile: str) -> None:
        (self.dir / "Snakefile").write_text(snakefile)

    def env(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        env = self.fake.env()
        env["TMPDIR"] = str(self.tmp)
        env[MARK_ENV] = self.mark
        env.pop("SNAKEMAKE_PROFILE", None)
        env.update(extra or {})
        return env

    def argv(self, *args: str, settings: dict[str, Any] | None = None) -> list[str]:
        merged = dict(FAST_SETTINGS)
        merged.update(settings or {})
        argv = [
            sys.executable,
            "-m",
            "snakemake",
            "--executor",
            "slurm-lustre",
            "--jobs",
            "1000",
            "--latency-wait",
            "1",
            "--slurm-lustre-binary",
            str(self.binary),
        ]
        for key, value in merged.items():
            if value is None:
                continue
            argv += [f"--slurm-lustre-{key}", str(value)]
        return argv + list(args)

    def start(
        self,
        *args: str,
        settings: dict[str, Any] | None = None,
        env: dict[str, str] | None = None,
    ) -> subprocess.Popen[str]:
        self.runs += 1
        log = open(self.dir / f"snakemake-{self.runs}.out", "w")  # noqa: SIM115
        return subprocess.Popen(
            self.argv(*args, settings=settings),
            cwd=self.dir,
            env=self.env(env),
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
            # pytest may ignore SIGINT; Snakemake must see Ctrl-C (#17 A8).
            preexec_fn=_default_sigint,  # noqa: PLW1509 (no threads in the harness)
        )

    def output(self) -> str:
        return (self.dir / f"snakemake-{self.runs}.out").read_text()

    def wait(self, proc: subprocess.Popen[str], timeout: float = 240) -> Result:
        try:
            code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            raise AssertionError(f"snakemake timed out:\n{self.output()}") from None
        return Result(code, self.output())

    def run(
        self,
        *args: str,
        settings: dict[str, Any] | None = None,
        env: dict[str, str] | None = None,
        timeout: float = 240,
    ) -> Result:
        return self.wait(self.start(*args, settings=settings, env=env), timeout)

    @property
    def state(self) -> Path:
        return self.dir / ".snakemake" / "slurm-lustre"

    def jobs(self) -> list[Any]:
        return self.fake.jobs()

    def wait_for(self, predicate: Any, timeout: float = 60, what: str = "") -> None:
        deadline = time.monotonic() + timeout
        while not predicate():
            if time.monotonic() > deadline:
                raise AssertionError(f"timed out waiting for {what}:\n{self.output()}")
            time.sleep(0.1)


def marked_processes(mark: str) -> list[int]:
    """Live processes whose environment carries the test's mark."""
    needle = f"{MARK_ENV}={mark}".encode()
    found = []
    for entry in os.listdir("/proc"):
        if not entry.isdigit() or int(entry) == os.getpid():
            continue
        try:
            with open(f"/proc/{entry}/environ", "rb") as f:
                if needle in f.read().split(b"\0"):
                    found.append(int(entry))
        except OSError:
            continue
    return found


@pytest.fixture
def wf(tmp_path: Path) -> Iterator[Workflow]:
    work = tmp_path / "wf"
    work.mkdir()
    tmp = tmp_path / "tmp"
    tmp.mkdir()
    fake = FakeSlurm(
        tmp_path / "slurm",
        time_factor=1.0,
        seed=1,
        configuring_time=0.1,
        completing_min=0.1,
        completing_max=0.3,
        align_start=False,
        kill_wait_real=25.0,
        signal_jitter_max=0.0,
    )
    workflow = Workflow(work, fake, find_binary(), tmp)
    try:
        yield workflow
    finally:
        fake.shutdown()
        leaked_fake = fake.processes()
        deadline = time.monotonic() + 10
        leaked = marked_processes(workflow.mark)
        while leaked and time.monotonic() < deadline:
            time.sleep(0.2)
            leaked = marked_processes(workflow.mark)
        for pid in leaked:
            with contextlib.suppress(OSError):
                os.kill(pid, signal.SIGKILL)
        assert not leaked_fake, f"fake Slurm processes leaked: {leaked_fake}"
        assert not leaked, f"processes leaked: {leaked}"
