"""Smoke tests of the local benchmark scripts in bench/ (P8 X2): they run at
tiny sizes, so they do not rot. Timings are recorded in docs/benchmarks.md,
not checked here."""

import importlib.util
import json
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from conftest import wheel_installed

BENCH = Path(__file__).resolve().parents[2] / "bench"


def load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, BENCH / f"{name}.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_plugin_hot_paths_quick(tmp_path: Path) -> None:
    module = load("plugin_hot_paths")
    out = tmp_path / "rows.json"
    assert module.main(["--quick", "--json", str(out)]) == 0
    rows = json.loads(out.read_text())
    sections = {row["section"] for row in rows}
    assert sections == {
        "conflicts",
        "conflicts-serialized",
        "local-conflicts",
        "seen-dirs-memory",
        "closures",
        "manifest",
        "batch",
        "history-line",
    }


def test_main_process_throughput_tiny(tmp_path: Path) -> None:
    if not wheel_installed():
        pytest.skip("needs the installed wheel's binary")
    module = load("main_process_throughput")
    out = tmp_path / "result.json"
    code = module.main(
        ["--workdir", str(tmp_path / "wf"), "--jobs", "20", "--json", str(out)]
    )
    result = json.loads(out.read_text())
    assert code == 0, result
    assert result["finished_jobs"] == 21
    # The remote jobs and the aggregate target are reported separately.
    assert result["remote_finished"] == 20
    assert result["aggregate_s"] is not None
    assert result["remote_cpu_ms_per_job"] is not None
    assert result["scheduler"] == "greedy"
    assert result["timed_out"] is False
    assert result["workers"] >= 1


def _bench(tmp_path: Path, *extra: str) -> "subprocess.Popen[bytes]":
    """Starts the throughput bench as its own process (fake Slurm), with
    SIGINT ignored as in a non-interactive background shell (P8R4-7)."""
    return subprocess.Popen(
        [
            sys.executable,
            str(BENCH / "main_process_throughput.py"),
            "--workdir",
            str(tmp_path / "wf"),
            "--jobs",
            "20000",
            "--json",
            str(tmp_path / "result.json"),
            *extra,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_IGN),  # noqa: PLW1509
    )


def _stopped_cleanly(tmp_path: Path) -> dict[str, Any]:
    result: dict[str, Any] = json.loads((tmp_path / "result.json").read_text())
    log = (tmp_path / "wf" / "snakemake.log").read_text()
    # Snakemake got SIGINT, not SIGKILL: it terminated on user request (and
    # cancelled its workers), or, if the SIGINT came while it was still
    # building the DAG (a slow machine), it stopped with KeyboardInterrupt.
    assert (
        "Terminating processes on user request" in log or "KeyboardInterrupt" in log
    ), log[-2000:]
    assert result["finished_jobs"] < 20001
    return result


def test_main_process_throughput_timeout_stops_snakemake(tmp_path: Path) -> None:
    """P8R4-7: at the timeout Snakemake gets SIGINT even though the bench
    was started with SIGINT ignored, and the result is written."""
    if not wheel_installed():
        pytest.skip("needs the installed wheel's binary")
    proc = _bench(tmp_path, "--timeout", "8")
    assert proc.wait(120) == 1
    result = _stopped_cleanly(tmp_path)
    assert result["timed_out"] is True
    assert result["interrupted"] is False


def test_main_process_throughput_ctrl_c_stops_snakemake(tmp_path: Path) -> None:
    """P8R5-3: a Ctrl-C of the bench (SIGINT to the bench only; Snakemake has
    its own session) is passed on, and the result is written."""
    if not wheel_installed():
        pytest.skip("needs the installed wheel's binary")
    proc = _bench(tmp_path, "--timeout", "600")
    log = tmp_path / "wf" / "snakemake.log"
    deadline = time.monotonic() + 120
    while not (log.exists() and "Execute" in log.read_text(errors="replace")):
        assert proc.poll() is None
        assert time.monotonic() < deadline
        time.sleep(0.2)
    proc.send_signal(signal.SIGINT)
    assert proc.wait(120) == 1
    result = _stopped_cleanly(tmp_path)
    assert result["interrupted"] is True
    assert result["timed_out"] is False
