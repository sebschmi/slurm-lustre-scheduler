"""Smoke tests of the local benchmark scripts in bench/ (P8 X2): they run at
tiny sizes, so they do not rot. Timings are recorded in docs/benchmarks.md,
not checked here."""

import importlib.metadata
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
        "held-jobs-memory",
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


def test_main_process_throughput_inputs_and_cap(tmp_path: Path) -> None:
    """P10: --input-files gives every job real input files in --input-dir
    (Snakemake stats them in every selection pass); --max-workers caps the
    workers; the submission timing is recorded."""
    if not wheel_installed():
        pytest.skip("needs the installed wheel's binary")
    module = load("main_process_throughput")
    out = tmp_path / "result.json"
    inputs = tmp_path / "in"
    code = module.main(
        [
            "--workdir",
            str(tmp_path / "wf"),
            "--jobs",
            "30",
            "--input-files",
            "2",
            "--input-dir",
            str(inputs),
            "--max-workers",
            "1",
            "--json",
            str(out),
            "--",
            "--slurm-lustre-max-tasks-per-worker=10",
        ]
    )
    result = json.loads(out.read_text())
    assert code == 0, result
    assert result["remote_finished"] == 30
    assert result["input_files"] == 2
    assert result["max_workers"] == 1
    assert result["snakemake_jobs"] == 10_000_000
    # P11: which Snakemake (the fork or stock) the numbers are from.
    assert result["snakemake_version"] == importlib.metadata.version("snakemake")
    assert sorted(p.name for p in (inputs / "0").iterdir())[:3] == [
        "0.0.txt",
        "0.1.txt",
        "1.0.txt",
    ]
    assert len(list((inputs / "0").iterdir())) == 60
    snakefile = (tmp_path / "wf" / "Snakefile").read_text()
    assert str(inputs) in snakefile
    assert result["workers"] >= 3
    assert result["first_submission_s"] is not None
    assert result["max_submission_gap_s"] is not None


def _bench(tmp_path: Path, jobs: int, *extra: str) -> "subprocess.Popen[bytes]":
    """Starts the throughput bench as its own process (fake Slurm), with
    SIGINT ignored as in a non-interactive background shell (P8R4-7)."""
    return subprocess.Popen(
        [
            sys.executable,
            str(BENCH / "main_process_throughput.py"),
            "--workdir",
            str(tmp_path / "wf"),
            "--jobs",
            str(jobs),
            "--json",
            str(tmp_path / "result.json"),
            *extra,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_IGN),  # noqa: PLW1509
    )


TERMINATING = "Terminating processes on user request"
#: The plugin's line when its wait after a cancel ran out (cancel_wait).
LEFT = "cancelled workers are left to the next run"
#: A stop has two parts, bounded separately (the bench SIGKILLs Snakemake 60
#: s after the first SIGINT, more than both bounds together).
#:
#: Snakemake's part, from the first SIGINT to its "Terminating" line (the
#: bench's ``terminating_s``): under 1 s when Snakemake acts on the first
#: SIGINT, 10 s more for each one it loses (the bench resends every 10 s).
#: Stock Snakemake and the fork before 9.27.2+sls2 lose a SIGINT that arrives
#: while they write a log line (``ColorizingTextHandler.emit`` swallows
#: KeyboardInterrupt), which is likely during the burst of job lines after
#: "Execute N jobs"; stock also defers one that arrives in a coroutine (D14).
#: The fork 9.27.2+sls2 acts on the first SIGINT. The bound allows three
#: resends, for the stock job.
TERMINATING_BOUND_S = 35.0
#: The plugin's part, from that line to Snakemake's end (``drain_s``:
#: cancelling and collecting the workers): measured 1-4 s on an idle dx3,
#: at most 7.6 s with 24 benches at once (360 stops). A stop
#: that waits out the plugin's cancel_wait (30 s with the bench's fake
#: settings), as one with a worker prepared but not yet sbatched did before
#: ``needs_check`` was set for it, fails here and on LEFT.
DRAIN_BOUND_S = 15.0


def _log(tmp_path: Path) -> str:
    path = tmp_path / "wf" / "snakemake.log"
    return path.read_text(errors="replace") if path.exists() else ""


def _wait_for(proc: "subprocess.Popen[bytes]", tmp_path: Path, text: str) -> None:
    """Waits until the bench's Snakemake log contains ``text``."""
    deadline = time.monotonic() + 180
    while text not in _log(tmp_path):
        assert proc.poll() is None, _log(tmp_path)[-2000:]
        assert time.monotonic() < deadline
        time.sleep(0.05)


def _assert_clean_stop(tmp_path: Path, result: dict[str, Any]) -> None:
    """Snakemake logged that it terminates within TERMINATING_BOUND_S of the
    first SIGINT, then collected all its cancelled workers and ended by
    itself within DRAIN_BOUND_S."""
    log = _log(tmp_path)
    times = {k: result[k] for k in ("stop_s", "terminating_s", "drain_s", "sigints")}
    assert result["terminating_s"] is not None, (times, log[-4000:])
    assert result["terminating_s"] < TERMINATING_BOUND_S, (times, log[-4000:])
    assert result["killed"] is False, (times, log[-4000:])
    assert LEFT not in log, (times, log[-4000:])
    assert result["drain_s"] < DRAIN_BOUND_S, (times, log[-4000:])


def _result(tmp_path: Path, jobs: int) -> dict[str, Any]:
    result: dict[str, Any] = json.loads((tmp_path / "result.json").read_text())
    assert result["finished_jobs"] < jobs + 1
    return result


def test_main_process_throughput_timeout_stops_snakemake(tmp_path: Path) -> None:
    """P8R4-7, P8R6-4: at the timeout Snakemake gets SIGINT although the
    bench was started with SIGINT ignored; it terminates on user request
    (cancelling its workers, whose jobs sleep 60 s, so the timeout always
    comes while jobs are held, queued or running: a fast runner finished
    3000 trivial jobs within the 15 s), and the result is written."""
    if not wheel_installed():
        pytest.skip("needs the installed wheel's binary")
    proc = _bench(tmp_path, 3000, "--timeout", "15", "--job-sleep", "60")
    assert proc.wait(180) == 1
    result = _result(tmp_path, 3000)
    assert result["timed_out"] is True
    assert result["interrupted"] is False
    log = _log(tmp_path)
    if "Execute" in log.split(TERMINATING)[0] or TERMINATING in log:
        _assert_clean_stop(tmp_path, result)
    else:
        # A very slow machine: the timeout came while Snakemake was still
        # building the DAG; a SIGINT then stops it with KeyboardInterrupt.
        assert result["killed"] is False, log[-4000:]
        assert "KeyboardInterrupt" in log, log[-2000:]


def test_main_process_throughput_ctrl_c_stops_snakemake(tmp_path: Path) -> None:
    """P8R5-3: a Ctrl-C of the bench (SIGINT to the bench only; Snakemake has
    its own session) is passed on, and the result is written."""
    if not wheel_installed():
        pytest.skip("needs the installed wheel's binary")
    proc = _bench(tmp_path, 20000, "--timeout", "600", "--job-sleep", "60")
    _wait_for(proc, tmp_path, "Execute")
    proc.send_signal(signal.SIGINT)
    assert proc.wait(120) == 1
    result = _result(tmp_path, 20000)
    assert result["interrupted"] is True
    assert result["timed_out"] is False
    _assert_clean_stop(tmp_path, result)


def test_main_process_throughput_ctrl_c_while_stopping_kills(tmp_path: Path) -> None:
    """P8R6-2/-3: a Ctrl-C while the bench is already stopping (here after
    its timeout) counts as the second one: Snakemake is SIGKILLed, and the
    result is still written, with ``killed``."""
    if not wheel_installed():
        pytest.skip("needs the installed wheel's binary")
    # Sent as soon as Snakemake logs that it terminates: its shutdown (the
    # plugin cancels its workers) takes a second or two even here.
    proc = _bench(tmp_path, 20000, "--timeout", "15")
    _wait_for(proc, tmp_path, TERMINATING)
    if proc.poll() is not None:
        pytest.skip("the bench ended before the Ctrl-C could be sent")
    proc.send_signal(signal.SIGINT)
    assert proc.wait(120) == 1
    result = _result(tmp_path, 20000)
    assert result["timed_out"] is True
    assert result["interrupted"] is True
    assert result["killed"] is True
    assert result["returncode"] == -signal.SIGKILL
