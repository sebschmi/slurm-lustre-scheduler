"""Smoke tests of the local benchmark scripts in bench/ (P8 X2): they run at
tiny sizes, so they do not rot. Timings are recorded in docs/benchmarks.md,
not checked here."""

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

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
