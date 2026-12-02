"""e2e: the calibration hold rule (Q3, holding rule 5) on the plugin side,
and task outcomes taken from the manifest, not from sacct (P8 review 1:
P8-3, P8-14).

Every other e2e test switches calibration off (FAST_SETTINGS); here it is
on: a rule without history is a new code version, so a sample of
``calibration-runs`` jobs goes first in its own worker, and the rest waits
until the sample has been collected or ``calibration-max-wait`` has passed.
"""

from __future__ import annotations

import os
import signal
from pathlib import Path
from typing import Any

from e2e_harness import Workflow

N = 12
SAMPLE = 3

COUNTED = f"""
rule all:
    input: expand("c/{{i}}/out.txt", i=range({N}))

rule c:
    output: "c/{{i}}/out.txt"
    resources: runtime=1, mem_mb=100
    shell: "echo run >> c/{{wildcards.i}}.count; echo done > {{output}}"
"""

CALIBRATION: dict[str, Any] = {"calibration-runs": SAMPLE, "hold-time": 1}


def counts(wf: Workflow) -> list[int]:
    return [
        len((wf.dir / f"c/{i}.count").read_text().splitlines())
        if (wf.dir / f"c/{i}.count").exists()
        else 0
        for i in range(N)
    ]


def worker_tasks(output: str) -> list[tuple[int, str]]:
    """(runs, trigger) per 'submitted worker' line, in order."""
    found = []
    for line in output.splitlines():
        if "slurm-lustre: submitted worker" in line:
            runs = int(line.split("): ", 1)[1].split(" runs", 1)[0])
            found.append((runs, line.rsplit("triggered by ", 1)[1].rstrip(".")))
    return found


def by_seq(wf: Workflow) -> list[Any]:
    return sorted(wf.jobs(), key=lambda j: int(j.name.rsplit("-", 1)[1]))


def test_e2e_calibration_sample_goes_first(wf: Workflow) -> None:
    wf.write(COUNTED)
    (wf.dir / "c").mkdir()
    result = wf.run(settings=CALIBRATION)
    assert result.returncode == 0, result
    assert counts(wf) == [1] * N
    workers = worker_tasks(result.output)
    assert workers[0] == (SAMPLE, "calibration"), workers
    assert sum(runs for runs, _ in workers) == N
    # The rest is packed only after the sample's worker was collected.
    first, *rest = by_seq(wf)
    assert first.end_time is not None
    assert rest
    assert all(j.submit_time >= first.end_time for j in rest), (first, rest)
    assert "rule c: the new code version" in result.output
    assert "is calibrated; its jobs are packed normally now" in result.output


def test_e2e_calibration_released_after_max_wait(wf: Workflow) -> None:
    wf.write(COUNTED)
    (wf.dir / "c").mkdir()
    # The sample's worker (seq 1) pends for 40 s; the rest may wait 5 s.
    wf.fake.add_rule(name="sls-*-1", pending_time=40, pending_reason="Priority")
    result = wf.run(settings={**CALIBRATION, "calibration-max-wait": 5})
    assert result.returncode == 0, result
    assert counts(wf) == [1] * N
    workers = worker_tasks(result.output)
    assert workers[0] == (SAMPLE, "calibration"), workers
    first, *rest = by_seq(wf)
    assert first.start_time is not None
    assert rest
    # Released by the timeout: submitted while the sample still pended.
    assert all(j.submit_time < first.start_time for j in rest), (first, rest)


def plan_pid(snakemake_pid: int) -> int:
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        try:
            cmd = Path(f"/proc/{entry}/cmdline").read_bytes().split(b"\0")
            stat = Path(f"/proc/{entry}/stat").read_text()
        except OSError:
            continue
        ppid = int(stat[stat.rindex(")") + 2 :].split()[1])
        if ppid == snakemake_pid and b"--serve" in cmd:
            return int(entry)
    raise AssertionError("no plan --serve child")


def test_e2e_calibration_survives_a_coprocess_restart(wf: Workflow) -> None:
    """The calibration state is replayed (R14): after a crash of plan
    --serve while the sample pends, no second sample is drawn and the rest
    still waits for the sample."""
    wf.write(COUNTED)
    (wf.dir / "c").mkdir()
    wf.fake.add_rule(name="sls-*-1", pending_time=20, pending_reason="Priority")
    proc = wf.start(settings={**CALIBRATION, "calibration-max-wait": 600})
    wf.wait_for(lambda: len(wf.jobs()) == 1, timeout=60, what="the sample worker")
    os.kill(plan_pid(proc.pid), signal.SIGKILL)
    result = wf.wait(proc)
    assert result.returncode == 0, result
    assert "restarting plan --serve" in result.output
    assert counts(wf) == [1] * N
    workers = worker_tasks(result.output)
    assert [t for _, t in workers].count("calibration") == 1, workers
    first, *rest = by_seq(wf)
    assert first.end_time is not None
    assert rest
    assert all(j.submit_time >= first.end_time for j in rest), (first, rest)


def test_e2e_sacct_out_of_memory_does_not_fail_ok_tasks(wf: Workflow) -> None:
    """sacct marks a whole job OUT_OF_MEMORY after any task's kernel OOM
    (turso); each task's outcome comes from the manifest (K2)."""
    wf.write(COUNTED)
    (wf.dir / "c").mkdir()
    wf.fake.add_rule(name="sls-*", final_state="OUT_OF_MEMORY", final_exit_code="0:125")
    result = wf.run(settings={"calibration-runs": 0})
    assert result.returncode == 0, result
    assert counts(wf) == [1] * N
    jobs = wf.jobs()
    assert jobs
    assert all(j.state == "OUT_OF_MEMORY" for j in jobs), [j.state for j in jobs]
