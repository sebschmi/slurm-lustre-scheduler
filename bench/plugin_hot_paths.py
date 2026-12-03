"""Benchmarks of the plugin's Python hot paths (plan §7), on synthetic data
shaped like the TSE workflow (template-switch-experiments). A LOCAL
benchmark: CI only runs it at tiny sizes as a smoke test
(tests/python/test_benches.py); results are recorded in docs/benchmarks.md.

usage:
  PYTHONPATH=python python bench/plugin_hot_paths.py [--quick] [--max-jobs N]
      [--json FILE]

Single-threaded (pure Python). Sections:

- ``conflicts``: ConflictMap.add / remove of N jobs with TSE's layout (each
  job writes into its own leaf dir and reads one shared input dir), all N in
  flight at once (Snakemake's ``jobs:`` bounds that number in practice).
- ``conflicts-serialized``: N jobs in a forbidden layout (all write into one
  ``logs/{rule}`` dir), so every job conflicts with every older one.
- ``local-conflicts``: the shutdown check ``local_conflicts`` of L local jobs
  (TSE: one ``tsalign_statistics_files`` per tsalign job) against the R
  remote jobs the plugin saw.
- ``seen-dirs-memory``: memory of the JobDirs the engine keeps per remote
  job for that shutdown check (tracemalloc).
- ``held-jobs-memory``: memory of the engine's structures per held job
  (P10: with ``jobs:`` very high up to 10^6 jobs are held), TSE-shaped job
  records entered with ``Engine._accept`` (record, entry, registry, conflict
  map, seen dirs; tracemalloc). Snakemake's own job objects are not
  included.
- ``closures``: the related-jobs closures that ``Executor._local_jobs``
  computes per local job at shutdown, on a TSE-shaped synthetic DAG.
- ``manifest``: reading a worker's manifest (2000 tasks: header, started and
  finished lines) with ``read_with_header`` + ``ManifestSummary``.
- ``batch``: building and serializing a 2000-task ``batch.json`` (validated
  canonical JSON) as the submit step does.
- ``history-line``: serializing one history record (``to_canonical``), as
  collection does per task.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import os
import sys
import time
import tracemalloc
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "schemas" / "fixtures" / "valid"

# The data dir of TSE on turso and its path shapes (Snakefile constants
# ALIGNMENT_TSALIGN_SUBDIR, TEST_SEQUENCE_NAMED_PAIR).
DATADIR = "/home/user/git/tsalign/data"
TSALIGN_SUBDIR = (
    DATADIR + "/alignments/tsalign/ari_email-l-0-seed-{seed}/alignment_config-default-"
    "alignment-method-a-star-template-switch-allow-n-yes-ts_node_ord_strategy-"
    "anti-diagonal-ts-min-length-strategy-lookahead-ts-total-length-strategy-"
    "none-allow-ts-14-out-of-range-no/window-ari-cost-limit-none-memory-limit-"
    "none-k-{k}-max_anchor_mutations-0-inexact_chaining_lower_bound-max-match-"
    "run/max-chaining-successors-{mcs}-max-exact-cost-function-cost-0-chaining-"
    "closed-list-special-chaining-open-list-linear-heap-bench-no-no-ts-no"
)
PAIR = DATADIR + "/test_sequences/ari_email-l-0-seed-{seed}.pair.fa"
BINARY = DATADIR + "/software/tsalign/target/release/tsalign"
CONFIG = "/home/user/git/tsalign/config/tsalign/default"


def _tse_job(
    i: int,
) -> tuple[list[tuple[str, bool]], list[str], list[tuple[str, bool]]]:
    """Outputs, logs and inputs of the i-th tsalign-like job."""
    leaf = TSALIGN_SUBDIR.format(seed=i % 1000, k=i // 1000 % 30, mcs=i // 30000)
    outputs = [(leaf + "/log.txt", False), (leaf + "/statistics-raw.toml", False)]
    inputs = [
        (PAIR.format(seed=i % 1000), False),
        (CONFIG, False),
        (BINARY, False),
        (leaf + "/ari_window.txt", False),
    ]
    return outputs, [], inputs


def _timed(fn: Callable[[], Any]) -> tuple[float, Any]:
    gc.collect()
    t = time.perf_counter()
    result = fn()
    return time.perf_counter() - t, result


Row = dict[str, Any]


def bench_conflicts(n: int) -> Row:
    from snakemake_executor_plugin_slurm_lustre.conflicts import ConflictMap, JobDirs

    dirs = [JobDirs.of(*_tse_job(i)) for i in range(n)]
    cmap = ConflictMap()

    def add() -> int:
        return sum(len(cmap.add(i, d)) for i, d in enumerate(dirs))

    t_add, conflicts = _timed(add)
    t_rm, _ = _timed(lambda: [cmap.remove(i) for i in range(n)])
    assert conflicts == 0
    assert len(cmap) == 0
    return {
        "section": "conflicts",
        "jobs": n,
        "add_s": t_add,
        "remove_s": t_rm,
        "add_us_per_job": t_add / n * 1e6,
        "remove_us_per_job": t_rm / n * 1e6,
    }


def bench_conflicts_serialized(n: int) -> Row:
    from snakemake_executor_plugin_slurm_lustre.conflicts import ConflictMap, JobDirs

    dirs = [
        JobDirs.of(
            [(f"/wf/results/{i}/out.txt", False)], [f"/wf/logs/align/{i}.log"], []
        )
        for i in range(n)
    ]
    cmap = ConflictMap()
    t_add, _ = _timed(lambda: [cmap.add(i, d) for i, d in enumerate(dirs)])
    # Collected in order: each removal releases the next job.
    t_rm, _ = _timed(lambda: [cmap.remove(i) for i in range(n)])
    return {
        "section": "conflicts-serialized",
        "jobs": n,
        "add_s": t_add,
        "remove_s": t_rm,
        "add_us_per_job": t_add / n * 1e6,
        "remove_us_per_job": t_rm / n * 1e6,
    }


def bench_local_conflicts(remote: int, local: int) -> Row:
    from snakemake_executor_plugin_slurm_lustre.conflicts import (
        JobDirs,
        local_conflicts,
    )

    seen = [(i, JobDirs.of(*_tse_job(i))) for i in range(remote)]
    locals_ = []
    for j in range(local):
        out, _, _ = _tse_job(j)
        leaf = out[0][0].rsplit("/", 1)[0]
        d = JobDirs.of(
            [(leaf + "/statistics.toml", False)], [], [(leaf + "/log.txt", False)]
        )
        # Ordered with its tsalign job (an ancestor in the DAG).
        locals_.append(("tsalign_statistics_files", d, frozenset([j])))
    t, result = _timed(lambda: local_conflicts(locals_, seen))
    assert not result
    return {
        "section": "local-conflicts",
        "remote_jobs": remote,
        "local_jobs": local,
        "s": t,
    }


def bench_seen_dirs_memory(n: int) -> Row:
    from snakemake_executor_plugin_slurm_lustre.conflicts import JobDirs, normalize

    gc.collect()
    tracemalloc.start()
    before = tracemalloc.get_traced_memory()[0]
    seen = []
    for i in range(n):
        outputs, logs, inputs = _tse_job(i)
        # As the plugin builds them: normalized per job (new string objects).
        seen.append(
            (
                object(),
                JobDirs.of(
                    [(normalize(p, "/wf"), d) for p, d in outputs],
                    [normalize(p, "/wf") for p in logs],
                    [(normalize(p, "/wf"), d) for p, d in inputs],
                ),
            )
        )
    after = tracemalloc.get_traced_memory()[0]
    tracemalloc.stop()
    del seen
    return {
        "section": "seen-dirs-memory",
        "jobs": n,
        "bytes": after - before,
        "bytes_per_job": (after - before) / n,
    }


def _tse_record(i: int) -> Any:
    """A TSE-shaped job record as the evaluator builds it (new strings per
    job, as rendered by Snakemake)."""
    from snakemake_executor_plugin_slurm_lustre.conflicts import JobDirs, normalize
    from snakemake_executor_plugin_slurm_lustre.formats import (
        ColdStartResources,
        Features,
        Output,
    )
    from snakemake_executor_plugin_slurm_lustre.taskbuild import (
        JobRecord,
        ShellCommand,
    )

    outputs, logs, inputs = _tse_job(i)
    seed, k = str(i % 1000), str(i // 1000 % 30)
    leaf = outputs[0][0].rsplit("/", 1)[0]
    command = (
        f"{BINARY} -p {PAIR.format(seed=seed)} -c {CONFIG} --k {k} "
        f"--output {leaf}/statistics-raw.toml --log {leaf}/log.txt "
        f"--window {leaf}/ari_window.txt --threads 1 --memory-limit none"
    )
    return JobRecord(
        job=object(),
        arrival=0.0,
        rule="tsalign",
        jobid=i + 1,
        attempt=1,
        threads=1,
        workdir="/home/user/git/tsalign",
        outputs=tuple(Output(path=p, is_directory=d) for p, d in outputs),
        logs=tuple(logs),
        inputs=tuple(Output(path=p, is_directory=d) for p, d in inputs),
        shell=ShellCommand(
            command=command,
            executable="/bin/bash",
            env_set={},
            env_unset=[],
            env_prepend={},
        ),
        shellcmd_sha256=f"{i:064x}",
        features=Features(
            rule="tsalign",
            version_hash="a1b2c3d4e5f60718",
            version_first_seen=1.7e9,
            factor_group="a-star",
            wildcards=[("seed", seed), ("k", k), ("mcs", str(i // 30000))],
            params=[],
            threads=1,
            input_key=f"ari_email-l-0-seed-{seed}",
            resources=ColdStartResources(runtime_s=3600.0, mem_bytes=1 << 30),
        ),
        dirs=JobDirs.of(
            [(normalize(p, "/wf"), d) for p, d in outputs],
            [normalize(p, "/wf") for p in logs],
            [(normalize(p, "/wf"), d) for p, d in inputs],
        ),
    )


def bench_held_jobs_memory(n: int) -> Row:
    import tempfile

    from snakemake_executor_plugin_slurm_lustre.core import Engine
    from snakemake_executor_plugin_slurm_lustre.settings import (
        ExecutorSettings,
        parse_settings,
    )
    from snakemake_executor_plugin_slurm_lustre.statefiles import StateDir

    class Quiet:
        def __getattr__(self, name: str) -> Any:
            return lambda *a, **k: None

    with tempfile.TemporaryDirectory() as tmp:
        engine = Engine(
            settings=parse_settings(ExecutorSettings()),
            host=Quiet(),  # type: ignore[arg-type]
            state=StateDir(Path(tmp)),
            binary=Path("/nonexistent"),
            snakemake_version="9.27.1",
        )
        engine._accept(_tse_record(0))  # the first-seen file, once
        gc.collect()
        tracemalloc.start()
        before = tracemalloc.get_traced_memory()[0]
        t = time.perf_counter()
        for i in range(1, n + 1):
            engine._accept(_tse_record(i))
        elapsed = time.perf_counter() - t
        after = tracemalloc.get_traced_memory()[0]
        tracemalloc.stop()
        held = sum(1 for e in engine.entries.values() if e.state == "held")
    return {
        "section": "held-jobs-memory",
        "jobs": n,
        "held": held,
        "bytes": after - before,
        "bytes_per_job": (after - before) / n,
        "accept_us_per_job": elapsed / n * 1e6,
    }


def bench_closures(n: int) -> Row:
    """TSE-shaped DAG: per tsalign job a local statistics job (child), a local
    named-pair link per input (parent); 1 aggregate per 1000 tsalign jobs;
    one local report job over all aggregates."""
    from snakemake_executor_plugin_slurm_lustre.executor import _closure

    deps: dict[Any, list[Any]] = {}  # job -> its inputs' jobs
    depending: dict[Any, list[Any]] = {}  # job -> jobs that need it

    def edge(child: Any, parent: Any) -> None:
        deps.setdefault(child, []).append(parent)
        depending.setdefault(parent, []).append(child)

    build = ("build_tsalign",)
    locals_: list[Any] = []
    for s in range(1000):
        edge(("named_pair", s), ("generate", s))
        locals_.append(("named_pair", s))
    aggregates = [("aggregate", a) for a in range(max(1, n // 1000))]
    for i in range(n):
        tj, st = ("tsalign", i), ("stats", i)
        edge(tj, build)
        edge(tj, ("named_pair", i % 1000))
        edge(st, tj)
        edge(aggregates[i // 1000 % len(aggregates)], st)
        locals_.append(st)
    for a in aggregates:
        edge(("report",), a)
    locals_.append(("report",))

    def run() -> int:
        return sum(
            len(_closure(j, deps)) + len(_closure(j, depending)) for j in locals_
        )

    t, total = _timed(run)
    return {
        "section": "closures",
        "remote_jobs": n,
        "local_jobs": len(locals_),
        "related_total": total,
        "s": t,
    }


def _manifest_bytes(tasks: int) -> bytes:
    lines = (FIXTURES / "sls-manifest.jsonl").read_text().splitlines()
    header = lines[0]
    started = json.loads(lines[1])
    finished = json.loads(lines[3])
    out = [header]
    for i in range(tasks):
        tid = f"{i + 1}-1"
        out.append(json.dumps({**started, "task_id": tid}, separators=(",", ":")))
    for i in range(tasks):
        tid = f"{i + 1}-1"
        line = {**finished, "task_id": tid, "stdout_extents": [[i * 100, 100]]}
        out.append(json.dumps(line, separators=(",", ":")))
    out.append('{"event":"worker_done","at":1764601806.25,"reason":"completed"}')
    return ("\n".join(out) + "\n").encode()


def bench_manifest(tasks: int, workers: int) -> Row:
    from snakemake_executor_plugin_slurm_lustre.formats import (
        ManifestHeader,
        ManifestLine,
        ManifestSummary,
        read_with_header,
    )

    data = _manifest_bytes(tasks)

    def parse() -> ManifestSummary:
        read = read_with_header(ManifestHeader, ManifestLine, data)
        assert not read.errors
        return ManifestSummary.from_lines(read.lines)

    t, summary = _timed(parse)
    assert len(summary.tasks) == tasks
    assert summary.worker_done is not None
    return {
        "section": "manifest",
        "tasks_per_worker": tasks,
        "bytes": len(data),
        "s_per_worker": t,
        "us_per_task": t / tasks * 1e6,
        "workers": workers,
        "s_for_all_workers": t * workers,
    }


def bench_batch(tasks: int) -> Row:
    from snakemake_executor_plugin_slurm_lustre.formats import (
        Batch,
        TaskId,
        parse_document,
        to_canonical,
    )

    template = parse_document(Batch, (FIXTURES / "sls-batch.json").read_text())
    shell = next(t for t in template.tasks if t.kind == "shell")

    def build() -> Batch:
        tasks_ = [
            dataclasses.replace(shell, task_id=TaskId(f"{i + 1}-1"), order=i + 1)
            for i in range(tasks)
        ]
        return dataclasses.replace(template, tasks=tasks_)

    t_build, batch = _timed(build)
    t_ser, text = _timed(lambda: to_canonical(batch))
    return {
        "section": "batch",
        "tasks": tasks,
        "build_s": t_build,
        "serialize_s": t_ser,
        "bytes": len(text),
        "us_per_task": (t_build + t_ser) / tasks * 1e6,
    }


def bench_history_line(n: int) -> Row:
    from snakemake_executor_plugin_slurm_lustre.formats import (
        HistoryRecord,
        read_self_describing,
        to_canonical,
    )

    read = read_self_describing(
        HistoryRecord, (FIXTURES / "sls-history.jsonl").read_bytes()
    )
    record = read.lines[0]
    t, _ = _timed(lambda: [to_canonical(record) for _ in range(n)])
    return {
        "section": "history-line",
        "records": n,
        "s": t,
        "us_per_record": t / n * 1e6,
    }


def run(quick: bool, max_jobs: int) -> list[Row]:
    def sizes(*values: int) -> list[int]:
        return [v for v in values if v <= max_jobs]

    rows: list[Row] = []
    if quick:
        return [
            bench_conflicts(500),
            bench_conflicts_serialized(100),
            bench_local_conflicts(500, 100),
            bench_seen_dirs_memory(200),
            bench_held_jobs_memory(200),
            bench_closures(2000),
            bench_manifest(50, 2),
            bench_batch(50),
            bench_history_line(100),
        ]
    for n in sizes(10_000, 100_000, 1_000_000):
        rows.append(bench_conflicts(n))
    for n in sizes(1_000, 2_000, 4_000, 8_000):
        rows.append(bench_conflicts_serialized(n))
    for n in sizes(100_000, 1_000_000):
        rows.append(bench_local_conflicts(n, n // 2))
    for n in sizes(100_000, 1_000_000):
        rows.append(bench_seen_dirs_memory(n))
    for n in sizes(100_000, 1_000_000):
        rows.append(bench_held_jobs_memory(n))
    for n in sizes(100_000, 1_000_000):
        rows.append(bench_closures(n))
    rows.append(bench_manifest(2000, max_jobs // 2000 or 1))
    rows.append(bench_batch(2000))
    rows.append(bench_history_line(100_000))
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="tiny sizes (smoke)")
    parser.add_argument("--max-jobs", type=int, default=1_000_000)
    parser.add_argument("--json", type=Path, help="also write the rows as JSON")
    args = parser.parse_args(argv)
    print(
        f"python {sys.version.split()[0]}, pid {os.getpid()}, single-threaded",
        flush=True,
    )
    rows = []
    for row in run(args.quick, args.max_jobs):
        rows.append(row)
        print(
            "  ".join(
                f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}"
                for k, v in row.items()
            ),
            flush=True,
        )
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
