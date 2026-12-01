"""Static-packing simulation on the evaluation dataset (D15, plan §6 P5). A
LOCAL benchmark, not run in CI: it needs the evaluation dataset, the
evaluation scripts and the hand-tuned tables of the TSE Snakefile.

usage:
  static_packing.py --eval-dir DIR --binary PATH [--out DIR]

  --eval-dir  the evaluation task dir (data/dataset.parquet,
              data/sacct_jobs.csv, scripts/{models,simulate}.py)
  --binary    the d15_static_packing example of sls-pack
              (cargo build --release -p sls-pack --example d15_static_packing)

Python: numpy, pandas, pyarrow, scipy, scikit-learn.

Scenarios and splits as bench/statistical_acceptance.py (n_cal = 20). For
every test set, all runs are held at once and packed by sls-pack with the
default settings; the workers are executed with the runs' true wall time and
peak memory (see the example's doc). Reported, in core-hours:

- packed: worker cores x the time each worker actually ran (idle tails
  included), and "blocked" = max(cores, --mem / 3.9 GiB) x that time, as the
  evaluation's metric for memory-heavy reservations;
- per task, hand tables: each run as its own Slurm job with the
  Snakefile's tsalign_mem_mb / tsalign_time_minutes (eval "hand", x2 retries);
- per task, sls limits: each run as its own Slurm job with sls-predict's
  first-attempt limits (x2 retries);
- ideal: true time x max(1, true memory / 3.9 GiB).
Per-task reservations count used time only (a Slurm job ends with its
task); per-job scheduling overhead (~5 s, 130 MB per job) is not counted.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import statistical_acceptance as sa  # noqa: E402

N_CAL, SEED = 20, 1


def run(
    binary: str,
    tmp: str,
    params: list[str],
    first_seen: dict,
    tr,
    cal,
    te,
    simulate,
    hand_tuned,
) -> dict:  # type: ignore[no-untyped-def, type-arg]
    paths = [
        os.path.join(tmp, n)
        for n in ("train.csv", "calib.csv", "test.csv", "limits.csv")
    ]
    sa.to_csv(tr, params, first_seen, paths[0])
    if cal is None:
        paths[1] = "-"
    else:
        sa.to_csv(cal, params, first_seen, paths[1])
    sa.to_csv(te, params, first_seen, paths[2])
    res = subprocess.run([binary, *paths], check=True, capture_output=True, text=True)
    out = json.loads(res.stdout.strip().split("\n")[-1])
    lim = pd.read_csv(paths[3])
    T = np.exp(te.y_t.values)
    M = np.exp(te.y_m.values) / 1024**2  # GiB
    s = simulate.simulate(
        T,
        M,
        lim.time_limit_s.values,
        lim.mem_limit_bytes.values / 1024**3,
        None,
        None,
        "x2",
    )
    lt, lm = hand_tuned(te)
    hs = simulate.simulate(T, M, np.exp(lt), np.exp(lm) / 1024**2, None, None, "x2")
    out.update(
        per_task_sls=s["blocked_core_h"],
        per_task_hand=hs["blocked_core_h"],
        ideal=s["ideal_core_h"],
        used=s["used_core_h"],
        hand_retries=hs["retries"],
        sls_retries=s["retries"],
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--binary", required=True)
    ap.add_argument("--out", default=".")
    args = ap.parse_args()
    models, simulate = sa.load(args.eval_dir)
    params = models.PARAMS
    tmp = os.path.join(args.out, "tmp")
    os.makedirs(tmp, exist_ok=True)
    ds = pd.read_parquet(os.path.join(args.eval_dir, "data", "dataset.parquet"))
    sac = sa.load_sacct(os.path.join(args.eval_dir, "data", "sacct_jobs.csv"), params)
    first_seen = {
        str(v): g.mtime.min().timestamp()
        for v, g in pd.concat([ds, sac]).groupby("version")
    }
    rng = np.random.default_rng(SEED)
    rows = []

    def go(name: str, fold: int, tr, cal, te) -> None:  # type: ignore[no-untyped-def]
        r = run(
            args.binary,
            tmp,
            params,
            first_seen,
            tr,
            cal,
            te,
            simulate,
            models.hand_tuned,
        )
        rows.append({"scenario": name, "fold": fold, **r})
        print(name, fold, json.dumps(r), flush=True)

    tree = sa.prep(ds[ds.source == "turso_tree"], params)
    for name, groups in (
        ("new_input", lambda d: d["input"]),
        ("new_paramset", lambda d: models.param_key(d)),
    ):
        g = groups(tree)
        for f, (tri, tei) in enumerate(GroupKFold(n_splits=5).split(tree, groups=g)):
            go(
                name,
                f,
                tree.iloc[tri].reset_index(drop=True),
                None,
                tree.iloc[tei].reset_index(drop=True),
            )

    tsa = tree[tree.rule == "tsalign"].reset_index(drop=True)
    sac_a = sac[sac.alignment_method == "a-star-template-switch"]
    old = sa.prep(ds[ds.source.str.startswith("dx3_csv")], params)
    keep = set(models.param_key(old))
    versions = [
        (
            "v1102->v1106",
            sac_a[sac_a.version == "v1102"],
            sac_a[sac_a.version == "v1106"],
        ),
        (
            "v1102+06->v1109",
            sac_a[sac_a.version.isin(["v1102", "v1106"])],
            sac_a[sac_a.version == "v1109"],
        ),
    ]
    for meth, label in (
        ("a-star-template-switch", "csv->A*"),
        ("a-star-chain-ts", "csv->chain"),
    ):
        bn = tsa[(tsa.alignment_config == "bench") & (tsa.alignment_method == meth)]
        bn = bn[models.param_key(bn).isin(keep)]
        versions.append((label, old[old.alignment_method == meth], bn))
    for name, train, test in versions:
        train, test = train.reset_index(drop=True), test.reset_index(drop=True)
        idx = rng.permutation(len(test))[:N_CAL]
        go(name, 0, train, test.iloc[idx], test)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "static_packing_rows.csv"), index=False)
    agg = df.groupby("scenario", sort=False).sum(numeric_only=True).reset_index()
    lines = [
        "Static packing (D15): all test runs held at once, default settings, x2 escalation, F = 0.5.",
        "All columns in blocked core-hours (max(cores, memory / 3.9 GiB) x time), except",
        "'packed cores x time' (cores only, for reference). Ratios compare blocked with blocked.",
        "",
        "| scenario | runs | workers | ideal | per-task hand (blocked) | per-task sls (blocked) | packed cores x time | packed (blocked) | packed / hand | packed / per-task sls | kills t/m | interrupted | failed (retries/cap) | rounds |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in agg.itertuples():
        lines.append(
            f"| {r.scenario} | {r.runs} | {r.workers} | {r.ideal:.1f} | {r.per_task_hand:.1f} | {r.per_task_sls:.1f} | "
            f"{r.core_h:.1f} | {r.blocked_core_h:.1f} | {r.blocked_core_h / r.per_task_hand:.2f} | "
            f"{r.blocked_core_h / r.per_task_sls:.2f} | {r.time_kills}/{r.mem_kills} | {r.interruptions} | {r.failed} ({r.failed_retries}/{r.failed_at_cap}) | {r.rounds} |"
        )
    lines += [
        "",
        "Interpretation: packing costs some blocked core-hours against per-task jobs",
        "with the same limits (idle tails of workers, and --mem sized to the kill",
        "limits of all tasks running together), but the per-task baseline omits the",
        "per-job overhead (~5 s, 130 MB per Slurm job) and the queue wait of tens of",
        "thousands of jobs, which packing avoids and which this static simulation does",
        "not model. Workers request only the cores admission can use (P5-3), so",
        "memory-bound workers do not reserve idle cores.",
    ]
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(args.out, "static_packing.md"), "w") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
