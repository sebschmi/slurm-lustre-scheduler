"""Builds the parity fixtures of sls-predict from the evaluation dataset.

usage: make_fixtures.py <dataset.parquet> <out dir>   (needs numpy, pandas, pyarrow)

Each fixture directory holds `records.jsonl` (the history the model is fitted
on), `observed.jsonl` (records observed after the fit), `queries.jsonl`
(features to predict, as history records) and `expected.json` (the
predictions of `model.py` after a fixed 50 sweeps, plus internals). The
Rust test `parity_with_reference_model` must reproduce them within 1e-9.
"""

from __future__ import annotations

import json
import math
import os
import sys
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import TARGETS, Model, z_of

SWEEPS = 50
Q_TIME, Q_MEM = 0.99, 0.8
RUN_ID = "20261201T000000Z-00000000000000a1"
PARAMS = [
    "alignment_config",
    "alignment_method",
    "ts_node_ord_strategy",
    "ts_min_length_strategy",
    "ts_total_length_strategy",
    "k",
    "max_anchor_mutations",
    "inexact_chaining_lower_bound",
    "max_chaining_successors",
    "max_exact_cost_function_cost",
    "chaining_closed_list",
    "chaining_open_list",
    "rq_range",
    "cost_limit",
    "memory_limit",
]


def to_record(
    row: Any,
    i: int,
    first_seen: dict[str, float],
    opts: dict[str, Any],
    rng: np.random.Generator,
) -> dict[str, Any]:
    wildcards = [["dataset", str(row.test_sequence_name)]]
    wildcards += [[p, "" if row[p] is None else str(row[p])] for p in PARAMS]
    wildcards += opts.get("extra", lambda r: [])(row)
    runtime = float(row.runtime_s)
    peak = round(float(row.mem_kb) * 1024)
    rec: dict[str, Any] = {
        "format": "sls-history",
        "version": 1,
        "at": 1.8e9 + i,
        "run_id": RUN_ID,
        "worker": f"sls-{RUN_ID}-0",
        "task_id": f"{i}-1",
        "rule": "tsalign",
        "version_hash": str(row.version),
        "version_first_seen": first_seen[str(row.version)],
        "wildcards": wildcards,
        "params": [["mode", "fast"]],
        "threads": int(opts.get("threads", lambda r: 1)(row)),
        "attempt": 1,
        "outcome": "ok",
        "wall_s": runtime,
        "overhead_s": round(float(rng.uniform(0.1, 0.9)), 3),
        "peak_rss_bytes": peak,
        "time_limit_s": 3600.0,
        "mem_limit_bytes": 8 * 1024**3,
        "host": "fixture",
    }
    if opts.get("factor_group", True):
        rec["factor_group"] = str(row.alignment_method)
    if opts.get("input", True):
        rec["input_key"] = f"{row.test_sequence_name}#{int(row.seed)}"
    if opts.get("censor", True):
        u = rng.random()
        if u < 0.08:
            rec["outcome"] = "time_limit"
            rec["time_limit_s"] = max(
                round(runtime * float(rng.uniform(0.3, 0.9)), 3), 0.001
            )
            rec["wall_s"] = rec["time_limit_s"]
        elif u < 0.13:
            rec["outcome"] = "oom_killed" if u < 0.105 else "mem_limit"
            rec["mem_limit_bytes"] = max(int(peak * float(rng.uniform(0.3, 0.9))), 1)
            rec["peak_rss_bytes"] = rec["mem_limit_bytes"]
            if u < 0.093:  # a kernel kill below the run's own limit
                rec["peak_rss_bytes"] = rec["mem_limit_bytes"] // 3
            rec["wall_s"] = round(runtime * 0.5, 3)
        elif u < 0.15:
            rec["outcome"] = "interrupted"
            rec["wall_s"] = round(runtime * 0.7, 3)
        elif u < 0.16:
            rec["outcome"] = "error"
    return rec


def write_fixture(
    out: str,
    name: str,
    records: list[dict[str, Any]],
    observed: list[dict[str, Any]],
    queries: list[dict[str, Any]],
) -> None:
    d = os.path.join(out, name)
    os.makedirs(d, exist_ok=True)
    for fname, recs in (
        ("records.jsonl", records),
        ("observed.jsonl", observed),
        ("queries.jsonl", queries),
    ):
        with open(os.path.join(d, fname), "w") as f:
            for r in recs:
                f.write(json.dumps(r, separators=(",", ":"), sort_keys=True) + "\n")
    model = Model(records)
    model.fit_all(sweeps=SWEEPS)
    model.observe(observed)
    preds = []
    for q in queries:
        p = model.predict(q)
        row = {}
        for t, z in zip(TARGETS, (z_of(Q_TIME), z_of(Q_MEM)), strict=True):
            mu, sd = p[t]["mu"], p[t]["sd"]
            row[t] = {
                "mu": mu,
                "sd": sd,
                "median": math.exp(mu),
                "mean": math.exp(mu + sd * sd / 2),
                "quantile": math.exp(mu + z * sd),
            }
        preds.append(row)
    expected = {
        "sweeps": SWEEPS,
        "q_time": Q_TIME,
        "q_mem": Q_MEM,
        "internals": model.internals(),
        "predictions": preds,
    }
    with open(os.path.join(d, "expected.json"), "w") as f:
        json.dump(expected, f, indent=1, sort_keys=True)
        f.write("\n")
    print(
        name,
        len(records),
        "records,",
        len(queries),
        "queries,",
        model.internals()["blocks"].__len__(),
        "blocks,",
        "columns",
        model.columns,
    )


def first_seen_of(df: pd.DataFrame) -> dict[str, float]:
    return {str(v): float(g.mtime.min().timestamp()) for v, g in df.groupby("version")}


def main() -> None:  # noqa: PLR0915
    ds = pd.read_parquet(sys.argv[1])
    out = sys.argv[2]
    ds = ds[ds.rule == "tsalign"].copy()
    for p in PARAMS:
        ds[p] = ds[p].astype(object).where(ds[p].notna(), None)
    rng = np.random.default_rng(20261201)
    fs = first_seen_of(ds)

    # 1. Versions + factor groups + inputs + censoring: A* and chain, 3 versions each.
    a = ds[ds.version.isin(["301fcf6", "db925fa", "v1112-aa75bf5", "529e277"])]
    inputs = sorted(set(a.test_sequence_name + "#" + a.seed.astype(str)))
    keep = set(rng.choice(inputs, 30, replace=False))
    a = a[(a.test_sequence_name + "#" + a.seed.astype(str)).isin(keep)]
    a = a.sample(frac=1.0, random_state=1)
    newest = a[a.version == "v1112-aa75bf5"]
    rest = a[a.version != "v1112-aa75bf5"]
    fit_rows = pd.concat([rest.iloc[:300], newest.iloc[:25]]).sort_values(
        "mtime", kind="stable"
    )
    held = pd.concat([rest.iloc[300:320], newest.iloc[25:35]])
    recs = [
        to_record(r, i, fs, {}, rng) for i, (_, r) in enumerate(fit_rows.iterrows())
    ]
    obs_rows = newest.iloc[35:45]
    observed = [
        to_record(r, 1000 + i, fs, {"censor": False}, rng)
        for i, (_, r) in enumerate(obs_rows.iterrows())
    ]
    # a brand-new version seen only through observations (half as fast)
    for i, (_, r) in enumerate(rest.iloc[320:335].iterrows()):
        rec = to_record(r, 2000 + i, fs, {}, rng)
        rec["version_hash"] = "vnew"
        rec["version_first_seen"] = 1.9e9
        rec["wall_s"] = rec["wall_s"] * 0.5
        observed.append(rec)
    queries = [
        to_record(r, 3000 + i, fs, {"censor": False}, rng)
        for i, (_, r) in enumerate(held.iterrows())
    ]
    queries += recs[:10]
    q = dict(recs[0])
    q["version_hash"] = "vnew"
    queries.append(q)
    q = dict(recs[1])
    q["version_hash"] = "never-seen"
    queries.append(q)
    q = dict(recs[2])
    q["wildcards"] = [[k, "unseen" if k == "k" else v] for k, v in q["wildcards"]]
    queries.append(q)
    q = dict(recs[3])
    q["input_key"] = "unseen-input"
    queries.append(q)
    q = dict(recs[4])
    q.pop("factor_group", None)
    queries.append(q)
    write_fixture(out, "versions", recs, observed, queries)

    # 2. No input key, no factor group, one version, many runs per cell
    #    (pooled within-cell variance).
    b = ds[ds.version == "v1109-484b679"].sample(400, random_state=2)
    opts = {"input": False, "factor_group": False}
    recs = [
        to_record(r, i, fs, opts, rng)
        for i, (_, r) in enumerate(b.iloc[:360].iterrows())
    ]
    queries = [
        to_record(r, 3000 + i, fs, opts, rng)
        for i, (_, r) in enumerate(b.iloc[360:].iterrows())
    ]
    write_fixture(out, "no_input", recs, [], queries)

    # 3. Column handling: a duplicate column, a column equal to the input key,
    #    a constant column, varying threads; two versions without factor group.
    c = ds[ds.version.isin(["529e277", "301fcf6"])]
    c = c[c.test_sequence_name.isin(sorted(set(c.test_sequence_name))[:3])]
    c = c[c.seed.isin(sorted(set(c.seed))[:12])]
    # The newest version has >= 200 runs: fitted, and calibrated in the fit.
    c = pd.concat(
        [
            c[c.version == "529e277"].sample(240, random_state=3),
            c[c.version == "301fcf6"].sample(90, random_state=3),
        ]
    ).sample(frac=1.0, random_state=4)
    copts = {
        "factor_group": False,
        "extra": lambda r: [
            ["k_copy", "k=" + str(r["k"])],
            ["seed_wc", f"{r.test_sequence_name}/{int(r.seed)}"],
            ["constant", "x"],
        ],
        "threads": lambda r: 1 + int(r.seed) % 3,
    }
    rows = list(c.iterrows())
    recs = [to_record(r, i, fs, copts, rng) for i, (_, r) in enumerate(rows[:300])]
    queries = [
        to_record(r, 3000 + i, fs, copts, rng) for i, (_, r) in enumerate(rows[300:])
    ]
    write_fixture(out, "columns", recs, [], queries)


if __name__ == "__main__":
    main()
