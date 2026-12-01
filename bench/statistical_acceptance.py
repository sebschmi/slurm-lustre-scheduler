"""One-sided statistical acceptance of sls-predict against hier_gauss (plan §5.1
Validation, R13, S17). A LOCAL benchmark, not run in CI: it needs the
evaluation dataset and the evaluation scripts.

usage:
  statistical_acceptance.py --eval-dir DIR --binary PATH [--out DIR] [--refit]

  --eval-dir  the evaluation task dir with data/{dataset.parquet,
              sacct_jobs.csv} and scripts/{models.py,simulate.py}
  --binary    the eval_predict example of sls-predict
              (cargo build --release -p sls-predict --example eval_predict)
  --refit     calibration runs are refit into the model instead of observed

Python: numpy, pandas, pyarrow, scipy, scikit-learn.

Scenarios (as evaluate.py): new input and new param set (5-fold grouped CV on
the turso tree runs), and the version scenarios sacct v1102 -> v1106,
v1102+v1106 -> v1109, CSV -> A* v1112, CSV -> chain, with the version factor
calibrated from n = 20 random first runs. Pinned simulation settings: F = 0.5,
x2 on the failed limit, floors 60 s / 0.25 GB, q_time 0.99, q_mem 0.8.

Criteria:
  - coverage >= hier_gauss - 0.03 at q 0.99 (time) and 0.8 (memory), per
    scenario;
  - geometric mean of the blocked core-hour overhead over the scenarios
    (CSV -> A* excluded: too small) <= 1.10 x hier_gauss's.
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.model_selection import GroupKFold

Q_T, Q_M, N_CAL, SEED = 0.99, 0.8, 20, 1


def load(eval_dir: str):  # type: ignore[no-untyped-def]
    sys.path.insert(0, os.path.join(eval_dir, "scripts"))
    os.environ.setdefault("F_OOM", "0.5")
    import models  # type: ignore[import-not-found]
    import simulate  # type: ignore[import-not-found]

    assert simulate.F_OOM == 0.5
    return models, simulate


def prep(df: pd.DataFrame, params: list[str]) -> pd.DataFrame:
    """evaluate.py's prep without the input features."""
    df = df.copy()
    df["dataset"] = df["test_sequence_name"]
    df["input"] = df["test_sequence_name"] + "#" + df["seed"].astype(int).astype(str)
    for c in params:
        if c not in df:
            df[c] = ""
        df[c] = df[c].fillna("").astype(str)
    df["y_t"] = np.log(np.maximum(df["runtime_s"].astype(float), 0.01))
    df["y_m"] = np.log(np.maximum(df["mem_kb"].astype(float), 1.0))
    return df.reset_index(drop=True)


def load_sacct(path: str, params: list[str]) -> pd.DataFrame:
    """evaluate.py's load_sacct."""
    dt = ["length", "seed", "k", "max_anchor_mutations", "max_chaining_successors",
          "max_exact_cost_function_cost", "cost_limit", "memory_limit", "window"]
    s = pd.read_csv(path, low_memory=False, dtype={c: str for c in dt})
    s = s[(s.rule == "tsalign") & (s["0_state"] == "COMPLETED") & s["0_maxrss_mb"].notna()
          & (s.no_ts == "no")].copy()
    builds = [("2026-11-02T10:20:56", "v1102"), ("2026-11-06T10:21:51", "v1106"),
              ("2026-11-09T09:45:48", "v1109"), ("2026-11-12T13:53:40", "v1112")]
    s["version"] = "pre"
    for b, v in builds:
        s.loc[s.start.astype(str) >= b, "version"] = v
    s["mtime"] = pd.to_datetime(s.end)
    s["rq_range"] = s["window"]
    s["runtime_s"] = s["0_elapsed"].clip(lower=1)
    s["mem_kb"] = s["0_maxrss_mb"] * 1024
    s["source"] = "sacct"
    return prep(s, params)


def calibrate(pred: dict, te: pd.DataFrame, idx: np.ndarray, prior: dict) -> dict:  # type: ignore[type-arg]
    """evaluate.py's calibrate (with the heterogeneity term)."""
    out = {}
    for y in ("y_t", "y_m"):
        mu, sd = pred[y]
        r = te[y].values[idx] - mu[idx]
        sigma2 = prior[y]["sigma2"]
        tau2 = max(prior[y]["tau2_v"], 1e-3)
        n = len(r)
        w = n * tau2 / (n * tau2 + sigma2)
        delta = float(w * r.mean())
        dv = float(tau2 * sigma2 / (n * tau2 + sigma2))
        extra = 0.0
        if n >= 10:
            expected = np.mean(sd[idx] ** 2 - tau2)
            extra = max(0.0, float(np.mean((r - delta) ** 2)) - expected)
        out[y] = (delta, dv + extra)
    return out


def to_csv(df: pd.DataFrame, params: list[str], first_seen: dict, path: str) -> None:  # type: ignore[type-arg]
    out = pd.DataFrame({
        "rule": df["rule"].values,
        "version_hash": df["version"].astype(str).values,
        "version_first_seen": df["version"].astype(str).map(first_seen).values,
        "factor_group": df["alignment_method"].fillna("").astype(str).values,
        "input_key": df["input"].values,
        "wall_s": df["runtime_s"].astype(float).values,
        "peak_rss_bytes": np.round(df["mem_kb"].astype(float).values * 1024).astype(np.int64),
    })
    for p in params:
        if p != "rule":
            out["wildcard:" + p] = df[p].values
    out.to_csv(path, index=False)


class Rust:
    def __init__(self, binary: str, tmp: str, params: list[str], first_seen: dict, refit: bool) -> None:  # type: ignore[type-arg]
        self.binary, self.tmp, self.params, self.fs, self.refit = binary, tmp, params, first_seen, refit

    def predict(self, tr: pd.DataFrame, cal: pd.DataFrame | None, te: pd.DataFrame) -> dict:  # type: ignore[type-arg]
        paths = [os.path.join(self.tmp, n) for n in ("train.csv", "calib.csv", "test.csv")]
        to_csv(tr, self.params, self.fs, paths[0])
        if cal is None:
            paths[1] = "-"
        else:
            to_csv(cal, self.params, self.fs, paths[1])
        to_csv(te, self.params, self.fs, paths[2])
        cmd = [self.binary, *paths] + (["--refit"] if self.refit else [])
        res = subprocess.run(cmd, check=True, capture_output=True, text=True)
        rows = [line.split(",") for line in res.stdout.strip().split("\n")[1:]]
        a = np.array(rows, dtype=float)
        # bytes -> kB on the log scale (evaluate.py's y_m is log kB)
        return {"y_t": (a[:, 0], a[:, 1]), "y_m": (a[:, 2] - math.log(1024.0), a[:, 3])}


def score(te: pd.DataFrame, pred: dict, simulate) -> dict:  # type: ignore[no-untyped-def, type-arg]
    lt = pred["y_t"][0] + norm.ppf(Q_T) * pred["y_t"][1]
    lm = pred["y_m"][0] + norm.ppf(Q_M) * pred["y_m"][1]
    T = np.exp(te.y_t.values)
    M = np.exp(te.y_m.values) / 1024**2
    s = simulate.simulate(T, M, np.exp(lt), np.exp(lm) / 1024**2, None, None, "x2")
    return {"cov_t": float(np.mean(te.y_t.values <= lt)), "cov_m": float(np.mean(te.y_m.values <= lm)),
            "blocked": s["blocked_core_h"], "ideal": s["ideal_core_h"], "n": len(te)}


def main() -> None:  # noqa: PLR0915
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-dir", required=True)
    ap.add_argument("--binary", required=True)
    ap.add_argument("--out", default=".")
    ap.add_argument("--refit", action="store_true")
    args = ap.parse_args()
    models, simulate = load(args.eval_dir)
    params = models.PARAMS
    tmp = os.path.join(args.out, "tmp")
    os.makedirs(tmp, exist_ok=True)
    ds = pd.read_parquet(os.path.join(args.eval_dir, "data", "dataset.parquet"))
    sac = load_sacct(os.path.join(args.eval_dir, "data", "sacct_jobs.csv"), params)
    first_seen = {str(v): g.mtime.min().timestamp() for v, g in pd.concat([ds, sac]).groupby("version")}
    rust = Rust(args.binary, tmp, params, first_seen, args.refit)
    rng = np.random.default_rng(SEED)
    rows = []

    tree = prep(ds[ds.source == "turso_tree"], params)
    for name, groups in (("new_input", lambda d: d["input"]),
                         ("new_paramset", lambda d: models.param_key(d))):
        g = groups(tree)
        for f, (tri, tei) in enumerate(GroupKFold(n_splits=5).split(tree, groups=g)):
            tr, te = tree.iloc[tri].reset_index(drop=True), tree.iloc[tei].reset_index(drop=True)
            hm = models.Hier().fit(tr)
            rows.append({"scenario": name, "fold": f, "method": "hier_gauss", **score(te, hm.predict(te), simulate)})
            rows.append({"scenario": name, "fold": f, "method": "sls_predict", **score(te, rust.predict(tr, None, te), simulate)})
            print(name, f, flush=True)

    tsa = tree[tree.rule == "tsalign"].reset_index(drop=True)
    sac_a = sac[sac.alignment_method == "a-star-template-switch"]
    old = prep(ds[ds.source.str.startswith("dx3_csv")], params)
    keep = set(models.param_key(old))
    versions = [
        ("v1102->v1106", sac_a[sac_a.version == "v1102"], sac_a[sac_a.version == "v1106"]),
        ("v1102+06->v1109", sac_a[sac_a.version.isin(["v1102", "v1106"])], sac_a[sac_a.version == "v1109"]),
    ]
    for meth, label in (("a-star-template-switch", "csv->A*"), ("a-star-chain-ts", "csv->chain")):
        bn = tsa[(tsa.alignment_config == "bench") & (tsa.alignment_method == meth)]
        bn = bn[models.param_key(bn).isin(keep)]
        versions.append((label, old[old.alignment_method == meth], bn))
    for name, train, test in versions:
        train, test = train.reset_index(drop=True), test.reset_index(drop=True)
        hm = models.Hier().fit(train)
        prior = {y: hm.m[y] for y in ("y_t", "y_m")}
        pred0 = hm.predict(test, version_offset={y: (0.0, prior[y]["tau2_v"]) for y in ("y_t", "y_m")})
        idx = rng.permutation(len(test))[:N_CAL]
        vo = calibrate(pred0, test, idx, prior)
        rows.append({"scenario": name, "fold": 0, "method": "hier_gauss",
                     **score(test, hm.predict(test, version_offset=vo), simulate)})
        rows.append({"scenario": name, "fold": 0, "method": "sls_predict",
                     **score(test, rust.predict(train, test.iloc[idx], test), simulate)})
        print(name, flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "acceptance_rows.csv"), index=False)
    agg = df.groupby(["scenario", "method"]).agg(cov_t=("cov_t", "mean"), cov_m=("cov_m", "mean"),
                                                 blocked=("blocked", "sum"), ideal=("ideal", "sum"),
                                                 n=("n", "sum")).reset_index()
    agg["overhead"] = agg.blocked / agg.ideal
    piv = agg.pivot(index="scenario", columns="method")
    ok = True
    lines = [f"q_time {Q_T}, q_mem {Q_M}, n_cal {N_CAL}, F 0.5, x2, refit={args.refit}", "",
             "| scenario | runs | cov_t hier | cov_t sls | cov_m hier | cov_m sls | overhead hier | overhead sls | coverage ok |",
             "|---|---|---|---|---|---|---|---|---|"]
    for scen in piv.index:
        r = piv.loc[scen]
        cov_ok = (r.cov_t.sls_predict >= r.cov_t.hier_gauss - 0.03) and (r.cov_m.sls_predict >= r.cov_m.hier_gauss - 0.03)
        ok &= bool(cov_ok)
        lines.append(f"| {scen} | {int(r.n.sls_predict)} | {r.cov_t.hier_gauss:.3f} | {r.cov_t.sls_predict:.3f} | "
                     f"{r.cov_m.hier_gauss:.3f} | {r.cov_m.sls_predict:.3f} | {r.overhead.hier_gauss:.3f} | "
                     f"{r.overhead.sls_predict:.3f} | {'yes' if cov_ok else 'NO'} |")
    sel = [s for s in piv.index if s != "csv->A*"]
    gh = float(np.exp(np.mean(np.log(piv.loc[sel].overhead.hier_gauss))))
    gs = float(np.exp(np.mean(np.log(piv.loc[sel].overhead.sls_predict))))
    ok &= gs <= 1.10 * gh
    lines += ["", f"geometric mean overhead (without csv->A*): hier_gauss {gh:.3f}, sls_predict {gs:.3f}, "
              f"ratio {gs / gh:.3f} (limit 1.10)", "", "RESULT: " + ("PASS" if ok else "FAIL")]
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(args.out, "acceptance.md"), "w") as f:
        f.write(text + "\n")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
