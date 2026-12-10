"""Reference implementation of the sls-predict model (plan §5.1), in numpy.

This is the executable specification that the Rust crate `sls-predict` must
reproduce exactly (`crates/sls-predict/tests/parity.rs`). It works on single
records (one partial residual per record), while the Rust code works on
two-level sufficient statistics (cells and parameter sets); agreement within
1e-9 therefore also checks the two-level bookkeeping.

Input: history records (`sls-history` lines, as dicts). Per rule and target
(log wall seconds, log peak RSS bytes):

    y = mu + sum(blocks) + noise

Blocks, in sweep order: one per kept parameter column (main effects), one per
pair of kept columns (lexicographic), `u` (parameter set); then, if the rule
has an input key, `b` (input), `c` (input x factor group), `d` (input x
parameter set); then `v` (version x factor group).

Usage as a script: `model.py <records.jsonl> [<observed.jsonl>] <queries.jsonl>`
prints the predictions as JSON (fixed 50 sweeps).
"""

from __future__ import annotations

import json
import math
import sys
from statistics import NormalDist
from typing import Any

import numpy as np

TIME_FLOOR_S = 0.01  # y_time = ln(max(wall_s, 0.01))
MEM_FLOOR_BYTES = 1024.0  # y_mem = ln(max(peak_rss_bytes, 1024))
SIGMA2_FLOOR = 0.05
TAU2_MIN = 1e-4
TAU2_SINGLE_LEVEL = 1e-2
TAU2_V_MIN = 0.25
CALIBRATION_TAU2_MIN = 1e-3
HETEROGENEITY_MIN_N = 10
CALIBRATION_TOL = 1e-6
CALIBRATION_MAX_ROUNDS = 500
WITHIN_DF_MIN = 100
CONVERGENCE_TOL = 1e-8
MAX_SWEEPS = 200
YOUNG_VERSION_RUNS = 200
ALL_CENSORED_CAP = 2.0
MILLS_ASYMPTOTIC_FROM = 35.0
TARGETS = ("time", "mem")
#: Prior variance of a never-seen parameter value, per target (at least the
#: block's tau2; Sebastian, 2026-12-08; sls-predict TAU2_UNSEEN_VALUE).
TAU2_UNSEEN_VALUE = {"time": 2.5, "mem": 1.0}


# --------------------------------------------------------------------- helpers
def mills(alpha: float) -> float:
    """Inverse Mills ratio phi(a) / (1 - Phi(a)) of the standard normal."""
    if alpha < MILLS_ASYMPTOTIC_FROM:
        pdf = math.exp(-0.5 * alpha * alpha) / math.sqrt(2.0 * math.pi)
        sf = 0.5 * math.erfc(alpha / math.sqrt(2.0))
        return pdf / sf
    a2 = alpha * alpha
    return alpha * (1.0 + 1.0 / a2 - 2.0 / (a2 * a2) + 10.0 / (a2 * a2 * a2))


def truncated_variance(alpha: float) -> float:
    """Var[Z | Z > alpha] for Z ~ N(0, 1)."""
    if alpha < MILLS_ASYMPTOTIC_FROM:
        lam = mills(alpha)
        return max(0.0, 1.0 + alpha * lam - lam * lam)
    return 1.0 / (alpha * alpha)


def z_of(q: float) -> float:
    return NormalDist().inv_cdf(q)


def target_values(rec: dict[str, Any]) -> dict[str, tuple[float, bool]] | None:
    """(y or censoring bound, censored) per target; None: not used (error)."""
    outcome = rec["outcome"]
    if outcome == "error":
        return None
    wall = max(float(rec["wall_s"]), TIME_FLOOR_S)
    peak = max(float(rec["peak_rss_bytes"]), MEM_FLOOR_BYTES)
    if outcome == "ok":
        return {"time": (math.log(wall), False), "mem": (math.log(peak), False)}
    if outcome == "time_limit":
        bound = max(wall, float(rec["time_limit_s"]))
        return {"time": (math.log(bound), True), "mem": (math.log(peak), True)}
    if outcome == "mem_limit" or (
        outcome == "oom_killed" and peak >= float(rec["mem_limit_bytes"])
    ):
        bound = max(peak, float(rec["mem_limit_bytes"]))
        return {"time": (math.log(wall), True), "mem": (math.log(bound), True)}
    if outcome == "oom_killed":  # below its own limit: no memory observation
        return {"time": (math.log(wall), True), "mem": (math.nan, False)}
    if outcome == "interrupted":
        return {"time": (math.log(wall), True), "mem": (math.log(peak), True)}
    raise ValueError(outcome)


def version_key(rec: dict[str, Any]) -> tuple[str, str]:
    return (rec.get("factor_group") or "", rec["version_hash"])


def young_versions(
    recs: list[dict[str, Any]], first_seen: dict[str, float]
) -> set[tuple[str, str]]:
    """The newest version (first seen, then hash) of each factor group with
    older versions, while it has fewer than YOUNG_VERSION_RUNS runs: held
    out of the fit and calibrated instead (eval §6)."""
    counts: dict[tuple[str, str], int] = {}
    for r in recs:
        counts[version_key(r)] = counts.get(version_key(r), 0) + 1
    groups: dict[str, list[tuple[float, str]]] = {}
    for g, h in counts:
        groups.setdefault(g, []).append((first_seen[h], h))
    young = set()
    for g, vs in groups.items():
        newest = max(vs)[1]
        if len(vs) >= 2 and counts[(g, newest)] < YOUNG_VERSION_RUNS:
            young.add((g, newest))
    return young


def column_values(rec: dict[str, Any]) -> dict[str, str]:
    out = {"w:" + k: v for k, v in rec["wildcards"]}
    out.update({"p:" + k: v for k, v in rec["params"]})
    out["threads"] = str(rec["threads"])
    return out


def column_names(records: list[dict[str, Any]]) -> list[str]:
    """Wildcards (first appearance), then params, then threads."""
    names: list[str] = []
    for kind, prefix in (("wildcards", "w:"), ("params", "p:")):
        for rec in records:
            for k, _ in rec[kind]:
                if prefix + k not in names:
                    names.append(prefix + k)
    names.append("threads")
    return names


def encode(keys: list[Any]) -> tuple[np.ndarray, dict[Any, int]]:
    """Dense codes by first appearance."""
    index: dict[Any, int] = {}
    codes = np.empty(len(keys), dtype=np.int64)
    for i, k in enumerate(keys):
        codes[i] = index.setdefault(k, len(index))
    return codes, index


def same_partition(a: np.ndarray, b: np.ndarray) -> bool:
    na, nb = len(set(a.tolist())), len(set(b.tolist()))
    nab = len(set(zip(a.tolist(), b.tolist(), strict=True)))
    return na == nb == nab


def pv_of(tau2: float, sigma2: float, n: np.ndarray) -> np.ndarray:
    """Posterior variance of a seen level: tau2 sigma2 / (n tau2 + sigma2)."""
    return tau2 * sigma2 / (n * tau2 + sigma2)


# ----------------------------------------------------------------------- model
class Block:
    def __init__(self, name: str, keys: list[Any]) -> None:
        self.name = name
        self.levels, self.index = encode(keys)
        self.n = np.bincount(self.levels).astype(float)


class Model:
    def __init__(self, records: list[dict[str, Any]]) -> None:  # noqa: PLR0915
        recs = []
        vals = []
        for rec in records:
            tv = target_values(rec)
            if tv is not None:
                recs.append(rec)
                vals.append(tv)
        if not recs:
            raise ValueError("no usable records")
        self.has_input = any(r.get("input_key") is not None for r in recs)
        first_seen: dict[str, float] = {}
        for r in recs:
            h = r["version_hash"]
            first_seen[h] = min(
                first_seen.get(h, math.inf), float(r["version_first_seen"])
            )
        self.first_seen = first_seen
        young = young_versions(recs, first_seen)
        self.held = [r for r in recs if version_key(r) in young]
        keep = [version_key(r) not in young for r in recs]
        vals = [v for v, k in zip(vals, keep, strict=True) if k]
        recs = [r for r, k in zip(recs, keep, strict=True) if k]
        self.records = recs
        names = column_names(recs)
        cv = [column_values(r) for r in recs]
        raw = {c: [v.get(c, "") for v in cv] for c in names}
        inputs = [r.get("input_key") or "" for r in recs]
        fgs = [r.get("factor_group") or "" for r in recs]
        versions = [r["version_hash"] for r in recs]
        input_codes, _ = encode(inputs)
        kept: list[str] = []
        kept_codes: list[np.ndarray] = []
        # Not kept but watched for never-seen values: constant and duplicate
        # columns (not the ones nested in the input).
        others: dict[str, set[str]] = {}
        for c in names:
            codes, _ = encode(raw[c])
            if len(set(codes.tolist())) <= 1:
                others[c] = set(raw[c])
                continue
            if self.has_input and same_partition(codes, input_codes):
                continue
            if any(same_partition(codes, k) for k in kept_codes):
                others[c] = set(raw[c])
                continue
            kept.append(c)
            kept_codes.append(codes)
        self.columns = kept
        self.other_columns = others
        ps = [tuple(raw[c][i] for c in kept) for i in range(len(recs))]
        blocks = [Block("main:" + c, raw[c]) for c in kept]
        for j in range(len(kept)):
            for k in range(j + 1, len(kept)):
                keys = list(zip(raw[kept[j]], raw[kept[k]], strict=True))
                blocks.append(Block(f"pair:{kept[j]}&{kept[k]}", keys))
        blocks.append(Block("u", ps))
        if self.has_input:
            blocks.append(Block("b", inputs))
            blocks.append(Block("c", list(zip(inputs, fgs, strict=True))))
            blocks.append(Block("d", list(zip(inputs, ps, strict=True))))
        blocks.append(Block("v", list(zip(versions, fgs, strict=True))))
        self.blocks = blocks
        self.vblock = len(blocks) - 1
        self.cells, _ = encode(list(zip(ps, inputs, versions, fgs, strict=True)))
        self.y0 = {t: np.array([v[t][0] for v in vals]) for t in TARGETS}
        self.cens = {t: np.array([v[t][1] for v in vals]) for t in TARGETS}
        overheads = [float(r["overhead_s"]) for r in records]
        self.overhead_mean = float(np.mean(overheads))
        self.fit: dict[str, dict[str, Any]] = {}
        self.calibration: dict[str, dict[Any, list[tuple[float, float]]]] = {}

    # ---------------------------------------------------------------- fitting
    def fit_target(self, t: str, sweeps: int | None) -> None:  # noqa: PLR0912, PLR0915
        # A run without an observation of this target (y nan) has weight 0.
        w = ~np.isnan(self.y0[t])
        nw = float(w.sum())
        y = np.where(w, self.y0[t], 0.0)
        cens = self.cens[t]
        bound = self.y0[t][cens]
        mu = float(y[w].mean()) if nw > 0 else 0.0
        bn = [
            np.bincount(b.levels, weights=w.astype(float), minlength=len(b.n))
            for b in self.blocks
        ]
        eff = [np.zeros(len(b.n)) for b in self.blocks]
        tau2 = [0.0 for _ in self.blocks]
        sigma2 = max(SIGMA2_FLOOR, float(y[w].var()) if nw > 0 else 0.0)
        total = np.zeros(len(y))
        ncell = np.bincount(self.cells, weights=w.astype(float))
        df = float(np.sum(ncell[ncell > 0] - 1.0))
        exact_cells = set(self.cells[w & ~cens].tolist())
        capped_cell = np.array(
            [c not in exact_cells for c in self.cells[cens]], dtype=bool
        )
        extra = np.zeros(len(y))  # Var[y | y > bound] of imputed runs (EM)
        done = 0
        for _ in range(sweeps if sweeps is not None else MAX_SWEEPS):
            if nw == 0:
                break
            old_mu, old_eff = mu, [e.copy() for e in eff]
            # 1. impute the censored records
            if cens.any():
                var = np.full(len(y), sigma2)
                for b, n, tb in zip(self.blocks, bn, tau2, strict=True):
                    var += pv_of(tb, sigma2, n)[b.levels]
                f = (mu + total)[cens]
                sd = np.sqrt(var[cens])
                alpha = (bound - f) / sd
                imp = f + sd * np.array([mills(a) for a in alpha])
                ex = var[cens] * np.array([truncated_variance(a) for a in alpha])
                # cells without an exact run: cap at max(2 x bound, fitted)
                cap = np.maximum(bound + math.log(ALL_CENSORED_CAP), f)
                hit = capped_cell & (imp > cap)
                imp = np.where(hit, cap, imp)
                y[cens] = imp
                extra[cens] = ex
            # 2. the intercept
            mu = float(np.sum(w * (y - total)) / nw)
            # 3./4. the blocks in order
            for i, b in enumerate(self.blocks):
                own = eff[i][b.levels]
                partial = w * (y - mu - (total - own))
                s = np.bincount(b.levels, weights=partial, minlength=len(b.n))
                n = bn[i]
                seen = n > 0
                m = s[seen] / n[seen]
                if seen.sum() <= 1:
                    tau2[i] = TAU2_SINGLE_LEVEL
                else:
                    tau2[i] = max(
                        float(np.var(m, ddof=1) - np.mean(sigma2 / n[seen])), TAU2_MIN
                    )
                eff[i] = s / (n + sigma2 / tau2[i])
                total = total + eff[i][b.levels] - own
            # 4b. recentring: each block's mean effect (levels with runs)
            #     moves into mu; fitted values do not change
            for i in range(len(self.blocks)):
                seen = bn[i] > 0
                if seen.any():
                    m_b = float(eff[i][seen].mean())
                    eff[i] = np.where(seen, eff[i] - m_b, eff[i])
                    mu += m_b
                    total = total - m_b * seen[self.blocks[i].levels]
            # 5. the noise variance (with the conditional variances of the
            #    imputed runs)
            if df >= WITHIN_DF_MIN:
                # E[sum of squares around the cell mean]: of a cell of n
                # runs, (n - 1)/n of the conditional variances
                cm = np.bincount(self.cells, weights=w * y) / np.maximum(ncell, 1.0)
                ss = float(np.sum(w * (y - cm[self.cells]) ** 2))
                within = (ncell - 1.0) / np.maximum(ncell, 1.0)
                s2 = (ss + float(np.sum(extra * within[self.cells]))) / df
            else:
                r = (y - mu - total)[w]
                s2 = float(np.var(r)) + float(extra.sum()) / nw
            sigma2 = max(SIGMA2_FLOOR, s2)
            done += 1
            delta = abs(mu - old_mu)
            for e, o in zip(eff, old_eff, strict=True):
                delta = max(delta, float(np.max(np.abs(e - o))))
            if sweeps is None and delta < CONVERGENCE_TOL:
                break
        self.fit[t] = {
            "mu": mu,
            "eff": eff,
            "tau2": tau2,
            "sigma2": sigma2,
            "y": y,
            "total": total,
            "sweeps": done,
            "n": bn,
            "w": w,
        }
        self._version_prior(t)
        self._calibrate_after_fit(t)

    def fit_all(self, sweeps: int | None = None) -> None:
        for t in TARGETS:
            self.fit_target(t, sweeps)
        # Young versions calibrate against the model fitted without them.
        self.observe(self.held)

    def _version_prior(self, t: str) -> None:
        vb = self.blocks[self.vblock]
        eff = self.fit[t]["eff"][self.vblock]
        by_group: dict[str, list[tuple[float, str, float]]] = {}
        for (h, g), lev in vb.index.items():
            by_group.setdefault(g, []).append((self.first_seen[h], h, float(eff[lev])))
        diffs: list[float] = []
        for group in by_group.values():
            vs = sorted(group)
            diffs += [vs[i + 1][2] - vs[i][2] for i in range(len(vs) - 1)]
        msd = float(np.mean(np.square(diffs))) if diffs else 0.0
        self.fit[t]["tau2_v"] = max(msd, TAU2_V_MIN)
        self.fit[t]["by_group"] = by_group

    def _calibrate_after_fit(self, t: str) -> None:
        """The newest version of each factor group with >= 2 versions (eval §6)."""
        fit = self.fit[t]
        vb = self.blocks[self.vblock]
        cal: dict[Any, list[tuple[float, float]]] = {}
        var_wo_v = np.full(len(fit["y"]), fit["sigma2"])
        for i, b in enumerate(self.blocks):
            if i != self.vblock:
                var_wo_v += pv_of(fit["tau2"][i], fit["sigma2"], fit["n"][i])[b.levels]
        fitted_wo_v = fit["mu"] + fit["total"] - fit["eff"][self.vblock][vb.levels]
        for g, vs in fit["by_group"].items():
            if len(vs) < 2:
                continue
            h = sorted(vs)[-1][1]
            lev = vb.index[(h, g)]
            sel = (vb.levels == lev) & fit["w"]
            r = fit["y"][sel] - fitted_wo_v[sel]
            # in-fit runs are imputed by the fit: exact here
            cal[(h, g)] = [
                (ri, vi, False)
                for ri, vi in zip(r.tolist(), var_wo_v[sel].tolist(), strict=True)
            ]
        self.calibration[t] = cal

    # ------------------------------------------------------------- predicting
    def _levels(self, rec: dict[str, Any]) -> list[int | None]:
        cv = column_values(rec)
        vals = [cv.get(c, "") for c in self.columns]
        inp = rec.get("input_key") or ""
        fg = rec.get("factor_group") or ""
        ps = tuple(vals)
        keys: list[Any] = list(vals)
        for j in range(len(vals)):
            for k in range(j + 1, len(vals)):
                keys.append((vals[j], vals[k]))
        keys.append(ps)
        if self.has_input:
            keys += [inp, (inp, fg), (inp, ps)]
        keys.append((rec["version_hash"], fg))
        return [b.index.get(k) for b, k in zip(self.blocks, keys, strict=True)]

    def _without_v(self, t: str, levels: list[int | None]) -> tuple[float, float]:
        fit = self.fit[t]
        mu, var = fit["mu"], fit["sigma2"]
        for i in range(len(self.blocks)):
            if i == self.vblock:
                continue
            lev = levels[i]
            if lev is None:
                var += fit["tau2"][i]
            else:
                mu += float(fit["eff"][i][lev])
                var += float(
                    pv_of(fit["tau2"][i], fit["sigma2"], fit["n"][i][lev : lev + 1])[0]
                )
        return mu, var

    def _calibration_from(
        self, t: str, r: np.ndarray, expected: np.ndarray, extra_sq: float
    ) -> tuple[float, float]:
        """(shift, variance) from residuals r; extra_sq is added to sum(r^2)
        (the conditional variances of imputed runs)."""
        fit = self.fit[t]
        n = len(r)
        if n == 0:
            return 0.0, fit["tau2_v"]
        tau2 = max(fit["tau2_v"], CALIBRATION_TAU2_MIN)
        sigma2 = fit["sigma2"]
        mean = float(r.mean())
        w = n * tau2 / (n * tau2 + sigma2)
        delta = w * mean
        dv = float(tau2 * sigma2 / (n * tau2 + sigma2))
        extra = 0.0
        if n >= HETEROGENEITY_MIN_N:
            m2 = (float(np.sum(r * r)) + extra_sq) / n
            spread = m2 - 2.0 * delta * mean + delta * delta
            extra = max(0.0, spread - float(expected.mean()))
        return delta, dv + extra

    def calibration_state(self, t: str, key: Any) -> tuple[float, float]:
        """eval §6; censored runs (residual bounds) are imputed by EM under
        N(delta, expected + var) of the current state: E[r | r > b] into the
        sum, its square plus Var[r | r > b] into the sum of squares; from the
        prior until |d delta| < CALIBRATION_TOL, at most
        CALIBRATION_MAX_ROUNDS rounds."""
        entries = self.calibration[t].get(key, [])
        r = np.array([e[0] for e in entries], dtype=float)
        expected = np.array([e[1] for e in entries], dtype=float)
        cens = np.array([e[2] for e in entries], dtype=bool)
        if not cens.any():
            return self._calibration_from(t, r, expected, 0.0)
        delta, var = 0.0, self.fit[t]["tau2_v"]
        for _ in range(CALIBRATION_MAX_ROUNDS):
            imp = r.copy()
            extra_sq = 0.0
            for i in np.nonzero(cens)[0]:
                s2 = expected[i] + var
                sd = math.sqrt(s2)
                a = (r[i] - delta) / sd
                imp[i] = delta + sd * mills(a)
                extra_sq += s2 * truncated_variance(a)
            d, v = self._calibration_from(t, imp, expected, extra_sq)
            done = abs(d - delta) < CALIBRATION_TOL
            delta, var = d, v
            if done:
                break
        return delta, var

    def observe(self, records: list[dict[str, Any]]) -> None:
        """New records between fits: they update the calibration of a version
        level that is calibrated or not in the fit."""
        vb = self.blocks[self.vblock]
        for rec in records:
            tv = target_values(rec)
            if tv is None:
                continue
            key = (rec["version_hash"], rec.get("factor_group") or "")
            levels = self._levels(rec)
            for t in TARGETS:
                cal = self.calibration[t]
                if key in vb.index and key not in cal:
                    continue
                y, censored = tv[t]
                if math.isnan(y):  # no observation of this target
                    continue
                mu, var = self._without_v(t, levels)
                cal.setdefault(key, []).append((y - mu, var, censored))

    def predict(self, rec: dict[str, Any]) -> dict[str, dict[str, float]]:
        levels = self._levels(rec)
        key = (rec["version_hash"], rec.get("factor_group") or "")
        out = {}
        cv = column_values(rec)
        other_unseen = sum(
            1 for c, seen in self.other_columns.items() if cv.get(c, "") not in seen
        )
        k = len(self.columns)
        for t in TARGETS:
            fit = self.fit[t]
            mu, var = self._without_v(t, levels)
            floor = TAU2_UNSEEN_VALUE[t]
            for i in range(k):
                if levels[i] is None:
                    var += max(floor - fit["tau2"][i], 0.0)
            var += other_unseen * floor
            lev = levels[self.vblock]
            if key in self.calibration[t]:
                d, dv = self.calibration_state(t, key)
                mu, var = mu + d, var + dv
            elif lev is not None:
                n = fit["n"][self.vblock][lev : lev + 1]
                mu += float(fit["eff"][self.vblock][lev])
                var += float(pv_of(fit["tau2"][self.vblock], fit["sigma2"], n)[0])
            else:
                var += fit["tau2_v"]
            out[t] = {"mu": mu, "sd": math.sqrt(var)}
        return out

    def internals(self) -> dict[str, Any]:
        return {
            "columns": self.columns,
            "blocks": [b.name for b in self.blocks],
            "overhead_mean": self.overhead_mean,
            "targets": {
                t: {
                    "mu": self.fit[t]["mu"],
                    "sigma2": self.fit[t]["sigma2"],
                    "tau2": self.fit[t]["tau2"],
                    "tau2_v": self.fit[t]["tau2_v"],
                    "sweeps": self.fit[t]["sweeps"],
                }
                for t in TARGETS
            },
        }


def read_jsonl(path: str) -> list[dict[str, Any]]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main(argv: list[str]) -> None:
    records = read_jsonl(argv[1])
    observed = read_jsonl(argv[2]) if len(argv) > 3 else []
    queries = read_jsonl(argv[-1])
    model = Model(records)
    model.fit_all(sweeps=50)
    model.observe(observed)
    json.dump([model.predict(q) for q in queries], sys.stdout, indent=1)


if __name__ == "__main__":
    main(sys.argv)
