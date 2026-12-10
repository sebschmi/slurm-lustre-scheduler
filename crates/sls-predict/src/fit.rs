//! Fitting (plan §5.1): Gauss–Seidel backfitting of shrunk group means on
//! two-level sufficient statistics.
//!
//! - **Level 1, cells** (param set, input, version, factor group): the
//!   number of runs and the sums of y − s and (y − s)² around a per-cell
//!   shift s (the cell's first value), for numerical stability. Censored
//!   runs are kept per run and re-imputed at the start of every sweep.
//! - **Level 2, param sets:** the main, pair and `u` blocks depend only on
//!   the param set, so they are updated from per-param-set residual sums,
//!   kept current after every block (O(param sets) per block).
//! - The `b`, `c`, `d`, `v` blocks are updated from per-cell residual sums,
//!   kept current after every block (O(cells) per block).

use std::collections::HashMap;

use crate::data::{HistoryData, Target};
use crate::model::{
    seen_variance, BlockFit, Calibration, CensoredCell, Dict, Levels, RuleModel, TargetFit,
};
use crate::special::{inverse_mills, truncated_variance};

pub const SIGMA2_FLOOR: f64 = 0.05;
pub const TAU2_MIN: f64 = 1e-4;
pub const TAU2_SINGLE_LEVEL: f64 = 1e-2;
pub const TAU2_V_MIN: f64 = 0.25;
pub const WITHIN_DF_MIN: f64 = 100.0;
/// Convergence: max |change| of the fitted cell values (plan v9 §5.1).
pub const CONVERGENCE_TOL: f64 = 1e-6;
pub const MAX_SWEEPS: u32 = 200;
/// The newest version of a factor group is held out of the fit and only
/// calibrated (eval §6) while it has fewer runs than this [plan choice].
pub const YOUNG_VERSION_RUNS: usize = 200;

/// A cell whose runs of a target are all censored lets the likelihood grow
/// as its level rises, and EM drifts for as many sweeps as it is given.
/// There each imputed value is capped at max(this multiple of its bound
/// (one escalation step), the current fitted value): the fit converges and
/// does not depend on the sweep cap, and a weak bound far below the fit
/// (an early interruption) is not pulled down [plan choice]. A cap of 16
/// still drifted past 200 sweeps. Cells with an exact run are not capped.
pub const ALL_CENSORED_CAP: f64 = 2.0;

/// `run_cell` of a held-out run.
const HELD_OUT: u32 = u32::MAX;

/// How long to iterate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FitOptions {
    /// At most this many sweeps.
    pub max_sweeps: u32,
    /// Stop when no parameter moved by more than this in a sweep.
    pub tol: f64,
    /// Run exactly `max_sweeps` sweeps (for the parity test).
    pub fixed_sweeps: bool,
    /// Fit the two targets on two threads.
    pub parallel_targets: bool,
}

impl Default for FitOptions {
    fn default() -> Self {
        FitOptions {
            max_sweeps: MAX_SWEEPS,
            tol: CONVERGENCE_TOL,
            fixed_sweeps: false,
            parallel_targets: true,
        }
    }
}

impl FitOptions {
    /// Exactly `n` sweeps, no convergence test.
    pub fn fixed(n: u32) -> Self {
        FitOptions {
            max_sweeps: n,
            tol: 0.0,
            fixed_sweeps: true,
            parallel_targets: true,
        }
    }
}

/// The design: levels, param sets, cells and the block level of each.
struct Structure {
    levels: Levels,
    /// Per target, per param set: runs with an observation of the target.
    /// (All counts are per target: a run may lack one target, see
    /// `Obs::missing`.)
    ps_n: [Vec<f64>; 2],
    /// Per param-set block: the level of each param set; and runs per level.
    ps_blocks: Vec<Vec<u32>>,
    ps_block_n: [Vec<Vec<f64>>; 2],
    cell_ps: Vec<u32>,
    cell_n: [Vec<f64>; 2],
    /// Per cell block (`b`, `c`, `d`, `v`): the level of each cell; runs per level.
    cell_blocks: Vec<Vec<u32>>,
    cell_block_n: [Vec<Vec<f64>>; 2],
    /// Per run: its cell.
    run_cell: Vec<u32>,
    n: [f64; 2],
}

/// Whether two codings of the same units have the same partition.
fn same_partition(a: &[u32], b: &[u32]) -> bool {
    let distinct = |it: &mut dyn Iterator<Item = u64>| {
        let mut v: Vec<u64> = it.collect();
        v.sort_unstable();
        v.dedup();
        v.len()
    };
    let na = distinct(&mut a.iter().map(|&x| u64::from(x)));
    let nb = distinct(&mut b.iter().map(|&x| u64::from(x)));
    let nab = distinct(
        &mut a
            .iter()
            .zip(b)
            .map(|(&x, &y)| (u64::from(x) << 32) | u64::from(y)),
    );
    na == nb && nb == nab
}

fn n_distinct(a: &[u32]) -> usize {
    let mut v = a.to_vec();
    v.sort_unstable();
    v.dedup();
    v.len()
}

fn counts(levels: &[u32], weights: &[f64], n_levels: usize) -> Vec<f64> {
    let mut n = vec![0.0; n_levels];
    for (&l, &w) in levels.iter().zip(weights) {
        n[l as usize] += w;
    }
    n
}

impl Structure {
    fn build(data: &HistoryData, held_out: &[bool]) -> Structure {
        let names = data.column_names();
        let raw_values: Vec<Vec<u32>> = data.raw.iter().map(|r| data.column_values(r)).collect();
        let fitted = || {
            data.runs
                .iter()
                .zip(held_out)
                .filter(|(_, &h)| !h)
                .map(|(r, _)| r)
        };
        let mut present: Vec<u32> = fitted().map(|r| r.raw).collect();
        present.sort_unstable();
        present.dedup();
        // Partition tests over the distinct raw param sets (each has runs)
        // and over the distinct (raw param set, input) pairs.
        let mut raw_inputs: Vec<(u32, u32)> = fitted().map(|r| (r.raw, r.input)).collect();
        raw_inputs.sort_unstable();
        raw_inputs.dedup();
        let pair_inputs: Vec<u32> = raw_inputs.iter().map(|&(_, i)| i).collect();
        let mut kept: Vec<usize> = Vec::new();
        // Not kept, but a never-seen value of them is noticed (constant or
        // duplicate columns; not the ones nested in the input).
        let mut others: Vec<usize> = Vec::new();
        for c in 0..names.len() {
            let col: Vec<u32> = present.iter().map(|&r| raw_values[r as usize][c]).collect();
            if n_distinct(&col) <= 1 {
                others.push(c);
                continue;
            }
            if data.has_input {
                let by_pair: Vec<u32> = raw_inputs
                    .iter()
                    .map(|&(r, _)| raw_values[r as usize][c])
                    .collect();
                if same_partition(&by_pair, &pair_inputs) {
                    continue;
                }
            }
            if kept.iter().any(|&k| {
                let other: Vec<u32> = present.iter().map(|&r| raw_values[r as usize][k]).collect();
                same_partition(&col, &other)
            }) {
                others.push(c);
                continue;
            }
            kept.push(c);
        }
        let other_columns: Vec<(String, Vec<String>)> = others
            .iter()
            .map(|&c| {
                let mut seen: Vec<u32> =
                    present.iter().map(|&r| raw_values[r as usize][c]).collect();
                seen.sort_unstable();
                seen.dedup();
                let mut values: Vec<String> = seen
                    .iter()
                    .map(|&v| data.strings.get(v).to_owned())
                    .collect();
                values.sort();
                (names[c].clone(), values)
            })
            .collect();
        let k = kept.len();
        let mut levels = Levels {
            columns: kept.iter().map(|&c| names[c].clone()).collect(),
            values: vec![Dict::default(); k],
            pairs: vec![Dict::default(); k * k.saturating_sub(1) / 2],
            has_input: data.has_input,
            other_columns,
            ..Levels::default()
        };
        let pair_cols = levels.pair_columns();
        // Levels in order of first appearance over the runs.
        let mut raw_ps: HashMap<u32, u32> = HashMap::new();
        let mut ps_main: Vec<Vec<u32>> = Vec::new();
        let mut cells: HashMap<(u32, u32, u32, u32), u32> = HashMap::new();
        let mut cell_ps = Vec::new();
        let mut cell_keys = Vec::new();
        let mut run_cell = Vec::with_capacity(data.runs.len());
        for (run, &held) in data.runs.iter().zip(held_out) {
            if held {
                run_cell.push(HELD_OUT);
                continue;
            }
            let ps = *raw_ps.entry(run.raw).or_insert_with(|| {
                let values = &raw_values[run.raw as usize];
                let mains: Vec<u32> = kept
                    .iter()
                    .zip(levels.values.iter_mut())
                    .map(|(&c, dict)| dict.code(data.strings.get(values[c]).to_owned()))
                    .collect();
                for ((j, l), dict) in pair_cols.iter().zip(levels.pairs.iter_mut()) {
                    dict.code((mains[*j], mains[*l]));
                }
                let ps = levels.param_sets.code(mains.clone());
                if ps as usize == ps_main.len() {
                    ps_main.push(mains);
                }
                ps
            });
            let key = (ps, run.input, run.version, run.factor_group);
            let next = cells.len() as u32;
            let cell = *cells.entry(key).or_insert(next);
            if cell == next {
                cell_ps.push(ps);
                cell_keys.push(key);
            }
            run_cell.push(cell);
        }
        let n_ps = ps_main.len();
        let n_cells = cell_ps.len();
        let cell_n: [Vec<f64>; 2] = [0, 1].map(|t| {
            let mut n = vec![0.0; n_cells];
            for (run, &c) in data.runs.iter().zip(&run_cell) {
                if c != HELD_OUT && !run.obs[t].missing {
                    n[c as usize] += 1.0;
                }
            }
            n
        });
        let ps_n: [Vec<f64>; 2] = [0, 1].map(|t| {
            let mut n = vec![0.0; n_ps];
            for (c, &p) in cell_ps.iter().enumerate() {
                n[p as usize] += cell_n[t][c];
            }
            n
        });
        // Param-set blocks.
        let mut ps_blocks: Vec<Vec<u32>> = (0..k)
            .map(|j| ps_main.iter().map(|m| m[j]).collect())
            .collect();
        for ((j, l), dict) in pair_cols.iter().zip(&levels.pairs) {
            ps_blocks.push(
                ps_main
                    .iter()
                    .map(|m| dict.get(&(m[*j], m[*l])).expect("coded above"))
                    .collect(),
            );
        }
        ps_blocks.push((0..n_ps as u32).collect());
        let ps_block_n = [0, 1].map(|t| {
            ps_blocks
                .iter()
                .map(|lv| counts(lv, &ps_n[t], n_distinct(lv)))
                .collect()
        });
        // Cell blocks.
        let mut b = Vec::with_capacity(n_cells);
        let mut c = Vec::with_capacity(n_cells);
        let mut d = Vec::with_capacity(n_cells);
        let mut v = Vec::with_capacity(n_cells);
        for &(ps, input, version, fg) in &cell_keys {
            let fg = levels.factor_groups.code(data.strings.get(fg).to_owned());
            let version = levels.versions.code(data.strings.get(version).to_owned());
            if data.has_input {
                let input = levels.inputs.code(data.strings.get(input).to_owned());
                b.push(input);
                c.push(levels.c.code((input, fg)));
                d.push(levels.d.code((input, ps)));
            }
            v.push(levels.v.code((version, fg)));
        }
        let cell_blocks = if data.has_input {
            vec![b, c, d, v]
        } else {
            vec![v]
        };
        let cell_block_n = [0, 1].map(|t| {
            cell_blocks
                .iter()
                .map(|lv| counts(lv, &cell_n[t], n_distinct(lv)))
                .collect()
        });
        let n = [0, 1].map(|t| cell_n[t].iter().sum::<f64>());
        Structure {
            levels,
            ps_n,
            ps_blocks,
            ps_block_n,
            cell_ps,
            cell_n,
            cell_blocks,
            cell_block_n,
            run_cell,
            n,
        }
    }

    fn n_blocks(&self) -> usize {
        self.ps_blocks.len() + self.cell_blocks.len()
    }
}

/// The state of one target's fit.
struct State {
    /// The target's index.
    t: usize,
    mu: f64,
    eff: Vec<Vec<f64>>,
    tau2: Vec<f64>,
    sigma2: f64,
    /// Fitted param-set part per param set, cell part per cell.
    f_ps: Vec<f64>,
    g_cell: Vec<f64>,
    /// Per-cell shift and exact sums of (y − s), (y − s)².
    shift: Vec<f64>,
    a_exact: Vec<f64>,
    q_exact: Vec<f64>,
    /// Current sums including the imputed values.
    a: Vec<f64>,
    q: Vec<f64>,
    /// Per cell: Σ Var[y | y > bound] of its imputed runs (the EM second
    /// moment). Kept apart from `q`: of a cell's n runs, only (n − 1)/n of
    /// it is within-cell variance (see step 5 of [`State::sweep`]).
    ext: Vec<f64>,
    /// Censored runs: (run, cell, bound) and the current imputed value.
    censored: Vec<(u32, u32, f64)>,
    imputed: Vec<f64>,
    /// Per cell: whether it has an exact run of this target; censored runs
    /// of cells without one are capped (see [`ALL_CENSORED_CAP`]).
    has_exact: Vec<bool>,
}

/// The τ² of a block from the sums of its partial residuals (method of
/// moments; ddof 1; one level: 1e-2).
fn tau2_of(s: &[f64], n: &[f64], sigma2: f64) -> f64 {
    // Levels without a run of this target do not count.
    let m: Vec<(f64, f64)> = s
        .iter()
        .zip(n)
        .filter(|(_, &n)| n > 0.0)
        .map(|(s, &n)| (s / n, n))
        .collect();
    let levels = m.len();
    if levels <= 1 {
        return TAU2_SINGLE_LEVEL;
    }
    let lf = levels as f64;
    let mean_m = m.iter().map(|(m, _)| m).sum::<f64>() / lf;
    let var_m = m.iter().map(|(m, _)| (m - mean_m).powi(2)).sum::<f64>() / (lf - 1.0);
    let noise = m.iter().map(|(_, n)| sigma2 / n).sum::<f64>() / lf;
    (var_m - noise).max(TAU2_MIN)
}

impl State {
    fn new(data: &HistoryData, st: &Structure, target: Target) -> State {
        let t = target.index();
        let n_cells = st.cell_n[t].len();
        // Cells without a run of this target keep shift 0 and empty sums.
        let mut shift = vec![f64::NAN; n_cells];
        let mut a_exact = vec![0.0; n_cells];
        let mut q_exact = vec![0.0; n_cells];
        let mut has_exact = vec![false; n_cells];
        let mut censored = Vec::new();
        for (i, (run, &cell)) in data.runs.iter().zip(&st.run_cell).enumerate() {
            let o = run.obs[t];
            if cell == HELD_OUT || o.missing {
                continue;
            }
            let c = cell as usize;
            if shift[c].is_nan() {
                shift[c] = o.y;
            }
            if o.censored {
                censored.push((i as u32, cell, o.y));
            } else {
                has_exact[c] = true;
                let dy = o.y - shift[c];
                a_exact[c] += dy;
                q_exact[c] += dy * dy;
            }
        }
        for x in &mut shift {
            if x.is_nan() {
                *x = 0.0;
            }
        }
        let imputed = censored.iter().map(|&(_, _, b)| b).collect();
        // Cold initialisation: mu = mean y (bounds for censored runs),
        // effects 0, σ² = max(floor, var y), τ² = 0.
        let n = st.n[t];
        let ys = || {
            data.runs
                .iter()
                .zip(&st.run_cell)
                .filter(move |(r, &c)| c != HELD_OUT && !r.obs[t].missing)
                .map(move |(r, _)| r.obs[t].y)
        };
        let mean = if n > 0.0 { ys().sum::<f64>() / n } else { 0.0 };
        let var = if n > 0.0 {
            ys().map(|y| (y - mean).powi(2)).sum::<f64>() / n
        } else {
            0.0
        };
        let n_blocks = st.n_blocks();
        let mut eff: Vec<Vec<f64>> = st.ps_block_n[t]
            .iter()
            .map(|n| vec![0.0; n.len()])
            .collect();
        eff.extend(st.cell_block_n[t].iter().map(|n| vec![0.0; n.len()]));
        State {
            t,
            mu: mean,
            eff,
            tau2: vec![0.0; n_blocks],
            sigma2: SIGMA2_FLOOR.max(var),
            f_ps: vec![0.0; st.ps_n[t].len()],
            g_cell: vec![0.0; n_cells],
            shift,
            a: a_exact.clone(),
            q: q_exact.clone(),
            ext: vec![0.0; n_cells],
            a_exact,
            q_exact,
            censored,
            has_exact,
            imputed,
        }
    }

    /// Starts from a previous model's effects and variances (same columns).
    fn warm_start(&mut self, st: &Structure, old: &RuleModel, target: Target) {
        let maps = translate(&st.levels, &old.levels);
        let Some(maps) = maps else { return };
        let old_t = &old.targets[target.index()];
        self.mu = old_t.mu;
        self.sigma2 = old_t.sigma2;
        for (b, map) in maps.iter().enumerate() {
            self.tau2[b] = old_t.blocks[b].tau2;
            for (l, old_l) in map.iter().enumerate() {
                if let Some(o) = old_l {
                    self.eff[b][l] = old_t.blocks[b].eff[*o as usize];
                }
            }
        }
        self.recompute_fitted(st);
    }

    fn recompute_fitted(&mut self, st: &Structure) {
        let np = st.ps_blocks.len();
        for (p, f) in self.f_ps.iter_mut().enumerate() {
            *f = st
                .ps_blocks
                .iter()
                .enumerate()
                .map(|(b, lv)| self.eff[b][lv[p] as usize])
                .sum();
        }
        for (c, g) in self.g_cell.iter_mut().enumerate() {
            *g = st
                .cell_blocks
                .iter()
                .enumerate()
                .map(|(b, lv)| self.eff[np + b][lv[c] as usize])
                .sum();
        }
    }

    /// Σ of the seen-level variances of the param-set blocks, per param set.
    fn ps_variances(&self, st: &Structure) -> Vec<f64> {
        let mut out = vec![0.0; st.ps_n[self.t].len()];
        for (b, (lv, n)) in st.ps_blocks.iter().zip(&st.ps_block_n[self.t]).enumerate() {
            let pv: Vec<f64> = n
                .iter()
                .map(|&n| seen_variance(self.tau2[b], self.sigma2, n))
                .collect();
            for (o, &l) in out.iter_mut().zip(lv) {
                *o += pv[l as usize];
            }
        }
        out
    }

    /// Σ of the seen-level variances of the cell blocks of a cell, optionally
    /// leaving out `v`.
    fn cell_variance(&self, st: &Structure, cell: usize, with_v: bool) -> f64 {
        let np = st.ps_blocks.len();
        let nb = st.cell_blocks.len();
        let upto = if with_v { nb } else { nb - 1 };
        (0..upto)
            .map(|b| {
                let l = st.cell_blocks[b][cell] as usize;
                seen_variance(
                    self.tau2[np + b],
                    self.sigma2,
                    st.cell_block_n[self.t][b][l],
                )
            })
            .sum()
    }

    /// The fitted value of every cell: mu + param-set part + cell part.
    fn fitted_cells(&self, st: &Structure) -> Vec<f64> {
        self.g_cell
            .iter()
            .zip(&st.cell_ps)
            .map(|(g, &p)| self.mu + self.f_ps[p as usize] + g)
            .collect()
    }

    /// One sweep; returns the largest change of mu or an effect.
    fn sweep(&mut self, st: &Structure) -> f64 {
        let np = st.ps_blocks.len();
        let old_mu = self.mu;
        let mut delta: f64 = 0.0;
        // 1. Impute the censored runs (Tobit E-step) and aggregate.
        if !self.censored.is_empty() {
            let pv_ps = self.ps_variances(st);
            self.a.copy_from_slice(&self.a_exact);
            self.q.copy_from_slice(&self.q_exact);
            self.ext.fill(0.0);
            for (k, &(_, cell, bound)) in self.censored.iter().enumerate() {
                let c = cell as usize;
                let p = st.cell_ps[c] as usize;
                let fitted = self.mu + self.f_ps[p] + self.g_cell[c];
                let var = self.sigma2 + pv_ps[p] + self.cell_variance(st, c, true);
                let sd = var.sqrt();
                let a = (bound - fitted) / sd;
                let mut y = fitted + sd * inverse_mills(a);
                // EM: the second moment includes Var[y | y > bound].
                let y_var = var * truncated_variance(a);
                if !self.has_exact[c] {
                    let cap = (bound + ALL_CENSORED_CAP.ln()).max(fitted);
                    if y > cap {
                        y = cap;
                    }
                }
                self.imputed[k] = y;
                let dy = y - self.shift[c];
                self.a[c] += dy;
                self.q[c] += dy * dy;
                self.ext[c] += y_var;
            }
        }
        // 2. mu = mean residual.
        let n_cells = st.cell_n[self.t].len();
        let mut resid = vec![0.0; n_cells];
        let fill_resid = |resid: &mut [f64], s: &State| {
            for (c, r) in resid.iter_mut().enumerate() {
                let o = s.mu + s.f_ps[st.cell_ps[c] as usize] + s.g_cell[c] - s.shift[c];
                *r = s.a[c] - st.cell_n[s.t][c] * o;
            }
        };
        fill_resid(&mut resid, self);
        let d_mu = resid.iter().sum::<f64>() / st.n[self.t];
        self.mu += d_mu;
        delta = delta.max((self.mu - old_mu).abs());
        for (r, n) in resid.iter_mut().zip(&st.cell_n[self.t]) {
            *r -= n * d_mu;
        }
        let mut resid_ps = vec![0.0; st.ps_n[self.t].len()];
        for (c, r) in resid.iter().enumerate() {
            resid_ps[st.cell_ps[c] as usize] += r;
        }
        // 3. Param-set blocks.
        for b in 0..np {
            let lv = &st.ps_blocks[b];
            let n = &st.ps_block_n[self.t][b];
            let mut s = vec![0.0; n.len()];
            for (p, &l) in lv.iter().enumerate() {
                s[l as usize] += resid_ps[p] + st.ps_n[self.t][p] * self.eff[b][l as usize];
            }
            let tau2 = tau2_of(&s, n, self.sigma2);
            self.tau2[b] = tau2;
            let new: Vec<f64> = s
                .iter()
                .zip(n)
                .map(|(s, n)| s / (n + self.sigma2 / tau2))
                .collect();
            for (p, &l) in lv.iter().enumerate() {
                let d = new[l as usize] - self.eff[b][l as usize];
                self.f_ps[p] += d;
                resid_ps[p] -= st.ps_n[self.t][p] * d;
            }
            for (o, n) in self.eff[b].iter().zip(&new) {
                delta = delta.max((n - o).abs());
            }
            self.eff[b] = new;
        }
        // 4. Cell blocks.
        fill_resid(&mut resid, self);
        for (cb, (lv, n)) in st
            .cell_blocks
            .iter()
            .zip(&st.cell_block_n[self.t])
            .enumerate()
        {
            let b = np + cb;
            let mut s = vec![0.0; n.len()];
            for (c, &l) in lv.iter().enumerate() {
                s[l as usize] += resid[c] + st.cell_n[self.t][c] * self.eff[b][l as usize];
            }
            let tau2 = tau2_of(&s, n, self.sigma2);
            self.tau2[b] = tau2;
            let new: Vec<f64> = s
                .iter()
                .zip(n)
                .map(|(s, n)| s / (n + self.sigma2 / tau2))
                .collect();
            for (c, &l) in lv.iter().enumerate() {
                let d = new[l as usize] - self.eff[b][l as usize];
                self.g_cell[c] += d;
                resid[c] -= st.cell_n[self.t][c] * d;
            }
            for (o, n) in self.eff[b].iter().zip(&new) {
                delta = delta.max((n - o).abs());
            }
            self.eff[b] = new;
        }
        // 4b. Recentring: moving a block's mean effect (over its levels with
        // runs) into mu leaves every fitted value unchanged and lowers the
        // block's penalty: an exact descent step along the direction that
        // Gauss-Seidel resolves only slowly (mu against a block whose levels
        // are far apart). The τ² estimates do not change either.
        let all_n: Vec<&Vec<f64>> = st.ps_block_n[self.t]
            .iter()
            .chain(&st.cell_block_n[self.t])
            .collect();
        for (b, n) in all_n.iter().enumerate() {
            let (sum, count) = self.eff[b]
                .iter()
                .zip(n.iter())
                .filter(|(_, &n)| n > 0.0)
                .fold((0.0, 0.0), |(s, c), (e, _)| (s + e, c + 1.0));
            if count == 0.0 {
                continue;
            }
            let m = sum / count;
            for (e, &n) in self.eff[b].iter_mut().zip(n.iter()) {
                if n > 0.0 {
                    *e -= m;
                }
            }
            self.mu += m;
        }
        // Entries whose level has no run were not shifted: recompute.
        self.recompute_fitted(st);
        // 5. σ²: pooled within-cell variance with enough degrees of freedom,
        // else the variance of the residuals. Both take the expectation of
        // the sum of squares under the E-step: E[Σ (y − ȳ)²] over a cell of
        // n independent runs is the sum of squares of the imputed values
        // plus (n − 1)/n · Σ Var[y | y > bound]. Adding the whole conditional
        // variance (a cell of one censored run adds it with no degree of
        // freedom) feeds σ² back into itself through the E-step: with many
        // single-run cells (pilot S7: 9018 runs in ~8800 cells, df 188, 200+
        // censored runs) σ² grew by a constant factor per sweep to 1e16.
        let cn = &st.cell_n[self.t];
        let df: f64 = cn.iter().filter(|&&n| n > 0.0).map(|n| n - 1.0).sum();
        let s2 = if df >= WITHIN_DF_MIN {
            (0..n_cells)
                .filter(|&c| cn[c] > 0.0)
                .map(|c| {
                    self.q[c] - self.a[c] * self.a[c] / cn[c] + self.ext[c] * (cn[c] - 1.0) / cn[c]
                })
                .sum::<f64>()
                / df
        } else {
            let mut sum = 0.0;
            let mut sq = 0.0;
            for c in 0..n_cells {
                let o =
                    self.mu + self.f_ps[st.cell_ps[c] as usize] + self.g_cell[c] - self.shift[c];
                sum += self.a[c] - st.cell_n[self.t][c] * o;
                sq += self.q[c] + self.ext[c] - 2.0 * o * self.a[c] + st.cell_n[self.t][c] * o * o;
            }
            let mean = sum / st.n[self.t];
            sq / st.n[self.t] - mean * mean
        };
        self.sigma2 = SIGMA2_FLOOR.max(s2);
        delta
    }
}

/// For each block of `new`, the level in `old` with the same key, if the
/// kept columns are the same.
fn translate(new: &Levels, old: &Levels) -> Option<Vec<Vec<Option<u32>>>> {
    if new.columns != old.columns || new.has_input != old.has_input {
        return None;
    }
    let mut maps: Vec<Vec<Option<u32>>> = Vec::new();
    let main_maps: Vec<Vec<Option<u32>>> = new
        .values
        .iter()
        .zip(&old.values)
        .map(|(n, o)| n.keys.iter().map(|k| o.get(k)).collect())
        .collect();
    maps.extend(main_maps.iter().cloned());
    for (((j, k), n), o) in new
        .pair_columns()
        .into_iter()
        .zip(&new.pairs)
        .zip(&old.pairs)
    {
        maps.push(
            n.keys
                .iter()
                .map(|&(a, b)| {
                    let a = main_maps[j][a as usize]?;
                    let b = main_maps[k][b as usize]?;
                    o.get(&(a, b))
                })
                .collect(),
        );
    }
    let ps_map: Vec<Option<u32>> = new
        .param_sets
        .keys
        .iter()
        .map(|codes| {
            let old_codes = codes
                .iter()
                .enumerate()
                .map(|(j, &c)| main_maps[j][c as usize])
                .collect::<Option<Vec<u32>>>()?;
            old.param_sets.get(&old_codes)
        })
        .collect();
    maps.push(ps_map.clone());
    let fg_map: Vec<Option<u32>> = new
        .factor_groups
        .keys
        .iter()
        .map(|k| old.factor_groups.get(k))
        .collect();
    if new.has_input {
        let in_map: Vec<Option<u32>> = new.inputs.keys.iter().map(|k| old.inputs.get(k)).collect();
        maps.push(in_map.clone());
        maps.push(
            new.c
                .keys
                .iter()
                .map(|&(i, g)| old.c.get(&(in_map[i as usize]?, fg_map[g as usize]?)))
                .collect(),
        );
        maps.push(
            new.d
                .keys
                .iter()
                .map(|&(i, p)| old.d.get(&(in_map[i as usize]?, ps_map[p as usize]?)))
                .collect(),
        );
    }
    let ver_map: Vec<Option<u32>> = new
        .versions
        .keys
        .iter()
        .map(|k| old.versions.get(k))
        .collect();
    maps.push(
        new.v
            .keys
            .iter()
            .map(|&(v, g)| old.v.get(&(ver_map[v as usize]?, fg_map[g as usize]?)))
            .collect(),
    );
    Some(maps)
}

/// Fits the model of a rule. `warm`: a previous model of the same rule to
/// start from (its effects are used where the levels match). Returns
/// `None` if the rule has no usable runs.
pub fn fit(data: &HistoryData, warm: Option<&RuleModel>, opts: &FitOptions) -> Option<RuleModel> {
    fit_with_warnings(data, warm, opts, &mut Vec::new())
}

/// [`fit()`], and appends a warning (naming the rule, the target and the
/// offending values) for every divergence it handled (plan §5.1): a
/// diverged target of `warm` that is ignored, a fit that diverged and is
/// redone cold, a cold fit that diverged and leaves the target to the cold
/// start.
pub fn fit_with_warnings(
    data: &HistoryData,
    warm: Option<&RuleModel>,
    opts: &FitOptions,
    warnings: &mut Vec<String>,
) -> Option<RuleModel> {
    if data.is_empty() {
        return None;
    }
    let held_out = data.young_runs(YOUNG_VERSION_RUNS);
    let st = Structure::build(data, &held_out);
    let mut first_seen: HashMap<String, f64> = HashMap::new();
    for (&v, &t) in &data.first_seen {
        first_seen.insert(data.strings.get(v).to_owned(), t);
    }
    let rule = data.rule();
    let one = |t: Target| -> (TargetFit, Vec<String>) {
        let mut warnings = Vec::new();
        let name = t.label();
        // A diverged target of the previous model (e.g. a `model.json`
        // written before the σ² fix, or a target left to the cold start)
        // would only diverge further: start this target cold.
        let warm = warm.filter(|w| match w.targets[t.index()].divergence(t) {
            None => true,
            Some(why) => {
                warnings.push(format!(
                    "rule {rule}: the previous {name} fit has diverged ({why}); \
                     fitting cold instead of warm-starting from it"
                ));
                false
            }
        });
        let fitted = fit_target(data, &st, t, warm, opts, &first_seen);
        let Some(why) = fitted.divergence(t) else {
            return (fitted, warnings);
        };
        // Diverged: retry without the warm start; if the cold fit diverges
        // too, the target is predicted as a cold start (`empty`) rather than
        // with infinite limits and means.
        let mut fitted = if warm.is_some() {
            warnings.push(format!(
                "rule {rule}: the warm-started {name} fit has diverged ({why}); refitting cold"
            ));
            fit_target(data, &st, t, None, opts, &first_seen)
        } else {
            fitted
        };
        if let Some(why) = fitted.divergence(t) {
            warnings.push(format!(
                "rule {rule}: the cold {name} fit has diverged ({why}); \
                 its {name} is predicted as a cold start (declared resources)"
            ));
            fitted.empty = true;
        }
        (fitted, warnings)
    };
    let [(time, time_warnings), (mem, mem_warnings)] = if opts.parallel_targets {
        std::thread::scope(|scope| {
            let time = scope.spawn(|| one(Target::Time));
            let mem = one(Target::Mem);
            [time.join().expect("the time fit does not panic"), mem]
        })
    } else {
        Target::ALL.map(one)
    };
    warnings.extend(time_warnings);
    warnings.extend(mem_warnings);
    let targets = [time, mem];
    let (overhead_sum, overhead_n) = data.overhead_stats();
    let block_n: [Vec<Vec<f64>>; 2] = [0, 1].map(|t| {
        st.ps_block_n[t]
            .iter()
            .chain(&st.cell_block_n[t])
            .cloned()
            .collect()
    });
    let censored_cells = censored_cells(data, &st);
    let mut model = RuleModel {
        levels: st.levels,
        targets,
        first_seen,
        overhead_sum,
        overhead_n,
        n_records: data.len() as u64,
        token: String::new(),
        block_n,
        censored_cells,
    };
    // The runs of young versions calibrate them against the model fitted
    // without them, as observations between fits do.
    for (i, _) in held_out.iter().enumerate().filter(|(_, &h)| h) {
        let f = data.run_features(i);
        model.observe_one(&(&f).into(), data.runs[i].obs);
    }
    model.refresh();
    Some(model)
}

/// Per fitted cell with censored runs: the largest *unresolved* censoring
/// bound per target. A bound is resolved by any exact run of the same cell
/// at the same time or later (by `at`), whatever its value: the kill was a
/// matter of that attempt's limit or noise, and keeping the floor would
/// only ratchet limits up (reviews 2 and 3, N1/O1).
fn censored_cells(data: &HistoryData, st: &Structure) -> HashMap<(u32, u32, u32), CensoredCell> {
    let nb = st.cell_blocks.len();
    let key_of = |c: usize| {
        (
            st.cell_ps[c],
            if st.levels.has_input {
                st.cell_blocks[0][c]
            } else {
                u32::MAX
            },
            st.cell_blocks[nb - 1][c],
        )
    };
    // (at, log bound) of the censored runs, (at, log value) of the exact
    // runs, per cell and target.
    type Points = [Vec<(f64, f64)>; 2];
    let mut cens: HashMap<u32, Points> = HashMap::new();
    for (run, &cell) in data.runs.iter().zip(&st.run_cell) {
        if cell == HELD_OUT {
            continue;
        }
        for t in 0..2 {
            if run.obs[t].censored {
                cens.entry(cell).or_default()[t].push((run.at, run.obs[t].y));
            }
        }
    }
    let mut exact: HashMap<u32, Points> = HashMap::new();
    for (run, &cell) in data.runs.iter().zip(&st.run_cell) {
        if cell == HELD_OUT || !cens.contains_key(&cell) {
            continue;
        }
        for t in 0..2 {
            if !run.obs[t].censored && !run.obs[t].missing {
                exact.entry(cell).or_default()[t].push((run.at, run.obs[t].y));
            }
        }
    }
    let mut out = HashMap::new();
    for (cell, points) in &cens {
        let ex = exact.get(cell);
        let unresolved = |t: usize| -> Option<f64> {
            points[t]
                .iter()
                .filter(|(at, _)| !ex.is_some_and(|e| e[t].iter().any(|(a2, _)| a2 >= at)))
                .map(|&(_, bound)| bound.exp())
                .reduce(f64::max)
        };
        let (time, mem) = (unresolved(0), unresolved(1));
        if time.is_none() && mem.is_none() {
            continue;
        }
        let key = key_of(*cell as usize);
        out.insert(
            key,
            CensoredCell {
                param_set: key.0,
                input: key.1,
                version: key.2,
                time,
                mem,
            },
        );
    }
    out
}

/// The versions of a factor group: (first seen, hash, `v` level).
type Versions<'a> = Vec<(f64, &'a str, u32)>;

fn fit_target(
    data: &HistoryData,
    st: &Structure,
    target: Target,
    warm: Option<&RuleModel>,
    opts: &FitOptions,
    first_seen: &HashMap<String, f64>,
) -> TargetFit {
    let mut s = State::new(data, st, target);
    if let Some(old) = warm {
        s.warm_start(st, old, target);
    }
    let mut sweeps = 0;
    let mut converged = false;
    let mut fitted = s.fitted_cells(st);
    let trace = std::env::var_os("SLS_FIT_TRACE").is_some();
    // A target without any observation (every run an OOM kill below its
    // limit) keeps its initial state.
    while sweeps < opts.max_sweeps && st.n[target.index()] > 0.0 {
        let param_delta = s.sweep(st);
        sweeps += 1;
        // Convergence is judged on the fitted values (what predictions use):
        // the effects of nested blocks can trade a constant between each
        // other for hundreds of sweeps without changing any fitted value.
        let now = s.fitted_cells(st);
        let delta = now
            .iter()
            .zip(&fitted)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max);
        fitted = now;
        if trace {
            eprintln!(
                "{target:?} sweep {sweeps}: max |change| fitted {delta:e}, parameters {param_delta:e}, sigma2 {}",
                s.sigma2
            );
        }
        if !opts.fixed_sweeps && delta < opts.tol {
            converged = true;
            break;
        }
    }
    let np = st.ps_blocks.len();
    let blocks: Vec<BlockFit> = st.ps_block_n[target.index()]
        .iter()
        .chain(&st.cell_block_n[target.index()])
        .enumerate()
        .map(|(b, _)| BlockFit {
            tau2: s.tau2[b],
            eff: s.eff[b].clone(),
        })
        .collect();
    let levels = &st.levels;
    let vb = levels.v_block();
    let v_cells = &st.cell_blocks[st.cell_blocks.len() - 1];
    // tau2_v: mean squared difference of consecutive version effects within
    // each factor group (versions ordered by first seen, then hash).
    let mut by_group: HashMap<u32, Versions<'_>> = HashMap::new();
    for (l, &(v, g)) in levels.v.keys.iter().enumerate() {
        let hash = levels.versions.keys[v as usize].as_str();
        by_group
            .entry(g)
            .or_default()
            .push((first_seen[hash], hash, l as u32));
    }
    let mut groups: Vec<(u32, Versions<'_>)> = by_group.into_iter().collect();
    groups.sort_by_key(|(g, _)| *g);
    let mut diffs = Vec::new();
    for (_, vs) in &mut groups {
        vs.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(b.1)));
        for w in vs.windows(2) {
            diffs.push(s.eff[vb][w[1].2 as usize] - s.eff[vb][w[0].2 as usize]);
        }
    }
    let msd = if diffs.is_empty() {
        0.0
    } else {
        diffs.iter().map(|d| d * d).sum::<f64>() / diffs.len() as f64
    };
    let tau2_v = msd.max(TAU2_V_MIN);
    // Calibration of the newest version of each factor group that has an
    // older one: residuals of its runs against the model without v.
    let pv_ps = s.ps_variances(st);
    let imputed: HashMap<u32, f64> = s
        .censored
        .iter()
        .zip(&s.imputed)
        .map(|(&(run, _, _), &y)| (run, y))
        .collect();
    let mut calibrations = Vec::new();
    for (g, vs) in &groups {
        if vs.len() < 2 {
            continue;
        }
        let (_, hash, level) = *vs.last().expect("non-empty");
        let mut cal = Calibration::new(hash, &levels.factor_groups.keys[*g as usize]);
        for (i, run) in data.runs.iter().enumerate() {
            if st.run_cell[i] == HELD_OUT {
                continue;
            }
            let c = st.run_cell[i] as usize;
            if v_cells[c] != level {
                continue;
            }
            let o = run.obs[target.index()];
            if o.missing {
                continue;
            }
            let y = if o.censored {
                imputed[&(i as u32)]
            } else {
                o.y
            };
            let p = st.cell_ps[c] as usize;
            let fitted = s.mu + s.f_ps[p] + s.g_cell[c] - s.eff[vb][level as usize];
            // In-fit runs are imputed by the fit: exact for the calibration.
            cal.add(
                y - fitted,
                s.sigma2 + pv_ps[p] + s.cell_variance(st, c, false),
                false,
            );
        }
        calibrations.push(cal);
    }
    debug_assert_eq!(np + st.cell_blocks.len(), blocks.len());
    let mut result = TargetFit {
        mu: s.mu,
        sigma2: s.sigma2,
        tau2_v,
        blocks,
        calibrations,
        sweeps,
        converged,
        empty: st.n[target.index()] == 0.0,
    };
    result.refresh_calibrations();
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tau2_method_of_moments() {
        // m = (1, 3), var ddof 1 = 2, mean σ²/n = (0.5/1 + 0.5/2)/2 = 0.375.
        let t = tau2_of(&[1.0, 6.0], &[1.0, 2.0], 0.5);
        assert!((t - 1.625).abs() < 1e-15);
        // Floored.
        assert_eq!(tau2_of(&[1.0, 1.0], &[1.0, 1.0], 0.5), TAU2_MIN);
    }

    #[test]
    fn single_level_block_tau2() {
        assert_eq!(tau2_of(&[5.0], &[3.0], 0.5), TAU2_SINGLE_LEVEL);
    }

    #[test]
    fn partitions() {
        assert!(same_partition(&[0, 1, 1, 2], &[5, 3, 3, 9]));
        assert!(!same_partition(&[0, 1, 1, 2], &[5, 3, 4, 9]));
        assert!(!same_partition(&[0, 0, 1], &[0, 1, 1]));
    }
}
