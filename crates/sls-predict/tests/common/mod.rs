//! Shared helpers of the sls-predict tests: synthetic history records and a
//! straightforward record-level implementation of the fit (as
//! `tests/reference/model.py`), to check the two-level fit against.

#![allow(dead_code)]

use std::collections::HashMap;
use std::ops::Add;

use sls_predict::special::inverse_mills;
use sls_schema::history::{HistoryFormat, HistoryOutcome, HistoryRecord};
use sls_schema::{RunId, TaskId, WorkerName, V1};

pub fn run_id() -> RunId {
    RunId::from_parts(1_800_000_000, 0xabc)
}

/// A record with the given wildcards, input, version and measurements.
pub fn record(
    i: u64,
    wildcards: &[(&str, &str)],
    input: Option<&str>,
    version: &str,
    first_seen: f64,
    wall_s: f64,
    peak: u64,
) -> HistoryRecord {
    let run = run_id();
    HistoryRecord {
        worker_attempt: None,
        format: HistoryFormat,
        version: V1::default(),
        at: 1.8e9 + i as f64,
        run_id: run.clone(),
        worker: WorkerName::new(&run, 0),
        task_id: TaskId::new(i, 1),
        rule: "r".into(),
        version_hash: version.into(),
        version_first_seen: first_seen,
        factor_group: None,
        wildcards: wildcards
            .iter()
            .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
            .collect(),
        params: Vec::new(),
        threads: 1,
        input_key: input.map(str::to_owned),
        attempt: 1,
        outcome: HistoryOutcome::Ok,
        wall_s,
        overhead_s: 1.0,
        peak_rss_bytes: peak,
        time_limit_s: 1e6,
        mem_limit_bytes: 1 << 40,
        slurm_job_id: None,
        host: "h".into(),
        constraint: None,
    }
}

/// A small deterministic generator (splitmix64).
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }

    pub fn normal(&mut self) -> f64 {
        let u1 = self.uniform().max(1e-300);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

// ---------------------------------------------------------------------------
// Record-level fit (time target only), following model.py line by line.

fn target(r: &HistoryRecord) -> Option<(f64, bool)> {
    let wall = r.wall_s.max(0.01);
    match r.outcome {
        HistoryOutcome::Ok => Some((wall.ln(), false)),
        HistoryOutcome::TimeLimit => Some((wall.max(r.time_limit_s).ln(), true)),
        HistoryOutcome::MemLimit | HistoryOutcome::OomKilled | HistoryOutcome::Interrupted => {
            Some((wall.ln(), true))
        }
        HistoryOutcome::Error => None,
    }
}

fn encode<K: std::hash::Hash + Eq + Clone>(keys: &[K]) -> (Vec<usize>, usize) {
    let mut index: HashMap<K, usize> = HashMap::new();
    let codes = keys
        .iter()
        .map(|k| {
            let n = index.len();
            *index.entry(k.clone()).or_insert(n)
        })
        .collect();
    (codes, index.len())
}

fn same_partition(a: &[usize], b: &[usize]) -> bool {
    let (_, na) = encode(a);
    let (_, nb) = encode(b);
    let pairs: Vec<(usize, usize)> = a.iter().copied().zip(b.iter().copied()).collect();
    let (_, nab) = encode(&pairs);
    na == nb && nb == nab
}

/// mu, σ² and the τ² of every block after `sweeps` sweeps of the time fit.
pub fn record_level_fit(records: &[HistoryRecord], sweeps: usize) -> (f64, f64, Vec<f64>) {
    let usable: Vec<&HistoryRecord> = records.iter().filter(|r| target(r).is_some()).collect();
    // Young versions are held out of the fit (sls_predict::fit::YOUNG_VERSION_RUNS).
    let mut first: HashMap<&str, f64> = HashMap::new();
    let mut counts: HashMap<(String, &str), usize> = HashMap::new();
    for r in &usable {
        let e = first.entry(&r.version_hash).or_insert(f64::INFINITY);
        *e = e.min(r.version_first_seen);
        *counts
            .entry((r.factor_group.clone().unwrap_or_default(), &r.version_hash))
            .or_default() += 1;
    }
    let mut young = Vec::new();
    let groups: std::collections::BTreeSet<String> = counts.keys().map(|k| k.0.clone()).collect();
    for g in groups {
        let mut vs: Vec<(f64, &str, usize)> = counts
            .iter()
            .filter(|(k, _)| k.0 == g)
            .map(|(k, &n)| (first[k.1], k.1, n))
            .collect();
        vs.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(b.1)));
        let newest = vs[vs.len() - 1];
        if vs.len() >= 2 && newest.2 < sls_predict::fit::YOUNG_VERSION_RUNS {
            young.push((g, newest.1.to_owned()));
        }
    }
    let recs: Vec<&HistoryRecord> = usable
        .into_iter()
        .filter(|r| {
            !young.contains(&(
                r.factor_group.clone().unwrap_or_default(),
                r.version_hash.clone(),
            ))
        })
        .collect();
    let n = recs.len();
    let mut names: Vec<String> = Vec::new();
    for r in &recs {
        for (k, _) in &r.wildcards {
            let c = format!("w:{k}");
            if !names.contains(&c) {
                names.push(c);
            }
        }
    }
    for r in &recs {
        for (k, _) in &r.params {
            let c = format!("p:{k}");
            if !names.contains(&c) {
                names.push(c);
            }
        }
    }
    names.push("threads".into());
    let value = |r: &HistoryRecord, c: &str| -> String {
        if c == "threads" {
            return r.threads.to_string();
        }
        let (list, name) = if let Some(w) = c.strip_prefix("w:") {
            (&r.wildcards, w)
        } else {
            (&r.params, &c[2..])
        };
        list.iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.clone())
            .unwrap_or_default()
    };
    let has_input = recs.iter().any(|r| r.input_key.is_some());
    let inputs: Vec<String> = recs
        .iter()
        .map(|r| r.input_key.clone().unwrap_or_default())
        .collect();
    let fgs: Vec<String> = recs
        .iter()
        .map(|r| r.factor_group.clone().unwrap_or_default())
        .collect();
    let (input_codes, _) = encode(&inputs);
    let mut kept: Vec<Vec<String>> = Vec::new();
    let mut kept_codes: Vec<Vec<usize>> = Vec::new();
    for c in &names {
        let raw: Vec<String> = recs.iter().map(|r| value(r, c)).collect();
        let (codes, levels) = encode(&raw);
        if levels <= 1
            || (has_input && same_partition(&codes, &input_codes))
            || kept_codes.iter().any(|k| same_partition(&codes, k))
        {
            continue;
        }
        kept.push(raw);
        kept_codes.push(codes);
    }
    let ps: Vec<Vec<String>> = (0..n)
        .map(|i| kept.iter().map(|c| c[i].clone()).collect())
        .collect();
    let mut blocks: Vec<(Vec<usize>, usize)> = kept.iter().map(|c| encode(c)).collect();
    for j in 0..kept.len() {
        for k in j + 1..kept.len() {
            let keys: Vec<(String, String)> = (0..n)
                .map(|i| (kept[j][i].clone(), kept[k][i].clone()))
                .collect();
            blocks.push(encode(&keys));
        }
    }
    blocks.push(encode(&ps));
    if has_input {
        blocks.push(encode(&inputs));
        let ic: Vec<(String, String)> = (0..n)
            .map(|i| (inputs[i].clone(), fgs[i].clone()))
            .collect();
        blocks.push(encode(&ic));
        let id: Vec<(String, Vec<String>)> =
            (0..n).map(|i| (inputs[i].clone(), ps[i].clone())).collect();
        blocks.push(encode(&id));
    }
    let v: Vec<(String, String)> = (0..n)
        .map(|i| (recs[i].version_hash.clone(), fgs[i].clone()))
        .collect();
    blocks.push(encode(&v));
    let cells_keys: Vec<(Vec<String>, String, String, String)> = (0..n)
        .map(|i| {
            (
                ps[i].clone(),
                inputs[i].clone(),
                recs[i].version_hash.clone(),
                fgs[i].clone(),
            )
        })
        .collect();
    let (cells, n_cells) = encode(&cells_keys);
    let counts: Vec<Vec<f64>> = blocks
        .iter()
        .map(|(lv, nl)| {
            let mut c = vec![0.0; *nl];
            for &l in lv {
                c[l] += 1.0;
            }
            c
        })
        .collect();
    let obs: Vec<(f64, bool)> = recs.iter().map(|r| target(r).unwrap()).collect();
    let mut y: Vec<f64> = obs.iter().map(|o| o.0).collect();
    let nf = n as f64;
    let mut mu = y.iter().sum::<f64>() / nf;
    let var0 = y.iter().map(|v| (v - mu).powi(2)).sum::<f64>() / nf;
    let mut sigma2 = var0.max(0.05);
    let mut eff: Vec<Vec<f64>> = counts.iter().map(|c| vec![0.0; c.len()]).collect();
    let mut tau2 = vec![0.0; blocks.len()];
    let mut total = vec![0.0; n];
    let mut cell_n = vec![0.0; n_cells];
    for &c in &cells {
        cell_n[c] += 1.0;
    }
    let df: f64 = cell_n.iter().map(|c| c - 1.0).sum();
    let mut exact_cell = vec![false; n_cells];
    for i in 0..n {
        if !obs[i].1 {
            exact_cell[cells[i]] = true;
        }
    }
    let mut extra = vec![0.0; n];
    for _ in 0..sweeps {
        for i in 0..n {
            if !obs[i].1 {
                continue;
            }
            let mut var = sigma2;
            for (b, (lv, _)) in blocks.iter().enumerate() {
                let nl = counts[b][lv[i]];
                var += tau2[b] * sigma2 / (nl * tau2[b] + sigma2);
            }
            let f = mu + total[i];
            let sd = var.sqrt();
            let a = (obs[i].0 - f) / sd;
            y[i] = f + sd * inverse_mills(a);
            extra[i] = var * sls_predict::special::truncated_variance(a);
            if !exact_cell[cells[i]] {
                let cap = (obs[i].0 + sls_predict::fit::ALL_CENSORED_CAP.ln()).max(f);
                if y[i] > cap {
                    y[i] = cap;
                }
            }
        }
        let extra_sum: f64 = extra.iter().sum();
        mu = (0..n).map(|i| y[i] - total[i]).sum::<f64>() / nf;
        for (b, (lv, nl)) in blocks.iter().enumerate() {
            let mut s = vec![0.0; *nl];
            for i in 0..n {
                s[lv[i]] += y[i] - mu - (total[i] - eff[b][lv[i]]);
            }
            let m: Vec<f64> = s.iter().zip(&counts[b]).map(|(s, c)| s / c).collect();
            tau2[b] = if *nl == 1 {
                1e-2
            } else {
                let mean = m.iter().sum::<f64>() / *nl as f64;
                let var = m.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (*nl as f64 - 1.0);
                let noise = counts[b].iter().map(|c| sigma2 / c).sum::<f64>() / *nl as f64;
                (var - noise).max(1e-4)
            };
            let new: Vec<f64> = s
                .iter()
                .zip(&counts[b])
                .map(|(s, c)| s / (c + sigma2 / tau2[b]))
                .collect();
            for i in 0..n {
                total[i] += new[lv[i]] - eff[b][lv[i]];
            }
            eff[b] = new;
        }
        for (b, (_, _)) in blocks.iter().enumerate() {
            let m_b = eff[b].iter().sum::<f64>() / eff[b].len() as f64;
            for e in &mut eff[b] {
                *e -= m_b;
            }
            mu += m_b;
            for t in &mut total {
                *t -= m_b;
            }
        }
        let s2 = if df >= 100.0 {
            let mut sums = vec![0.0; n_cells];
            for i in 0..n {
                sums[cells[i]] += y[i];
            }
            (0..n)
                .map(|i| (y[i] - sums[cells[i]] / cell_n[cells[i]]).powi(2))
                .sum::<f64>()
                .add(
                    // E[within-cell sum of squares]: (n − 1)/n of the
                    // conditional variances of a cell of n runs.
                    (0..n)
                        .map(|i| extra[i] * (cell_n[cells[i]] - 1.0) / cell_n[cells[i]])
                        .sum::<f64>(),
                )
                / df
        } else {
            let r: Vec<f64> = (0..n).map(|i| y[i] - mu - total[i]).collect();
            let m = r.iter().sum::<f64>() / nf;
            r.iter().map(|x| (x - m).powi(2)).sum::<f64>() / nf + extra_sum / nf
        };
        sigma2 = s2.max(0.05);
    }
    (mu, sigma2, tau2)
}
