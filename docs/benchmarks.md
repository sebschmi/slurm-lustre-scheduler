# Benchmarks of the hot paths

Plan §7 asks for benchmarks of the hot paths: fit, predict, pack, conflict check, manifest parsing. They are **local** benchmarks: CI compiles the Rust benches (`cargo clippy --all-targets`) and runs the Python scripts at tiny sizes (`tests/python/test_benches.py`), but timings on shared CI runners would be noise, so the numbers are recorded here.

**Machine:** dx3, AMD Ryzen Threadripper PRO 5975WX (32 cores, 64 threads), Linux 6.8, data on ZFS (`/abga/work`), shared with other users (load ~2 during the runs). rustc 1.99.0 (release profile), Python 3.12.3, Snakemake 9.27.1. **The fit uses 2 threads** (its time and memory targets in parallel, as in `plan --serve`); **everything else is single-threaded** (the other Rust benches use one thread; the Python code is pure Python; `RAYON_NUM_THREADS` etc. play no role). The data are synthetic and shaped like the TSE workflow (template-switch-experiments): its wildcard and path structure, about one run per (parameter set, input, version) cell. Date: 2026-12-02, commit of this file.

## Summary against the targets

| hot path | target (plan) | measured | verdict |
|---|---|---|---|
| start-up fit, 1M history records, incl. reading and parsing the files | < 10 s (plan §5.1, R7) | 5.0 s (3.0 read + parse + dedup, 0.7 load, 1.3 fit) | met |
| warm refit after +1 % records | (off the critical path) | 0.9 s | fine |
| predict | (fast) | 1.1 µs per prediction | fine |
| pack 50,000 held tasks | < 200 ms (plan §6 P5, S20) | 102 ms in the planner; 182 ms over the `plan --serve` pipe incl. JSON | met |
| conflict check, per job (TSE layout, up to 1M jobs in the map) | (none) | add 8–16 µs, remove 3–4 µs (P9; P8: 29–155 / 3–59 µs) | fine (G9 closed in P9) |
| conflict check, forbidden layout (all jobs share one dir) | (none) | linear: 8000 jobs in flight 0.06 s to add (P9; P8: 42 s, quadratic) | fine (G3 closed in P9; the jobs still run one after another) |
| manifest parsing (2000-task worker) | (none) | 127 ms per worker = 63 µs per task | fine |
| main-process throughput (D14) | measured in the pilot | remote jobs: 308 / 265 / 118 jobs/s at 20k / 40k / 100k jobs (3.0 / 3.3 / 4.4 ms Snakemake CPU per job); one aggregate job with N inputs: 21 / 83 / 530 s (quadratic in N, Snakemake) | gap G2; pilot S5 |

## Rust

Commands (from the repository root, `TMPDIR` set to a scratch dir):

```sh
cargo bench -p sls-predict --bench fit -- 1000000 10000 --files   # start-up path from history files
cargo bench -p sls-predict --bench fit -- 1000000 10000           # records generated in memory
cargo bench -p sls-pack --bench pack -- 50000
cargo bench -p sls-pack --bench pack -- 200000
cargo bench -p slurm-lustre-scheduler --bench plan_serve           # 50,000 tasks over pipes
```

**Fit and predict** (`crates/sls-predict/benches/fit.rs`; 1,000,000 records of one rule: 6 wildcards with 1440 parameter sets, 1000 inputs, 3 versions in 2 factor groups, 5 % censored):

| step | time |
|---|---|
| write the history file (598 MB JSONL; not part of start-up) | 1.13 s |
| read + parse + deduplicate (`store::read_rule_history`, as `plan --serve` does at start-up) | 2.96 s |
| load into `HistoryData` | 0.73 s (1.32 s when built from records in memory) |
| cold fit (time 12 sweeps, memory 11 sweeps, converged; 2 threads) | 1.23–1.28 s |
| fit with a fixed 10 sweeps | 1.02–1.06 s |
| warm refit after adding 1 % (6 sweeps each) | 0.91–0.96 s |
| **start-up total** (read + load + fit) | **4.98 s** |
| predict, 10,000 queries | 10.7 ms (1.07 µs each) |
| `model.json` snapshot: 48.1 MB; build + serialize / parse + restore | 0.11–0.18 s / 0.26–0.42 s |

On turso the history files live on Lustre: reading 600 MB there may take longer than on dx3's local ZFS; the fit runs on a background thread of `plan --serve` and does not block the plugin (predictions come from the last `model.json` or the cold start until it is done).

**Packing** (`crates/sls-pack/benches/pack.rs`; TSE-like tasks: median ~1 s, heavy tail, 10–300 MB, 10 % with 4 threads; default settings):

| tasks | add | pack, rule 1 (all packable) | pack 1500, no rule fires | pack, rule 5 (calibration sample) |
|---|---|---|---|---|
| 50,000 | 40 ms | 102 ms (32 workers) | 1.1 ms | 74 ms |
| 200,000 | 157 ms | 535 ms (130 workers) | 1.1 ms | 395 ms |

**`plan --serve` over pipes** (`crates/slurm-lustre-scheduler/benches/plan_serve.rs`; with a 200,000-record history fitted in the background): add 50,000 tasks in one request 308 ms (16 MB reply); pack them 182 ms (7.7 MB reply); worst of 20 packs of 1500 tasks where nothing fires 69 ms; observe bursts of 100 / 1000 / 10,000 records 1.7 / 11.6 / 64 ms.

## Python (plugin, main process)

Command: `PYTHONPATH=python python bench/plugin_hot_paths.py [--max-jobs N] [--json FILE]` (`--quick` is the CI smoke size). Total run time 8 min 52 s, peak RSS 6.2 GB (the 1M-job sections).

TSE layout: each tsalign-like job writes `log.txt` and `statistics-raw.toml` into its own leaf directory (three levels of ~400 characters below `alignments/tsalign/`) and reads its sequence pair from the shared flat `test_sequences/` directory, its config and the binary.

| section | size | result |
|---|---|---|
| `conflicts`: add / remove (all jobs in the map at once) | 10,000 jobs | 29 µs / 2.5 µs per job |
| | 100,000 jobs | 43 µs / 8.7 µs per job |
| | 1,000,000 jobs | 155 µs / 59 µs per job (`bisect.insort` into a list is O(n): gap G9) |
| `conflicts-serialized`: every job writes into one `logs/align/` dir | 1000 / 2000 / 4000 / 8000 jobs | add 0.58 / 2.4 / 10.1 / 42.3 s in total (quadratic, gap G3); remove 0.05 / 0.23 / 1.1 / 4.9 s |
| `local-conflicts` (end of run): remote jobs seen vs. local jobs | 100,000 / 50,000 | 3.0 s |
| | 1,000,000 / 500,000 | 60 s (after P7's R2-7 fix, which indexes the local jobs and looks up each remote job once; before: 136 s). Linear in the remote jobs; the 500,000 local jobs' index inserts are the O(n) part (G9). With TSE's few aggregate local jobs it is seconds. |
| `seen-dirs-memory`: directory sets kept per remote job for that check | 100,000 / 1,000,000 jobs | 2.43 KB per job (243 MB / 2.43 GB) |
| `closures`: related jobs of each local job (`Executor._local_jobs`), TSE-shaped DAG | 100,000 / 1,000,000 remote jobs (101,001 / 1,001,001 local) | 0.21 s / 2.9 s |
| `manifest`: `read_with_header` + `ManifestSummary`, 2000 tasks (713 KB) | per worker | 127 ms (63 µs per task; 500 workers = 1M tasks: 63 s in total) |
| `batch`: build + serialize a 2000-task `batch.json` (1.5 MB, validated canonical JSON) | per worker | 10 ms + 358 ms (184 µs per task) |
| `history-line`: serialize one history record | 100,000 records | 183 µs per record |

Per job, the plugin's own main-process work in these micro-benchmarks is about 0.5 ms (conflict add + remove ~0.05 ms, batch ~0.18 ms, manifest ~0.06 ms, history record ~0.18 ms), dominated by the validating JSON writers. In the throughput runs below the Snakemake process spends 3.0–4.4 ms of CPU per remote job; the profile there attributes roughly 40 % of it to the plugin (its JSON writers and `.tasks.json`/history writes), the rest to Snakemake's per-job postprocessing and job selection.

## Main-process throughput (D14)

Command: `python bench/main_process_throughput.py --workdir DIR --jobs N --timeout 14400 [--snakemake-jobs J] [--rate R/1s]` (fake Slurm on dx3; the real-cluster test plan runs the same script with `--slurm real` on turso). N independent trivial remote jobs (`echo` into `results/{i}/out.txt`) and one local target `all` with all N outputs as inputs; Snakemake `--jobs 50000 --max-jobs-per-timespan 1000/1s --latency-wait 5`; plugin `status-interval 1`, `slurm-poll-interval 2`, `hold-time 2`, `calibration-runs 0`; the fake Slurm starts jobs at once. A worker runs its 2000 trivial tasks in ~2 s (~900 tasks/s), so the workers are never the bottleneck. The script reports the remote jobs and the aggregate target separately (review P8-1): Snakemake's handling of the one job with N inputs is quadratic in N (`Job.is_pipe_or_service_input`, jobs.py:949, loops over all dependencies for each input) and dominated the first version of these numbers.

| jobs | remote jobs/s | Snakemake CPU per remote job (steady / incl. start-up) | aggregate `all` (N inputs) | wall | Snakemake CPU total | Snakemake peak RSS | `plan --serve` CPU / RSS | workers |
|---|---|---|---|---|---|---|---|---|
| 20,000 | 308 | 3.0 / 3.6 ms | 21 s | 105 s | 95 s | 476 MB | 0.5 s / 54 MB | 13 |
| 40,000 | 265 | 3.3 / 3.8 ms | 83 s | 263 s | 238 s | 781 MB | 1.4 s / 101 MB | 24 |
| 100,000 | 118 | 4.4 / 4.9 ms | 530 s | 1462 s | 1027 s | 1664 MB | 7.6 s / 218 MB | 77 |

(2026-12-02, after the P7 review fixes; job `sls-p8-throughput`. "Steady" = Snakemake CPU between the first and the last finished remote job, per job.)

What this shows:

- **One job with very many inputs is expensive in Snakemake:** 21 s at 20,000 inputs, 83 s at 40,000, 530 s at 100,000 (×4 per doubling). TSE's aggregate rules (`compute_statistics_*`) have about 10⁴–10⁵ inputs each, so each costs seconds to minutes of main-process time; a single target over 10⁶ files would cost hours. This is Snakemake's cost, independent of the executor.
- **Remote jobs:** the CPU per remote job grows only mildly with the workflow size (3.0 → 4.4 ms from 20k to 100k), but the throughput drops more (308 → 118 jobs/s), and at 100k the Snakemake process is busy only ~57 % of the span. The rate rises over the run: in the 100k run 4,000 jobs finished in the first minute and 15,000 in the last, and 40 of the 77 workers were submitted by rule 3 ("nothing more can arrive"), i.e. the plugin had drained what Snakemake had handed over. So the limit is how fast Snakemake selects and hands over jobs while many are pending, not the plugin or the workers. The exact cause in Snakemake was not profiled at 100k (ptrace is not permitted on dx3).
- **Memory:** Snakemake's RSS grows by ~16 KB per job (1.66 GB at 100k); extrapolated, a 1M-job DAG needs ~16 GB, half of turso's login node. `plan --serve` stays small.
- **For TSE (~10⁶ jobs in total):** run it per experiment target rather than as one DAG, until the pilot (S5) has measured turso's login node.

Where the time goes (cProfile of the earlier 20,000-job run, 199 s under cProfile; `tasks/sls-impl-p8/results/snakemake-20k.prof` on dx3): Snakemake's handling of `all` (`is_pipe_or_service_input`, 46 s) and its per-job postprocessing (`_finish_jobs`, 63 s cumulative incl. that) and job selection (31 s); in the plugin, the validating JSON writers (`formats.to_canonical`: `.tasks.json`, `batch.json`, history lines) 38 s, and the end-of-run local-conflict check for `all`'s 20,000 inputs 24 s (before P7's R2-7 fix; it is linear now). Without the `all`-related parts (70 s), the plugin's share of the remaining ~130 s is roughly 40 % (~55 s).

## P9: the plugin's main-process cost (#30)

P9 made the plugin's own per-job work cheaper: the conflict map keeps per-directory queues instead of one blocker record per conflicting pair (G3), a trie instead of a sorted list (G9), the end-of-run `local_conflicts` uses dict lookups, the JSON writers skip the read-back validation unless `SLS_VALIDATE_WRITES=1` (the tests set it) and use the C JSON encoder, and the dir sets kept per remote job share their strings (G5). Same machine, Python 3.12.3, Snakemake 9.27.1; load 2–5 from other users.

**Hot paths** (`bench/plugin_hot_paths.py` sections, single-threaded):

| section | size | P8 code | P9 |
|---|---|---|---|
| `batch`: build + serialize a 2000-task `batch.json` | per task | 190 µs | 25 µs |
| `history-line` | per record | 194 µs | 19 µs |
| `conflicts`: add / remove (TSE layout) | 10,000 jobs | 32 / 2.9 µs | 8 / 3.3 µs |
| | 100,000 jobs | 46 / 8.9 µs | 15 / 3.7 µs |
| | 1,000,000 jobs | 155 / 59 µs (P8 run) | 16 / 3.7 µs |
| `conflicts-serialized`: all jobs write into one dir | 2000 jobs, add | 2.5 s | 0.012 s |
| | 8000 jobs, add | 42.3 s (P8 run) | 0.064 s |
| `local-conflicts` | 100,000 remote / 50,000 local | 2.8 s | 0.27 s |
| | 1,000,000 / 500,000 | 136 s (P8 run) | 3.6 s |
| `seen-dirs-memory` | per job | 2.43 KB | 1.21 KB |

**Main-process throughput, remote jobs and the aggregate job separately (P8-1).** The workflow of `bench/main_process_throughput.py` (N `work` jobs, one local `all` job over all of them), run through a measuring wrapper (`tasks/sls-impl-p9/scripts/throughput.py` on dx3, not in the repository; the bench script itself is P8's): the *remote phase* runs from the start until Snakemake prints `localrule all:` (the aggregate starts after the last remote job finished); its CPU is the Snakemake process's user+system time sampled at that moment (start-up and DAG included), divided by N. *Remote jobs/s* is N over the span from the first to the last `Finished jobid: … (Rule: work)` (1 s timestamps). The aggregate phase is the rest. Both columns ran back to back on the same machine (P8 code = commit 2b6789f).

| jobs | remote jobs/s, P8 → P9 | CPU ms per remote job, P8 → P9 | remote phase wall / CPU, P9 | aggregate job CPU (Snakemake), P8 / P9 | total CPU, P8 → P9 | peak RSS, P8 → P9 | workers |
|---|---|---|---|---|---|---|---|
| 20,000 | 318 → 408 | 3.54 → 2.78 | 61 s / 56 s | 22 s / 22 s | 93 → 77 s | 441 → 422 MB | 13–14 |
| 40,000 | 269 → 315 | 3.76 → 3.13 | 151 s / 125 s | 86 s / 86 s | 237 → 211 s | 749 → 759 MB | 24–26 |
| 100,000 | 118 → 127 | 4.87 → 4.13 | 863 s / 413 s | 535 s / 547 s | 1021 → 960 s | 1680 → 1599 MB | 57–75 |

The plugin's part of the remote-phase CPU dropped by about 0.6–0.75 ms per job (−16 to −22 %); what is left is mostly Snakemake's. The aggregate job's cost is Snakemake's alone and quadratic in its number of inputs (22 / 86 / ~540 s for 20k / 40k / 100k inputs). At 100k jobs the remote phase is no longer CPU-bound in the Snakemake process (413 s of CPU in 863 s); see below.

**Where the CPU goes now** (cProfile of the 20,000-job run, self time; cProfile roughly doubles the run time; P8 code → P9): total 199 → 159 s; the plugin's own functions 33.2 → 13.7 s (the JSON writers 38 s cumulative → 9.8 s, mostly `_encode`; the conflict map below 1 s). Snakemake's share is unchanged:

- `Job.is_pipe_or_service_input` (jobs.py:949), called once per input of a job when it starts (`Job.register`), loops over all dependencies for each input: 49.6 s for the one 20,000-input aggregate job, 200 million `IOFile.__hash__` calls. Quadratic in a job's inputs; TSE's aggregate rules have thousands of inputs each.
- Per-job postprocessing (`JobScheduler._finish_jobs` → `Job.postprocess`): 20.8 s for 20,000 jobs (~1 ms per job under cProfile); Snakemake's log emission (`logging.emit`) 16.4 s; `format_wildcards`/`shellcmd` 7.7 s.
- Job selection: the MILP scheduler (`milp.select_jobs`, pulp) 19.2 s in 21 rounds, plus the `cbc` solver in a child process (its CPU is not in these numbers).

**Not fixed here (Snakemake side):** the two quadratic or per-round costs above. Splitting a large aggregate into several smaller ones (or giving the targets on the command line) avoids the first.

## Reproducing

All three Rust benches and both Python scripts run from a checkout with the wheel installed in the active environment (`maturin build --release && pip install dist/*.whl`); set `TMPDIR` to a scratch directory on a local disk. The Python sections are independent (`run()` in `bench/plugin_hot_paths.py` lists them); `--max-jobs 100000` skips the 1M-job sections (about 1 min instead of 9).
