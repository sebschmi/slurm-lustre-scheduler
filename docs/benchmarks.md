# Benchmarks of the hot paths

Plan §7 asks for benchmarks of the hot paths: fit, predict, pack, conflict check, manifest parsing. They are **local** benchmarks: CI compiles the Rust benches (`cargo clippy --all-targets`) and runs the Python scripts at tiny sizes (`tests/python/test_benches.py`), but timings on shared CI runners would be noise, so the numbers are recorded here.

**Machine:** dx3, AMD Ryzen Threadripper PRO 5975WX (32 cores, 64 threads), Linux 6.8, data on ZFS (`/abga/work`), shared with other users (load ~2 during the runs). rustc 1.99.0 (release profile), Python 3.12.3, Snakemake 9.27.1. **Every benchmark is single-threaded** (the Rust benches use one thread; the Python code is pure Python; `RAYON_NUM_THREADS` etc. play no role). The data are synthetic and shaped like the TSE workflow (template-switch-experiments): its wildcard and path structure, about one run per (parameter set, input, version) cell. Date: 2026-12-02, commit of this file.

## Summary against the targets

| hot path | target (plan) | measured | verdict |
|---|---|---|---|
| start-up fit, 1M history records, incl. reading and parsing the files | < 10 s (plan §5.1, R7) | 5.0 s (3.0 read + parse + dedup, 0.7 load, 1.3 fit) | met |
| warm refit after +1 % records | (off the critical path) | 0.9 s | fine |
| predict | (fast) | 1.1 µs per prediction | fine |
| pack 50,000 held tasks | < 200 ms (plan §6 P5, S20) | 102 ms in the planner; 182 ms over the `plan --serve` pipe incl. JSON | met |
| conflict check, per job (TSE layout, up to 100k jobs in flight) | (none) | add 29–43 µs, remove 3–9 µs | fine; superlinear at 1M (G9) |
| conflict check, forbidden layout (all jobs share one dir) | (none) | quadratic: 8000 jobs in flight 42 s to add | gap G3 (docs say: never use such layouts) |
| manifest parsing (2000-task worker) | (none) | 127 ms per worker = 63 µs per task | fine |
| main-process throughput (D14) | measured in the pilot | 238 jobs/s at 20k jobs, 68 jobs/s at 100k (CPU per job grows with the workflow size) | gap G2; pilot S5 |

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
| cold fit (time 12 sweeps, memory 11 sweeps, converged) | 1.23–1.28 s |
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
| `local-conflicts` (end of run): remote jobs seen vs. local jobs | 100,000 / 50,000 | 2.6 s |
| | 1,000,000 / 500,000 | 136 s (gap G9) |
| `seen-dirs-memory`: directory sets kept per remote job for that check | 100,000 / 1,000,000 jobs | 2.43 KB per job (243 MB / 2.43 GB) |
| `closures`: related jobs of each local job (`Executor._local_jobs`), TSE-shaped DAG | 100,000 / 1,000,000 remote jobs (101,001 / 1,001,001 local) | 0.21 s / 2.9 s |
| `manifest`: `read_with_header` + `ManifestSummary`, 2000 tasks (713 KB) | per worker | 127 ms (63 µs per task; 500 workers = 1M tasks: 63 s in total) |
| `batch`: build + serialize a 2000-task `batch.json` (1.5 MB, validated canonical JSON) | per worker | 10 ms + 358 ms (184 µs per task) |
| `history-line`: serialize one history record | 100,000 records | 183 µs per record |

Per job, the plugin's own main-process work is therefore about 0.5 ms (conflict add + remove ~0.05 ms, batch ~0.18 ms, manifest ~0.06 ms, history record ~0.18 ms), dominated by the validating JSON writers. That is small against Snakemake's own per-job cost (below), but it is the first place to optimize if the pilot shows the plugin's status thread as the bottleneck.

## Main-process throughput (D14)

Command: `python bench/main_process_throughput.py --workdir DIR --jobs N [--snakemake-jobs J] [--rate R/1s]` (fake Slurm on dx3; the real-cluster test plan runs the same script with `--slurm real` on turso). N independent trivial jobs (`echo` into `results/{i}/out.txt`), Snakemake `--jobs 50000 --max-jobs-per-timespan 1000/1s --latency-wait 5`; plugin `status-interval 1`, `slurm-poll-interval 2`, `hold-time 2`, `calibration-runs 0`; the fake Slurm starts jobs at once. A worker runs its 2000 trivial tasks in ~2 s (~900 tasks/s), so the workers are never the bottleneck.

| jobs | Snakemake `--jobs` | wall | jobs/s (finished span) | Snakemake CPU | CPU per job | Snakemake peak RSS | `plan --serve` CPU / RSS | workers |
|---|---|---|---|---|---|---|---|---|
| 20,000 | 50,000 | 99 s | 238 | 93 s | 4.6 ms | 448 MB | 0.6 s / 54 MB | 14 |
| 40,000 | 100,000 | 273 s | 164 | 245 s | 6.1 ms | 785 MB | 1.2 s / 101 MB | 25 |
| 40,000 | 10,000 | 300 s | 148 | 264 s | 6.6 ms | 719 MB | 1.4 s / 100 MB | 25 |
| 100,000 | 50,000 | 1569 s | 68 | 1130 s | 11.3 ms | 1671 MB | 7.4 s / 211 MB | 62 |

**The main process is CPU-bound on one core, and its CPU time per job grows with the size of the workflow** (4.6 ms at 20k jobs, 11.3 ms at 100k), so the total grows faster than linearly. Snakemake's `--jobs` (10,000 vs 100,000 in flight) hardly matters. `plan --serve` is negligible. Snakemake's RSS grows by ~13–17 KB per job. Extrapolated naively to TSE's ~1M jobs in one DAG this would be ~15+ GB of RSS and well over a day of main-process CPU: **a single 1M-job run from turso's 4-core / 31 GB login node is not feasible as is** (gap G2); run TSE per experiment target, and measure on turso (pilot S5).

Where the time goes (cProfile of the 20,000-job run; cProfile roughly doubles the run time, 199 s profiled): the plugin's `check_active_jobs` 78 s and `run_jobs` 66 s cumulative, both including the Snakemake callbacks they trigger (`report_job_submission`/`report_job_success` → Snakemake's per-job postprocessing, 63 s in `_finish_jobs`); within the plugin, the validating JSON writers (`formats.to_canonical`: `.tasks.json`, `batch.json`, history lines) take 38 s and the conflict check 36 s, of which 24 s is the end-of-run `local_conflicts` for the one local target job with 20,000 inputs; Snakemake's job selection 31 s. One Snakemake hot spot is quadratic in a job's number of inputs: `Job.is_pipe_or_service_input` (jobs.py:949) loops over all dependencies for each input, 46 s for the 20,000-input target job (TSE's aggregate rules have thousands of inputs). Which part grows with the workflow size was not profiled at 100k (ptrace is not permitted on dx3, so no py-spy); the pilot should profile it if S5 confirms the trend.

## Reproducing

All three Rust benches and both Python scripts run from a checkout with the wheel installed in the active environment (`maturin build --release && pip install dist/*.whl`); set `TMPDIR` to a scratch directory on a local disk. The Python sections are independent (`run()` in `bench/plugin_hot_paths.py` lists them); `--max-jobs 100000` skips the 1M-job sections (about 1 min instead of 9).
