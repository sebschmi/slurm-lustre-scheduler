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
| main-process throughput (D14) | measured in the pilot | with the TSE profile's greedy selector: remote jobs 99 / 51 / ~12 jobs/s at 20k / 40k / 100k jobs (Snakemake's hand-over cost per cycle grows with the ready jobs); with `--scheduler-subsample 4000`: 171 / 155 / 39 jobs/s; ILP for comparison: 308 / 265 / 118 jobs/s; P9 saves 0.65–1.05 ms of Snakemake CPU per remote job (ILP −15 to −22 %, greedy −3 to −8 %); one aggregate job with N inputs: 22 / 97 / 535 s (quadratic in N, Snakemake) | gap G2; pilot S5 |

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

Per job, the plugin's own main-process work in these micro-benchmarks is about 0.5 ms (conflict add + remove ~0.05 ms, batch ~0.18 ms, manifest ~0.06 ms, history record ~0.18 ms), dominated by the validating JSON writers. In the throughput runs below the Snakemake process spends 3.0–4.4 ms of CPU per remote job with the ILP selector (6–26 ms with greedy, where Snakemake's job selection dominates); the profile of an ILP run attributes roughly 40 % of it to the plugin (its JSON writers and `.tasks.json`/history writes), the rest to Snakemake's per-job postprocessing and job selection. These are the numbers before P9; P9 cut the plugin's part, see [P9](#p9-the-plugins-main-process-cost-30).

## Main-process throughput (D14)

Command: `python bench/main_process_throughput.py --workdir DIR --jobs N --timeout 14400 [--snakemake-jobs J] [--rate R/1s] [--scheduler greedy|ilp] [--scheduler-subsample S]` (fake Slurm on dx3; the real-cluster test plan runs the same script with `--slurm real` on turso). N independent trivial remote jobs (`echo` into `results/{i}/out.txt`) and one local target `all` with all N outputs as inputs; Snakemake `--jobs 50000 --max-jobs-per-timespan 1000/1s --latency-wait 5` unless a row says otherwise; plugin `status-interval 1`, `slurm-poll-interval 2`, `hold-time 2`, `calibration-runs 0`; the fake Slurm starts jobs at once. A worker runs its 2000 trivial tasks in ~2 s (~900 tasks/s), so the workers are never the bottleneck. The script reports the remote jobs and the aggregate target separately (review P8-1): Snakemake's handling of the one job with N inputs is quadratic in N (`Job.is_pipe_or_service_input`, jobs.py:949, loops over all dependencies for each input) and dominated the first version of these numbers. It records Snakemake's job selector (`--scheduler`, default `greedy` as in the TSE profile, and `--scheduler-subsample`) and counts the CPU of Snakemake's finished child processes separately (`snakemake_children_cpu_s`; the ILP solver runs as a child).

### Greedy selector (the TSE profile's setting)

The TSE profile, like TSE's own turso profile, sets `scheduler: "greedy"`: Snakemake's default ILP selector writes solver files into `TMPDIR` in every selection cycle, which TSE disabled on turso because of Lustre. These are the numbers for that configuration (review P8R2-1):

| run | remote jobs/s | Snakemake CPU per remote job (steady / incl. start-up) | one hand-over cycle | aggregate `all` (N inputs) | wall | Snakemake peak RSS | workers |
|---|---|---|---|---|---|---|---|
| 20,000, greedy | 99 | 10.0 / 13.2 ms | 15–20 s at the start | 22 s | 292 s | 451 MB | 12 |
| 40,000, greedy | 51 | 19.7 / 22.9 ms | 35–40 s at the start | 97 s | 1015 s | 841 MB | 23 |
| 100,000, greedy | **~12** (41,480 jobs in 3490 s, then the timeout) | — | 87–94 s at the start | — | > 3600 s | — | — |
| 20,000, greedy, subsample 4000 | 171 | 5.8 / 6.8 ms | 4–6 s | 22 s | 164 s | 479 MB | 12 |
| 40,000, greedy, subsample 4000 | 155 | 6.4 / 7.1 ms | 4–6 s | 89 s | 380 s | 884 MB | 22 |
| 100,000, greedy, subsample 4000 | 39 | 25.7 / 26.2 ms | 4–6 s, but stalls of ~7 and ~26 min | 535 s | 3141 s | 1809 MB | 53 |
| 100,000, greedy, subsample 4000, rate 4000/1s | 47 | 21.4 / 22.2 ms | stalls of ~3 and ~23 min | 551 s | 2755 s | 1789 MB | 55 |
| 100,000, greedy, subsample 4000, `jobs` 150000 (every job in flight) | **139** | 7.3 / 7.7 ms | 4–5 s; all handed over within ~8 min, no stall | 549 s | 1328 s | 1998 MB | 54 |

(2026-12-02, jobs `sls-p8-tp-greedy`, `sls-p8-tp-greedy-sub`, `sls-p8-tp-greedy-jobs150k`; JSON files and gzipped Snakemake logs in `tasks/sls-impl-p8/results/r3/` on dx3. A hand-over cycle is 1000 jobs, `max-jobs-per-timespan`. The 100,000-job greedy run without subsampling ran into its 3600 s timeout and wrote no JSON; its row is read from its log: the first job finished 125 s after the start, then 41,480 jobs finished in 3490 s (~12 jobs/s), and the hand-over cycles took 87–94 s in the first 15 min and 52–63 s in the last 10 min, with ~60,000 jobs still ready.)

What this shows:

- **Snakemake's hand-over, not the plugin, limits the remote jobs, and its cost grows with the number of ready jobs.** Snakemake hands over at most `max-jobs-per-timespan` jobs per pass of its scheduler loop, and every pass costs O(ready jobs): it collects the open jobs, calls `reset_params_and_resources()` for **every** ready job (before subsampling), then runs the selector. Snakemake's greedy selector is itself O(selected × ready) in pure Python (it recomputes its score over all candidates for each pick). So a 1000-job cycle takes ~17 s with 20,000 ready jobs, ~37 s with 40,000 and ~90 s with 100,000, and the throughput falls roughly as 1 / ready jobs: 99 → 51 → ~12 jobs/s. Raising `max-jobs-per-timespan` alone does not help, because the greedy cycle cost grows with the jobs it picks.
- **`--scheduler-subsample 4000`** bounds the selector's part (it picks from 4000 random ready jobs): 171 / 155 jobs/s at 20,000 / 40,000 jobs, 6–7 ms of Snakemake CPU per job, hand-over cycles of 4–6 s. It does not remove the O(ready) part of each pass.
- **At 100,000 jobs with `jobs: 50000` the main loop stalls.** With subsampling the first ~50,000 jobs were handed over at ~200 jobs/s, but once the in-flight limit `jobs: 50000` was reached with tens of thousands of jobs still ready, there were long periods (~7 and ~26 min; ~3 and ~23 min with rate 4000/1s) in which no job was handed over or reported finished while the Snakemake process stayed at 100 % CPU: 39 (47) jobs/s overall. Not profiled (ptrace is not permitted on dx3); Snakemake 9.27.1's source shows two amplifiers: every finished job wakes the scheduler loop once (`_proceed` releases the loop's semaphore), and with `max-jobs-per-timespan` every pass that finds ready jobs starts a 1-s timer thread that wakes the loop again (`_schedule_reevalutation`), so wake-ups accumulate while jobs are ready, and each pass costs O(ready jobs). (A verbose 20,000-job run with subsampling made ~200 passes per 1000-job hand-over.) **With `jobs` above the number of jobs (`--snakemake-jobs 150000`) there was no such stall:** all 100,000 jobs were handed over within ~8 min at ~200 jobs/s (finished jobs were reported in bursts meanwhile), then the loop had no ready jobs left; 139 jobs/s overall at 7.3 ms of Snakemake CPU per job. So keep `jobs:` above the number of jobs that can be ready at once.
- **One job with very many inputs is expensive in Snakemake** (with any selector): 22 s at 20,000 inputs, 89–97 s at 40,000, 535–551 s at 100,000 (×4 per doubling). TSE's aggregate rules (`compute_statistics_*`) have about 10⁴–10⁵ inputs each, so each costs seconds to minutes of main-process time; a single target over 10⁶ files would cost hours. This is Snakemake's cost, independent of the executor.
- **Memory:** Snakemake's RSS grows by ~18 KB per job (1.8 GB at 100,000; 2.0 GB with all of them in flight); extrapolated, a 1M-job DAG needs ~18 GB, more than half of turso's login node. `plan --serve` stays small (≤ 240 MB and ≤ 5 s CPU at 100,000).
- **For TSE:** after `build_tsalign` about 48,000 tsalign jobs become ready at once. With greedy alone that is the 40,000-job case: ~50 jobs/s, i.e. ~16 min only to hand them over, and ~5 min with `scheduler-subsample: 4000`. The TSE profile therefore sets `scheduler-subsample: 4000` and `jobs: 100000` (above the number of jobs that can be ready at once); run TSE per experiment target rather than as one DAG of ~10⁶ jobs. The pilot (S5) measures this on turso's login node, which is slower than dx3.
- **The plugin cannot fix this** through the executor interface: the cost is in Snakemake's scheduler loop. A fix belongs in Snakemake (coalesce the wake-ups; reset only the jobs a pass considers).

### Comparison: ILP selector (Snakemake's default; not used on turso)

The first D14 runs used Snakemake's default ILP selector (pulp + CBC). They are kept for comparison; **they do not apply to the TSE profile**. The bench counted only the main process's own CPU then, not the CBC child's.

| jobs | remote jobs/s | Snakemake CPU per remote job (steady / incl. start-up; main process only) | aggregate `all` (N inputs) | wall | Snakemake CPU total | Snakemake peak RSS | `plan --serve` CPU / RSS | workers |
|---|---|---|---|---|---|---|---|---|
| 20,000 | 308 | 3.0 / 3.6 ms | 21 s | 105 s | 95 s | 476 MB | 0.5 s / 54 MB | 13 |
| 40,000 | 265 | 3.3 / 3.8 ms | 83 s | 263 s | 238 s | 781 MB | 1.4 s / 101 MB | 24 |
| 100,000 | 118 | 4.4 / 4.9 ms | 530 s | 1462 s | 1027 s | 1664 MB | 7.6 s / 218 MB | 77 |

(2026-12-02, after the P7 review fixes; job `sls-p8-throughput`. "Steady" = Snakemake CPU between the first and the last finished remote job, per job.)

With ILP a hand-over cycle at 100,000 jobs took 16–19 s (greedy: ~90 s): the same O(ready) pass, but a selector that scales better than Snakemake's pure-Python greedy. The main process was busy for 52 % of the steady span; most of the rest is the CBC child's CPU, which these runs did not count. ILP would be the faster selector, but only with the main process's `TMPDIR` on a local disk rather than Lustre; that was not tested for turso.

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
| `seen-dirs-memory` | per job, 100,000 jobs | 2.43 KB | 1.21 KB (0.61 KB at 20,000 jobs) |

**Main-process throughput, remote jobs and the aggregate job separately (P8-1), both selectors.** The workflow of `bench/main_process_throughput.py` (N `work` jobs, one local `all` job over all of them; `--jobs 50000 --max-jobs-per-timespan 1000/1s`, no `--scheduler-subsample`), run through a measuring wrapper (`tasks/sls-impl-p9/scripts/throughput.py` on dx3, not in the repository; the bench script itself is P8's): the *remote phase* runs from the start until Snakemake prints `localrule all:` (the aggregate starts after the last remote job finished); its CPU is the Snakemake process's user+system time sampled at that moment (start-up and DAG included), divided by N. *Remote jobs/s* is N over the span from the first to the last `Finished jobid: … (Rule: work)` (1 s timestamps). The aggregate phase is the rest. Before = the plugin at commit 218d2c2 (P8 with P7's fixes), after = P9; each pair ran back to back, interleaved (before, after, before, after, …), on the same machine (2026-12-02, job `p9-e2e-bench2`; JSON files and logs in `tasks/sls-impl-p9/results/r2/` on dx3).

| selector | jobs | remote jobs/s, before → after | CPU ms per remote job, before → after | remote phase wall / CPU, after | aggregate job CPU (Snakemake), before / after | total CPU, before → after | peak RSS, before → after | workers, before / after |
|---|---|---|---|---|---|---|---|---|
| ILP | 20,000 | 308 → 408 | 3.65 → 2.83 (−0.82, −22 %) | 63 s / 57 s | 22.7 s / 21.9 s | 96 → 79 s | 473 → 427 MB | 13 / 13 |
| ILP | 40,000 | 269 → 318 | 3.76 → 3.12 (−0.65, −17 %) | 149 s / 125 s | 85.5 s / 84.8 s | 236 → 209 s | 802 → 744 MB | 24 / 25 |
| ILP | 100,000 | 116 → 123 | 4.98 → 4.25 (−0.73, −15 %) | 886 s / 425 s | 561 s / 549 s | 1059 → 973 s | 1728 → 1607 MB | 79 / 78 |
| greedy | 20,000 | 103 → 112 | 12.88 → 11.83 (−1.04, −8 %) | 239 s / 237 s | 22.3 s / 22.1 s | 280 → 259 s | 475 → 446 MB | 12 / 13 |
| greedy | 40,000 | 53 → 53 | 21.87 → 21.21 (−0.66, −3 %) | 846 s / 848 s | 86.5 s / 84.4 s | 961 → 933 s | 803 → 766 MB | 22 / 23 |

(The ILP CPU excludes the CBC solver's child process. The 100,000-job greedy run without subsampling takes over an hour, see above, and was not repeated here.)

- **The plugin's part of the remote-phase CPU dropped by about 0.65–1.05 ms per remote job with either selector.** With ILP that is −15 to −22 % of the Snakemake process's CPU and +6 to +33 % remote jobs/s. With greedy (no subsampling), Snakemake's job selection dominates (11–21 ms per job, growing with the ready jobs, see "Greedy selector" above), so the same saving is only −3 to −8 % and the throughput is set by Snakemake's hand-over (53 jobs/s at 40,000 before and after). With `scheduler-subsample: 4000` (the TSE profile; 6–7 ms per job in P8's runs, not re-measured here) the saving should be a correspondingly larger share.
- The aggregate job's cost is Snakemake's alone and unchanged (22 / 85 / ~550 s for 20k / 40k / 100k inputs, quadratic). At 100k jobs with ILP the remote phase is not CPU-bound in the Snakemake process (425 s of CPU in 886 s).
- Peak RSS dropped by 5–10 % (the interned dir sets, G5).

**Where the CPU goes now** (cProfile of the 20,000-job runs, before → after; cProfile roughly doubles the run time):

| | ILP | greedy |
|---|---|---|
| total profiled time | 201 → 163 s | 612 → 563 s |
| the plugin's own functions (self time) | 35.1 → 13.7 s | 37.5 → 14.5 s |
| its JSON writers (`formats.to_canonical`, cumulative) | 36.2 → 9.0 s | 42.5 → 10.2 s |
| Snakemake's job selector (`milp.select_jobs` / `greedy.select_jobs`, cumulative, 21 rounds) | 20.3 → 19.9 s (+ CBC child) | 134 → 128 s |
| `Job.is_pipe_or_service_input` (the aggregate job) | 48.4 → 47.9 s | 47.4 → 46.7 s |

The conflict map is below 1 s in all four. Snakemake's share is unchanged:

- `Job.is_pipe_or_service_input` (jobs.py:949), called once per input of a job when it starts (`Job.register`), loops over all dependencies for each input: ~48 s for the one 20,000-input aggregate job, 200 million `IOFile.__hash__` calls. Quadratic in a job's inputs; TSE's aggregate rules have thousands of inputs each.
- Per-job postprocessing (`JobScheduler._finish_jobs` → `Job.postprocess`, ~1 ms per job under cProfile), Snakemake's log emission (`logging.emit`) and `format_wildcards`/`shellcmd`.
- Job selection: with ILP the MILP scheduler (pulp) plus the `cbc` solver in a child process (its CPU is not in these numbers); with greedy, Snakemake's pure-Python `greedy.select_jobs` (O(selected × ready) per round) plus the per-pass reset of every ready job (see "Greedy selector" above).

**Not fixed here (Snakemake side):** the two quadratic or per-round costs above. Splitting a large aggregate into several smaller ones (or giving the targets on the command line) avoids the first.

## Reproducing

All three Rust benches and both Python scripts run from a checkout with the wheel installed in the active environment (`maturin build --release && pip install dist/*.whl`); set `TMPDIR` to a scratch directory on a local disk. The Python sections are independent (`run()` in `bench/plugin_hot_paths.py` lists them); `--max-jobs 100000` skips the 1M-job sections (about 1 min instead of 9).
