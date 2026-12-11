# Benchmarks of the hot paths

Plan §7 asks for benchmarks of the hot paths: fit, predict, pack, conflict check, manifest parsing. They are **local** benchmarks: CI compiles the Rust benches (`cargo clippy --all-targets`) and runs the Python scripts at tiny sizes (`tests/python/test_benches.py`), but timings on shared CI runners would be noise, so the numbers are recorded here.

**Machine:** dx3, AMD Ryzen Threadripper PRO 5975WX (32 cores, 64 threads), Linux 6.8, data on ZFS (`/abga/work`), shared with other users (load ~2 during the runs). rustc 1.99.0 (release profile), Python 3.12.3, Snakemake 9.27.1. **The fit uses 2 threads** (its time and memory targets in parallel, as in `plan --serve`); **everything else is single-threaded** (the other Rust benches use one thread; the Python code is pure Python; `RAYON_NUM_THREADS` etc. play no role). The data are synthetic and shaped like the TSE workflow (template-switch-experiments): its wildcard and path structure, about one run per (parameter set, input, version) cell. Date: 2026-12-02, commit of this file.

**Snakemake (P11):** the numbers below were measured with stock Snakemake 9.27.1 unless a row says "fork". Since P11 the plugin is developed on Sebastian's fork (the rows marked "fork" were measured with 9.27.2+sls1; the pin is now 9.27.2+sls2, which only adds the fix of a SIGINT lost while Snakemake logs; user guide, "Installation"; `pip install -r requirements-dev.txt` installs it), which removes the main-process stalls described under D14; to measure stock Snakemake, install `snakemake==9.27.x` into the bench's environment instead. The bench records the Snakemake version in its JSON result (`snakemake_version`).

## Summary against the targets

| hot path | target (plan) | measured | verdict |
|---|---|---|---|
| start-up fit, 1M history records, incl. reading and parsing the files | < 10 s (plan §5.1, R7) | 5.0 s (3.0 read + parse + dedup, 0.7 load, 1.3 fit) | met |
| warm refit after +1 % records | (off the critical path) | 0.9 s | fine |
| predict | (fast) | 1.1 µs per prediction | fine |
| pack 50,000 held tasks | < 200 ms (plan §6 P5, S20) | 102 ms in the planner; 182 ms over the `plan --serve` pipe incl. JSON | met |
| conflict check, per job (TSE layout, up to 1M jobs in the map) | (none) | add 9–17 µs, remove 3–4 µs (P9; P8: 29–155 / 2.5–59 µs) | fine (G9 closed in P9) |
| conflict check, forbidden layout (all jobs share one dir) | (none) | linear: 8000 jobs in flight 0.07 s to add (P9; P8: 42 s, quadratic) | fine (G3 closed in P9; the jobs still run one after another) |
| manifest parsing (2000-task worker) | (none) | 127 ms per worker = 63 µs per task | fine |
| worker cap (P10, D16): `pack` with 1M held tasks | (none) | at the cap 0.2 s, with one free slot 0.6 s (before P10's change: classification alone 0.7 s, full pack 3.2 s) | fine |
| memory per held job (P10, D16) | (none) | the plugin ~9.8 KB per TSE-shaped held job (100k and 1M), `plan --serve` ~1.6–2.1 KB per held task | flagged: ~12 KB per held job on top of Snakemake's ~20 KB |
| main-process throughput (D14) | measured in the pilot | with the TSE profile's greedy selector: remote jobs 99 / 51 / ~12 jobs/s at 20k / 40k / 100k jobs (Snakemake's hand-over cost per cycle grows with the ready jobs); with `--scheduler-subsample 4000`: 171 / 155 / 39 jobs/s; ILP for comparison: 308 / 265 / 118 jobs/s; P9 saves 0.65–1.05 ms of Snakemake CPU per remote job (ILP −15 to −22 %, greedy −3 to −8 %); one aggregate job with N inputs: 22 / 97 / 535 s (quadratic in N, Snakemake) | met on turso (pilot S5, #28): hand-over 1.2–1.6× dx3's time, 10–19 ms Snakemake CPU per remote job, ≤ 2 GiB at 100k ([below](#real-cluster-the-turso-pilot-28)) |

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

Command: `python bench/main_process_throughput.py --workdir DIR --jobs N --timeout 14400 [--snakemake-jobs J] [--rate R/1s] [--scheduler greedy|ilp] [--scheduler-subsample S]` (fake Slurm on dx3; the real-cluster test plan runs the same script with `--slurm real` on turso). N independent trivial remote jobs (`echo` into `results/{i}/out.txt`) and one local target `all` with all N outputs as inputs; Snakemake `--jobs 50000 --max-jobs-per-timespan 1000/1s --latency-wait 5` unless a row says otherwise; plugin `status-interval 1`, `slurm-poll-interval 2`, `hold-time 2`, `calibration-runs 0`, `cancel-wait 30` (it only matters at a stop: below the bench's 60-s grace; "Stopping" in the script's docstring); the fake Slurm starts jobs at once. A worker runs its 2000 trivial tasks in ~2 s (~900 tasks/s), so the workers are never the bottleneck. The script reports the remote jobs and the aggregate target separately (review P8-1): Snakemake's handling of the one job with N inputs is quadratic in N (`Job.is_pipe_or_service_input`, jobs.py:949, loops over all dependencies for each input) and dominated the first version of these numbers. It records Snakemake's job selector (`--scheduler`, default `greedy` as in the TSE profile, and `--scheduler-subsample`) and counts the CPU of Snakemake's finished child processes separately (`snakemake_children_cpu_s`; the ILP solver runs as a child).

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

(2026-12-02, jobs `sls-p8-tp-greedy`, `sls-p8-tp-greedy-sub`, `sls-p8-tp-greedy-jobs150k`; JSON files and gzipped Snakemake logs in `tasks/sls-impl-p8/results/r3/` on dx3. A hand-over cycle is 1000 jobs, `max-jobs-per-timespan`. The 100,000-job greedy run without subsampling ran into its 3600 s timeout and wrote no JSON; its row is read from its log: the first job finished 125 s after the start, then 41,480 jobs finished in 3490 s (~12 jobs/s), and the hand-over cycles took 87–94 s in the first 15 min and 52–63 s in the last 10 min, with ~53,000 jobs not yet handed over.)

What this shows:

- **Without subsampling, Snakemake's hand-over limits the remote jobs, and its cost grows with the number of ready jobs.** Snakemake hands over at most `max-jobs-per-timespan` jobs per pass of its scheduler loop. Each pass collects the open jobs (O(ready jobs)) and runs the selector, and Snakemake's greedy selector is O(picks × candidates) in pure Python (it recomputes its score over all candidates for each pick). So a 1000-job cycle takes ~17 s with 20,000 ready jobs, ~37 s with 40,000 and ~90 s with 100,000, and the throughput falls roughly as 1 / ready jobs: 99 → 51 → ~12 jobs/s. Raising `max-jobs-per-timespan` does not help here, because greedy's cycle cost grows with the number of jobs it picks.
- **`--scheduler-subsample 4000`** bounds the selector's cost (it picks from 4000 random ready jobs; the cycle is then dominated by greedy's 1000 × 4000 work): 171 / 155 jobs/s at 20,000 / 40,000 jobs, 6–7 ms of Snakemake CPU per job, hand-over cycles of 4–6 s. With subsampling, a higher rate does speed up the hand-over: 4000/1s handed over ~360 jobs/s before the stall described next, 1000/1s ~210 jobs/s; it does not prevent the stall (47 vs. 39 jobs/s overall, dominated by the stall lengths).
- **At 100,000 jobs with `jobs: 50000` everything stalls once the in-flight limit is reached.** With subsampling the first ~50,000 jobs were handed over at ~200 jobs/s. The stall began exactly when 50,000 jobs were in flight (held in the plugin, queued or running) while tens of thousands were still ready: for ~7 and ~26 min (~3 and ~23 min with rate 4000/1s) no job was handed over, no job was reported finished and **no worker was submitted** (6 and 29 min between worker submissions, with ~23,000 handed-over jobs held in the plugin), while the Snakemake process stayed at 100 % CPU; 39 (47) jobs/s overall. Mechanism, from Snakemake 9.27.1's source and stack samples taken during a reproduced stall (review P8R3-5, `tasks/sls-impl-p8-review3/results/` on dx3):
  - **Snakemake's scheduler loop spins.** Every finished job wakes the loop once (`_proceed` releases its semaphore), and with `max-jobs-per-timespan` every pass that finds ready jobs starts a 1-s timer that wakes it again (`_schedule_reevalutation`). So wake-ups are conserved and never die out while ready jobs exist. At the limit every pass selects nothing but still computes `remaining_jobs` (a walk over all unfinished jobs of the DAG) and greedy's set-up over the subsample, **while holding the scheduler lock**.
  - **The plugin's status thread is starved.** That thread does Snakemake's per-job submission bookkeeping for each worker (`report_job_submission` → `Job.register` → an incomplete marker file per job), and every finished job it reports needs the scheduler lock (`_proceed`). Against the spinning, CPU-bound main thread it rarely gets the GIL back after a file write, and it waits for the lock. So workers are not submitted and finished jobs are not reported, which keeps the in-flight count at the limit.
  - The same starvation, milder, without the limit: with `jobs` 150000 the plugin submitted one worker per ~23 s while Snakemake was handing over ~200 jobs/s, reported no finished job for 4 min, and submitted 33 workers at once when the hand-over ended.

  **With `jobs` above the number of jobs (`--snakemake-jobs 150000`) there was no long stall:** all 100,000 jobs were handed over within ~8 min, then the loop had no ready jobs left; 139 jobs/s overall at 7.3 ms of Snakemake CPU per job. This is a single run on the fake Slurm, where a worker ends ~2 s after its submission.
- **The same spin under a local-job cap** (review P8R4-1, `tasks/sls-impl-p8-review4/results/` on dx3): any resource that keeps ready jobs from being selected makes the loop spin, not only `jobs`. With the TSE profile's `local_slots=2` and a backlog of ready local jobs, every pass runs the selector over the blocked jobs, finds nothing and wakes itself again. Plain Snakemake, 1500 local jobs of 50 ms, 2 slots (ideal 37.5 s): 53.7 s at 100 % CPU with 50,000 pending jobs in the DAG (3038 passes that selected nothing), 44.4 s with a small DAG, 3.5 s without the cap. With the plugin and the fake Slurm, 10,000 remote jobs each followed by a small TSE-like local job: with the cap the local jobs passed at ~9 jobs/s with Snakemake at 100 % CPU (~19 min for all), without it all 20,001 jobs took 136 s. TSE's ~48,000 local `tsalign_statistics_files` jobs per build would keep the main process spinning for over an hour; the options are open decisions (docs/requirements/P8.md).
- **Snakemake's per-pass input stat.** Every pass that reaches the selector calls `update_input_sizes`, which stats (`exists()` and `size()`) every input of every subsampled ready job, with the IO cache off during execution. The rows above have no inputs; TSE's tsalign jobs have 3–4 each (on Lustre), so up to ~16,000 stats per pass. P10 added `--input-files` to the bench: the local-disk baseline is in D16, the Lustre case is test plan S5.
- **One job with very many inputs is expensive in Snakemake** (with any selector): 22 s at 20,000 inputs, 89–97 s at 40,000, 535–551 s at 100,000 (×4 per doubling). TSE's aggregate rules (`compute_statistics_*`) have about 10⁴–10⁵ inputs each, so each costs seconds to minutes of main-process time; a single target over 10⁶ files would cost hours. This is Snakemake's cost, independent of the executor.
- **Memory:** Snakemake's RSS grows by ~18 KB per job (1.8 GB at 100,000; 2.0 GB with all of them in flight); extrapolated, a 1M-job DAG needs ~18 GB, more than half of turso's login node. `plan --serve` stays small (≤ 240 MB and ≤ 5 s CPU at 100,000).
- **For TSE:** after `build_tsalign` about 48,000 tsalign jobs become ready at once. With greedy alone that is the 40,000-job case: ~50 jobs/s, i.e. ~16 min only to hand them over, and ~5 min with `scheduler-subsample: 4000`. The TSE profile therefore sets `scheduler-subsample: 4000`. On turso a handed-over job stays in flight for its queue wait and its worker's runtime (up to hours) while its successors become ready, so the in-flight count can reach the total number of jobs of a target; P8 therefore asked for `jobs` above a target's total. **P10 replaces that rule** (D16): `jobs: 10000000`, never reached, and the plugin caps its Slurm jobs with `max_workers` (150 in the TSE profile). Memory then bounds a run (~20 KB per job for Snakemake, ~12 KB per held job for the plugin and `plan --serve`): run TSE per experiment target rather than as one DAG of ~10⁶ jobs. The pilot measured it on turso ([below](#real-cluster-the-turso-pilot-28)): 100,000 subsampled jobs handed over in ~13 min (S5), and TSE's 48,574-job `report_ari_email` ran with Snakemake at 1.35 GB (S7).
- **Not fixable in the plugin alone.** The spinning loop and `remaining_jobs` under the lock are Snakemake's (upstream issues to report: wake-ups conserved by the rate-limiter timer; `remaining_jobs` over the whole unfinished DAG in every pass at the limit). P10 avoids the limit instead (Sebastian's decision, P8.md "Decisions"): `jobs:` very high and the plugin's `max_workers` (D16). Sebastian's Snakemake fork (since 9.27.2+sls1, user guide "Installation") fixes the spin itself.

### Comparison: ILP selector (Snakemake's default; not used on turso)

The first D14 runs used Snakemake's default ILP selector (pulp + CBC). They are kept for comparison; **they do not apply to the TSE profile**. The bench counted only the main process's own CPU then, not the CBC child's.

| jobs | remote jobs/s | Snakemake CPU per remote job (steady / incl. start-up; main process only) | aggregate `all` (N inputs) | wall | Snakemake CPU total | Snakemake peak RSS | `plan --serve` CPU / RSS | workers |
|---|---|---|---|---|---|---|---|---|
| 20,000 | 308 | 3.0 / 3.6 ms | 21 s | 105 s | 95 s | 476 MB | 0.5 s / 54 MB | 13 |
| 40,000 | 265 | 3.3 / 3.8 ms | 83 s | 263 s | 238 s | 781 MB | 1.4 s / 101 MB | 24 |
| 100,000 | 118 | 4.4 / 4.9 ms | 530 s | 1462 s | 1027 s | 1664 MB | 7.6 s / 218 MB | 77 |

(2026-12-02, after the P7 review fixes; job `sls-p8-throughput`. "Steady" = Snakemake CPU between the first and the last finished remote job, per job.)

With ILP a hand-over cycle at 100,000 jobs took 16–19 s (greedy: ~90 s): the same pass, but a selector that scales better than Snakemake's pure-Python greedy. The main process was busy for 52 % of the steady span; the rest is probably mostly the CBC child's CPU, which these runs did not count (not measured). ILP would be the faster selector, but only with the main process's `TMPDIR` on a local disk rather than Lustre; that was not tested for turso.

Where the time goes (cProfile of the earlier 20,000-job run, 199 s under cProfile; `tasks/sls-impl-p8/results/snakemake-20k.prof` on dx3): Snakemake's handling of `all` (`is_pipe_or_service_input`, 46 s) and its per-job postprocessing (`_finish_jobs`, 63 s cumulative incl. that) and job selection (31 s); in the plugin, the validating JSON writers (`formats.to_canonical`: `.tasks.json`, `batch.json`, history lines) 38 s, and the end-of-run local-conflict check for `all`'s 20,000 inputs 24 s (before P7's R2-7 fix; it is linear now). Without the `all`-related parts (70 s), the plugin's share of the remaining ~130 s is roughly 40 % (~55 s).

## P9: the plugin's main-process cost (#30)

P9 made the plugin's own per-job work cheaper: the conflict map keeps per-directory queues instead of one blocker record per conflicting pair (G3), a trie instead of a sorted list (G9), the end-of-run `local_conflicts` uses dict lookups, the JSON writers skip the read-back validation unless `SLS_VALIDATE_WRITES=1` (the tests set it) and use the C JSON encoder, and the dir sets kept per remote job share their strings (G5). Same machine, Python 3.12.3, Snakemake 9.27.1; load 2–5 from other users.

**Hot paths** (`bench/plugin_hot_paths.py`, single-threaded). The P8 column is P8's run in the table above (after P7's R2-7 fix); the P9 column is one full run of the same script on P9 (2026-12-02, job `p9-hot-paths`; JSON in `tasks/sls-impl-p9/results/hot-p9-r2.json` on dx3):

| section | size | P8 | P9 |
|---|---|---|---|
| `batch`: build + serialize a 2000-task `batch.json` | per task | 184 µs | 24 µs |
| `history-line` | per record | 183 µs | 18 µs |
| `conflicts`: add / remove (TSE layout) | 10,000 jobs | 29 / 2.5 µs | 8.7 / 2.8 µs |
| | 100,000 jobs | 43 / 8.7 µs | 15 / 3.4 µs |
| | 1,000,000 jobs | 155 / 59 µs | 17 / 3.7 µs |
| `conflicts-serialized`: all jobs write into one dir | 2000 jobs, add | 2.4 s | 0.015 s |
| | 8000 jobs, add | 42.3 s | 0.069 s |
| `local-conflicts` | 100,000 remote / 50,000 local | 3.0 s | 0.23 s |
| | 1,000,000 / 500,000 | 60 s | 2.6 s |
| `seen-dirs-memory` | per job | 2.43 KB | ~1.1–1.2 KB (\*) |

(\*) The figure depends on what ran before in the same process: the dir strings are interned, so strings an earlier section already created are not counted. In a fresh process (review P9R2-3) 1.22 / 1.10 / 1.15 KB per job at 20k / 100k / 1M jobs, i.e. ~1.2 GB per million jobs; in the full bench run, after the `conflicts` sections, 0.61 KB.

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

The conflict map's own (self) time is below 1 s in all four; cumulative (`ConflictMap.add`, which includes waiting for the GIL on the status thread, so inflated) 7.1 → 4.8 s with ILP and 22.2 → 0.6 s with greedy. Snakemake's share is unchanged:

- `Job.is_pipe_or_service_input` (jobs.py:949), called once per input of a job when it starts (`Job.register`), loops over all dependencies for each input: ~48 s for the one 20,000-input aggregate job, 200 million `IOFile.__hash__` calls. Quadratic in a job's inputs; TSE's aggregate rules have thousands of inputs each.
- Per-job postprocessing (`JobScheduler._finish_jobs` → `Job.postprocess`, ~1 ms per job under cProfile), Snakemake's log emission (`logging.emit`) and `format_wildcards`/`shellcmd`.
- Job selection: with ILP the MILP scheduler (pulp) plus the `cbc` solver in a child process (its CPU is not in these numbers); with greedy, Snakemake's pure-Python `greedy.select_jobs` (O(selected × ready) per round) plus the per-pass reset of every ready job (see "Greedy selector" above).

**Not fixed here (Snakemake side):** the two quadratic or per-round costs above. Splitting a large aggregate into several smaller ones (or giving the targets on the command line) avoids the first.

## P10: the worker cap, `jobs:` very high (D16, #32)

P10 moves the job limit into the plugin: Snakemake's `jobs:` is set so high that it is never reached (the bench's default `--snakemake-jobs` is now 10⁷), and the plugin caps its Slurm jobs with `max_workers` (P10.md). Measured on dx3 (load 15–37 from other users during these runs; several benches ran at the same time).

**`pack` at scale** (`cargo bench -p sls-pack --bench pack -- N`, TSE-like tasks, all held; single-threaded):

| held tasks | add | pack, no cap (rule 1, everything) | pack at the cap (`max_new_workers` 0) | pack with one free slot |
|---|---|---|---|---|
| 50,000 | 43 ms | 94 ms | 9 ms (final) | 31 ms (final) |
| 100,000 | 81–96 ms | 210–232 ms | 57 → 22 ms | 238 → 55 ms |
| 1,000,000 | 0.80–0.85 s | 2.9–3.2 s | 684 → 215 ms | 3507 → 606 ms |

Packing quality under the cap (reviews P10R2-1 to P10R4-1, the reviewers' probes in `crates/sls-pack/tests/p10_review2.rs` … `p10_review4.rs`): the final design packs the bounded pool of the oldest held tasks as without a cap and only chooses among its workers, so its workers are those of the normal packing: core-time used / reserved 0.670 with one slot fewer than workers vs. 0.669 uncapped (mixed tasks of 1, 4 and 16 threads), 0.675 in a steady state of one free slot per `pack`; when the oldest tasks are overdue (an overloaded queue, the partial workers of overdue tasks go out first) the reviewer's worst case packed ~10 % fewer tasks per worker (83.8 vs. 93.4); thousands of identical blockers never leave small tasks in workers of their own. (The seeded designs of review rounds 1–3 reached 0.591–0.645 and degenerated to one-task workers next to blockers.) Cost at 1M held tasks: 150 free slots 1.0 s, 500 slots 1.4–2.3 s, 1500 slots 1.9 s per `pack`.

(Arrows: the first capped version, which packed every held task and classified with a map of cloned ids, then the final one: classification without per-task allocations, and with a cap only a bounded pool of the oldest tasks packed.)

**Memory per held job.** The plugin's structures per held job, TSE-shaped (its ~560-character leaf paths and command; `bench/plugin_hot_paths.py`, section `held-jobs-memory`, tracemalloc): **9.85 KB at 100,000 and 9.74 KB at 1,000,000 held jobs** (9.7 GB per million), of which ~6.9 KB is the job record (command, outputs, inputs, features; mostly TSE's long paths) and ~3 KB the registry entry, the conflict map and the end-of-run dir sets; entering a job costs ~260 µs. `plan --serve` (TSE-shaped features, `add` only): RSS 206 MB at 100,000 held tasks (2.1 KB per task), 1.5 GB at 1,000,000 (1.6 KB per task). Snakemake's own memory is ~18–20 KB per job of the DAG (D14), handed over or not. So a run with 10⁶ jobs all held at once needs ~20 + 10 + 2 GB on the login node (31 GB on turso): run such workflows per target.

**Main-process throughput with `jobs:` very high** (`bench/main_process_throughput.py`, greedy with `--scheduler-subsample 4000`, rate 1000/1s, fake Slurm, settings as in D14; the D14 rows for comparison):

| run | remote jobs/s | Snakemake CPU per remote job (steady / incl. start-up) | first submission | longest gap between submissions | aggregate `all` | wall | Snakemake peak RSS | `plan --serve` peak RSS / CPU | workers |
|---|---|---|---|---|---|---|---|---|---|
| 20,000, `jobs` 50000 (D14) | 171 | 5.8 / 6.8 ms | | | 22 s | 164 s | 479 MB | | 12 |
| 20,000, `jobs` 10⁷, `max_workers` 150 | 194 | 5.0 / 6.0 ms | 12 s | 24.5 s | 23 s | 150 s | 449 MB | 53 MB / 0.4 s | 12 |
| 20,000, + 1 input file per job (local disk) | 189 | 5.4 / 6.3 ms | 14.5 s | 22 s | 23 s | 152 s | 439 MB | 50 MB / 0.6 s | 14 |
| 20,000, + 4 input files per job (local disk) | 143 | 7.4 / 8.8 ms | 18 s | 14 s | 28 s | 202 s | 483 MB | 48 MB / 0.9 s | 18 |
| 100,000, `jobs` 50000 (D14) | 39 | 25.7 / 26.2 ms | | ~26 min (stall) | 535 s | 3141 s | 1809 MB | | 53 |
| 100,000, `jobs` 150000 (D14) | 139 | 7.3 / 7.7 ms | | | 549 s | 1328 s | 1998 MB | | 54 |
| 100,000, `jobs` 10⁷, `max_workers` 150 | 128 | 7.8 / 8.2 ms | 40 s | 105 s | 791 s | 1632 s | 1895 MB | 250 MB / 6.9 s | 53 |
| 100,000, `jobs` 10⁷, `max_workers` 2 | 129 | 7.4 / 7.9 ms | 44 s | 48 s | 756 s | 1593 s | 2001 MB | 275 MB / 13.1 s | 52 |
| 100,000, + 1 input file per job | 135 | 7.6 / 8.1 ms | 47 s | 55 s | 761 s | 1567 s | 1727 MB | 222 MB / 8.7 s | 55 |
| 100,000, + 4 input files per job | 120 | 8.7 / 9.6 ms | 86 s | 33 s | 656 s | 1600 s | 1972 MB | 218 MB / 11.7 s | 61 |
| 100,000, `max_workers` 1, jobs sleep 600 s (99,312 held, timeout 1500 s) | — | 468 s CPU in 1517 s | 44 s | (the cap) | — | 1517 s | 1883 MB | 108 MB / 20.5 s | 1 |
| 1,000,000, `max_workers` 1, jobs sleep 600 s (999,872 held, timeout 8400 s; code of 6d2dc40) | — | 6604 s CPU in 8462 s | 338 s | (the cap) | — | 8462 s | 21,304 MB | 1529 MB / 512 s | 4 |
| **Snakemake fork** 9.27.2+sls1: 20,000, `max_workers` 150 | 152 | 6.3 / 7.3 ms | 14 s | 31 s | 2 s | 163 s | 405 MB | 51 MB / 0.7 s | 13 |
| fork: 20,000, + 4 input files per job | 165 | 6.2 / 7.2 ms | 18 s | 13 s | 2 s | 148 s | 482 MB | 53 MB / 0.7 s | 16 |
| fork: 100,000, `max_workers` 150 | 164 | 5.9 / 6.3 ms | 39 s | 47 s | 6 s | 671 s | 1592 MB | 219 MB / 6.6 s | 57 |

(2026-12-03, jobs `p10-tp-a`, `p10-tp-b`, `p10-tp-c`, `p10-tp-fork`; JSON files and gzipped logs in `tasks/sls-p10-max-workers/results/bench/` on dx3. The machine was loaded by other users (load 15–80) and up to four benches ran at once, so differences of ~10 % between rows are noise; the D14 rows ran at load ~2. On the fake Slurm a worker ends ~2 s after its submission, so `max_workers` 150 is never reached; `max_workers` 2 is reached at every hand-over cycle. "Longest gap" is between two 0.5-s samples of the bench that saw new "submitted worker" lines, from the first to the last submission.)

- **No stall with `jobs` very high.** At 100,000 jobs every run handed over all jobs and submitted workers throughout: the longest gap between submissions was 33–105 s (the hand-over of the 1000-job cycles while the 100,000 ready jobs are subsampled), against 6 and 29 min with `jobs: 50000` (D14). Throughput 120–135 jobs/s on the loaded machine, as with `jobs` 150000 (139, D14). A cap that is reached at every cycle (`max_workers` 2) changes neither the throughput nor the CPU per job.
- **99,312 jobs held at the cap** (`max_workers` 1, every job sleeps 600 s, so the first worker of 688 runs stays for the whole run): Snakemake handed over all 100,000 jobs (100 cycles of 1000) and did not spin: 468 s of CPU in 1517 s, DAG building and hand-over included. Its peak RSS was 1883 MB, as with every job in flight (1998 MB, D14): handing jobs over adds no Snakemake memory beyond its ~19 KB per DAG job. `plan --serve` peaked at 108 MB with 99,312 held tasks of the bench's small features (~1 KB per task; TSE-shaped features: 1.6–2.1 KB, above); the plugin's share of Snakemake's process is not separable here (`held-jobs-memory` above: ~9.8 KB per TSE-shaped job, less for the bench's short paths).
- **999,872 jobs held at the cap** (the same with 1,000,000 jobs, on 6d2dc40, which differs from P10's final head only in the reply-hang threshold's pipe-size bound; job `p10-mem-1m-v2`): Snakemake handed over all 1,000,000 jobs (1000 cycles of 1000, in about 2 h on the loaded machine, DAG building included; the first worker was submitted after 338 s) and held them without a stall: no reply timeout of `plan --serve` and no co-process restart (a first run on code before the linear reply reading of P10 saw two 120-s reply timeouts at ~540k and ~720k held, each followed by a restart and a replay of all held tasks). Peaks: Snakemake 21.3 GB (~21 KB per job of the DAG, handed over or not), `plan --serve` 1.53 GB (1.5 KB per held task). With the bench's `status_interval` 1 s the status thread used ~20 % of a core and `plan --serve` ~10 % at ~1M held (a `pack` at the cap every second; with the default 5 s, a fifth). The longest gap between submissions, 3602 s, is the cap itself (a worker of sleeping jobs runs into its time limit). Stopping this run took longer than the bench's 60-s grace: Snakemake logged "Terminating processes on user request", the plugin cancelled its one worker (the fake Slurm's), Snakemake printed its final error, and the process was still alive when the grace ended and was killed. The later stop fixes do not explain it: the run predates the plugin's `cancel_wait` (P12 X4) and its fix for workers cancelled before their `sbatch` (#42), and its SIGINT was not lost (the case the fork 9.27.2+sls2 fixes). The remaining time came after Snakemake's final error message; it was not broken down further and has not been measured again on later code. Small runs stop in seconds (dx3 after #42: Ctrl-C median 3.6–3.9 s, timeout stops at most 4 s; turso, pilot S4: the queue was empty 10 s after Ctrl-C), but with ~10⁶ held jobs, plan the stop of such a run with minutes of grace. Together with the plugin's ~10 KB per held TSE job (above), a run that holds 10⁶ TSE jobs needs ~33 GB on the login node: more than turso's 31 GB.
- **Snakemake fork** (9.27.2+sls1, user guide "Installation"): the same plugin, 100,000 jobs in 671 s instead of ~1600 s: 164 jobs/s and 5.9 ms CPU per remote job, and the aggregate `all` job over 100,000 inputs takes 6 s instead of 13 min (the fork removes the quadratic `Job.prepare`/`is_pipe_or_service_input` cost). With 4 input files per job the fork showed no slowdown at 20,000 jobs (165 jobs/s; stock: 194 → 143).

- **Input files** (`--input-files K`, Sebastian's P8 decision on P8R4-5): Snakemake stats every input of every job it considers in every selection pass (`update_input_sizes`: `exists()` and `size()`, uncached while it runs). With the inputs on dx3's local disk, 4 inputs per job (TSE's tsalign jobs have 3–4) cost ~2.4 ms of Snakemake CPU per remote job and 26 % of the throughput at 20,000 jobs; 1 input per job costs ~0.3 ms (3 %). On Lustre each stat is a metadata call to the MDS; pilot S5 measured that case on turso: with 4 inputs per job on Lustre a hand-over cycle took 8–9 s against 7–8 s without inputs, no measurable slowdown (the files had just been created on the login node, so their attributes were probably cached there).

## Real cluster: the turso pilot (#28)

The real-cluster test plan (#28) ran on turso from 2026-12-04 to 2026-12-11, step by step with Sebastian's approval. Every step passed; S7 passed after the fixes of its first run. Each step's numbers, logs and decisions are in its comment on #28 (linked). The fixes the pilot led to are in [requirements/P12.md](requirements/P12.md) (S3/S4, S6) and #44–#47 (S7).

| step | what | result |
|---|---|---|
| S0 | installation on the login node | PASS ([comment](https://github.com/sebschmi/slurm-lustre-scheduler/issues/28#issuecomment-7406747966)): fork 9.27.2+sls1, wheel and binary run; the 4 GiB memory cap for the main processes works |
| S1 | probe job: cgroup delegation, OOM accounting, `flock` across nodes | PASS on the second try ([first](https://github.com/sebschmi/slurm-lustre-scheduler/issues/28#issuecomment-7406801145): `/wrk-vakka` is not usable from the compute nodes; [rerun](https://github.com/sebschmi/slurm-lustre-scheduler/issues/28#issuecomment-7410275386) in `/home`): no cgroup delegation; a kernel OOM kill is counted in the leaf cgroup's `memory.events`, which the worker reads; `flock` is coherent across nodes |
| S2 | Slurm command latency | PASS ([comment](https://github.com/sebschmi/slurm-lustre-scheduler/issues/28#issuecomment-7410282675)): `squeue`, `sacct`, `sbatch --test-only` ~10 ms each with 1909 jobs in the queue |
| S3 | 200 trivial jobs | PASS ([comment](https://github.com/sebschmi/slurm-lustre-scheduler/issues/28#issuecomment-7410360903)): a calibration worker and one worker, 129 s; finding: a calibration worker of 20 cores (P12 X5, fixed in #40) |
| S4 | failure paths | PASS ([comment](https://github.com/sebschmi/slurm-lustre-scheduler/issues/28#issuecomment-7410814332)): memory and time limit hits retried, `exit 3` reported, a `run:` job in a fallback worker, Ctrl-C (queue empty after 10 s), `kill -9` of Snakemake recovered by the restart; findings fixed in #38 (P12 X1–X4: retry floors and log, the interpreter on the compute nodes, the Ctrl-C end record) and #40 (X5, the calibration worker's size) |
| S5 | main-process throughput (D14) | PASS ([run 1](https://github.com/sebschmi/slurm-lustre-scheduler/issues/28#issuecomment-7411146465), [run 2](https://github.com/sebschmi/slurm-lustre-scheduler/issues/28#issuecomment-7411488820), [runs 3–5 and summary](https://github.com/sebschmi/slurm-lustre-scheduler/issues/28#issuecomment-7414369960)): 20k / 40k / 100k trivial jobs, the hand-over 1.2–1.6× dx3's time (100k with `scheduler-subsample 4000`: 787 s), 10–19 ms Snakemake CPU per remote job (1.3–1.6× dx3), the whole main process ~20 KiB per job (1.98 GiB at 100k), login-node load ≤ 1.71; `--drop-metadata` 21 % shorter wall time; 4 inputs per job on Lustre: no measurable slowdown |
| S6 | TSE subset, stock Slurm plugin vs slurm-lustre | PASS ([comparison](https://github.com/sebschmi/slurm-lustre-scheduler/issues/28#issuecomment-7510529781), [report_test](https://github.com/sebschmi/slurm-lustre-scheduler/issues/28#issuecomment-7512021801)): 104 jobs, all 144 output files identical, 10 instead of 73 Slurm jobs; `report_test` 229/229 with 20 workers (after a tsverify fix in TSE); the "Slurm jobs ≤ 2 %" target cannot hold at this size (calibration needs at least one worker per rule); findings fixed in #40 (P12 X6–X10: node memory cap, calibration waits for the refit, abnormal worker ends, a wide prior for never-seen parameter values) |
| S7 | full TSE run, `report_ari_email` (48,574 jobs) | PASS after a restart. [Run 1](https://github.com/sebschmi/slurm-lustre-scheduler/issues/28#issuecomment-7584173609) (sls ad4684b): 28,201 jobs in 63 min with every scheduler criterion met (48 workers, queue wait ≤ 3 s, Snakemake 1.35 GB), then stopped by one tsalign job (9.8 GB peak) that ran out of limit retries; its restart was blocked by an infinite prediction. Fixed in #44 (fit), #45 (retries keep doubling), #46 (plausible bounds), #47 (retries in the worker). [Restart](https://github.com/sebschmi/slurm-lustre-scheduler/issues/28#issuecomment-7613090972) (sls 80dba93, fork 9.27.2+sls2): the remaining 19,981 jobs in 1:32 h, rc 0. All of S7: 56 Slurm jobs for 48,574 Snakemake jobs (0.12 %), 37.9 core-h; 137 of 137 compared output files identical to a stock-plugin reference run |

## Reproducing

All three Rust benches and both Python scripts run from a checkout with Sebastian's Snakemake fork and then the wheel installed in the active environment (first `pip install -r requirements-dev.txt`, which pins the fork, see the user guide, "Installation"; then `maturin build --release && pip install dist/*.whl`); the D14/D16 rows on stock Snakemake 9.27.1 used a stock install instead; set `TMPDIR` to a scratch directory on a local disk. The Python sections are independent (`run()` in `bench/plugin_hot_paths.py` lists them); `--max-jobs 100000` skips the 1M-job sections (about 1 min instead of 9).
