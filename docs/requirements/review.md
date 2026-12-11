# Requirements review against the design (P8, X3)

This review goes through the design (#1, version of 2026-12-01 with Sebastian's answers) section by section and through the owner decisions (#3 Q1–Q10, A1; #4 I1–I3; #5 Q10). For each requirement it names where it is implemented and tested (the row in `P0.md`–`P8.md` holds the full test list) and gives a status:

- **met**: implemented and tested (on the fake Slurm and the real Snakemake 9.27.1, unless noted);
- **partly**: implemented, but an essential part is untested or unverified;
- **missing**: not implemented;
- **deviates**: implemented differently from the design's wording, with the decision that allows it.

State reviewed: the stack up to P7 (`agent/p7-recovery` at f05e302, with the P6 and P7 review-round-1 fixes) plus P8 and its review round 1 (#19).

**Overall:** every requirement of #1 is implemented, and the owner decisions are applied. Nothing has run on the real cluster yet: everything that depends on turso's Slurm, cgroups or Lustre is tested only against the fake Slurm (P3) and is verified by the pilot ([real-cluster test plan](#gaps-and-open-items)). The gaps are listed at the end.

Also checked in P8: every test named in a requirements file exists (`test_requirement_files_name_existing_tests`); three stale names were fixed (P0 X2 and D21, P2 T3) and two planned tests that P6 had written were marked as written (P2 W7, P5 X2).

## Architecture

| # | requirement (#1) | where (row; main tests) | status |
|---|---|---|---|
| 1 | No master process: the plugin runs in Snakemake's main process | P6 A1 (`test_e2e_nothing_runs_after_exit`) | met |
| 2 | Collects ready jobs for a short time, plans batches, submits each with `sbatch` | P6 A2, A3; P5 H1–H6 | met |
| 3 | Polls `squeue`/`sacct` at a low rate | P6 A4 (one `squeue --me` per 60 s, sacct only at collection) | met |
| 4 | Reads a worker's dir only after its Slurm job ended; marks jobs done/failed; requeues failures with larger limits | P6 A5, A6, X2; P4 M10 | met |
| 5 | On normal exit or interrupt, the plugin cancels its workers | P6 A7, R2 (`test_e2e_ctrl_c_cancels_workers`) | met |
| 6 | After a crash, a restart finds the workers via the worker index, waits for running ones, collects finished ones, matches them by outputs and command | P7 A8, D1, R4 (no result reuse); P7-1 (an adopted worker pending for a fatal reason is cancelled), P7-2 (a live worker whose `.tasks.json` cannot be read blocks every new job and is cancelled: fail-safe) | met (fake Slurm), except the matching, which deviates: Sebastian decided (2026-12-07) "we shouldn't do our own rerun avoidance. That's snakemake's job." Finished workers are collected for history only; Snakemake decides what to rerun |
| 7 | "If cheap, a restart should not need `--rerun-incomplete`" | P6 I2, P7 A8, P8 I2: required, warned at start-up, documented | deviates: I2 decided (#4): avoiding it is not cheap |
| 8 | Rust core, thin Python; one binary in the wheel via maturin | P0 A9, D17a, X1 | met |
| 9 | `plan` (prediction, packing, retries; JSON) and `run` (worker) | P5 A10, P2 A11 | met (`plan` is a co-process, `plan --serve`, plan §1.2) |
| 10 | Each task is the rendered shell command; outputs, statistics files, `-R` unchanged | P6 A12, A13 | met |
| 11 | `jobs:` must be set high | P8 A14 (user guide, TSE profile) | met |

## Worker

| # | requirement | where | status |
|---|---|---|---|
| 12 | One Slurm job runs one batch file, read once; tasks in parallel within cores and memory | P2 W1, S19 | met |
| 13 | Per-task memory and time limits; an offender is killed alone | P2 W2, D5, W2b | met (watchdog); kernel-OOM classification: see 15 |
| 14 | Private worker dir: batch file, append-only manifest; one stdout and one stderr stream per worker with per-task offsets; per-task files for failed tasks (option: all), named by the job id; no deletion of empty files (Q8) | P2 W3; P6 Q8p; P1 W3a | met (named `tasks/<task id>`, task id = Snakemake job id + try) |
| 15 | Kernel OOM victims are told apart from the worker's own kills (`memory.events`) | P2 #4 P3 (injected `memory.events`) | partly: which cgroup counts the kill on turso is unverified (pilot S1) |
| 16 | One TMPDIR per worker, no `/tmp`, `/dev/shm` (I3) | P2 W4; P6 I3 | met |
| 17 | Outputs and logs stay at their own paths | P6 W5 | met |
| 18 | Walltime signal: stop starting tasks; terminate the running ones ~45 s before the end and record them as interrupted; never-started ones as unfinished | P2 W6; P5 M9 | met |
| 19 | No worker-side retries (Q9; revisit after the pilot) | P2 (no retry code); P5 | revisited 2026-12-10: worker-side retries of limit hits that fit the worker (plan §3.3 step 7a) |
| 20 | No `srun` per task | P2 W7, P6 W7 | met |

## What the worker runs per task

| # | requirement | where | status |
|---|---|---|---|
| 21 | `cd` workdir; delete old outputs and logs; parent dirs created by the plugin before `sbatch` (Q1) | P2 T2, T3, T4b; P6 T4 | met |
| 22 | Environment: conda env, thread variables, TMPDIR family | P6 T5, D13; P2 X2 | met (conda precomputed once per env, D13) |
| 23 | `bash -c 'set -euo pipefail; …'`; `shell.prefix`/`suffix`/`executable` applied | P6 T6; P2 T6 | met |
| 24 | Exit status, time, peak RSS into the manifest | P2 T7 | met |
| 25 | Everything after the job stays with Snakemake | P6 T8 | met |
| 26 | Snakemake retries only after a reported failure; larger limits come from the plugin | P6 T10, D8 | met |
| 27 | `{resources.tmpdir}` rendered with the worker's tmp dir | P6 T9 | met |
| 28 | Undeclared writes are invisible to the conflict check (documented) | P8 T11 | met (documented) |
| 29 | Jobs without a rendered command run through one inner Snakemake, each in its own worker; optional sequential batching (Q6); one info message per rule | P6 F1, F3, F4; P5 F2 | met |
| 30 | TSE: `compare_ts` should become a local or `shell:` rule (Q6) | P8 Q6d (guide, profile) | met in the docs; the TSE change itself is Sebastian's (open, G6) |

## Holding ready jobs

| # | requirement | where | status |
|---|---|---|---|
| 31 | Rule 1 full worker (~1 h of predicted work; 2000 runs counts as full, Q10) | P5 H2 | met |
| 32 | Rule 2 hold time 30 s (packable age) | P5 H3 | met |
| 33 | Rule 3 nothing more can arrive | P5 H4, P6 H4 (plan choice, D12) | met |
| 34 | Rule 4 long run gets its own worker | P5 H5 | met |
| 35 | Rule 5 calibration of a new (rule, version): 20 random runs in one short worker, the rest waits ≤ 20 min (Q3) | P5 M12 (planner); P8 Q3e: `test_e2e_calibration_sample_goes_first`, `test_e2e_calibration_released_after_max_wait`, `test_e2e_calibration_survives_a_coprocess_restart` (tests/e2e/test_e2e_calibration.py, plugin side) | met |
| 36 | Rules 1–3 pack all held runs; long runs and samples go alone (I1) | P5 I1 | met |
| 37 | Holding in `check_active_jobs`, no extra thread | P6 H7 | met (the heartbeat timer of the fallback liveness mode is the one exception, plan §1.1) |
| 38 | Held jobs only in memory; the batch file is the durable record | P7 H8 | met |
| 39 | Info messages: per worker, per hold episode, and few others | P6 H9, H10, H11 | met |

## No conflicting jobs at the same time

| # | requirement | where | status |
|---|---|---|---|
| 40 | Write–write and read–write conflicts; held, submitted or running jobs never conflict; until collection | P6 C1, C2, C3 | met |
| 41 | Output dirs created by the plugin (Q1); creating them is no conflict | P6 C4, T4 | met |
| 42 | A job never conflicts with itself; no opt-out (Q2); forbidden layouts documented | P6 C5; P8 Q2d | met |
| 43 | Write dirs = parents of outputs and logs, `directory()` subtrees; read dirs = parents of inputs | P6 C5 (`test_conflict_dirs_of_a_job`) | met |
| 44 | A conflicting job waits until the older job's worker is collected; no deadlock | P6 C6 | met (P9: linear in the number of jobs sharing a directory, gap G3 closed) |
| 45 | Only declared paths are visible (documented) | P8 C8 | met |
| 46 | Local rules are invisible; conflicts with them cannot be prevented (documented); end-of-run list of possible local conflicts (D6) | P6 D6; P8 D6b | met |
| 47 | Reporting: one warning per conflict; at the end a summary of "the conflicting job pairs, the shared directory and the kind"; exit status unchanged | P6 C9, C10 | deviates: one warning per (dir, kind) with a pair count, and a summary aggregated by directory (no list of pairs, no kind in the summary): #4 P14–P25 (warnings were O(n²)) and plan §4.3 |

## Workers go dark

| # | requirement | where | status |
|---|---|---|---|
| 48 | Nobody reads a running worker's dir; its end is learned from Slurm only | P6 A5, G1 | met |
| 49 | Nothing polls or lists shared directories | P6 G2; P7 D1 (recovery lists nothing) | met |
| 50 | Nothing creates entries in shared directories | P6 T4 | deviates: the plugin's main process creates the output/log parent dirs and the worker dirs (one client, serially), Q1 option (i) (#3) |

## Resource prediction

| # | requirement | where | status |
|---|---|---|---|
| 51 | log time and log memory = parameter part + input part + version factor, with uncertainty | P4 M1–M5 | met |
| 52 | Main effects and all pairwise interactions; shrunk group means by backfitting; no ML crate | P4 M2, M11, #4 P1 (exact parity with the numpy reference) | met |
| 53 | Exact history is not a separate rule | P4 M6 | met |
| 54 | Kill limits: q 0.99 time, q 0.8 memory, floors 60 s / 0.25 GB, caps | P4 M7 | met |
| 55 | Plan workers with the mean, median only for ordering (Q4) | P5 M8, H6 | met |
| 56 | Admit by kill limits, size `--mem` to them (Q5) | P2 S19; P5 S15 | met |
| 57 | ≤ 2000 runs per worker (Q10); walltime = planned + slack; running out → resubmitted, not a failure | P5 H2, M9; P6 X2 | deviates in part: an interruption is re-held, but after 2 the task gets its own worker and after `max_interruptions` (3) it is an error (D3: livelock otherwise) |
| 58 | On a limit hit, double only that limit, from the observed peak | P4 M10; P6 X2 | met |
| 59 | About 20 first runs calibrate a new version; margin includes the residual spread | P4 M4; P5 M12 | met |
| 60 | New inputs start at the mean with the input-level uncertainty | P4 M3 | met |
| 61 | Record per run: binary hash (version), parameters, input, time, peak RSS, limits of failed attempts (censored) | P7 M14; P4 X1 | met |
| 62 | Statistical quality comparable to the evaluation's `hier_gauss` | P4 R13 (`bench/statistical_acceptance.py`, local: PASS, overhead ratio 1.042 ≤ 1.10) | met (local benchmark) |
| 63 | "2.1–5.8× fewer core-hours" holds for packed workers (D15) | P5 D15 (`bench/static_packing.py`: packed workers block 2–5× fewer core-hours than the hand tables) | met (simulation) |
| 64 | Start-up fit fast (goal 1M records < 10 s) | P4 R7, P8 R7b (5.0 s incl. reading the history files) | met |

## Cluster facts (turso)

| # | requirement | where | status |
|---|---|---|---|
| 65 | Workers capped at 11.5 h; runs hitting the cap are errors with a clear message (Q7) | P5 K1, S4; P6 Q7p | met |
| 66 | QOS `long` later | — | not planned now (design: "an option for later") |
| 67 | 1000 CPU-days budget | — | enforced by Slurm (`GrpTRESRunMins`); a worker pending for it only waits (not a fatal reason) |
| 68 | Per-task limits below the job limit (cgroup v2, `memory.oom.group=0`) | P2 D5 | met; `memory.oom.group` on the workers' cgroups is checked in pilot S1 |
| 69 | sacct's OUT_OF_MEMORY is ignored; status from the manifest | P6 K2; P8 K2e: `test_e2e_sacct_out_of_memory_does_not_fail_ok_tasks` (every worker ends OUT_OF_MEMORY in sacct, all tasks succeed) | met |
| 70 | `/tmp` and `/dev/shm` avoided | P2 W4 | met |
| 71 | `--constraint="ukko&c"` always | P6 K3, W7 | met; since 2026-12-09 the jobs' resource `constraint` (P13), `ukko&c` for TSE's benchmarked rules |
| 72 | ≤ 500 GB per worker; larger runs are reported, never moved | P5 S3, S4, T4; P6 D20 | met |
| 73 | Fill workers to ~1 h because queue wait depends on walltime | P5 H5, S20 | met |
| 74 | Medium workers (16 cores / 64 GiB default) | P5 K6 | met |
| 75 | Never-resolving pending reasons are fatal for now, logged with reason, id, pending time and jobs (A1) | P6 D19, RB4; P1 G20 | met |

## Decisions (#3, #4, #5)

| decision | where | status |
|---|---|---|
| Q1 plugin creates parent dirs | P2 T4b, P6 T4 | met |
| Q2 strict conflict rule, no opt-out, documented | P6 C5, P8 Q2d | met |
| Q3 calibration hold | P5 M12; P8 Q3e (e2e) | met |
| Q4 mean for planning | P5 M8 | met |
| Q5 admission by kill limits | P2 S19, P5 S15 | met |
| Q6 fallback one per worker, optional batching; TSE `compare_ts` change | P5 F2, P6 F3, P8 Q6d | met (TSE change open, Sebastian's) |
| Q7 11.5 h cap | P5 K1 | met |
| Q8 one stream per worker + extents; per-task files for failed tasks; no deletion of empty files | P2 W3, P6 Q8p | met |
| Q9 no worker-side retries; revisit after the pilot | P2 | revisited 2026-12-10 (worker retries limit hits that fit it) |
| Q10 2000 runs per worker | P5 H2 | met |
| A1 fatal pending reasons | P6 D19 | met |
| I1 rules 4/5 alone | P5 I1 | met |
| I2 `--rerun-incomplete` required, warned, documented | P6 I2, P7 A8, P8 I2 (`test_rerun_incomplete_warning_without_the_key`) | met |
| I3 one TMPDIR per worker | P2 W4, P6 I3 | met |
| Packaging: BSD-2-Clause, `snakemake>=9.27,<10` | P0 D21, LICENSE, pyproject.toml | met |
| Design review resolutions D1–D22 (#3) | each D row in P0–P8 (D1 P7; D2, D11, D19, D22 P6; D3 P5/P6; D5 P2; D6 P6/P8; D7 P0/P4; D8, D13, D20 P6; D9 P2; D12 P5/P6/P8; D14 P8; D15 P5; D16 P6; D17 P0/P1; D18 P6; D21 P0) | met, except D5 (15: partly) and D14 (gap G1) |
| Plan reviews #4 P1–P30, #5 R1–R26 | rows in P0–P7 | traced: every id has a row (R24 "test gaps" is the test rows themselves) and every test named there exists (`test_requirement_files_name_existing_tests`); the rows were sampled, not all re-verified, in this review |

## Gaps and open items

| id | gap | status | what closes it |
|---|---|---|---|
| G1 | **Nothing has run on turso.** All Slurm, cgroup and Lustre behaviour is tested on the fake Slurm only. | closed (2026-12-11: the pilot S0–S7 on turso passed, #28; [benchmarks.md](../benchmarks.md#real-cluster-the-turso-pilot-28)) | the real-cluster test plan (issue), steps S0–S7 |
| G2 | **D14, main-process throughput** (fake Slurm, trivial jobs, docs/benchmarks.md), **with the TSE profile's greedy selector** (Snakemake's ILP selector writes solver files into `TMPDIR` every cycle, which TSE disabled on turso because of Lustre). (1) **Hand-over:** without subsampling Snakemake's pure-Python greedy selector costs O(picks × ready jobs) per cycle, so the throughput falls as 1 / ready jobs: 99 / 51 / ~12 jobs/s with 20k / 40k / 100k jobs (1000-job cycles of ~17 / ~37 / ~90 s). `scheduler-subsample: 4000` bounds it: 171 / 155 jobs/s at 20k / 40k. (2) **In-flight stall:** at 100k with `jobs: 50000`, once 50,000 jobs were in flight while more were ready, Snakemake's scheduler loop spun at 100 % CPU (wake-ups conserved by the rate limiter's 1-s timer; `remaining_jobs` over the unfinished DAG and greedy's set-up under the scheduler lock in every pass), and the plugin's status thread, which does Snakemake's per-job submission bookkeeping and the finish reports, was starved of the GIL and of that lock: no worker submitted for 6 and 29 min, 39 jobs/s overall (47 with rate 4000/1s, which hands over faster but stalls the same). With `jobs` 150000 (every job handed over) 139 jobs/s, one fake-Slurm run. On turso jobs stay in flight for hours, so P8 required `jobs:` above a target's **total** job count; **P10 (#32) replaces that rule:** `jobs:` very high (never reached; the TSE profile: 10,000,000) and the plugin's `max_workers` caps the Slurm jobs (the TSE profile: 150), so the stall at the limit cannot occur (benchmarks.md, D16). (3) **The same spin under the local-job cap** (`local_slots=2`): while more local jobs are ready than slots, the loop spins at 100 % CPU and local jobs pass at ~9–10/s (fake Slurm, 10,000 local successors: ~19 min vs. 114 s uncapped); TSE's ~48,000 local `tsalign_statistics_files` per build would make that over an hour (Sebastian, 2026-12-03: keep the cap and TSE's rules). Snakemake's per-pass stat of the subsampled jobs' inputs: the bench's `--input-files` (P10) measures it, locally in D16, on Lustre in S5. (ILP for comparison: 308 / 265 / 118 jobs/s; not usable on turso as long as `TMPDIR` is on Lustre.) Separately, Snakemake's handling of one job with N inputs is quadratic (22 s at 20k inputs, ~9 min at 100k). Snakemake's RSS grows ~18–20 KB per job (~20 GB for 1M). Before P9, about 40 % of Snakemake's per-job CPU in an ILP run was the plugin's own (validating JSON writers); P9 cut 0.65–1.05 ms per remote job (ILP −15 to −22 %, greedy without subsampling −3 to −8 %, where Snakemake's selection dominates). Unverified on turso's 4-core / 31 GB login node; TSE should run per target until then. | closed (pilot S5 on turso: hand-over 1.2–1.6× and Snakemake CPU per job 1.3–1.6× dx3's, ≤ 2 GiB at 100k; S7: 48,574 TSE jobs with Snakemake at 1.35 GB; [benchmarks.md](../benchmarks.md#real-cluster-the-turso-pilot-28)) | pilot S5 (hand-over time, CPU per job, RSS), S6/S7 (the dry run's job total, `-n --quiet rules … \| grep -m1 '^total'`, vs. `jobs:`); the starvation at the `jobs` limit is avoided by P10 (`jobs:` very high, `max_workers`); the upstream Snakemake issues are listed in P8.md |
| G3 | **Forbidden layouts cost quadratic plugin time** (P8: 8000 jobs in one directory took ~42 s of status-thread time to add). P9: per directory, the writers in age order and the readers waiting for an older writer; a job counts the directories it waits in, so an add or a remove touches only the jobs it releases: 8000 such jobs take 0.07 s to add (docs/benchmarks.md, `conflicts-serialized`). The strict rule (Q2) is unchanged (randomized equivalence tests against the P7 map, incl. quiet orphan entries). | closed (P9) | |
| G4 | **Kernel-OOM classification on turso** (row 15): the worker reads `memory.events` of its own leaf cgroup; whether the kernel counts the kill there or only in the job's cgroup is unverified. If only above, kernel-OOM victims become `error_sigkill` (reported as errors instead of re-held). | closed (pilot S1: the kill is counted in the leaf cgroup's `memory.events`, which the worker reads) | pilot S1 |
| G5 | **Memory kept for the local-conflict summary:** the engine keeps the directory sets of every remote job it saw until shutdown: 2.4 KB per job with TSE's path lengths before P9, ~1.1–1.2 KB in P9 (interned dir strings, shared empty sets; `seen-dirs-memory` bench in a fresh process, 20k–1M jobs); ~1.2 GB per million jobs. | limit (documented); pilot S5: the whole main process ~20 KiB per job on turso ([benchmarks.md](../benchmarks.md#real-cluster-the-turso-pilot-28)) | acceptable; pilot S5 measures the main process's RSS |
| G9 | **Conflict index inserts were O(n)** (`bisect.insort` into a Python list: 29 / 43 / 155 µs per add with 10k / 100k / 1M jobs in the map; the end-of-run `local_conflicts` for 1M remote + 500k local jobs 136 s before P7's R2-7 fix, 60 s after it, dominated by the index inserts). P9: a trie of path components (O(depth)), built only when a `directory()` path needs a subtree query; plain dirs are dict lookups. Add 9 / 15 / 17 µs per job with 10k / 100k / 1M jobs in the map; `local_conflicts` 1M remote + 500k local jobs 2.6 s. | closed (P9) | |
| G6 | **TSE changes (recommendations for Sebastian; TSE is not changed here):** `compare_ts` is still a `run:` rule (Q6: make it local); `tsverify` writes into the tsalign leaf that `tsshow` reads and reads the ground-truth leaf that another `tsverify` writes into, so these jobs are serialized (make `tsverify` local, or let it write into its own directory). See the user guide's TSE section. | closed (both done in TSE: `compare_ts` is a local rule, TSE 824a316; `tsverify` writes into its own directory, TSE 7e6dd78; user guide, TSE section) | TSE commit before the pilot's S6 |
| G7 | Q9 (worker-side retries) is to be revisited after the pilot | closed (2026-12-10: in-worker retries, plan §3.3 step 7a) | pilot S7 |
