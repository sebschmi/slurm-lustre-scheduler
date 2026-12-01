# Implementation plan: slurm-lustre-scheduler

Status: v1. It implements the design in #1 with the resolutions of design review round 1 (#3). The plan does not change agreed decisions:
- Where the design is silent, the plan makes a choice, marked **[plan choice]**.
- Where a design question to Sebastian is pending (#3, Q1–Q9), the plan uses the recommended option as a **provisional default implemented as a setting**, marked **[Qn provisional]**.
- Parts whose behaviour depends on an open question are not opened for review until it is answered.

## 0. Names and repo layout
- **Executor name:** `slurm-lustre` [plan choice]. The Python package is `snakemake_executor_plugin_slurm_lustre`, which is how Snakemake discovers it. The distribution is `snakemake-executor-plugin-slurm-lustre`.
- **One Rust binary, `slurm-lustre-scheduler`**, with these subcommands:
  - `plan --serve`: the prediction/packing co-process.
  - `run <worker-dir>`: the worker.
  - `check <file>`: validates any format file, for debugging.
- **Packaging:** one wheel built by maturin with `bindings = "bin"`, `python-source = "python"` and `module-name`.
  - A spike verified that maturin 1.16 does this. The wheel is tagged `manylinux_2_34`; turso runs EL9 with glibc 2.34.
  - The plugin finds the binary at `sysconfig.get_path("scripts")/slurm-lustre-scheduler`. It checks that the binary exists and that `--version` matches the plugin version, then passes this absolute path to `sbatch`.
- **Pinned versions:** `snakemake>=9.27,<10` and `snakemake-interface-executor-plugins>=9.4,<10`. Python ≥ 3.11.
- **Layout:**
  ```
  Cargo.toml                      # workspace
  crates/sls-schema/              # serde types of every file/stream format; JSON Schema export
  crates/sls-worker/              # library behind `run`
  crates/sls-predict/             # history, model fit, quantiles, retry escalation
  crates/sls-pack/                # holding decision, packing, walltime
  crates/slurm-lustre-scheduler/  # the binary: CLI glue only
  python/snakemake_executor_plugin_slurm_lustre/
  pyproject.toml
  schemas/ + schemas/fixtures/    # generated JSON Schemas and golden fixtures (checked in)
  tests/fake-slurm/               # mock sbatch/squeue/sacct/scancel
  tests/e2e/                      # Snakemake workflows run against the fake Slurm
  bench/                          # hot-path benchmarks and the packing simulation
  docs/                           # this plan, requirements checklist, user guide, formats
  ```

## 1. Processes and threads
### 1.1 Main process (Snakemake + plugin, login node)
- **One lock.** `run_jobs` is called on Snakemake's scheduler thread. `check_active_jobs` runs on Snakemake's status thread, which has its own asyncio loop (remote.py:83-85, 175-199). All plugin state is one object guarded by one `threading.Lock`.
- **`run_jobs(jobs)`** handles each job as follows:
  1. Classify it as `shell`, `fallback` (§3.2) or `refused`.
     - `refused` means GPU resources, more than 128 threads, or more than 500 GB declared memory. It is reported at once with `report_job_error` and a clear message.
  2. Build its `TaskSpec`.
  3. Compute its conflict directories.
  4. Put it into `held`.

  No Snakemake call and no Slurm call happens here. Held jobs are **not** reported as submitted (D2). Snakemake already has them in `running` (job_scheduler.py:327-330), so its `jobs:` limit counts them.
- **`check_active_jobs(active)`**, once per status interval:
  1. Yield every job in `active` that the plugin still considers in flight. Snakemake's `active` contains only packed jobs (see step 6).
  2. **Slurm poll.** At most every `slurm_poll_interval` (default 60 s) [plan choice], run one `squeue --me --noheader -o '%i %T %r' -j <ids of uncollected workers>`.
     - A submitted worker that is absent from squeue has ended. MinJobAge is 300 s; we only need "gone".
     - A pending reason (for example the cpu-run-minutes limit) is never a failure.
  3. **Collect** each ended worker once (§3.4):
     - read the manifest;
     - per task, call `report_job_success`, call `report_job_error` (with `aux_logs`), or re-hold the job for a retry (§5.4);
     - append `collected` to the worker index;
     - run one batched `sacct -j id1,id2,... -X -o JobID,State,ExitCode,Elapsed` for diagnostics and log it at debug level. Task outcomes never come from sacct.
  4. **Holding decision** via `plan` (§4), on the held jobs that pass the conflict check.
  5. **Submit** each planned worker:
     1. create its directory and the parent directories of its task outputs [Q1 provisional];
     2. write `batch.json`;
     3. append `submitting` to the index;
     4. call `report_job_submission(SubmittedJobInfo(job, external_jobid=<worker seq>))` per task;
     5. run `sbatch --parsable`;
     6. append `submitted <slurm id>` to the index.

     If `sbatch` fails, the tasks go back to held; their markers stay, which is harmless. After `sbatch_max_failures` (default 3) consecutive failures, their jobs are reported as errors.
  6. Jobs reported as submitted in this cycle are added to `active_jobs` by Snakemake itself (remote.py:153-158). They are not yielded in this cycle (D11).

  Every exception inside a cycle is caught and logged. After `max_consecutive_cycle_errors` (default 5) the plugin `scancel`s all uncollected workers and raises.
- **`cancel_jobs` / `cancel()`:** `scancel` every uncollected worker (taken from the index, not only from `active`) and mark them cancelled in the index.
- **`shutdown()`:** print the conflict summary (§4.3), stop `plan --serve`, flush the history.
- **When Snakemake stops scheduling after an error** (D22): if `workflow.scheduler` is in its error state without keep-going, stop submitting and report all held jobs as errors. The state is read defensively; its attributes are checked in the self-test.
- **Start-up self-test** (D21). It checks that these internal attributes exist:
  - on `Job`: `shellcmd`, `is_shell`, `is_run`, `is_script`, `is_notebook`, `is_wrapper`, `is_cwl`, `is_shadow`, `benchmark`, `conda_env`, the `output`/`log` IOFile flags, `wildcards`, `params`, `rule.shellcmd`;
  - `workflow.scheduler`.

  If one is missing, the plugin stops with a clear error.

### 1.2 `plan --serve`
- One co-process per Snakemake run, talking JSON lines on stdin/stdout (§3.5).
- At start it reads the history (§5.3) and fits the model. On `observe` it updates incrementally: 1–2 backfitting sweeps on the affected rules.
- If it crashes, the plugin restarts it, once per cycle. After 3 crashes the plugin raises.

### 1.3 The worker (`run <dir>`, inside the Slurm job)
- **What it does:** reads `batch.json` once, runs the tasks (§3.3), appends to `manifest.jsonl`, exits.
- **What it touches:** nothing outside its directory, except what the task commands do. It does not use `/tmp` or `/dev/shm`.
- **Job script:** `#!/bin/bash` with `#SBATCH` lines for:
  - `--cpus-per-task`, `--mem`, `--time`
  - `--constraint=ukko&c`
  - `--no-requeue`
  - `--signal=B:USR1@<grace>` (default grace 300 s)
  - `--output=<dir>/slurm-%j.out`
  - `--job-name=sls-<run-id>-<seq>`

  It then runs `exec <abs binary> run <dir>`. There is no `srun` (design).
- The Snakemake profile's `slurm_extra`, `slurm-requeue` and `constraint` are ignored, with one warning (D20).

## 2. Directories (go-dark)
- **Plugin root:** `<workdir>/.snakemake/slurm-lustre/` (setting `state_dir`). It holds the following.
- **`index.jsonl`**, the worker index:
  - append-only, written only by the main process;
  - one line per event (`submitting`, `submitted`, `collected`, `cancelled`) with the worker seq, Slurm id and directory;
  - the `submitting` line also lists, per task, the output and log paths and `sha256(shellcmd)`;
  - read once at start-up. This is **how a restarted plugin finds its workers without listing directories** (D1);
  - compacted at start-up when more than half its lines refer to collected workers: written to a new file, then renamed.
- **`workers/<run-id>/<seq>/`**, one directory per worker:
  - created by the main process with one `mkdir` per worker in `workers/<run-id>/`, which only the main process writes;
  - contains `batch.json`, `manifest.jsonl`, `slurm-%j.out`, `tasks/<task_id>.out|.err` [Q8 provisional: the worker deletes empty ones at task end], and `tmp/<task_id>/` (created at task start, removed at task end if empty).
- **`history/<rule>.jsonl`:** prediction history (§5.3), append-only, written only by the main process.
- **`<run-id>`** is `YYYYmmddTHHMMSS-<pid>` of the main process.
- **Retention:** after collection, the main process deletes the worker directory unless one of its tasks failed. Failed ones are kept for `aux_logs`. Setting: `keep_worker_dirs = never|failed|always`, default `failed`.
- **Go-dark rules, enforced by construction:**
  - the plugin reads a worker directory only after the worker is gone from `squeue`;
  - nobody lists directories, because every path is known from the index and the batch;
  - the worker writes only in its own directory, plus whatever the task commands write.

## 3. Formats (P1 fixes them; every later part depends only on these)
Every JSON document and every first JSONL line carries `"format": "<name>", "version": <int>`. Readers reject unknown versions with a clear error (D17).

### 3.1 `batch.json`
- **`worker`:** seq, run_id, cores, mem_bytes, walltime_s, grace_s, plugin_version, the memory watchdog's poll interval.
- **`tasks[]`:**
  - `task_id` = `<snakemake jobid>-<try counter>`, `rule`, `kind` (`shell|fallback`), `workdir`;
  - `argv` (list of strings) or `script_file` (for commands over 64 KiB, D16), plus `argv0`;
  - `env_set` (map) and `env_unset` (list);
  - `outputs[]` {path, is_directory, is_update} and `logs[]`;
  - `threads`, `mem_limit_bytes`, `time_limit_s`;
  - `predicted_time_mean_s` and `predicted_mem_bytes`, for the admission order.

### 3.2 Building a task (plugin)
- **`shell` kind:** `job.is_shell`, and none of `is_shadow`, `benchmark`, group job, or `pipe()`/`service()` outputs.
  - **argv:** `["/bin/sh" as argv0, "-c", "set -euo pipefail; " + shell.prefix + cmd + shell.suffix]`, executed with `shell.executable` (default bash) (D16). `cmd` = `job.shellcmd`.
  - If `rule.shellcmd` contains `{resources.tmpdir}`, the plugin renders it again with `resources.tmpdir` = the task's tmp dir (D16).
  - **Environment:** the six `*_NUM_THREADS` = threads, and `TMPDIR/TMP/TEMP/TEMPDIR=<dir>/tmp/<task_id>`.
  - **Conda:** a precomputed activation (D13), computed once per env address: `PATH=<env>/bin:$PATH`, `CONDA_PREFIX`, `CONDA_DEFAULT_ENV`, `CONDA_SHLVL=1`; `PYTHONPATH R_LIBS PERLLIB PERL5LIB` are unset. The main process checks once per env that it exists.
- **`fallback` kind:** every other remote job.
  - argv = the stock `format_job_exec(job)` without `--executor slurm-jobstep`, with `--cores <threads>`.
  - Each one runs in its own worker (design) [Q6 provisional: an optional sequential-batching setting, default off].
  - The first fallback job of each rule produces one info message.
- **Rules that render resources into the command:** a rule whose shell template renders `{resources.*}` or `{attempt}` gets one warning. Its limit hits are reported to Snakemake, which renders it again with attempt+1, instead of being retried internally (D8).

### 3.3 The worker, per task (P2)
1. **Admission.** A task starts when:
   - free cores ≥ its threads;
   - free memory ≥ its admission memory [Q5 provisional: the kill limit];
   - remaining walltime minus grace ≥ its predicted mean time (D3).

   Tasks start in batch order (`plan` sorts by longest predicted first). A task that never fits the remaining walltime stays unstarted and is recorded as `not_started` at the end.
2. **Prepare.**
   - `cd workdir`.
   - Delete the old outputs (`rm -rf` for directory outputs; not `update` outputs) and the old logs.
   - The parent directories already exist [Q1 provisional: the plugin creates them]. If `worker_creates_dirs=true`, the worker runs `mkdir -p` on them.
3. **Spawn** the task in its own process group (`setsid`), with `oom_score_adj=+500` for the task while the worker keeps 0. stdin is `/dev/null`; stdout and stderr go to the task files.
4. **Limits.**
   - **Time:** at `time_limit_s`, send SIGTERM to the group, then SIGKILL 10 s later.
   - **Memory:** a watchdog thread scans `/proc` once per tick (default 0.5 s; node-local, not Lustre). It sums `statm` RSS over each task's process group and kills a group with SIGKILL when the sum exceeds `mem_limit_bytes`.
5. **End.** The outcome is one of:
   - `ok`: exit 0;
   - `error`: a non-zero exit, or a signal the worker did not send;
   - `time_limit`;
   - `mem_limit`: killed by the watchdog;
   - `oom_killed`: a SIGKILL the worker did not send, while the job cgroup's `memory.events` `oom_kill` counter increased. The cgroup path comes from `/proc/self/cgroup`. If the counter cannot be read, the outcome is `error_sigkill`.

   Peak RSS = max(the sampled tree sum, `ru_maxrss` from `wait4`). Wall and CPU time come from `wait4`.
6. **Manifest.** Each line is appended with a single `write()`, and the file is fsynced at each task end. Line types: `started`, `finished`, `not_started`, `interrupted`, and a final `worker_done` with the counts.
7. **Signals.** On SIGUSR1 (walltime) or SIGTERM (preemption, scancel; D9):
   - stop admitting;
   - send SIGTERM to all task groups, wait up to 30 s, then SIGKILL;
   - write the `interrupted` lines and `worker_done`, and exit 0.
8. **No `/tmp` or `/dev/shm`;** TMPDIR is the task's tmp dir. The worker's own memory stays at O(number of tasks).

### 3.4 Collection and outcome mapping (plugin)
- **`ok`:** `report_job_success`, and the observation goes into the history.
- **`time_limit` / `mem_limit`:** record a censored observation, and re-hold the job with only that limit ×2 (§5.4).
- **`oom_killed`:** re-hold without escalation, since it may have been an innocent victim.
  - A censored observation is recorded only if the task's peak was ≥ its own limit.
  - After 2 kernel kills, its memory limit is escalated anyway.
- **`interrupted`, `not_started`, or no line at all** (the worker died, e.g. NODE_FAIL or a crash): re-hold the job unchanged.
  - An interrupted task records a censored time observation (time > elapsed) (D3).
  - After 2 interruptions, the task gets its own worker, sized to its kill limit.
  - After `max_interruptions` (default 3), it is reported as an error.
- **`error*`:** `report_job_error(job_info, aux_logs=[out, err])`. Snakemake's own `--retries` then applies.
- **Unparseable or missing manifest:** all tasks of that worker count as interrupted, and the error is logged.

### 3.5 The `plan` protocol (JSON lines)
- `hello` → versions.
- `observe {records[]}`.
- `predict {tasks[] features}` → limits, mean, median and sd per task.
- `pack {held[] (task id, threads, predictions, age, flags), running workers summary, settings (hold time, target, slack, shapes, caps), now}` → `{workers[] {task ids, cores, mem, walltime, reason}, recheck_after_s}`.
- `shutdown`.

### 3.6 History record
- **Identity:** format version, timestamp, rule, version hash, factor group, params (map), input key (string or null), attempt number.
- **Outcome:** `ok|time_limit|mem_limit|oom_killed|interrupted|error`.
- **Measurements and limits:** wall_s, peak_rss_bytes, time_limit_s, mem_limit_bytes.
- **Where it ran:** worker seq, Slurm id, host.

`error` records are stored but not used for fitting.

**Golden fixtures** for every format live in `schemas/fixtures/`. Rust and Python tests both round-trip them, and Python validates them against the generated JSON Schema.

## 4. Holding, conflicts, packing
### 4.1 Holding rules (design), evaluated in every status cycle
The plugin's default for `seconds_between_status_checks` is 5 s [plan choice], so the hold time is checked at that granularity. Workers are submitted when one of these holds:
1. **Full worker:** the held work adds up to about `target_worker_time` (default 1 h, slack included) of planned time across a worker's cores.
2. **Hold time:** the oldest held job has waited `hold_time` (default 30 s).
3. **Nothing more can arrive** (D12) [plan choice]: no worker of ours is queued or running, and `run_jobs` delivered no new job during the last status interval.
4. **Long run:** a run whose planned time is above about 1 h is submitted at once, in its own worker.
5. **Calibration** [Q3 provisional]: if a (rule, version-factor group) has fewer than 20 observations, its first 20 random held runs are submitted at once in a short worker. The rest of that group stays held until those runs are collected, or until `calibration_max_wait` (default 20 min) has passed.

**Logging** (design):
- one info message per submitted worker: Slurm id, runs, cores, memory, time limit, and the triggering rule;
- one per hold episode ("holding N jobs for up to S s to fill a worker");
- other info messages only as listed in the design.

### 4.2 Packing (sls-pack)
- **Planned time per task:** mean exp(mu + σ²/2) [Q4 provisional; setting `plan_time_statistic`], plus the per-task overhead (§5.1).
- **Planned memory for admission:** the kill limit [Q5 provisional; setting `admission_memory = limit|median`].
- **Worker shapes:**
  - default 16 cores / 64 GB [plan choice; the design's "medium"];
  - grows in steps of 16 cores and 32 GB when a task needs more, up to the largest task's threads (D20);
  - at most 128 cores / 500 GB.
- **Algorithm:**
  1. Sort the held tasks by planned core-seconds, largest first.
  2. Fill one worker at a time, simulating the worker's own admission (list scheduling with the planned times), until the simulated makespan reaches the target.
  3. Walltime = makespan × `slack` (default 1.3) + 5 min, at most `target_worker_time` for normal workers. Long runs get kill limit + grace, capped at `max_walltime` (default 11 h 30 min) [Q7 provisional].
- **Runs that do not fit:** a run whose memory limit after escalation would exceed 500 GB, or whose time limit would exceed `max_walltime`, is reported as an error ("needs more than an ukko node has" / "longer than the 12 h preemption limit"). It is never moved elsewhere (design).
- **Properties tested:**
  - no task is lost or duplicated;
  - every worker has cores ≥ its largest threads and memory ≥ its largest limit;
  - walltimes stay within the caps;
  - the result is deterministic.

### 4.3 Conflicts (plugin, Python)
- **Directories of a job:**
  - write dirs: the parent of each output and log file, and each `directory()` output as a **subtree**;
  - read dirs: the parent of each input file.

  Paths are normalized lexically (`os.path.normpath` of the absolute path), never with `realpath`, which stats Lustre.
- **Index:** a map dir → {writers, readers} for exact dirs, plus a sorted list of subtree roots for the prefix checks.
- **What conflicts:**
  - write–write: the same dir, or a dir inside another job's subtree;
  - read–write.

  A job never conflicts with itself (B2). Rules listed in `shared_dirs_ok: [rule…]` are exempt [Q2 provisional].
- **Bookkeeping:**
  - A job enters the map when it enters `held`. It leaves when its worker is collected, or when it is reported as an error or refused.
  - A held job that conflicts with an earlier job in the map is blocked and stays held until that job leaves the map.
  - Jobs are ordered by arrival, so a job only waits for older ones and never the other way round: no deadlock (design).
- **Reporting:** one warning per conflicting pair, and the `shutdown()` summary (pairs, directory, kind).
  - Local jobs are invisible to the plugin, so conflicts with them are listed as "possible", and only from what the DAG shows when the plugin looks (D6).

## 5. Resource prediction (sls-predict)
### 5.1 Model (design + evaluation `hier_gauss`)
- **Per rule and target** (log wall seconds, log peak RSS):
  y = mu + Σ main[param=value] + Σ pair[(p1=v1, p2=v2)] + u[param set] + b[input] + c[input × factor group] + d[cell] + v[version, factor group]
- **Fitting:** shrunk group means by backfitting: effect = Σresidual / (n + σ²/τ²), with τ² from the method of moments. σ² is floored at 0.05.
- **Prediction:**
  - an unseen level adds 0, with variance τ²; a seen one adds τ²σ²/(nτ² + σ²);
  - the version factor starts at 0 with variance 0.25; its update and heterogeneity term follow evaluation report §6;
  - sd² = the sum of the component variances + σ².
- **Requests:** limit_time = exp(mu + z_0.99·sd) and limit_mem = exp(mu + z_0.8·sd), with floors 60 s / 0.25 GB and the caps of §4.2. The quantiles are settings.
- **Per-task overhead:** a per-rule constant. It is the median of (measured wall time − tool time) where that is available, else 1 s. It is added to the planned time, not to the limits.
- **Censored observations:** imputed in each sweep as E[y | y > log limit] under the current prediction (Tobit E-step).
- **Cold start** (no history for the rule):
  - mu = the log of Snakemake's declared `runtime`/`mem_mb` if the rule declares them, else the floors;
  - sd = 1.5 for time and 1.0 for memory [plan choice].
- **Parity test:** export a sample of `sls-predict-eval/data/dataset.parquet` and the Python `hier_gauss` predictions (scripts/models.py) as JSON fixtures. The Rust predictions must match within 1e-6 relative on the same splits.

### 5.2 What a run is, per rule (settings, D7)
- **`input_wildcards[rule]`:** the wildcards that identify the input. Default: none, so there is no input part.
- **Parameters:** all other wildcards, the params values not derived from wildcards (as strings), and threads.
- **`version_inputs[rule]`:** names of rule inputs whose file-content hash is the code version.
  - Default: sha256 of the rule's shell template plus the content of its conda env file.
  - Hashes are cached in memory by (path, size, mtime_ns).
- **`version_factor_by[rule]`:** wildcards that split the version factor. Default: none, so one factor per rule.
- **Example profile for TSE:**
  - tsalign: input = the pair wildcards, version_inputs = [binary], factor_by = [alignment_method];
  - fpa_scan: the same way.

### 5.3 History store
- **Files:** `history/<rule>.jsonl`, append-only. Only the main process writes them, and Snakemake's workdir lock already prevents two concurrent main processes.
- **Reading:** once, by `plan --serve`, at start.
- **Compaction at start-up:** when a file exceeds `history_max_records` (default 1,000,000), the plugin keeps the latest 3 versions per rule and drops the older ones (rewrite, then rename).

### 5.4 Retry escalation (design "On failure")
- Only the limit that failed is raised: new limit = 2 × max(old limit, measured peak), clamped to the caps.
- If the cap was already reached and is hit again, the job is reported as an error.
- After `max_limit_retries` (default 5), the job is reported as an error.

## 6. Parts = PR stack
Every part goes through these steps:
1. its own issue with a checklist;
2. tests first, then the implementation, by a subagent in its own worktree;
3. adversarial review by an independent subagent, which gets the code, the design, the plan and the issue, but not the implementer's report;
4. fixes and re-review until there are no blockers or majors;
5. a PR with "Part of #2, #<part issue>", stacked on the previous part's branch.

| # | Part | Contents | Done when |
|---|---|---|---|
| P0 | Skeleton + CI + docs | workspace; crates with empty libs; binary with `--version`; maturin wheel; plugin that registers `slurm-lustre` with its settings dataclass (every setting above, documented); start-up self-test; GitHub Actions: fmt, clippy -D warnings, cargo test, ruff, mypy, pytest, and a smoke test that builds and installs the wheel and runs `snakemake --executor slurm-lustre --help`; docs/plan.md (this plan); docs/requirements.md (the requirements checklist, with the planned tests) | CI green |
| P1 | Formats | sls-schema types; JSON Schema generation (`schemars`); Python mirrors (dataclasses + validation); fixtures; version checks; `check` subcommand | round-trip tests in both languages |
| P2 | Worker | all of §3.3, tested with real processes: parallel admission, time limit, memory watchdog (with a memory hog), killing process groups, signal handling, manifest crash safety (kill -9 the worker mid-run), lazy files, no /tmp use (env check) | tests pass, review OK |
| P3 | Fake Slurm | Python scripts `sbatch`, `squeue`, `sacct`, `scancel` plus a state dir. They run the job script as a local subprocess (no cgroups) and emulate: pending time, walltime TIMEOUT with `--signal` B:USR1, SIGTERM from scancel, preemption, NODE_FAIL (kill -9), sacct OUT_OF_MEMORY when a task was OOM-killed, MinJobAge (a job leaves squeue after N s), injected sbatch failures | self-tests |
| P4 | Prediction | all of §5; parity test; property tests; benchmark: fitting 1M records < 5 s, predicting 10k < 50 ms | tests + bench |
| P5 | Packing + `plan --serve` | the §4.1 decisions for rules 1, 2, 4, 5; §4.2; the protocol server; a static-packing simulation on the evaluation dataset that reports blocked core-hours against the hand tables (D15) | tests + bench (packing 50k held < 200 ms) + simulation report |
| P6 | Plugin core | §1.1, §3.2, §3.4, §4.3, rule 3, logging policy, shutdown summary. e2e tests with real Snakemake 9.27.1 on the fake Slurm: shell rules with conda, `run:` fallback, `directory()`, `touch()`, failures, a limit hit and retry, walltime interruption, conflict blocking, `--keep-going`, Ctrl-C cancel | e2e green |
| P7 | Restart + history | the index; start-up recovery (D1: live orphans block overlapping jobs; finished orphans are matched by outputs + shellcmd hash); history recording with version hashes; compaction. e2e: SIGKILL the main process while workers are running or finished, then restart | e2e green |
| P8 | Docs, benchmarks, pilot plan | user guide with a TSE profile (`jobs:`, `max-jobs-per-timespan`, ignored slurm settings, the local-rule limitation); hot-path benchmarks in CI (non-failing); review of the requirements checklist; the real-cluster test plan as an issue, including the cgroup-delegation probe and the main-process throughput measurement (D14) | review against #1 OK |

**Parallel work:** after P1 is reviewed, P2, P3 and P4 are developed in parallel in separate worktrees, each branched from P1's branch. The stack order stays P0 → … → P8: when P3's PR is opened it is rebased onto P2's branch, P4 onto P3, and so on. The parts touch disjoint directories, so these rebases are conflict-free.

## 7. Engineering practices
- **Tests first** for every part.
- **CI from P0;** every PR is green before review. The checks include `cargo clippy -D warnings`, `ruff`, and `mypy --strict` on the plugin.
- **Requirements checklist** `docs/requirements.md`: one line per requirement sentence of #1 and per resolution in #3, each with the test that covers it. Every part updates it; P8 reviews it.
- **Benchmarks** of the hot paths: fit, predict, pack, conflict check, manifest parsing.
- **No network or cluster access in tests;** e2e tests use the fake Slurm on dx3 and in CI.
- **Each PR description** lists its requirement lines and its review rounds, with a link to the part's issue.
