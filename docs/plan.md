# Implementation plan: slurm-lustre-scheduler

Status: **v4**. This plan implements the design in #1. It includes the resolutions of design review round 1 (#3) and of plan reviews round 1 (#4), round 2 (#5) and round 3 (#6).

The plan does not change any agreed decision:
- Where the design is silent, the plan makes a choice, marked **[plan choice]**.
- Where a design question to Sebastian is pending (#3 Q1–Q9, #5 Q10), the plan uses the recommended option as a provisional default, implemented as a setting, marked **[Qn provisional]**. Parts whose behaviour depends on an open question are implemented and reviewed, but their PR says which defaults are provisional. Sebastian's answer may change a default, not the structure.
- Interpretations of ambiguous design sentences are marked **[interpretation]** and listed in #4/#5.

## 0. Names and repo layout
- **Names** [plan choice]:
  - executor `slurm-lustre`;
  - Python package `snakemake_executor_plugin_slurm_lustre`;
  - distribution `snakemake-executor-plugin-slurm-lustre`.
- **Binary:** one Rust binary, `slurm-lustre-scheduler`. Its subcommands:
  - `plan --serve [--no-history]`
  - `run <worker-dir>`
  - `check <file>`
  - `import-history`
- **Packaging:** one wheel built by maturin (`bindings = "bin"`, `python-source = "python"`, `module-name`).
  - CI builds a `manylinux_2_34` wheel with `PyO3/maturin-action`, so it runs on turso (EL9, glibc 2.34).
  - Binary lookup: the setting `binary`, then `sysconfig.get_path("scripts")`, then the user scripts dir, then `shutil.which`. The binary's `--version` must equal the plugin version.
- **Dependencies:** `snakemake>=9.27,<10` (internals are used, D21), `snakemake-interface-executor-plugins>=9.4,<10`. Python ≥ 3.11. CI runs 3.11 and 3.14.
- **Layout:**
  ```
  crates/sls-schema  crates/sls-admission  crates/sls-worker  crates/sls-predict  crates/sls-pack  crates/slurm-lustre-scheduler
  python/snakemake_executor_plugin_slurm_lustre/   pyproject.toml
  schemas/ (+fixtures/)   tests/reference/ (numpy model)   tests/fake-slurm/   tests/e2e/   bench/   docs/
  ```

## 1. Processes and threads
### 1.1 Main process (Snakemake + plugin, login node)
**Executor API.**
- `CommonSettings`: `non_local_exec=True`, `implies_no_shared_fs=False`, `job_deploy_sources=False`, `pass_envvar_declarations_to_cmd=False`, `auto_deploy_default_storage_provider=False`, `can_transfer_local_files=False`, `pass_default_resources_args=True`, `pass_default_storage_provider_args=True`.
- The plugin refuses to start in these cases:
  - `shared_fs_usage` lacks `input-output` or `persistence`;
  - `--immediate-submit` is set.
- The setting `status_interval` (default 5 s) sets `next_seconds_between_status_checks`. A user value of Snakemake's own option other than 10 takes precedence.

**Threads.** The status thread is the only owner of the plugin state.
- **`run_jobs` (scheduler thread).** For each job:
  1. Call `run_job_pre(job)`, which already prints the job.
  2. Classify the job, checking `is_group()` first.
  3. Evaluate everything Snakemake-side the plugin will need later (R8, S13): `shellcmd`, `params`, `resources`, `threads`, `wildcards`, `conda_env`, IO flags, and for fallback jobs `format_job_exec(job)`.
     - This runs on the scheduler thread, where Snakemake itself evaluates these things. Params functions may do I/O.
     - If the command contains `<TBD>`, it is rendered with a unique sentinel for `resources.tmpdir` (`job.format_wildcards(rule.shellcmd, resources=<copy>)`). The sentinel is replaced at pack time.
     - An exception for one job is caught and stored in that job's record. The status thread then reports it with `report_job_error`, so the exception never reaches `schedule()`.
  4. Put an immutable `JobRecord` (job, evaluated fields or error, arrival time) into a thread-safe inbox (`queue.SimpleQueue`).

  No lock and no Slurm call. Held jobs are not reported as submitted (D2).
- **Snakemake callbacks.** The plugin takes no lock inside `handle_job_success`/`handle_job_error`.
- **Subprocesses.** Every Slurm CLI subprocess, and `plan --serve`, is started with `start_new_session=True`, so Ctrl-C does not kill them midway (R2). Every Slurm CLI call has a timeout (`slurm_cmd_timeout`, default 120 s, S2). A timeout counts as a failure of that call.
- **Liveness and claims via `flock`** (S1, S11). turso mounts Lustre with `flock`, so locks are coherent across nodes.
  - For its whole life, a run holds `flock(LOCK_EX)` on its own index file `runs/<run-id>.jsonl`.
  - At start-up the plugin tests that `flock` works on the state dir. If it does not, it falls back to two mechanisms:
    - an `alive` heartbeat line, written every 5 min by a dedicated timer thread, never by the status cycle;
    - a claim file `runs/<dead-id>.recovering.<n>`, created with `O_EXCL`. It contains the claimant's run-id, and the claim is stale when the claimant fails the liveness test.

**Start-up (first status cycle, before the first inbox drain; R23).**
1. Run the self-test of the internal attributes (D21). The scheduler does not exist yet when the executor is created, so this happens here. The checked attributes:
   - `Job`: `shellcmd`, `is_shell`, `is_run`, `is_script`, `is_notebook`, `is_wrapper`, `is_cwl`, `is_shadow`, `is_group`, `benchmark`, `conda_env`, `container_img`, `env_modules`, `format_wildcards`, IOFile flags;
   - `snakemake.shell.shell`: `_process_prefix`, `_process_suffix`, `get_executable`, `conda_block_conflicting_envvars`;
   - scheduler: `_errors`, `keepgoing`, `_user_kill`, `_executor_error`.
2. Recovery (§2): adopt or collect orphans and build the orphan match map.
3. Start `plan --serve`.

Only then is the inbox drained.

**`check_active_jobs(active)` — one cycle.**
- The body runs inside `try: … except Exception: log` and is followed by the yield. Nothing propagates out of `check_active_jobs` (R25, S12).
- The yield covers exactly the infos that were in flight *before* this cycle and are still in flight. Infos reported as submitted during this cycle are not yielded; Snakemake appends them itself.
- The plugin's registry is authoritative: it reports success or error for every job it accepted, whatever happens to Snakemake's `active` list.
- An `idle` event is cleared at the start of each cycle and set at its end.
1. **Drain the inbox.**
   - `refused` jobs (GPU resources, or threads > 128) → `report_job_error`.
   - Jobs that match an orphan (§2 step 4) → `report_job_submission`, then `report_job_success`.
   - Every other job enters the conflict map (§4.3) and the held set, and `plan` gets an `add`.
2. **Slurm poll**, at most every `slurm_poll_interval` (default 60 s). Run one `squeue --me --noheader -o '%i|%j|%T|%r'` and filter in the plugin on the name prefix `sls-<run-id>-` and on adopted workers' names (R1).
   - A submitted worker that is not listed has ended.
   - A pending reason in `fatal_pending_reasons` (default `BadConstraints`, `PartitionConfig`, `QOSMax*PerJob`; these can never resolve) → `scancel`, then report its jobs as errors [owner acknowledgement requested in #6, since D19 said "never a failure"].
   - Any other pending reason only means the worker is waiting. That includes `ReqNodeNotAvail`, which appears for maintenance reservations and drained nodes (S5). A reason that persists for more than 1 h is logged once as a warning.
3. **Collect** each ended worker once (§3.4).
   - Run one batched `sacct --jobs=<ids> -X` for diagnostics.
   - Re-check the jobs blocked by an adopted orphan against the orphan match map (R4).
4. **Holding decision:** `pack` (§3.5, §4).
5. **Submit** each planned worker:
   1. `mkdir` the worker dir and the output/log parent dirs [Q1 provisional];
   2. write `batch.json`;
   3. write `runs/<run-id>/<seq>.tasks.json` (output, log and input paths and `sha256(shellcmd)` per task; kept out of the index, R18);
   4. append `submitting <seq>` to the index and fsync;
   5. call `report_job_submission(SubmittedJobInfo(job, external_jobid=<worker name>))` per task;
   6. run `sbatch --parsable`;
   7. append `submitted <seq> <id>` and fsync;
   8. send `submitted` to `plan`.

   **If `sbatch` fails or times out** (S2), a non-zero exit does not prove that no job was created. So the plugin:
   1. runs `squeue --me` and looks for the exact worker name;
   2. if the job is listed: records its id and treats the worker as submitted;
   3. otherwise: runs `scancel --name=<worker name>` defensively, appends `abandoned <seq>`, and sends `release` to `plan` with a `not_before` backoff (30 s … 5 min). The tasks get a new worker seq.

   After `sbatch_failure_budget` (default 15 min) of consecutive failures, the jobs are reported as errors.

   The stop flag (cancel) is checked before every `sbatch` (S12).
- **Cycle errors** (D11): logged, then retried with backoff. After `max_cycle_error_time` (default 30 min) of continuous failure, the held jobs are reported as errors. Submitted workers are kept.
- **Stopping submission** (D22): when the scheduler is in its error state without keep-going, or `_user_kill` is set, the plugin stops submitting and reports its held jobs as errors.
- **`cancel_jobs` / `cancel()`** (R2). `RemoteExecutor.cancel()` calls `cancel_jobs` before `shutdown()`. So `cancel_jobs`:
  1. sets a stop flag;
  2. waits up to 60 s for the `idle` event, which returns at once if no cycle is running;
  3. `scancel`s this run's uncollected workers by id, and workers in state `submitting` without an id by `--name`, plus adopted orphans;
  4. appends `cancelled`.
- **`shutdown()`:**
  1. `super().shutdown()`, which joins the status thread;
  2. the conflict summary, including possible conflicts with local jobs (§4.3);
  3. `shutdown` to `plan`;
  4. an `ended` line in the index;
  5. release the index flock.

  **Run lifecycle** (S10). `end <run-id>` is appended to `active.jsonl` only when no uncollected or adopted worker remains. This happens after a normal finish. After cancel or an executor error it does not, so a later run recovers and collects the cancelled workers.

### 1.2 `plan --serve`
- **Protocol:** JSON lines on stdin/stdout with request ids (§3.5). It exits on stdin EOF.
- **Start-up:** the history fit runs on a background thread, and the server answers at once. Until the fit is done, predictions come from the last model snapshot (`history/<rule>/model.json`, written after each completed fit) or from the cold start (R7).
- **Refits:** asynchronous, after `observe`. The server keeps the held set, but the plugin keeps the **authoritative mirror**: held tasks, flags, `not_before`, packable-since times, calibration decisions and timers. After a co-process restart, the plugin replays the mirror (R14).
- **Crashes:** after 3 crashes in 10 min, the plugin restarts it with `--no-history` (cold-start predictions only). If that crashes as well, the cycle-error path applies.

### 1.3 Worker (`run <dir>`, inside the Slurm job)
- **Job script:**
  ```
  #!/bin/bash
  #SBATCH --cpus-per-task --mem --time        (time rounded up to whole minutes)
  #SBATCH --constraint=<constraint, default "ukko&c">
  #SBATCH --no-requeue
  #SBATCH --signal=B:USR1@<grace>             (grace default 300 s)
  #SBATCH --output=<dir>/slurm-%j.out
  #SBATCH --job-name=sls-<run-id>-<seq>
  exec <abs binary> run <dir>
  ```
  With `exec`, the worker is the batch shell and receives `B:USR1`.
- No `srun`, and no `/tmp` or `/dev/shm`.
- The profile settings `slurm_extra`, `slurm-requeue`, `constraint`, `clusters` and `slurm_partition` are ignored, with one warning.

## 2. Directories, run index, recovery
**Plugin root:** `<workdir>/.snakemake/slurm-lustre/` (setting `state_dir`). It holds:
- **`runs/active.jsonl`**
  - append-only `start <run-id>` and `end <run-id>` lines; never compacted (R9);
  - it gives the known run-ids, so no directory listing is ever needed;
  - every line carries format/version, so there is no separate header and no creation race (S10).
- **`runs/<run-id>.jsonl`** (the run index, flock-held by its run)
  - a header line with host, pid, process start time and versions;
  - event lines: `submitting`, `submitted`, `abandoned`, `collected`, `cancelled`, `adopted <run>/<seq>`, `alive` (heartbeat fallback only), `ended`;
  - each event is one `write()` plus `fsync`.
- **`runs/<run-id>/<seq>.tasks.json`**: per-task paths and command hash, written before `sbatch`.
- **`workers/<run-id>/<seq>/`**: `batch.json`, `manifest.jsonl`, `slurm-<id>.out`, the lazily created `tasks/<task_id>.out|.err` [Q8 provisional], and `tmp/`.
  - `tmp/` is one TMPDIR per worker [I3]; the setting `per_task_tmpdir` switches to one per task. The worker empties `tmp/` at exit.
- **`history/<rule>/<run-id>.jsonl`** and **`history/<rule>/compacted.json`**. The latter is a pointer file naming the current compacted file(s).

**Recovery at start-up.** It never lists a directory; all names come from `active.jsonl` and the run indexes.
1. Read `active.jsonl`. Every run with a `start` and no `end` is a candidate.
2. **Is the candidate dead, and can we claim it?** Try `flock(LOCK_EX|LOCK_NB)` on its index (S1).
   - **Lock acquired:** the run is dead, and we hold the claim for the whole recovery. If we die, the lock is released, so the claim can never go stale.
   - **Lock busy:** the run is alive, or another run is recovering it. Skip it.
   - An `ended` line without an `end` in `active.jsonl` means dead (cancelled), whatever the host.
   - The heartbeat fallback (no flock) uses the liveness rules of v3 (same host: pid + start time; foreign: silent > 15 min) and the `.recovering.<n>` claims of §1.1.
   - The setting `recover_foreign_runs = auto|never|always` overrides this.
3. **Workers to recover:** all workers of the dead run, including the ones it had adopted (its `adopted` lines point to the original run's `.tasks.json`).
4. **Each uncollected worker:**
   - found in `squeue` (by id, or by job name when it has no id) → adopt it. Its tasks' paths (from `.tasks.json`) enter the conflict map as an earlier job, so overlapping new jobs block.
   - ended → collect it now.
   - no id and not in squeue: check `sacct --name=<name> -S <run start>` and whether its `manifest.jsonl` exists (reading it is allowed, since the job is not in squeue). If neither shows it, it was never submitted (S14).
5. **Orphan match map.** For every `shell` orphan task with outcome `ok` (collected now, or collected later from an adopted worker, R4), key = (sorted output paths, `sha256(job.shellcmd)` as rendered in `run_jobs`, before the tmpdir substitution). Fallback orphans are never reused: their commands contain a random path and the attempt number (S14). A new job with the same key is reported successful without running, if:
   - the orphan task started later than the mtime of every input (one stat per input);
   - all its outputs exist.

   A held job that was blocked by an adopted orphan is checked against the map again when the orphan is collected, before it is unblocked.
6. Append `ended recovered_by=<run-id>` to the dead run's index (we hold its lock, so we are its only writer). Adopted workers are now tracked in our own index. Append `end <dead-id>` to `active.jsonl`.
7. **`--rerun-incomplete` is required** [I2]. Orphaned outputs carry incomplete markers, and without the flag Snakemake stops before the plugin starts. The docs say so.

**Retention.**
- After collection, the main process unlinks the known files (task files as recorded in the manifest), then rmdirs the known dirs, unless a task failed. If an rmdir fails (for example `tmp/` is not empty because the worker was killed during clean-up), the dir is left in place. Such dirs are counted, and their number is reported at shutdown (S22).
- Setting `keep_worker_dirs = never|failed|always`, default `failed`.

**Go-dark.**
- A worker dir is read only after the worker has left squeue.
- No directory is listed.
- The worker writes only in its own dir, plus whatever the commands write.

## 3. Formats and behaviour
Every JSON document, and the first line of every JSONL file, carries `"format"` and `"version"`. Readers reject unknown versions.

### 3.1 `batch.json`
**`worker`:**
- name, seq, run_id;
- cores, mem_bytes, walltime_s (rounded to whole minutes, as submitted), grace_s, `term_lead_s` (default 45);
- plugin_version;
- watchdog_interval_s;
- `memory_events_path` (override for tests);
- `fsync_interval_s`;
- `worker_creates_dirs` (Q1, R21);
- `io_buffer_bytes`.

**`tasks[]`:**
- `task_id`, `rule`, `kind`, `workdir`;
- `executable`, `argv0`, `args` or `script_file`;
- `env_set`, `env_unset`;
- `outputs[] {path, is_directory}`, `logs[]`;
- `threads`, `mem_limit_bytes`, `admission_mem_bytes` (Q5, R21), `time_limit_s`;
- `planned_time_s`;
- `order` (the admission order, computed by `plan`, R15).

### 3.2 Building a task (plugin)
**`shell` kind.** A job is a `shell` task when `is_shell` holds and none of the following applies:
- group job, `shadow`, `benchmark`, `container_img`, `env_modules`;
- `pipe()`/`service()` outputs, storage-plugin IO, `update`/`protected` outputs;
- an un-renderable `<TBD>` in the command.

The command mirrors `shell()` (shell.py:77-85, 225-227, 279-311):
- **Prefix:** `_process_prefix`, or `set -euo pipefail; ` when there is no prefix and the shell is bash.
- **Joining:** as in Snakemake, with `_process_suffix` appended.
- **Executable:** the `shell_exec` resource, or `get_executable()`. argv0 is `/bin/sh`.
- **Environment:**
  - `OMP_NUM_THREADS`, `GOTO_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS`, `NUMEXPR_NUM_THREADS` = threads;
  - `TMPDIR/TMP/TEMP/TEMPDIR` = the worker tmp dir.
- **Conda** (D13), computed once per env:
  - **Precomputed:** `PATH=<env>/bin:$PATH`, `CONDA_PREFIX`, `CONDA_DEFAULT_ENV`, `CONDA_SHLVL=1`. `PYTHONPATH R_LIBS PERLLIB PERL5LIB` are unset, unless `conda_not_block_search_path_envvars` is set.
  - **Fallback to activation:** if the env has `etc/conda/activate.d` scripts, or it is a named or external env, the command gets Snakemake's own `source <base>/bin/activate '<env>';` prefix instead, with one info message per env (R26).
- **`<TBD>` (resources.tmpdir):** the command is rendered again at packing time with `job.format_wildcards(rule.shellcmd, resources=<copy with tmpdir=worker tmp>)`. Nothing is evaluated again (R8). If `<TBD>` remains, the job goes to fallback.

**`fallback` kind.**
- The task is `bash -c <format_job_exec(job)>`, with `--cores <threads>` through an overridden `get_job_args`/`cores`.
- Each fallback job runs in its own worker [Q6 provisional: sequential batching optional, default off].
- One info message per rule.

**Rules that render `{resources.*}` or `{attempt}` into the command** (D8):
- one warning;
- limit hits are reported to Snakemake;
- the escalated limits are kept per (rule, outputs);
- a warning if `--retries` is 0.

### 3.3 Worker, per task
1. **Admission.** One shared Rust function, in a small crate `sls-admission` that depends only on `sls-schema` (S19), is used by both the worker and the packing simulation (R15). The worker's admission capacity is `mem_bytes − worker_overhead` (§4.2). It goes through the tasks in `order` and starts each one that fits (skip-ahead, first fit):
   - free cores ≥ threads;
   - free memory ≥ `admission_mem_bytes`;
   - remaining walltime − grace − 60 s ≥ `planned_time_s` (D3, R6).

   A task that can never be started is recorded as `not_started`.
2. **Prepare.**
   - `cd workdir`.
   - Delete the old outputs (`rm -rf` for directory outputs) and logs.
   - Parent dirs exist already [Q1 provisional]. With `worker_creates_dirs`, the worker runs `mkdir -p`.
   - The time this takes is measured as the task's **overhead**, separately from the task's wall time (R19).
3. **Spawn.**
   - The worker is a `PR_SET_CHILD_SUBREAPER`.
   - Each task runs in its own process group, with the env tag `SLS_TASK_ID` and `oom_score_adj=+500`.
   - stdin is `/dev/null`.
   - stdout and stderr are pipes created with blocking `pipe2`. Only the **read end** is set to `O_NONBLOCK`; the task's write end stays blocking, so backpressure blocks the task instead of making its writes fail with EAGAIN (S7). A test checks the child's stdout flags.
   - One I/O thread (epoll) reads into bounded per-task buffers (`io_buffer_bytes`, default 1 MiB). A separate writer thread does the file writes. A slow Lustre write never blocks the reader unless a buffer is full (R17).
   - The files are created on the first byte.
4. **Process tracking.** One `/proc` scan per watchdog tick (0.5 s) updates the pid→task map:
   - by ppid;
   - a pid reparented to the worker is identified by `SLS_TASK_ID` from `/proc/<pid>/environ`;
   - keyed by (pid, starttime).

   An untagged reparented process (environment cleared or unreadable) belongs to no task. It is counted as worker-level memory, which reduces the free memory for admission, logged once, and killed at worker exit.
5. **Memory:** per task, the sum of `RssAnon + RssShmem + VmSwap` from `/proc/<pid>/status`. Above `mem_limit_bytes`, SIGKILL all pids of the task.
6. **Time:** at `time_limit_s`, SIGTERM all pids of the task, then SIGKILL 10 s later.
7. **End.**
   - Leftover pids of the task are killed.
   - Peak = max(sampled sum, `ru_maxrss`).
   - Outcome:
     - `ok`: exit 0;
     - `time_limit` / `mem_limit`: the worker killed the task;
     - `oom_killed`: exit 137, or SIGKILL not sent by the worker, **and** the `oom_kill` counter in the leaf cgroup's `memory.events` rose during the task's lifetime;
     - `interrupted`: the worker is terminating, or **any non-zero exit** is followed within 2 s by a SIGTERM to the worker (R16);
     - `error` / `error_sigkill`: everything else.
8. **Manifest:**
   - lines `started`, `finished` (with wall, cpu, peak, overhead), `not_started`, `interrupted`, `worker_done`;
   - one `write()` per line;
   - fsync every `fsync_interval_s` (30 s) and at exit;
   - the last line per task wins, and a torn last line is ignored.
9. **Signals** (D9, R6). The aim is to record unfinished tasks cleanly (design).
   - **On USR1** (walltime warning; it may come up to 60 s early): stop admitting. Running tasks continue.
   - **At walltime − `term_lead_s`:** write `interrupted` lines, fsync, SIGTERM the tasks, then SIGKILL after 15 s. All deadlines are computed from `SLURM_JOB_END_TIME` when it is set, else from `SLURM_JOB_START_TIME` + walltime, else from the worker's own start time (S16).
   - **On SIGTERM** (preemption, scancel, Slurm's end of walltime): immediately write `interrupted` lines and `worker_done`, fsync, SIGTERM the tasks, wait at most 20 s (KillWait is 30 s), then SIGKILL and exit.

### 3.4 Collection (plugin)
| Outcome | What the plugin does |
|---|---|
| `ok` | `report_job_success`; history observation; enter the orphan map if the worker was adopted. |
| `time_limit`, `mem_limit` | Censored observation; re-hold with only that limit ×2 (§5.4). |
| `oom_killed` | Re-hold without escalation. Censored observation only if peak ≥ the task's own limit. After 2 kernel kills, escalate memory anyway. |
| `interrupted`, `not_started`, missing | Re-hold unchanged. A censored time observation if it was interrupted (D3). After 2 interruptions the task gets its own worker sized to its kill limit; after `max_interruptions` (default 3), error. |
| `error*` | `report_job_error(job_info, aux_logs=[existing task files])`. |
| torn or unparseable manifest | Tasks without a valid end line count as interrupted. |

### 3.5 `plan` protocol (JSON lines, request ids, incremental)
| Request | Contents | Reply |
|---|---|---|
| `hello` | settings (hold time, target, slack, shapes, caps, quantiles, calibration) | versions |
| `add` | tasks with features, threads, flags, `not_before`, packable-since, escalated limits (if any) | ack with the predictions |
| `update` | task id, flags, `not_before`, escalated limits | ack |
| `remove` | task ids | |
| `observe` | records | returns at once; refit runs asynchronously |
| `pack` | `now`, running workers summary, `inbox_quiet` (rule 3, R14) | `{workers[] {cores, mem, walltime, reason, tasks[] {id, time_limit_s, mem_limit_bytes, admission_mem_bytes, planned_time_s, order}}, changed_predictions[], model_token}` |
| `submitted` | ids | marks them done |
| `release` | ids, `not_before` | puts them back to held (for an unknown id, the plugin sends `add` instead) |
| `predict` | features (+ escalated limits) | limits, mean, median, sd |
| `shutdown` | | |

- Tasks returned by `pack` become `submitting` in the co-process. `submitted` marks them done; `release` puts them back.
- The `model_token` is an opaque string, compared only for inequality.
- **Escalated limits:** each limit is the max of the escalated value and the current prediction (S9).
- **Replay after a co-process restart:** `hello`, then `add` for all held tasks and all `submitting` tasks with their flags, times and escalations, then `pack`-state for the `submitting` tasks, then the calibration state.

### 3.6 History record
| Field group | Fields |
|---|---|
| Identity | format/version, timestamp, run_id, worker, task_id, rule, version hash + first-seen timestamp, factor group, params, input key, attempt |
| Outcome | `ok|time_limit|mem_limit|oom_killed|interrupted|error` |
| Measurements | wall_s, overhead_s, peak_rss_bytes, time_limit_s, mem_limit_bytes, Slurm id, host |

Records are deduplicated on read by (run_id, worker, task_id).

## 4. Holding, conflicts, packing
### 4.1 Holding rules
**Packable** = not blocked by a conflict, not waiting for calibration, `not_before` has passed. The **packable age** counts from the moment a job became packable.

| # | Rule | When it fires |
|---|---|---|
| 1 | Full worker | the packable work fills a worker to the target (§4.2), or reaches `max_tasks_per_worker` (S21) |
| 2 | Hold time | the oldest packable age ≥ `hold_time` (30 s) |
| 3 | Nothing more can arrive (D12) | no worker of ours is queued or running, and `inbox_quiet` |
| 4 | Long run | planned × slack + 360 s > `target_worker_time` → its own worker; it bypasses calibration |
| 5 | Calibration [Q3 provisional] | see below |

**Rule 5 in detail.** Setting `calibration_runs`, default 20; 0 disables the rule.
- When a (rule, factor group) of the current version has fewer than `calibration_runs` observations, the plugin draws one sample of `calibration_runs` packable jobs of the group, once per run, after its first `hold_time`.
- The sample goes into short workers.
- The rest of the group waits until the sample is collected (censored, failed or interrupted results count as collected) or until `calibration_max_wait` (20 min) has passed.
- When calibration completes, the plugin logs one info message.

**What is packed** [I1]: rules 1–3 pack all packable jobs; rule 4 submits the long run only; rule 5 submits the sample only.

**Logging:**
- one info message per worker (Slurm id, runs, cores, memory, time limit, triggering rule);
- one per hold episode;
- one per calibration;
- otherwise only the messages the design lists.

### 4.2 Packing (sls-pack)
- **Planned time:** the predicted mean exp(mu + sd²/2) [Q4 provisional] plus the rule's mean overhead (§5.1).
- **Admission memory:** the kill limit [Q5 provisional].
- **Fill.**
  - Tasks are taken in planned core-seconds, largest first.
  - The worker's admission is simulated with the shared `admission` function (R5, S3). Its capacity:
    - cores = max(the shape's cores, the largest threads in the worker);
    - memory = max(the shape's memory, the largest single limit).
  - A task is added while makespan × `slack` (1.3) + 360 s ≤ `target_worker_time` (1 h).
  - Every task that is not a long run fits into an empty worker.
  - **Cost** (S20): the simulation is not re-run after each added task. While the core-seconds lower bound of the makespan is below 90 % of the target, tasks are added without simulating. After that, the plugin bisects on the number of tasks. Each worker therefore needs O(n log n) simulations at most.
- **Worker size.**
  - Cores: the capacity for full workers. A partial last worker shrinks to max(largest threads, the simulated peak of concurrent cores).
  - Admission memory: min(capacity, the simulated peak sum of concurrent admission memory).
  - `--mem` = admission memory + `worker_overhead`, rounded up to 1 GB and at most 500 GB (S15). `worker_overhead` = 512 MB + tasks × 2 × `io_buffer_bytes`, capped at 4 GB, plus 3 % margin.
- **`max_tasks_per_worker`** [Q10 provisional, default 2000] (R18).
- **Walltime.**
  - Normal workers: makespan × slack + 360 s, rounded up to whole minutes.
  - Long runs: kill limit + grace + 60 s, capped at `max_walltime` (11 h 30 min) [Q7 provisional].
- **Caps.**
  - Initial limits are clamped to 500 GB minus `worker_overhead`, and to the **task time cap** = `max_walltime` − grace − 60 s − `term_lead` (S4). A task at the cap therefore hits its own limit (`time_limit`) before the worker's walltime ends.
  - Only an escalated limit beyond a cap, or a hit at the cap, produces an error. Such runs are never moved to other nodes.
- **Properties tested:**
  - no task is lost or duplicated;
  - every non-long task fits a worker;
  - worker sizes and walltimes stay within the caps;
  - simulated concurrency equals what `admission` does in the worker;
  - the result is deterministic.

### 4.3 Conflicts (plugin)
- **Directories per job.**
  - Write dirs: the parents of outputs and logs, plus `directory()` outputs as subtrees.
  - Read dirs: the parents of inputs, plus `directory()` inputs as subtrees.
  - Paths are made absolute and normalized lexically, never with `realpath`.
- **Index:** sorted sets of dirs and of subtree roots, with range queries.
- **What conflicts:** write–write and read–write. A job never conflicts with itself. Rules listed in `shared_dirs_ok` are exempt [Q2 provisional].
- **Bookkeeping.**
  - A job enters the map when it is drained and leaves when it is collected, or when it is reported as an error.
  - Adopted orphans enter the map first.
  - A blocked job waits only for older jobs, so there is no deadlock.
- **Reporting.**
  - One warning per (dir, kind), with a pair count.
  - The `shutdown()` summary, aggregated by dir.
  - **Local jobs** (D6, R20): at shutdown, the outputs and inputs of the DAG's local jobs that ran are compared with all remote jobs the plugin saw. Overlaps are listed as "possible conflicts with local jobs (not preventable)".

## 5. Resource prediction (sls-predict)
### 5.1 Model (fully specified, R12)
**Columns per rule.** The input key comes first, then the wildcards in rule order, then the params (as strings), then threads. Levels are coded as dense `u32`. If a column's level partition duplicates an earlier column's, it is dropped.

**Blocks:**
- one block per parameter (main effects);
- one per parameter pair;
- `u` (param set), `b` (input), `c` (input × factor group), `d` (cell = input × param set), `v` (version × factor group).

**Model**, per target (log wall s, log peak RSS):

  y = mu + Σ blocks + ε

**Fitting on sufficient statistics, two levels** (R7, S6). TSE has about one run per (param set, input, version), so cells alone barely compress the data.
- **Level 1, cells** (param set, input, version), stored as (n, Σy, Σy²). Censored records are imputed at the **start** of each sweep, then aggregated.
- **Level 2, param sets.** The main, pair and `u` blocks depend only on the param set. Their updates use per-param-set sums of the cell residuals, recomputed once per sweep after the `b`, `c`, `d`, `v` updates. The cost per sweep is O(cells + param sets × blocks).
- **Initialisation:** mu = mean y, all effects 0.
- **One sweep:**
  1. impute;
  2. mu = mean residual;
  3. the param-set blocks in a fixed order (mains in column order, then pairs in lexicographic order, then `u`), each effect_l = Σresid_l / (n_l + σ²/τ²_block);
  4. `b`, `c`, `d`, `v` (cell level).
- **τ²_block** = max(Σ_l n_l·(raw mean_l)² / Σ_l n_l − Σ_l σ²/ L, 1e-4) (n-weighted, method of moments), re-estimated each sweep. L is the number of levels.
- **Noise σ²** = max(0.05, the pooled within-cell variance when the cells provide ≥ 100 within-cell degrees of freedom, else the variance of the final residuals) (S17).
- **Convergence:** max |Δ| < 1e-8, or 200 sweeps.
- **Versions** are ordered by first-seen time. The `v` block is shrunk like the others; there is no reference level. Its prior is `tau2_v = max(mean squared consecutive difference of the version effects, 0.25)`, as in models.py:114.
- **Calibration** of a new version and its heterogeneity term follow eval report §6 exactly. The residuals are those of the new version's records against the model without v.

**Prediction:**
- An unseen level adds 0 with variance τ².
- A seen level adds τ²σ²/(nτ²+σ²).
- sd² = Σ component variances + σ².
- Limits: exp(mu + z_q·sd), with q_time 0.99 and q_mem 0.8; floors 60 s / 0.25 GB; caps as in §4.2.
- Planned time = exp(mu + sd²/2) + overhead, where overhead = the rule's mean measured overhead (§3.3.2), 0.5 s before there is data.

**Censoring:** Tobit E-step, y ← E[y | y > log limit] under N(fitted value, sd²), with the predictive sd.

**Cold start** (no history for the rule):
- Snakemake's job resources serve as the kill-limit quantile: mu = log(value) − z_q·sd, with sd 1.5 (time) and 1.0 (memory).
- If there is no runtime: the setting `cold_start_runtime` (default 60 min). If there is no memory: Snakemake's default `mem_mb` (R11).
- The limits are clamped to the caps.

**Validation:**
- Exact parity: `tests/reference/model.py` (numpy) and Rust run the same fixed number of sweeps (50) on fixtures from `dataset.parquet`. Predictions must agree within 1e-9 relative.
- **Statistical, one-sided** (R13, S17). On the evaluation splits, with calibration n = 20 and pinned simulation settings (F = 0.5, ×2, floors 60 s / 0.25 GB):
  - coverage ≥ hier_gauss − 0.03 at q 0.99 (time) and 0.8 (memory);
  - the geometric mean of the blocked core-hour overhead across scenarios ≤ 1.10 × hier_gauss's. CSV → A* is excluded (too small).

  The hier_gauss references are recomputed at n = 20 and q_mem 0.8, using the eval scripts in a fresh venv.
  This test is a local benchmark script that reads `/abga/work/.../dataset.parquet` (path is a setting); it is not run in CI. The parity fixtures are small and committed.
  If the test fails, the failure is posted to the P4 issue as a question for Sebastian. It does not block the stack.
- The benchmark target is set from a measured spike at the start of P4. The goal is a start-up fit of 1M records in under 10 s, off the critical path.

### 5.2 What a run is, per rule (settings, D7)
- `input_wildcards[rule]`, default none.
- **Params:** all other wildcards, plus params, plus threads.
- `version_inputs[rule]` (file hash, cached by path/size/mtime). Default: a hash of the shell template plus the conda env file.
- `version_factor_by[rule]`.
- The TSE example profile is in the docs.

### 5.3 History store
- **Files:** `history/<rule>/<run-id>.jsonl`. The run-ids come from `active.jsonl`; the compacted files from `compacted.json`. No listing (R10).
- **Readers** tolerate ENOENT, ignore a torn last line, and deduplicate. They read the run files first and `compacted.json` last (S18).
- **Compaction** at start-up, only by the holder of `history/<rule>/.compacting` (created with `O_CREAT|O_EXCL`; stale after 1 h):
  1. merge the files of ended runs;
  2. drop versions older than the latest 3;
  3. write, fsync, rename;
  4. update `compacted.json` by write + rename;
  5. unlink the merged run files.

  Old compacted files are deleted only at the next compaction, so that a reader holding the previous pointer still finds them.

### 5.4 Retry escalation
- Only the limit that failed is raised: 2 × max(old, peak).
- The result is clamped to the cap. A hit at the cap is an error.
- `max_limit_retries` (5).
- The state is kept per (rule, outputs) for the run.

## 6. Parts = PR stack
Each part:
1. has its own issue (checklist, findings, resolutions);
2. starts with tests;
3. is implemented by a subagent in its own worktree;
4. gets an adversarial review by an independent subagent (code + design + plan + issue);
5. is fixed and re-reviewed until no blocker or major is left;
6. becomes a PR "Part of #2, #<issue>", stacked on the previous part.

Requirements live in `docs/requirements/<part>.md`.

| # | Part | Contents | Done when |
|---|---|---|---|
| P0 | Skeleton + CI + docs | workspace, stub crates (including `sls-admission`), binary `--version`, wheel, plugin skeleton (settings per this plan, CommonSettings, refusals, self-test incl. the scheduler part callable in the first cycle, binary lookup), CI (Rust; Python 3.11/3.14 ruff, mypy, pytest; manylinux_2_34 wheel via maturin-action plus smoke test), docs/plan.md (this plan), docs/requirements/ | CI green |
| P1 | Formats | sls-schema, JSON Schema, Python mirrors, fixtures, versions, `check` | round-trip in both languages |
| P2 | Worker | §1.3, §3.3, shared `admission` (crate sls-admission, implemented in P2). Tests: admission; time limit; watchdog with a memory hog and a forking hog; setsid/double-fork tracking; untagged orphans; classification with an injectable `memory.events`; pipeline exit 137; early USR1; term lead; SIGTERM-all + KillWait; lazy files; a high-output task (100 MB/s) with slow writes; torn manifest; kill -9 | tests + review |
| P3 | Fake Slurm | sbatch, squeue (exact-match `--name`, `--me`, `-o`, `--noheader`), sacct (`--name`, `-S`), scancel (incl. `--name`), state dir. Failure modes: an sbatch that fails although the job exists, and an sbatch that hangs (S2). Jobs run as local subprocesses, tracked by subreaper + `SLURM_JOB_ID` tag (R22). Emulates pending time, fatal reasons, USR1 at a random point in [−60 s, 0], SIGTERM-all + SIGKILL after KillWait, scancel, preemption, NODE_FAIL, injected sacct states, MinJobAge, sbatch failures | self-tests incl. "prefix --name returns nothing" |
| P4 | Prediction | §5, reference model, parity + statistical test, property tests, `import-history`, benchmark | tests + bench |
| P5 | Packing + `plan --serve` | §3.5, §4.1, §4.2, async fit, replay, static-packing simulation (D15) | tests + bench (pack 50k < 200 ms) + simulation report |
| P6 | Plugin core | §1.1, §3.2, §3.4, §4.3, and the write side of §2/§5.3 (S19): `active.jsonl` start/end, the run index with its flock, `.tasks.json`, history appends. e2e on real Snakemake 9.27.1 + fake Slurm + a fake conda prefix: shell rules; `shell.prefix`; `shell_exec`; `run:` fallback; `directory()`; `touch()`; failures; limit hit + retry; `--retries` with a `{resources}`-rendering rule; `size_mb` param; `<TBD>` tmpdir; walltime interruption; conflict blocking; `--keep-going`; Ctrl-C; Ctrl-C during submit (R2); graceful SIGTERM (D22); `-R`; sbatch backoff; fatal pending reason; co-process crash + replay; cycle-error budget | e2e green |
| P7 | Restart + history | §2 recovery (flock claims, heartbeat fallback), history reading, compaction. Additional e2e: the claimant is killed during recovery (S1); a cancelled run is recovered (S10); an sbatch that failed but created the job (S2). e2e: SIGKILL of the main process with workers finished, running (an orphan finishes later and is not rerun, R4) and unsubmitted; restart on the "same" and a simulated foreign host; two concurrent runs; two simultaneous recoveries | e2e green |
| P8 | Docs, benchmarks, pilot plan | user guide + TSE profile; hot-path benchmarks; review of all requirement files against #1/#3/#4/#5; real-cluster test plan issue (cgroup-delegation probe, main-process throughput, D14) | review OK |

**Parallel work:** P2, P3 and P4 are developed in parallel after P1, then stacked P2 → P3 → P4. On each rebase, `Cargo.lock` is regenerated and the shared files (workspace `Cargo.toml`, `main.rs`, CI) are merged by hand.

## 7. Engineering practices
- **Tests first.** CI from P0; every PR is green before review. `clippy -D warnings`, `ruff`, `mypy --strict`.
- **Requirements files** per part, each requirement with its test. P8 reviews them all.
- **Benchmarks** of the hot paths: fit, predict, pack, conflict check, manifest parsing.
- **Tests never touch the network or the cluster.** e2e tests run on the fake Slurm.
- **Each PR description** lists its requirements and its review rounds.

## 8. Changes P0 needs (from round 3, S8)
- **Settings to rename or replace:**
  - `max_consecutive_cycle_errors` → `max_cycle_error_time` (30 min; held jobs become errors, workers are kept);
  - `sbatch_max_failures` → `sbatch_failure_budget` (15 min) with backoff 30 s … 5 min;
  - `max_plan_crashes` → restart with `--no-history` after 3 crashes in 10 min;
  - `walltime_extra` → 360 s (grace + 60).
- **Settings to remove:**
  - `long_run_threshold` (it is derived from the fill target);
  - `worker_cores_step` and `worker_mem_step_gb` (the shape + max rule replaces them);
  - `history_max_records`;
  - `keep_empty_task_files`.
- **Help text to fix:** `max_worker_mem_gb` must not say that jobs are refused for their declared memory.
- **New settings:**
  - `per_task_tmpdir`, `recover_foreign_runs`, `fatal_pending_reasons`;
  - `term_lead`, `cold_start_runtime`;
  - `max_tasks_per_worker` (Q10), `io_buffer_bytes`, `fsync_interval`;
  - `slurm_cmd_timeout`, `worker_overhead_base`.
- **New refusals:** `--immediate-submit`, and `shared_fs_usage` without input-output or persistence.
- **Self-test:**
  - add `is_group`, `container_img`, `env_modules`, `format_wildcards`, `is_wrapper`;
  - add the `shell` class attributes (`_process_prefix`, `_process_suffix`, `get_executable`, `conda_block_conflicting_envvars`);
  - add the scheduler's `_user_kill` and `_executor_error`;
  - the scheduler check must be callable in the first status cycle.
- **CI:**
  - Python 3.11 and 3.14;
  - a manylinux_2_34 wheel via maturin-action.
- **Crates:** add the stub crate `sls-admission`.
- **Docs:**
  - `docs/plan.md` becomes this plan;
  - `docs/requirements.md` is split into `docs/requirements/<part>.md`.
