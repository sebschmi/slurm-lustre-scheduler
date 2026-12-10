# Implementation plan: slurm-lustre-scheduler

Status: **v12** = v9 + Sebastian's answers to Q1–Q10, A1 and I1–I3 (Q9: the worker does not retry tasks itself; retries stay in `plan`, revisit after the pilot) (#3, 2026-12-01). Q9 revisited after pilot S7 (Sebastian, 2026-12-10: "Retries because of hitting resource limits can be handled in the worker."): a worker retries a time or memory limit hit itself when the doubled limit fits it (§3.3 step 7a). v9 = accepted v8 (#10) + amendments: #14 F1 (sacct alone never means ended), #12 H1 (memory limits in whole MiB), #13 K1 (PSS for multi-process tasks), #15 (young-version hold-out, convergence on fitted values). This plan implements the design in #1 ([design.md](design.md)). It includes the resolutions of design review round 1 (#3) and of plan reviews round 1 (#4), round 2 (#5), round 3 (#6), round 4 (#7), round 5 (#8), round 6 (#9) and round 7 (#10).

The plan does not change any agreed decision:
- Where the design is silent, the plan makes a choice, marked **[plan choice]**.
- Where a design question to Sebastian is pending (all answered by 2026-12-01), the plan uses the recommended option as a provisional default, implemented as a setting, marked **[Qn provisional]**. Parts whose behaviour depends on an open question are implemented and reviewed, but their PR says which defaults are provisional. Sebastian's answer may change a default, not the structure.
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
- **Liveness and claims via `flock`** (S1, S11, T2, T5). turso mounts every Lustre filesystem with `flock`, so locks are coherent across nodes. Python fds are non-inheritable and `Popen` uses `close_fds=True`, so child processes never inherit a lock.
  - **Mode.** At start-up the plugin decides its liveness mode.
    - `flock` mode: `flock` works on the state dir, and `/proc/mounts` shows the filesystem without `localflock` (Lustre) or `local_lock=flock|all` (NFS).
    - `heartbeat` mode: anything else. A heartbeat-mode run still tries to hold the flock.
    - The mode is recorded in the run's index header.
  - **Start-up order** (T5):
    1. create `runs/<run-id>.jsonl` with `O_CREAT|O_EXCL`;
    2. take `flock(LOCK_EX)` on it and keep it for the whole life of the run;
    3. write and fsync the header;
    4. only then append `start <run-id>` to `active.jsonl`.
  - **Heartbeat mode** adds:
    - an `alive` line every 5 min, written by a dedicated timer thread, never by the status cycle;
    - claims made with a claim file `runs/<dead-id>.recovering.<n>`, created with `O_EXCL`. It contains the claimant's run-id, and a claim is stale when its claimant fails the liveness test.
  - **Index writes.** They use `os.write` on the locked fd. A failed index write (EIO, for example after a Lustre eviction drops the lock) is fatal for submission: the plugin stops submitting and reports its held jobs as errors (T12).

**Start-up (first status cycle, before the first inbox drain; R23).**
1. Run the self-test of the internal attributes (D21). The scheduler does not exist yet when the executor is created, so this happens here. The checked attributes:
   - `Job`: `shellcmd`, `is_shell`, `is_run`, `is_script`, `is_notebook`, `is_wrapper`, `is_cwl`, `is_shadow`, `is_group`, `benchmark`, `conda_env`, `container_img`, `env_modules`, `format_wildcards`, IOFile flags;
   - `snakemake.shell.shell`: `_process_prefix`, `_process_suffix`, `get_executable`, `conda_block_conflicting_envvars`;
   - scheduler: `_errors`, `keepgoing`, `_user_kill`, `_executor_error`.
2. Recovery (§2): adopt or collect orphans.
3. Start `plan --serve`.

Only then is the inbox drained.

**`check_active_jobs(active)` — one cycle.**
- The body runs inside `try: … except Exception: log` and is followed by the yield. Nothing propagates out of `check_active_jobs` (R25, S12).
- The yield covers exactly the infos that were in flight *before* this cycle and are still in flight. Infos reported as submitted during this cycle are not yielded; Snakemake appends them itself.
- The plugin's registry is authoritative: it reports success or error for every job it accepted, whatever happens to Snakemake's `active` list.
- An `idle` event is cleared at the start of each cycle and set at its end.
1. **Drain the inbox.**
   - `refused` jobs (GPU resources, or threads > 128) → `report_job_error`.
   - Every other job enters the conflict map (§4.3) and the held set, and `plan` gets an `add`.
2. **Slurm poll**, at most every `slurm_poll_interval` (default 60 s). Run one `squeue --me --noheader -o '%i|%j|%T|%r'` and filter in the plugin on the name prefix `sls-<run-id>-` and on adopted workers' names (R1).
   - A submitted worker that is not listed has ended.
   - A pending reason in `fatal_pending_reasons` (default `BadConstraints`, `PartitionConfig`, `QOSMax*PerJob*`; these can never resolve) is fatal [A1 answered 2026-12-01: fatal "for now"], but only after it was seen on at least 2 consecutive polls spanning at least `fatal_pending_min_s` (default 300 s), because Slurm may show such reasons only temporarily. Then the plugin tombstones the worker, `scancel`s it, and reports its jobs as errors once the worker has left squeue. It logs the cancellation at error level in the Snakemake log AND as a `cancelled` event in the run index: the exact pending reason as squeue reported it (and sacct's, if queried), the Slurm job id, the worker name, how long the job had been pending (first and last time the reason was seen), and the affected Snakemake jobs (rule + wildcards / job ids), so that a wrong cancel can be traced.
   - Any other pending reason only means the worker is waiting. That includes `ReqNodeNotAvail`, which appears for maintenance reservations and drained nodes (S5). A reason that persists for more than 1 h is logged once as a warning.
3. **Collect** each ended worker once (§3.4).
   - Run one batched `sacct --jobs=<ids> -X` for diagnostics.
   - An adopted orphan that has ended is collected (history only) and the jobs it blocked are unblocked; they run (R4).
4. **Holding decision:** `pack` (§3.5, §4).
5. **Submit** each planned worker:
   1. `mkdir` the worker dir and the output/log parent dirs, in the main process [Q1 answered 2026-12-01: option (i)];
   2. write `batch.json`;
   3. write `runs/<run-id>/<seq>.tasks.json` (output, log and input paths and the history identity per task; kept out of the index, R18);
   4. append `submitting <seq>` to the index and fsync;
   5. call `report_job_submission(SubmittedJobInfo(job, external_jobid=<worker name>))` per task;
   6. run `sbatch --parsable`;
   7. append `submitted <seq> <id>` and fsync;
   8. send `submitted` to `plan`.

   **If `sbatch` fails or times out** (S2, T1): a non-zero exit does not prove that no job was created, and slurmctld may still create it later.
   1. Run the **existence check** (below) for the worker.
      - **Found, not ended** (any squeue state that is not terminal, COMPLETING and SUSPENDED included): append `submitted <seq> <id>` and fsync, rename `batch.abandoned` back to `batch.json`, and send `submitted` to `plan`. The worker is treated as submitted.
      - **Found ended** (a terminal state COMPLETED, FAILED, CANCELLED, TIMEOUT, NODE_FAIL, PREEMPTED, OUT_OF_MEMORY, BOOT_FAIL or DEADLINE in `squeue -t all`; or — only when `squeue -t all` answered in the same check and does not list the job — a sacct hit or an existing manifest (W1, #14 F1: sacct reports the final state already while the job is still COMPLETING, so a sacct result alone never means ended): record the id if known and collect the worker normally (§3.4). If the job started after the rename and exited empty, collection sees no manifest lines and re-holds the tasks, which is correct.
      - **Not found:** no task can have run. Run `scancel --me --name=<worker name>` (best effort), append `abandoned <seq>`, and send `release` to `plan` with a `not_before` backoff (30 s … 5 min). The tasks get a new worker seq, and the old `SubmittedJobInfo`s are no longer yielded.
      - **Inconclusive:** the worker stays `submitting` (tombstoned), and the check is repeated next cycle. The tasks are never released or reported as errors on an inconclusive check.
   2. **Existence check** (V1). It is used here, on the sbatch-failure budget path, and in recovery (§2 step 4):
      1. **Tombstone:** rename `batch.json` to `batch.abandoned` and fsync the directory. The rename is idempotent: ENOENT with `batch.abandoned` present counts as done. The worker refuses to run when `batch.json` is missing, so any job that ever runs these tasks read `batch.json` before this rename. Such a job therefore exists in Slurm's records from now on.
      2. `squeue --me -t all --noheader -o '%i|%j|%T'`, filtered on the exact name. It covers pending, running and recently ended jobs (within MinJobAge).
      3. `sacct --name=<name> -S <start time from the header of the worker's own run> -X -n -o JobID,State` (W2). It covers jobs that ended longer ago.
      4. Whether `<worker dir>/manifest.jsonl` exists. Reading it is go-dark-safe, since the job is in no running state.

      A positive answer from any source means **found** (it exists), even if another call failed; but **found ended** additionally needs an answering squeue (above), otherwise the worker counts as found, not ended, and the remaining calls can then be skipped (W6). If all three answered and none shows the job, it is **not found**. Otherwise (squeue or sacct failed or timed out, nothing found), it is **inconclusive**. This deliberately stays conservative during a slurmdbd outage (W3).

   **Batching** (W8): after the first `sbatch` failure in a cycle, no more workers are submitted in that cycle. The existence checks of all failed workers are batched into one `squeue -t all` and one `sacct --name=a,b,…`.

   **The worker state rule** (W1) applies everywhere, also to the Slurm poll and to recovery:
   - **ended:** a terminal state, or the job is absent from the default squeue listing;
   - **not ended:** every other listed state, CG and SUSPENDED included. Such a worker is never collected and never re-held.
   3. **Abandoned names** stay in a set. A later poll that lists one of them `scancel`s it at once.
   4. **Lifecycle:** abandoned workers do not count as uncollected for writing `end <run-id>`. Recovery skips them like `collected` ones, after a defensive `scancel --me --name`. Their dirs and `.tasks.json` files are deleted when `end` is written (U5).

   After `sbatch_failure_budget` (default 15 min) of consecutive failures, the jobs are reported as errors, but only for workers whose existence check said **not found**. Found or inconclusive workers are handled as above.

   The stop flag (cancel) is checked before every `sbatch` (S12). If an `sbatch` returns a job id while the stop flag is set, the cycle `scancel`s that id itself (T8).
- **Cycle errors** (D11): logged, then retried with backoff. After `max_cycle_error_time` (default 30 min) of continuous failure, the held jobs are reported as errors. Submitted workers are kept.
- **Stopping submission** (D22): when the scheduler is in its error state without keep-going, or `_user_kill` is set, the plugin stops submitting and reports its held jobs as errors.
- **`cancel_jobs` / `cancel()`** (R2, U4). `RemoteExecutor.cancel()` calls `cancel_jobs` before `shutdown()`. So:
  - `cancel_jobs` sets a stop flag and waits for an acknowledgement from the status thread, for up to 4 × `slurm_cmd_timeout` + 30 s. This bound does not cover a long cancel pass; `shutdown()` joins the status thread anyway (V5).
  - The status thread does the cancel work itself, so state keeps a single owner. When it sees the stop flag, it stops submitting, then:
    1. tombstones the workers in state `submitting` that have no id;
    2. `scancel`s this run's uncollected workers by id, the tombstoned ones by `--me --name`, and the adopted orphans;
    3. appends `cancelled`;
    4. acknowledges.

    A cycle that starts with the stop flag already set does only this.
  - If the acknowledgement times out, `cancel_jobs` runs a best-effort `scancel` of the ids in a snapshot and catches all exceptions, so that `shutdown()` still runs.
- **`shutdown()`:**
  1. `super().shutdown()`, which joins the status thread;
  2. the conflict summary, including possible conflicts with local jobs (§4.3);
  3. `shutdown` to `plan`;
  4. an `ended` line in the index;
  5. release the index flock.

  **Run lifecycle** (S10). `end <run-id>` is appended to `active.jsonl` only when no uncollected or adopted worker remains. This happens after a normal finish. After a cancel (Ctrl-C), the run first waits up to `cancel_wait` (60 s) for its cancelled workers to leave the queue and collects them without reporting to Snakemake (pilot S4, #28); if none is left, it ends. A worker still listed after the wait stays uncollected (one with a task that finished `ok` but was not reported yet is collected like the others: history only, Snakemake reruns its job), and so does every worker of a run that adopted workers. After an executor error, or a cancel that leaves workers, a later run recovers and collects them.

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
  #SBATCH --constraint=<the jobs' resource constraint; left out without one>
  #SBATCH --no-requeue
  #SBATCH --signal=B:USR1@<grace>             (grace default 300 s)
  #SBATCH --output=<dir>/slurm-%j.out
  #SBATCH --job-name=sls-<run-id>-<seq>      (run-id = UTC timestamp + 64 random bits in hex, globally unique, W4)
  exec <abs binary> run <dir>
  ```
  With `exec`, the worker is the batch shell and receives `B:USR1`.
- No `srun`, and no `/tmp` or `/dev/shm`.
- The profile settings `slurm_extra`, `slurm-requeue`, `clusters` and `slurm_partition` are ignored, with one warning. The resource `constraint` is used: jobs with different constraints are never packed together, and each worker gets its jobs' `--constraint` (2026-12-09; it replaced the setting `constraint`, default `ukko&c`).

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
- **`workers/<run-id>/<seq>/`**: `batch.json`, `manifest.jsonl`, `slurm-<id>.out`, `output.out` and `output.err` (one append-only stdout and one stderr stream per worker, shared by all its tasks), `tasks/<task_id>.out|.err` only for failed tasks (or for all tasks with `task_output_files = all`), and `tmp/` [Q8 answered 2026-12-01: option (ii)]. `tmp/` is the worker's TMPDIR [I3 answered 2026-12-01: one per worker]. While the worker runs, only processes on the worker's node write into it (one Lustre client, so its directory lock never moves between nodes). The main process creates the worker dir before `sbatch`, but never creates, reads or deletes anything in `tmp/` while the worker is in squeue; it removes `tmp/` only after collection (retention). Jobs that need their stdout/stderr redirect them into explicit output files in their shell command; the streams are for debugging. No file is ever deleted because it is empty.
  - `tmp/` is one TMPDIR per worker [I3]; the setting `per_task_tmpdir` switches to one per task. The worker empties `tmp/` at exit.
- **`history/<rule>/<run-id>.jsonl`** and **`history/<rule>/compacted.json`**. The latter is a pointer file naming the current compacted file(s).

**Recovery at start-up.** It never lists a directory; all names come from `active.jsonl` and the run indexes.
1. Read `active.jsonl`. Every run with a `start` and no `end` is a candidate.
2. **Is the candidate dead, and can we claim it?** The plugin skips its own run-id. It opens the candidate's index **without** `O_CREAT` and skips the candidate on ENOENT. It then judges the candidate by the liveness mode in the candidate's header (T2):
   - **`flock` mode:** try `flock(LOCK_EX|LOCK_NB)` (S1).
     - Lock acquired: the run is dead, and we hold the claim for the whole recovery. If we die, the lock is released, so the claim never goes stale.
     - Lock busy: the run is alive, or another run is recovering it. Skip it, even if its index has an `ended` line.
     - A recoverer that is itself in heartbeat mode does not recover a flock-mode run, unless a same-host pid + start-time check proves it dead.
   - **`heartbeat` mode:**
     - The run is dead when, on the same host, its pid is gone or has a different start time; or, on a foreign host, it has been silent for more than 15 min.
     - The claim is always **both** a `.recovering.<n>` file (§1.1) **and** the flock, whatever the recoverer's own mode (U3). A busy flock or a live claim file means skip.
   - **Mounts without coherent `flock`:** `localflock` (Lustre) and NFS `local_lock=flock|all` count as "no flock".
   - The setting `recover_foreign_runs = auto|never|always` overrides this.
3. **Workers to recover:** all workers of the dead run, including the ones it had adopted. Its `adopted` lines point to the original run's `.tasks.json`. Workers are deduplicated by (run, seq). A worker whose index shows `collected` is skipped, and ENOENT on such a worker's files means it was already collected (T6).
4. **Each uncollected worker:**
   Cases are checked in this order (V2):
   1. **`collected`:** skip.
   2. **`abandoned`:** skip, after a defensive `scancel --me --name` (U5).
   3. **No id:** run the existence check (§1.1).
      - Found running or pending → rename back and adopt.
      - Found ended → collect.
      - Not found → `scancel --me --name`, and treat it as never submitted (S14).
      - Inconclusive (squeue or sacct failed) → treat it as adopted: its tasks block overlapping jobs, and the check is repeated later. Never conclude "never submitted" from an inconclusive check (T13).
   4. **Has an id:**
      - Listed by `squeue` in a pending or running state → **adopt** it: append `adopted <run>/<seq>` to our own index and fsync. Its tasks' paths (from `.tasks.json`) enter the conflict map as an earlier job, so overlapping new jobs block.
      - Listed in a terminal state, or not listed → collect it. Any other state (CG and SUSPENDED included) → adopt it (W1).
      - squeue failed → inconclusive: adopted, re-checked later.
5. **No result reuse** (R4; Sebastian, 2026-12-07: "we shouldn't do our own rerun avoidance. That's snakemake's job."). The plugin never reports a job as successful without running it. Collected orphans (now, or later from an adopted worker) only give history records (step 7). Snakemake decides what to rerun: with `--rerun-incomplete` (step 8) it schedules the jobs the dead run had started again, and they run once every adopted orphan whose paths overlap theirs has left the queue (no two writers). An earlier design reported a job successful without running when an `ok` orphan task had the same outputs and command; that bypassed Snakemake's rerun triggers (params not in the command, conda environment, code) and was removed.
6. **Write order** (T6):
   1. `adopted` lines in our own index (fsync);
   2. `ended recovered_by=<run-id>` in the dead run's index (we hold its claim, so we are its only writer);
   3. `end <dead-id>` in `active.jsonl`.
7. **History:** observations from orphans collected during recovery are queued and sent to `plan` once it has started (T10). The escalation state of orphan tasks that did not succeed is not recovered; their jobs start from fresh predictions.
8. **`--rerun-incomplete` is required** [I2 answered 2026-12-01: avoid it only if cheap; it is not, see #4]. Snakemake checks its incomplete markers in `dag.init()` before any executor exists, and its `incomplete_external_jobid` API is unused, so the plugin cannot act first without editing Snakemake's internal marker files during CLI parsing. The docs and the TSE profile set `rerun-incomplete: true`; at start-up the plugin logs a warning when `dag_settings.force_incomplete` is false, explaining that a restart after a crash needs it.

**Retention.**
- After collection, and only once the `collected` line is fsynced (T6), the main process unlinks the known files (batch, manifest, slurm out, the two output streams, and the per-task files recorded in the manifest), then rmdirs the known dirs, unless a task failed. If an rmdir fails (for example `tmp/` is not empty because the worker was killed during clean-up), the dir is left in place. Such dirs are counted, and their number is reported at shutdown (S22).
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
- cores, mem_bytes, `admission_cores`, `admission_mem_bytes` (T4), walltime_s (rounded to whole minutes, as submitted), grace_s, `term_lead_s` (default 45);
- plugin_version;
- watchdog_interval_s;
- `memory_events_path` (override for tests);
- `fsync_interval_s`;
- `io_buffer_bytes`;
- `task_output_files` = `failed` (default) | `all` (Q8);
- `retry {time_cap_s, mem_cap_bytes}`, optional: in-worker retries are on (§3.3 step 7a), with the task caps of the workers' constraint.

**`tasks[]`:**
- `task_id`, `rule`, `kind`, `workdir`;
- `executable`, `argv0`, `args` or `script_file`;
- `env_set`, `env_unset`;
- `outputs[] {path, is_directory}`, `logs[]`;
- `threads`, `mem_limit_bytes`, `admission_mem_bytes` (Q5, R21), `time_limit_s`;
- `planned_time_s`;
- `order` (the admission order, computed by `plan`, R15);
- `retry {declared_time_s, declared_mem_bytes, time_retries_left?, mem_retries_left?}`, optional: what an in-worker retry needs of the escalation state (§5.4); absent for a rule that renders `{resources}`/`{attempt}` (its hits go to Snakemake) and with `disable_worker_retries`.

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
- Each fallback job runs in its own worker by default [Q6 answered 2026-12-01]. The setting `fallback_tasks_per_worker` (default 1 = off) lets one worker run several fallback tasks one after another. For TSE, `compare_ts` should become a local rule or a `shell:` rule (a TSE change for Sebastian).
- One info message per rule.

**Rules that render `{resources.*}` or `{attempt}` into the command** (D8):
- one warning;
- limit hits are reported to Snakemake;
- the escalated limits are kept per (rule, outputs);
- a warning if `--retries` is 0.

### 3.3 Worker, per task
1. **Admission.** One shared Rust function, in a small crate `sls-admission` that depends only on `sls-schema` (S19), is used by both the worker and the packing simulation (R15). The worker uses the explicit `admission_cores` and `admission_mem_bytes` from `batch.json`. These are the simulated peak usage, which is exact for first-fit (T4, U2). The worker never recomputes them from `--mem`. A worker without `batch.json` (tombstoned, T1) exits 0 without running anything. It goes through the tasks in `order` and starts each one that fits (skip-ahead, first fit):
   - free cores ≥ threads;
   - free memory ≥ `admission_mem_bytes`;
   - remaining walltime − grace − 60 s ≥ `planned_time_s` (D3, R6).

   A task that can never be started is recorded as `not_started`.
2. **Prepare.**
   - `cd workdir`.
   - Delete the old outputs (`rm -rf` for directory outputs) and logs.
   - Parent dirs exist already: the plugin created them [Q1 answered]. The worker only deletes old outputs inside them and never creates directories outside its own worker dir.
   - The time this takes is measured as the task's **overhead**, separately from the task's wall time (R19).
3. **Spawn.**
   - The worker is a `PR_SET_CHILD_SUBREAPER`.
   - Each task runs in its own process group, with the env tag `SLS_TASK_ID` and `oom_score_adj=+500`.
   - stdin is `/dev/null`.
   - stdout and stderr are pipes created with blocking `pipe2`. Only the **read end** is set to `O_NONBLOCK`; the task's write end stays blocking, so backpressure blocks the task instead of making its writes fail with EAGAIN (S7). A test checks the child's stdout flags.
   - One I/O thread (epoll) reads into bounded per-task buffers (`io_buffer_bytes`, default 1 MiB). A separate writer thread does the file writes. A slow Lustre write never blocks the reader unless a buffer is full (R17).
   - **Output streams** (Q8 (ii)): the writer appends each task's stdout data to the worker's `output.out` and its stderr data to `output.err`, in chunks of up to `io_buffer_bytes`, and records every written chunk as an extent `[offset, length]` of that task. The manifest's `finished`/`interrupted` line lists the task's `stdout_extents` and `stderr_extents` (adjacent extents merged). For a failed task (any outcome other than `ok`), and for every task with `task_output_files = all`, the worker afterwards copies the task's extents into `tasks/<task_id>.out|.err` (created even if empty).
4. **Process tracking.** One `/proc` scan per watchdog tick (0.5 s) updates the pid→task map:
   - by ppid;
   - a pid reparented to the worker is identified by `SLS_TASK_ID` from `/proc/<pid>/environ`;
   - keyed by (pid, starttime).

   An untagged reparented process (environment cleared or unreadable) belongs to no task. It is counted as worker-level memory, which reduces the free memory for admission, logged once, and killed at worker exit.
5. **Memory:** per task, the sum of `RssAnon + RssShmem + VmSwap` from `/proc/<pid>/status` as a cheap first check (an upper bound of PSS); only when that sum exceeds the task's limit, before any kill, the proportional `Pss_Anon + Pss_Shmem + SwapPss` from `/proc/<pid>/smaps_rollup` is used instead, read off the main thread, so copy-on-write pages after fork() are not counted once per process (#13 K1, Q3). The peak is sampled from PSS only occasionally. Above `mem_limit_bytes`, SIGKILL all pids of the task.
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
7a. **In-worker retry** (Q9 revisited, 2026-12-10; pilot S7 sent more than 400 retry rounds through the main process). After a `time_limit` or `mem_limit` `finished` line, the worker runs the task again itself when all of this holds; otherwise the run goes back to the plugin as before (§3.4):
   - the batch has `retry` (worker and task), and the worker is still admitting (no USR1, term lead or SIGTERM);
   - the new limit follows §5.4 exactly (the same function as the plugin's, cross-checked by a test): only the hit limit, 2 × max(limit, wall time or peak, 1), clamped to the cap; a hit at the cap goes back (the plugin reports the error); a hit at or above the declared value with `*_retries_left` = 0 goes back (the plugin reports the error); hits below the declared value are never limited;
   - **it fits the worker:** the retry's `admission_mem_bytes` (the old one plus the growth of the limit, so equal to the limit by default, Q5) ≤ the worker's `admission_mem_bytes` (what `--mem` leaves after the worker overhead, which also holds the watchdog headroom), its threads ≤ `admission_cores`, and its planned time ≤ remaining walltime − grace − 60 s; after a time hit the planned time is the whole new limit.

   The worker writes `retried {attempt, limits}` and puts the task back to waiting with the new limits; it is then admitted like any other task, so it never overcommits the memory the tasks next to it were admitted with — it waits until enough of it is free (or ends `not_started` at the term lead, and the plugin re-holds it with those limits). Old outputs are deleted again (step 2). Each doubling at least doubles the limit, and the limit must fit the worker, so the retries in a worker are bounded by log2(admission memory / limit) and log2(time budget / limit).

   **Kernel OOM kills are not retried in the worker** [plan choice]: the cgroup ran out of memory although every task stayed within its limit at the last watchdog sample, so the worker's own accounting failed there, and the victim the kernel chose (the largest `oom_score`, all tasks have +500) is likely but not surely the task that grew. The run goes back to the plugin, which doubles its memory (§3.4) and re-plans it. They are rare (S7: 2 kernel OOM kills in about 28,000 runs).
8. **Manifest** (W7): the worker creates `manifest.jsonl` (with its format line, fsynced) before it spawns the first task. It never creates it when `batch.json` is missing. A P2 test checks both.
   - lines `started`, `finished` (with wall, cpu, peak, overhead), `not_started`, `interrupted`, `retried` (step 7a), `worker_done`;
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
| `ok` | `report_job_success`; history observation (an adopted worker's task: history only, nothing is reported). |
| `time_limit`, `mem_limit` | Censored observation; re-hold with only that limit ×2 (§5.4). |
| `oom_killed` | A memory hit: re-hold with the memory limit ×2 (§5.4; pilot S7, 2026-12-10: before, memory was escalated only after 2 kernel kills). Censored observation only if peak ≥ the task's own limit. |
| `interrupted`, `not_started`, missing | Re-hold unchanged. A censored time observation if it was interrupted (D3). After 2 interruptions the task gets its own worker sized to its kill limit; after `max_interruptions` (default 3), error. |
| `error*` | `report_job_error(job_info, aux_logs=[the task's per-task files])`. |
| torn or unparseable manifest | Tasks without a valid end line count as interrupted. |

**In-worker retries** (§3.3 step 7a): each attempt the worker retried itself (its `finished` line followed by `retried`) is decided like a `time_limit`/`mem_limit` re-hold (the escalation state and its counters follow, so `max_limit_retries` counts these hits too), gets its own history record with that attempt's limits and `worker_attempt`, and one info line; then the task's last attempt is decided as above, with the limits of its `retried` line. A last line `retried` counts as `not_started {stopping}`. Snakemake sees one result per job. Orphan recovery records every attempt the same way.

### 3.5 `plan` protocol (JSON lines, request ids, incremental)
| Request | Contents | Reply |
|---|---|---|
| `hello` | settings (hold time, target, slack, shapes, caps, quantiles, calibration) | versions |
| `add` | tasks with features, threads, flags, `not_before`, packable-since, escalated limits (if any) | ack with the predictions |
| `update` | task id, flags, `not_before`, escalated limits | ack |
| `remove` | task ids | |
| `observe` | records | returns at once; refit runs asynchronously |
| `pack` | `now`, running workers summary, `inbox_quiet` (rule 3, R14) | `{workers[] {cores, mem, admission_cores, admission_mem_bytes, walltime, reason, tasks[] {id, time_limit_s, mem_limit_bytes, admission_mem_bytes, planned_time_s, order}}, changed_predictions[], model_token}` |
| `submitted` | ids | marks them done |
| `release` | ids, `not_before` | puts them back to held (for an unknown id, the plugin sends `add` instead) |
| `predict` | features (+ escalated limits) | limits, mean, median, sd |
| `shutdown` | | |

- Tasks returned by `pack` become `submitting` in the co-process. `submitted` marks them done; `release` puts them back.
- The `model_token` is an opaque string, compared only for inequality.
- **Escalated limits:** each limit is the max of the escalated value and the current prediction (S9).
- **Replay after a co-process restart:** `hello`; then `add` for all held tasks and all `submitting` tasks with their flags, times and escalations (`add` has a `state: held|submitting` field, T11); then the calibration state.

### 3.6 History record
| Field group | Fields |
|---|---|
| Identity | format/version, timestamp, run_id, worker, task_id, rule, version hash + first-seen timestamp, factor group, params, input key, attempt |
| Outcome | `ok|time_limit|mem_limit|oom_killed|interrupted|error` |
| Measurements | wall_s, overhead_s, peak_rss_bytes, time_limit_s, mem_limit_bytes, Slurm id, host |

Records are deduplicated on read by (run_id, worker, task_id, worker_attempt); `worker_attempt` (absent: 1) numbers the attempts of a task within one worker (in-worker retries, §3.3 step 7a).

## 4. Holding, conflicts, packing
### 4.1 Holding rules
**Packable** = not blocked by a conflict, not waiting for calibration, `not_before` has passed. The **packable age** counts from the moment a job became packable.

| # | Rule | When it fires |
|---|---|---|
| 1 | Full worker | the packable work fills a worker to the target (§4.2), or reaches `max_tasks_per_worker` (S21) |
| 2 | Hold time | the oldest packable age ≥ `hold_time` (30 s) |
| 3 | Nothing more can arrive (D12) | no worker of ours is queued or running, and `inbox_quiet` |
| 4 | Long run | planned × slack + 360 s > `target_worker_time` → its own worker; it bypasses calibration |
| 5 | Calibration [Q3 answered 2026-12-01: adopted] | see below |

**Rule 5 in detail.** Setting `calibration_runs`, default 20; 0 disables the rule.
- When a (rule, factor group) of the current version has fewer than `calibration_runs` observations, the plugin draws one sample of `calibration_runs` packable jobs of the group, once per run, after its first `hold_time`.
- The sample goes into short one-wave workers (Q3 answer): each at most the normal worker shape (`worker_cores`, `worker_mem_gib`; a single larger task gets a worker that holds it, within the caps), so a sample that does not fit one is split into more workers [Sebastian, 2026-12-08: not a whole node; pilot S6 asked for 501,503 MiB].
- The rest of the group waits until the sample is collected (censored, failed or interrupted results count as collected) or until `calibration_max_wait` (20 min) has passed.
- Exception [Sebastian, 2026-12-08]: a sample run whose worker ended abnormally (Slurm FAILED, CANCELLED not by the plugin, NODE_FAIL, BOOT_FAIL, DEADLINE, PREEMPTED, or no manifest) and that did not run to an end (no result, not started, interrupted) is not collected: its re-held task takes its place in the sample (`collected` with `resampled`) and goes out as a sample task again, and the group keeps waiting for it (also when the history already shows enough runs, since the crashed attempt is in it as a censored run). A run that finished before its worker crashed counts as usual. `calibration_max_wait` still bounds the wait. (Pilot S6b: worker -7 ended FAILED 0:7 and the calibration completed with half of its sample.)
- A collected sample completes the calibration only once it is in the predictions: while a refit of the rule that takes in the sample runs is due (a version in the fit takes new runs in only through a refit, not through `observe`), the rest keeps waiting (pilot S6: the rest of tsalign was packed with a model fitted on 9 of the 20 sample runs, all with `no_ts=yes`, and got the 256 MiB / 60 s floors). `calibration_max_wait` still bounds the wait.
- When calibration completes, the plugin logs one info message.

**What is packed** [I1 confirmed 2026-12-01]: rules 1–3 pack all packable jobs; rule 4 submits the long run only; rule 5 submits the sample only. Rule 1 is judged per pool (shell tasks and fallback tasks separately) [plan choice, #16].

**Logging:**
- one info message per worker (Slurm id, runs, cores, memory, time limit, triggering rule);
- one per hold episode;
- one per calibration;
- otherwise only the messages the design lists.

### 4.2 Packing (sls-pack)
- **Planned time** (packing and walltime): the predicted mean exp(mu + sd²/2) [Q4 answered 2026-12-01; default `plan_time_statistic = mean`] plus the rule's mean overhead (§5.1).
- **Admission memory:** the kill limit (the 0.8 memory quantile); `--mem` is sized to the kill limits of the tasks planned to run at the same time [Q5 answered 2026-12-01: option (i)].
- **Fill.**
  - Tasks are taken in median core-seconds, largest first (the median is used only for ordering, Q4); sizes and walltimes use the mean.
  - The worker's admission is simulated with the shared `admission` function (R5, S3). Its capacity:
    - cores = max(the shape's cores, the largest threads in the worker);
    - memory = C, as defined under memory accounting below (W5).
  - A task is added while makespan × `slack` (1.3) + 360 s ≤ `target_worker_time` (1 h).
  - Every task that is not a long run fits into an empty worker.
  - **Cost** (S20): the simulation is not re-run after each added task. While the core-seconds lower bound of the makespan is below 90 % of the target, tasks are added without simulating. After that, the plugin bisects on the number of tasks. Each worker therefore needs O(n log n) simulations at most.
- **Worker size.**
  - Cores: max(largest threads, the simulated peak of concurrent cores) for every worker; cores that admission can never use are not requested (#16 P5-3).
  - **Memory accounting** (S15, T4):
    - `worker_overhead` = 512 MiB + min(tasks, cores) × 2 × `io_buffer_bytes` + 3 % of the admission memory, at most `max_worker_overhead` (4 GiB + 3 % of 500 GiB = 19 GiB).
    - Every per-task kill limit `mem_limit_bytes` and `admission_mem_bytes` is rounded **up** to whole MiB, then clamped to the cap (#12 H1).
    - The simulation's memory capacity C = min(max(shape memory, the largest per-task `admission_mem_bytes` after rounding), floor_MiB(500 GiB − `max_worker_overhead`)) (V3). It uses the worst-case overhead, which avoids a circular definition (U2).
    - The worker-level `admission_mem_bytes` = the simulated peak P ≤ C, a whole number of MiB. P is exact for first-fit. `admission_cores` likewise. Both are returned by `pack` (U7) and written into `batch.json`.
    - The actual `worker_overhead` is computed from P and the task count, and is used only for `--mem`.
    - `--mem` = P + `worker_overhead`, emitted in MiB (Slurm's G is GiB), at most 500 GiB (U9).
- **`max_tasks_per_worker`** default 2000 [Q10 answered 2026-12-01] (R18).
- **Walltime.**
  - Normal workers: makespan × slack + 360 s, rounded up to whole minutes.
  - Long runs: kill limit + grace + 60 s, capped at `max_walltime` (11 h 30 min) [Q7 answered 2026-12-01: option (i)]; a run that hits the cap is reported as an error with a clear message.
- **Caps.**
  - Initial limits are clamped to 500 GiB minus `max_worker_overhead` (T4), and to the **task time cap** = `max_walltime` − grace − 60 s − `term_lead` (S4). A task at the cap therefore hits its own limit (`time_limit`) before the worker's walltime ends.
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
- **What conflicts:** write–write and read–write. A job never conflicts with itself. There is no per-rule opt-out [Q2 answered 2026-12-01: keep the rule strictly]. The docs state that layouts such as `logs/{rule}/{sample}.log` or a flat `results/{sample}.x` must not be used on Lustre: the conflict rule serializes them.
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
**Columns per rule.**
- The **parameter** columns are the wildcards in rule order, then the params (as strings), then threads. Levels are coded as dense `u32`.
- A parameter column whose level partition duplicates an earlier parameter column's, or the input key's, is dropped.
- The input key is **not** a parameter. It enters only through the `b`, `c` and `d` blocks, never through the main or pair blocks (T7).

**Blocks:**
- one block per parameter (main effects);
- one per parameter pair;
- `u` (param set), `b` (input), `c` (input × factor group), `d` (cell = input × param set), `v` (version × factor group).

**Model**, per target (log wall s, log peak RSS):

  y = mu + Σ blocks + ε

**Fitting on sufficient statistics, two levels** (R7, S6). TSE has about one run per (param set, input, version), so cells alone barely compress the data.
- **Level 1, cells** (param set, input, version), stored as (n, Σy, Σy²). Censored records are imputed at the **start** of each sweep, then aggregated.
- **Level 2, param sets.** The main, pair and `u` blocks depend only on the param set. The `c` and `d` blocks (and `v`, when the factor group is a function of the param set) depend on the cell, so collapsing loses nothing.
  - The per-param-set sums of the cell residuals are recomputed after steps 1–2 of each sweep.
  - Within step 3 they are kept current Gauss–Seidel style: a per-param-set fitted vector is updated after each block, at O(param sets) per block (T7).
  - The cost per sweep is O(cells + param sets × blocks).
- **Censored records** are stored per record (limit and current imputed value). Only they are revisited by the imputation.
- **σ²** is re-estimated at the end of each sweep.
- **Initialisation:** mu = mean y, all effects 0.
- **One sweep:**
  1. impute;
  2. mu = mean residual;
  3. the param-set blocks in a fixed order (mains in column order, then pairs in lexicographic order, then `u`), each effect_l = Σ(partial resid)_l / (n_l + σ²/τ²_block);
  4. `b`, `c`, `d`, `v` (cell level).
  5. Recentring (#15 O4): each block's mean effect over its seen levels is moved into mu. This changes no fitted value and no τ², and it has the same fixed point; it only speeds up convergence.
- **E-step second moment** (#15 O3): imputed censored values add var·Var[Z | Z > a] to the second moment, so they enter σ² (correct EM). In the pooled within-cell variance a cell of n runs adds (n − 1)/n of its runs' conditional variances (the expected sum of squares around the cell mean); adding all of it let a censored run alone in its cell add variance without a degree of freedom, and σ² fed back into itself through the E-step until it overflowed (pilot S7: one run per input and param set, df 188, 200+ censored runs).
- **Diverged fits** (pilot S7): a target fit is plausible only within the physically plausible range of its target (Sebastian, 2026-12-10: "allows for a one year long job, and for an Exibyte of ram"): a typical time from 1 µs to one year (365.25 days), a typical memory from 1 byte to 1 EiB (2^60 bytes); on the log scale [−13.82, 17.27] (width W = 31.08) and [0, 41.59] (W = 41.59). mu (the typical value: the effects are centred on it) must lie in that range; an effect is the difference between a level's typical value and mu, so it must lie within ±W; and a variance (σ², τ²_v, a block's τ²) of log values that differ by at most W must lie in [0, W²]. A fit outside these bounds (or not finite) has diverged. A warm start ignores such a target; a fit that ends like that is redone cold, and if that diverges too the target is predicted as a cold start (`empty`). `model.json` with such a target (not `empty`) is not restored, and a model prediction whose median is outside the range (or whose sd or mean is not finite) falls back to the cold start. Each of these events is a warning on `plan --serve`'s stderr, which the plugin logs as a Snakemake warning (`slurm-lustre: …`) naming the rule, the target and the offending values; an implausible prediction is warned about once per rule, target and model.
- **Missing values** (#15 O2): a kernel OOM kill below the run's own limit is a missing memory value. Counts are kept per target. A target with no observations at all falls back to the cold-start values.
- **τ²_block** = max(var(m_l) − mean_l(σ²/n_l), 1e-4), re-estimated each sweep (T3).
  - m_l is the raw (unshrunk) mean **partial** residual of level l, with the block's own current effect added back.
  - var is the unweighted variance over the levels with ddof = 1. A block with a single level uses τ² = 1e-2 (as models.py) (U8).
  - This is the unweighted method of moments of models.py:24.
- **Noise σ²** = max(0.05, the pooled within-cell variance when the cells provide ≥ 100 within-cell degrees of freedom, else the variance of the final residuals) (S17).
- **Convergence:** max |Δ| < 1e-8, or 200 sweeps.
- **Versions** are ordered by first-seen time. The `v` block is shrunk like the others; there is no reference level. Its prior is `tau2_v = max(mean squared consecutive difference of the version effects, 0.25)`, as in models.py:114.
- **Young versions** (#15): while the newest version of a factor group has fewer than 200 runs, its runs are held out of the fit and only calibrate it against the model fitted without them (censored calibration runs are imputed Tobit-style). Without this, the cell blocks absorb the version shift and coverage drops.
- **Convergence** is tested on the fitted values, tolerance 1e-6 (#15).
- **Calibration** of a new version and its heterogeneity term follow eval report §6 exactly. The residuals are those of the new version's records against the model without v.

**Prediction:**
- An unseen level adds 0 with variance τ².
- **A never-seen parameter value** [Sebastian, 2026-12-08] adds 0 with variance max(τ²_block, τ²_unseen), with τ²_unseen = 2.5 (log time) and 1.0 (log memory); this also holds for a column the fit dropped as constant or as a duplicate of a kept column (the model keeps their seen values; columns nested in the input are not watched). The values are the mean squared error of predicting one value of a parameter from its other values on matched runs (same other parameters, same input), pooled over the 24 varying (group, column) cases of the evaluation data, weighted by matched runs (2.4 and 0.9). New combinations of seen values (pairs, parameter sets) keep their block's τ². Seen values are unchanged.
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
- (2026-12-09: these three are the rule's string resources `sls_input_wildcards`, `sls_version_inputs`, `sls_version_factor_by`, no longer plugin settings; P13.)
- The TSE example profile is in the docs.

### 5.3 History store
- **Files:** `history/<rule>/<run-id>.jsonl`. The run-ids come from `active.jsonl`; the compacted files from `compacted.json`. No listing (R10).
- **Readers** tolerate ENOENT, ignore a torn last line, and deduplicate. They read the run files first and `compacted.json` last (S18).
- **Compaction** at start-up, only by the holder of `flock(LOCK_EX|LOCK_NB)` on `history/<rule>/.compacting`. In heartbeat mode, an `O_EXCL` claim file is used instead, with the same staleness test as run claims (T9).
  1. merge the files of ended runs;
  2. drop versions older than the latest 3;
  3. write, fsync, rename;
  4. update `compacted.json` by write + rename;
  5. unlink the merged run files.

  Old compacted files are deleted only at the next compaction, so that a reader holding the previous pointer still finds them.

### 5.4 Retry escalation
- Only the limit that failed is raised: 2 × max(old, peak). A kernel OOM kill is a memory hit. The limit never jumps to the declared resources (`mem_mb`, `runtime`): they are often far too high (Sebastian, 2026-12-10, pilot S7); doubling may go past them.
- Every re-held task keeps the limits of its last attempt as floors (pilot S4, #28): the measurements of a killed or interrupted run are lower bounds only, so a prediction fitted on them must not lower the other limit. A floor raises the limit, not the planned time.
- Each limit of the retry is the max of the escalated value, the floor and the current prediction at packing time; the log names these final limits when the retry is packed.
- The result is clamped to the cap (what the cluster gives a single job: the memory of the largest node satisfying the job's constraint minus the worker overhead, and the task time cap from `max_walltime`). A hit at the cap is an error.
- **Number of retries** (Sebastian, 2026-12-10): unlimited by default. Every retry at least doubles the limit (from at least 1 s or 1 B), so a run ends after at most log2(cap / first limit) + 1 hits per limit, at the latest with a hit at the cap. The optional `max_limit_retries` (default 0 = unlimited) counts only hits of a limit at or above the job's declared value (`runtime` / `mem_mb`, else `cold_start_runtime` / Snakemake's default memory), time and memory separately; hits below the declared value are never limited.
- Pilot S7 (job 4542, tsalign, peak 9.8 GB, declared `mem_mb` 400000): memory 256 → 727 → 1804 → 3632 → 7309 MiB, a time hit 60 → 122 s, then a kernel OOM kill at the worker's 8043 MiB. The kernel kill did not escalate (only the second would), and the second kernel kill (at about 8.8 GiB, raised by the prediction) was the 6th hit with `max_limit_retries` = 5 shared by time and memory: an error, which ended the run. Now the first kernel kill doubles memory to 16086 MiB.
- The state is kept per (rule, outputs) for the run.
- **In the worker** (Q9, §3.3 step 7a): a hit whose doubled limit fits the worker is retried there with the same rule; the batch carries the declared values and, with `max_limit_retries`, the counted hits left. The plugin replays those attempts into the escalation state at collection.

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
| P3 | Fake Slurm | sbatch, squeue (exact-match `--name`, `--me`, `-o`, `--noheader`), sacct (`--name`, `-S`), scancel (incl. `--name`), state dir. Failure modes: an sbatch that fails although the job exists, an sbatch that hangs, a job that appears only after the client gave up (S2, T1), `squeue -t all`; failing or hanging squeue/sacct. Jobs run as local subprocesses, tracked by subreaper + `SLURM_JOB_ID` tag (R22). Emulates pending time, fatal reasons, USR1 at a random point in [−60 s, 0], SIGTERM-all + SIGKILL after KillWait, scancel, preemption, NODE_FAIL, injected sacct states, MinJobAge, sbatch failures | self-tests incl. "prefix --name returns nothing" |
| P4 | Prediction | §5, reference model, parity + statistical test, property tests, `import-history`, benchmark | tests + bench |
| P5 | Packing + `plan --serve` | §3.5, §4.1, §4.2, async fit, replay, static-packing simulation (D15) | tests + bench (pack 50k < 200 ms) + simulation report |
| P6 | Plugin core | §1.1, §3.2, §3.4, §4.3, and the write side of §2/§5.3 (S19): `active.jsonl` start/end, the run index with its flock, `.tasks.json`, history appends. e2e on real Snakemake 9.27.1 + fake Slurm + a fake conda prefix: shell rules; `shell.prefix`; `shell_exec`; `run:` fallback; `directory()`; `touch()`; failures; limit hit + retry; `--retries` with a `{resources}`-rendering rule; `size_mb` param; `<TBD>` tmpdir; walltime interruption; conflict blocking; `--keep-going`; Ctrl-C; Ctrl-C during submit (R2); graceful SIGTERM (D22); `-R`; sbatch backoff; sbatch failure with a late-created job, including one that runs to completion before sbatch reports failure (U1, V1); fatal pending reason; co-process crash + replay; cycle-error budget | e2e green |
| P7 | Restart + history | §2 recovery (flock claims, heartbeat fallback), history reading, compaction. Additional e2e: a late job appearing during recovery of a crashed sbatch (U1); the claimant is killed during recovery (S1); a cancelled run is recovered (S10); an sbatch that failed but created the job (S2). e2e: SIGKILL of the main process with workers finished, running (an orphan finishes later: the new jobs wait for it, then run again, R4) and unsubmitted; restart on the "same" and a simulated foreign host; two concurrent runs; two simultaneous recoveries | e2e green |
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
