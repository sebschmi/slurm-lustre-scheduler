# The worker (`slurm-lustre-scheduler run <worker-dir>`)

The worker runs inside one Slurm job (plan §1.3, §3.3). It reads `batch.json` once, runs the tasks in parallel within the worker's admission cores and memory, enforces each task's time and memory limit and records the results in `manifest.jsonl` ([formats.md](formats.md)). Linux only. Requirements and their tests: [requirements/P2.md](requirements/P2.md).

## Start and end
- **No `batch.json`** (tombstoned, T1): log one line, exit 0, create nothing.
- **Invalid `batch.json`, or `manifest.jsonl` already exists:** exit 1 without running anything (a worker never runs a batch twice).
- Otherwise it creates `tmp/`, then `manifest.jsonl` with `O_EXCL` and writes and fsyncs its header (and fsyncs the directory) before the first task starts.
- At the end it kills what is left in its process subtree (untagged orphans), waits for the task output to be written, writes `worker_done`, fsyncs, empties `tmp/` and exits 0. The worker log goes to stderr (`slurm-<id>.out`). The manifest header carries the binary's version as `plugin_version`.

## Admission
`sls_admission::admit` (shared with the packing simulation, `sls_admission::simulate`): tasks in `order`, skip-ahead first fit, against `admission_cores` / `admission_mem_bytes` minus the running tasks' `threads` / `admission_mem_bytes` and minus the memory of untagged orphans, and against remaining walltime − `grace_s` − 60 s. A task that exceeds the capacity is `not_started {does_not_fit}`; one whose `planned_time_s` exceeds the remaining time is `not_started {walltime}` (time only shrinks). If nothing runs and the waiting tasks still do not fit (only possible through orphan memory, which is freed at exit only), they are `not_started {does_not_fit}`.

## Per task
1. **Prepare** (its duration is `overhead_s`): create the task's tmp dir (`tmp/`, or `tmp/<task_id>/` with `per_task_tmpdir`), delete the old outputs (`rm -rf` for `directory()` outputs; a non-empty directory where a file output is expected is an error) and logs. The worker never creates the parent directories: the plugin created them before `sbatch` (Q1); it creates nothing outside its own worker dir. Relative paths are relative to `workdir`. A failure here, or a failing `exec`, is `finished {error}` without exit code, with the message in `tasks/<task_id>.err`.
2. **Environment:** the worker's own, minus `env_unset`, plus `env_set` (literal), plus `env_prepend` (`NAME=<value>:<inherited value>`, or `NAME=<value>` if the inherited value is unset or empty), then `TMPDIR`, `TMP`, `TEMP`, `TEMPDIR` = the task's tmp dir and `SLS_TASK_ID` = the task id, which the worker always sets itself (they override `env_set`). `env_prepend` exists for a conda env's `PATH`: the plugin writes `{"PATH": "<env>/bin"}`, because the compute node's `PATH` is known only there. No `$VAR` expansion happens anywhere.
3. **Spawn:** `executable` with `argv[0] = argv0` and `args` (or the single argument `script_file`), in `workdir`, in its own process group, stdin `/dev/null`, stdout and stderr on blocking pipes, an empty signal mask, and `oom_score_adj` = the worker's + 500 (at most 1000).
4. **Output:** only the worker's read ends are `O_NONBLOCK`. One epoll reader thread reads into per-stream buffers of at most `io_buffer_bytes`; a stream whose buffer is full is not re-armed, so its pipe fills up and the task blocks (backpressure, nothing is lost). One writer thread writes `tasks/<task_id>.out|.err`, creating the file (and `tasks/`) on the first byte.
5. **Watchdog** (every `watchdog_interval_s`): one `/proc` scan of the worker's subtree. A direct child of the worker is a task's main process, a process seen before (keyed by pid and start time), or a reparented one, identified by `SLS_TASK_ID` in `/proc/<pid>/environ`; without a readable tag it is an **untagged orphan**: logged once, its memory reduces the free admission memory, it is killed at exit. Deeper processes belong to their parent's owner. Task memory = Σ `RssAnon + RssShmem + VmSwap`; above `mem_limit_bytes` every process of the task gets SIGKILL.
6. **Time limit:** at `time_limit_s` SIGTERM to every process of the task, SIGKILL `kill_delay_s` (10 s) later.
7. **End** (the main process is reaped with `wait4`): what is left of its process group is killed before the reap (so the group id cannot have been reused), the rest of its processes (other sessions, reparented) right after. Peak = max(sampled sum, `ru_maxrss` of the main process and of its reparented descendants the worker reaped); `cpu_s` from the same rusages.
8. **Outcome:** `ok` (exit 0); `mem_limit`; `time_limit`; `oom_killed` (exit 137 or SIGKILL, and the `oom_kill` counter in `memory.events` of the worker's cgroup v2 — or `memory_events_path` — rose during the task); `error_sigkill` (exit 137 or SIGKILL otherwise); `error`. A non-zero `finished` line other than `mem_limit`/`time_limit` that is followed within 2 s by a SIGTERM to the worker gets a second `finished` line with outcome `interrupted` (the last line wins).
9. **The `finished` line** carries `started_at` (Unix time of the spawn) and `stdout_bytes`/`stderr_bytes`, the bytes written to the task's files (absent: no file). So that these are final, the line is written once both output streams reached EOF and were written, at most 2 s after the task ended (a process that escaped the kill, such as an untagged orphan, can keep a pipe open; the counts are then those written so far, and the worker logs it). The task's cores and memory are free for admission at once. A SIGTERM writes waiting lines at once.

## Signals and deadlines
The main thread blocks SIGCHLD, SIGUSR1, SIGTERM and SIGINT before any other thread starts and reads them from a `signalfd`, which it `poll`s with a timeout up to the next deadline. The walltime ends at `SLURM_JOB_END_TIME`, else `SLURM_JOB_START_TIME` + `walltime_s`, else the worker's start + `walltime_s`.
- **USR1:** waiting tasks become `not_started {stopping}`; running tasks continue.
- **walltime − `term_lead_s`:** waiting tasks `not_started {stopping}`, running tasks `interrupted` (measurements so far), fsync, SIGTERM to the tasks, SIGKILL after `term_lead_kill_delay_s` (15 s); then `worker_done {term_lead}`.
- **SIGTERM / SIGINT:** at once `not_started {stopping}`, `interrupted`, the 2-s window rule above, `worker_done {sigterm}`, fsync; then SIGTERM to the tasks, SIGKILL after `sigterm_wait_s` (20 s, below Slurm's KillWait of 30 s), at most a few seconds for the output, exit 0. Task ends after `interrupted` add no lines.

## Threads
Main (all state, event loop), `sls-io-reader` (epoll), `sls-io-writer` (files), `sls-fsync` (fsyncs the manifest every `fsync_interval_s` if it changed, so a slow file system never delays the watchdog).

## Test hook
`SLS_WORKER_TEST_WRITE_DELAY_MS`: the writer thread sleeps this long after each write (emulates a slow file system).
