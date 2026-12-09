# Fake Slurm

A fake `sbatch`, `squeue`, `sacct`, `scancel` and `sinfo` for the integration tests (plan §6 P3, issue #14). Jobs run as local processes; no network, no cluster, no daemon. Pure standard library, Python ≥ 3.11, Linux only (`/proc`, `prctl`).

## Use

```python
from fake_slurm import FakeSlurm

fs = FakeSlurm(tmp_path / "slurm", time_factor=60, seed=1)   # never under /tmp
env = fs.env()            # PATH with the shims first, FAKE_SLURM_STATE set
subprocess.run(["sbatch", "--parsable", "job.sh"], env=env, ...)
fs.add_rule(name="sls-*-3", pending_forever=True, pending_reason="BadConstraints")
fs.add_fault("sbatch", result="fail", create="later", create_delay=120)
fs.preempt(job_id); fs.requeue(job_id); fs.suspend(job_id); fs.resume(job_id)
fs.node_fail(job_id)                    # kill now; kill_after=60 / None: later / never
fs.wait(job_id)           # until ended (or a set of states / a predicate)
fs.shutdown()             # always: kills every runner and job process
```

`tests/fake-slurm/conftest.py` has a `fake` fixture that does this and checks that no process is left. The process that creates a `FakeSlurm` is its **owner** (pid + start time in `config.json`): if it dies without `shutdown()` (e.g. pytest is killed), every runner kills its job and exits within about 0.25 s. Requests (`preempt`, `node_fail`, `suspend`, …) are refused while a job is PENDING and queued while it is CONFIGURING. Other test suites put `tests/fake-slurm` on `sys.path` (or `PYTHONPATH`) and use `FakeSlurm` the same way. The shims in `<root>/bin` run the current interpreter (`sys.executable -I`).

## Architecture

**State directory** (`$FAKE_SLURM_STATE`): `config.json` (configuration, job rules, faults), `next_id`, and `jobs/<id>/job.json` per job. Each CLI call reads and changes this state; a job record is only changed under the job's `flock` (read-modify-write, atomic replace), and the job id counter and config under a global `flock`. Every CLI call is a separate short-lived process; there is no daemon to babysit.

**Runner per job.** `sbatch` creates the record (state PENDING) and starts a *detached runner* (`fake_slurm/runner.py`, new session, survives the caller) and returns. The runner plays slurmctld and slurmstepd for that one job:

- waits out the pending time (or forever for a fatal reason), then allocates the job: start time = `SLURM_JOB_START_TIME` (sacct Start; `%R`/`%N` show the node from now on), rounded up to the next whole second with `align_start` (default; costs up to 1 s, 0.5 s on average, per job start); then shows CONFIGURING for `configuring_time` (prolog, PrologFlags=Alloc on turso; default 3 Slurm s, counted against the walltime), then forks the batch script in a new session with the job's environment, cwd, `--output`/`--error`;
- sleeps until its next deadline (signal, time limit, rule timers, end of pending/CONFIGURING), at most 0.5 s, and wakes at once on SIGCHLD (batch shell ended) or SIGUSR2 (sent by scancel and the `FakeSlurm` requests after they change the record); it re-reads the record only when its inode/mtime changed or a deadline is due, and polls every `tick` (20 ms) only while COMPLETING. A running job costs about 1–2 ms of CPU per second (20 running runners: 0.02–0.03 cores, was 0.33; the reviewer's r2cpu.py, whose 5 s window also covers the jobs' time-limit kills, gives 0.06–0.16);
- writes each state change, with a time stamp, into the record's `history` (sacct replays it with the accounting lag) and each delivered signal into `signals` (tests assert on it);
- scans `/proc` only while COMPLETING (at most every 100 ms, at once when a kill is due) and stops once the processes are gone;
- exits once the job has ended and none of its processes is left. On SIGTERM/SIGINT/SIGHUP, when the state dir disappears, when `<state>/shutdown` exists, or when the owner is gone, it kills the whole job first. If the runner dies anyway, the next CLI call notices (pid + start time) and marks the job NODE_FAIL, killing processes found by tag.

**Process tracking without cgroups.** The runner is a `PR_SET_CHILD_SUBREAPER`, so every descendant of the batch script, including double-forked and `setsid` daemons, stays in its process tree and is reaped by it. Job processes also carry `SLURM_JOB_ID` and `FAKE_SLURM_JOB_KEY=<instance>:<id>` in their environment. "All processes of the job" = the runner's subtree ∪ processes of our uid with that tag; signals are sent per (pid, start time), so reused pids are safe. A process group kill is never used.

**Signals** (plan §3.3, man sbatch):

| event | what the fake does |
|---|---|
| `--signal=[B:]SIG@T` | SIG at `END − (T + j)/F`, `j` uniform in [0, `signal_jitter_max` = 60] Slurm s, seeded by (`seed`, job id) (or fixed per job rule). `B:` → batch shell only. Without `B:` Slurm signals the job steps only; the fake has no steps, so nobody gets it (recorded with no pids). |
| time limit | at `END + OverTimeLimit/F` (+ a seeded late jitter in [0, `timeout_jitter_max`], default 0): state COMPLETING, SIGTERM (+ SIGCONT) to **all** processes incl. the batch shell, SIGKILL to all after `KillWait/F`; final state TIMEOUT, reason TimeLimit. |
| `scancel` | pending: CANCELLED at once. Configuring/running/suspended: COMPLETING at once, then SIGTERM all, SIGKILL after KillWait → CANCELLED (sacct: `CANCELLED by <uid>`). `scancel -s SIG` signals the batch shell (`-b`), all processes (`-f`), or, without either, the steps, i.e. nobody. |
| preemption (`FakeSlurm.preempt`, rule `preempt_after`) | as scancel → PREEMPTED, or requeued if the job is requeueable (below). |
| `FakeSlurm.requeue` | as scancel → requeued (like `scontrol requeue`; the old record says REQUEUED). |
| NODE_FAIL (`FakeSlurm.node_fail`, rule `node_fail_after`) | NODE_FAIL at once, reason NodeDown, no SIGTERM. By default SIGKILL to every process at once, and a requeueable job is requeued. With `kill_after=<Slurm s>` (rule `node_fail_kill_after`) or `None` (rule `node_fail_never_kill`) the processes keep running and are killed later or only at shutdown/owner death; such a job is not requeued. |
| suspend / resume | SIGSTOP / SIGCONT to all; SUSPENDED; deadlines move by the suspended time. |
| batch script exits | leftover processes are SIGKILLed at once (like slurmstepd with the step cgroup), also during a termination's KillWait; COMPLETING for `completing_time` (default: seeded random 1–5 Slurm s per job), then COMPLETED (exit 0) / FAILED (reason NonZeroExitCode), or the rule's injected `final_state` (e.g. OUT_OF_MEMORY, exit code 0:125). |

**Requeue** (turso: JobRequeue=1, PreemptMode=REQUEUE). Jobs are requeueable unless `--no-requeue` (or `job_requeue=False`; `SBATCH_REQUEUE`/`SBATCH_NO_REQUEUE` work too). A requeueable job that is preempted, requeued or hit by a node failure shows REQUEUED in squeue while its processes are terminated (a scancel in that phase wins: the job ends CANCELLED and is not requeued, as in Slurm's `job_signal`), then keeps its id and goes back to PENDING with reason BeginTime for `requeue_delay` (default 60 Slurm s; real value not verified), and the script runs again from the start with `SLURM_RESTART_COUNT=<n>`; its output is appended (`requeue_output_append`, not verified on turso, JobFileAppend=0 there). Each run gets its own accounting record: sacct shows the most recent one, and with `-D/--duplicates` also the earlier runs in PREEMPTED / NODE_FAIL / REQUEUED (man sacct: "returns the most recent job with that number … unless --duplicates"). The failure rules `preempt_after` and `node_fail_after` apply to the first run only.

**Other states.** squeue `-t` accepts every Slurm state name (long or compact). A job rule can show any non-terminal state (`show_state`, e.g. SIGNALING, STAGE_OUT, STOPPED, REQUEUED) for `show_state_for` seconds from `show_state_after` while the job keeps running; plain squeue lists it (not ended, W1).

**Time scaling** (`fake_slurm/clock.py`). The fake runs in real time and divides every *Slurm duration* by `time_factor` F: walltime, `--signal` offset and jitter, OverTimeLimit, KillWait, MinJobAge, pending/completing times, accounting lag and all durations in rules and faults (all configured in Slurm seconds). *Timestamps* stay real Unix times: `SLURM_JOB_START_TIME`, `SLURM_JOB_END_TIME`, squeue/sacct times and `sacct -S`. So a job that compares the real clock with `SLURM_JOB_END_TIME` sees every signal at a consistent real time. Like Slurm, the environment holds whole seconds: the allocation happens on a whole second `START` (with `align_start`), CONFIGURING follows and is part of the walltime, `END = START + ceil(walltime/F)`, and all deadlines are computed from these integers. Durations the job itself decides (e.g. the worker's grace, term-lead and its fixed SIGTERM-to-SIGKILL wait from `batch.json`/the worker) are not scaled: tests choose them in real seconds, and **walltime/F must stay far above the worker's real-time constants** (otherwise the worker's term lead, grace and admission margins do not fit into the scaled walltime). For the same reason KillWait and OverTimeLimit can also be given in real seconds (`kill_wait_real`, `over_time_limit_real`), e.g. to keep KillWait above the worker's fixed 20 s. Elapsed times printed by squeue/sacct are real.

**State model** (W1). squeue without `-t` lists every job that has not finished (PENDING, CONFIGURING, RUNNING, SUSPENDED, COMPLETING, REQUEUED, …); ended jobs leave that listing immediately but stay in `squeue -t all` until `min_job_age/F` after their end. sacct keeps every job (as of `now − sacct_lag/F`). **As on turso, sacct gives the job row its final state and End as soon as the job enters COMPLETING** (turso: job 2783591 was COMPLETED about 29 s before its `.extern` step ended); the `.batch` step stays RUNNING until the job's processes are gone. So a sacct result alone never means "ended" (plan v9). CONFIGURING shows as RUNNING in sacct. Terminal states: COMPLETED, FAILED, CANCELLED, TIMEOUT, NODE_FAIL, PREEMPTED, OUT_OF_MEMORY, BOOT_FAIL, DEADLINE.

**Faults** (`Fault` in `fake_slurm/model.py`, consumed by count): `sbatch` with `create` = now (job exists although sbatch fails/hangs) / later (`create_delay`: appears after the client gave up; a detached runner creates it) / never, and `result` = ok / fail / hang, optionally after `result_delay` or only after the job has ended (`result_after_job_end`: the job runs to completion before sbatch reports failure). `squeue`, `sacct`, `scancel`: fail, hang, or succeed slowly (`result="ok"` with `result_delay`); `scancel` failures with or without `effect`. An sbatch that succeeds must create its job at once (real sbatch can only print an id it got). A hang sleeps `hang_seconds` (real, default 600) in 0.1 s slices and then fails; it ends early once `shutdown()` ran or the owner died. Tests normally kill it through their own timeout.

## Option and format coverage

Checked against Slurm 25.11.4 on turso (read-only commands and man pages, 2026-12-01) where marked ✓.

| command | supported | notes |
|---|---|---|
| sbatch | `--parsable` (✓ man: `<id>` only), plain `Submitted batch job <id>`; `-J/--job-name`, `-c/--cpus-per-task`, `--mem` (MiB; K/M/G/T), `--mem-per-cpu`, `-t/--time` (all man formats, seconds round up to minutes ✓ man), `-C/--constraint`, `--requeue`/`--no-requeue`, `--signal=[{R\|B}:]sig[@time]` (0–65535 ✓ man), `-o/-e` with `%j %x %u %N %A %%`, `--open-mode`, `-D/--chdir`, `-p`, `--wrap`, script from file or stdin, script args, `#SBATCH` lines up to the first command (command line wins), `--export=ALL[,VAR=val]`, `-n`, `-N 1`, `-q`, `-A`, `--comment`, `--mail-*`, `-Q`; input variables ✓ man `SBATCH_TIMELIMIT`, `_JOB_NAME`, `_CONSTRAINT`, `_PARTITION`, `_SIGNAL`, `_OPEN_MODE`, `_MEM_PER_NODE`, `_MEM_PER_CPU`, `_EXPORT`, `_ACCOUNT`, `_QOS`, `_OUTPUT`, `_ERROR`, `_REQUEUE`, `_NO_REQUEUE` (command line > environment > `#SBATCH`); `_MEM_BIND*`, `_DEBUG`, `_CPU_BIND` ignored; any other `SBATCH_*` is rejected with an error | Unknown options/directives, a missing `#!`, bad values → `sbatch: error: …`, exit 1. Job env: the submitter's environment (`--export=ALL`, including `SLURM_*` variables the job does not set), plus `SLURM_JOB_ID`, `SLURM_JOBID`, `SLURM_JOB_NAME`, `SLURM_JOB_START_TIME`, `SLURM_JOB_END_TIME`, `SLURM_CPUS_PER_TASK` and `SLURM_MEM_PER_NODE` (only when requested ✓ man), `SLURM_MEM_PER_CPU` (`--mem-per-cpu`, else DefMemPerCPU = 512 ✓ turso config, when `--mem` is missing), `SLURM_RESTART_COUNT` (after a requeue), `SLURM_SUBMIT_DIR`, node/cluster vars. Default time limit 10 min (turso partition default). |
| squeue | `--me`, `-u`, `-n/--name` (exact match, comma list), `-j/--jobs` (`-j1,2`, `-j 1`, `--jobs=`), `-t/--states` (comma list, compact or long, case-insensitive, `all`) ✓ man, `-p`, `-h/--noheader`, `-o/--format` with `%[.][width]x` for `i A j T t r R u P M l D C m S e V N Z o k f`, default and `-l` formats | ✓ turso: `%r` is `None` for running jobs; one unknown/purged id → `slurm_load_jobs error: Invalid job id specified`, exit 1; several ids → unknown ones ignored, exit 0; `-j <ended id>` without `-t` → empty, exit 0; `-t all` lists ended jobs (reason `None` for COMPLETED) within MinJobAge (300 s). Sorted by job id (real: partition, state, priority). |
| sacct | `-j/--jobs`, `--name` (exact ✓ turso: `--name=tse` does not match `tse-probe`), `-D/--duplicates` (all runs of a requeued job ✓ man), `-S/-E` (all man formats; ✓ turso: start after end → error, exit 1; `bogus` → `Invalid time specification (pos=0): bogus`), default window midnight / epoch with `-j` ✓ man, `-X`, `-n`, `-o` (incl. `Field%width`), `-P/--parsable2`, `-p`, `--delimiter`, `-s`, `-u`, `-a`, `-b`, `-D`, `-L`; fields JobID, JobIDRaw, JobName, State, ExitCode, Submit, Start, End, Elapsed, Timelimit, Partition, Account, AllocCPUS, ReqCPUS, ReqMem, User, UID, NodeList, WorkDir, Comment, Reason, Constraints | ✓ turso: fixed width, JobID left-justified, all other columns (and headers) right-justified, one blank after every column, `+` on truncation (`OUT_OF_ME+`); `-P` gives full values (`OUT_OF_MEMORY`, `CANCELLED by <uid>`). Without `-X`: `.batch` and `.extern` rows. |
| scancel | ids (space or comma separated), `--me`, `-u`, `-n/--name/--jobname` (exact), `-t`, `-p`, `-s/--signal` with `-b`/`-f`, `-Q`, `-v` | Unknown/purged id → `scancel: error: Kill job error on job id N: Invalid job id specified`, exit 1; already ended (within MinJobAge) → silent, exit 0 (real scancel ignores ESLURM_ALREADY_DONE when cancelling); filters without matches → exit 0. Not checked on turso (scancel is not read-only). |
| sinfo | `-N` with `-o` (`%N %P %m %f %c`), `-h/--noheader`, `-p`; faults like squeue | The node list only: the job node (`node_name`, RealMemory `node_mem_mib` = 514000, features `node_features` = turso's ukko features, in `partition`, marked `*` as the default) plus `extra_nodes` (dicts: name, partition, mem_mib, features), which only sinfo shows. |

## Limitations

- One node, no resource accounting: jobs never wait for cores or memory; pending is purely configured.
- No arrays, steps (`srun`), heterogeneous jobs, `--dependency`, `--test-only`, `--export=NONE`, `--hold`/`REQUEUE_HOLD` behaviour (only as a shown state), JSON output.
- OUT_OF_MEMORY and other terminal states are injected per job name (no cgroups).
- The runner reads the configuration when the job is submitted; later changes (KillWait, …) apply to later jobs.
- A process that both clears its environment and escapes the runner's subtree (only possible after the runner itself was killed) cannot be found.
- An `sbatch` called from inside a fake job starts a runner inside the outer job's subreaper tree, so cancelling the outer job also kills the inner one.
