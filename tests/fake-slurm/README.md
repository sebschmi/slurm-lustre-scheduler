# Fake Slurm

A fake `sbatch`, `squeue`, `sacct` and `scancel` for the integration tests (plan §6 P3, issue #14). Jobs run as local processes; no network, no cluster, no daemon. Pure standard library, Python ≥ 3.11, Linux only (`/proc`, `prctl`).

## Use

```python
from fake_slurm import FakeSlurm

fs = FakeSlurm(tmp_path / "slurm", time_factor=60, seed=1)   # never under /tmp
env = fs.env()            # PATH with the shims first, FAKE_SLURM_STATE set
subprocess.run(["sbatch", "--parsable", "job.sh"], env=env, ...)
fs.add_rule(name="sls-*-3", pending_forever=True, pending_reason="BadConstraints")
fs.add_fault("sbatch", result="fail", create="later", create_delay=120)
fs.preempt(job_id); fs.node_fail(job_id); fs.suspend(job_id); fs.resume(job_id)
fs.wait(job_id)           # until ended (or a set of states / a predicate)
fs.shutdown()             # always: kills every runner and job process
```

`tests/fake-slurm/conftest.py` has a `fake` fixture that does this and checks that no process is left. Other test suites put `tests/fake-slurm` on `sys.path` (or `PYTHONPATH`) and use `FakeSlurm` the same way. The shims in `<root>/bin` run the current interpreter (`sys.executable -I`).

## Architecture

**State directory** (`$FAKE_SLURM_STATE`): `config.json` (configuration, job rules, faults), `next_id`, and `jobs/<id>/job.json` per job. Each CLI call reads and changes this state; a job record is only changed under the job's `flock` (read-modify-write, atomic replace), and the job id counter and config under a global `flock`. Every CLI call is a separate short-lived process; there is no daemon to babysit.

**Runner per job.** `sbatch` creates the record (state PENDING) and starts a *detached runner* (`fake_slurm/runner.py`, new session, survives the caller) and returns. The runner plays slurmctld and slurmstepd for that one job:

- waits out the pending time (or forever for a fatal reason), then forks the batch script in a new session with the job's environment, cwd, `--output`/`--error`;
- polls every `tick` (20 ms real) for requests (scancel, preempt, NODE_FAIL, suspend/resume, `scancel -s`) and deadlines;
- writes each state change, with a time stamp, into the record's `history` (sacct replays it with the accounting lag) and each delivered signal into `signals` (tests assert on it);
- exits once the job has ended and none of its processes is left. On SIGTERM/SIGINT/SIGHUP, when the state dir disappears, or when `<state>/shutdown` exists, it kills the whole job first. If the runner dies anyway, the next CLI call notices (pid + start time) and marks the job NODE_FAIL, killing processes found by tag.

**Process tracking without cgroups.** The runner is a `PR_SET_CHILD_SUBREAPER`, so every descendant of the batch script, including double-forked and `setsid` daemons, stays in its process tree and is reaped by it. Job processes also carry `SLURM_JOB_ID` and `FAKE_SLURM_JOB_KEY=<instance>:<id>` in their environment. "All processes of the job" = the runner's subtree ∪ processes of our uid with that tag; signals are sent per (pid, start time), so reused pids are safe. A process group kill is never used.

**Signals** (plan §3.3, man sbatch):

| event | what the fake does |
|---|---|
| `--signal=[B:]SIG@T` | SIG at `END − (T + j)/F`, `j` uniform in [0, `signal_jitter_max` = 60] Slurm s, seeded by (`seed`, job id) (or fixed per job rule). `B:` → batch shell only, else the other processes of the job (Slurm: all steps but not the batch shell). |
| time limit | at `END + OverTimeLimit/F`: state COMPLETING, SIGTERM (+ SIGCONT) to **all** processes incl. the batch shell, SIGKILL to all after `KillWait/F`; final state TIMEOUT, reason TimeLimit. |
| `scancel` | pending: CANCELLED at once. Running/suspended: COMPLETING at once, then SIGTERM all, SIGKILL after KillWait → CANCELLED (sacct: `CANCELLED by <uid>`). |
| preemption (`FakeSlurm.preempt`, rule `preempt_after`) | as scancel → PREEMPTED (our jobs use `--no-requeue`; requeue is not emulated). |
| NODE_FAIL (`FakeSlurm.node_fail`, rule `node_fail_after`) | SIGKILL to every process at once, no SIGTERM → NODE_FAIL, reason NodeDown. |
| suspend / resume | SIGSTOP / SIGCONT to all; SUSPENDED; deadlines move by the suspended time. |
| batch script exits | leftover processes are SIGKILLed (like slurmstepd with the step cgroup); COMPLETING for `completing_time`, then COMPLETED (exit 0) / FAILED (reason NonZeroExitCode), or the rule's injected `final_state` (e.g. OUT_OF_MEMORY, exit code 0:125). |

**Time scaling** (`fake_slurm/clock.py`). The fake runs in real time and divides every *Slurm duration* by `time_factor` F: walltime, `--signal` offset and jitter, OverTimeLimit, KillWait, MinJobAge, pending/completing times, accounting lag and all durations in rules and faults (all configured in Slurm seconds). *Timestamps* stay real Unix times: `SLURM_JOB_START_TIME`, `SLURM_JOB_END_TIME`, squeue/sacct times and `sacct -S`. So a job that compares the real clock with `SLURM_JOB_END_TIME` sees every signal at a consistent real time. Like Slurm, the environment holds whole seconds: `START = floor(start)`, `END = START + ceil(walltime/F)`, and all deadlines are computed from these integers (the script starts a fraction of a second after `START`, as on a real node). Durations the job itself decides (e.g. the worker's grace and term-lead from `batch.json`) are not scaled: tests choose them in real seconds. Elapsed times printed by squeue/sacct are real.

**State model** (W1). squeue without `-t` lists PENDING, RUNNING, SUSPENDED and COMPLETING jobs; ended jobs leave that listing immediately but stay in `squeue -t all` until `min_job_age/F` after their end; sacct keeps every job (as of `now − sacct_lag/F`; COMPLETING shows as RUNNING there). Terminal states: COMPLETED, FAILED, CANCELLED, TIMEOUT, NODE_FAIL, PREEMPTED, OUT_OF_MEMORY, BOOT_FAIL, DEADLINE.

**Faults** (`Fault` in `fake_slurm/model.py`, consumed by count): `sbatch` with `create` = now (job exists although sbatch fails/hangs) / later (`create_delay`: appears after the client gave up; a detached runner creates it) / never, and `result` = ok / fail / hang, optionally after `result_delay` or only after the job has ended (`result_after_job_end`: the job runs to completion before sbatch reports failure). `squeue`, `sacct`: fail or hang. `scancel`: fail, with or without `effect`. A hang sleeps `hang_seconds` (real, default 600) and then fails; tests normally kill it through their own timeout.

## Option and format coverage

Checked against Slurm 25.11.4 on turso (read-only commands and man pages, 2026-12-01) where marked ✓.

| command | supported | notes |
|---|---|---|
| sbatch | `--parsable` (✓ man: `<id>` only), plain `Submitted batch job <id>`; `-J/--job-name`, `-c/--cpus-per-task`, `--mem` (MiB; K/M/G/T), `--mem-per-cpu`, `-t/--time` (all man formats, seconds round up to minutes ✓ man), `-C/--constraint`, `--requeue`/`--no-requeue`, `--signal=[{R\|B}:]sig[@time]` (0–65535 ✓ man), `-o/-e` with `%j %x %u %N %A %%`, `--open-mode`, `-D/--chdir`, `-p`, `--wrap`, script from file or stdin, script args, `#SBATCH` lines up to the first command (command line wins), `--export=ALL[,VAR=val]`, `-n`, `-N 1`, `-q`, `-A`, `--comment`, `--mail-*`, `-Q` | Unknown options/directives, a missing `#!`, bad values → `sbatch: error: …`, exit 1. Job env: `SLURM_JOB_ID`, `SLURM_JOBID`, `SLURM_JOB_NAME`, `SLURM_JOB_START_TIME`, `SLURM_JOB_END_TIME`, `SLURM_CPUS_PER_TASK` and `SLURM_MEM_PER_NODE` (only when requested ✓ man), `SLURM_SUBMIT_DIR`, node/cluster vars. Default time limit 10 min (turso partition default). |
| squeue | `--me`, `-u`, `-n/--name` (exact match, comma list), `-j/--jobs` (`-j1,2`, `-j 1`, `--jobs=`), `-t/--states` (comma list, compact or long, case-insensitive, `all`) ✓ man, `-p`, `-h/--noheader`, `-o/--format` with `%[.][width]x` for `i A j T t r R u P M l D C m S e V N Z o k f`, default and `-l` formats | ✓ turso: `%r` is `None` for running jobs; one unknown/purged id → `slurm_load_jobs error: Invalid job id specified`, exit 1; several ids → unknown ones ignored, exit 0; `-j <ended id>` without `-t` → empty, exit 0; `-t all` lists ended jobs (reason `None` for COMPLETED) within MinJobAge (300 s). Sorted by job id (real: partition, state, priority). |
| sacct | `-j/--jobs`, `--name` (exact ✓ turso: `--name=tse` does not match `tse-probe`), `-S/-E` (all man formats; ✓ turso: start after end → error, exit 1; `bogus` → `Invalid time specification (pos=0): bogus`), default window midnight / epoch with `-j` ✓ man, `-X`, `-n`, `-o` (incl. `Field%width`), `-P/--parsable2`, `-p`, `--delimiter`, `-s`, `-u`, `-a`, `-b`, `-D`, `-L`; fields JobID, JobIDRaw, JobName, State, ExitCode, Submit, Start, End, Elapsed, Timelimit, Partition, Account, AllocCPUS, ReqCPUS, ReqMem, User, UID, NodeList, WorkDir, Comment, Reason, Constraints | ✓ turso: fixed width, JobID left-justified, all other columns (and headers) right-justified, one blank after every column, `+` on truncation (`OUT_OF_ME+`); `-P` gives full values (`OUT_OF_MEMORY`, `CANCELLED by <uid>`). Without `-X`: `.batch` and `.extern` rows. |
| scancel | ids (space or comma separated), `--me`, `-u`, `-n/--name/--jobname` (exact), `-t`, `-p`, `-s/--signal` with `-b`/`-f`, `-Q`, `-v` | Unknown/purged id → `scancel: error: Kill job error on job id N: Invalid job id specified`, exit 1; already ended (within MinJobAge) → silent, exit 0 (real scancel ignores ESLURM_ALREADY_DONE when cancelling); filters without matches → exit 0. Not checked on turso (scancel is not read-only). |

## Limitations

- One node, no resource accounting: jobs never wait for cores or memory; pending is purely configured.
- No requeue, arrays, steps (`srun`), heterogeneous jobs, `--dependency`, `--test-only`, `--export=NONE`, JSON output.
- OUT_OF_MEMORY and other terminal states are injected per job name (no cgroups).
- `scancel -s SIG` without `-b`/`-f` signals no process (there are no steps).
- A process that both clears its environment and escapes the runner's subtree (only possible after the runner itself was killed) cannot be found.
- An `sbatch` called from inside a fake job starts a runner inside the outer job's subreaper tree, so cancelling the outer job also kills the inner one.
