# Restart and recovery

What happens when the Snakemake main process of a run dies (SIGKILL, a lost session, a crash) or is cancelled while the Slurm workers it submitted keep running or have finished (plan §2, §5.3; part P7). The code is `python/snakemake_executor_plugin_slurm_lustre/recovery.py`.

## For users

- Restart with `--rerun-incomplete` (keep `rerun-incomplete: true` in the profile). A killed run also leaves Snakemake's directory lock behind: run `snakemake --unlock` first (or use `--nolock`).
- At start-up the plugin recovers every dead run of the same state dir: workers that are still queued or running are **adopted** (their jobs wait for them), finished ones are **collected**. A job whose result a finished worker already produced is reported as successful without running again (log: "it is not run again"), if the worker's task started after the last change of every input and all outputs exist.
- A run of another host in heartbeat mode (file systems without coherent `flock`) counts as alive until it has been silent for 15 minutes. A run started earlier warns and leaves its workers alone; jobs of such a run may then run twice. `recover_foreign_runs = never` never recovers runs of other hosts, `always` recovers them without waiting.
- Two runs in one workdir at the same time (only possible with `--nolock`) never touch each other's workers. A run that is being recovered by another live run is skipped.

## How it works

1. **Candidates:** the runs of `runs/active.jsonl` with `start` and no `end` (a cancelled run is one, S10). No directory is listed.
2. **Liveness** by the candidate's own mode (its index header): flock mode → `flock(LOCK_EX|LOCK_NB)` on its index (busy → skip); a heartbeat-mode recoverer needs, in addition, a same-host pid check (its flock may be local only). Heartbeat mode → same host: pid gone or reused; other host: silent > 15 min. A run on the same host whose pid is alive is always skipped.
3. **Claims:** the flock on the dead run's index, held for the whole recovery (released when the recoverer dies). When the candidate or the recoverer is in heartbeat mode, also a claim file `runs/<dead>.recovering.<n>` (`sls-claim`, created complete with `link()`, at the first `n` whose lower claims are all stale). Live claim files of others are respected in every mode. After claiming, `active.jsonl` is read again; a run that got its `end` meanwhile is left alone.
4. **Workers:** all workers in the dead runs' indexes, including those they had adopted, merged by (run, seq). Per worker: collected (or its `.tasks.json` is gone) → skip; abandoned → `scancel --me --name`, skip; no Slurm id → existence check (tombstone first): found running → rename the batch back, adopt; found ended → collect; not found → never submitted (`scancel --me --name`, a late job is cancelled by the next poll); inconclusive → adopt, check again at every poll; with an id → squeue: non-terminal (W1) → adopt; terminal or absent → collect; squeue failed → adopt, decided by the next poll.
5. **Adopted** workers' tasks enter the conflict map before any new job. When an adopted worker leaves the queue it is collected; jobs it blocked are checked against the orphan match map before they are unblocked (R4).
6. **Write order (T6):** `adopted`/`collected` lines in our index → `ended recovered_by=<us>` in the dead run's index → `end <dead>` (`by` us) in `active.jsonl`.
7. **History:** records of collected orphans go into this run's history files (with the orphan's run id) and to `plan --serve` once it has started (T10). The escalation state of failed orphan tasks is not recovered.

## History compaction

After recovery and `plan --serve` start, for every rule of the workflow that has a history directory, the run takes `flock(LOCK_EX|LOCK_NB)` on `history/<rule>/.compacting` (heartbeat mode: also a claim file `.compacting.<n>`, same staleness test as run claims) and starts `slurm-lustre-scheduler compact --state-dir <dir> --writer <run-id> <rules>` in the background (the one implementation, `sls_predict::store::compact`). The child inherits the lock fds, so a rule stays locked while either process lives; `shutdown()` waits for it. Compaction merges the history files of ended runs (only if one exists), keeps the latest 3 versions, announces the new file in `compacted.json` under `obsolete` before writing it, then points `compacted.json` at it; files made obsolete by the previous compaction, and stale `.model.json.<run>.tmp` files of ended runs, are deleted by name.

## Test hooks (environment)

| variable | effect |
|---|---|
| `SLS_TEST_HOSTNAME` | the host name written into run index headers and claims (a "foreign" run on the same machine) |
| `SLS_TEST_LIVENESS` | `flock` or `heartbeat`: forces the liveness mode |
| `SLS_TEST_HEARTBEAT_S` | heartbeat interval (default 300 s) |
| `SLS_TEST_FOREIGN_SILENCE_S` | silence after which a heartbeat-mode run of another host is dead (default 900 s) |
| `SLS_TEST_RECOVERY_HOLD` | a directory: after writing its `adopted` lines, recovery creates `held-<run-id>` there and waits until `release` exists (at most 300 s) |
