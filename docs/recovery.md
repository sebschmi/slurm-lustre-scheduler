# Restart and recovery

What happens when the Snakemake main process of a run dies (SIGKILL, a lost session, a crash) or is cancelled while the Slurm workers it submitted keep running or have finished (plan §2, §5.3; part P7). The code is `python/snakemake_executor_plugin_slurm_lustre/recovery.py`.

## For users

- Restart with `--rerun-incomplete` (keep `rerun-incomplete: true` in the profile). A killed run also leaves Snakemake's directory lock behind: run `snakemake --unlock` first (or use `--nolock`).
- At start-up the plugin recovers every dead run of the same state dir: workers that are still queued or running are **adopted** (their jobs wait for them), finished ones are **collected**. A job whose result a finished worker already produced is reported as successful without running again (log: "it is not run again"), if the worker's task started after the last change of every input and all outputs exist.
- A run of another host in heartbeat mode (file systems without coherent `flock`) counts as alive until it has been silent for 15 minutes. A run started earlier warns and leaves its workers alone; jobs of such a run may then run twice. `recover_foreign_runs = never` never recovers runs of other hosts that only the heartbeat could judge (a flock-mode run on another host whose index lock is free is proven dead and still recovered); `always` recovers them without waiting for the silence or a pid check (it never overrides another recoverer's live claim).
- Two runs in one workdir at the same time (only possible with `--nolock`) never touch each other's workers. A run that is being recovered by another live run is skipped.

## How it works

1. **Candidates:** the runs of `runs/active.jsonl` with `start` and no `end` (a cancelled run is one, S10). No directory is listed.
2. **Liveness** by the candidate's own mode (its index header): flock mode → `flock(LOCK_EX|LOCK_NB)` on its index (busy → skip); a heartbeat-mode recoverer needs, in addition, a same-host pid check (its flock may be local only). Heartbeat mode → same host: pid gone or reused; other host: silent > 15 min. A run on the same host whose pid is alive is always skipped.
3. **Claims:** the flock on the dead run's index, held for the whole recovery (released when the recoverer dies). In heartbeat mode on a file system without any flock support (ENOSYS, ENOLCK, EOPNOTSUPP), the flock is skipped and the claim files alone exclude. When the candidate or the recoverer is in heartbeat mode, also a claim file `runs/<dead>.recovering.<n>` (`sls-claim`, created complete with `link()`, at the first `n` whose lower claims are all stale). Live claim files of others are respected in every mode. After claiming, `active.jsonl` is read again; a run that got its `end` meanwhile is left alone. A run that cannot be checked because of an I/O error (its index, a claim file) may have live workers: every new job waits (a conflict entry writing `/`) and the claim is tried again at every poll; after 10 failed polls the run stops submitting and reports its held jobs, with an error that names the run.
4. **Workers:** all workers in the dead runs' indexes, including those they had adopted, merged by (run, seq). Per worker: collected (or its `.tasks.json` is gone) → skip; abandoned → `scancel --me --name`, skip; no Slurm id → existence check (tombstone first): found running → rename the batch back, adopt; found ended → collect; not found → never submitted (`scancel --me --name`, a late job is cancelled by the next poll); inconclusive → adopt, check again at every poll; with an id → squeue: non-terminal (W1) → adopt; terminal or absent → collect; squeue failed → adopt, decided by the next poll.
5. **Adopted** workers' tasks enter the conflict map before any new job. An adopted worker that pends for a fatal reason is cancelled like an own worker (A1: confirmation, `worker_cancelled` event, re-cancel, the long-pending warning); its tasks did not run, so the jobs it blocked run here once it has left the queue. **A live worker whose `.tasks.json` cannot be read** (I/O error, another format version after an upgrade) could be running any job: it blocks every new job (a conflict entry writing the whole tree `/`) and is cancelled at once, and again every minute while it is listed; when it has left the queue it is collected without tasks (its dir is kept for inspection) and the jobs run here. The conflict entries of orphans block, but are not reported as layout conflicts. A finished worker whose manifest is unreadable (perhaps passing on Lustre) is adopted and collected again at the next poll, up to 3 times (as #17 B8). When an adopted worker leaves the queue it is collected; jobs it blocked are checked against the orphan match map before they are unblocked (R4).
6. **Write order (T6):** `adopted`/`collected` lines in our index → `ended recovered_by=<us>` in the dead run's index → `end <dead>` (`by` us) in `active.jsonl`.
7. **History:** records of collected orphans go into this run's history files (with the orphan's run id) and to `plan --serve` once it has started (T10). The escalation state of failed orphan tasks is not recovered.

## Known limits (review round 1 nits)

- The orphan match map is in memory only (P7-10). If the recovering run dies after its `collected` lines but before Snakemake drained the jobs, the next run sees those workers as collected, and their jobs run again: correct, only wasted work.
- Compaction looks at every run that ever ended (P7-11): per rule and ended run one `stat` and one `unlink` on every start. This grows with the number of runs; a high-water mark is a later optimisation.
- A compaction child that outlives its SIGKILLed parent keeps its claim valid on the same host (the claim names the child's pid), but a checker on another host judges the claim by the parent's index and takes it as stale 15 min after the parent died (P7R2-9). Compactions take seconds, so this is accepted; the flock excludes where it works.
- One co-process per run at a time is assumed for `.model.json.<run>.tmp` (P7-12). A co-process stuck in D state for more than 5 s after SIGKILL could share it with its successor; readers reject an inconsistent snapshot, so at worst a snapshot is lost.

## History compaction

After recovery and `plan --serve` start, for every rule of the workflow that has a history directory, the run takes `flock(LOCK_EX|LOCK_NB)` on `history/<rule>/.compacting` (heartbeat mode: also a claim file `.compacting.<n>`, same staleness test as run claims) and starts `slurm-lustre-scheduler compact --state-dir <dir> --writer <run-id> <rules>` in the background (the one implementation, `sls_predict::store::compact`). The child inherits the lock fds, so a rule stays locked while either process lives; in heartbeat mode the claim files are rewritten with the child's pid, so they stay valid while it runs. Its output goes to `runs/<run-id>.compact.log` (deleted unless it has many errors; the logs of ended runs are deleted by name at the next compaction), never to a pipe. `shutdown()` waits for it. An I/O error on a lock or claim skips that rule with a warning. Compaction merges the history files of ended runs (only if one exists), keeps the latest 3 versions, announces the new file in `compacted.json` under `obsolete` before writing it, then points `compacted.json` at it; files made obsolete by the previous compaction, and stale `.model.json.<run>.tmp` files of ended runs, are deleted by name.

## Test hooks (environment)

| variable | effect |
|---|---|
| `SLS_TEST_HOSTNAME` | the host name written into run index headers and claims (a "foreign" run on the same machine) |
| `SLS_TEST_LIVENESS` | `flock` or `heartbeat`: forces the liveness mode |
| `SLS_TEST_HEARTBEAT_S` | heartbeat interval (default 300 s) |
| `SLS_TEST_FOREIGN_SILENCE_S` | silence after which a heartbeat-mode run of another host is dead (default 900 s) |
| `SLS_TEST_RECOVERY_HOLD` | a directory: after writing its `adopted` lines, recovery creates `held-<run-id>` there and waits until `release` exists (at most 300 s) |
