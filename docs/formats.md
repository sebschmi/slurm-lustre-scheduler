# Formats

Every file and stream that slurm-lustre-scheduler reads or writes (plan §2, §3). The **source of truth** is the generated JSON Schemas in [`schemas/`](../schemas), produced from the Rust types in `crates/sls-schema`; the Python mirror is `python/snakemake_executor_plugin_slurm_lustre/formats.py`. Golden fixtures are in [`schemas/fixtures/`](../schemas/fixtures).

`slurm-lustre-scheduler check [--json] <file>...` detects the format of each file, validates it strictly and prints a summary, or with `--json` one JSON object per file (validity, format, error kind and line, torn lines, canonical lines). Exit status 0: all valid; 1: any invalid.

## Conventions

- **Envelope.** Every JSON document, and the first line of every JSONL file, starts with `"format"` and `"version"`. Readers refuse unknown formats and versions with an error of kind `format` or `version` (D17). Each format has its own version; all are 1. Until the first release, a format may still change without a version bump.
- **Strict.** Unknown fields, duplicate fields (and duplicate `env_set` keys), wrong types, integers out of range of their Rust type, and unknown enum values are errors (`schema`). Cross-field rules are checked after parsing (`semantic`). The plugin and the binary come from one wheel and must have the same version, so writer and reader always agree, and strictness catches mistakes early. The only open object is `model` in `model.json`.
- **Units.** Memory and sizes in bytes (`*_bytes`, integer). Kill limits (`mem_limit_bytes` of a batch task, a prediction, escalated limits and packed tasks) and admission memory are whole MiB: producers round **up** (plan §4.2), so a rounded admission never exceeds its limit. Durations in seconds (`*_s`, floating point; walltimes are whole minutes). Time points in seconds since the Unix epoch, UTC (`at`, `*_at`, floating point). Counts are integers.
- **Optional fields** are left out when absent; readers also accept `null`.
- **Canonical form.** Compact JSON, fields in declaration order, map keys sorted, floats in Rust's shortest round-trip notation (`3.0`, `1e-7`, `0.00001`, `1e+16`). Rust and Python produce the same bytes (`to_canonical`).
- **What is JSON** (serde_json's `Value` rules, mirrored in Python): no `NaN`/`Infinity`, no lone surrogates, numbers within the f64 range, nesting depth below 128. `-0` reads as the float `-0.0`, and integers outside i64/u64 read as floats (this matters only inside the opaque `model`).
- **Writers validate.** `to_canonical`, `to_line` and `append_line` refuse values that readers would refuse (Rust: the semantic rules). Python checks the semantic rules, NaN/infinity and lone surrogates on every write; with `SLS_VALIDATE_WRITES=1` (set by the tests) it also checks types, ranges, enum values, identifier syntax and that the text reads back identically. That read-back costs about 9/10 of a write, so it is off by default (P9).
- **Paths** are UTF-8 strings without NUL bytes.
- **Identifiers.**
  - run id: UTC start time and 64 random bits, `20261201T143005Z-0123456789abcdef` (W4);
  - worker name (= Slurm job name): `sls-<run-id>-<seq>`;
  - task id: `<snakemake jobid>-<try>`; the try starts at 1 and is incremented only when the job is added to `plan` again after a worker that may have run it (for example when a task is re-held at collection). A task released after an abandoned worker keeps its id, since no task can have run there. Task ids are unique within a run, not across runs;
  - Slurm job id: decimal.
- **Error kinds** (Rust `ErrorKind`, Python `FormatError.kind`): `json`, `format`, `version`, `schema`, `semantic`, `io`. The invalid fixtures are grouped by them.

## JSON lines

- Each line is written with **one `write()`** of the canonical JSON plus `\n`.
- **Torn lines.** A crash can leave a prefix of a line. A strict prefix of a JSON object is never valid JSON, so readers skip (and count) every line that is not JSON, and the bytes after the last `\n`.
- **Invalid lines.** Readers are tolerant: a line that is JSON but does not match its format is recorded in `errors` (with its line number) and skipped, and the other lines are still read. Consumers choose: tolerant (active, history, manifest) or strict (`strict()`; `check` is strict). Only a header that is JSON but wrong (unknown format or version, wrong shape) fails the whole read.
- **Torn header.** If the first line is torn, the file has no valid header (`header` is absent). If more lines follow, an error of kind `format` on line 1 says "the header line is torn"; the other lines are still parsed. `check` cannot detect the format of such a file and says so.
- **Appending after a torn line** (`append_line`): if the file does not end with `\n`, the write starts with `\n`, so a torn fragment never swallows the next line. This matters for files with several writers: `active.jsonl`, and a dead run's index, to which the recovering run appends. `append_line` checks (`F_GETFL`) that the file is open `O_RDWR | O_APPEND`, and does **not** fsync: the caller does (every line for the run index, every `fsync_interval_s` for the manifest). Concurrent appenders with their own open files never interleave lines (tested).
- **Last line wins** per task in the manifest (`ManifestSummary`).

## The formats

| format | file | layout | schema |
|---|---|---|---|
| `sls-batch` | `workers/<run-id>/<seq>/batch.json` | document | `sls-batch.schema.json` |
| `sls-manifest` | `workers/<run-id>/<seq>/manifest.jsonl` | header + event lines | `sls-manifest.header.schema.json`, `sls-manifest.schema.json` |
| `sls-run-index` | `runs/<run-id>.jsonl` | header + event lines | `sls-run-index.header.schema.json`, `sls-run-index.schema.json` |
| `sls-active` | `runs/active.jsonl` | every line enveloped | `sls-active.schema.json` |
| `sls-tasks` | `runs/<run-id>/<seq>.tasks.json` | document | `sls-tasks.schema.json` |
| `sls-history` | `history/<rule>/<run-id>.jsonl`, compacted files | every line enveloped | `sls-history.schema.json` |
| `sls-history-compacted` | `history/<rule>/compacted.json` | document | `sls-history-compacted.schema.json` |
| `sls-model` | `history/<rule>/model.json` | document | `sls-model.schema.json` |
| `sls-claim` | `runs/<dead-id>.recovering.<n>`, `history/<rule>/.compacting.<n>` | document | `sls-claim.schema.json` |
| `sls-plan-request` | `plan --serve` stdin | header `hello` + request lines | `sls-plan-request.header.schema.json`, `sls-plan-request.schema.json` |
| `sls-plan-reply` | `plan --serve` stdout | header `hello` + reply lines | `sls-plan-reply.header.schema.json`, `sls-plan-reply.schema.json` |

### `batch.json` (`sls-batch`)
What one worker runs; written by the plugin before `sbatch`, read once by the worker.
- `worker`: `name`, `seq`, `run_id`; `cores`, `mem_bytes` (`--mem`, whole MiB); `admission_cores` ≤ `cores` and `admission_mem_bytes` ≤ `mem_bytes` (the simulated peak, whole MiB, T4); `walltime_s` (whole minutes, > `grace_s` + `term_lead_s`), `grace_s` (whole seconds), `term_lead_s`; `plugin_version`; `watchdog_interval_s`; optional `memory_events_path`; `fsync_interval_s`; `per_task_tmpdir`; `io_buffer_bytes`; optional `kill_delay_s` (SIGTERM → SIGKILL at a task's time limit, default 10), `term_lead_kill_delay_s` (at walltime − `term_lead_s`, default 15) and `sigterm_wait_s` (after a SIGTERM to the worker, default 20); the plugin normally leaves them out, tests scale them down; optional `task_output_files` = `failed` (default) | `all`: which tasks get `tasks/<task_id>.out|.err` copied from the worker's output streams (Q8 (ii)). Optional `retry {time_cap_s, mem_cap_bytes}` (whole MiB): in-worker retries after a limit hit are allowed (Q9; plan §3.3 step 7a), with the limits clamped to these caps (the task caps of the workers' constraint); absent: the worker never retries a task itself.
- `tasks[]` (at least one; distinct `task_id`s and `order`s): `task_id`, `rule`, `kind` (`shell` | `fallback`), absolute `workdir`, `executable`, `argv0`, exactly one of `args` (the arguments after `argv0`) or `script_file` (the single argument) — the other may be absent or `null`, in the readers and the schema alike, `env_set` (literal values, no duplicate keys), `env_unset`, optional `env_prepend` (`NAME → value`, no duplicate keys: the worker sets `NAME=<value>:<inherited value>`, or `NAME=<value>` if the inherited value is unset or empty; for a conda env's `{"PATH": "<env>/bin"}`; names disjoint from `env_set` and `env_unset`; the worker itself always sets `TMPDIR`, `TMP`, `TEMP`, `TEMPDIR` and `SLS_TASK_ID` after these, see [worker.md](worker.md)), `outputs[] {path, is_directory}`, `logs[]`, `threads` (1..=`admission_cores`), `mem_limit_bytes` (whole MiB), `admission_mem_bytes` (whole MiB, ≤ the task's limit and ≤ the worker's admission memory; Q5), `time_limit_s` > 0, `planned_time_s`, `order` (admission order, smaller first). Optional `retry {declared_time_s, declared_mem_bytes, time_retries_left?, mem_retries_left?}`: the task may be retried in the worker; the declared values (`runtime`/`mem_mb`, else `cold_start_runtime`/Snakemake's default memory) from which limit hits count against `max_limit_retries`, and how many such hits are left (absent: unlimited). Absent for rules that render `{resources}`/`{attempt}`.

### `manifest.jsonl` (`sls-manifest`)
The worker's result log. Header: `worker`, `run_id`, `seq`, optional `slurm_job_id`, `host`, `pid`, `started_at`, `plugin_version`. Event lines (tag `event`):
- `started {task_id, at, pid}`;
- `finished {task_id, at, started_at, outcome, exit_code?, signal?, wall_s, cpu_s, peak_rss_bytes, maxrss_bytes?, overhead_s, stdout_extents, stderr_extents, output_complete}`; the worker derives `started_at` as `at − wall_s`, with `wall_s` measured on a monotonic clock, so a wall-clock step may put it after `at` (only `≥ 0` is checked); `peak_rss_bytes` is the sampled peak of an estimate of the memory the limit is enforced on (the PSS sum `Pss_Anon + Pss_Shmem + SwapPss` of the last read plus the growth of the status sum `RssAnon + RssShmem + VmSwap` since then, never above the status sum; the status sum before any read; see [worker.md](worker.md); 0 if the task ended before the first sample) and `maxrss_bytes` the largest `ru_maxrss` of the task's reaped processes (one process, file pages included; known for short tasks too); `stdout_extents`/`stderr_extents` are the task's `[offset, length]` pieces of the worker's `output.out`/`output.err`, ascending, each of length ≥ 1, adjacent ones merged (so each starts after the previous one ends); the listed extents are exact, and `output_complete` says whether they cover all of the task's output (`false` if the line had to be written before its output was all written: a hard deadline, a SIGTERM, a pipe held open by an escaped process); `outcome` is `ok` (requires `exit_code` 0), `time_limit`, `mem_limit`, `oom_killed`, `interrupted`, `error`, `error_sigkill`; at most one of `exit_code` and `signal`;
- `not_started {task_id, at, reason}` with `reason` `does_not_fit`, `walltime` or `stopping`;
- `interrupted {task_id, at, started_at, wall_s, cpu_s, peak_rss_bytes, maxrss_bytes?, overhead_s, stdout_extents, stderr_extents, output_complete}` (measurements so far);
- `retried {task_id, at, attempt, time_limit_s, mem_limit_bytes, admission_mem_bytes, planned_time_s}` (in-worker retry, Q9): written right after the `finished` line of a `time_limit`/`mem_limit` hit when the worker runs the task again itself; `attempt` (≥ 2) is the new attempt in this worker and the limits are its limits (whole MiB, `admission_mem_bytes` ≤ `mem_limit_bytes`). The lines after it belong to the new attempt; "last line wins" applies per attempt, and a task whose last line is `retried` (the worker ended before the retry started) counts as `not_started {stopping}` with those limits;
- `worker_done {at, reason}` with `reason` `completed`, `term_lead` or `sigterm`.

### `runs/active.jsonl` (`sls-active`)
Every line: `format`, `version`, `event` (`start` | `end`), `run_id`, `at`, and on an `end` written by a recovering run, `by`. Never compacted. `open_runs` gives the runs with a `start` and no `end`.

### Run index `runs/<run-id>.jsonl` (`sls-run-index`)
Header: `run_id`, `host`, optional `boot_id`, `pid`, `pid_start_ticks` (field 22 of `/proc/<pid>/stat`), `started_at`, `plugin_version`, `snakemake_version`, `liveness` (`flock` | `heartbeat`). Event lines (tag `event`), each with `at`:
`submitting {seq}`, `submitted {seq, slurm_job_id, run_id?}`, `abandoned {seq, run_id?}`, `collected {seq, run_id?}` (`run_id` for an adopted worker of another run), `cancelled` (the run was cancelled), `worker_cancelled {seq, worker, slurm_job_id?, reason, sacct?, submitted_at, first_seen_at, last_seen_at, jobs[], run_id?}` (`run_id` for an adopted worker of another run; one worker was cancelled for a fatal pending reason, A1; `reason` exactly as squeue reported it, `jobs` with rule, job id and wildcards per affected job (for an adopted worker: rule and outputs per task), so that a wrong cancel can be traced; the run goes on), `adopted {run_id, seq, slurm_job_id?}`, `alive`, `ended {recovered_by?}`.

### `runs/<run-id>/<seq>.tasks.json` (`sls-tasks`)
`run_id`, `seq`, `worker`, `tasks[]` (at least one): `task_id`, `rule`, `kind`, `outputs[] {path, is_directory}`, `logs[]`, `inputs[] {path, is_directory}` (all absolute; `directory()` inputs are conflict subtrees), the history identity of the run — `version_hash`, `version_first_seen`, `factor_group?`, `wildcards`, `params`, `input_key?`, `attempt`, `threads`, `constraint?` — so recovery can write history records for orphans (plan §2 step 7). `shellcmd_sha256` (once the key for reusing orphan results, removed) is no longer written; readers accept and ignore it in older files.

### History record (`sls-history`)
One observation per line, every line enveloped, so files merge by concatenation. `at`, `run_id` (the worker's run), `worker`, `task_id`, `rule`, `version_hash`, `version_first_seen`, optional `factor_group`, `wildcards` and `params` (required, possibly empty, ordered `[name, value]` pairs), `threads`, optional `input_key`, `attempt` (≥ 1), `outcome` (`ok`, `time_limit`, `mem_limit`, `oom_killed`, `interrupted`, `error`), `wall_s`, `overhead_s`, `peak_rss_bytes`, `time_limit_s`, `mem_limit_bytes`, optional `slurm_job_id`, `host`, optional `constraint` (the run's Slurm `--constraint`, the job's `constraint` resource; printable ASCII without spaces; recorded, not a model factor), optional `worker_attempt` (≥ 2: the attempt within the worker after in-worker retries, Q9; absent: 1). Readers deduplicate by (`run_id`, `worker`, `task_id`, `worker_attempt`), keeping the first record (`dedup_history`).

How `sls-predict` reads the measurements (writers, P6, must record them so): `ok` — both exact; `time_limit` — time > max(`wall_s`, `time_limit_s`), memory > `peak_rss_bytes`; `mem_limit` — memory > max(`peak_rss_bytes`, `mem_limit_bytes`), time > `wall_s`; `oom_killed` (kernel kill, plan §3.4) — memory > max(peak, limit) only if `peak_rss_bytes` ≥ the run's own `mem_limit_bytes`, otherwise no memory information, and time > `wall_s`; `interrupted` — both above the measured values; `error` — not used (only `overhead_s` counts). So `mem_limit_bytes` must be the limit the run actually had, and `at` must be the time the run ended (a kill is resolved by a later successful run of the same cell).

### `compacted.json` (`sls-history-compacted`)
`rule`, `files` (names in `history/<rule>/`, no `/`), `obsolete` (earlier compacted files the next compaction deletes; disjoint from `files`), `written_at`, `written_by`. When `obsolete` is empty, `written_at` is the time of the last compaction that merged run files (`import-history` carries it over; 0 if there was none): compaction looks only at runs that ended after it, minus a day.

So that a crash cannot leak a compacted file, a compactor first updates the pointer to list the file it is about to write under `obsolete` (write + rename), then writes the file, then moves it to `files` in the next pointer update. A file that a crashed compactor left behind is thus always named in `obsolete` and deleted by the next compaction.

### `model.json` (`sls-model`)
`rule`, `fitted_at`, `n_records`, `model_token` (opaque), `model` (an object owned by `sls-predict`, P4). `sls-predict` writes `model` with a `layout` number (1) and refuses other layouts, inconsistent objects and diverged fits (a non-`empty` target with a parameter outside its target's plausible range, 1 µs to one year or 1 byte to 1 EiB, or not finite; plan §5.1) (`RuleModel::from_snapshot`); the object holds the kept columns, the level dictionaries, per target `mu`, `sigma2`, `tau2_v`, every block's τ², counts and effects, and the calibration residuals of the newest versions.

### Claim file (`sls-claim`)
Created with `O_EXCL` in heartbeat mode: `runs/<dead-id>.recovering.<n>` (`purpose` `recovery`, `target` the dead run's id, never the claimant itself) and the compaction claim in `history/<rule>/` (`purpose` `compaction`, `target` the rule). Fields: `purpose`, `target`, `claimant` (run id), `host`, `boot_id?`, `pid`, `pid_start_ticks`, `at`. A claim is stale when its claimant fails the liveness test, judged from these fields as for a run index header. Claims are numbered: a claimant creates the first `<n>` whose lower claims are all stale, with the complete content at once (a temporary file `link()`ed to the name, which fails if it exists); it unlinks its own claim when done. After taking its number it checks the others and gives its claim up if another is live: run claims check the higher numbers up to the first gap and stale ones stay; compaction claims list `.compacting.*`, yield to any other live claim, and the holder deletes the stale ones whose run has ended or is dead (a live run still releases its own). A claim that cannot be parsed counts as live while its mtime is less than 60 s old; an older one is skipped (by compaction claims also in the check after taking a number), never deleted. A holder unlinks its claim only if the file still has the inode it created. See [recovery.md](recovery.md).

### `plan --serve` protocol (`sls-plan-request`, `sls-plan-reply`)
JSON lines; every request has an `id` and gets exactly one reply with the same `id` (tag `op`). The first line of each stream is `hello` (types `HelloRequest`/`HelloReply`, the stream header) and carries `format`/`version`. A stream whose first line is not `hello` is a `format` error; `hello` is not a valid later line (`schema`).

| request | contents | reply |
|---|---|---|
| `hello` | `plugin_version`, absolute `state_dir`, `run_id`, `settings` (hold time, target, slack, shapes, caps, `fallback_tasks_per_worker` (Q6, 1 = off), quantiles, floors, calibration, Q4/Q5 options, cold start) | `hello {binary_version}` |
| `add` | `tasks[] {task_id, state: held\|submitting, features, flags, not_before?, packable_since?, escalated?}`; `features` ends with `constraint?` (the job's Slurm `--constraint`) | `add {predictions[]}` |
| `pools` | `pools[] {constraint, max_worker_mem_bytes, max_worker_overhead_bytes, shapes}` (distinct constraints): the memory caps of the tasks whose `features.constraint` is `constraint` (the largest node that satisfies it); they replace the `hello` settings' values for those tasks (packing and the limit caps), and a pool replaces an earlier one of its constraint (the held tasks of a changed pool are predicted again). Sent before the first `add` of a constraint and again after a co-process restart. Tasks without a constraint, or of a constraint without a pool, use the `hello` settings. An invalid pool is an `error` | `ack` |
| `update` | `task_id`, `flags`, `not_before?`, `escalated?` (replaces them) | `ack` |
| `remove` | `task_ids` | `ack` |
| `unblock` | `task_ids`: held tasks whose `blocked` flag is cleared (unknown ids are ignored); one line instead of one `update` each, for releases of many jobs at once | `ack` |
| `observe` | `records[]` (history records) | `ack` |
| `calibration` | `groups[] {rule, version_hash, factor_group?, state, sample, outstanding, started_at}` (replay; `outstanding` ⊆ `sample` are the sample tasks not collected yet) | `ack` |
| `pack` | `now`, `running {pending, running}`, `inbox_quiet` | `pack {workers[] {cores, mem_bytes, admission_cores, admission_mem_bytes, walltime_s, reason, tasks[] {task_id, time_limit_s, mem_limit_bytes, admission_mem_bytes, planned_time_s, order}, constraint?}, changed_predictions[], model_token, state_changes[]}` |
| `submitted` | `task_ids` | `ack` |
| `collected` | `task_ids`: collected tasks, whatever their outcome; sent for every collected task of **this run** (rule 5 counts collected sample tasks). Orphans of dead runs are reported only through `observe`, because task ids are not unique across runs. Optional `resampled[] {old_task_id, task_id}` (Sebastian, 2026-12-08): sample tasks among `task_ids` whose worker ended abnormally before they ran to an end; they are not collected, their re-held task (`task_id`, sent with `add` next) takes their place in the sample and `outstanding` | `ack` |
| `release` | `task_ids`, `not_before?` | `release {unknown}` |
| `predict` | `features`, `escalated?` | `predict {prediction}` |
| `shutdown` | | `ack` |

`escalated` (`Limits`): optional `time_limit_s`, `mem_limit_bytes` (whole MiB), and the bounds the run is known to exceed after its last limit hit, `time_exceeded_s` and `mem_exceeded_bytes` = max(the limit it hit, its wall time / peak); `sls_predict::Escalation` fills them. After a time escalation the planned time uses `time_exceeded_s`. The plugin also sends the limits of a re-held task's last attempt as floors (`time_limit_s`/`mem_limit_bytes` at least those limits, pilot S4): each limit is the max of these values and the current prediction, and a `time_limit_s` without `time_exceeded_s` does not raise the planned time.

`state_changes` (tag `change`) let the plugin keep its replay mirror without re-implementing the holding rules: `calibration_sampled {rule, version_hash, factor_group?, sample, started_at}`, `calibration_done {rule, version_hash, factor_group?, at}`, `packable_since {task_id, packable_since?}` (absent: no longer packable). The Python `ReplayMirror` applies them, tracks `outstanding` from the plugin's `collected` sends (`ReplayMirror.collected`) and `remove` sends (`ReplayMirror.removed`: a removed sample task is no longer outstanding, as in the co-process), and rebuilds the `calibration` replay request. The co-process also counts a held sample task that is blocked or whose `not_before` is more than `hold_time` away as collected; this follows from the replayed tasks themselves, so the mirror needs nothing for it.

A packed worker's `constraint` is that of all its tasks: tasks with different constraints never share a worker.

An `add` reply lists a prediction for every task the co-process accepted; a task it cannot plan (threads above `max_worker_cores`, or an invalid prediction) is left out, with an error naming it on stderr, and the plugin reports that job as failed.

After the `hello` exchange, a failed request gets `error {id?, message}` (`id` absent if the line was unreadable). A failed `hello` gets no reply line: the server reports it on stderr and exits non-zero. So the plugin validates its settings (with the same rules as the server) before it sends them. The memory settings (`shapes[].mem_bytes`, `max_worker_mem_bytes`, `mem_floor_bytes`, `default_mem_bytes`) are whole MiB. A `prediction` has `time_limit_s`, `mem_limit_bytes`, `planned_time_s`, `admission_mem_bytes`, `time` and `mem` (`{mean, median, sd_log}`), `cold_start`.

## Changing a format

1. Change the Rust type in `crates/sls-schema` and bump the format's version (after the first release).
2. Regenerate the schemas: `SLS_UPDATE_SCHEMAS=1 cargo test -p sls-schema --test schemas`.
3. Mirror the change in `formats.py`; `test_python_types_match_schemas` compares every field, type, optionality and order with the schemas.
4. Update the fixtures; both languages must accept the valid ones byte for byte and refuse the invalid ones with the same error kind. `test_rust_and_python_agree_on_random_cases` compares the Rust `check --json` with Python on randomly mutated fixture lines (it needs the binary: `SLS_BINARY=<path>`, or the installed wheel; CI's wheel job runs it).
