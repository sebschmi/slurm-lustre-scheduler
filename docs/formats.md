# Formats

Every file and stream that slurm-lustre-scheduler reads or writes (plan §2, §3). The **source of truth** is the generated JSON Schemas in [`schemas/`](../schemas), produced from the Rust types in `crates/sls-schema`; the Python mirror is `python/snakemake_executor_plugin_slurm_lustre/formats.py`. Golden fixtures are in [`schemas/fixtures/`](../schemas/fixtures).

`slurm-lustre-scheduler check <file>` detects the format of any of these files, validates it and prints a summary (exit status 0 valid, 1 invalid).

## Conventions

- **Envelope.** Every JSON document, and the first line of every JSONL file, starts with `"format"` and `"version"`. Readers refuse unknown formats and versions with an error of kind `format` or `version` (D17). Each format has its own version; all are 1. Until the first release, a format may still change without a version bump.
- **Strict.** Unknown fields, duplicate fields, wrong types, integers out of range of their Rust type, and unknown enum values are errors (`schema`). Cross-field rules are checked after parsing (`semantic`). The plugin and the binary come from one wheel and must have the same version, so writer and reader always agree, and strictness catches mistakes early. The only open object is `model` in `model.json`.
- **Units.** Memory and sizes in bytes (`*_bytes`, integer). Durations in seconds (`*_s`, floating point; walltimes are whole minutes). Time points in seconds since the Unix epoch, UTC (`at`, `*_at`, floating point). Counts are integers.
- **Optional fields** are left out when absent; readers also accept `null`.
- **Canonical form.** Compact JSON, fields in declaration order, map keys sorted, floats in Rust's shortest round-trip notation (`3.0`, `1e-7`, `0.00001`, `1e+16`). Rust and Python produce the same bytes (`to_canonical`).
- **Paths** are UTF-8 strings without NUL bytes.
- **Identifiers.**
  - run id: UTC start time and 64 random bits, `20261201T143005Z-0123456789abcdef` (W4);
  - worker name (= Slurm job name): `sls-<run-id>-<seq>`;
  - task id: `<snakemake jobid>-<try>`, try ≥ 1 counting the workers the plugin put the job into during the run;
  - Slurm job id: decimal.
- **Error kinds** (Rust `ErrorKind`, Python `FormatError.kind`): `json`, `format`, `version`, `schema`, `semantic`, `io`. The invalid fixtures are grouped by them.

## JSON lines

- Each line is written with **one `write()`** of the canonical JSON plus `\n`.
- **Torn lines.** A crash can leave a prefix of a line. A strict prefix of a JSON object is never valid JSON, so readers skip (and count) every line that is not JSON, and the bytes after the last `\n`. A line that is JSON but does not match its format is an error.
- **Appending after a torn line** (`append_line`): if the file does not end with `\n`, the write starts with `\n`, so a torn fragment never swallows the next line. This matters for files with several writers: `active.jsonl`, and a dead run's index, to which the recovering run appends.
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
| `sls-plan-request` | `plan --serve` stdin | `hello` (enveloped) + request lines | `sls-plan-request.schema.json` |
| `sls-plan-reply` | `plan --serve` stdout | `hello` (enveloped) + reply lines | `sls-plan-reply.schema.json` |

### `batch.json` (`sls-batch`)
What one worker runs; written by the plugin before `sbatch`, read once by the worker.
- `worker`: `name`, `seq`, `run_id`; `cores`, `mem_bytes` (`--mem`); `admission_cores` ≤ `cores` and `admission_mem_bytes` ≤ `mem_bytes` (the simulated peak, T4); `walltime_s` (whole minutes), `grace_s`, `term_lead_s`; `plugin_version`; `watchdog_interval_s`; optional `memory_events_path`; `fsync_interval_s`; `worker_creates_dirs` (Q1); `per_task_tmpdir`; `io_buffer_bytes`; optional `kill_delay_s` (SIGTERM → SIGKILL at a task's time limit, default 10), `term_lead_kill_delay_s` (at walltime − `term_lead_s`, default 15) and `sigterm_wait_s` (after a SIGTERM to the worker, default 20); the plugin normally leaves them out, tests scale them down.
- `tasks[]` (at least one; distinct `task_id`s and `order`s): `task_id`, `rule`, `kind` (`shell` | `fallback`), absolute `workdir`, `executable`, `argv0`, exactly one of `args` (the arguments after `argv0`) or `script_file` (the single argument), `env_set` (literal values), `env_unset`, optional `env_prepend` (`NAME → value`: the worker sets `NAME=<value>:<inherited value>`, or `NAME=<value>` if the inherited value is unset or empty; for a conda env's `{"PATH": "<env>/bin"}`; names disjoint from `env_set` and `env_unset`), (the worker itself always sets `TMPDIR`, `TMP`, `TEMP`, `TEMPDIR` and `SLS_TASK_ID`, after these; see [worker.md](worker.md)), `outputs[] {path, is_directory}`, `logs[]`, `threads` (1..=`admission_cores`), `mem_limit_bytes`, `admission_mem_bytes` (≤ the task's limit and ≤ the worker's admission memory; Q5), `time_limit_s` > 0, `planned_time_s`, `order` (admission order, smaller first).

### `manifest.jsonl` (`sls-manifest`)
The worker's result log. Header: `worker`, `run_id`, `seq`, optional `slurm_job_id`, `host`, `pid`, `started_at`. Event lines (tag `event`):
- `started {task_id, at, pid}`;
- `finished {task_id, at, outcome, exit_code?, signal?, wall_s, cpu_s, peak_rss_bytes, overhead_s}`; `outcome` is `ok` (requires `exit_code` 0), `time_limit`, `mem_limit`, `oom_killed`, `interrupted`, `error`, `error_sigkill`; at most one of `exit_code` and `signal`;
- `not_started {task_id, at, reason}` with `reason` `does_not_fit`, `walltime` or `stopping`;
- `interrupted {task_id, at, wall_s, cpu_s, peak_rss_bytes, overhead_s}` (measurements so far);
- `worker_done {at, reason}` with `reason` `completed`, `term_lead` or `sigterm`.

### `runs/active.jsonl` (`sls-active`)
Every line: `format`, `version`, `event` (`start` | `end`), `run_id`, `at`, and on an `end` written by a recovering run, `by`. Never compacted. `open_runs` gives the runs with a `start` and no `end`.

### Run index `runs/<run-id>.jsonl` (`sls-run-index`)
Header: `run_id`, `host`, optional `boot_id`, `pid`, `pid_start_ticks` (field 22 of `/proc/<pid>/stat`), `started_at`, `plugin_version`, `snakemake_version`, `liveness` (`flock` | `heartbeat`). Event lines (tag `event`), each with `at`:
`submitting {seq}`, `submitted {seq, slurm_job_id}`, `abandoned {seq}`, `collected {seq, run_id?}` (`run_id` for an adopted worker of another run), `cancelled`, `adopted {run_id, seq, slurm_job_id?}`, `alive`, `ended {recovered_by?}`.

### `runs/<run-id>/<seq>.tasks.json` (`sls-tasks`)
`run_id`, `seq`, `worker`, `tasks[]` (at least one): `task_id`, `rule`, `kind`, `outputs[]`, `logs[]`, `inputs[]` (all absolute), and `shellcmd_sha256` for `shell` tasks only.

### History record (`sls-history`)
One observation per line, every line enveloped, so files merge by concatenation. `at`, `run_id` (the worker's run), `worker`, `task_id`, `rule`, `version_hash`, `version_first_seen`, optional `factor_group`, `wildcards` and `params` (ordered `[name, value]` pairs), `threads`, optional `input_key`, `attempt` (≥ 1), `outcome` (`ok`, `time_limit`, `mem_limit`, `oom_killed`, `interrupted`, `error`), `wall_s`, `overhead_s`, `peak_rss_bytes`, `time_limit_s`, `mem_limit_bytes`, optional `slurm_job_id`, `host`. Readers deduplicate by (`run_id`, `worker`, `task_id`), keeping the first record (`dedup_history`).

### `compacted.json` (`sls-history-compacted`)
`rule`, `files` (names in `history/<rule>/`, no `/`), `written_at`, `written_by`.

### `model.json` (`sls-model`)
`rule`, `fitted_at`, `n_records`, `model_token` (opaque), `model` (an object owned by `sls-predict`, P4).

### `plan --serve` protocol (`sls-plan-request`, `sls-plan-reply`)
JSON lines; every request has an `id` and gets exactly one reply with the same `id` (tag `op`). The first request and its reply are `hello` and carry `format`/`version`.

| request | contents | reply |
|---|---|---|
| `hello` | `plugin_version`, `settings` (hold time, target, slack, shapes, caps, quantiles, floors, calibration, Q4/Q5 options, cold start) | `hello {binary_version}` |
| `add` | `tasks[] {task_id, state: held\|submitting, features, flags, not_before?, packable_since?, escalated?}` | `add {predictions[]}` |
| `update` | `task_id`, `flags`, `not_before?`, `escalated?` (replaces them) | `ack` |
| `remove` | `task_ids` | `ack` |
| `observe` | `records[]` (history records) | `ack` |
| `calibration` | `groups[] {rule, version_hash, factor_group?, state, sample, started_at}` (replay) | `ack` |
| `pack` | `now`, `running {pending, running}`, `inbox_quiet` | `pack {workers[] {cores, mem_bytes, admission_cores, admission_mem_bytes, walltime_s, reason, tasks[] {task_id, time_limit_s, mem_limit_bytes, admission_mem_bytes, planned_time_s, order}}, changed_predictions[], model_token}` |
| `submitted` | `task_ids` | `ack` |
| `release` | `task_ids`, `not_before?` | `release {unknown}` |
| `predict` | `features`, `escalated?` | `predict {prediction}` |
| `shutdown` | | `ack` |

A failed request gets `error {id?, message}` (`id` absent if the line was unreadable). A `prediction` has `time_limit_s`, `mem_limit_bytes`, `planned_time_s`, `admission_mem_bytes`, `time` and `mem` (`{mean, median, sd_log}`), `cold_start`.

## Changing a format

1. Change the Rust type in `crates/sls-schema` and bump the format's version (after the first release).
2. Regenerate the schemas: `SLS_UPDATE_SCHEMAS=1 cargo test -p sls-schema --test schemas`.
3. Mirror the change in `formats.py`; `test_python_types_match_schemas` compares every field, type, optionality and order with the schemas.
4. Update the fixtures; both languages must accept the valid ones byte for byte and refuse the invalid ones with the same error kind.
