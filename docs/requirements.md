# Requirements checklist

One row per requirement sentence of the design (#1) and per resolution D1–D22 of design review round 1 (#3), as required by the plan (`docs/plan.md` §7).

- **id:** `A` architecture, `W` worker, `T` what the worker runs per task, `F` fallback jobs, `H` holding, `C` conflicts, `G` go-dark, `P` prediction, `K` cluster facts, `D` design-review resolutions.
- **source:** the section of #1 or the D-id of #3.
- **part:** the part of the plan (`docs/plan.md` §6) that implements it.
- **test:** the test that covers it. Tests not yet written are in *italics* (planned name); written tests are in `code` with their file.
- **Q:** the open design question (#3, Q1–Q9) the row depends on. Rows with a Q use the recommended option as a provisional default (a setting where possible) and are not final until the question is answered.

Every part updates this file: it turns the planned test names of its rows into real tests. P8 reviews the whole list.

## Design (#1)

### Architecture

| id | requirement | source | part | test | Q |
|---|---|---|---|---|---|
| A1 | No master process: the plugin runs inside Snakemake's main process. | Architecture | P6 | *e2e `test_e2e_nothing_runs_after_exit`* | |
| A2 | The plugin collects ready jobs for a short time before submitting them. | Architecture | P5, P6 | *`test_hold_time_rule`* | |
| A3 | The plugin plans batches and submits each one with `sbatch`. | Architecture | P6 | *e2e `test_e2e_shell_rules_are_batched` (fewer sbatch calls than jobs)* | |
| A4 | The plugin polls `squeue`/`sacct` at a low rate. | Architecture | P6 | *`test_slurm_poll_is_rate_limited`* | |
| A5 | A worker's output directory is read only after its Slurm job has ended. | Architecture | P6 | *`test_worker_dir_not_read_before_gone_from_squeue`* | |
| A6 | After reading it, the plugin marks each job done or failed and requeues failures with larger limits. | Architecture | P6 | *e2e `test_e2e_limit_hit_is_retried_with_larger_limit`* | |
| A7 | When Snakemake exits, nothing keeps running. | Architecture | P6 | *e2e `test_e2e_ctrl_c_cancels_workers`* | |
| A8 | After a restart, the plugin finds finished but unread worker directories and collects them. | Architecture | P7 | *e2e `test_e2e_restart_collects_finished_workers`* | |
| A9 | The plugin is Python and only wraps one Rust binary, shipped in the plugin's wheel via maturin (`bindings = "bin"`). | Architecture | P0 | `test_installed_binary_matches_the_plugin` (tests/python/test_binary.py), CI job `wheel` | |
| A10 | `plan` does resource prediction, batch packing and retry decisions, JSON in and out. | Architecture | P4, P5 | *`test_plan_protocol_round_trip`* | |
| A11 | `run` is the worker that runs inside the Slurm job. | Architecture | P2 | *`worker_runs_batch` (crates/sls-worker)* | |
| A12 | Each task is the shell command Snakemake renders for the job. | Architecture | P6 | *`test_task_argv_is_rendered_shellcmd`* | |
| A13 | Output paths, per-run statistics files and single reruns (`-R`) stay as they are. | Architecture | P6 | *e2e `test_e2e_single_rerun`* | |
| A14 | Snakemake's `jobs:` limit has to be set high (documented). | Architecture | P8 | *doc review (user guide)* | |

### Worker

| id | requirement | source | part | test | Q |
|---|---|---|---|---|---|
| W1 | One Slurm job runs its batch file; it reads the batch file once and runs the tasks in parallel within its cores and memory. | Worker | P2 | *`parallel_admission_respects_cores_and_memory`* | Q5 |
| W2 | A memory and a time limit per task are enforced; a task that exceeds its limits is killed alone, the others keep running. | Worker | P2 | *`time_limit_kills_only_that_task`, `memory_watchdog_kills_only_the_hog`* | |
| W3 | Each worker has one private directory: batch file, append-only result manifest (status, time, peak RSS per task), one stdout/stderr file per task named by its Snakemake job id. | Worker | P1, P2 | *`worker_dir_layout`, `manifest_lines_are_complete`* | Q8 |
| W4 | Intermediate data goes into the worker directory; the worker does not use `/tmp` or `/dev/shm`. | Worker | P2 | *`no_tmp_use` (env check + strace-free path audit)* | |
| W5 | Task outputs and `log:` files stay separate at the per-run paths; nothing Snakemake needs is combined. | Worker | P2, P6 | *e2e `test_e2e_outputs_at_rule_paths`* | |
| W6 | Before the walltime ends, Slurm signals the worker, which records unfinished and interrupted tasks cleanly. | Worker | P2, P3 | *`sigusr1_records_interrupted_tasks`; fake Slurm `test_timeout_sends_signal`* | |
| W7 | No `srun` per task. | Worker | P6 | *`test_job_script_has_no_srun`* | |

### What the worker runs per task

| id | requirement | source | part | test | Q |
|---|---|---|---|---|---|
| T1 | The batch file carries per task the rendered `job.shellcmd`, outputs and logs with their `directory`/`update` flags, threads, conda environment and working directory. | Per task | P1, P6 | *`test_task_spec_fields`* | |
| T2 | The worker changes into the workflow's working directory. | Per task | P2 | *`task_runs_in_workdir`* | |
| T3 | The worker deletes the job's old outputs and log files (needed for `>>` appends). | Per task | P2 | *`prepare_deletes_old_outputs_and_logs`* | |
| T4 | The parent directories of outputs and logs are created (by the plugin before `sbatch`, provisionally). | Per task | P6 (P2 setting) | *`test_plugin_creates_output_parents`, `worker_creates_dirs_setting`* | Q1 |
| T5 | Environment: the job's conda env, `OMP/GOTO/OPENBLAS/MKL/VECLIB/NUMEXPR_NUM_THREADS` = threads, `TMPDIR/TMP/TEMP/TEMPDIR` = a folder in the worker directory. | Per task | P2, P6 | *`task_environment`, `test_conda_activation_env`* | |
| T6 | The worker runs `bash -c 'set -euo pipefail; <shellcmd>'` with stdout/stderr into the task's own files. | Per task | P2 | *`pipefail_failure_is_detected`* | Q8 |
| T7 | The worker records exit status, time and peak RSS in the manifest. | Per task | P2 | *`manifest_records_measurements`* | |
| T8 | Everything after the job stays with the main Snakemake process (output checks, `touch()`, empty logs, mtimes, metadata, `temp()` cleanup, deleting outputs on failure). | Per task | P6 | *e2e `test_e2e_touch_temp_and_failure_cleanup`* | |
| T9 | `{resources.tmpdir}` is replaced by the worker's tmpdir; `shell.prefix`/`suffix`/`executable` are applied by the plugin. | Per task | P6 | *`test_resources_tmpdir_rerendered`, `test_shell_prefix_suffix_executable`* | |
| T10 | Snakemake's own retries happen only if the plugin reports a failure; retries with larger limits come from the plugin. | Per task | P6 | *`test_error_reported_to_snakemake`, e2e `test_e2e_limit_hit_is_retried_with_larger_limit`* | |
| T11 | Undeclared writes are invisible to the conflict check (documented). | Per task | P8 | *doc review (user guide)* | |

### Jobs without a rendered command (fallback)

| id | requirement | source | part | test | Q |
|---|---|---|---|---|---|
| F1 | `run:`, `script:`, `notebook:`, `wrapper:`, `cwl:`, `benchmark:`, `shadow:` and group jobs use the stock Slurm plugin's command with one Snakemake level instead of two. | Fallback | P6 | *`test_fallback_argv`* | |
| F2 | Each fallback job gets its own Slurm job. | Fallback | P5, P6 | *`test_fallback_gets_own_worker`* | Q6 |
| F3 | A fallback job is a single-task worker with the same batch file, manifest, logs, limits, retries and conflict checks. | Fallback | P6 | *e2e `test_e2e_run_rule_fallback`* | |
| F4 | The first time a rule takes this path, one info message is logged. | Fallback | P6 | *`test_fallback_info_message_once_per_rule`* | |

### Holding ready jobs

| id | requirement | source | part | test | Q |
|---|---|---|---|---|---|
| H1 | Jobs from `run_jobs` are held in memory and submitted as soon as one of the rules below holds. | Holding | P5, P6 | *`test_held_jobs_not_submitted_before_a_rule_fires`* | |
| H2 | Rule 1: the held runs add up to about 1 h of predicted work across a worker's cores. | Holding | P5 | *`hold_rule_full_worker`* | Q4 |
| H3 | Rule 2: the oldest held run has waited the hold time (setting, default 30 s). | Holding | P0 (setting), P5 | `test_plan_defaults` (tests/python/test_settings.py); *`hold_rule_hold_time`* | |
| H4 | Rule 3: nothing more can arrive soon (no workers running, no further ready jobs). | Holding, D12 | P6 | *`test_hold_rule_nothing_more_can_arrive`* | |
| H5 | Rule 4: a run predicted to take longer than about 1 h is submitted at once in its own worker. | Holding | P5 | *`hold_rule_long_run_own_worker`* | |
| H6 | Each submission packs all held runs into as few workers as possible. | Holding | P5 | *`packing_uses_few_workers` (property test)* | |
| H7 | Holding is checked in `check_active_jobs`, with no extra thread. | Holding | P6 | *`test_no_extra_threads`* | |
| H8 | Held jobs live only in memory; once submitted, the batch file is the durable record. | Holding | P6, P7 | *e2e `test_e2e_restart_reschedules_held_jobs`* | |
| H9 | Per submitted worker, one info message: Slurm job id, number of runs, cores, memory, time limit and the triggering rule. | Holding | P6 | *`test_submit_info_message`* | |
| H10 | While holding, one info message with the number of held jobs and how long the plugin intends to wait. | Holding | P6 | *`test_hold_info_message_once_per_episode`* | |
| H11 | Otherwise info messages stay few (limit retry, new code version, run too large for ukko, directory conflict). | Holding | P6 | *`test_logging_policy`* | |

### No conflicting jobs at the same time

| id | requirement | source | part | test | Q |
|---|---|---|---|---|---|
| C1 | No two conflicting jobs are in the scheduler (held, submitted or running, until their worker is collected). | Conflicts | P6 | *`test_conflicting_jobs_never_in_flight_together`* | Q2 |
| C2 | Write–write: two jobs that write into the same directory conflict. | Conflicts | P6 | *`test_conflict_write_write`* | Q2 |
| C3 | Read–write: a job that reads from a directory another job writes to conflicts. | Conflicts | P6 | *`test_conflict_read_write`* | Q2 |
| C4 | Creating output directories at the same time is allowed. | Conflicts | P6 | *`test_mkdir_of_parents_is_not_a_conflict`* | Q1 |
| C5 | Write dirs: the parent of each output and log, and each `directory()` output with everything below; read dirs: the parent of each input; a map dir → jobs. | Conflicts | P6 | *`test_conflict_dirs_of_a_job`, `test_directory_output_is_a_subtree`* | |
| C6 | A conflicting new job stays held until the conflicting job's worker is collected, then it is scheduled normally. | Conflicts | P6 | *`test_blocked_job_released_after_collection`* | |
| C7 | This cannot deadlock: a held job waits only for jobs already submitted. | Conflicts | P6 | *`test_conflict_check_never_deadlocks` (property test)* | |
| C8 | Only what the Snakefile declares is visible (documented). | Conflicts | P8 | *doc review (user guide)* | |
| C9 | A conflict is reported with one warning and does not stop the workflow. | Conflicts | P6 | *`test_conflict_warning_once_per_pair`* | |
| C10 | `shutdown()` prints a summary (pairs, shared directory, kind); the exit status is unchanged. | Conflicts | P6 | *`test_shutdown_conflict_summary`* | |
| C11 | Reporting is optional; preventing the conflict is not. | Conflicts | P6 | *covered by C1* | |

### Workers go dark

| id | requirement | source | part | test | Q |
|---|---|---|---|---|---|
| G1 | While a worker runs, nobody reads or polls its directory; the plugin learns of its end from Slurm only, then reads the directory once. | Go dark | P6 | *`test_worker_dir_not_read_before_gone_from_squeue`* | |
| G2 | Nothing polls, lists or creates entries in shared directories. | Go dark | P6, P7 | *`test_no_directory_listing` (os.listdir/scandir forbidden in plugin code paths)* | Q1 |

### Resource prediction

| id | requirement | source | part | test | Q |
|---|---|---|---|---|---|
| P1 | log(time) and log(peak memory) are predicted per run as parameter part + input part + code-version factor, with uncertainty. | Prediction | P4 | *`parity_with_hier_gauss` (fixtures from sls-predict-eval)* | |
| P2 | The parameter part is learned across all runs, so unseen parameter sets get an estimate. | Prediction | P4 | *`unseen_parameter_set_gets_estimate`* | |
| P3 | The input part is shrunk toward the mean while an input has little data; new inputs get the mean with the input-level uncertainty as margin. | Prediction | P4 | *`new_input_gets_mean_and_wider_interval`* | |
| P4 | The code-version factor starts at 1 with high uncertainty and is calibrated from the first finished runs of a new version. | Prediction | P4 | *`version_factor_calibration`* | Q3 |
| P5 | The request is a high quantile of the predicted range, wider for new inputs, unseen parameter sets and fresh versions. | Prediction | P4 | *`interval_wider_for_unseen_levels`* | |
| P6 | Exact history is not a separate rule, only the strongest evidence in the same model. | Prediction | P4 | *covered by `parity_with_hier_gauss`* | |
| P7 | Kill limits: time 0.99 and memory 0.8 quantiles, floors 60 s / 0.25 GB, caps. | Prediction | P0 (settings), P4 | `test_plan_defaults` (tests/python/test_settings.py); *`limits_quantiles_floors_caps`* | |
| P8 | Workers are planned with expected time and memory, not the limits. | Prediction | P5 | *`packing_uses_planned_values_not_limits`* | Q4, Q5 |
| P9 | The worker time limit is the planned time plus slack; if it runs out, unfinished runs are resubmitted without counting as failures. | Prediction | P5, P6 | *`walltime_is_makespan_times_slack_plus_extra`; e2e `test_e2e_walltime_interruption`* | |
| P10 | On failure only the failed limit is doubled, using the peak the failed attempt reached. | Prediction | P4 | *`escalate_only_the_failed_limit`* | |
| P11 | The model has all pairwise parameter interactions, fitted as shrunk group means by backfitting, without an ML crate. | Prediction | P4 | *`pairwise_terms_fitted`; dependency review* | |
| P12 | About 20 random first runs calibrate a new version (no special diverse batch). | Prediction | P5 | *`calibration_hold_submits_random_runs_first`* | Q3 |
| P13 | The version margin includes the spread of the calibration residuals, not only their mean. | Prediction | P4 | *`version_margin_includes_residual_spread`* | |
| P14 | Per run the scheduler records the binary hash, parameters, input, measured time and peak RSS, and for failed attempts the limit (censored). | Prediction | P7 | *`test_history_record_fields`* | |

### Cluster facts (turso)

| id | requirement | source | part | test | Q |
|---|---|---|---|---|---|
| K1 | Workers stay under 12 h (default-QOS preemption). | Cluster facts | P0 (setting), P5 | `test_plan_defaults` (`max_walltime` = 41400 s); *`walltime_cap`* | Q7 |
| K2 | Each task's status comes from the worker's manifest, never from sacct. | Cluster facts | P6 | *`test_outcome_from_manifest_not_sacct`* | |
| K3 | Every worker is submitted with `--constraint="ukko&c"`. | Cluster facts | P0 (setting), P6 | `test_plan_defaults` (`constraint`); *`test_job_script_sbatch_options`* | |
| K4 | A worker requests at most about 500 GB; runs that need more are reported, not moved to other nodes. | Cluster facts | P5 | *`runs_over_the_caps_are_reported`* | |
| K5 | Workers are filled up to about 1 h of predicted work (backfill); longer runs get their own worker. | Cluster facts | P5 | *covered by H2, H5* | |
| K6 | Medium workers (16–32 CPUs, 64–128 GB) by default. | Cluster facts | P0 (settings), P5 | `test_plan_defaults` (16 cores / 64 GB); *`default_worker_shape`* | |

## Design review resolutions (#3)

| id | requirement (resolution) | source | part | test | Q |
|---|---|---|---|---|---|
| D1 | Durable append-only worker index; on start `squeue` the uncollected workers; live orphans block overlapping jobs; finished orphans are matched by (outputs, shellcmd hash); `cancel_jobs` scancels every uncollected worker. | D1 | P6, P7 | *`test_index_round_trip`, e2e `test_e2e_restart_live_orphan_blocks`, `test_e2e_restart_finished_orphan_matched`, `test_cancel_uses_index`* | |
| D2 | `report_job_submission` is called when a job is packed, before `sbatch`; held jobs are not reported; sbatch failures re-hold, after N failures error. | D2 | P6 | *`test_submission_reported_before_sbatch`, `test_sbatch_failures_rehold_then_error`* | |
| D3 | An interruption is a censored observation; no task starts whose mean exceeds the remaining walltime minus grace; after 2 interruptions own worker; capped (default 3), then error. | D3 | P2, P4, P6 | *`admission_respects_remaining_walltime`, `interruption_is_censored`, `test_interruption_escalation_and_cap`* | |
| D4 | Plan with mean or median: setting `plan_time_statistic` (default mean). | D4 | P0 (setting), P5 | `test_plan_defaults`, `test_provisional_settings_name_their_question` (tests/python/test_settings.py); *`plan_time_statistic_setting`* | Q4 |
| D5 | RSS watchdog over each task's process group, raised `oom_score_adj` for tasks, kernel OOM told apart via `memory.events` (not escalated), peak = max(tree sum, ru_maxrss); delegation probe in the cluster test plan. | D5 | P2, P8 | *`memory_watchdog_kills_group`, `oom_kill_not_escalated`, `peak_is_max_of_sampled_and_rusage`* | Q5 |
| D6 | The local-rule limitation is documented; the end-of-run summary lists possible conflicts with local jobs from the DAG. | D6 | P6, P8 | *`test_summary_lists_possible_local_conflicts`* | |
| D7 | Per-rule config (`input_wildcards`, `version_inputs`, `version_factor_by`), JSONL history, persistent `plan --serve` with incremental updates, Tobit censoring, cold start from declared resources, caps, per-task overhead. | D7 | P0 (settings), P4, P7 | `test_parse_rule_map`, `test_parse_settings_parses_rule_maps` (tests/python/test_settings.py); *`censored_imputation`, `cold_start_from_declared_resources`, `incremental_observe`* | |
| D8 | A limit hit is only a worker kill or a kernel OOM victim; other non-zero exits are errors; limit retries capped (default 5) and clamped; rules rendering `{resources.*}`/`{attempt}` get one warning and their limit hits go to Snakemake. | D8 | P6 | *`test_limit_hit_classification`, `test_limit_retries_capped`, `test_resources_in_command_warns_and_defers_to_snakemake`* | |
| D9 | `--no-requeue`; walltime capped below 12 h; SIGTERM treated like the walltime signal; every end state reads the manifest, missing end lines count as interrupted. | D9 | P2, P6 | *`sigterm_like_walltime_signal`, `test_missing_end_line_is_interrupted`* | Q7 |
| D10 | `run:` fallback volume (`compare_ts`): optional sequential batching of fallback tasks (`fallback_tasks_per_worker`, default 1 = off). | D10 | P0 (setting), P6 | `test_plan_defaults`; *`test_fallback_sequential_batching`* | Q6 |
| D11 | One lock over the plugin state; everything in `check_active_jobs` is caught; repeated failure cancels and raises; a just-reported job is never yielded twice. | D11 | P6 | *`test_cycle_exceptions_are_caught`, `test_repeated_cycle_errors_cancel_and_raise`, `test_reported_job_not_yielded`* | |
| D12 | Rule 3 = no worker queued or running and no new job in the last status interval; the docs recommend raising `--max-jobs-per-timespan` and `jobs:`. | D12 | P6, P8 | *`test_hold_rule_nothing_more_can_arrive`; doc review* | |
| D13 | Conda activation is precomputed once per env (PATH, CONDA_PREFIX, CONDA_DEFAULT_ENV, unset PYTHONPATH/R_LIBS/PERLLIB/PERL5LIB). | D13 | P6 | *`test_conda_activation_env`* | |
| D14 | Main-process throughput is measured in the pilot; docs mention `--drop-metadata` and `latency-wait`. | D14 | P8 | *cluster test plan; doc review* | |
| D15 | Static-packing simulation on the evaluation dataset (blocked core-hours vs. the hand tables). | D15 | P5 | *simulation report (bench/)* | |
| D16 | argv `[bash, -c, text]` with argv[0] `/bin/sh`; commands over 64 KiB go to a file; `{resources.tmpdir}` is re-rendered with the task's tmp dir. | D16 | P2, P6 | *`argv0_is_bin_sh`, `long_command_goes_to_script_file`, `test_resources_tmpdir_rerendered`* | |
| D17 | One wheel with the Python package and the binary (maturin); the plugin passes the absolute binary path; every file has `format` + `version`, unknown versions are refused. | D17 | P0, P1 | `test_installed_binary_matches_the_plugin`, `test_finds_the_binary_in_the_scripts_dir`, `test_version_mismatch` (tests/python/test_binary.py), CI job `wheel`, `only_the_current_version_is_supported` (crates/sls-schema); *`reject_unknown_version` (Rust + Python)* | |
| D18 | Per-task stdout/stderr and tmp dirs lazy or removed when empty; worker dir deleted after collection unless a task failed; `keep_worker_dirs` setting. | D18 | P0 (settings), P2, P6 | `test_plan_defaults`; *`empty_task_files_removed`, `test_worker_dir_retention`* | Q8 |
| D19 | One `squeue --me` per poll; gone from squeue = ended; one batched `sacct` per collection for diagnostics; a pending reason is never a failure. | D19 | P6 | *`test_one_squeue_per_poll`, `test_pending_reason_is_not_a_failure`, `test_sacct_batched_for_diagnostics`* | |
| D20 | A worker has at least the largest task's threads; > 128 threads or GPU resources are refused; the 1 h target includes the slack; profile slurm settings are ignored with a warning. | D20 | P5, P6 | *`worker_cores_at_least_largest_threads`, `test_gpu_and_oversized_jobs_refused`, `test_profile_slurm_settings_ignored_with_warning`* | |
| D21 | Pin `snakemake>=9.27,<10` and run a start-up self-test of the internals used. | D21 | P0 | `test_fake_objects_pass`, `test_missing_job_attributes_are_all_reported`, `test_real_snakemake_classes_pass` (tests/python/test_selftest.py), `test_executor_starts_and_refuses_to_run_jobs` (tests/python/test_smoke.py) | |
| D22 | When Snakemake stops scheduling after an error (without keep-going), the plugin stops submitting and reports its held jobs as errors. | D22 | P0 (self-test of the attributes), P6 | `test_scheduler_attributes` (tests/python/test_selftest.py); *e2e `test_e2e_error_without_keep_going_reports_held_jobs`* | |

## Open questions (#3) and their provisional settings

| Q | provisional default | setting(s) | blocks |
|---|---|---|---|
| Q1 | the plugin creates output/log parent dirs before `sbatch` | `worker_creates_dirs` (default false) | P2 prepare, P6 submit |
| Q2 | keep the directory rule, exclude self-pairs, per-rule opt-out | `shared_dirs_ok` | P6 conflicts |
| Q3 | calibration hold of 20 random runs, max wait 20 min | `calibration_runs`, `calibration_max_wait` | P5 |
| Q4 | plan with the mean | `plan_time_statistic` (default mean) | P5 |
| Q5 | admit by kill limits; `--mem` from the kill limits | `admission_memory` (default limit) | P2, P5 |
| Q6 | fallback jobs one per worker; optional sequential batching | `fallback_tasks_per_worker` (default 1) | defaults, docs |
| Q7 | cap at 11 h 30 min, report longer runs | `max_walltime` (default 41400 s) | defaults, docs |
| Q8 | per-task stdout/stderr, empty ones deleted | `keep_empty_task_files` (default false) | P2, P6 |
| Q9 | the worker does not retry killed tasks itself | none (not implemented) | — |
