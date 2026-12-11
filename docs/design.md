# Design: plugin-driven batching, Rust worker, learned resource prediction

> Copied from issue [#1](https://github.com/sebschmi/slurm-lustre-scheduler/issues/1), where the design was written and reviewed (design review: #3; plan reviews: #4–#10). This file is now the reference; the implementation plan is [plan.md](plan.md), the requirement checklists are in [requirements/](requirements/).

The design as agreed (version of 2026-12-01, with the owner decisions from the design review). Background, measurements and alternatives are in sebschmi/template-switch-experiments#8.

## Architecture
- **No master process.** The Snakemake executor plugin runs inside Snakemake's main process, which lives for the whole pipeline anyway. The plugin:
  - collects ready jobs for a short time;
  - plans batches and submits each one with `sbatch`;
  - polls `squeue`/`sacct` at a low rate;
  - reads a worker's output directory only after that worker's Slurm job has ended. It then marks each Snakemake job done or failed and requeues failures with larger limits.

  When Snakemake exits normally or is interrupted, the plugin cancels its workers. If it dies without that, workers may keep running; after a restart the plugin finds them through its worker index, waits for running ones and collects finished ones for their history records. It never reports a job as done without running it: Snakemake decides what to rerun (Sebastian, 2026-12-07: "we shouldn't do our own rerun avoidance. That's snakemake's job."). If this can be done without much effort, a restart should not need `--rerun-incomplete` (see I2 below).
- **Rust core, thin Python.** The plugin must be Python, but it only wraps one Rust binary, shipped in the plugin's wheel via maturin (`bindings = "bin"`):
  - `plan`: resource prediction, batch packing and retry decisions. JSON in and out, called by the plugin.
  - `run`: the worker that runs inside the Slurm job.
- **Snakemake integration:** each task is the shell command Snakemake renders for the job. Output paths, per-run statistics files and single reruns (`-R`) stay as they are. Snakemake's `jobs:` limit has to be set high, because each batched job counts.

## Worker
- One Slurm job runs its batch file. It reads the batch file once and runs the tasks in parallel within its cores and memory.
- It enforces a memory and a time limit per task. A task that exceeds its limits is killed alone; the other tasks keep running.
- Each worker has one private directory: the batch file, an append-only result manifest (status, measured time and peak RSS per task), and one append-only stdout/stderr stream for the whole worker, with each task's byte offsets in the manifest (Q8). Failed tasks get their part split into per-task stdout/stderr files, named by the Snakemake job id; a setting does this for all tasks. Files are never deleted for being empty. Jobs that need their stdout or stderr redirect it into declared output files themselves; the streams are only for debugging. One TMPDIR per worker (`<worker dir>/tmp/`, I3). It does not use `/tmp` or `/dev/shm`.
- Task outputs and `log:` files stay separate, at the per-run paths the rendered command writes, exactly as today. Nothing Snakemake needs is ever combined, so reuse and reruns of single runs keep working.
- Before the walltime ends, Slurm signals the worker, which then stops starting new tasks. Tasks still running are terminated shortly (about 45 s) before the end and recorded as interrupted; tasks never started are recorded as unfinished.
- A task killed at its time or memory limit is retried by the worker itself, with only that limit doubled, when the doubled limit fits the worker (its admission memory, cores and remaining walltime); otherwise, and after a kernel OOM kill, the retry comes from `plan` in a later round (Q9, revisited after pilot S7, Sebastian 2026-12-10: "Retries because of hitting resource limits can be handled in the worker."; plan §3.3 step 7a).
- No `srun` per task: every step is a row in the accounting DB on turso.

## What the worker runs per task
Details and source references (Snakemake 9.27.1): `/abga/work/sebschmi/agent/tasks/sls-task-exec/report.md` on dx3.

**`shell:` rules (all bulk rules of template-switch-experiments):** the plugin receives the real Snakemake `Job` objects in `run_jobs`; `job.shellcmd` is the fully rendered command, the same one Snakemake records in its metadata. The batch file carries it with the outputs and logs (and their `directory`/`update` flags), threads, conda environment and working directory. Per task the worker:
1. changes into the workflow's working directory;
2. deletes the job's old outputs and log files (what Snakemake's `Job.prepare()` does in the job; `fpa_scan` appends with `>>`, so the deletion is needed). Their parent directories are created by the plugin in the main process before `sbatch` (Q1), so workers never create entries in shared directories;
3. sets up the environment: the job's conda environment, `OMP/GOTO/OPENBLAS/MKL/VECLIB/NUMEXPR_NUM_THREADS` = threads, `TMPDIR/TMP/TEMP/TEMPDIR` = the worker's tmp folder;
4. runs `bash -c 'set -euo pipefail; <shellcmd>'` with stdout/stderr into the worker's streams (`pipefail` is required: otherwise a failing `tsalign … | tee` counts as success);
5. records exit status, time and peak RSS in the manifest.

**Everything after the job stays with the main Snakemake process**, as in standard remote execution: output existence checks, `touch()` markers, empty logs, mtimes, metadata, `temp()` cleanup, deleting outputs on failure. Nothing is lost.

**Differences from standard execution:**
- Standard execution starts Snakemake twice per job (the Slurm job and the job step). Each start reads the Snakefile and config, creates the `.snakemake/` folders, calls `conda info` and creates/deletes an incomplete marker, all on Lustre. For `shell:` jobs this disappears.
- Snakemake's own retries happen only if the plugin reports a failure; retries with larger limits come from the plugin.
- `{resources.tmpdir}` is not rendered in the main process; the worker's tmpdir replaces it. `shell.prefix`/`suffix`/`executable` in the Snakefile are applied by the plugin.
- Undeclared writes (tsalign's `mkdir -p '{params.cache_dir}'`, tsalign_preprocess's cache folder) are invisible to the conflict check.

**Jobs without a rendered command** (`run:`, `script:`, `notebook:`, `wrapper:`, `cwl:`, `benchmark:`, `shadow:`, group jobs; in this pipeline only `compare_ts` and `compute_statistics_*`): the plugin uses the command the standard Slurm plugin would run (a Snakemake call that runs this one job), but with one Snakemake level instead of two. Each such job gets **its own Slurm job**, because a Snakemake started inside a job writes to the shared `.snakemake/` folders, and several in parallel would bring back that traffic. For the plugin it is just a worker with a single task: the same batch file, manifest, log files, limits, retries and conflict checks. So every rule type is supported. A plugin setting (default off) lets one worker run several such jobs one after another, one inner Snakemake at a time (Q6). For template-switch-experiments, `compare_ts` (~5,800 jobs per run) should become a local or `shell:` rule instead. The first time a rule takes this path, the plugin logs one info message ("rule X has no shell command, so its jobs run through Snakemake, one per Slurm job").

### As implemented (main 80dba93)
The research behind this section (what standard remote execution runs per job, with Snakemake source references) was done on dx3 before the plan; the rules the code follows are [plan.md](plan.md) §3.2 (building a task), §3.3 and [worker.md](worker.md) (the worker), §3.4 (collection). Each point above, and where the implementation differs:

| point | implementation |
|---|---|
| shell task or fallback | A job is a shell task when it has a rendered `shell:` command and none of these applies: group job, `shadow`, `benchmark:`, a container, environment modules, `pipe()`/`service()`/`update()`/`protected()` outputs, storage-plugin IO, an un-renderable `<TBD>`. All others are fallback tasks (`_fallback_reason` in [taskbuild.py](../python/snakemake_executor_plugin_slurm_lustre/taskbuild.py)). So containers, environment modules, `update`/`protected` and storage IO also go the fallback way instead of being handled in the worker. The info message is "jobs of rule X run an inner Snakemake in their worker (fallback), because …". |
| the command | As `shell()` builds it: the Snakefile's `shell.prefix`, or `set -euo pipefail; ` for bash without one; `shell.suffix`; the executable is the `shell_exec` resource or `shell.executable`, started with `argv[0]` = `/bin/sh` as CPython's `Popen(shell=True)` does; a command over 64 KiB goes into a script file in the worker directory. |
| conda | The activation is computed once per environment in the main process: the worker prepends `<env>/bin` to `PATH` and sets `CONDA_PREFIX`, `CONDA_DEFAULT_ENV`, `CONDA_SHLVL`; `PYTHONPATH`, `R_LIBS`, `PERLLIB`, `PERL5LIB` are unset as Snakemake does. An environment with `etc/conda/activate.d` scripts, or a named or external one, keeps Snakemake's `source <base>/bin/activate '<env>'; ` prefix (one info message per environment). |
| `{resources.tmpdir}` | Not refused: the command is rendered again with a sentinel for `resources.tmpdir`, which is replaced by the worker's tmp dir at packing time. A `<TBD>` that remains sends the job to the fallback. |
| `Job.prepare()` replacement | The plugin creates the output and log parent directories in the main process before `sbatch` (Q1). The worker deletes the old outputs (`rm -rf` for `directory()` outputs) and logs on a helper thread; that time is the task's `overhead_s`. A non-empty directory where a file output is expected is an error. Snakemake's input wait (`--latency-wait`) is not repeated in the worker. |
| environment | The worker's own environment plus the conda variables, `OMP/GOTO/OPENBLAS/MKL/VECLIB/NUMEXPR_NUM_THREADS` = threads, `TMPDIR/TMP/TEMP/TEMPDIR` = the worker's `tmp/` (or `tmp/<task>/` with `per_task_tmpdir`), and `SLS_TASK_ID` (the watchdog uses it to find a task's reparented processes). |
| after the job | The plugin calls `report_job_submission` per job when its worker is submitted (Snakemake's incomplete marker), and after collecting the worker `report_job_success` or `report_job_error` per task from the manifest. Snakemake then does everything after the job as in standard remote execution. |
| retries | A time or memory limit hit is retried with only that limit doubled: by the worker itself when the doubled limit fits it (Q9, revisited after pilot S7, #47), otherwise by `plan` in a later worker. Snakemake's own `--retries` apply only to rules that render `{resources.*}` or `{attempt}` into their command: their limit hits are reported to Snakemake (D8). |
| fallback tasks | The task is `bash -c <format_job_exec(job)>` with `--cores <threads>`: Snakemake's standard job command, one level, run by the local executor inside the worker, with the same batch file, manifest, limits, retries and conflict checks. One job per worker by default (`fallback_tasks_per_worker` = 1, Q6). The inner Snakemake needs the plugin's Python interpreter on the compute nodes: the plugin warns at start-up when it lies in a system directory of the login node (pilot S4, P12 X3). |
| undeclared writes | Still invisible to the conflict check, as above. |

On turso, pilot S4 ran a `run:` job as a fallback task, and the outputs of S6 (144 files) and S7 (137 files) were identical to runs with the stock Slurm plugin (#28, [benchmarks.md](benchmarks.md#real-cluster-the-turso-pilot-28)).

## Holding ready jobs
Snakemake hands the plugin each round's newly ready jobs as one list (`run_jobs`). The plugin holds them in memory and submits what it holds as soon as one of these is true:
1. **Enough for a full worker:** the held runs add up to about 1 h of predicted work across a worker's cores.
2. **The oldest held run has waited the hold time.** This is a plugin setting, default **30 s**.
3. **Nothing more can arrive soon:** no workers are running and Snakemake has no further ready jobs, for example at the end of the pipeline or in a narrow part of the DAG.
4. **A run is predicted to take longer than about 1 h:** it is submitted at once in its own worker.
5. **Calibration of a new code version (Q3):** when a (rule, version) has fewer than 20 measured runs, 20 random runs are submitted first in short workers that run them in one wave, each at most the normal worker size (Sebastian, 2026-12-08). The rest of that rule/version is held until they are collected, or at most 20 min (setting). A sample run that did not run to an end because its worker ended abnormally is run again and waited for (Sebastian, 2026-12-08).

Each submission by rules 1–3 packs all held runs into as few workers as possible. A long run (rule 4) or a calibration sample (rule 5) is submitted on its own and does not flush the other held runs (I1). Holding is checked in the regular status check (`check_active_jobs`), so there is no extra thread. Held jobs live only in memory: if Snakemake dies before they are submitted, it schedules them again on restart. Once submitted, the batch file in the worker's directory is the durable record.

Whenever it submits a worker, the plugin logs an info message: the worker's Slurm job id, number of runs, cores, memory and time limit, and which rule triggered the submission (full worker, hold time reached, nothing more to wait for, or a long run).

While it holds jobs, the plugin logs an info message with the number of held jobs and how long it intends to wait (for example "holding 12 jobs for up to 30 s to fill a worker"), so the user does not think it got stuck.

Otherwise the plugin keeps info messages few. It adds one only when something is worth knowing, for example: a run hit its limit and is retried with a larger one, a new code version was detected and its factor calibrated, a run needs more memory than an ukko node has, or a directory conflict was found.

## No conflicting jobs at the same time
The pipeline gives every job its own private output directory, which only the jobs depending on it read. The plugin enforces that no two jobs in the scheduler conflict, meaning held, submitted or running, until their worker has been collected:
- **write–write:** two jobs that write into the same directory;
- **read–write:** a job that reads from a directory that another job writes to.

Output directories are created by the plugin before submission (Q1). Everything the job's command itself does must not conflict. A job never conflicts with itself (tsalign reads `ari_window.txt` from its own output directory).

The rule is strict, with no per-rule opt-out (Q2): layouts where many jobs write into one directory, such as `logs/{rule}/{sample}.log` or a flat `results/{sample}.x`, are forbidden on Lustre, and the plugin serializes them.

**Bookkeeping, in memory in the plugin:** for each job, the plugin takes the write directories (the parent directory of each output and log file; for `directory()` outputs, the directory itself and everything below it) and the read directories (the parent directory of each input file). It keeps a map from directory to the jobs in the scheduler that write or read it.
- A new job that conflicts with a job already in the scheduler is not packed into a worker. It stays held until the conflicting job's worker has been collected, then it is scheduled normally. No two conflicting jobs ever run at the same time, also not in different workers.
- This cannot deadlock: a held job waits only for jobs that are already submitted, and those finish on their own.
- Only what the Snakefile declares is visible: files a command reads or writes without declaring them cannot be checked.
- Local rules run in the main process and are not seen by the plugin; conflicts with them cannot be prevented (e.g. `generate_named_sequence_pair` writes into the directory every tsalign job reads).

**Reporting:** a conflict is a design error of the pipeline, so it is reported but does not stop the workflow.
- When it occurs, the plugin logs one warning through Snakemake's logger.
- At the end of the workflow, the plugin's `shutdown()` (which Snakemake calls when the workflow ends) prints a summary: the conflicting job pairs, the shared directory and the kind of conflict. Snakemake is not killed and the exit status is unchanged.
- The reporting is optional; preventing the conflict is not.

## Technical requirement: workers go dark
- While a worker runs, nobody reads its directory or polls files in it. The plugin learns that it has finished from Slurm only, then reads the directory once.
- Nothing polls, lists or creates entries in shared directories, so Lustre never has to wait on a directory lock.

## Resource prediction
Predict log(time) and log(peak memory) per run as a sum of four parts:
1. **Parameter part:** learned across all runs, so that parameter sets never run before still get an estimate.
2. **Input part:** a per-input difficulty, shrunk toward the mean while the input has little data. Averaging on log scale gives roughly the median, so the rare huge runs don't skew it; new inputs get that estimate.
3. **Code-version factor:** a multiplicative factor per code version. It starts at 1 with high uncertainty and is calibrated from the first finished runs of the new version, optionally from a small, diverse calibration batch run first.
4. **Uncertainty:** the request is a high percentile of the predicted range. That range is wider for new inputs, unseen parameter sets and fresh code versions, and much wider for a parameter value never seen (Sebastian, 2026-12-08: variance at least 2.5 in log time, 1.0 in log memory).

Exact history (the same parameters and input as an earlier run) is not a separate rule; it is the strongest evidence in the same model.

**Two different uses of the prediction:**
- **Kill limit per run:** the high quantiles below (time 0.99, memory 0.8). A run that finishes early frees its slot at once, so a generous time limit costs almost nothing; only a run that hits its limit wastes resources.
- **Planning a worker:** fill workers using the expected (mean, exp(μ + sd²/2)) time, not the limits; otherwise each worker would hold far too little work. The sum of many skewed runtimes is close to the sum of their means, so median planning would overfill workers (Q4). The median is used only for ordering.
- **Worker memory (Q5):** the worker starts a task only if the kill limits (0.8 quantile) of all tasks running at the same time fit into the job's memory, and `--mem` is sized from those kill limits.
- **Runs per worker (Q10):** at most 2000 (setting), so that losing or collecting one worker stays cheap. The worker's Slurm time limit is the planned time plus some slack. If it runs out first, Slurm signals the worker, which records its unfinished runs, and the plugin resubmits them in the next round without counting it as a failure.

**On failure:** double only the limit that failed (×2), using the peak the failed attempt reached. Never jump to the declared resources (often far too high); keep doubling, without a retry limit by default, up to what the cluster gives a single job (plan §5.4; Sebastian, 2026-12-10, after pilot S7). In the evaluation, ×4 or a jump to a high percentile cut retries (57–66 instead of 78 per 1000 runs) but blocked 5–8 % more core-hours.

**Which model (decided by the offline evaluation):** the additive model above with **all pairwise parameter interactions**, fitted as shrunk group means by backfitting. It needs no ML crate: only hash maps, and a few sweeps take milliseconds.
- Requests: the **0.99 quantile for time and the 0.8 quantile for memory**, with floors (60 s, 0.25 GB) and caps.
- This reserves **2.1–5.8× fewer core-hours** than the hand-tuned Snakefile tables (measured per task under dynamic scheduling; packed workers also reserve idle tail capacity, which the packing simulation will quantify).
- Quantile gradient-boosted trees (LightGBM) give better medians but their quantiles under-cover (0.65–0.85 at q=0.9), and they lost in the cost simulation except on new parameter sets, where they tied. If trees are wanted later, `perpetual` is a pure-Rust option with quantile loss.
- Without the pairwise terms, the error on unseen parameter sets roughly doubles.
- Seen inputs: memory is almost exactly predictable across versions. Input features (lengths, mismatches) explain little, so new inputs start at the model mean with the input-level uncertainty as margin.
- New code version: about **20 random first runs** calibrate the version factor (to about 0.07 in log). A "diverse" calibration batch was worse, so no special batch. The margin must include the spread of the calibration residuals, not only their mean, or memory coverage drops to 0.66–0.81.
- The "exact history ×2 / ×1.5" rule is slightly better when the code barely changed and much worse after a real change, so it is not used.

**What the scheduler must record per run:** a hash of the binary (the code version is recorded nowhere today), the parameters, the input, measured time and peak RSS, and for failed attempts the limit, as a censored observation ("usage > limit").

Full report and tables: `/abga/work/sebschmi/agent/tasks/sls-predict-eval/` on dx3.

## Cluster facts (turso)
- **Partitions and walltime:** one partition. Jobs in the default QOS can be preempted and requeued after 12 h. Workers are therefore capped at about 11.5 h; a run that hits the cap is reported as an error with a clear message (Q7). The QOS `long` (at most 2 running jobs per user) is an option for later.
- **CPU budget:** 1000 CPU-days of remaining runtime across a user's running jobs.
- **Memory (tested with a probe job):** cgroup v2 with `memory.oom.group=0`: when the job's memory is exceeded, the kernel kills a single process (the one with the highest OOM score), and the other tasks keep running. The worker therefore enforces per-task limits itself, below the job limit. Jobs above 500 GB need nodes without the `ukko` feature.
- **After a task OOM, sacct marks the whole job OUT_OF_MEMORY**, even if all other tasks succeeded. The plugin must take each task's status from the worker's result manifest, never from sacct.
- **`/tmp` and `/dev/shm` count against the job's memory**, so the worker avoids them.
- **`sbatch` is available on compute nodes.** Jobs without a constraint get `--constraint=c` added by the cluster.
- **Node type:** a worker is submitted with the `--constraint` of its jobs, the Snakemake resource `constraint` (Sebastian, 2026-12-09: it belongs in the Snakemake config, not in the scheduler; the profile's `default-resources` sets the default, a rule overrides it; jobs with different constraints never share a worker). For TSE the default is `c`, and everything that is benchmarked gets `ukko&c`. `c` keeps jobs off the expensive GPU nodes; `ukko` keeps all runs on identical hardware, so runtimes stay comparable for the prediction model. There are 16 ukko nodes (128 CPUs, 514 GB each, AMD Zen 2). A job with `--constraint=ukko` alone does not get `c` added, so both are always set explicitly. A single worker can request at most about 500 GB on ukko (510 GB is refused); runs that need more cannot run on ukko, so the plugin must report them instead of silently moving them to other nodes. (Originally every worker got `--constraint="ukko&c"` from a plugin setting; that setting was removed.)
- **job_submit.lua** (checked with `sbatch --test-only`, nothing submitted): it rejects nothing a worker would use (16–128 CPUs, up to 500 GB, `--mem-per-cpu`, several tasks or nodes, `--signal`, `--requeue`, `--open-mode=append`, arrays). Its only visible action is adding `--constraint=c` when no constraint is given. QOS limits are checked at submit; there is only the `turso` partition.
- **Queue wait depends on the walltime, not the size:** in a snapshot of the queue, workers with a limit of up to 1 h (1–16 CPUs) would start at once by backfill, 1.5–2 h after about 4 h, and 3 h or more only after about 37 h, for 4–64 CPUs alike. So the plugin fills workers up to about 1 h of predicted work; a run predicted to take longer gets its own worker with a limit fitted to it.
- **Node sharing:** nodes are shared and busy, so medium workers (16–32 CPUs, 64–128 GB) fit best.
- **Pending reasons that never resolve (A1):** if a worker pends with `BadConstraints`, `PartitionConfig` or `QOSMax*PerJob*`, the plugin cancels it and reports its jobs as errors, for now. It logs the exact Slurm reason, the Slurm job id, how long the job had pended and the affected Snakemake jobs, since Slurm may show such reasons only temporarily. `ReqNodeNotAvail` stays non-fatal.

## Decisions from the design review (2026-12-01)
The adversarial review is in #3, and the plan's questions in #4–#6. Sebastian's answers, all included above:
- **Q1:** the plugin creates output and log parent directories before `sbatch`; workers only delete old outputs.
- **Q2:** the conflict rule stays strict, with no opt-out; a job never conflicts with itself.
- **Q3:** calibration hold for a new (rule, version): 20 random runs first, the rest held for up to 20 min.
- **Q4:** plan workers with the mean; the median only for ordering.
- **Q5:** admit tasks and size `--mem` by kill limits.
- **Q6:** `compare_ts` should become a local or `shell:` rule in TSE; sequential fallback tasks per worker as a setting, default off.
- **Q7:** cap workers at about 11.5 h and report runs that hit it.
- **Q8:** one stream per worker with offsets; per-task files for failed tasks, optionally for all; no deletion of empty files.
- **Q9:** no worker-side retries for now. Revisited after pilot S7 (2026-12-10): the worker retries limit hits itself when the retry fits it.
- **Q10:** at most 2000 runs per worker.
- **A1:** the three never-resolving pending reasons are fatal for now, with the reason logged.
- **I1:** long runs and calibration samples are submitted alone and don't flush the other held runs.
- **I2:** avoid needing `--rerun-incomplete` after a crash if that takes little effort; otherwise document it.
- **I3:** one TMPDIR per worker (written only from the worker's node, so there are no cross-node directory locks).
- **Pilot decisions (2026-12-08, S6/S6b):** a worker's memory is at most the largest node that satisfies the constraint; one-wave calibration workers are at most the normal worker size (a larger single task still gets a worker that holds it); sample runs of an abnormally ended worker count as collected only if they ran to an end, the others are run again and waited for. A never-seen parameter value gets a wide prior (variance at least 2.5 in log time and 1.0 in log memory, from the evaluation data), also for a column that was constant in the fitted runs.
- **Packaging:** license BSD-2-Clause; runtime dependency `snakemake>=9.27,<10`.

## Open
- Nothing at the moment.
