# User guide: the `slurm-lustre` executor

`slurm-lustre` is a Snakemake executor plugin for clusters with Slurm and a Lustre file system (written for turso, University of Helsinki). Instead of one Slurm job per Snakemake job, it packs many small jobs into a few Slurm jobs (**workers**), learns each rule's runtime and memory from earlier runs, and keeps jobs that would contend for the same Lustre directory apart.

Contents: [Installation](#installation) · [How it works](#how-it-works) · [Running a workflow](#running-a-workflow) · [Settings](#settings) · [Directory layout on Lustre](#directory-layout-on-lustre) · [Restarts and recovery](#restarts-and-recovery) · [Logging and troubleshooting](#logging-and-troubleshooting) · [Limits](#limits) · [Example: the TSE profile](#example-the-tse-profile)

More detail: [plan.md](plan.md) (the implementation plan), [worker.md](worker.md) (the worker), [recovery.md](recovery.md) (restarts), [formats.md](formats.md) (files), [benchmarks.md](benchmarks.md), [requirements/](requirements/README.md).

## Installation

One wheel holds the Python plugin and the Rust binary `slurm-lustre-scheduler`. **Use the wheel CI builds** (artifact `wheel` of the CI run): it is built in a `manylinux_2_34` container, so it runs on turso (EL9, glibc 2.34). A wheel built with `maturin build` on a machine with a newer glibc (for example Ubuntu) does not run on turso; build it yourself only on turso or in a `manylinux_2_34` container:

```sh
pip install -r requirements-dev.txt          # maturin, the Snakemake fork (below), ...
maturin build --release --out dist           # on turso, or in quay.io/pypa/manylinux_2_34_x86_64
```

Install it into the **same environment as Snakemake** (Python ≥ 3.11). **Install Snakemake first, from Sebastian's fork** (pinned commit; pip needs `git`), **then the wheel**:

```sh
pip install "snakemake @ git+https://github.com/sebschmi/snakemake.git@937723e52a4d7a303d4f148f4fcd033a6f5606ed"
pip install dist/snakemake_executor_plugin_slurm_lustre-*.whl
snakemake --version                          # 9.27.2+sls2
slurm-lustre-scheduler --version
snakemake --executor slurm-lustre --help     # lists every --slurm-lustre-* option
```

In a conda/micromamba environment file, put the same line under `pip:` and **do not list conda's `snakemake`** (conda's package would be stock Snakemake, and pip would then replace it or the two would conflict). Pin two of Snakemake's dependencies there too, as TSE's `environment.yml` does (TSE#13; it uses the same commit): `packaging<26` and `snakemake-interface-common<1.23.1`:

```yaml
dependencies:
  - python=3.12
  - pip
  - pip:
      - "packaging<26"
      - "snakemake-interface-common<1.23.1"
      - "snakemake @ git+https://github.com/sebschmi/snakemake.git@937723e52a4d7a303d4f148f4fcd033a6f5606ed"
```
 At start-up the plugin logs which Snakemake it runs on ("slurm-lustre: running on Snakemake 9.27.2+sls2 (the fork)"), with a warning for stock Snakemake.

**Binary resolution.** The plugin uses, in this order: the setting `binary`; the binary listed in the installed distribution's file list (wherever pip put it, also with `pip install --user`); the environment's scripts directory, then the user scheme's; `PATH`. Its `--version` must equal the plugin's version, otherwise the plugin stops with an error. The absolute path goes into every worker's job script, so the environment must be on a file system the compute nodes see (on turso: under `/home` or `/wrk-vakka`, not a node-local directory).

**The Python interpreter must exist on the compute nodes.** Fallback jobs (`run:`, `script:`, `notebook:`, `wrapper:`, group jobs and the others listed under [How it works](#how-it-works)) run an inner Snakemake in their worker, started with the interpreter of the Snakemake process (`sys.executable`). A virtual environment does not copy its interpreter: its `bin/python` is a symlink to the Python it was created with. If that Python exists only on the login node, every fallback job fails with exit code 127 ("…/venv/bin/python3.11: No such file or directory" in its log). On turso, `/usr/bin/python3.11` is such a Python (pilot S4, #28); build the environment on a Python the compute nodes see: an EasyBuild Python under `/appl` (the pilot used Python 3.14.2 from there; it runs without loading its module), or a conda/micromamba environment on `/home` or `/wrk-vakka` (conda copies its Python into the environment). At start-up the plugin warns when the interpreter, after resolving symlinks, or the venv's base interpreter lies in a system directory (`/usr`, `/bin`, `/sbin`, `/lib*`, `/opt`) on a local (not network or cluster) file system; this is a heuristic, silence it with `slurm-lustre-ignore-node-local-python` if the interpreter exists on every node. Plain `shell:` jobs do not need the interpreter: the worker is the Rust binary.

**Snakemake: the fork, until Snakemake 10.** The plugin relies on internals of Snakemake's `Job`, `Rule` and scheduler objects and checks every attribute it uses at start-up (a missing one stops it with a clear error). It is developed and tested (CI) on **Sebastian's Snakemake fork**, version 9.27.2+sls2 (tag `v9.27.2+sls2`, branch `agent/claude/sls-9.27.2` of `sebschmi/snakemake`, pinned to the commit above), and stays on it until Snakemake 10 is released. The fork fixes problems of stock Snakemake 9.27 that this plugin runs into: the deadlock on SIGTERM, the scheduler loop that spins while ready jobs cannot be selected (one rate-limiter timer at a time, an early return when no ready job fits, `remaining_jobs` computed lazily), the deferred first SIGINT, the quadratic `Job.prepare` of a job with very many inputs, and `--local-cores`, which it applies to local jobs in remote mode (stock 9.27 parses it but never reads it). Since 9.27.2+sls2 it also acts on a Ctrl-C that arrives while Snakemake writes a log line (stock and 9.27.2+sls1 can lose it; see [Restarts and recovery](#restarts-and-recovery)).

**Stock Snakemake 9.27.x still works**, with those known stalls (D14; one CI job runs the unit tests on stock 9.27.2). This guide and the TSE profile keep the stock workarounds and mark them "with stock Snakemake"; with the fork they are unnecessary but harmless.

**Why the package does not depend on the fork.** The wheel declares `snakemake>=9.27,<10`, not the fork: a package whose `dependencies` contain a direct git reference cannot be uploaded to PyPI, and the plugin should stay installable next to stock Snakemake. The fork's version 9.27.2+sls2 satisfies that range (a local version label counts in `>=`/`<` comparisons), so installing the wheel into an environment with the fork keeps the fork. **pip replaces the fork with stock Snakemake from PyPI only if told to reinstall or upgrade dependencies:** do not install or upgrade the plugin with `--force-reinstall` (it reinstalls Snakemake from PyPI, 9.27.2 today) or `--upgrade-strategy eager` (it would take any newer 9.x release); to replace only the plugin use `pip install --no-deps --force-reinstall <wheel>`, and if the wheel is installed first, install the fork afterwards (as above it replaces the stock release). Check with `snakemake --version` or the start-up message.

## How it works

- **No extra daemon.** The plugin runs inside the Snakemake process (on the login node) for the whole run. It starts one helper process, `slurm-lustre-scheduler plan --serve`, which predicts resources and packs workers.
- **Holding.** Ready jobs are held for a short time, then packed into workers. A worker is submitted when the held work fills it (about 1 h of predicted work over its cores, or 2000 runs), when the oldest held job has waited `hold_time` (30 s), when nothing more can arrive (no worker of ours queued or running and no new jobs), or at once for a run predicted to take longer than about 40 min (planned time × slack + 6 min would not fit a 1 h worker; it gets its own worker). For a new code version of a rule, 20 random runs go first in short one-wave workers of at most the normal size (calibration); the rest waits for them, at most 20 min.
- **The worker** (`slurm-lustre-scheduler run <dir>`, one Slurm job, no `srun`) reads its `batch.json`, runs the tasks in parallel within its cores and memory, kills a task alone when it exceeds its own time or memory limit, and records each task's result, wall time and peak memory in `manifest.jsonl`. Each task is the shell command Snakemake rendered for the job, run with `bash -c 'set -euo pipefail; …'`.
- **Go-dark.** While a worker is in Slurm's queue, nobody reads its directory. The plugin polls `squeue --me` once a minute; when a worker has left the queue, it reads the manifest once and reports each job as done or failed to Snakemake. Everything after the job (output checks, `touch()`, `temp()` clean-up, metadata) stays with Snakemake, as with any remote executor.
- **Retries.** A run killed at its time or memory limit, or by the kernel's OOM killer (a memory hit), is held again with only that limit doubled (2 × the larger of the limit and the run's peak). It never jumps to the declared `mem_mb`/`runtime`: declared values are often far too high, and doubling may also go past them. By default there is no limit on the number of retries: doubling stops at the caps (the memory of the largest node that satisfies the job's constraint, minus the worker overhead, and the task time cap from `max_walltime`), and only a hit at a cap is reported as an error. Each retry at least doubles the limit, so this always ends. `max_limit_retries` optionally limits the hits at or above the declared value (time and memory counted separately); hits below it are never limited. Each limit of a retry is the larger of that value and the current prediction, and never below the limit the failed attempt had: a killed run's time and peak are only lower bounds, so a run killed for memory after 0.5 s keeps its time limit (pilot S4). The log names the limits the retry's worker enforces (the same as in its `batch.json` and its history record). Other failures are reported to Snakemake (its `--retries` applies).
- **Retries inside the worker.** When a run hits its time or memory limit and the doubled limit still fits its worker (the worker's admission memory and cores, and the remaining walltime), the worker runs it again at once with that limit, by the same rule as above; the retry waits until enough of the worker's memory is free, so it never squeezes the runs next to it. Only a retry that does not fit, a kernel OOM kill, or a run in a worker that is stopping goes back to the main process. Snakemake sees one result per job; the history gets one record per attempt, and the log one line per in-worker retry (`… was retried in that worker with memory limit M MiB, time limit T s …`). `disable_worker_retries` turns this off.
- **Prediction.** Per rule, log runtime and log peak memory are modelled from the run history (parameters, input, code version; see [plan.md §5](plan.md)). The kill limits are the 0.99 (time) and 0.8 (memory) quantiles; workers are filled by the predicted mean. A rule without history starts from its declared `runtime`/`mem_mb` (`cold_start_runtime`, 1 h, if none). History lives in `.snakemake/slurm-lustre/history/`.
- **Jobs that cannot run as a plain shell command** ("fallback" jobs) run an inner Snakemake for just that job, one job per worker by default (`fallback_tasks_per_worker`). These are: group jobs; rules without a shell command (`run:`, `script:`, `notebook:`, `wrapper:`, `cwl:`); `shadow:` and `benchmark:` rules; jobs in a container (with `--sdm apptainer`) or with environment modules (with `--sdm env-modules`); jobs with a `pipe()`, `service()`, `update()` or **`protected()`** output; jobs with storage-plugin files; and commands whose `{resources.tmpdir}` cannot be rendered. The plugin logs one info message per such rule with the reason. Each fallback job costs one Slurm job and one Snakemake start-up, so bulk rules should be plain `shell:` rules (or local rules).

## Running a workflow

Use a profile ([example below](#example-the-tse-profile)). The essentials:

```yaml
executor: slurm-lustre
rerun-incomplete: true             # required for restarts (see below)
jobs: 10000000                     # very high: never reached (see below)
slurm-lustre-max-workers: 150      # the cap: this run's Slurm jobs queued or running
max-jobs-per-timespan: "2000/1s"   # Snakemake's default 100/1s starves the packing
```

- **`jobs:` very high, cap the workers with `max_workers`** (P10). Snakemake counts every job it handed to the plugin, held, queued or running, against `jobs` until the job has finished, and at that limit its scheduler loop spins at 100 % CPU and starves the plugin's status thread: with 100,000 jobs and `jobs: 50000` no worker was submitted for 6 and 29 min (see "Workflow size" under [Limits](#limits)). So set `jobs` so high that it is never reached (the TSE profile: 10,000,000): Snakemake then hands over every ready job, and the plugin holds them. What runs on the cluster is capped by the plugin's setting **`max_workers`** (default 100; the TSE profile: 150): the number of this run's Slurm jobs queued or running at once, i.e. workers, fallback jobs (one Slurm job each), long runs, calibration samples, and the workers a restart adopted from the crashed run. At the cap the plugin keeps holding and submits nothing (log: "… workers are queued or running (max_workers …): holding … jobs until a worker ends", at most every 10 min); as workers end it packs the oldest held jobs as it would without a cap and submits full workers first (a calibration sample before them). A worker that is not full (the last of the packing, often with the smallest jobs) waits until its oldest job has waited `hold_time` + `target_worker_time`; then it takes the next free slot. So workers are as full as without a cap while no job is overdue (when the queue is overloaded and old jobs are overdue, their partial workers go first: up to ~10 % fewer jobs per worker), a partial worker waits at most about `hold_time` + `target_worker_time` (~1 h) behind full ones, and no job waits for ever. Every holding rule still applies: a full worker that is due at the cap waits for the next free slot. Held jobs cost memory on the login node: the plugin ~10 KB per held TSE job and `plan --serve` ~1.6–2 KB, on top of Snakemake's ~20 KB per job of the DAG (see [benchmarks.md](benchmarks.md), D16). If a run stops (a failed job without `--keep-going`, or a graceful stop), every held job is reported as not run: the first 20 with Snakemake's error block, the rest in one summary line.
- **Cap the local jobs, and know its cost.** Local jobs run on the login node, and `jobs` (very high for the plugin) does not cap them. With a remote executor Snakemake runs them in the local executor's thread pool of `cores` + 5 threads (5 without `cores`; `cores` limits nothing else in remote mode), so with the TSE profile's `cores: 100000` a collected worker that reports 2000 finished jobs can start up to 2000 local successor jobs at once on the login node. **With the fork** (the default, see [Installation](#installation)) cap them with `local-cores` (the TSE profile: `local-cores: 2`). **With stock Snakemake 9.27** `local-cores` does nothing (it is parsed but never read); the TSE profile caps them with a resource of their own: `resources: ["local_slots=2"]` in the profile, and `resources: local_slots=1` in every local rule of the Snakefile (with the fork it is redundant and harmless; Sebastian's decision, 2026-12-03: keep it). Remote rules take no slot, but **with stock Snakemake the cap is not free**: while more local jobs are ready than there are slots, its scheduler loop spins at 100 % CPU, as at the `jobs` limit (see "Workflow size" under [Limits](#limits)): every pass runs the selector over the blocked jobs, finds nothing, and wakes itself again (the fork returns early when no ready job fits). Local jobs then pass at only ~10 per second, and the plugin's status thread is starved. Measured (review P8R4-1, stock 9.27.1): with the plugin and the fake Slurm, 10,000 remote jobs each followed by a small local job ran their local jobs at ~9 jobs/s with Snakemake at 100 % CPU (all 10,000 would take ~19 min), while without the cap the local jobs were done after 114 s (all 20,001 jobs: 136 s); 1500 local jobs of 50 ms took 54 s with the cap (ideal 37.5 s), 3.5 s without. For TSE, whose `tsalign_statistics_files` runs locally once per tsalign run (~48,000 per build), that is over an hour of a spinning main process with stock Snakemake. (Stock alternative not in the profile: without `cores:` the local thread pool has 5 threads, which caps local jobs at 5 without the spin, because Snakemake counts the queued ones as running; measured on dx3: 12 local jobs ran 5 at a time without `cores`, all 12 with `cores: 100000`, 8 with `cores: 3`.)
- **Raise `--max-jobs-per-timespan`.** By default Snakemake hands over at most 100 jobs per second, so the plugin rarely sees a full worker's worth of jobs at once.
- **Snakemake's job selector: `scheduler: "greedy"`** on turso (as in the TSE profile). The default ILP selector writes solver files into `TMPDIR` in every selection cycle, which TSE disabled on turso because of Lustre. Greedy's cost: Snakemake's pure-Python greedy selector scores all candidate jobs for each pick, so without subsampling a hand-over cycle costs time proportional to the number of **ready** jobs and the hand-over rate falls as 1 / ready jobs: locally ~99 jobs/s with 20,000 ready jobs, ~51 with 40,000, ~12 with 100,000 ([benchmarks.md](benchmarks.md)). **Set `scheduler-subsample: 4000`** (as the TSE profile does): the selector then picks from 4000 random ready jobs, 171 / 155 jobs/s with 20,000 / 40,000 jobs (it ignores rule priorities, which TSE does not use). With the subsample a higher `max-jobs-per-timespan` hands over faster (4000/1s: ~360 jobs/s, 1000/1s: ~210 jobs/s). Snakemake also stats every input of every job it considers, in every selection pass (`update_input_sizes`, uncached while it runs): with inputs on Lustre that costs a metadata operation per input and pass (benchmarks.md, D16, has the local baseline).
- **Main-process throughput.** At hundreds of jobs per second, Snakemake's own per-job work in the main process (output checks, metadata, scheduling) may become the bottleneck (D14). `latency-wait` only matters when an output is missing (Lustre is coherent, and outputs are checked only after the worker has left the queue), so a short value such as 30 s is fine. The real-cluster pilot measures this. **Do not use `--drop-metadata`**, even if the metadata writes turn out to be the bottleneck: it disables Snakemake's metadata-based rerun triggers (changed params, code, software environment), and Snakemake must always rerun jobs when code or parameters change.
- **`snakemake -n` does not validate the plugin's settings** (a dry run uses Snakemake's own dry-run executor). They are checked when the executor starts.

The profile settings `slurm_extra`, `slurm-requeue`, `clusters` and `slurm_partition` of the stock Slurm plugin are **ignored** (one warning). Every worker gets `--no-requeue`, `--signal=B:USR1@<signal_grace>`, its own time and memory, and the `--constraint` of its jobs (below).

### Resources a rule declares

| resource | meaning |
|---|---|
| `threads` | Cores of the run (workers admit runs by their threads). |
| `runtime` (minutes), `mem_mb` / `mem_mib` | The cold start: the first time and memory kill limits of a rule without history (the plugin learns the real ones). |
| `constraint` | The Slurm `--constraint` of the worker that runs the job, e.g. `constraint="ukko&c"` (the same resource as in the stock Slurm plugin). Jobs with different constraints never share a worker (nor a fallback, long-run or calibration job); a job without it gets no `--constraint` (Slurm's default). A worker's memory is capped by the largest node that satisfies its constraint (see [Limits](#limits)). The history records each run's constraint. |
| `sls_input_wildcards` | The wildcards that identify a run's **input**, comma-separated (e.g. `"test_sequence_name,length,seed"`): the model's input effect. Absent: no input part. |
| `sls_version_inputs` | The named inputs whose file content hash is the rule's **code version** (e.g. `"binary"`). Absent: a hash of the shell template and the conda env file. |
| `sls_version_factor_by` | The wildcards that split the code-version factor (e.g. `"alignment_method"`: a new version changes runtimes differently per method). Absent: one factor per version. |
| `local_slots` (or any other) | Snakemake's own resources; the plugin ignores them. |

The three `sls_*` resources replace the former per-rule settings `slurm-lustre-input-wildcards`, `-version-inputs` and `-version-factor-by` (removed 2026-12-09; a profile that still sets them fails with Snakemake's "unrecognized arguments"). They are strings of comma-separated names (wildcard or input names: Python identifiers), quoted in a rule: `resources: sls_input_wildcards="seed,length"`. They configure the model; they are never model features themselves, and Snakemake does not schedule by string resources (they take no part in `--resources` limits). The model is per rule, so **every job of a rule must declare the same values**: a job whose `sls_*` resources differ from the first job of its rule is refused with an error that names both (so a callable that varies per job is caught at once, not mixed into the history). A profile could give defaults through `default-resources`, but a default that does not fit a rule (e.g. a `sls_version_inputs` input the rule lacks) fails that rule's jobs, so declaring them in the rules is clearer. Adding or changing resources does not make Snakemake rerun existing outputs (resources are no rerun trigger).

Choosing them: a run's **parameters** are its wildcards (except the input wildcards), its params and its threads. The **input** should name what makes one input harder than another (for an aligner: the sequence pair). The **version** must change whenever the program changes: if the binary is an input of the rule, name it in `sls_version_inputs`.

`constraint` is a string resource. In a rule the value is Python, so quote it: `resources: constraint="ukko&c"`. In a profile (`default-resources`, `set-resources`) Snakemake evaluates the value and keeps the plain text when that fails, so `- constraint="c"` and `- constraint=c` both give `c` (checked with Snakemake 9.27.2+sls1; the TSE profile writes the quotes). A value that is not a string (e.g. `constraint=3`), or that has spaces or non-ASCII characters, refuses the job with a message. Set a default in the profile's `default-resources` and override it in the rules that need other nodes: the TSE profile sets `constraint="c"` (no GPU nodes), and TSE's benchmarked rules declare `constraint="ukko&c"` (identical ukko nodes, so measured runtimes stay comparable).

The constraint is not a factor of the prediction model: a rule normally has one constraint, and its history is per rule. A rule whose constraint changes keeps its history; its runs on the other nodes show up as noise (the recorded constraint lets a later model tell them apart).

## Settings

Every setting is a command-line option `--slurm-lustre-<name>` and a profile key `slurm-lustre-<name>` (`snakemake --executor slurm-lustre --help` prints the same list). Durations are in seconds, memory in GiB/MiB as the name says.

There are no per-rule settings: what is specific to a rule is declared in the rule (see [Resources a rule declares](#resources-a-rule-declares)). List settings are comma-separated. In a profile write them as **quoted strings**, and an empty value as `none`: Snakemake's profile loader silently drops a YAML mapping or an empty (null) value for a plugin key and turns an empty string into the profile directory's path. The plugin re-reads the profiles Snakemake used and stops with an error when it finds such a value (best effort).

### Files, binary and recovery

| setting | default | meaning |
|---|---|---|
| `slurm-lustre-state-dir` | `.snakemake/slurm-lustre` | Directory of the plugin state (run indexes, worker directories, history), relative to the working directory unless absolute. |
| `slurm-lustre-binary` | `none` | Path of the `slurm-lustre-scheduler` binary; default: the one installed with the plugin (see Installation). |
| `slurm-lustre-ignore-node-local-python` | `false` | No start-up warning when Snakemake's Python interpreter (after resolving symlinks) or its venv's base interpreter lies in a system directory (`/usr`, `/bin`, `/sbin`, `/lib*`, `/opt`) on a local file system. Fallback jobs run an inner Snakemake with that interpreter on the compute nodes (see Installation); set this if it exists on every node. |
| `slurm-lustre-keep-worker-dirs` | `failed` | Which worker directories to keep after collection: `never`, `failed` (those with a failed task, for the error logs, and those of workers that ended abnormally: Slurm state FAILED, CANCELLED not by the plugin, NODE_FAIL, BOOT_FAIL, DEADLINE, PREEMPTED, or no manifest) or `always`. |
| `slurm-lustre-per-task-tmpdir` | `false` | One TMPDIR per task instead of one per worker (`<worker dir>/tmp/`, shared by its tasks; fewer metadata operations). |
| `slurm-lustre-recover-foreign-runs` | `auto` | Whether start-up recovery takes over the workers of dead runs of other hosts. `auto`: a run is dead when its index lock is free (flock mode), or, where only the heartbeat can tell, when it has been silent for 15 min. `never`: runs of other hosts that only the heartbeat can judge are never recovered (a flock-mode run whose lock is free is proven dead and still recovered). `always`: such runs are recovered without waiting for the silence. In every mode a recoverer also takes a claim file (`runs/<dead-id>.recovering.<n>`) and respects the live claims of others; on a file system without flock support (decided once, by the run's own index lock) the claim files alone exclude. All hosts running the workflow should mount the file system with the same options (`flock` on Lustre). |

### Status checks and Slurm

| setting | default | meaning |
|---|---|---|
| `slurm-lustre-status-interval` | `5` | Seconds between the plugin's status cycles (holding, collection). Overrides `--seconds-between-status-checks` unless that is set to a value other than its default. |
| `slurm-lustre-slurm-poll-interval` | `60` | Minimum seconds between two `squeue` polls. |
| `slurm-lustre-slurm-cmd-timeout` | `120` | Timeout of every Slurm command; a timeout counts as a failure of that call. |
| `slurm-lustre-cancel-wait` | `60` | After a cancel (Ctrl-C), seconds to wait for the cancelled workers to leave the queue; they are then collected and the run ends cleanly. Workers still listed after that, or with a task that finished before the cancel, are left to the next run's recovery. `0`: do not wait (the next run recovers the cancelled run). |
| `slurm-lustre-sbatch-failure-budget` | `900` | Seconds of consecutive `sbatch` failures (retried with backoff 30 s … 5 min) after which the affected jobs are reported as errors. |
| `slurm-lustre-max-cycle-error-time` | `1800` | Seconds of continuously failing status cycles after which the held jobs are reported as errors; submitted workers are kept. |
| `slurm-lustre-fatal-pending-reasons` | `BadConstraints,PartitionConfig,QOSMax*PerJob*` | Pending reasons (shell patterns) that never resolve: such a worker is cancelled and its jobs fail (logged with the reason, Slurm id and jobs). `none`: none is fatal. `ReqNodeNotAvail` only means waiting. |
| `slurm-lustre-fatal-pending-min-s` | `300` | A fatal reason must be seen on 2 consecutive polls spanning at least this long. |
| `slurm-lustre-signal-grace` | `300` | Seconds before the walltime at which Slurm signals the worker (`--signal=B:USR1@…`); it then starts no more tasks. |
| `slurm-lustre-term-lead` | `45` | Seconds before the walltime at which the worker records its running tasks as interrupted and terminates them (they are run again later). |
| `slurm-lustre-mem-watchdog-interval` | `0.5` | Seconds between two scans of the worker's memory watchdog. |
| `slurm-lustre-fsync-interval` | `30` | Seconds between two fsyncs of a worker's manifest (also at exit). |
| `slurm-lustre-task-output-files` | `failed` | Which tasks get their own `tasks/<id>.out\|.err` besides the worker's shared `output.out`/`output.err`: `failed` or `all`. |
| `slurm-lustre-io-buffer-bytes` | `1048576` | Bytes of the worker's buffer per task for its stdout and stderr. |

### Holding and packing

| setting | default | meaning |
|---|---|---|
| `slurm-lustre-max-workers` | `100` | Maximum number (1–100,000) of this run's Slurm jobs queued or running at once: workers, fallback jobs, long runs, calibration samples, and workers adopted from a dead run. At the cap the plugin holds the jobs; as workers end it submits full workers packed from the oldest held jobs, and a partial worker once its oldest job has waited `hold_time` + `target_worker_time`. This cap, not Snakemake's `jobs:`, limits what runs on the cluster (see `jobs:` in [Running a workflow](#running-a-workflow)). |
| `slurm-lustre-hold-time` | `30` | Seconds the oldest packable held job may wait before its worker is submitted. |
| `slurm-lustre-target-worker-time` | `3600` | Walltime of a full worker: workers are filled while makespan × slack + walltime_extra fits. A run that does not fit an empty worker gets its own. |
| `slurm-lustre-calibration-runs` | `20` | Observations a (rule, version-factor group) needs before its runs are packed normally; below that a sample of this many runs goes first. `0` disables it. |
| `slurm-lustre-calibration-max-wait` | `1200` | Maximum seconds the rest of a group waits for its calibration sample. |
| `slurm-lustre-plan-time-statistic` | `mean` | Predicted runtime used to fill workers: `mean` or `median`. |
| `slurm-lustre-admission-memory` | `limit` | Memory per task for worker admission and `--mem`: `limit` (the kill limit) or `median`. |
| `slurm-lustre-worker-cores` | `16` | Cores of a default worker (more if a task has more threads). |
| `slurm-lustre-worker-mem-gib` | `64` | Admission memory of a default worker in GiB (more if a task has a larger limit). |
| `slurm-lustre-max-worker-cores` | `128` | Largest worker; jobs with more threads are refused. |
| `slurm-lustre-max-worker-mem-gib` | `500` | Largest worker `--mem` in GiB. At start-up the plugin also reads the nodes with `sinfo` (once per run) and, per job constraint (the resource `constraint`), lowers the cap to the RealMemory of the largest node of the default partition whose features satisfy it (without a constraint: of every node of the default partition), if that is less (turso's `ukko&c` nodes have 514000 MiB, more than 500 GiB, so there it stays 500 GiB). Limits are clamped to the cap minus the worker overhead, and only an escalated limit beyond it is an error. |
| `slurm-lustre-worker-overhead-base-mib` | `512` | Base memory overhead of a worker; `--mem` = admission memory + this + buffers + 3 %. |
| `slurm-lustre-max-tasks-per-worker` | `2000` | Maximum number of runs in one worker. |
| `slurm-lustre-slack` | `1.3` | Factor on a worker's planned makespan for its walltime. |
| `slurm-lustre-walltime-extra` | `360` | Seconds added to every worker's walltime after the slack (at least signal grace + 60 s). |
| `slurm-lustre-max-walltime` | `41400` | Largest worker walltime (11 h 30 min, below turso's 12 h preemption limit). A run that hits the resulting task time cap is reported as an error. |
| `slurm-lustre-fallback-tasks-per-worker` | `1` | Fallback jobs (no shell command) one worker runs one after another; 1 = each its own worker. |

### Prediction

| setting | default | meaning |
|---|---|---|
| `slurm-lustre-time-quantile` | `0.99` | Quantile of the predicted runtime used as the time kill limit. |
| `slurm-lustre-mem-quantile` | `0.8` | Quantile of the predicted peak memory used as the memory kill limit. |
| `slurm-lustre-cold-start-runtime` | `3600` | Time kill limit of a rule without history and without a declared `runtime`. |
| `slurm-lustre-disable-worker-retries` | `false` | Never let a worker retry a run itself. By default a worker retries a run that hit its time or memory limit at once, with that limit doubled, if the retry fits the worker; otherwise, and after a kernel OOM kill, the main process re-plans it. |
| `slurm-lustre-max-limit-retries` | `0` | Optional: limit hits of a job at or above its declared `runtime`/`mem_mb` (else `cold_start_runtime`/Snakemake's default memory), per limit, after which it is reported as an error. `0` = unlimited: retries double the limit up to the caps, and only a hit at a cap is an error. Hits below the declared value are never limited. |
| `slurm-lustre-max-interruptions` | `3` | Interruptions (walltime, preemption, node failure) of a job after which it is an error; after 2 it gets its own worker. |

## Directory layout on Lustre

Two jobs **conflict** when one writes into a directory that the other writes into or reads from. The write directories of a job are the parent directories of its outputs and logs (and its `directory()` outputs as whole subtrees); the read directories are the parents of its inputs. The plugin never lets two conflicting jobs be in flight (held, submitted or running) at the same time: the younger one waits until the older one's worker has been collected. A job never conflicts with itself, and there is no per-rule opt-out.

This keeps Lustre fast (a directory written from many nodes at once makes every client wait for the directory lock), but it **serializes** layouts in which many jobs share a directory. These layouts must not be used:

- `logs/{rule}/{sample}.log`: every job of the rule writes into `logs/{rule}/`;
- a flat `results/{sample}.x`: every job writes into `results/`;
- a job that reads from a directory other jobs still write into.

Give every job its own directory instead, for example `results/{sample}/x` and `logs/{sample}/{rule}.log` (or the log next to the output). Creating the output directories is not a conflict: the plugin creates all output and log parent directories itself, in the main process, before `sbatch`; workers never create directories outside their own.

When conflicts occur, the plugin logs one warning per directory and kind, and at the end a summary of the serialized directories. (Workers of a dead run that this run adopted also block the jobs that conflict with them, but these are not reported as layout conflicts.) Two limits of the check:

- Only what the Snakefile **declares** is visible. Files a command reads or writes without declaring them (undeclared writes such as a `mkdir -p` of a cache directory in the shell command) cannot be checked.
- **A local rule** runs in the Snakemake process and is not seen by the plugin while it runs: a conflict between a local job and remote jobs cannot be prevented. At the end, the plugin lists possible conflicts between the local jobs that ran and the remote jobs (from the DAG, leaving out jobs the DAG orders before or after the local job), marked "not preventable".

## Restarts and recovery

- **`--rerun-incomplete` is required** (keep `rerun-incomplete: true` in the profile; the plugin warns at start-up without it). After a crash or kill of the Snakemake process, the outputs of its running workers carry Snakemake's incomplete markers, and without the flag Snakemake stops before the plugin can recover them. Snakemake checks these markers before any executor exists, so the plugin cannot avoid this (#4, I2).
- **After a SIGKILL** (or a lost login session) Snakemake's directory lock is left behind. **First make sure the old Snakemake process is really gone**: after a lost session it may still run (in tmux, under `nohup`, or on another login node): `pgrep -u $USER -af snakemake` on the login node it ran on. Then run `snakemake --unlock` (same profile) and restart. Do not use `--nolock` to get around a lock: if the old run is still alive, the new one schedules the same jobs again (the plugin leaves the live run's workers alone, but Snakemake does not know them), and they run twice.
- On start-up the plugin recovers the workers of dead runs of the same state directory: queued or running ones are **adopted** (their jobs wait for them), finished ones are **collected**, for their history records only: the plugin never reports a job as done without running it. Snakemake decides what to rerun: with `--rerun-incomplete` it runs the jobs the dead run had started again, after any adopted worker that writes the same paths has left the queue. Details: [recovery.md](recovery.md).
- **Fail-safe, recovery never fails open:**
  - A live worker of a dead run whose task list (`runs/<run-id>/<seq>.tasks.json`) cannot be read (an I/O error, or a format version from another plugin version after an upgrade) could be running any job: it blocks every new job and is cancelled at once, and again every minute while it is listed; once it has left the queue its jobs run in the new run, and its directory is kept for inspection. Upgrade the plugin only between runs.
  - A dead run that cannot be checked or recovered at all (an I/O error on its index or a claim file) may have live workers: every new job waits, and the recovery is tried again at every poll. If it still fails after 15 minutes, the run stops submitting and reports its held jobs as errors, with a message naming the dead run and the remedy ([recovery.md](recovery.md#how-it-works), step 3): check the file system (`lfs check servers`); if the run is dead, `scancel` its workers (`sls-<dead-id>-<n>` in `squeue --me`, and those it had adopted, which the message lists); append the `end` line the message shows to `runs/active.jsonl`; restart.
  - A dead run whose index lock is still busy for a moment (another run's liveness probe holds it for a few syscalls) is tried again for about 100 ms; if it stays busy without a live claim file, it counts as an error (every new job waits, retried), never as proof that the run lives.
  - While a dead run's recovery or its `end` line is pending, this run does not end cleanly either (no `end` of its own), so a later run recovers both together.
  - An adopted worker that pends for a fatal reason is cancelled like an own one.
- **Stop Snakemake with Ctrl-C (SIGINT), not with SIGTERM.** Ctrl-C cancels the run's workers (`scancel`), waits up to `cancel_wait` (60 s) for them to leave the queue, collects them (the interrupted tasks go into the history) and ends the run cleanly; Ctrl-C again skips the wait. Workers still listed then are collected by the next run. With the fork (9.27.2+sls2) the first Ctrl-C takes effect at once, also while Snakemake writes a log line. Stock Snakemake and the older fork 9.27.2+sls1 lose a Ctrl-C that arrives while Snakemake writes a log line: their log handler (`ColorizingTextHandler.emit`) swallows the KeyboardInterrupt, which is likely during the burst of job lines when many jobs start (on dx3 2 of 70 Ctrl-Cs right after "Execute 1000 jobs"; with sls1 on Python 3.14 6 of 50, with sls2 0 of 50). 9.27.2+sls2 fixes this (sebschmi/snakemake#8): its log handlers no longer swallow KeyboardInterrupt and release their lock when interrupted; update an environment that still has sls1 (`snakemake --version`). With the fork, SIGTERM is a safe graceful stop (no new workers, the held jobs are reported as not run, the running workers run to completion: up to an hour). **With stock Snakemake: if it does not log "Terminating processes on user request" within about 10 s, press Ctrl-C again:** stock Snakemake 9.27 defers a SIGINT that arrives while one of its coroutines runs: Python's `asyncio.Runner` turns the first SIGINT into a task cancellation, which takes effect only when the coroutine waits or ends; a second SIGINT interrupts at once. Usually the delay is short (on dx3 every single SIGINT during the hand-over took effect within 2 s), but preparing a **local** job with very many inputs (`Job.prepare`, quadratic in the inputs) runs inside such a coroutine, so a Ctrl-C while such a job starts can wait seconds to minutes (the bench's aggregate target `all`; in TSE an aggregate rule such as `compute_statistics_*`, 10⁴–10⁵ inputs, if it were made local): press Ctrl-C a second time there. Stock Snakemake 9.27 can deadlock on SIGTERM: its handler takes the scheduler lock, which the main thread may already hold (it does most of the time while its loop spins); the process then hangs until it is killed, and its workers are left to the next run's recovery. If the Snakemake main process runs in a Slurm job: stop it with `scancel --signal=INT --full <job>` (`--full` signals the batch shell and all its children), not with a plain `scancel`. To get SIGINT before the time limit, submit with `--signal=B:INT@600` **and start Snakemake in the batch script with `exec snakemake …`**: `B:` signals only the batch shell, and a non-interactive bash neither passes the signal on to its foreground child nor acts on it before that child ends, so without `exec` Snakemake gets no SIGINT, then SIGTERM at the limit. With stock Snakemake that single SIGINT can be deferred (above), for minutes if an aggregate job is starting: keep the time limit well above the expected run time and stop the job yourself with `scancel --signal=INT --full`, a second time if Snakemake does not log "Terminating" within ~10 s. Do not run it as `snakemake … &` with a `trap` either: a background command of a non-interactive shell starts with SIGINT ignored, and Python keeps that. After a job error without `--keep-going`, the plugin stops submitting and reports its held jobs as errors, while Snakemake waits for the running workers as usual. A run that holds ~10⁶ jobs can take more than a minute to end after "Terminating" (on dx3, [benchmarks.md](benchmarks.md), D16): give it time before killing it.
- Held jobs live only in memory: after a crash Snakemake schedules them again.

## Logging and troubleshooting

All messages go through Snakemake's log, prefixed `slurm-lustre:`.

| message | meaning |
|---|---|
| `holding N jobs to pack them into workers (up to S s)` | normal: the plugin collects jobs for a worker |
| `submitted worker sls-<run>-<seq> (Slurm job ID): N runs (…), C cores, M MiB, time limit …, triggered by …` | one per worker; the trigger is the holding rule |
| `submitted worker … triggered by calibration` | a new code version (or a rule without history): a sample of `calibration_runs` jobs runs first; the rest of the rule waits for it (at most `calibration_max_wait`). The sample runs as one wave, in workers of at most the normal shape `worker_cores`/`worker_mem_gib` (20 single-threaded runs with the default 16 cores: two workers of 16 and 4 runs; a single larger run gets a worker that holds it). Sample runs that did not run to an end because their worker ended abnormally are run again, and the rest keeps waiting for them (Sebastian, 2026-12-08) |
| `rule R: the new code version V is calibrated; its jobs are packed normally now` | the sample is collected and the model is refitted with it (a few seconds after the collection) |
| `--rerun-incomplete is not set` | add it to the profile (see above) |
| `jobs that were serialized because of directory conflicts` | the layout serializes jobs; fix the paths |
| `possible conflicts with local jobs (not preventable)` | a local rule writes where remote jobs read or write |
| `worker … has been pending for …` / `cancelling worker …` | a pending reason persists for over 1 h, or is fatal |
| `cannot check or recover run <id> …` | a dead run's files cannot be read; every new job waits and the recovery is retried at every poll (see Restarts) |
| `run <id> of this state dir could not be checked or recovered for 15 min …` | the run stops submitting; follow the remedy in the message ([recovery.md](recovery.md#how-it-works), step 3) |
| `job N (rule R) hit its memory limit (…); retrying with a larger memory limit` | the worker killed the task at its limit; the job is held again |
| `job N (rule R) is retried in worker … with memory limit M MiB, time limit T s (the failed attempt had …)` | the limits the retry runs with (escalated limit, current prediction and the failed attempt's limits, whichever is larger) |
| `job N (rule R) hit its memory limit (worker …) and was retried in that worker with memory limit M MiB, time limit T s (the failed attempt had …)` | the worker retried the run itself (written when the worker is collected; the worker's own log, `<worker name>.out`, has a line per retry and per run it left to the plugin, with the reason) |
| `this Snakemake runs on the Python interpreter …, which looks node-local` | the interpreter may be missing on the compute nodes, so fallback jobs would fail with exit code 127; see [Installation](#installation) |
| a fallback job fails with exit code 127, `…/bin/python…: No such file or directory` in its `tasks/<id>.err` | the environment's Python exists only on the login node; rebuild the environment on a Python the compute nodes see ([Installation](#installation)) |
| `slurm-lustre-scheduler plan: warning: rule R: the … time/memory fit has diverged (…)`, `… model.json: ignored: … has diverged …`, `rule R: the time/memory prediction is not plausible (…)` | the prediction model of rule R left the plausible range (a typical time of 1 µs to one year, a typical memory of 1 byte to 1 EiB; plan §5.1). That target of R is predicted from the declared resources (`runtime`, `mem_mb`) instead, until a fit is plausible again. If it persists, check R's history for absurd measurements |
| `sbatch of worker … failed` | Slurm refused or timed out; retried with backoff |
| `status cycle failed …` | an internal error, retried; after `max_cycle_error_time` the held jobs fail |
| `slurm-lustre cannot plan the job: its description is N MiB …` | one job's description (its params, wildcards, paths) exceeds what `plan --serve` accepts (32 MiB); that job fails, the others run. Shrink its params |

Where to look:

- **State directory** `.snakemake/slurm-lustre/`: `runs/active.jsonl` (runs), `runs/<run-id>.jsonl` (the run index: every submitted, collected, cancelled worker), `workers/<run-id>/<seq>/` (per worker: `batch.json`, `manifest.jsonl`, `<worker name>.out` = the worker's own log and Slurm's output, `output.out`/`output.err` = all tasks' stdout/stderr, `tasks/<id>.out|.err` for failed tasks), `history/<rule>/` (measurements, `model.json`).
- A failed job's error report (`aux_logs`) points to its `tasks/<id>.out|.err`. Worker directories with a failed task are kept (`keep_worker_dirs = failed`); others are deleted after collection. A worker that ends abnormally in Slurm (see the setting) while runs were unfinished gives one warning with its Slurm job id, state and exit code and the jobs held again, and its directory is kept too.
- History compaction runs in a background thread at start-up, under a lock and a claim file per rule; its output goes to `runs/<run-id>.compact.log` (deleted unless it had more than 20 errors; such a log stays for inspection, and the log a dead run left is deleted when the run is recovered). Each start checks only the runs that ended since the rule's last compaction. An I/O error on a compaction lock or claim skips that rule with a warning. Run `slurm-lustre-scheduler import-history` only while no pipeline is running.
- `slurm-lustre-scheduler check <file>` validates any of these files.
- A job's stdout/stderr is only for debugging: redirect what you need into declared output or log files in the shell command.
- Each worker has one TMPDIR, `tmp/` in its directory (`TMPDIR`, `TMP`, `TEMP`, `TEMPDIR`, `{resources.tmpdir}`), emptied at exit. Workers never use `/tmp` or `/dev/shm` (they count against the job's memory on turso).

## Limits

- **Snakemake 9.27–9.x only** (internals, checked at start-up; the fork 9.27.2+sls2 recommended, see [Installation](#installation)), Linux, Python ≥ 3.11, Slurm with `squeue --me`, cgroup v2 nodes for kernel-OOM detection.
- Jobs with GPU resources or more than 128 threads (`max_worker_cores`) are refused. So are jobs whose values the plugin cannot record: fewer than 1 thread (Snakemake accepts `threads: 0` and negative values), memory of 2^64 bytes or more (`mem_mib` ≥ 2^44), a non-finite runtime, NUL bytes in paths, commands or environment values, invalid Unicode (lone surrogates) in wildcards, params, paths, commands or environment values, or a shell rule with an empty command (`shell: ""`). Each is reported as an error of that job; the other jobs run.
- A worker requests at most 500 GiB (`max_worker_mem_gib`), and never more than the largest node that satisfies its jobs' constraint has (`sinfo` RealMemory, read once per run; without a constraint, the largest node of the default partition), and at most 11 h 30 min (`max_walltime`). Runs whose memory does not fit one worker together are split into more, smaller workers. A single run that needs more is reported as an error naming the cap and where it comes from; it is never moved to other nodes.
  - The constraint is evaluated for feature names joined with `&` and `|`, grouped with `(...)` or `[...]`. For any other syntax (counts `feature*N`, `!`, `,`), when `sinfo` fails, or when no node of the default partition matches, the plugin warns once (per constraint) and uses `max_worker_mem_gib` alone for those workers. Memory that Slurm reserves on a node (`MemSpecLimit`) is not visible in `sinfo`; on such a cluster set `max_worker_mem_gib` below it.
- Fallback jobs (see [How it works](#how-it-works) for the full list, including jobs with `protected()` outputs) cost one Slurm job and one inner Snakemake each; use plain `shell:` or local rules for bulk work.
- Rules that render `{resources.*}` or `{attempt}` into their command get one warning: their limit hits go to Snakemake's `--retries` instead of the plugin's own escalation.
- The conflict check sees declared paths only, and not local rules (above). A forbidden layout makes its jobs wait for each other; the plugin's own cost stays small (8000 jobs in one directory take 0.07 s to enter the conflict map, see [benchmarks.md](benchmarks.md)).
- The main process keeps the directories of every remote job it saw for the end-of-run local-conflict summary (about 1.1–1.2 KB per job with TSE's path lengths, about 1.2 GB per million jobs); the summary itself is linear in the remote jobs (seconds for TSE).
- **Workflow size.** Snakemake's main process limits how many jobs per second pass (D14, [benchmarks.md](benchmarks.md); see "Snakemake's job selector" in [Running a workflow](#running-a-workflow)). Locally, with greedy and `scheduler-subsample: 4000`: 171 / 155 trivial jobs per second with 20,000 / 40,000 jobs in the workflow. **The `jobs` limit can stall the run:** with 100,000 jobs and `jobs: 50000`, once 50,000 jobs were in flight while more were ready, Snakemake's scheduler loop spun at 100 % CPU without handing anything over, and the plugin's status thread, which does Snakemake's per-job submission bookkeeping and reports the finished jobs, was starved of the GIL and of Snakemake's scheduler lock: no worker was submitted for 6 and 29 min (39 jobs/s overall). Hence the rule above: `jobs:` very high, so that the limit is never reached, and the plugin's `max_workers` caps the Slurm jobs (P10; with it no stall occurred: at 100,000 jobs on the fake Slurm the longest gap between worker submissions was 33–105 s, and with 99,312 jobs held at the cap Snakemake did not spin; benchmarks.md, D16). (The fork's scheduler fixes remove that spin too: with the P9 plugin, 100,000 jobs and `jobs: 50000` it ran at ~188 jobs/s without a stall; the rule `jobs:` very high plus `max_workers` holds for both.) Snakemake needs ~18–20 KB of memory per job. **A single job with very many inputs** (an aggregate target) costs stock Snakemake time quadratic in its number of inputs: ~20 s at 20,000 inputs, ~9–13 min at 100,000 (the fork: 6 s at 100,000). Memory, not the `jobs` limit, now bounds the size of one run on turso's login node (31 GB): Snakemake's DAG (~20 KB per job) plus the plugin's held jobs (~10 KB per TSE job) and `plan --serve` (~1.6–2 KB per held job). On turso the pilot measured ~20 KiB per job for the whole main process with 100,000 trivial jobs (1.98 GiB) and 1.35 GB for TSE's 48,574-job `report_ari_email` ([benchmarks.md](benchmarks.md#real-cluster-the-turso-pilot-28)); on dx3, 10⁶ held TSE jobs need ~33 GB (D16), more than the login node has. Run very large workflows (hundreds of thousands of jobs) per target rather than as one DAG.
- History is per state directory; `slurm-lustre-scheduler import-history` imports earlier measurements.
- Held jobs are not durable: they are scheduled again by Snakemake after a crash.

## Example: the TSE profile

[`profiles/tse/config.yaml`](../profiles/tse/config.yaml) runs the TSE pipeline (template-switch-experiments) on turso with this executor. Use it with `snakemake --profile <repo>/profiles/tse`, or copy it into the workflow. A test checks that its keys are valid settings, that its rule names exist in TSE, and that Snakemake (the fork; in one CI job stock 9.27.2) starts the executor with it (`tests/python/test_docs.py`).

```yaml
executor: slurm-lustre
software-deployment-method: "conda"
rerun-incomplete: true
jobs: 10000000
max-jobs-per-timespan: "2000/1s"
cores: 100000
local-cores: 2
resources:
  - local_slots=2
latency-wait: 30
default-resources:
  - runtime=60
  - mem_mb=100
  - constraint="c"
printshellcmds: false
keep-going: false
scheduler: "greedy"
scheduler-subsample: 4000
config: "datadir=/home/sebschmi/git/tsalign/data"
shadow-prefix: "/home/sebschmi/git/tsalign/shadow"

slurm-lustre-max-workers: 150
slurm-lustre-hold-time: 30
slurm-lustre-target-worker-time: 3600
slurm-lustre-worker-cores: 16
slurm-lustre-worker-mem-gib: 64
slurm-lustre-calibration-runs: 20
slurm-lustre-keep-worker-dirs: "failed"
```

Compared with TSE's own turso profile (`config/turso/config.v8+.yaml`):

- **Dropped:** `default-resources` entries `clusters`, `slurm_partition`, `slurm_extra` (`--signal=SIGINT@300`), and `slurm-requeue: true`. The plugin ignores them; workers always get `--no-requeue` and their own signal.
- **`constraint`:** the default is `constraint="c"` (`default-resources`); the benchmarked rules (`tsalign`, `tsalign_preprocess`, `fpa_scan`: their runtime and memory are measured) declare `constraint="ukko&c"` in their `resources:` in TSE's Snakefile.
- **Only defaults in the profile** (Sebastian, 2026-12-09): what is specific to a rule is written in the rule in TSE's Snakefile (`constraint`, `local_slots`, `sls_input_wildcards`, `sls_version_inputs`, `sls_version_factor_by`), not in `set-resources` or per-rule plugin settings.
- **`jobs: 200` → 10000000, and `slurm-lustre-max-workers: 150`** (P10), with `max-jobs-per-timespan` raised: Snakemake hands over every ready job (it never reaches `jobs`, so its loop never spins at the limit), and the plugin caps its Slurm jobs at 150 (turso's 16 ukko nodes hold 128 default workers of 16 cores; 150 keeps ~20 % queued so that a freed node is filled at once, and stays below the 200 Slurm jobs that TSE's `jobs: 200` allowed with one Slurm job per job). TSE's `jobs: 200` also capped the local jobs, which the `local_slots` resource now does.
- **`scheduler-subsample: 4000` added** (TSE's profile already uses `scheduler: "greedy"`): bounds the greedy selector's cost per hand-over cycle (see [Running a workflow](#running-a-workflow)).
- **`local-cores: 8` → `local-cores: 2`, plus `resources: local_slots=2`**, with each of TSE's 24 local rules declaring `local_slots=1` in its `resources:` in the Snakefile: at most 2 local jobs at a time on the login node (4 cores and 31 GB, shared with Snakemake and `plan --serve`), with the fork through `local-cores`, with stock 9.27 (which ignores `local-cores`) through `local_slots`. Measured with stock 9.27.1 and with the fork: 6 local jobs of 1 s run 2 at a time with the profile and all at once without both caps; `local-cores` alone caps them only with the fork (`test_tse_profile_caps_local_jobs`).
- **`latency-wait: 60` → 30** (see above); **`printshellcmds`** off (one line per job in the main process's log; turn it on for debugging).
- **The model's choices, in TSE's rules:** the input of a `tsalign`, `fpa_scan`, `tsverify` or `tsshow` run is its test sequence pair (`sls_input_wildcards="test_sequence_name,length,seed"`); the code version of `tsalign`, `tsalign_preprocess`, `fpa_scan`, `tsverify`, `tsshow` and `generate_sequence_pair` is the hash of their `binary` input (`sls_version_inputs="binary"`; TSE rebuilds the binaries as rule outputs); the version factor of `tsalign` is split by `alignment_method` (`sls_version_factor_by`), as in the prediction evaluation.
- **Changes TSE needed (recommendations for TSE; this repository does not change it; both are done):**
  - **`compare_ts` (Q6): done** (TSE 824a316): it is now a local rule (7,513 jobs; before, as a `run:` rule, each job would have been its own Slurm job with an inner Snakemake). It declares `local_slots=1` like TSE's other local rules, so its jobs share the 2 local slots on the login node.
  - **`tsverify`: done** (TSE 7e6dd78): it now writes its marker into a directory of its own (`…/verify/verified.marker`); a check of the full TSE DAG (TSE 1bc9710) found no unordered conflicting pair of remote jobs. The problem it had: it wrote `verified.marker` into the tsalign leaf directory X, while `tsshow` (remote, unordered with it) reads `statistics-raw.toml` from the same X, and the `tsverify` jobs of the other three strategy variants read `statistics.toml` from the ground-truth leaf G (anti-diagonal/none/none), into which G's own `tsverify` writes. These are read–write conflicts, so the plugin serializes these jobs: each such pair costs a full worker round trip. Fix (Sebastian's decision): make `tsverify` a local rule (it only compares two small files; then it also declares `local_slots=1`, and its jobs share the 2 local slots), or let it write its marker into a directory of its own (e.g. `…/verify/verified.marker`, with the parent created by the plugin).
  - The `compute_statistics_*` rules (`run:`) are few and may stay fallback jobs.
- **TSE's layout otherwise:** every tsalign, fpa and evaluation job writes into its own leaf directory. Things the plugin cannot prevent:
  - the local rule `generate_named_sequence_pair` creates symlinks in the flat `test_sequences/` directory, which unrelated remote tsalign and fpa jobs read at the same time (the DAG orders it only before its own readers); the end-of-run list of possible local conflicts shows these. They are single symlink creations from the login node, so the cost is small;
  - the local rule `tsalign_statistics_files` writes `statistics.toml` into a tsalign leaf while `tsshow` may read that leaf (also in the end-of-run list); `tsalign_ari_window`/`tsalign_heli_window` are ordered before their readers;
  - tsalign's `mkdir -p '{params.cache_dir}'` is an undeclared write into the cache directory.
