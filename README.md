# Slurm Lustre Scheduler

**Status:** under development, see issue #2. It cannot run jobs yet.

Run many small jobs in only few slurm jobs.
Use this for example in your snakemake pipeline to reduce pressure on slurm's database server, and to reduce the number of times the Snakefile is read per second (each snakemake job in slurm reads the Snakefile).

## Features

* Snakemake executor plugin
* Job separation: each slurm job has a private output directory to prevent data races that slow down Lustre.
* Resource-aware batching: small jobs are packed together into a few large slurm jobs, while the rare very large ones get their own.
* Per-job limits: a job that exceeds its memory or time limit is stopped on its own, without taking down the other jobs in the same slurm job.
* Automatic retries with more resources: a job that ran out of memory or time is retried with that limit doubled, inside the same Slurm job when the larger limit fits it, else in a later Slurm job.
* Learns from past runs: resource requests are estimated from the measured runtime and memory of earlier runs instead of hand-tuned tables.

## Layout

* `crates/`: the Rust binary `slurm-lustre-scheduler` (worker and planner) and its libraries.
* `python/snakemake_executor_plugin_slurm_lustre/`: the Snakemake executor plugin `slurm-lustre`.
* `docs/user-guide.md`: **the user guide** (installation, settings, Lustre layout rules, restarts, troubleshooting, limits); `profiles/tse/`: an example profile for the TSE pipeline on turso.
* `docs/design.md`: the design (from #1); `docs/plan.md`: the implementation plan; `docs/requirements/`: the requirements checklist, one file per part; `docs/benchmarks.md`: benchmark results (`bench/`).

## Settings

All settings with their defaults and meaning: [docs/user-guide.md](docs/user-guide.md#settings).

`snakemake --executor slurm-lustre --help` lists every plugin setting (`--slurm-lustre-<name>`, or `slurm-lustre-<name>` in a profile). Memory settings are in GiB/MiB.

A profile only sets defaults. What is specific to a rule goes into the rule's own `resources:` (strings, comma-separated names; see [Resources a rule declares](docs/user-guide.md#resources-a-rule-declares)):

```python
rule tsalign:
    resources:
        constraint="ukko&c",                       # Slurm --constraint of its worker
        sls_input_wildcards="pair_a,pair_b",       # what identifies a run's input
        sls_version_inputs="binary",               # the code version: hash of input `binary`
        sls_version_factor_by="alignment_method",  # splits the code-version factor
```

List settings (`slurm-lustre-fatal-pending-reasons`) are comma-separated strings; in a profile, write them quoted, and an empty value as `none`.

Snakemake's profile loader silently drops a YAML mapping or an empty (null) value given for a plugin setting, and turns an empty string into the profile directory's path. As a best-effort check, the plugin re-reads the profiles Snakemake used (`--profile`, `$SNAKEMAKE_PROFILE`, the workflow profile) and stops with an error if it finds such a value, unless the same setting is also given on the command line or in a later profile. The check may miss unusual setups (for example Snakemake called through its Python API), so always use the string form.

**Directory layout on Lustre.** Two jobs that write into the same directory (or one writes where the other reads) never run at the same time: the plugin serializes them, with no per-rule opt-out. So layouts such as `logs/{rule}/{sample}.log` or a flat `results/{sample}.x` must not be used: give every job its own directory, e.g. `results/{sample}/x` and `logs/{sample}/{rule}.log`.

**`--rerun-incomplete` is needed for restarts.** After a crash or kill of the Snakemake process, the outputs of its running workers carry Snakemake's incomplete markers, and without `--rerun-incomplete` Snakemake stops before the plugin can recover those workers. Keep `rerun-incomplete: true` in the profile; the plugin warns at start-up when it is not set.

**Worker temporary files.** Each worker has one TMPDIR, `tmp/` in its worker directory, shared by its tasks (`TMPDIR`, `TMP`, `TEMP`, `TEMPDIR` and `{resources.tmpdir}` point there). Only the worker's node writes there (a single Lustre client, so no directory-lock contention): the plugin never creates, reads or deletes anything in it while the worker is in the queue, and removes it only after collecting the worker.

**Fallback jobs.** Jobs without a shell command (`run:`, `script:`, ...) run an inner Snakemake in their worker, each in its own worker by default (`fallback-tasks-per-worker`). In the TSE pipeline, `compare_ts` should become a local rule or a `shell:` rule.

Rule names in per-rule settings must exist in the workflow; they may be any rule name without whitespace, `:`, `,` or `;`. Wildcard and input names must be identifiers.

The settings are validated when the executor starts. `snakemake -n` (dry run) uses Snakemake's own dry-run executor, so it does **not** validate them.

## Build and test

One wheel contains the plugin and the binary (built with [maturin](https://www.maturin.rs/)). The plugin runs on **Sebastian's Snakemake fork** 9.27.2+sls2 until Snakemake 10 (stock 9.27.x works, with known stalls); `requirements-dev.txt` installs it from its pinned git commit (pip needs `git`). Install Snakemake before the wheel; details and why the wheel only declares `snakemake>=9.27,<10`: [user guide, Installation](docs/user-guide.md#installation).

```sh
pip install -r requirements-dev.txt   # includes "snakemake @ git+https://github.com/sebschmi/snakemake.git@937723e52a4d7a303d4f148f4fcd033a6f5606ed"
maturin build --release --out dist
pip install dist/*.whl
snakemake --executor slurm-lustre --help
```

Checks (as in CI):

```sh
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
ruff check python tests && ruff format --check python tests
mypy
PYTHONPATH=python pytest              # against the source tree
SLS_REQUIRE_WHEEL=1 pytest            # against the installed wheel
```

## License

BSD 2-Clause, see [LICENSE](LICENSE).
