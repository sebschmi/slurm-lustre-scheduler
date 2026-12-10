# Requirements checklist

The requirements of slurm-lustre-scheduler, one file per part of the plan (`docs/plan.md` §6), as required by plan §7. Each file lists the requirements its part implements, each with the test that covers it.

| Part | Issue | File | Contents |
|---|---|---|---|
| P0 | #11 | [P0.md](P0.md) | skeleton, packaging, settings, refusals, self-test, CI |
| P1 | #12 | [P1.md](P1.md) | formats, versions, `check` |
| P2 | #13 | [P2.md](P2.md) | worker (`run`), admission |
| P3 | #14 | [P3.md](P3.md) | fake Slurm |
| P4 | #15 | [P4.md](P4.md) | resource prediction |
| P5 | #16 | [P5.md](P5.md) | holding, packing, `plan --serve` |
| P6 | #17 | [P6.md](P6.md) | plugin core |
| P7 | #18 | [P7.md](P7.md) | restart, recovery, history |
| P8 | #19 | [P8.md](P8.md) | documentation, benchmarks, pilot plan |
| P9 | #30 | [P9.md](P9.md) | main-process performance of the plugin |
| P10 | #32 | [P10.md](P10.md) | the worker cap (`max_workers`) instead of Snakemake's `jobs:` limit |
| P11 | #34 | [P11.md](P11.md) | the plugin uses Sebastian's Snakemake fork (pinned), stock 9.27.x still supported |
| P12 | #28 | [P12.md](P12.md) | fixes from the turso pilot: retry limits, interpreter check, Ctrl-C end record, node memory cap, calibration waits for the refit |
| P13 | — | [P13.md](P13.md) | rule-specific choices are the rules' resources: `constraint`, `sls_input_wildcards`, `sls_version_inputs`, `sls_version_factor_by` (no per-rule settings) |

Each part's issue holds its checklist, its review findings and their resolutions. The tracking issue is #2.

## Sources

Every row has one source:

- **the design**, #1, by section;
- **design review round 1**, #3: resolutions `D1`–`D22`;
- **plan review round 1**, #4: findings `P1`–`P30`, written `#4 P3` here to keep them apart from the part names;
- **plan review round 2**, #5: findings `R1`–`R26`;
- **plan review round 3**, #6: findings `S1`–`S22`;
- **plan review round 4**, #7: findings `T1`–`T14`;
- **plan review round 5**, #8: findings `U1`–`U9`;
- **plan review round 6**, #9: findings `V1`–`V5`;
- **plan review round 7**, #10: findings `W1`–`W8` (verdict: OK to implement; plan v8 is the accepted plan);
- **part reviews**: e.g. P0 review rounds 1 and 2 (#11): findings `C1`–`C12` and `E1`–`E7`, written `#11 C1`;
- **the plan** itself (`docs/plan.md`, §n), where a requirement comes from a plan choice.

## Row ids

| prefix | meaning |
|---|---|
| `A` | design: architecture |
| `W` | design: worker |
| `T` | design: what the worker runs per task |
| `F` | design: jobs without a rendered command (fallback) |
| `H` | design: holding ready jobs |
| `C` | design: no conflicting jobs at the same time |
| `G` | design: workers go dark |
| `M` | design: resource prediction (model) |
| `K` | design: cluster facts (turso) |
| `D` | design review round 1 (#3) |
| `#4 P`, `R`, `S`, `T`, `U`, `V`, `W` | plan reviews rounds 1–7 (#4–#10) |
| `#11 C` | P0 review round 1 (#11), in P0.md |
| `X` | plan choices without a review id |

Ids are unique within a file. A design requirement is listed in the part that implements its core, and the column **also** names the other parts. A review finding whose resolution touches several parts can appear in several files, each row with that part's aspect of it.

## Columns

- **requirement:** a short statement, as the plan (v8) implements it.
- **source:** see above.
- **also:** other parts that contribute.
- **test:** the covering test. Written tests are in `code`, with their file. Planned tests are in *italics*; their part turns them into real tests.
- **Q:** the design question the row depends on (Q1–Q10 and A1 are answered, see below). While a question is open, the recommended option is the provisional default (a setting where possible), and the part's PR lists it.
  - Q1–Q9: design review round 1 (#3); Q10: plan review round 2 (#5).
  - `I1`–`I3`: interpretations of design sentences (#4); I2 and I3 are confirmed (#4), I1 stands unless Sebastian objects.
  - `A1`: plan review round 3 (#6) asked for owner acknowledgement of a change to D19 (fatal pending reasons); answered (see below).

## Answered questions (Sebastian, #3, 2026-12-01)

Q1–Q10 and A1 are answered. I2 (`--rerun-incomplete` is required; the plugin warns at start-up without it) and I3 (one TMPDIR per worker; the plugin never touches a worker's `tmp/` while the worker is queued or running) are confirmed (#4); I1 stands unless Sebastian objects.

| Q | decision | setting(s) | parts |
|---|---|---|---|
| Q1 | the plugin creates all output/log parent dirs in the main process before `sbatch`; the worker never creates directories outside its own worker dir | none (`worker_creates_dirs` removed) | P2, P6 |
| Q2 | the conflict rule stays strict: a job never conflicts with itself, no per-rule opt-out; layouts like `logs/{rule}/{sample}.log` or a flat `results/{sample}.x` must not be used on Lustre | none (`shared_dirs_ok` removed) | P6 |
| Q3 | the calibration hold rule is adopted (sample of 20 random runs in one short worker, max wait 20 min) | `calibration_runs`, `calibration_max_wait` | P4, P5 |
| Q4 | plan with the mean; the median is used only for ordering | `plan_time_statistic` (default mean) | P5 |
| Q5 | admit by kill limits; `--mem` sized to the kill limits of the tasks planned to run together | `admission_memory` (default limit) | P2, P5 |
| Q6 | fallback jobs one per worker by default; optional sequential batching (one worker runs several fallback tasks one after another); in TSE, `compare_ts` should become a local or `shell:` rule | `fallback_tasks_per_worker` (default 1) | P5, P6 |
| Q7 | cap at 11 h 30 min; a run that hits the cap is reported as an error with a clear message | `max_walltime` (default 41400 s) | P5, P6 |
| Q9 | the worker never retries a task itself; retries stay in `plan` (revisit after the pilot). Revisited 2026-12-10 (pilot S7): the worker retries a time/memory limit hit itself when the doubled limit fits it (plan §3.3 step 7a) | `disable_worker_retries` (default false) | P2, P5, worker retries |
| Q10 | at most 2000 runs per worker | `max_tasks_per_worker` (default 2000) | P5 |
| A1 | `BadConstraints`, `PartitionConfig`, `QOSMax*PerJob*` are fatal for now, after 2 consecutive polls spanning `fatal_pending_min_s` (300 s); the cancel is logged at error level and as a `worker_cancelled` event in the run index | `fatal_pending_reasons`, `fatal_pending_min_s` | P6 |
| Q8 | option (ii): one stdout and one stderr stream per worker (`output.out`, `output.err`) with per-task extents in the manifest; per-task files `tasks/<id>.out\|.err` for failed tasks (or all) | `task_output_files` (default failed) | P2, P6 |

## Open questions and their provisional settings

| Q | provisional default | setting(s) | parts |
|---|---|---|---|

## Updating

Every part updates its file (and rows of others it touches): it turns planned test names into real ones and adds the requirements its review rounds add. P8 reviews all files against #1 and #3–#10.
