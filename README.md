# Slurm Lustre Scheduler

Run many small jobs in only few slurm jobs.
Use this for example in your snakemake pipeline to reduce pressure on slurm's database server, and to reduce the number of times the Snakefile is read per second (each snakemake job in slurm reads the Snakefile).

## Features

* Snakemake executor plugin
* Job separation: each slurm job has a private output directory to prevent data races that slow down Lustre.
* Resource-aware batching: small jobs are packed together into a few large slurm jobs, while the rare very large ones get their own.
* Per-job limits: a job that exceeds its memory or time limit is stopped on its own, without taking down the other jobs in the same slurm job.
* Automatic retries with more resources: jobs that ran out of memory or time are requeued into a later slurm job with larger limits.
* Learns from past runs: resource requests are estimated from the measured runtime and memory of earlier runs instead of hand-tuned tables.
