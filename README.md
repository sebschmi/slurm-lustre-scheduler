# Slurm Lustre Scheduler

Run many small jobs in only few slurm jobs.
Use this for example in your snakemake pipeline to reduce pressure on slurm's database server, and to reduce the number of times the Snakefile is read per second (each snakemake job in slurm reads the Snakefile).

## Features

* Snakemake executor plugin
* Job separation: each slurm job has a private output directory to prevent data races that slow down Lustre.
