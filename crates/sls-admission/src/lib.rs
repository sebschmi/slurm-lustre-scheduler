//! The admission rule of slurm-lustre-scheduler: which waiting task a worker
//! starts next. One function, shared by the worker (`sls-worker`) and the
//! packing simulation (`sls-pack`), so that the simulated concurrency equals
//! the worker's (plan §3.3 step 1, §4.2).
//!
//! Placeholder: implemented in part P2. It depends only on `sls-schema`.

/// Free resources of a worker at one moment. Seconds are f64, as in all
/// formats (`sls-schema`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Free {
    pub cores: u32,
    pub mem_bytes: u64,
    /// Remaining walltime − grace − 60 s, in seconds.
    pub time_s: f64,
}

/// What a task needs to be admitted.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Need {
    pub threads: u32,
    pub admission_mem_bytes: u64,
    pub planned_time_s: f64,
}

/// Whether a task fits the free resources (plan §3.3 step 1).
pub fn fits(free: Free, need: Need) -> bool {
    free.cores >= need.threads
        && free.mem_bytes >= need.admission_mem_bytes
        && free.time_s >= need.planned_time_s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_task_fits_only_if_cores_memory_and_time_suffice() {
        let free = Free {
            cores: 4,
            mem_bytes: 1000,
            time_s: 600.0,
        };
        let need = Need {
            threads: 4,
            admission_mem_bytes: 1000,
            planned_time_s: 600.0,
        };
        assert!(fits(free, need));
        assert!(!fits(free, Need { threads: 5, ..need }));
        assert!(!fits(
            free,
            Need {
                admission_mem_bytes: 1001,
                ..need
            }
        ));
        assert!(!fits(
            free,
            Need {
                planned_time_s: 601.0,
                ..need
            }
        ));
    }
}
