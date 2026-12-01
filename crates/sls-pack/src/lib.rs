//! Holding decision and packing of held tasks into workers (Slurm jobs),
//! including the worker walltime.
//!
//! Placeholder: implemented in part P5 (see `docs/plan.md` §4.1 and §4.2).

/// Walltime of a normal worker: `makespan × slack + extra`, in seconds,
/// capped at `cap_s`. Placeholder for plan §4.2 step 3.
pub fn worker_walltime_s(makespan_s: u64, slack: f64, extra_s: u64, cap_s: u64) -> u64 {
    let walltime = (makespan_s as f64 * slack).ceil() as u64 + extra_s;
    walltime.min(cap_s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn walltime_adds_slack_and_extra_and_respects_the_cap() {
        assert_eq!(worker_walltime_s(1000, 1.3, 300, 3600), 1600);
        assert_eq!(worker_walltime_s(10_000, 1.3, 300, 3600), 3600);
    }
}
