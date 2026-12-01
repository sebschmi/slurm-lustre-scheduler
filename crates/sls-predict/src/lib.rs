//! Resource prediction for slurm-lustre-scheduler: run history, the additive
//! model with shrunk group means, request quantiles and retry escalation.
//!
//! Placeholder: implemented in part P4 (see `docs/plan.md` §5).

/// Escalation factor for the limit that failed (design: "double only the
/// limit that failed").
pub const LIMIT_ESCALATION_FACTOR: f64 = 2.0;

/// New limit after a limit hit: `factor × max(old limit, measured peak)`.
/// Placeholder for the escalation of plan §5.4 (clamping to the caps comes later).
pub fn escalate(old_limit: f64, measured_peak: f64) -> f64 {
    LIMIT_ESCALATION_FACTOR * old_limit.max(measured_peak)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escalation_doubles_the_larger_of_limit_and_peak() {
        assert_eq!(escalate(10.0, 4.0), 20.0);
        assert_eq!(escalate(10.0, 12.0), 24.0);
    }
}
