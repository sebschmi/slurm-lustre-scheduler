//! Outcome classification (plan §3.3 step 7, #4 P3, R16) and the walltime
//! deadline (S16), as pure functions.

use sls_schema::manifest::Outcome;

use crate::sys::Exit;

/// What the worker knows when a task's main process has been reaped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EndFacts {
    pub exit: Exit,
    /// The worker SIGKILLed the task at its memory limit.
    pub mem_killed: bool,
    /// The worker SIGTERMed the task at its time limit.
    pub time_killed: bool,
    /// The leaf cgroup's `oom_kill` counter rose during the task's lifetime.
    pub oom_kill_rose: bool,
}

/// Whether an exit looks like a SIGKILL: death by signal 9, or exit status
/// 137 (a shell reporting a pipeline member killed by SIGKILL).
pub fn looks_sigkilled(exit: Exit) -> bool {
    matches!(exit, Exit::Signal(libc::SIGKILL) | Exit::Code(137))
}

/// The outcome of a task that ended while the worker was not terminating.
/// A non-zero exit can still become `interrupted` if a SIGTERM reaches the
/// worker within [`crate::INTERRUPT_WINDOW`] (the worker then writes a
/// second `finished` line; the last line wins).
pub fn classify(facts: EndFacts) -> Outcome {
    if facts.exit == Exit::Code(0) {
        Outcome::Ok
    } else if facts.mem_killed {
        Outcome::MemLimit
    } else if facts.time_killed {
        Outcome::TimeLimit
    } else if looks_sigkilled(facts.exit) && facts.oom_kill_rose {
        Outcome::OomKilled
    } else if looks_sigkilled(facts.exit) {
        Outcome::ErrorSigkill
    } else {
        Outcome::Error
    }
}

/// The Unix time at which the job's walltime ends: `SLURM_JOB_END_TIME`
/// if set, else `SLURM_JOB_START_TIME` + walltime, else the worker's own
/// start + walltime (S16).
pub fn job_end_time(
    end_time: Option<&str>,
    start_time: Option<&str>,
    own_start: f64,
    walltime_s: f64,
) -> f64 {
    let parse = |v: Option<&str>| {
        v.and_then(|v| v.trim().parse::<f64>().ok())
            .filter(|v| *v > 0.0)
    };
    if let Some(end) = parse(end_time) {
        end
    } else if let Some(start) = parse(start_time) {
        start + walltime_s
    } else {
        own_start + walltime_s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn facts(exit: Exit) -> EndFacts {
        EndFacts {
            exit,
            mem_killed: false,
            time_killed: false,
            oom_kill_rose: false,
        }
    }

    #[test]
    fn classification() {
        assert_eq!(classify(facts(Exit::Code(0))), Outcome::Ok);
        assert_eq!(classify(facts(Exit::Code(1))), Outcome::Error);
        assert_eq!(classify(facts(Exit::Signal(15))), Outcome::Error);
        assert_eq!(classify(facts(Exit::Signal(9))), Outcome::ErrorSigkill);
        assert_eq!(classify(facts(Exit::Code(137))), Outcome::ErrorSigkill);
        let oom = |exit| EndFacts {
            oom_kill_rose: true,
            ..facts(exit)
        };
        assert_eq!(classify(oom(Exit::Signal(9))), Outcome::OomKilled);
        assert_eq!(classify(oom(Exit::Code(137))), Outcome::OomKilled);
        // A rise alone does not make an ordinary failure an OOM kill.
        assert_eq!(classify(oom(Exit::Code(1))), Outcome::Error);
        // The worker's own kills take precedence over the cgroup counter.
        let mem = EndFacts {
            mem_killed: true,
            ..oom(Exit::Signal(9))
        };
        assert_eq!(classify(mem), Outcome::MemLimit);
        let time = EndFacts {
            time_killed: true,
            ..facts(Exit::Signal(15))
        };
        assert_eq!(classify(time), Outcome::TimeLimit);
        // A task that exits 0 after the time-limit SIGTERM succeeded.
        let time_ok = EndFacts {
            time_killed: true,
            ..facts(Exit::Code(0))
        };
        assert_eq!(classify(time_ok), Outcome::Ok);
    }

    #[test]
    fn deadline_from_slurm_job_end_time() {
        assert_eq!(job_end_time(Some("2000"), Some("100"), 50.0, 600.0), 2000.0);
        assert_eq!(job_end_time(None, Some("100"), 50.0, 600.0), 700.0);
        assert_eq!(
            job_end_time(Some("garbage"), Some("100"), 50.0, 600.0),
            700.0
        );
        assert_eq!(job_end_time(Some("0"), None, 50.0, 600.0), 650.0);
        assert_eq!(job_end_time(None, None, 50.0, 600.0), 650.0);
    }
}
