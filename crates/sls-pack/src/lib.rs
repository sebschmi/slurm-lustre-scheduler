//! Holding decision and packing of held tasks into workers (Slurm jobs) for
//! `plan --serve` (plan §4.1, §4.2). Pure and deterministic: no I/O, no
//! clock.
//!
//! - [`planner`]: the held set and the holding rules (incl. calibration).
//! - [`pack`]: filling workers, worker size, memory accounting, walltime.
//! - [`sim`]: the adapter to the shared admission rule (`sls-admission`).

pub mod pack;
pub mod planner;
pub mod sim;

pub use pack::{Cores, Fill, Item, PackConfig, Planned};
pub use planner::{CalibrationOracle, FixedOracle, GroupKey, HoldConfig, PackOutcome, Planner};
