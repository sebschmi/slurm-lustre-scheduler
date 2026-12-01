//! The worker behind `slurm-lustre-scheduler run <worker-dir>`: it runs the
//! tasks of one batch inside one Slurm job, enforces per-task time and memory
//! limits and writes the result manifest.
//!
//! Placeholder: implemented in part P2 (see `docs/plan.md` §1.3 and §3.3).

/// Name of the file the worker reads its batch from, inside its directory.
pub const BATCH_FILE_NAME: &str = "batch.json";

/// Name of the append-only result manifest, inside the worker directory.
pub const MANIFEST_FILE_NAME: &str = "manifest.jsonl";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_names_are_distinct_plain_names() {
        assert_ne!(BATCH_FILE_NAME, MANIFEST_FILE_NAME);
        assert!(!BATCH_FILE_NAME.contains('/'));
        assert!(!MANIFEST_FILE_NAME.contains('/'));
    }
}
