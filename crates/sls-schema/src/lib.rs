//! Serde types of every file and stream format of slurm-lustre-scheduler
//! (`batch.json`, `manifest.jsonl`, `index.jsonl`, history records and the
//! `plan` protocol), and their JSON Schema export.
//!
//! Placeholder: the formats are defined in part P1 (see `docs/plan.md` §3).

/// The current version of every format. Every JSON document and every first
/// JSONL line carries `"format": "<name>", "version": <int>`, and readers
/// reject versions they do not know (D17).
pub const FORMAT_VERSION: u32 = 1;

/// Returns whether a reader of this build understands `version`.
pub fn is_supported_version(version: u32) -> bool {
    version == FORMAT_VERSION
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_current_version_is_supported() {
        assert!(is_supported_version(FORMAT_VERSION));
        assert!(!is_supported_version(FORMAT_VERSION + 1));
        assert!(!is_supported_version(0));
    }
}
