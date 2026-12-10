//! The worker's in-worker retry (`sls_admission::retry`, Q9) escalates
//! exactly as the plugin does (`sls_predict::limits::Escalation`, plan §5.4):
//! the same doubled limits for the same hits, clamped to the same caps.

use sls_admission::retry::{double_limit, whole_mib_limit};
use sls_predict::limits::{escalate, Escalation, LimitKind, PredictSettings};

const MIB: u64 = 1 << 20;

#[test]
fn worker_and_plugin_double_alike() {
    let s = PredictSettings {
        mem_cap_bytes: 11_424 * MIB + 12_345,
        time_cap_s: 41_000.0,
        ..PredictSettings::default()
    };
    let mem_cap = (s.mem_cap_bytes / MIB) * MIB;
    let mut olds = vec![0.0, 0.3, 1.0, 60.0, 61.5, 3600.0, 40_000.0, 41_000.0];
    olds.extend([1.0, 256.0, 727.0, 7309.0, 11_000.0, 11_424.0].map(|m| m * MIB as f64));
    let measured = [
        0.0,
        0.5,
        1.0,
        59.9,
        100.0,
        363.5 * MIB as f64,
        8043.0 * MIB as f64,
    ];
    for &old in &olds {
        for &m in &measured {
            // Time.
            assert_eq!(
                double_limit(old, m, s.time_cap_s),
                escalate(old, m, s.time_cap_s).ok(),
                "time {old} {m}"
            );
            // Memory, in whole MiB.
            let mut e = Escalation::default();
            let plugin = e
                .on_limit_hit(LimitKind::Mem, old, m, None, &s)
                .ok()
                .map(|()| e.limits.mem_limit_bytes.unwrap());
            let worker =
                double_limit(old, m, mem_cap as f64).map(|new| whole_mib_limit(new, mem_cap));
            assert_eq!(worker, plugin, "memory {old} {m}");
        }
    }
}
