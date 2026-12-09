#![allow(dead_code)]

use sls_schema::protocol::{
    ColdStartResources, Distribution, Features, HeldState, PlanSettings, PlanTask, Prediction,
    TaskFlags,
};
use sls_schema::TaskId;

pub const MIB: u64 = 1 << 20;
pub const GIB: u64 = 1 << 30;

/// The plan's defaults (the hello fixture).
pub fn settings() -> PlanSettings {
    let line = include_str!("../../../../schemas/fixtures/valid/sls-plan-request.jsonl")
        .lines()
        .next()
        .unwrap();
    let hello: sls_schema::protocol::HelloRequest = sls_schema::parse_enveloped(line).unwrap();
    hello.settings
}

pub fn prediction(planned_s: f64, mem: u64) -> Prediction {
    let mem = mem.div_ceil(MIB) * MIB;
    Prediction {
        time_limit_s: (planned_s * 4.0).max(60.0),
        mem_limit_bytes: mem,
        planned_time_s: planned_s,
        admission_mem_bytes: mem,
        time: Distribution {
            mean: planned_s,
            median: planned_s,
            sd_log: 0.5,
        },
        mem: Distribution {
            mean: mem as f64,
            median: mem as f64,
            sd_log: 0.5,
        },
        cold_start: false,
    }
}

pub fn id(n: u64) -> TaskId {
    TaskId::new(n, 1)
}

pub fn task(n: u64, rule: &str, threads: u32) -> PlanTask {
    PlanTask {
        task_id: id(n),
        state: HeldState::Held,
        features: Features {
            rule: rule.into(),
            version_hash: "v1".into(),
            version_first_seen: 1.7e9,
            factor_group: None,
            wildcards: vec![("i".into(), n.to_string())],
            params: vec![],
            threads,
            input_key: None,
            resources: ColdStartResources::default(),
            constraint: None,
        },
        flags: TaskFlags::default(),
        not_before: None,
        packable_since: None,
        escalated: None,
    }
}
