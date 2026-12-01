//! JSON Schema export. The files in `schemas/` are generated from the
//! types here and checked in; a test fails if they are stale. Regenerate
//! with `SLS_UPDATE_SCHEMAS=1 cargo test -p sls-schema --test schemas`.

use schemars::generate::SchemaSettings;
use schemars::JsonSchema;

use crate::batch::Batch;
use crate::common::{Format, Layout};
use crate::history::{HistoryCompacted, HistoryRecord, ModelSnapshot};
use crate::index::{ActiveLine, Claim, RunIndexHeader, RunIndexLine, WorkerTasks};
use crate::manifest::{ManifestHeader, ManifestLine};
use crate::protocol::{PlanReply, PlanRequest};

/// The schema files of a format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SchemaFiles {
    /// The schema of the header line of a JSONL file with a header.
    pub header: Option<&'static str>,
    /// The schema of the document, of each line of a self-describing JSONL
    /// file, or of each line after the header. For the plan protocol, the
    /// first line (`hello`) also matches it.
    pub body: &'static str,
}

/// The names of the schema files of `format` in `schemas/`.
pub const fn schema_files(format: Format) -> SchemaFiles {
    let (header, body) = match format {
        Format::Batch => (None, "sls-batch.schema.json"),
        Format::Manifest => (
            Some("sls-manifest.header.schema.json"),
            "sls-manifest.schema.json",
        ),
        Format::RunIndex => (
            Some("sls-run-index.header.schema.json"),
            "sls-run-index.schema.json",
        ),
        Format::Active => (None, "sls-active.schema.json"),
        Format::Tasks => (None, "sls-tasks.schema.json"),
        Format::History => (None, "sls-history.schema.json"),
        Format::HistoryCompacted => (None, "sls-history-compacted.schema.json"),
        Format::Model => (None, "sls-model.schema.json"),
        Format::Claim => (None, "sls-claim.schema.json"),
        // The first line is a request/reply too, so there is no separate
        // header schema.
        Format::PlanRequest => (None, "sls-plan-request.schema.json"),
        Format::PlanReply => (None, "sls-plan-reply.schema.json"),
    };
    SchemaFiles { header, body }
}

fn generate<T: JsonSchema>() -> serde_json::Value {
    let generator = SchemaSettings::draft2020_12().into_generator();
    let mut schema = generator.into_root_schema_for::<T>().to_value();
    add_integer_bounds(&mut schema);
    schema
}

/// schemars marks integer widths only with `format` (which validators
/// ignore); add the bounds of the Rust types as `minimum`/`maximum`.
fn add_integer_bounds(value: &mut serde_json::Value) {
    match value {
        serde_json::Value::Object(map) => {
            let bounds: Option<(i64, u64)> = match map.get("format").and_then(|f| f.as_str()) {
                Some("uint32") => Some((0, u64::from(u32::MAX))),
                Some("uint64") => Some((0, u64::MAX)),
                Some("int32") => Some((i64::from(i32::MIN), i32::MAX as u64)),
                _ => None,
            };
            if let Some((min, max)) = bounds {
                map.insert("minimum".into(), min.into());
                map.insert("maximum".into(), max.into());
            }
            map.values_mut().for_each(add_integer_bounds);
        }
        serde_json::Value::Array(items) => items.iter_mut().for_each(add_integer_bounds),
        _ => {}
    }
}

/// Every schema file: (file name, schema).
pub fn all_schemas() -> Vec<(&'static str, serde_json::Value)> {
    let mut schemas = Vec::new();
    for format in Format::ALL {
        let files = schema_files(format);
        let (header, body) = match format {
            Format::Batch => (None, generate::<Batch>()),
            Format::Manifest => (
                Some(generate::<ManifestHeader>()),
                generate::<ManifestLine>(),
            ),
            Format::RunIndex => (
                Some(generate::<RunIndexHeader>()),
                generate::<RunIndexLine>(),
            ),
            Format::Active => (None, generate::<ActiveLine>()),
            Format::Tasks => (None, generate::<WorkerTasks>()),
            Format::History => (None, generate::<HistoryRecord>()),
            Format::HistoryCompacted => (None, generate::<HistoryCompacted>()),
            Format::Model => (None, generate::<ModelSnapshot>()),
            Format::Claim => (None, generate::<Claim>()),
            Format::PlanRequest => (None, generate::<PlanRequest>()),
            Format::PlanReply => (None, generate::<PlanReply>()),
        };
        debug_assert_eq!(
            header.is_some(),
            format.layout() == Layout::JsonlWithHeader
                && !matches!(format, Format::PlanRequest | Format::PlanReply)
        );
        if let (Some(name), Some(schema)) = (files.header, header) {
            schemas.push((name, schema));
        }
        schemas.push((files.body, body));
    }
    schemas
}

/// The text of a schema file: pretty JSON with a trailing newline.
pub fn schema_text(schema: &serde_json::Value) -> String {
    let mut text = serde_json::to_string_pretty(schema).expect("schemas serialize");
    text.push('\n');
    text
}
