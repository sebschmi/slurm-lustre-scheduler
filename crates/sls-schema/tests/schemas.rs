//! The checked-in JSON Schemas in `schemas/` must equal the generated ones.
//! Regenerate with `SLS_UPDATE_SCHEMAS=1 cargo test -p sls-schema --test schemas`.

use std::collections::BTreeSet;
use std::fs;
use std::path::PathBuf;

use sls_schema::schema::{all_schemas, schema_text};

fn schema_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../schemas")
}

#[test]
fn schemas_are_up_to_date() {
    let dir = schema_dir();
    let update = std::env::var_os("SLS_UPDATE_SCHEMAS").is_some_and(|v| v == "1");
    let mut stale = Vec::new();
    let mut names = BTreeSet::new();
    for (name, schema) in all_schemas() {
        assert!(names.insert(name), "duplicate schema file {name}");
        let path = dir.join(name);
        let text = schema_text(&schema);
        if update {
            fs::create_dir_all(&dir).unwrap();
            fs::write(&path, &text).unwrap();
        } else if fs::read_to_string(&path).ok().as_deref() != Some(text.as_str()) {
            stale.push(name);
        }
    }
    // No leftover schema files of formats that no longer exist.
    let on_disk: BTreeSet<String> = fs::read_dir(&dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.ends_with(".schema.json"))
        .collect();
    let expected: BTreeSet<String> = names.iter().map(|n| (*n).to_owned()).collect();
    assert_eq!(on_disk, expected, "unexpected schema files in schemas/");
    assert!(
        stale.is_empty(),
        "stale schema files (regenerate with SLS_UPDATE_SCHEMAS=1 cargo test -p sls-schema \
         --test schemas): {stale:?}"
    );
}
