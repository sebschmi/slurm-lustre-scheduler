"""Tests of the Python mirror of the formats (``formats.py``) against the
golden fixtures and the generated JSON Schemas in ``schemas/``. The Rust
crate sls-schema runs the same fixture checks
(crates/sls-schema/tests/fixtures.rs), so both languages accept, refuse and
re-serialize the fixtures identically."""

import dataclasses
import json
import math
import os
import types
import typing
from pathlib import Path
from typing import Any, get_args, get_origin

import jsonschema  # type: ignore[import-untyped]
import pytest

from snakemake_executor_plugin_slurm_lustre import formats as f

SCHEMAS = Path(__file__).resolve().parents[2] / "schemas"
FIXTURES = SCHEMAS / "fixtures"
VALID = sorted((FIXTURES / "valid").iterdir())
INVALID = sorted(
    (kind.name, path)
    for kind in (FIXTURES / "invalid").iterdir()
    for path in kind.iterdir()
)

#: Format → (header schema file or None, body schema file), as Rust's
#: schema::schema_files.
SCHEMA_FILES = {
    "sls-batch": (None, "sls-batch.schema.json"),
    "sls-manifest": ("sls-manifest.header.schema.json", "sls-manifest.schema.json"),
    "sls-run-index": (
        "sls-run-index.header.schema.json",
        "sls-run-index.schema.json",
    ),
    "sls-active": (None, "sls-active.schema.json"),
    "sls-tasks": (None, "sls-tasks.schema.json"),
    "sls-history": (None, "sls-history.schema.json"),
    "sls-history-compacted": (None, "sls-history-compacted.schema.json"),
    "sls-model": (None, "sls-model.schema.json"),
    "sls-claim": (None, "sls-claim.schema.json"),
    "sls-plan-request": (
        "sls-plan-request.header.schema.json",
        "sls-plan-request.schema.json",
    ),
    "sls-plan-reply": (
        "sls-plan-reply.header.schema.json",
        "sls-plan-reply.schema.json",
    ),
}


def named_format(path: Path) -> str:
    return path.name.split(".")[0].split("--")[0]


def schema(name: str) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads((SCHEMAS / name).read_text())
    return loaded


def test_every_format_has_schemas_and_fixtures() -> None:
    assert set(SCHEMA_FILES) == set(f.FORMAT_VERSIONS) == set(f.FORMAT_LAYOUTS)
    on_disk = {p.name for p in SCHEMAS.glob("*.schema.json")}
    assert on_disk == {n for pair in SCHEMA_FILES.values() for n in pair if n}
    assert {named_format(p) for p in VALID} == set(f.FORMAT_VERSIONS)


# ---------------------------------------------------------------------------
# Fixtures: accepted, refused, canonical.


@pytest.mark.parametrize("path", VALID, ids=lambda p: p.name)
def test_valid_fixture_round_trip(path: Path) -> None:
    """A valid fixture is accepted and re-serializes to the same bytes."""
    data = path.read_bytes()
    result = f.check_bytes(data)
    assert result.format == named_format(path)
    originals = [
        line
        for number, line in enumerate(data.decode().split("\n"), start=1)
        if line.strip(" \t\r") and number not in result.read.torn
    ]
    assert result.canonical == originals


@pytest.mark.parametrize(("kind", "path"), INVALID, ids=str)
def test_invalid_fixture_has_its_kind(kind: str, path: Path) -> None:
    with pytest.raises(f.FormatError) as error:
        f.check_bytes(path.read_bytes())
    assert error.value.kind == kind, str(error.value)


def test_reject_unknown_version() -> None:
    with pytest.raises(f.FormatError, match="sls-batch version 2 is not supported"):
        f.check_bytes(
            (FIXTURES / "invalid/version/sls-batch--version-2.json").read_bytes()
        )
    with pytest.raises(f.FormatError) as error:
        f.check_bytes(
            (FIXTURES / "invalid/version/sls-manifest--version-2.jsonl").read_bytes()
        )
    assert (error.value.kind, error.value.line) == ("version", 1)
    with pytest.raises(f.FormatError) as error:
        f.check_bytes(
            (
                FIXTURES / "invalid/version/sls-active--second-line-version-2.jsonl"
            ).read_bytes()
        )
    assert (error.value.kind, error.value.line) == ("version", 2)
    text = (FIXTURES / "valid/sls-batch.json").read_text()
    with pytest.raises(f.FormatError) as error:
        f.parse_document(f.Batch, text.replace('"version":1', '"version":2'))
    assert error.value.kind == "version"
    for version in (0, 2, "1", 1.0, True, None):
        assert not f.is_supported_version("sls-batch", version)
    assert f.is_supported_version("sls-batch", 1)


# ---------------------------------------------------------------------------
# The fixtures against the generated JSON Schemas.


def _validator(name: str) -> jsonschema.Draft202012Validator:
    return jsonschema.Draft202012Validator(schema(name))


def _schema_errors(path: Path) -> list[str]:
    """Validates each line (or the document) of a file against the schemas
    of the format the file is named after."""
    fmt = named_format(path)
    header, body = SCHEMA_FILES[fmt]
    text = path.read_text()
    if f.FORMAT_LAYOUTS[fmt] == "document":
        values = [json.loads(text)]
    else:
        values = []
        lines = text.split("\n")
        for line in lines[:-1]:  # the part after the last newline is torn
            if not line.strip() or not f.is_json(line):
                continue  # blank or torn
            values.append(json.loads(line))
    errors = []
    for i, value in enumerate(values):
        name = header if (i == 0 and header) else body
        errors += [e.message for e in _validator(name).iter_errors(value)]
    return errors


@pytest.mark.parametrize("path", VALID, ids=lambda p: p.name)
def test_fixtures_validate_against_schemas(path: Path) -> None:
    assert _schema_errors(path) == []


@pytest.mark.parametrize(
    ("kind", "path"),
    [(k, p) for k, p in INVALID if k in ("schema", "version")],
    ids=str,
)
def test_structurally_invalid_fixtures_fail_the_schemas(kind: str, path: Path) -> None:
    if "duplicate-key" in path.name or "duplicate-env-key" in path.name:
        # JSON Schema sees parsed objects, so duplicate keys are invisible
        # to it; the readers refuse them.
        with pytest.raises(f.FormatError, match="duplicate"):
            f.check_bytes(path.read_bytes())
        return
    assert _schema_errors(path), f"{kind} fixture passes the schemas"


def _without_null(hint: Any) -> Any:
    args = get_args(hint)
    assert type(None) in args, hint
    (inner,) = [a for a in args if a is not type(None)]
    return inner


def _is_record_union(prop: dict[str, Any]) -> bool:
    """A tagged union of records (not a record with a `oneOf` constraint)."""
    return (
        "oneOf" in prop
        and "properties" not in prop
        and any("properties" in alt for alt in prop["oneOf"])
    )


def _enum_values(prop: dict[str, Any]) -> list[Any] | None:
    """The values of an enum schema (``enum``, ``const``, or a ``oneOf`` of
    them), or None if it is not one."""
    if "const" in prop or "enum" in prop:
        return list(prop.get("enum", [prop.get("const")]))
    if "oneOf" in prop and "type" not in prop:
        if _is_record_union(prop):
            return None  # a tagged union of records
        return [v for alt in prop["oneOf"] for v in _enum_values(alt) or []]
    return None


def _python_type_matches(  # noqa: PLR0912
    hint: Any, prop: dict[str, Any], defs: dict[str, Any]
) -> None:
    """Checks that a Python field type and a schema property agree."""
    if "$ref" in prop:
        prop = defs[prop["$ref"].split("/")[-1]]
    if "anyOf" in prop:  # Option<struct>: [{"$ref"}, {"type": "null"}]
        non_null = [p for p in prop["anyOf"] if p != {"type": "null"}]
        assert len(non_null) == 1
        _python_type_matches(_without_null(hint), non_null[0], defs)
        return
    schema_type = prop.get("type")
    if isinstance(schema_type, list):  # Option<scalar>: ["integer", "null"]
        assert "null" in schema_type
        (inner_type,) = [t for t in schema_type if t != "null"]
        _python_type_matches(_without_null(hint), {**prop, "type": inner_type}, defs)
        return
    origin = get_origin(hint)
    if _is_record_union(prop):
        _union_matches(hint, prop["oneOf"], defs)
        return
    values = _enum_values(prop)
    if values is not None:
        assert origin is typing.Literal, hint
        assert set(get_args(hint)) == set(values), hint
        return
    if schema_type == "integer":
        assert origin is typing.Annotated, hint
        assert get_args(hint)[1] == (prop["minimum"], prop["maximum"]), hint
    elif schema_type == "number":
        assert hint is float
    elif schema_type == "boolean":
        assert hint is bool
    elif schema_type == "string" and "pattern" in prop:
        assert prop["pattern"] == hint.PATTERN, hint
    elif schema_type == "string":
        assert hint is str, hint
    elif schema_type == "array" and "prefixItems" in prop:
        assert origin is tuple, hint
        assert len(get_args(hint)) == len(prop["prefixItems"]), hint
    elif schema_type == "array":
        assert origin is list, hint
        _python_type_matches(get_args(hint)[0], prop["items"], defs)
    elif schema_type == "object" and "properties" in prop:
        _record_matches(hint, prop, defs)
    elif schema_type == "object":
        assert origin is dict, hint
        additional = prop["additionalProperties"]
        if additional is not True:
            _python_type_matches(get_args(hint)[1], additional, defs)
    else:
        raise AssertionError(f"unexpected schema {prop}")


def _record_matches(cls: Any, obj: dict[str, Any], defs: dict[str, Any]) -> None:
    hints = typing.get_type_hints(cls, include_extras=True)
    fields = dataclasses.fields(cls)
    expected = [x.name for x in fields]
    if cls.FORMAT is not None:
        expected = ["format", "version", *expected]
    if cls.TAG_FIELD is not None:
        expected = [cls.TAG_FIELD, *expected]
    properties = obj["properties"]
    assert set(properties) == set(expected), cls
    # Required fields appear in declaration order (the Rust order, which is
    # also the order on the wire).
    required = [n for n in expected if n in obj.get("required", [])]
    assert obj.get("required", []) == required, cls
    optional = {x.name for x in fields if x.default is not dataclasses.MISSING}
    assert set(expected) - set(required) == optional, cls
    assert obj["additionalProperties"] is False, cls
    for x in fields:
        _python_type_matches(hints[x.name], properties[x.name], defs)


def _union_matches(
    hint: Any, variants: list[dict[str, Any]], defs: dict[str, Any]
) -> None:
    """A tagged union: one Python class per variant, matched by tag."""
    members = _union_members(hint)
    assert len(members) == len(variants), hint
    tag_field = members[0].TAG_FIELD
    by_tag = {m.TAG: m for m in members}
    for variant in variants:
        _record_matches(
            by_tag[variant["properties"][tag_field]["const"]], variant, defs
        )


def _union_members(hint: Any) -> list[Any]:
    assert get_origin(hint) in (typing.Union, types.UnionType)
    return list(get_args(hint))


@pytest.mark.parametrize(
    ("schema_file", "python"),
    [
        ("sls-batch.schema.json", f.Batch),
        ("sls-manifest.header.schema.json", f.ManifestHeader),
        ("sls-manifest.schema.json", f.ManifestLine),
        ("sls-run-index.header.schema.json", f.RunIndexHeader),
        ("sls-run-index.schema.json", f.RunIndexLine),
        ("sls-active.schema.json", f.ActiveLine),
        ("sls-tasks.schema.json", f.WorkerTasks),
        ("sls-history.schema.json", f.HistoryRecord),
        ("sls-history-compacted.schema.json", f.HistoryCompacted),
        ("sls-model.schema.json", f.ModelSnapshot),
        ("sls-claim.schema.json", f.Claim),
        ("sls-plan-request.header.schema.json", f.HelloRequest),
        ("sls-plan-request.schema.json", f.PlanRequest),
        ("sls-plan-reply.header.schema.json", f.HelloReply),
        ("sls-plan-reply.schema.json", f.PlanReply),
    ],
)
def test_python_types_match_schemas(schema_file: str, python: Any) -> None:
    """The Python mirror has exactly the fields, types, optionality and
    order of the Rust types (via their generated schemas)."""
    root = schema(schema_file)
    defs = root.get("$defs", {})
    if "oneOf" in root and "properties" not in root:
        _union_matches(python, root["oneOf"], defs)
    else:
        _record_matches(python, root, defs)
    # Named definitions with properties are Python classes of the same name.
    for name, definition in defs.items():
        if "properties" in definition:
            _record_matches(f.RECORD_TYPES[name], definition, defs)


# ---------------------------------------------------------------------------
# Behaviour.


def test_float_formatting_matches_rust() -> None:
    lines = (FIXTURES / "floats.txt").read_text().split()
    assert len(lines) > 300
    for line in lines:
        assert f.format_float(float(line)) == line


def test_batch_round_trip() -> None:
    text = (FIXTURES / "valid/sls-batch.json").read_text()
    batch = f.parse_document(f.Batch, text)
    assert f.to_canonical(batch) + "\n" == text
    assert batch.worker.walltime_s == 2700.0
    assert [t.task_id for t in batch.tasks_in_order()] == ["7-2", "12-1"]
    assert batch.tasks[1].kind == "fallback"
    assert batch.tasks[0].outputs[1].is_directory
    assert f.parse_document(f.Batch, f.to_canonical(batch)) == batch
    # Integers in float fields are written as floats, like Rust.
    changed = f.parse_document(
        f.Batch, text.replace('"grace_s":300.0', '"grace_s":300')
    )
    assert f.to_canonical(changed) + "\n" == text
    script = f.parse_document(
        f.Batch, (FIXTURES / "valid/sls-batch--script-file.json").read_text()
    )
    assert script.tasks[0].args is None
    assert script.tasks[0].script_file
    assert script.worker.memory_events_path


def _manifest(name: str) -> f.JsonlRead:
    return f.read_with_header(
        f.ManifestHeader, f.ManifestLine, (FIXTURES / name).read_bytes()
    )


def test_manifest_last_line_wins() -> None:
    read = _manifest("valid/sls-manifest--last-line-wins.jsonl")
    summary = f.ManifestSummary.from_lines(read.lines)
    last = summary.tasks[f.TaskId.make(12, 1)]
    assert isinstance(last, f.ManifestFinished)
    assert last.outcome == "interrupted"
    assert summary.worker_done is not None
    summary = f.ManifestSummary.from_lines(_manifest("valid/sls-manifest.jsonl").lines)
    assert len(summary.tasks) == 4
    ok = summary.tasks[f.TaskId("7-2")]
    assert isinstance(ok, f.ManifestFinished)
    assert ok.outcome == "ok"
    assert isinstance(summary.tasks[f.TaskId("13-1")], f.ManifestNotStarted)


def test_manifest_retried_attempts() -> None:
    """In-worker retries (Q9): the retried attempt (its ``finished`` line
    and the ``retried`` line) is kept apart; the last line of the last
    attempt wins; a last ``retried`` line leaves the task without one."""
    read = _manifest("valid/sls-manifest--retried.jsonl")
    summary = f.ManifestSummary.from_lines(read.lines)
    task = f.TaskId("12-1")
    last = summary.tasks[task]
    assert isinstance(last, f.ManifestFinished)
    assert last.outcome == "ok"
    (attempt,) = summary.retried[task]
    assert attempt.finished.outcome == "mem_limit"
    assert attempt.retried.attempt == 2
    assert attempt.retried.mem_limit_bytes == 2 << 30
    assert summary.last_retry(task) == attempt.retried
    cut = [line for line in read.lines if not isinstance(line, f.ManifestWorkerDone)]
    summary = f.ManifestSummary.from_lines(cut[:3])
    assert task not in summary.tasks
    assert len(summary.retried[task]) == 1


def test_manifest_torn_last_line_ignored() -> None:
    read = _manifest("valid/sls-manifest--torn-last-line.jsonl")
    assert read.header is not None
    assert len(read.lines) == 2
    assert read.torn == [4]
    summary = f.ManifestSummary.from_lines(read.lines)
    assert isinstance(summary.tasks[f.TaskId("12-1")], f.ManifestStarted)
    assert summary.worker_done is None
    data = (FIXTURES / "valid/sls-manifest.jsonl").read_bytes()[:-1]
    read = f.read_with_header(f.ManifestHeader, f.ManifestLine, data)
    assert (len(read.lines), read.torn) == (6, [8])
    read = f.read_with_header(f.ManifestHeader, f.ManifestLine, b'{"format":"sls-man')
    assert (read.header, read.torn) == (None, [1])
    read = f.read_with_header(f.ManifestHeader, f.ManifestLine, b"")
    assert (read.header, read.torn) == (None, [])


def test_torn_line_in_the_middle_is_skipped() -> None:
    data = (FIXTURES / "valid/sls-run-index--torn-then-appended.jsonl").read_bytes()
    read = f.read_with_header(f.RunIndexHeader, f.RunIndexLine, data)
    assert read.torn == [3]
    assert len(read.lines) == 2
    assert isinstance(read.lines[1], f.RunIndexEnded)
    assert read.lines[1].recovered_by is not None


def test_append_line_repairs_a_torn_tail(tmp_path: Path) -> None:
    path = tmp_path / "active.jsonl"
    run = f.RunId("20261201T143005Z-0123456789abcdef")

    def line(event: f.ActiveEvent, at: float) -> f.ActiveLine:
        return f.ActiveLine(event=event, run_id=run, at=at)

    fd = os.open(path, os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        f.append_line(fd, line("start", 1.0))
        os.write(fd, f.to_line(line("start", 2.0))[:20])  # a crashed writer
        f.append_line(fd, line("end", 3.0))
    finally:
        os.close(fd)
    data = path.read_bytes()
    assert data.endswith(b"\n")
    read = f.read_self_describing(f.ActiveLine, data)
    assert read.torn == [2]
    assert read.lines == [line("start", 1.0), line("end", 3.0)]
    assert f.open_runs(read.lines) == []


def test_index_round_trip() -> None:
    data = (FIXTURES / "valid/sls-run-index.jsonl").read_bytes()
    read = f.read_with_header(f.RunIndexHeader, f.RunIndexLine, data)
    assert len(read.lines) == 15
    text = "".join(f.to_canonical(r) + "\n" for r in [read.header, *read.lines])
    assert text.encode() == data
    active = f.read_self_describing(
        f.ActiveLine, (FIXTURES / "valid/sls-active.jsonl").read_bytes()
    )
    assert f.open_runs(active.lines) == ["20261201T143005Z-0123456789abcdef"]
    tasks = f.check_bytes((FIXTURES / "valid/sls-tasks.json").read_bytes())
    assert tasks.format == "sls-tasks"


def test_index_header_has_liveness_mode() -> None:
    for name, mode in [
        ("valid/sls-run-index.jsonl", "flock"),
        ("valid/sls-run-index--torn-then-appended.jsonl", "heartbeat"),
    ]:
        data = (FIXTURES / name).read_bytes()
        read = f.read_with_header(f.RunIndexHeader, f.RunIndexLine, data)
        assert read.header.liveness == mode
    first = (FIXTURES / "valid/sls-run-index.jsonl").read_text().split("\n")[0]
    with pytest.raises(f.FormatError, match="liveness") as error:
        f.parse_document(f.RunIndexHeader, first.replace(',"liveness":"flock"', ""))
    assert error.value.kind == "schema"


def test_history_record_round_trip() -> None:
    data = (FIXTURES / "valid/sls-history.jsonl").read_bytes()
    records = f.read_self_describing(f.HistoryRecord, data).lines
    assert len(records) == 3
    assert "".join(f.to_canonical(r) + "\n" for r in records).encode() == data
    assert records[0].wildcards[0] == ("cost", "linear")
    assert records[1].outcome in f.CENSORED_OUTCOMES
    for name in ["valid/sls-history-compacted.json", "valid/sls-model.json"]:
        f.check_bytes((FIXTURES / name).read_bytes())


def test_history_dedup_key() -> None:
    data = (FIXTURES / "valid/sls-history.jsonl").read_bytes()
    records: list[f.HistoryRecord] = f.read_self_describing(f.HistoryRecord, data).lines
    unique = f.dedup_history(records)
    assert len(unique) == 2
    assert unique[0] == records[0]
    other = dataclasses.replace(records[0], task_id=f.TaskId.make(12, 2))
    assert len(f.dedup_history([records[0], other])) == 2


def test_protocol_messages_round_trip() -> None:
    data = (FIXTURES / "valid/sls-plan-request.jsonl").read_bytes()
    read = f.read_with_header(f.HelloRequest, f.PlanRequest, data)
    requests = [read.header, *read.lines]
    assert isinstance(requests[0], f.HelloRequest)
    assert [r.id for r in requests] == list(range(17))
    assert "".join(f.to_canonical(r) + "\n" for r in requests).encode() == data
    add = requests[1]
    assert isinstance(add, f.AddRequest)
    assert add.tasks[1].state == "submitting"  # T11
    collected = requests[10]
    assert isinstance(collected, f.CollectedRequest)
    assert collected.task_ids == ["12-1", "7-2"]

    data = (FIXTURES / "valid/sls-plan-reply.jsonl").read_bytes()
    read = f.read_with_header(f.HelloReply, f.PlanReply, data)
    replies = [read.header, *read.lines]
    assert "".join(f.to_canonical(r) + "\n" for r in replies).encode() == data
    pack = replies[4]
    assert isinstance(pack, f.PackReply)
    worker = pack.workers[0]
    assert (worker.admission_cores, worker.admission_mem_bytes) == (3, 5368709120)  # U7
    error = replies[9]
    assert isinstance(error, f.ErrorReply)
    assert error.id is None
    # A request line is parsed on its own too.
    line = f.parse_line(f.PlanRequest, '{"op":"shutdown","id":7}')
    assert line == f.ShutdownRequest(id=7)


def test_run_id_format() -> None:
    run = f.RunId.from_parts(1_764_599_405, 0x0123_4567_89AB_CDEF)
    assert run == "20251201T143005Z-0123456789abcdef"
    assert f.RunId.from_parts(0, 2**64 - 1) == "19700101T000000Z-ffffffffffffffff"
    assert f.RunId.from_parts(951_782_400, 1)[:16] == "20000229T000000Z"
    fresh = f.RunId.new()
    assert len(fresh) == 33
    assert fresh != f.RunId.new()
    for bad in [
        "",
        "20251201T143005Z-0123456789ABCDEF",
        "20251201T143005Z-0123456789abcde",
        "2025-12-01T14:30:05Z-0123456789abcdef",
        "20251201T143005Z-0123456789abcdef\n",
    ]:
        with pytest.raises(ValueError, match="invalid run id"):
            f.RunId(bad)


def test_worker_name_format() -> None:
    run = f.RunId("20251201T143005Z-0123456789abcdef")
    name = f.WorkerName.make(run, 17)
    assert name == "sls-20251201T143005Z-0123456789abcdef-17"
    assert (name.run_id, name.seq) == (run, 17)
    assert name.startswith(f.WorkerName.prefix(run))
    for bad in [
        "sls-20251201T143005Z-0123456789abcdef-",
        "sls-20251201T143005Z-0123456789abcdef-01",
        "sls-20251201T143005Z-0123456789abcdef-4294967296",
        "x-20251201T143005Z-0123456789abcdef-1",
    ]:
        with pytest.raises(ValueError, match="invalid worker name"):
            f.WorkerName(bad)
    task = f.TaskId.make(42, 3)
    assert (task, task.jobid, task.attempt) == ("42-3", 42, 3)
    for bad in ["42", "42-0", "042-1", "-1", "42-1-1"]:
        with pytest.raises(ValueError, match="invalid task id"):
            f.TaskId(bad)


def test_strict_json_rules() -> None:
    """The reader follows serde_json's Value: NaN/Infinity, numbers out of
    the f64 range, lone surrogates and nesting >= 128 are not JSON;
    duplicate fields of a record and keys of env_set are errors."""
    deep = '{"a":' + "[" * 127 + "]" * 127 + "}"
    for text in ['{"a":NaN}', '{"a":1e400}', "[1,", '{"a":"\\ud800"}', deep]:
        with pytest.raises(f.FormatError) as error:
            f.check_bytes(text.encode())
        assert error.value.kind == "json", text
    assert f.is_json('{"a":' + "[" * 126 + "]" * 126 + "}")
    assert not f.is_json('{"a":' + "[" * 127 + "]" * 127 + "}")
    batch = (FIXTURES / "valid/sls-batch.json").read_text()
    duplicated = batch.replace(
        '"env_set":{"OMP_NUM_THREADS":"1"}',
        '"env_set":{"OMP_NUM_THREADS":"2","OMP_NUM_THREADS":"1"}',
    )
    assert duplicated != batch
    with pytest.raises(f.FormatError, match="duplicate key") as error:
        f.parse_document(f.Batch, duplicated)
    assert error.value.kind == "schema"


def test_numbers_read_like_serde_json() -> None:
    """Inside the opaque model, -0 and integers beyond i64/u64 become floats
    exactly as serde_json's Value makes them (the expected texts are Rust's
    output)."""
    text = (FIXTURES / "valid/sls-model.json").read_text()
    for literal, rust in [
        ("-0", "-0.0"),
        ("18446744073709551615", "18446744073709551615"),
        ("18446744073709551616", "1.8446744073709552e+19"),
        ("-9223372036854775808", "-9223372036854775808"),
        ("-9223372036854775809", "-9.223372036854776e+18"),
    ]:
        changed = text.replace('"sweeps":50', f'"sweeps":{literal}')
        model = f.parse_document(f.ModelSnapshot, changed)
        assert f'"sweeps":{rust}' in f.to_canonical(model), literal
    # A huge integer in a float field is out of the f64 range: not JSON.
    batch = (FIXTURES / "valid/sls-batch.json").read_text()
    with pytest.raises(f.FormatError) as error:
        f.check_bytes(
            batch.replace('"grace_s":300.0', '"grace_s":1' + "0" * 400).encode()
        )
    assert error.value.kind == "json"


# ---------------------------------------------------------------------------
# Review round 1: tolerant reading, torn header, writers validate.


def _manifest_lines() -> list[str]:
    return (FIXTURES / "valid/sls-manifest.jsonl").read_text().splitlines()


def test_invalid_lines_are_reported_and_skipped() -> None:
    lines = _manifest_lines()
    lines.insert(3, '{"event":"paused","task_id":"7-2","at":1.0}')
    data = ("\n".join(lines) + "\n").encode()
    read = f.read_with_header(f.ManifestHeader, f.ManifestLine, data)
    assert read.header is not None
    assert len(read.lines) == 7
    assert [(e.kind, e.line) for e in read.errors] == [("schema", 4)]
    with pytest.raises(f.FormatError) as error:
        read.strict()
    assert error.value.line == 4
    text = (FIXTURES / "valid/sls-active.jsonl").read_text()
    active = f.read_self_describing(
        f.ActiveLine, text.replace('"version":1', '"version":2', 1).encode()
    )
    assert len(active.lines) == 2
    assert [(e.kind, e.line) for e in active.errors] == [("version", 1)]
    bad_header = "\n".join(_manifest_lines()).replace('"version":1', '"version":2', 1)
    with pytest.raises(f.FormatError) as error:
        f.read_with_header(f.ManifestHeader, f.ManifestLine, bad_header.encode())
    assert (error.value.kind, error.value.line) == ("version", 1)


def test_torn_header() -> None:
    header, *rest = _manifest_lines()
    data = (header[:30] + "\n" + "\n".join(rest) + "\n").encode()
    read = f.read_with_header(f.ManifestHeader, f.ManifestLine, data)
    assert read.header is None
    assert read.torn == [1]
    assert len(read.lines) == 7
    assert [(e.kind, e.line) for e in read.errors] == [("format", 1)]
    assert "header line is torn" in read.errors[0].message
    for only in (header[:30], header[:30] + "\n"):
        read = f.read_with_header(f.ManifestHeader, f.ManifestLine, only.encode())
        assert (read.header, read.torn, read.errors) == (None, [1], [])
    with pytest.raises(f.FormatError, match="torn header") as error:
        f.check_bytes(data)
    assert error.value.kind == "json"


def _batch() -> f.Batch:
    return f.parse_document(f.Batch, (FIXTURES / "valid/sls-batch.json").read_text())


def _history_record() -> f.HistoryRecord:
    data = (FIXTURES / "valid/sls-history.jsonl").read_bytes()
    record: f.HistoryRecord = f.read_self_describing(f.HistoryRecord, data).lines[0]
    return record


def test_writers_validate(tmp_path: Path) -> None:
    batch = _batch()
    bad_threads = dataclasses.replace(
        batch, tasks=[dataclasses.replace(batch.tasks[0], threads=0), batch.tasks[1]]
    )
    with pytest.raises(f.FormatError) as error:
        f.to_canonical(bad_threads)
    assert error.value.kind == "semantic"
    record = _history_record()
    for bad, kind in [
        (dataclasses.replace(record, peak_rss_bytes=-1), "schema"),
        (dataclasses.replace(record, wall_s=True), "schema"),
        (dataclasses.replace(record, threads=1.5), "schema"),  # type: ignore[arg-type]
        (dataclasses.replace(record, outcome="maybe"), "schema"),  # type: ignore[arg-type]
        (dataclasses.replace(record, run_id="not-a-run-id"), "schema"),  # type: ignore[arg-type]
        (dataclasses.replace(record, rule="al\ud800ign"), "schema"),
        (dataclasses.replace(record, wall_s=float("nan")), "schema"),
        (dataclasses.replace(record, attempt=0), "semantic"),
    ]:
        with pytest.raises(f.FormatError) as error:
            f.to_line(bad)
        assert error.value.kind == kind, bad
    model = f.parse_document(
        f.ModelSnapshot, (FIXTURES / "valid/sls-model.json").read_text()
    )
    with pytest.raises(f.FormatError, match="read back"):
        f.to_canonical(dataclasses.replace(model, model={"big": 2**70}))
    path = tmp_path / "history.jsonl"
    fd = os.open(path, os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        with pytest.raises(f.FormatError):
            f.append_line(fd, dataclasses.replace(record, attempt=0))
    finally:
        os.close(fd)
    assert path.read_bytes() == b""


def test_append_line_checks_its_preconditions(tmp_path: Path) -> None:
    path = tmp_path / "history.jsonl"
    record = _history_record()
    for flags in (os.O_WRONLY | os.O_APPEND, os.O_RDWR):
        fd = os.open(path, flags | os.O_CREAT, 0o644)
        try:
            with pytest.raises(ValueError, match=r"O_RDWR \| O_APPEND"):
                f.append_line(fd, record)
        finally:
            os.close(fd)
    assert path.read_bytes() == b""


def _append_many(path: str, writer: int, count: int) -> None:
    record = _history_record()
    fd = os.open(path, os.O_RDWR | os.O_APPEND)
    try:
        for i in range(count):
            task = f.TaskId.make(writer * 1000 + i, 1)
            f.append_line(fd, dataclasses.replace(record, task_id=task))
    finally:
        os.close(fd)


def test_concurrent_appenders_do_not_interleave(tmp_path: Path) -> None:
    import multiprocessing

    path = tmp_path / "history.jsonl"
    path.touch()
    writers, count = 6, 150
    context = multiprocessing.get_context("fork")
    processes = [
        context.Process(target=_append_many, args=(str(path), w, count))
        for w in range(writers)
    ]
    for p in processes:
        p.start()
    for p in processes:
        p.join()
        assert p.exitcode == 0
    read = f.read_self_describing(f.HistoryRecord, path.read_bytes())
    assert (read.torn, read.errors) == ([], [])
    assert len(f.dedup_history(read.lines)) == writers * count


def test_args_null_with_script_file_is_accepted() -> None:
    text = (FIXTURES / "valid/sls-batch--script-file.json").read_text()
    with_null = text.replace('"script_file":', '"args":null,"script_file":')
    batch = f.parse_document(f.Batch, with_null)
    assert f.to_canonical(batch) + "\n" == text
    validator = _validator("sls-batch.schema.json")
    assert list(validator.iter_errors(json.loads(with_null))) == []
    both = text.replace('"script_file":', '"args":["-c","x"],"script_file":')
    assert list(validator.iter_errors(json.loads(both)))
    with pytest.raises(f.FormatError) as error:
        f.parse_document(f.Batch, both)
    assert error.value.kind == "semantic"


def test_replay_mirror_rebuilds_the_calibration_request() -> None:
    data = (FIXTURES / "valid/sls-plan-reply.jsonl").read_bytes()
    pack = f.read_with_header(f.HelloReply, f.PlanReply, data).lines[3]
    assert isinstance(pack, f.PackReply)
    mirror = f.ReplayMirror()
    mirror.apply(pack.state_changes)
    assert mirror.packable_since == {"7-2": 1764599436.25}
    request = mirror.calibration_request(17)
    assert {(g.rule, g.state) for g in request.groups} == {
        ("align", "sampling"),
        ("compare_ts", "done"),
    }
    mirror.apply(
        [
            f.CalibrationDone(
                rule="align",
                version_hash="a1b2c3d4e5f60718",
                factor_group="tsalign-cost-v2",
                at=1764599500.0,
            ),
            f.PackableSince(task_id=f.TaskId("7-2")),
        ]
    )
    align = mirror.groups[("align", "a1b2c3d4e5f60718", "tsalign-cost-v2")]
    assert (align.state, align.sample) == ("done", ["12-1"])
    assert mirror.packable_since == {}
    # The rebuilt request is a valid request line.
    line = f.to_canonical(mirror.calibration_request(18))
    assert f.parse_line(f.PlanRequest, line) == mirror.calibration_request(18)


def test_rust_and_python_agree_on_handwritten_cases(tmp_path: Path) -> None:
    """Python writes, Rust reads (and Rust's canonical output is what
    Python reads back): see also the randomized test below."""
    binary = _rust_binary()
    batch = _batch()
    record = _history_record()
    path = tmp_path / "written-by-python.jsonl"
    fd = os.open(path, os.O_RDWR | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        for i in range(3):
            f.append_line(fd, dataclasses.replace(record, task_id=f.TaskId.make(i, 1)))
    finally:
        os.close(fd)
    doc = tmp_path / "batch.json"
    doc.write_bytes(f.to_line(batch))
    results = _rust_check(binary, [path, doc])
    assert [r["valid"] for r in results] == [True, True]
    # Rust's re-serialization (Rust writes) is read by Python unchanged.
    for result, original in zip(results, [path, doc], strict=True):
        assert "\n".join(result["canonical"]) + "\n" == original.read_text()
        python = f.check_bytes(("\n".join(result["canonical"]) + "\n").encode())
        assert python.canonical == result["canonical"]


# ---------------------------------------------------------------------------
# Cross-language: the Rust `check` and Python's check_bytes agree.


def _rust_binary() -> Path:
    """The Rust binary: $SLS_BINARY, else the one installed with the wheel.
    Skipped without one, unless SLS_REQUIRE_WHEEL=1 (CI's wheel job)."""
    import shutil

    candidate = os.environ.get("SLS_BINARY") or shutil.which("slurm-lustre-scheduler")
    if candidate:
        return Path(candidate)
    if os.environ.get("SLS_REQUIRE_WHEEL") == "1":
        pytest.fail("no slurm-lustre-scheduler binary for the cross-language test")
    pytest.skip("no slurm-lustre-scheduler binary (set SLS_BINARY)")


def _rust_check(binary: Path, paths: list[Path]) -> list[dict[str, Any]]:
    import subprocess

    output = subprocess.run(
        [binary, "check", "--json", *paths],
        capture_output=True,
        check=False,
        timeout=120,
    )
    assert output.returncode in (0, 1), output.stderr
    lines = output.stdout.decode().split("\n")
    assert lines.pop() == ""
    return [json.loads(line) for line in lines]


def _python_check(data: bytes) -> dict[str, Any]:
    try:
        result = f.check_bytes(data)
    except f.FormatError as e:
        return {"valid": False, "kind": e.kind, "line": e.line}
    return {
        "valid": True,
        "format": result.format,
        "torn": result.read.torn,
        "canonical": result.canonical,
    }


#: Raw JSON texts that replace values in the randomized cases.
EDGE_VALUES = [
    "null",
    "true",
    "false",
    "0",
    "-1",
    "-0",
    "-0.0",
    "1.5",
    "1e-7",
    "0.00001",
    "1e+16",
    "4294967295",
    "4294967296",
    "18446744073709551615",
    "18446744073709551616",
    "-9223372036854775809",
    "1" + "0" * 400,
    "1e400",
    '""',
    '"x"',
    '"\\ud800"',
    '"\\ud83d\\ude00"',
    '"a\\u0000b"',
    '"20261201T143005Z-0123456789abcdef"',
    '"12-1"',
    "[]",
    "{}",
    '["a","b"]',
    '[["a","b"]]',
    '{"a":' + "[" * 126 + "]" * 126 + "}",
    '{"a":' + "[" * 125 + "]" * 125 + "}",
]


def _mutate(value: Any, rng: Any) -> str:
    """One random mutation of a parsed JSON object, as JSON text."""
    raw: dict[str, str] = {}

    def placeholder(text: str) -> str:
        key = f"__RAW_{len(raw)}__"
        raw[key] = text
        return key

    paths: list[tuple[Any, Any]] = []

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for key in list(node):
                paths.append((node, key))
                walk(node[key])
        elif isinstance(node, list):
            for i in range(len(node)):
                paths.append((node, i))
                walk(node[i])

    walk(value)
    parent, key = rng.choice(paths)
    kind = rng.randrange(5)
    if kind == 0 and isinstance(parent, dict):
        del parent[key]
    elif kind == 1 and isinstance(parent, dict):
        parent["unknown_" + str(rng.randrange(9))] = 1
    else:
        parent[key] = placeholder(rng.choice(EDGE_VALUES))
    text = json.dumps(value, separators=(",", ":"), ensure_ascii=False)
    for key_, raw_text in raw.items():
        text = text.replace(json.dumps(key_), raw_text)
    if kind == 4:
        text = text[: rng.randrange(1, len(text))]  # a torn line
    return text


def test_rust_and_python_agree_on_random_cases(tmp_path: Path) -> None:
    import random

    binary = _rust_binary()
    rng = random.Random(20261201)
    cases: list[Path] = []
    for i in range(600):
        source = rng.choice(VALID)
        lines = source.read_text().split("\n")
        complete = [n for n, line in enumerate(lines[:-1]) if line]
        n = rng.choice(complete)
        try:
            value = json.loads(lines[n])
        except json.JSONDecodeError:
            continue  # a torn line of the fixture itself
        lines[n] = _mutate(value, rng)
        path = tmp_path / f"case-{i}{source.suffix}"
        path.write_text("\n".join(lines), encoding="utf-8", errors="surrogatepass")
        cases.append(path)
    rust = _rust_check(binary, cases)
    assert len(rust) == len(cases)
    disagreements = []
    for path, r in zip(cases, rust, strict=True):
        python = _python_check(path.read_bytes())
        expected = {k: r.get(k) for k in python}
        if python != expected:
            disagreements.append((path.read_text(errors="replace")[:300], r, python))
    assert disagreements == []
    outcomes = {(r["valid"], r.get("kind")) for r in rust}
    assert len(outcomes) >= 5, outcomes  # the cases exercise many kinds


# ---------------------------------------------------------------------------
# Review round 2.


def test_plan_streams_start_with_hello_only() -> None:
    for name, kind in [
        ("invalid/format/sls-plan-request--enveloped-add-first.jsonl", "format"),
        ("invalid/format/sls-plan-reply--enveloped-ack-first.jsonl", "format"),
        ("invalid/format/sls-plan-request--add-first.jsonl", "format"),
        ("invalid/schema/sls-plan-request--hello-as-event.jsonl", "schema"),
        ("invalid/schema/sls-plan-reply--hello-as-event.jsonl", "schema"),
    ]:
        with pytest.raises(f.FormatError) as error:
            f.check_bytes((FIXTURES / name).read_bytes())
        assert error.value.kind == kind, name
    with pytest.raises(f.FormatError, match="must be hello"):
        f.check_bytes(
            (
                FIXTURES / "invalid/format/sls-plan-request--enveloped-add-first.jsonl"
            ).read_bytes()
        )
    with pytest.raises(f.FormatError):
        f.parse_line(f.PlanRequest, '{"op":"hello","id":1}')


def test_kill_limits_are_whole_mib() -> None:
    text = (FIXTURES / "valid/sls-batch--rounded-limit.json").read_text()
    batch = f.parse_document(f.Batch, text)
    assert batch.tasks[1].mem_limit_bytes == 1002 * f.MIB
    with pytest.raises(f.FormatError, match="mem_limit_bytes must be a whole") as e:
        f.check_bytes(
            (FIXTURES / "invalid/semantic/sls-batch--limit-not-mib.json").read_bytes()
        )
    assert e.value.kind == "semantic"


def test_started_at_may_follow_at() -> None:
    """started_at = at - wall_s with wall_s from a monotonic clock, so a
    wall-clock step may put it after `at`; only >= 0 is checked."""
    data = (FIXTURES / "valid/sls-manifest--started-after-at.jsonl").read_bytes()
    line = f.read_with_header(f.ManifestHeader, f.ManifestLine, data).strict().lines[1]
    assert isinstance(line, f.ManifestFinished)
    assert line.started_at > line.at


def test_replay_mirror_tracks_outstanding_sample_tasks() -> None:
    mirror = f.ReplayMirror()
    mirror.apply(
        [
            f.CalibrationSampled(
                rule="align",
                version_hash="v1",
                sample=[f.TaskId("1-1"), f.TaskId("2-1"), f.TaskId("3-1")],
                started_at=10.0,
            ),
            f.PackableSince(task_id=f.TaskId("4-1"), packable_since=11.0),
        ]
    )
    request = mirror.collected([f.TaskId("2-1"), f.TaskId("4-1")])
    assert request == f.CollectedRequest(
        id=0, task_ids=[f.TaskId("2-1"), f.TaskId("4-1")]
    )
    assert mirror.collected([]) is None
    group = mirror.calibration_request(5).groups[0]
    assert (group.state, group.outstanding) == ("sampling", ["1-1", "3-1"])
    assert mirror.packable_since == {}
    mirror.apply([f.CalibrationDone(rule="align", version_hash="v1", at=20.0)])
    replay = mirror.calibration_request(6)
    group = replay.groups[0]
    assert (group.state, group.sample, group.outstanding) == (
        "done",
        ["1-1", "2-1", "3-1"],
        ["1-1", "3-1"],
    )
    # The rebuilt request is a valid line.
    assert f.parse_line(f.PlanRequest, f.to_canonical(replay)) == replay


def test_replay_mirror_removed_sample_tasks_are_not_outstanding() -> None:
    mirror = f.ReplayMirror()
    mirror.apply(
        [
            f.CalibrationSampled(
                rule="align",
                version_hash="v1",
                sample=[f.TaskId("1-1"), f.TaskId("2-1")],
                started_at=10.0,
            ),
            f.PackableSince(task_id=f.TaskId("2-1"), packable_since=11.0),
        ]
    )
    mirror.removed([f.TaskId("2-1")])
    group = mirror.calibration_request(1).groups[0]
    assert group.outstanding == ["1-1"]
    assert group.sample == ["1-1", "2-1"]
    assert mirror.packable_since == {}
    # forget (submitted) keeps it outstanding.
    mirror.forget([f.TaskId("1-1")])
    assert mirror.calibration_request(2).groups[0].outstanding == ["1-1"]


# ---------------------------------------------------------------------------
# P9: the fast (non-validating) writer path writes the same bytes.


def test_tests_run_with_validating_writers() -> None:
    assert f.VALIDATE_WRITES


def _records(path: Path) -> list[Any]:
    result = f.check_bytes(path.read_bytes())
    read = result.read
    return ([read.header] if read.header is not None else []) + list(read.lines)


@pytest.mark.parametrize("path", VALID, ids=lambda p: p.name)
def test_fast_writer_matches_validating_writer(path: Path) -> None:
    for record in _records(path):
        assert f.to_canonical(record, validate=False) == f.to_canonical(
            record, validate=True
        )


def _float_field(record: Any) -> str:
    hints = typing.get_type_hints(type(record))
    return next(
        fld.name
        for fld in dataclasses.fields(record)
        if hints[fld.name] is float and getattr(record, fld.name) is not None
    )


def test_fast_writer_formats_floats_like_rust() -> None:
    record = _records(FIXTURES / "valid/sls-history.jsonl")[0]
    name = _float_field(record)
    lines = (FIXTURES / "floats.txt").read_text().split()
    for line in lines:
        value = float(line)
        if value < 0:
            continue
        changed = dataclasses.replace(record, **{name: value})
        try:
            slow = f.to_canonical(changed, validate=True)
        except f.FormatError:
            # The semantic rules refuse the value: so does the fast path.
            with pytest.raises(f.FormatError):
                f.to_canonical(changed, validate=False)
            continue
        assert f.to_canonical(changed, validate=False) == slow
        assert f'"{name}":{line}' in slow


def test_fast_writer_refuses_what_json_cannot_hold() -> None:
    record = _records(FIXTURES / "valid/sls-history.jsonl")[0]
    name = _float_field(record)
    for bad in (math.nan, math.inf):
        with pytest.raises(f.FormatError):
            f.to_canonical(dataclasses.replace(record, **{name: bad}), validate=False)
    hints = typing.get_type_hints(type(record))
    text_field = next(
        fld.name for fld in dataclasses.fields(record) if hints[fld.name] is str
    )
    with pytest.raises(f.FormatError, match="surrogate"):
        f.to_canonical(
            dataclasses.replace(record, **{text_field: "a\ud800b"}), validate=False
        )


def test_fast_writer_refuses_unchecked_strings_with_format_error() -> None:
    """A plain str where a checked identifier is expected: the fast path's
    semantic rules may need the parsed type; it must raise FormatError, not
    AttributeError (P9 review P9-2)."""
    record = _records(FIXTURES / "valid/sls-history.jsonl")[0]
    plain = dataclasses.replace(record, worker=str(record.worker))
    with pytest.raises(f.FormatError):
        f.to_canonical(plain, validate=False)


def test_validating_writer_cross_checks_the_fast_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = _records(FIXTURES / "valid/sls-history.jsonl")[0]
    monkeypatch.setattr(f, "_dumps_fast", lambda value: "{}")
    with pytest.raises(AssertionError, match="differs"):
        f.to_canonical(record, validate=True)
