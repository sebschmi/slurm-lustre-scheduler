//! Append-only JSON lines: writing one line per `write()`, and the tolerant
//! reader.
//!
//! **Torn lines.** A line is written with a single `write()` of the
//! canonical JSON plus `\n`. A crash can leave a prefix of a line on disk.
//! A strict prefix of a JSON object is never valid JSON, so the reader
//! treats every line that is not JSON as torn: it skips and counts it. The
//! bytes after the last `\n` are always a torn line, even if they parse.
//! A line that is JSON but does not match the format is an error.
//!
//! **Appending after a torn line.** Several runs append to `active.jsonl`,
//! and a recovering run appends to a dead run's index. [`append_line`]
//! starts its write with `\n` if the file does not end with one, so a torn
//! fragment never swallows the next line.

use std::fs::File;
use std::io::{self, Write};
use std::os::unix::fs::FileExt;

use serde::Serialize;

use crate::common::{
    parse_enveloped_text, parse_line_text, to_canonical, Enveloped, Error, Line, Parsed,
};

/// The result of reading a JSONL file with a header.
#[derive(Clone, Debug, PartialEq)]
pub struct JsonlWithHeader<H, L> {
    /// `None` if the file has no complete line at all (empty, or only torn
    /// lines).
    pub header: Option<H>,
    pub lines: Vec<L>,
    /// The 1-based numbers of the torn lines that were skipped.
    pub torn: Vec<usize>,
}

/// The result of reading a JSONL file whose every line carries the
/// envelope.
#[derive(Clone, Debug, PartialEq)]
pub struct JsonlSelfDescribing<T> {
    pub lines: Vec<T>,
    pub torn: Vec<usize>,
}

/// One line of a JSONL file, before parsing.
enum RawLine<'a> {
    /// A complete line (it may still turn out not to be JSON, i.e. torn).
    Text(&'a str),
    /// Bytes after the last newline, or not UTF-8: torn.
    Torn,
    /// An empty line, or one of JSON whitespace only.
    Blank,
}

/// Whether a line holds only JSON whitespace (space, tab, CR).
pub(crate) fn is_blank(line: &[u8]) -> bool {
    line.iter().all(|b| matches!(b, b' ' | b'\t' | b'\r'))
}

/// Splits a JSONL file into numbered raw lines.
fn raw_lines(bytes: &[u8]) -> impl Iterator<Item = (usize, RawLine<'_>)> {
    let mut parts: Vec<&[u8]> = bytes.split(|&b| b == b'\n').collect();
    // `split` yields a final part after the last newline: empty if the file
    // ends with a newline, else a torn line.
    let tail = parts.pop().filter(|tail| !tail.is_empty());
    let count = parts.len();
    parts
        .into_iter()
        .enumerate()
        .map(|(i, part)| {
            let raw = match std::str::from_utf8(part) {
                Err(_) => RawLine::Torn,
                Ok(text) if is_blank(text.as_bytes()) => RawLine::Blank,
                Ok(text) => RawLine::Text(text),
            };
            (i + 1, raw)
        })
        .chain(tail.map(|_| (count + 1, RawLine::Torn)))
}

/// Reads a JSONL file whose first line is the header `H` and whose other
/// lines are `L`. Errors carry the line number.
pub fn read_with_header<H: Enveloped, L: Line>(
    bytes: &[u8],
) -> Result<JsonlWithHeader<H, L>, Error> {
    let mut result = JsonlWithHeader {
        header: None,
        lines: Vec::new(),
        torn: Vec::new(),
    };
    for (number, raw) in raw_lines(bytes) {
        let text = match raw {
            RawLine::Torn => {
                result.torn.push(number);
                continue;
            }
            RawLine::Blank => continue,
            RawLine::Text(text) => text,
        };
        if result.header.is_none() {
            match parse_enveloped_text::<H>(text) {
                Parsed::Ok(header) => result.header = Some(header),
                Parsed::NotJson(_) => result.torn.push(number),
                Parsed::Invalid(e) => return Err(e.at_line(number)),
            }
        } else {
            match parse_line_text::<L>(text) {
                Parsed::Ok(line) => result.lines.push(line),
                Parsed::NotJson(_) => result.torn.push(number),
                Parsed::Invalid(e) => return Err(e.at_line(number)),
            }
        }
    }
    Ok(result)
}

/// Reads a JSONL file whose every line carries the envelope.
pub fn read_self_describing<T: Enveloped>(bytes: &[u8]) -> Result<JsonlSelfDescribing<T>, Error> {
    let mut result = JsonlSelfDescribing {
        lines: Vec::new(),
        torn: Vec::new(),
    };
    for (number, raw) in raw_lines(bytes) {
        match raw {
            RawLine::Torn => result.torn.push(number),
            RawLine::Blank => {}
            RawLine::Text(text) => match parse_enveloped_text::<T>(text) {
                Parsed::Ok(line) => result.lines.push(line),
                Parsed::NotJson(_) => result.torn.push(number),
                Parsed::Invalid(e) => return Err(e.at_line(number)),
            },
        }
    }
    Ok(result)
}

/// The bytes of one line: canonical JSON plus `\n`.
pub fn to_line<T: Serialize>(value: &T) -> Vec<u8> {
    let mut line = to_canonical(value).into_bytes();
    line.push(b'\n');
    line
}

/// Appends one line to `file` with a single `write()`: `\n` first if the
/// file is not empty and does not end with `\n` (a torn last line), then
/// the canonical JSON and `\n`. A short write is an error. The file must be
/// opened for reading and appending (`O_APPEND`). It does not fsync.
pub fn append_line<T: Serialize>(file: &File, value: &T) -> io::Result<()> {
    let mut buffer = Vec::new();
    let len = file.metadata()?.len();
    if len > 0 {
        let mut last = [0u8; 1];
        file.read_exact_at(&mut last, len - 1)?;
        if last[0] != b'\n' {
            buffer.push(b'\n');
        }
    }
    buffer.extend_from_slice(&to_line(value));
    let written = (&*file).write(&buffer)?;
    if written != buffer.len() {
        return Err(io::Error::new(
            io::ErrorKind::WriteZero,
            format!("short write: {written} of {} bytes", buffer.len()),
        ));
    }
    Ok(())
}
