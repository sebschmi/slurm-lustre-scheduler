//! Append-only JSON lines: writing one line per `write()`, and the tolerant
//! reader.
//!
//! **Torn lines.** A line is written with a single `write()` of the
//! canonical JSON plus `\n`. A crash can leave a prefix of a line on disk.
//! A strict prefix of a JSON object is never valid JSON, so the reader
//! treats every line that is not JSON as torn: it skips and counts it. The
//! bytes after the last `\n` are always a torn line, even if they parse.
//!
//! **Invalid lines.** A line that is JSON but does not match its format is
//! recorded in `errors` (with its line number) and skipped; the other lines
//! are still read. Consumers choose: tolerant (active, history, manifest:
//! use the valid lines) or strict ([`JsonlWithHeader::strict`]). Only a
//! header that is JSON but wrong (unknown format or version, wrong shape)
//! fails the whole read, since then nothing in the file can be interpreted.
//!
//! **Torn header.** If the first line is torn, the file has no valid header
//! (`header` is `None`). If more lines follow, that is recorded as an error
//! of kind `format` on the header's line; the other lines are still parsed
//! as event lines.
//!
//! **Appending after a torn line.** Several runs append to `active.jsonl`,
//! and a recovering run appends to a dead run's index. [`append_line`]
//! starts its write with `\n` if the file does not end with one, so a torn
//! fragment never swallows the next line.

use std::fs::File;
use std::io::{self, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;

use serde::Serialize;

use crate::common::{
    parse_enveloped_text, parse_line_text, to_canonical, Enveloped, Error, ErrorKind, Line, Parsed,
    Validate,
};

/// The result of reading a JSONL file with a header.
#[derive(Clone, Debug, PartialEq)]
pub struct JsonlWithHeader<H, L> {
    /// `None` if the file has no valid header (empty, only torn lines, or a
    /// torn header).
    pub header: Option<H>,
    /// The valid event lines, in file order.
    pub lines: Vec<L>,
    /// The 1-based numbers of the torn lines that were skipped.
    pub torn: Vec<usize>,
    /// Lines that are JSON but invalid (each error carries its line), and a
    /// torn header followed by more lines.
    pub errors: Vec<Error>,
}

impl<H, L> JsonlWithHeader<H, L> {
    /// Fails with the first error, if any (strict reading).
    pub fn strict(self) -> Result<Self, Error> {
        match self.errors.first() {
            Some(error) => Err(error.clone()),
            None => Ok(self),
        }
    }
}

/// The result of reading a JSONL file whose every line carries the
/// envelope.
#[derive(Clone, Debug, PartialEq)]
pub struct JsonlSelfDescribing<T> {
    pub lines: Vec<T>,
    pub torn: Vec<usize>,
    /// Lines that are JSON but invalid, including unknown versions.
    pub errors: Vec<Error>,
}

impl<T> JsonlSelfDescribing<T> {
    /// Fails with the first error, if any (strict reading).
    pub fn strict(self) -> Result<Self, Error> {
        match self.errors.first() {
            Some(error) => Err(error.clone()),
            None => Ok(self),
        }
    }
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
/// lines are `L` (tolerant; see the module documentation). Fails only if
/// the header is JSON but invalid.
pub fn read_with_header<H: Enveloped, L: Line>(
    bytes: &[u8],
) -> Result<JsonlWithHeader<H, L>, Error> {
    let mut result = JsonlWithHeader {
        header: None,
        lines: Vec::new(),
        torn: Vec::new(),
        errors: Vec::new(),
    };
    // None: no line seen yet; Some(n): the header line was line n.
    let mut header_line: Option<usize> = None;
    let mut header_torn = false;
    for (number, raw) in raw_lines(bytes) {
        let text = match raw {
            RawLine::Blank => continue,
            RawLine::Torn => {
                result.torn.push(number);
                if header_line.is_none() {
                    header_line = Some(number);
                    header_torn = true;
                }
                continue;
            }
            RawLine::Text(text) => text,
        };
        if header_line.is_none() {
            header_line = Some(number);
            match parse_enveloped_text::<H>(text) {
                Parsed::Ok(header) => result.header = Some(header),
                Parsed::NotJson(_) => {
                    result.torn.push(number);
                    header_torn = true;
                }
                Parsed::Invalid(e) => return Err(e.at_line(number)),
            }
            continue;
        }
        if header_torn && result.errors.is_empty() {
            let line = header_line.expect("set above");
            result.errors.push(
                Error::new(
                    ErrorKind::Format,
                    "the header line is torn: the file has no valid header",
                )
                .at_line(line),
            );
        }
        match parse_line_text::<L>(text) {
            Parsed::Ok(line) => result.lines.push(line),
            Parsed::NotJson(_) => result.torn.push(number),
            Parsed::Invalid(e) => result.errors.push(e.at_line(number)),
        }
    }
    Ok(result)
}

/// Reads a JSONL file whose every line carries the envelope (tolerant).
pub fn read_self_describing<T: Enveloped>(bytes: &[u8]) -> JsonlSelfDescribing<T> {
    let mut result = JsonlSelfDescribing {
        lines: Vec::new(),
        torn: Vec::new(),
        errors: Vec::new(),
    };
    for (number, raw) in raw_lines(bytes) {
        match raw {
            RawLine::Torn => result.torn.push(number),
            RawLine::Blank => {}
            RawLine::Text(text) => match parse_enveloped_text::<T>(text) {
                Parsed::Ok(line) => result.lines.push(line),
                Parsed::NotJson(_) => result.torn.push(number),
                Parsed::Invalid(e) => result.errors.push(e.at_line(number)),
            },
        }
    }
    result
}

/// The bytes of one line: canonical JSON plus `\n`. The value is validated
/// first.
pub fn to_line<T: Serialize + Validate>(value: &T) -> Result<Vec<u8>, Error> {
    let mut line = to_canonical(value)?.into_bytes();
    line.push(b'\n');
    Ok(line)
}

/// Appends one validated line to `file` with a single `write()`: `\n` first
/// if the file is not empty and does not end with `\n` (a torn last line),
/// then the canonical JSON and `\n`. A short write is an error.
///
/// Preconditions, checked with `fcntl(F_GETFL)`: the file is open with
/// `O_APPEND` and for reading (`O_RDWR`). It does **not** fsync; the caller
/// decides when (the run index fsyncs every line, the manifest every
/// `fsync_interval_s`).
pub fn append_line<T: Serialize + Validate>(file: &File, value: &T) -> io::Result<()> {
    let flags = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GETFL) };
    if flags < 0 {
        return Err(io::Error::last_os_error());
    }
    if flags & libc::O_APPEND == 0 || flags & libc::O_ACCMODE != libc::O_RDWR {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "append_line needs a file opened with O_RDWR | O_APPEND",
        ));
    }
    let line = to_line(value).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let mut buffer = Vec::with_capacity(line.len() + 1);
    let len = file.metadata()?.len();
    if len > 0 {
        let mut last = [0u8; 1];
        file.read_exact_at(&mut last, len - 1)?;
        if last[0] != b'\n' {
            buffer.push(b'\n');
        }
    }
    buffer.extend_from_slice(&line);
    let written = (&*file).write(&buffer)?;
    if written != buffer.len() {
        return Err(io::Error::new(
            io::ErrorKind::WriteZero,
            format!("short write: {written} of {} bytes", buffer.len()),
        ));
    }
    Ok(())
}
