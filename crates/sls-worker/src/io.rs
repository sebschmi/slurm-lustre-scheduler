//! Task output: one epoll reader thread and one writer thread (plan §3.3
//! step 3, S7, R17, Q8 (ii)).
//!
//! - The pipes are created blocking; only the worker's **read end** is set
//!   to `O_NONBLOCK`. The task's write end stays blocking, so a full pipe
//!   blocks the task instead of failing its writes with EAGAIN.
//! - The reader reads into per-pipe buffers bounded by `io_buffer_bytes`.
//!   A pipe whose buffer is full is not re-armed in epoll (`EPOLLONESHOT`),
//!   so it fills up and the task blocks: backpressure, never loss.
//! - The writer thread appends every chunk (at most `io_buffer_bytes`, at
//!   most 64 KiB) to the worker's shared stream, `output.out` for stdout and
//!   `output.err` for stderr, and records it as an extent `[offset, length]`
//!   of its pipe, merging adjacent extents. Both streams are created at the
//!   start, even if they stay empty. A slow file system delays only the
//!   writer; the reader keeps serving the other pipes until their own
//!   buffers are full.
//! - On request, the writer copies a task's extents into
//!   `tasks/<task_id>.out|.err` (both created, even if empty), so the copies
//!   never block the main loop. No file is ever deleted for being empty.
//! - Each pipe's progress ([`PipeStatus`]) is shared with the main thread,
//!   which is woken through the `main_wake` eventfd when a pipe reaches EOF
//!   or is completely written.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::os::fd::{AsRawFd, OwnedFd};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::sys::{self, Epoll, EventFd};

/// The largest single read.
const CHUNK: usize = 64 * 1024;
/// Reads per readiness event before yielding to other pipes.
const READS_PER_EVENT: usize = 16;
/// The token of the reader's own wake-up eventfd.
const WAKE: u64 = 0;
/// A copy into a per-task file goes in slices of at most this (S6b).
const COPY_SLICE: usize = 1 << 20;

/// Test hooks of the writer.
#[derive(Clone, Copy, Debug, Default)]
pub struct TestHooks {
    /// A sleep after each chunk write (a slow file system).
    pub write_delay: Option<Duration>,
    /// The n-th chunk write (1-based) fails (S3).
    pub fail_write: Option<u64>,
}

/// A pipe's id.
pub type Token = u64;

/// An extent of a stream: `(offset, length)`.
pub type Extent = (u64, u64);

/// Which of the worker's two streams.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stream {
    Out,
    Err,
}

/// What happened to one pipe so far.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PipeStatus {
    /// Where its bytes are in its stream, adjacent extents merged.
    pub extents: Vec<Extent>,
    /// The reader saw EOF: every writer of the pipe is gone.
    pub eof: bool,
    /// EOF, and every byte was handled by the writer.
    pub done: bool,
    /// Bytes whose write failed (S3): they are in no extent, so the extents
    /// are not complete even when `done`.
    pub lost: u64,
}

/// The cheap part of a [`PipeStatus`] (no extents cloned, S4).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Progress {
    pub eof: bool,
    pub done: bool,
    pub lost: u64,
}

/// Appends an extent, merging it with the last one if adjacent.
pub fn push_extent(extents: &mut Vec<Extent>, offset: u64, length: u64) {
    if length == 0 {
        return;
    }
    if let Some(last) = extents.last_mut() {
        if last.0 + last.1 == offset {
            last.1 += length;
            return;
        }
    }
    extents.push((offset, length));
}

struct Pipe {
    fd: OwnedFd,
    /// Bytes read but not yet written.
    pending: usize,
    /// Not armed in epoll because its buffer is full.
    paused: bool,
}

#[derive(Default)]
struct Shared {
    pipes: HashMap<Token, Pipe>,
    /// Paused pipes the writer has drained, to re-arm.
    resume: Vec<Token>,
    /// No more pipes will be added; the reader exits when none is left.
    closing: bool,
    max_total_pending: usize,
    total_pending: usize,
    status: HashMap<Token, PipeStatus>,
}

/// Per-task files to write from the streams.
pub struct TaskFiles {
    pub out_path: PathBuf,
    pub err_path: PathBuf,
    pub out_extents: Vec<Extent>,
    pub err_extents: Vec<Extent>,
    /// Appended to the `.err` file (the worker's own message).
    pub err_text: Option<String>,
}

enum Message {
    Chunk(Token, Vec<u8>),
    Eof(Token),
}

/// Statistics for the worker log.
#[derive(Clone, Copy, Debug, Default)]
pub struct IoStats {
    pub max_total_pending: usize,
    pub write_errors: usize,
}

/// The output plumbing of the worker.
pub struct IoHub {
    shared: Arc<Mutex<Shared>>,
    epoll: Arc<Epoll>,
    reader_wake: Arc<EventFd>,
    streams: Arc<Mutex<HashMap<Token, Stream>>>,
    /// For copy requests (their own queue, served before the chunks: the
    /// extents they copy are written already); dropped by
    /// [`IoHub::close`].
    copy_tx: Option<Sender<TaskFiles>>,
    next_token: Token,
    writer_done: Receiver<IoStats>,
    finished: Option<IoStats>,
}

/// One of the two stream files.
struct StreamFile {
    file: File,
    /// The next write's offset (the file's length).
    offset: u64,
}

impl IoHub {
    /// Creates the stream files `out` and `err` and starts the threads.
    /// `main_wake` is notified when a pipe reaches EOF or is done, and when
    /// the writer has finished. `write_delay` is a test hook (a sleep after
    /// each write) that emulates a slow file system.
    pub fn start(
        buffer_bytes: usize,
        hooks: TestHooks,
        main_wake: Arc<EventFd>,
        out: &Path,
        err: &Path,
    ) -> std::io::Result<IoHub> {
        let open = |path: &Path| -> std::io::Result<StreamFile> {
            let file = OpenOptions::new()
                .read(true)
                .append(true)
                .create(true)
                .open(path)?;
            let offset = file.metadata()?.len();
            Ok(StreamFile { file, offset })
        };
        let files = [open(out)?, open(err)?];
        let shared = Arc::new(Mutex::new(Shared::default()));
        let epoll = Arc::new(Epoll::new()?);
        let reader_wake = Arc::new(EventFd::new()?);
        epoll.add(reader_wake.raw(), libc::EPOLLIN as u32, WAKE)?;
        let streams: Arc<Mutex<HashMap<Token, Stream>>> = Arc::default();
        let (tx, rx) = mpsc::channel();
        let (copy_tx, copy_rx) = mpsc::channel::<TaskFiles>();
        let (done_tx, done_rx) = mpsc::channel();
        {
            let shared = shared.clone();
            let epoll = epoll.clone();
            let wake = reader_wake.clone();
            let main_wake = main_wake.clone();
            std::thread::Builder::new()
                .name("sls-io-reader".into())
                .spawn(move || {
                    reader_loop(&shared, &epoll, &wake, &main_wake, buffer_bytes, tx);
                })?;
        }
        {
            let (shared, wake, streams) = (shared.clone(), reader_wake.clone(), streams.clone());
            std::thread::Builder::new()
                .name("sls-io-writer".into())
                .spawn(move || {
                    let mut writer = Writer {
                        shared: &shared,
                        streams: &streams,
                        reader_wake: &wake,
                        main_wake: &main_wake,
                        files,
                        limit: buffer_bytes,
                        hooks,
                        writes: 0,
                        stats: IoStats::default(),
                        failed: HashSet::new(),
                        buffer: vec![0u8; COPY_SLICE.min(buffer_bytes.max(4096))],
                    };
                    // Copies go in slices of at most COPY_SLICE, each
                    // followed by up to 16 chunk writes, so a large copy
                    // never starves the other tasks' output (S6b).
                    let mut copies: VecDeque<CopyJob> = VecDeque::new();
                    loop {
                        while let Ok(files) = copy_rx.try_recv() {
                            copies.push_back(CopyJob::new(files));
                        }
                        if let Some(job) = copies.front_mut() {
                            if writer.copy_slice(job) {
                                copies.pop_front();
                            }
                        }
                        let wait = if copies.is_empty() {
                            Duration::from_millis(50)
                        } else {
                            Duration::ZERO
                        };
                        match rx.recv_timeout(wait) {
                            Ok(message) => {
                                writer.handle(message);
                                for message in rx.try_iter().take(15) {
                                    writer.handle(message);
                                }
                            }
                            Err(mpsc::RecvTimeoutError::Timeout) => {}
                            Err(mpsc::RecvTimeoutError::Disconnected) => break,
                        }
                    }
                    // The reader is gone; the last copy requests may follow
                    // the main thread's close.
                    copies.extend(copy_rx.into_iter().map(CopyJob::new));
                    for mut job in copies {
                        while !writer.copy_slice(&mut job) {}
                    }
                    let _ = done_tx.send(writer.stats);
                    main_wake.notify();
                })?;
        }
        Ok(IoHub {
            shared,
            epoll,
            reader_wake,
            streams,
            copy_tx: Some(copy_tx),
            next_token: WAKE + 1,
            writer_done: done_rx,
            finished: None,
        })
    }

    /// The progress on a pipe (a forgotten pipe counts as done and empty).
    pub fn status(&self, token: Token) -> PipeStatus {
        self.shared
            .lock()
            .unwrap()
            .status
            .get(&token)
            .cloned()
            .unwrap_or(PipeStatus {
                done: true,
                eof: true,
                ..PipeStatus::default()
            })
    }

    /// The progress on a pipe, without its extents (a forgotten pipe counts
    /// as done).
    pub fn progress(&self, token: Token) -> Progress {
        self.shared.lock().unwrap().status.get(&token).map_or(
            Progress {
                eof: true,
                done: true,
                lost: 0,
            },
            |s| Progress {
                eof: s.eof,
                done: s.done,
                lost: s.lost,
            },
        )
    }

    /// Forgets a pipe's status (after its task's line is written).
    pub fn forget(&self, token: Token) {
        self.shared.lock().unwrap().status.remove(&token);
    }

    /// Adds the read end of a task pipe whose bytes go to `stream`.
    pub fn add(&mut self, fd: OwnedFd, stream: Stream) -> std::io::Result<Token> {
        sys::set_nonblocking(fd.as_raw_fd())?;
        let token = self.next_token;
        self.next_token += 1;
        self.streams.lock().unwrap().insert(token, stream);
        let raw = fd.as_raw_fd();
        let mut shared = self.shared.lock().unwrap();
        shared.status.insert(token, PipeStatus::default());
        shared.pipes.insert(
            token,
            Pipe {
                fd,
                pending: 0,
                paused: false,
            },
        );
        if let Err(e) = self
            .epoll
            .add(raw, (libc::EPOLLIN | libc::EPOLLONESHOT) as u32, token)
        {
            shared.pipes.remove(&token);
            shared.status.remove(&token);
            return Err(e);
        }
        Ok(token)
    }

    /// Asks the writer to write per-task files from the streams; it serves
    /// these before further chunks (the extents are written already).
    pub fn copy(&self, files: TaskFiles) {
        if let Some(tx) = &self.copy_tx {
            let _ = tx.send(files);
        }
    }

    /// Stops accepting pipes and copies: the threads end once every pipe
    /// reached EOF and every queued message was handled. Poll
    /// [`IoHub::try_finished`] afterwards.
    pub fn close(&mut self) {
        self.copy_tx = None;
        self.shared.lock().unwrap().closing = true;
        self.reader_wake.notify();
    }

    /// The statistics, once the writer has finished after [`IoHub::close`].
    pub fn try_finished(&mut self) -> Option<IoStats> {
        if self.finished.is_none() {
            if let Ok(mut stats) = self.writer_done.try_recv() {
                stats.max_total_pending = self.shared.lock().unwrap().max_total_pending;
                self.finished = Some(stats);
            }
        }
        self.finished
    }
}

fn reader_loop(
    shared: &Mutex<Shared>,
    epoll: &Epoll,
    wake: &EventFd,
    main_wake: &EventFd,
    limit: usize,
    tx: Sender<Message>,
) {
    let mut buffer = vec![0u8; CHUNK];
    loop {
        for token in epoll.wait(-1) {
            if token == WAKE {
                wake.drain();
                let mut guard = shared.lock().unwrap();
                let resume = std::mem::take(&mut guard.resume);
                for token in resume {
                    if let Some(pipe) = guard.pipes.get(&token) {
                        let _ = epoll.modify(
                            pipe.fd.as_raw_fd(),
                            (libc::EPOLLIN | libc::EPOLLONESHOT) as u32,
                            token,
                        );
                    }
                }
            } else {
                let mut reader = PipeReader {
                    shared,
                    epoll,
                    main_wake,
                    limit,
                    tx: &tx,
                };
                reader.read(token, &mut buffer);
            }
        }
        let guard = shared.lock().unwrap();
        if guard.closing && guard.pipes.is_empty() {
            return;
        }
    }
}

struct PipeReader<'a> {
    shared: &'a Mutex<Shared>,
    epoll: &'a Epoll,
    main_wake: &'a EventFd,
    limit: usize,
    tx: &'a Sender<Message>,
}

impl PipeReader<'_> {
    /// Reads a readable pipe until EAGAIN, a full buffer, EOF, or the
    /// per-event read budget.
    fn read(&mut self, token: Token, buffer: &mut [u8]) {
        let rearm = (libc::EPOLLIN | libc::EPOLLONESHOT) as u32;
        for _ in 0..READS_PER_EVENT {
            let (fd, room) = {
                let mut guard = self.shared.lock().unwrap();
                let Some(pipe) = guard.pipes.get_mut(&token) else {
                    return;
                };
                let room = self.limit.saturating_sub(pipe.pending);
                if room == 0 {
                    // Not re-armed: the writer resumes it once it drained.
                    pipe.paused = true;
                    return;
                }
                (pipe.fd.as_raw_fd(), room.min(buffer.len()))
            };
            // SAFETY: reading into a buffer of at least `room` bytes from an
            // fd that stays open while it is in `pipes` (only this thread
            // removes it).
            let n = unsafe { libc::read(fd, buffer.as_mut_ptr().cast(), room) };
            if n > 0 {
                let n = n as usize;
                {
                    let mut guard = self.shared.lock().unwrap();
                    if let Some(pipe) = guard.pipes.get_mut(&token) {
                        pipe.pending += n;
                    }
                    guard.total_pending += n;
                    guard.max_total_pending = guard.max_total_pending.max(guard.total_pending);
                }
                let _ = self.tx.send(Message::Chunk(token, buffer[..n].to_vec()));
                continue;
            }
            let error = std::io::Error::last_os_error();
            if n < 0 && error.raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            if n < 0 && error.raw_os_error() == Some(libc::EAGAIN) {
                let _ = self.epoll.modify(fd, rearm, token);
                return;
            }
            // EOF (or a read error, treated alike).
            let _ = self.epoll.delete(fd);
            {
                let mut guard = self.shared.lock().unwrap();
                guard.pipes.remove(&token);
                if let Some(status) = guard.status.get_mut(&token) {
                    status.eof = true;
                }
            }
            self.main_wake.notify();
            let _ = self.tx.send(Message::Eof(token));
            return;
        }
        // Budget used up: re-arm, so other pipes get their turn.
        let guard = self.shared.lock().unwrap();
        if let Some(pipe) = guard.pipes.get(&token) {
            let _ = self.epoll.modify(pipe.fd.as_raw_fd(), rearm, token);
        }
    }
}

struct Writer<'a> {
    shared: &'a Mutex<Shared>,
    streams: &'a Mutex<HashMap<Token, Stream>>,
    reader_wake: &'a EventFd,
    main_wake: &'a EventFd,
    /// `output.out`, `output.err`.
    files: [StreamFile; 2],
    limit: usize,
    hooks: TestHooks,
    /// Chunk writes so far.
    writes: u64,
    stats: IoStats,
    /// Streams whose write failed (logged once).
    failed: HashSet<usize>,
    buffer: Vec<u8>,
}

/// A copy into per-task files in progress.
struct CopyJob {
    files: TaskFiles,
    /// 0: `.out`, 1: `.err`, 2: done.
    part: usize,
    extent: usize,
    /// Bytes of the current extent copied.
    within: u64,
    target: Option<File>,
}

impl CopyJob {
    fn new(files: TaskFiles) -> CopyJob {
        CopyJob {
            files,
            part: 0,
            extent: 0,
            within: 0,
            target: None,
        }
    }
}

impl Writer<'_> {
    fn stream_file(&mut self, token: Token) -> Option<usize> {
        let stream = *self.streams.lock().unwrap().get(&token)?;
        Some(match stream {
            Stream::Out => 0,
            Stream::Err => 1,
        })
    }

    fn handle(&mut self, message: Message) {
        match message {
            Message::Chunk(token, data) => self.chunk(token, &data),
            Message::Eof(token) => {
                self.streams.lock().unwrap().remove(&token);
                if let Some(s) = self.shared.lock().unwrap().status.get_mut(&token) {
                    s.done = true;
                }
                self.main_wake.notify();
            }
        }
    }

    /// Appends a chunk to its stream and records its extent.
    fn chunk(&mut self, token: Token, data: &[u8]) {
        self.writes += 1;
        let inject = self.hooks.fail_write == Some(self.writes);
        let written = self.stream_file(token).and_then(|i| {
            let stream = &mut self.files[i];
            let offset = stream.offset;
            let result = if inject {
                Err(std::io::Error::other("injected write error (test hook)"))
            } else {
                stream.file.write_all(data)
            };
            match result {
                Ok(()) => {
                    stream.offset += data.len() as u64;
                    Some(offset)
                }
                Err(e) => {
                    // The file's length is the truth again; the partial
                    // bytes belong to no extent.
                    stream.offset = stream.file.metadata().map_or(stream.offset, |m| m.len());
                    self.stats.write_errors += 1;
                    if self.failed.insert(i) {
                        crate::log(&format!("task output write failed: {e}"));
                    }
                    None
                }
            }
        });
        if let Some(delay) = self.hooks.write_delay {
            std::thread::sleep(delay);
        }
        let mut guard = self.shared.lock().unwrap();
        guard.total_pending -= data.len();
        if let Some(s) = guard.status.get_mut(&token) {
            match written {
                Some(offset) => push_extent(&mut s.extents, offset, data.len() as u64),
                None => s.lost += data.len() as u64,
            }
        }
        if let Some(pipe) = guard.pipes.get_mut(&token) {
            pipe.pending -= data.len();
            if pipe.paused && pipe.pending <= self.limit / 2 {
                pipe.paused = false;
                guard.resume.push(token);
                drop(guard);
                self.reader_wake.notify();
            }
        }
    }

    /// Copies the next slice (at most [`COPY_SLICE`]) of a job; returns
    /// whether the job is done.
    fn copy_slice(&mut self, job: &mut CopyJob) -> bool {
        let mut budget = COPY_SLICE;
        while job.part < 2 && budget > 0 {
            let (path, extents) = if job.part == 0 {
                (&job.files.out_path, &job.files.out_extents)
            } else {
                (&job.files.err_path, &job.files.err_extents)
            };
            let step = (|| -> std::io::Result<bool> {
                if job.target.is_none() {
                    if let Some(parent) = path.parent() {
                        fs::create_dir_all(parent)?;
                    }
                    job.target = Some(File::create(path)?);
                }
                let target = job.target.as_mut().expect("open");
                let Some(&(offset, length)) = extents.get(job.extent) else {
                    if job.part == 1 {
                        if let Some(text) = &job.files.err_text {
                            target.write_all(text.as_bytes())?;
                        }
                    }
                    return Ok(true);
                };
                let n = (length - job.within)
                    .min(budget as u64)
                    .min(self.buffer.len() as u64) as usize;
                self.files[job.part]
                    .file
                    .read_exact_at(&mut self.buffer[..n], offset + job.within)?;
                target.write_all(&self.buffer[..n])?;
                budget -= n;
                job.within += n as u64;
                if job.within == length {
                    job.extent += 1;
                    job.within = 0;
                }
                Ok(false)
            })();
            let part_done = match step {
                Ok(done) => done,
                Err(e) => {
                    crate::log(&format!("cannot write {}: {e}", path.display()));
                    true
                }
            };
            if part_done {
                job.part += 1;
                job.extent = 0;
                job.within = 0;
                job.target = None;
            }
        }
        job.part >= 2
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adjacent_extents_merge() {
        let mut extents = Vec::new();
        push_extent(&mut extents, 0, 10);
        push_extent(&mut extents, 10, 5);
        push_extent(&mut extents, 20, 1);
        push_extent(&mut extents, 21, 0);
        push_extent(&mut extents, 21, 4);
        assert_eq!(extents, [(0, 15), (20, 5)]);
    }
}
