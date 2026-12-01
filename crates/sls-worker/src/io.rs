//! Task output: one epoll reader thread and one writer thread (plan §3.3
//! step 3, S7, R17).
//!
//! - The pipes are created blocking; only the worker's **read end** is set
//!   to `O_NONBLOCK`. The task's write end stays blocking, so a full pipe
//!   blocks the task instead of failing its writes with EAGAIN.
//! - The reader reads into per-stream buffers bounded by `io_buffer_bytes`.
//!   A stream whose buffer is full is not re-armed in epoll (`EPOLLONESHOT`),
//!   so its pipe fills up and the task blocks: backpressure, never loss.
//! - The writer thread writes the chunks to `tasks/<task_id>.out|.err`,
//!   creating each file (and `tasks/`) on its first byte. A slow file system
//!   delays only the writer; the reader keeps serving the other streams
//!   until their own buffers are full.
//! - Each stream's progress ([`StreamStatus`]) is shared with the main
//!   thread, which is woken through the `main_wake` eventfd when a stream
//!   reaches EOF or is completely written.

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::Write;
use std::os::fd::{AsRawFd, OwnedFd};
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::sys::{self, Epoll, EventFd};

/// The largest single read.
const CHUNK: usize = 64 * 1024;
/// Reads per readiness event before yielding to other streams.
const READS_PER_EVENT: usize = 16;
/// The token of the reader's own wake-up eventfd.
const WAKE: u64 = 0;

/// A stream's id.
pub type Token = u64;

/// What happened to one stream so far.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StreamStatus {
    /// Bytes written to the file.
    pub written: u64,
    /// The file was created (on the first byte).
    pub created: bool,
    /// The reader saw EOF: every writer of the pipe is gone.
    pub eof: bool,
    /// EOF, and every byte was handled by the writer: the counts are final.
    pub done: bool,
}

struct Stream {
    fd: OwnedFd,
    /// Bytes read but not yet written.
    pending: usize,
    /// Not armed in epoll because its buffer is full.
    paused: bool,
}

#[derive(Default)]
struct Shared {
    streams: HashMap<Token, Stream>,
    /// Paused streams the writer has drained, to re-arm.
    resume: Vec<Token>,
    /// No more streams will be added; the reader exits when none is left.
    closing: bool,
    max_total_pending: usize,
    total_pending: usize,
    status: HashMap<Token, StreamStatus>,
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
    paths: Arc<Mutex<HashMap<Token, PathBuf>>>,
    next_token: Token,
    writer_done: Receiver<IoStats>,
    finished: Option<IoStats>,
}

impl IoHub {
    /// Starts the threads. `main_wake` is notified when a stream reaches EOF
    /// or is done, and when the writer has finished. `write_delay` is a test
    /// hook (a sleep after each write) that emulates a slow file system.
    pub fn start(
        buffer_bytes: usize,
        write_delay: Option<Duration>,
        main_wake: Arc<EventFd>,
    ) -> std::io::Result<IoHub> {
        let shared = Arc::new(Mutex::new(Shared::default()));
        let epoll = Arc::new(Epoll::new()?);
        let reader_wake = Arc::new(EventFd::new()?);
        epoll.add(reader_wake.raw(), libc::EPOLLIN as u32, WAKE)?;
        let paths: Arc<Mutex<HashMap<Token, PathBuf>>> = Arc::default();
        let (tx, rx) = mpsc::channel();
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
            let (shared, wake, paths) = (shared.clone(), reader_wake.clone(), paths.clone());
            std::thread::Builder::new()
                .name("sls-io-writer".into())
                .spawn(move || {
                    let ends = Ends {
                        reader_wake: &wake,
                        main_wake: &main_wake,
                    };
                    let stats = writer_loop(&shared, &paths, &ends, rx, buffer_bytes, write_delay);
                    let _ = done_tx.send(stats);
                    main_wake.notify();
                })?;
        }
        Ok(IoHub {
            shared,
            epoll,
            reader_wake,
            paths,
            next_token: WAKE + 1,
            writer_done: done_rx,
            finished: None,
        })
    }

    /// The progress on a stream (a forgotten stream counts as done).
    pub fn status(&self, token: Token) -> StreamStatus {
        self.shared
            .lock()
            .unwrap()
            .status
            .get(&token)
            .copied()
            .unwrap_or(StreamStatus {
                done: true,
                eof: true,
                ..StreamStatus::default()
            })
    }

    /// Forgets a stream's status (after its task's line is written).
    pub fn forget(&self, token: Token) {
        self.shared.lock().unwrap().status.remove(&token);
    }

    /// Adds the read end of a task pipe whose bytes go to `path`.
    pub fn add(&mut self, fd: OwnedFd, path: PathBuf) -> std::io::Result<Token> {
        sys::set_nonblocking(fd.as_raw_fd())?;
        let token = self.next_token;
        self.next_token += 1;
        self.paths.lock().unwrap().insert(token, path);
        let raw = fd.as_raw_fd();
        let mut shared = self.shared.lock().unwrap();
        shared.status.insert(token, StreamStatus::default());
        shared.streams.insert(
            token,
            Stream {
                fd,
                pending: 0,
                paused: false,
            },
        );
        if let Err(e) = self
            .epoll
            .add(raw, (libc::EPOLLIN | libc::EPOLLONESHOT) as u32, token)
        {
            shared.streams.remove(&token);
            shared.status.remove(&token);
            return Err(e);
        }
        Ok(token)
    }

    /// Stops accepting streams: the threads end once every stream reached
    /// EOF and was written. Poll [`IoHub::try_finished`] afterwards.
    pub fn close(&self) {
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
                    if let Some(stream) = guard.streams.get(&token) {
                        let _ = epoll.modify(
                            stream.fd.as_raw_fd(),
                            (libc::EPOLLIN | libc::EPOLLONESHOT) as u32,
                            token,
                        );
                    }
                }
            } else {
                let mut reader = StreamReader {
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
        if guard.closing && guard.streams.is_empty() {
            return;
        }
    }
}

struct StreamReader<'a> {
    shared: &'a Mutex<Shared>,
    epoll: &'a Epoll,
    main_wake: &'a EventFd,
    limit: usize,
    tx: &'a Sender<Message>,
}

impl StreamReader<'_> {
    /// Reads a readable stream until EAGAIN, a full buffer, EOF, or the
    /// per-event read budget.
    fn read(&mut self, token: Token, buffer: &mut [u8]) {
        let rearm = (libc::EPOLLIN | libc::EPOLLONESHOT) as u32;
        for _ in 0..READS_PER_EVENT {
            let (fd, room) = {
                let mut guard = self.shared.lock().unwrap();
                let Some(stream) = guard.streams.get_mut(&token) else {
                    return;
                };
                let room = self.limit.saturating_sub(stream.pending);
                if room == 0 {
                    // Not re-armed: the writer resumes it once it drained.
                    stream.paused = true;
                    return;
                }
                (stream.fd.as_raw_fd(), room.min(buffer.len()))
            };
            // SAFETY: reading into a buffer of at least `room` bytes from an
            // fd that stays open while it is in `streams` (only this thread
            // removes it).
            let n = unsafe { libc::read(fd, buffer.as_mut_ptr().cast(), room) };
            if n > 0 {
                let n = n as usize;
                {
                    let mut guard = self.shared.lock().unwrap();
                    if let Some(stream) = guard.streams.get_mut(&token) {
                        stream.pending += n;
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
                guard.streams.remove(&token);
                if let Some(status) = guard.status.get_mut(&token) {
                    status.eof = true;
                }
            }
            self.main_wake.notify();
            let _ = self.tx.send(Message::Eof(token));
            return;
        }
        // Budget used up: re-arm, so other streams get their turn.
        let guard = self.shared.lock().unwrap();
        if let Some(stream) = guard.streams.get(&token) {
            let _ = self.epoll.modify(stream.fd.as_raw_fd(), rearm, token);
        }
    }
}

/// Whom the writer wakes.
struct Ends<'a> {
    reader_wake: &'a EventFd,
    main_wake: &'a EventFd,
}

fn writer_loop(
    shared: &Mutex<Shared>,
    paths: &Mutex<HashMap<Token, PathBuf>>,
    ends: &Ends<'_>,
    rx: Receiver<Message>,
    limit: usize,
    write_delay: Option<Duration>,
) -> IoStats {
    let mut files: HashMap<Token, Option<File>> = HashMap::new();
    let mut stats = IoStats::default();
    let mut failed = HashSet::new();
    for message in rx {
        match message {
            Message::Chunk(token, data) => {
                let file = files.entry(token).or_insert_with(|| {
                    let path = paths.lock().unwrap().get(&token).cloned()?;
                    if let Some(parent) = path.parent() {
                        let _ = fs::create_dir_all(parent);
                    }
                    let file = File::create(&path)
                        .inspect_err(|e| {
                            crate::log(&format!("cannot create {}: {e}", path.display()));
                        })
                        .ok()?;
                    if let Some(s) = shared.lock().unwrap().status.get_mut(&token) {
                        s.created = true;
                    }
                    Some(file)
                });
                let ok = match file {
                    Some(f) => match f.write_all(&data) {
                        Ok(()) => true,
                        Err(e) => {
                            stats.write_errors += 1;
                            if failed.insert(token) {
                                crate::log(&format!("task output write failed: {e}"));
                            }
                            false
                        }
                    },
                    None => false,
                };
                if let Some(delay) = write_delay {
                    std::thread::sleep(delay);
                }
                let mut guard = shared.lock().unwrap();
                guard.total_pending -= data.len();
                if ok {
                    if let Some(s) = guard.status.get_mut(&token) {
                        s.written += data.len() as u64;
                    }
                }
                if let Some(stream) = guard.streams.get_mut(&token) {
                    stream.pending -= data.len();
                    if stream.paused && stream.pending <= limit / 2 {
                        stream.paused = false;
                        guard.resume.push(token);
                        drop(guard);
                        ends.reader_wake.notify();
                    }
                }
            }
            Message::Eof(token) => {
                files.remove(&token);
                paths.lock().unwrap().remove(&token);
                if let Some(s) = shared.lock().unwrap().status.get_mut(&token) {
                    s.done = true;
                }
                ends.main_wake.notify();
            }
        }
    }
    stats
}
