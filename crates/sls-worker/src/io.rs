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

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Write;
use std::os::fd::{AsRawFd, OwnedFd};
use std::path::PathBuf;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use crate::sys::{self, Epoll, EventFd};

/// The largest single read.
const CHUNK: usize = 64 * 1024;
/// Reads per readiness event before yielding to other streams.
const READS_PER_EVENT: usize = 16;
/// The token of the wake-up eventfd.
const WAKE: u64 = 0;

struct Stream {
    fd: OwnedFd,
    /// Bytes read but not yet written.
    pending: usize,
    /// Not armed in epoll because its buffer is full.
    paused: bool,
}

#[derive(Default)]
struct Shared {
    streams: HashMap<u64, Stream>,
    /// Paused streams the writer has drained, to re-arm.
    resume: Vec<u64>,
    /// No more streams will be added; the reader exits when none is left.
    closing: bool,
    /// The largest sum of pending bytes seen.
    max_total_pending: usize,
    total_pending: usize,
}

enum Message {
    Chunk(u64, Vec<u8>),
    Eof(u64),
}

/// What the writer has done with one stream.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StreamStatus {
    /// Bytes written to the file (0: no file was created).
    pub written: u64,
    /// EOF was reached and every byte was handled.
    pub done: bool,
}

/// A stream's id.
pub type Token = u64;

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
    wake: Arc<EventFd>,
    files: Arc<Mutex<HashMap<u64, PathBuf>>>,
    status: Arc<Mutex<HashMap<u64, StreamStatus>>>,
    /// Written by the writer when a stream is done (the main loop polls it).
    done_event: Arc<EventFd>,
    next_token: u64,
    reader: Option<JoinHandle<()>>,
    writer_done: Receiver<IoStats>,
}

impl IoHub {
    /// Starts the threads. `write_delay` is a test hook (a sleep after each
    /// write) that emulates a slow file system.
    pub fn start(buffer_bytes: usize, write_delay: Option<Duration>) -> std::io::Result<IoHub> {
        let shared = Arc::new(Mutex::new(Shared::default()));
        let epoll = Arc::new(Epoll::new()?);
        let wake = Arc::new(EventFd::new()?);
        epoll.add(wake.raw(), libc::EPOLLIN as u32, WAKE)?;
        let files: Arc<Mutex<HashMap<u64, PathBuf>>> = Arc::default();
        let status: Arc<Mutex<HashMap<u64, StreamStatus>>> = Arc::default();
        let done_event = Arc::new(EventFd::new()?);
        let (tx, rx) = mpsc::channel();
        let (done_tx, done_rx) = mpsc::channel();
        let reader = {
            let (shared, epoll, wake) = (shared.clone(), epoll.clone(), wake.clone());
            std::thread::Builder::new()
                .name("sls-io-reader".into())
                .spawn(move || reader_loop(&shared, &epoll, &wake, buffer_bytes, tx))?
        };
        {
            let (shared, wake, files) = (shared.clone(), wake.clone(), files.clone());
            let (status, done_event) = (status.clone(), done_event.clone());
            std::thread::Builder::new()
                .name("sls-io-writer".into())
                .spawn(move || {
                    let ends = Ends {
                        status: &status,
                        done_event: &done_event,
                    };
                    let stats =
                        writer_loop(&shared, &wake, &files, &ends, rx, buffer_bytes, write_delay);
                    let _ = done_tx.send(stats);
                })?;
        }
        Ok(IoHub {
            shared,
            epoll,
            wake,
            files,
            status,
            done_event,
            next_token: WAKE + 1,
            reader: Some(reader),
            writer_done: done_rx,
        })
    }

    /// The fd that becomes readable when a stream is done.
    pub fn done_fd(&self) -> std::os::fd::RawFd {
        self.done_event.raw()
    }

    /// Clears the readiness of [`IoHub::done_fd`].
    pub fn drain_done(&self) {
        self.done_event.drain();
    }

    /// The writer's progress on a stream.
    pub fn status(&self, token: Token) -> StreamStatus {
        self.status
            .lock()
            .unwrap()
            .get(&token)
            .copied()
            .unwrap_or(StreamStatus {
                written: 0,
                done: true,
            })
    }

    /// Forgets a stream's status (after its task's line is written).
    pub fn forget(&self, token: Token) {
        self.status.lock().unwrap().remove(&token);
    }

    /// Adds the read end of a task pipe whose bytes go to `path`.
    pub fn add(&mut self, fd: OwnedFd, path: PathBuf) -> std::io::Result<Token> {
        sys::set_nonblocking(fd.as_raw_fd())?;
        let token = self.next_token;
        self.next_token += 1;
        self.files.lock().unwrap().insert(token, path);
        self.status
            .lock()
            .unwrap()
            .insert(token, StreamStatus::default());
        let raw = fd.as_raw_fd();
        let mut shared = self.shared.lock().unwrap();
        shared.streams.insert(
            token,
            Stream {
                fd,
                pending: 0,
                paused: false,
            },
        );
        self.epoll
            .add(raw, (libc::EPOLLIN | libc::EPOLLONESHOT) as u32, token)
            .inspect_err(|_| {
                shared.streams.remove(&token);
                self.status.lock().unwrap().remove(&token);
            })?;
        Ok(token)
    }

    /// Stops accepting streams and waits up to `timeout` until every stream
    /// reached EOF and was written. Returns `None` on timeout (the threads
    /// are then abandoned; they die with the process).
    pub fn finish(mut self, timeout: Duration) -> Option<IoStats> {
        self.shared.lock().unwrap().closing = true;
        self.wake.notify();
        let stats = self.writer_done.recv_timeout(timeout).ok();
        if stats.is_some() {
            if let Some(reader) = self.reader.take() {
                let _ = reader.join();
            }
        }
        stats.map(|mut s| {
            s.max_total_pending = self.shared.lock().unwrap().max_total_pending;
            s
        })
    }
}

fn reader_loop(
    shared: &Mutex<Shared>,
    epoll: &Epoll,
    wake: &EventFd,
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
                read_stream(shared, epoll, token, limit, &mut buffer, &tx);
            }
        }
        let guard = shared.lock().unwrap();
        if guard.closing && guard.streams.is_empty() {
            return;
        }
    }
}

/// Reads a readable stream until EAGAIN, a full buffer, EOF, or the
/// per-event read budget.
fn read_stream(
    shared: &Mutex<Shared>,
    epoll: &Epoll,
    token: u64,
    limit: usize,
    buffer: &mut [u8],
    tx: &Sender<Message>,
) {
    for _ in 0..READS_PER_EVENT {
        let (fd, room) = {
            let mut guard = shared.lock().unwrap();
            let Some(stream) = guard.streams.get_mut(&token) else {
                return;
            };
            let room = limit.saturating_sub(stream.pending);
            if room == 0 {
                // Not re-armed: the writer resumes it once it has drained.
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
                let mut guard = shared.lock().unwrap();
                if let Some(stream) = guard.streams.get_mut(&token) {
                    stream.pending += n;
                }
                guard.total_pending += n;
                guard.max_total_pending = guard.max_total_pending.max(guard.total_pending);
            }
            let _ = tx.send(Message::Chunk(token, buffer[..n].to_vec()));
            continue;
        }
        let error = std::io::Error::last_os_error();
        if n < 0 && error.raw_os_error() == Some(libc::EINTR) {
            continue;
        }
        if n < 0 && error.raw_os_error() == Some(libc::EAGAIN) {
            let _ = epoll.modify(fd, (libc::EPOLLIN | libc::EPOLLONESHOT) as u32, token);
            return;
        }
        // EOF (or a read error, treated alike).
        let _ = epoll.delete(fd);
        shared.lock().unwrap().streams.remove(&token);
        let _ = tx.send(Message::Eof(token));
        return;
    }
    // Budget used up: re-arm, so other streams get their turn.
    let guard = shared.lock().unwrap();
    if let Some(stream) = guard.streams.get(&token) {
        let _ = epoll.modify(
            stream.fd.as_raw_fd(),
            (libc::EPOLLIN | libc::EPOLLONESHOT) as u32,
            token,
        );
    }
}

/// Where the writer reports finished streams.
struct Ends<'a> {
    status: &'a Mutex<HashMap<u64, StreamStatus>>,
    done_event: &'a EventFd,
}

fn writer_loop(
    shared: &Mutex<Shared>,
    wake: &EventFd,
    paths: &Mutex<HashMap<u64, PathBuf>>,
    ends: &Ends<'_>,
    rx: Receiver<Message>,
    limit: usize,
    write_delay: Option<Duration>,
) -> IoStats {
    let mut files: HashMap<u64, Option<File>> = HashMap::new();
    let mut stats = IoStats::default();
    let mut failed_paths = std::collections::HashSet::new();
    for message in rx {
        match message {
            Message::Chunk(token, data) => {
                let file = files.entry(token).or_insert_with(|| {
                    let path = paths.lock().unwrap().get(&token).cloned()?;
                    if let Some(parent) = path.parent() {
                        let _ = fs::create_dir_all(parent);
                    }
                    File::create(&path)
                        .inspect_err(|e| {
                            crate::log(&format!("cannot create {}: {e}", path.display()));
                        })
                        .ok()
                });
                if let Some(f) = file {
                    if let Err(e) = f.write_all(&data) {
                        stats.write_errors += 1;
                        if failed_paths.insert(token) {
                            crate::log(&format!("task output write failed: {e}"));
                        }
                    } else if let Some(s) = ends.status.lock().unwrap().get_mut(&token) {
                        s.written += data.len() as u64;
                    }
                }
                if let Some(delay) = write_delay {
                    std::thread::sleep(delay);
                }
                let mut guard = shared.lock().unwrap();
                guard.total_pending -= data.len();
                if let Some(stream) = guard.streams.get_mut(&token) {
                    stream.pending -= data.len();
                    if stream.paused && stream.pending <= limit / 2 {
                        stream.paused = false;
                        guard.resume.push(token);
                        drop(guard);
                        wake.notify();
                    }
                }
            }
            Message::Eof(token) => {
                files.remove(&token);
                paths.lock().unwrap().remove(&token);
                if let Some(s) = ends.status.lock().unwrap().get_mut(&token) {
                    s.done = true;
                }
                ends.done_event.notify();
            }
        }
    }
    stats
}
