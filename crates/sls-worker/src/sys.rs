//! Thin wrappers around the Linux system calls the worker needs: signalfd,
//! epoll, eventfd, pidfd, waitid/wait4, prctl. All `unsafe` lives here.

use std::ffi::CStr;
use std::io;
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};

fn check(ret: libc::c_int) -> io::Result<libc::c_int> {
    if ret < 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(ret)
    }
}

/// A signal set.
pub fn sigset(signals: &[libc::c_int]) -> libc::sigset_t {
    // SAFETY: sigemptyset/sigaddset initialise and modify a local set.
    unsafe {
        let mut set: libc::sigset_t = std::mem::zeroed();
        libc::sigemptyset(&mut set);
        for &signal in signals {
            libc::sigaddset(&mut set, signal);
        }
        set
    }
}

/// Blocks `signals` in the calling thread; threads spawned afterwards
/// inherit the mask, and so would children ([`crate::task::spawn`] resets
/// it).
pub fn block_signals(signals: &[libc::c_int]) -> io::Result<()> {
    let set = sigset(signals);
    // SAFETY: valid set pointer, null old-set pointer.
    let ret = unsafe { libc::pthread_sigmask(libc::SIG_BLOCK, &set, std::ptr::null_mut()) };
    if ret != 0 {
        return Err(io::Error::from_raw_os_error(ret));
    }
    Ok(())
}

/// A non-blocking signalfd for `signals` (which must be blocked).
pub fn signalfd(signals: &[libc::c_int]) -> io::Result<OwnedFd> {
    let set = sigset(signals);
    // SAFETY: -1 creates a new fd; flags are valid.
    let fd = check(unsafe { libc::signalfd(-1, &set, libc::SFD_NONBLOCK | libc::SFD_CLOEXEC) })?;
    // SAFETY: fd is a new, owned descriptor.
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

/// Reads all pending signals from a non-blocking signalfd.
pub fn read_signals(fd: &OwnedFd) -> Vec<libc::c_int> {
    let mut signals = Vec::new();
    loop {
        // SAFETY: zeroed POD struct.
        let mut info: libc::signalfd_siginfo = unsafe { std::mem::zeroed() };
        let size = std::mem::size_of::<libc::signalfd_siginfo>();
        // SAFETY: buffer of the right size.
        let n = unsafe {
            libc::read(
                fd.as_raw_fd(),
                (&mut info as *mut libc::signalfd_siginfo).cast(),
                size,
            )
        };
        if n as usize != size {
            break;
        }
        signals.push(info.ssi_signo as libc::c_int);
    }
    signals
}

/// Waits until one of `fds` is readable or the timeout passes (`None`:
/// forever).
pub fn poll_readable(fds: &[RawFd], timeout_ms: Option<i32>) {
    let mut pfds: Vec<libc::pollfd> = fds
        .iter()
        .map(|&fd| libc::pollfd {
            fd,
            events: libc::POLLIN,
            revents: 0,
        })
        .collect();
    // SAFETY: a valid pollfd array. EINTR and errors just return early.
    unsafe {
        libc::poll(
            pfds.as_mut_ptr(),
            pfds.len() as libc::nfds_t,
            timeout_ms.unwrap_or(-1),
        )
    };
}

/// Makes the worker the reaper of its orphaned descendants.
pub fn set_child_subreaper() -> io::Result<()> {
    // SAFETY: plain prctl call.
    check(unsafe { libc::prctl(libc::PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) }).map(|_| ())
}

/// Sets `O_NONBLOCK` on `fd` (its open file description).
pub fn set_nonblocking(fd: RawFd) -> io::Result<()> {
    // SAFETY: fcntl on a caller-provided fd.
    unsafe {
        let flags = check(libc::fcntl(fd, libc::F_GETFL))?;
        check(libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK))?;
    }
    Ok(())
}

/// `epoll` instance.
pub struct Epoll {
    fd: OwnedFd,
}

impl Epoll {
    pub fn new() -> io::Result<Epoll> {
        // SAFETY: plain call.
        let fd = check(unsafe { libc::epoll_create1(libc::EPOLL_CLOEXEC) })?;
        // SAFETY: new owned fd.
        Ok(Epoll {
            fd: unsafe { OwnedFd::from_raw_fd(fd) },
        })
    }

    fn ctl(&self, op: libc::c_int, fd: RawFd, events: u32, token: u64) -> io::Result<()> {
        let mut event = libc::epoll_event { events, u64: token };
        // SAFETY: valid epoll fd and event pointer.
        check(unsafe { libc::epoll_ctl(self.fd.as_raw_fd(), op, fd, &mut event) }).map(|_| ())
    }

    pub fn add(&self, fd: RawFd, events: u32, token: u64) -> io::Result<()> {
        self.ctl(libc::EPOLL_CTL_ADD, fd, events, token)
    }

    pub fn modify(&self, fd: RawFd, events: u32, token: u64) -> io::Result<()> {
        self.ctl(libc::EPOLL_CTL_MOD, fd, events, token)
    }

    pub fn delete(&self, fd: RawFd) -> io::Result<()> {
        self.ctl(libc::EPOLL_CTL_DEL, fd, 0, 0)
    }

    /// Waits for events; returns the tokens of the ready fds.
    pub fn wait(&self, timeout_ms: i32) -> Vec<u64> {
        // SAFETY: zeroed POD array.
        let mut events: [libc::epoll_event; 64] = unsafe { std::mem::zeroed() };
        // SAFETY: valid buffer of 64 events.
        let n =
            unsafe { libc::epoll_wait(self.fd.as_raw_fd(), events.as_mut_ptr(), 64, timeout_ms) };
        if n <= 0 {
            return Vec::new();
        }
        events[..n as usize].iter().map(|e| e.u64).collect()
    }
}

/// An eventfd used to wake a thread blocked in `epoll_wait`.
pub struct EventFd {
    fd: OwnedFd,
}

impl EventFd {
    pub fn new() -> io::Result<EventFd> {
        // SAFETY: plain call.
        let fd = check(unsafe { libc::eventfd(0, libc::EFD_NONBLOCK | libc::EFD_CLOEXEC) })?;
        // SAFETY: new owned fd.
        Ok(EventFd {
            fd: unsafe { OwnedFd::from_raw_fd(fd) },
        })
    }

    pub fn raw(&self) -> RawFd {
        self.fd.as_raw_fd()
    }

    pub fn notify(&self) {
        let one: u64 = 1;
        // SAFETY: 8-byte write to an eventfd.
        unsafe { libc::write(self.fd.as_raw_fd(), (&one as *const u64).cast(), 8) };
    }

    pub fn drain(&self) {
        let mut value: u64 = 0;
        // SAFETY: 8-byte read from an eventfd.
        unsafe { libc::read(self.fd.as_raw_fd(), (&mut value as *mut u64).cast(), 8) };
    }
}

/// Sends `signal` to process `pid` (negative: a process group). Errors
/// (ESRCH) are ignored.
pub fn kill(pid: i32, signal: libc::c_int) {
    // SAFETY: plain call.
    unsafe { libc::kill(pid, signal) };
}

/// Sends `signal` to `pid` only if it is still the process that started at
/// `starttime` (field 22 of `/proc/<pid>/stat`): the pid is pinned with a
/// pidfd before the check, so a reused pid is never hit.
pub fn kill_verified(pid: i32, starttime: u64, signal: libc::c_int) {
    // SAFETY: plain syscall; returns an fd or -1.
    let pidfd = unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0) } as libc::c_int;
    if pidfd < 0 {
        // ESRCH: gone. Anything else (ENOSYS on old kernels, EMFILE, …):
        // fall back to a start-time check and kill(2), with the small
        // pid-reuse window that pidfds close.
        if io::Error::last_os_error().raw_os_error() != Some(libc::ESRCH)
            && crate::procfs::read_stat(pid).is_some_and(|s| s.starttime == starttime)
        {
            kill(pid, signal);
        }
        return;
    }
    // SAFETY: new owned fd.
    let pidfd = unsafe { OwnedFd::from_raw_fd(pidfd) };
    if crate::procfs::read_stat(pid).is_some_and(|s| s.starttime == starttime) {
        // SAFETY: valid pidfd, null siginfo.
        unsafe {
            libc::syscall(
                libc::SYS_pidfd_send_signal,
                pidfd.as_raw_fd(),
                signal,
                std::ptr::null::<libc::siginfo_t>(),
                0,
            )
        };
    }
}

/// How a child ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exit {
    Code(i32),
    Signal(i32),
}

/// A reaped child.
#[derive(Clone, Copy, Debug)]
pub struct Reaped {
    pub exit: Exit,
    /// User + system CPU seconds of the child and its waited-for
    /// descendants.
    pub cpu_s: f64,
    /// `ru_maxrss` in bytes.
    pub maxrss_bytes: u64,
}

/// Whether the child `pid` has exited, without reaping it: an unreaped
/// zombie keeps its pid, and so its process group id, reserved.
pub fn has_exited(pid: i32) -> bool {
    // SAFETY: zeroed siginfo; si_pid stays 0 if the child has not exited.
    unsafe {
        let mut info: libc::siginfo_t = std::mem::zeroed();
        let ret = libc::waitid(
            libc::P_PID,
            pid as libc::id_t,
            &mut info,
            libc::WEXITED | libc::WNOHANG | libc::WNOWAIT,
        );
        ret == 0 && info.si_pid() == pid
    }
}

/// Raises the soft `RLIMIT_NOFILE` to the hard limit (the worker holds two
/// pipes per running task) and returns the original limits, which the
/// tasks get back.
pub fn raise_nofile() -> Option<libc::rlimit> {
    // SAFETY: valid out-pointer.
    unsafe {
        let mut limit: libc::rlimit = std::mem::zeroed();
        if libc::getrlimit(libc::RLIMIT_NOFILE, &mut limit) != 0 {
            return None;
        }
        let raised = libc::rlimit {
            rlim_cur: limit.rlim_max,
            rlim_max: limit.rlim_max,
        };
        if libc::setrlimit(libc::RLIMIT_NOFILE, &raised) != 0 {
            return None;
        }
        Some(limit)
    }
}

/// The pid of a child that can be reaped, without reaping it (so its pid,
/// and its process group id, stay reserved).
pub fn peek_exited_child() -> Option<i32> {
    // SAFETY: zeroed siginfo; si_pid stays 0 if no child is waitable.
    unsafe {
        let mut info: libc::siginfo_t = std::mem::zeroed();
        let ret = libc::waitid(
            libc::P_ALL,
            0,
            &mut info,
            libc::WEXITED | libc::WNOHANG | libc::WNOWAIT,
        );
        if ret < 0 {
            return None;
        }
        let pid = info.si_pid();
        (pid > 0).then_some(pid)
    }
}

/// Reaps `pid` (which must be waitable) and returns its status and usage.
pub fn reap(pid: i32) -> Option<Reaped> {
    // SAFETY: valid out-pointers.
    unsafe {
        let mut status: libc::c_int = 0;
        let mut usage: libc::rusage = std::mem::zeroed();
        let ret = libc::wait4(pid, &mut status, libc::WNOHANG, &mut usage);
        if ret != pid {
            return None;
        }
        let exit = if libc::WIFSIGNALED(status) {
            Exit::Signal(libc::WTERMSIG(status))
        } else {
            Exit::Code(libc::WEXITSTATUS(status))
        };
        let seconds = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 / 1e6;
        Some(Reaped {
            exit,
            cpu_s: seconds(usage.ru_utime) + seconds(usage.ru_stime),
            maxrss_bytes: (usage.ru_maxrss.max(0) as u64) * 1024,
        })
    }
}

/// The CPU time (user + system) of the worker process itself so far.
pub fn own_cpu_seconds() -> f64 {
    // SAFETY: valid out-pointer.
    unsafe {
        let mut usage: libc::rusage = std::mem::zeroed();
        libc::getrusage(libc::RUSAGE_SELF, &mut usage);
        let seconds = |t: libc::timeval| t.tv_sec as f64 + t.tv_usec as f64 / 1e6;
        seconds(usage.ru_utime) + seconds(usage.ru_stime)
    }
}

/// The host name.
pub fn hostname() -> String {
    let mut buffer = [0u8; 256];
    // SAFETY: buffer of the given length.
    let ret = unsafe { libc::gethostname(buffer.as_mut_ptr().cast(), buffer.len()) };
    if ret != 0 {
        return "unknown".into();
    }
    CStr::from_bytes_until_nul(&buffer)
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|_| "unknown".into())
}

/// Clock ticks per second (for `/proc/<pid>/stat` times).
pub fn clock_ticks() -> f64 {
    // SAFETY: plain call.
    let ticks = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
    if ticks > 0 {
        ticks as f64
    } else {
        100.0
    }
}
