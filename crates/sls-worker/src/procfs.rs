//! Reading `/proc`: process stats, memory and the `SLS_TASK_ID` tag.

use std::fs;

/// The fields of `/proc/<pid>/stat` the worker uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stat {
    pub pid: i32,
    pub state: u8,
    pub ppid: i32,
    /// Field 22, in clock ticks since boot: with the pid, it identifies a
    /// process across pid reuse.
    pub starttime: u64,
    /// utime + stime + cutime + cstime, in clock ticks.
    pub cpu_ticks: u64,
}

/// Parses a `/proc/<pid>/stat` line.
pub fn parse_stat(pid: i32, text: &str) -> Option<Stat> {
    // The command name (field 2) is in parentheses and may contain anything,
    // so split after the last ')'.
    let rest = &text[text.rfind(')')? + 1..];
    let fields: Vec<&str> = rest.split_ascii_whitespace().collect();
    // fields[0] is field 3 (state).
    let field = |n: usize| fields.get(n - 3).copied();
    let number = |n: usize| field(n).and_then(|f| f.parse::<u64>().ok());
    Some(Stat {
        pid,
        state: field(3)?.bytes().next()?,
        ppid: field(4)?.parse().ok()?,
        starttime: number(22)?,
        cpu_ticks: number(14)? + number(15)? + number(16)? + number(17)?,
    })
}

pub fn read_stat(pid: i32) -> Option<Stat> {
    let text = fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    parse_stat(pid, &text)
}

/// All process ids in `/proc`.
pub fn list_pids() -> Vec<i32> {
    let Ok(entries) = fs::read_dir("/proc") else {
        return Vec::new();
    };
    entries
        .filter_map(|e| e.ok())
        .filter_map(|e| e.file_name().to_str()?.parse::<i32>().ok())
        .collect()
}

/// `RssAnon + RssShmem + VmSwap` from a `/proc/<pid>/status` text, in bytes.
pub fn parse_mem(text: &str) -> u64 {
    let mut kib = 0;
    for line in text.lines() {
        for key in ["RssAnon:", "RssShmem:", "VmSwap:"] {
            if let Some(value) = line.strip_prefix(key) {
                kib += value
                    .split_ascii_whitespace()
                    .next()
                    .and_then(|v| v.parse::<u64>().ok())
                    .unwrap_or(0);
            }
        }
    }
    kib * 1024
}

/// The memory of a process (0 if it is gone or a zombie).
pub fn mem_bytes(pid: i32) -> u64 {
    fs::read_to_string(format!("/proc/{pid}/status"))
        .map(|t| parse_mem(&t))
        .unwrap_or(0)
}

/// The proportional memory of a process from a `/proc/<pid>/smaps_rollup`
/// text: `Pss_Anon + Pss_Shmem + SwapPss`, in bytes (copy-on-write pages
/// shared after fork() are split between the sharing processes). Kernels
/// before 5.8 lack `Pss_Anon`; then `Pss` (which includes file pages) is
/// used. `None` if the text has no PSS at all (a zombie, a kernel thread).
pub fn parse_pss(text: &str) -> Option<u64> {
    let field = |key: &str| {
        text.lines().find_map(|line| {
            line.strip_prefix(key)?
                .split_ascii_whitespace()
                .next()?
                .parse::<u64>()
                .ok()
        })
    };
    let swap = field("SwapPss:").unwrap_or(0);
    let kib = match field("Pss_Anon:") {
        Some(anon) => anon + field("Pss_Shmem:").unwrap_or(0) + swap,
        None => field("Pss:")? + swap,
    };
    Some(kib * 1024)
}

/// The result of reading a process's proportional memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pss {
    Bytes(u64),
    /// The process is gone (ENOENT, ESRCH) or has no PSS (a zombie): 0.
    Gone,
    /// Any other error (EACCES for a non-dumpable process, …): the caller
    /// uses the process's status memory instead (R2).
    Unreadable,
}

/// The proportional memory of a process ([`parse_pss`]). It takes the
/// target's mmap lock, so it may block: never call it on the main thread.
pub fn pss_bytes(pid: i32) -> Pss {
    match fs::read_to_string(format!("/proc/{pid}/smaps_rollup")) {
        Ok(text) => parse_pss(&text).map_or(Pss::Gone, Pss::Bytes),
        Err(e) if matches!(e.raw_os_error(), Some(libc::ENOENT | libc::ESRCH)) => Pss::Gone,
        Err(_) => Pss::Unreadable,
    }
}

/// The direct children of a process, from `/proc/<pid>/task/*/children`
/// (zombies included). `None` if the files are not available.
pub fn children(pid: i32) -> Option<Vec<i32>> {
    // The main thread's file must be readable (else: no support); other
    // threads may exit meanwhile.
    let main = fs::read_to_string(format!("/proc/{pid}/task/{pid}/children")).ok()?;
    let mut result: Vec<i32> = main
        .split_ascii_whitespace()
        .filter_map(|p| p.parse().ok())
        .collect();
    for entry in fs::read_dir(format!("/proc/{pid}/task")).ok()?.flatten() {
        if entry.file_name().to_str() == Some(&pid.to_string()) {
            continue;
        }
        if let Ok(text) = fs::read_to_string(entry.path().join("children")) {
            result.extend(
                text.split_ascii_whitespace()
                    .filter_map(|p| p.parse::<i32>().ok()),
            );
        }
    }
    Some(result)
}

/// The `cgroup.procs` file of the worker's own (leaf) cgroup v2.
pub fn own_cgroup_procs_path() -> Option<String> {
    let text = fs::read_to_string("/proc/self/cgroup").ok()?;
    let path = text.lines().find_map(|line| line.strip_prefix("0::"))?;
    Some(format!(
        "/sys/fs/cgroup{}/cgroup.procs",
        path.trim_end_matches('/')
    ))
}

/// The stats of every process that may be in the worker's subtree, from
/// the cheapest source that works (K9):
/// 1. the leaf cgroup's `cgroup.procs` (the Slurm job step's processes;
///    the worker must be listed in it);
/// 2. a walk of `/proc/<pid>/task/*/children` from the worker;
/// 3. all of `/proc`.
///
/// The caller still selects the subtree by parent pid. Zombies are not in
/// `cgroup.procs` (Q6), so they may or may not be returned; callers must
/// not rely on seeing them (reaping uses [`children`] and `waitid`).
pub fn enumerate(me: i32, cgroup_procs: Option<&str>) -> Vec<Stat> {
    if let Some(path) = cgroup_procs {
        if let Ok(text) = fs::read_to_string(path) {
            let pids: Vec<i32> = text
                .split_ascii_whitespace()
                .filter_map(|p| p.parse().ok())
                .collect();
            if pids.contains(&me) {
                return pids.into_iter().filter_map(read_stat).collect();
            }
        }
    }
    let mut stats = Vec::new();
    let mut stack = vec![me];
    let mut seen = std::collections::HashSet::new();
    let mut walk_ok = true;
    while let Some(pid) = stack.pop() {
        if !seen.insert(pid) {
            continue;
        }
        match children(pid) {
            Some(kids) => {
                for kid in kids {
                    if let Some(stat) = read_stat(kid) {
                        stats.push(stat);
                        stack.push(kid);
                    }
                }
            }
            // The process vanished meanwhile: fine; the worker itself
            // without the file: no `children` support.
            None if pid == me => {
                walk_ok = false;
                break;
            }
            None => {}
        }
    }
    if walk_ok {
        return stats;
    }
    list_pids().into_iter().filter_map(read_stat).collect()
}

/// The value of `name` in a `/proc/<pid>/environ` blob.
pub fn environ_value<'a>(blob: &'a [u8], name: &str) -> Option<&'a [u8]> {
    blob.split(|&b| b == 0).find_map(|entry| {
        let rest = entry.strip_prefix(name.as_bytes())?;
        rest.strip_prefix(b"=")
    })
}

/// The `SLS_TASK_ID` tag of a process, `None` if it has none or its
/// environment is unreadable. (`environ` shows the environment the process
/// was exec'ed with.)
pub fn task_tag(pid: i32) -> Option<String> {
    let blob = fs::read(format!("/proc/{pid}/environ")).ok()?;
    environ_value(&blob, crate::TASK_ID_ENV)
        .map(|value| String::from_utf8_lossy(value).into_owned())
}

/// The command line of a process, for log messages.
pub fn cmdline(pid: i32) -> String {
    let blob = fs::read(format!("/proc/{pid}/cmdline")).unwrap_or_default();
    let text: Vec<String> = blob
        .split(|&b| b == 0)
        .filter(|s| !s.is_empty())
        .map(|s| String::from_utf8_lossy(s).into_owned())
        .collect();
    let mut text = text.join(" ");
    if text.len() > 200 {
        let mut end = 200;
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        text.truncate(end);
        text.push('…');
    }
    text
}

/// The `oom_kill` counter of a cgroup `memory.events` text.
pub fn parse_oom_kill(text: &str) -> Option<u64> {
    text.lines().find_map(|line| {
        let mut parts = line.split_ascii_whitespace();
        (parts.next()? == "oom_kill")
            .then(|| parts.next()?.parse().ok())
            .flatten()
    })
}

/// The `memory.events` file of the worker's own (leaf) cgroup v2, from
/// `/proc/self/cgroup`.
pub fn own_memory_events_path() -> Option<String> {
    let text = fs::read_to_string("/proc/self/cgroup").ok()?;
    let path = text.lines().find_map(|line| line.strip_prefix("0::"))?;
    Some(format!(
        "/sys/fs/cgroup{}/memory.events",
        path.trim_end_matches('/')
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stat_with_odd_command_names() {
        let text =
            "1234 (a) b (c)) S 1 1234 1234 0 -1 4194560 100 0 0 0 7 3 2 1 20 0 1 0 98765 1000 100";
        let stat = parse_stat(1234, text).unwrap();
        assert_eq!(stat.state, b'S');
        assert_eq!(stat.ppid, 1);
        assert_eq!(stat.cpu_ticks, 7 + 3 + 2 + 1);
        assert_eq!(stat.starttime, 98765);
        assert!(parse_stat(1, "1 (x").is_none());
    }

    #[test]
    fn own_stat_is_readable() {
        let stat = read_stat(std::process::id() as i32).unwrap();
        assert_eq!(stat.pid, std::process::id() as i32);
        assert!(stat.starttime > 0);
    }

    #[test]
    fn mem_is_anon_plus_shmem_plus_swap() {
        let text = "Name:\tx\nVmRSS:\t 999 kB\nRssAnon:\t 100 kB\nRssFile:\t 500 kB\nRssShmem:\t 20 kB\nVmSwap:\t 3 kB\n";
        assert_eq!(parse_mem(text), 123 * 1024);
        assert_eq!(parse_mem("State:\tZ (zombie)\n"), 0);
    }

    #[test]
    fn pss_is_proportional_anon_shmem_and_swap() {
        let text = "Rss:\t 1000 kB\nPss:\t 600 kB\nPss_Anon:\t 300 kB\nPss_File:\t 280 kB\n\
                    Pss_Shmem:\t 20 kB\nSwap:\t 50 kB\nSwapPss:\t 25 kB\n";
        assert_eq!(parse_pss(text), Some(345 * 1024));
        // Old kernels: Pss (with file pages) instead of Pss_Anon.
        assert_eq!(
            parse_pss("Pss:\t 600 kB\nSwapPss:\t 4 kB\n"),
            Some(604 * 1024)
        );
        assert_eq!(parse_pss(""), None);
        assert!(matches!(pss_bytes(std::process::id() as i32), Pss::Bytes(b) if b > 0));
        assert_eq!(pss_bytes(i32::MAX), Pss::Gone);
    }

    #[test]
    fn enumeration_finds_own_children() {
        let mut child = std::process::Command::new("sleep")
            .arg("5")
            .spawn()
            .unwrap();
        let me = std::process::id() as i32;
        let kid = child.id() as i32;
        assert!(children(me).unwrap().contains(&kid));
        for source in [own_cgroup_procs_path(), None] {
            let stats = enumerate(me, source.as_deref());
            assert!(
                stats.iter().any(|s| s.pid == kid && s.ppid == me),
                "{source:?}"
            );
        }
        child.kill().unwrap();
        child.wait().unwrap();
    }

    #[test]
    fn environ_lookup() {
        let blob = b"A=1\0SLS_TASK_ID=12-1\0SLS_TASK_IDX=no\0";
        assert_eq!(environ_value(blob, "SLS_TASK_ID"), Some(&b"12-1"[..]));
        assert_eq!(environ_value(blob, "SLS_TASK"), None);
        assert_eq!(environ_value(b"", "A"), None);
    }

    #[test]
    fn oom_kill_counter() {
        let text = "low 0\nhigh 0\nmax 4\noom 2\noom_kill 1\noom_group_kill 0\n";
        assert_eq!(parse_oom_kill(text), Some(1));
        assert_eq!(parse_oom_kill("oom 3\n"), None);
    }
}
