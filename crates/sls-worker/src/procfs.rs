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
