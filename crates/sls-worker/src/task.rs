//! Preparing and spawning one task (plan §3.3 steps 2–3, §3.2).

use std::ffi::OsString;
use std::fs;
use std::io;
use std::os::fd::OwnedFd;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use sls_schema::batch::Task;

/// The variables the worker points at the task's temporary directory.
pub const TMP_VARS: [&str; 4] = ["TMPDIR", "TMP", "TEMP", "TEMPDIR"];

fn resolve(workdir: &str, path: &str) -> PathBuf {
    Path::new(workdir).join(path)
}

fn remove(path: &Path, is_directory: bool) -> io::Result<()> {
    let metadata = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    };
    if metadata.is_dir() {
        if is_directory {
            fs::remove_dir_all(path)
        } else {
            // Only an empty directory where a file output is expected.
            fs::remove_dir(path)
        }
    } else {
        fs::remove_file(path)
    }
}

/// Step 2: deletes the old outputs (`rm -rf` for `directory()` outputs) and
/// logs, and with `worker_creates_dirs` creates their parent directories.
/// Relative paths are relative to the task's `workdir`.
pub fn prepare(task: &Task, worker_creates_dirs: bool) -> Result<(), String> {
    let mut parents = Vec::new();
    let paths = task
        .outputs
        .iter()
        .map(|o| (o.path.as_str(), o.is_directory))
        .chain(task.logs.iter().map(|l| (l.as_str(), false)));
    for (path, is_directory) in paths {
        let full = resolve(&task.workdir, path);
        remove(&full, is_directory)
            .map_err(|e| format!("cannot remove {}: {e}", full.display()))?;
        if let Some(parent) = full.parent() {
            parents.push(parent.to_owned());
        }
    }
    if worker_creates_dirs {
        for parent in parents {
            fs::create_dir_all(&parent)
                .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
        }
    }
    Ok(())
}

/// The environment changes of a task, applied to the worker's own
/// environment: `env_unset`, then `env_set`, then `env_prepend` (prefixing
/// the inherited value with `:`), then `TMPDIR/TMP/TEMP/TEMPDIR` and the
/// `SLS_TASK_ID` tag, which the worker always sets itself.
pub fn environment(
    task: &Task,
    tmpdir: &Path,
    inherited: impl Fn(&str) -> Option<OsString>,
) -> (Vec<String>, Vec<(String, OsString)>) {
    let unset = task.env_unset.clone();
    let mut set: Vec<(String, OsString)> = task
        .env_set
        .iter()
        .map(|(k, v)| (k.clone(), OsString::from(v)))
        .collect();
    for (name, prefix) in task.env_prepend.iter().flatten() {
        let mut value = OsString::from(prefix);
        if let Some(old) = inherited(name).filter(|old| !old.is_empty()) {
            value.push(":");
            value.push(old);
        }
        set.push((name.clone(), value));
    }
    for name in TMP_VARS {
        set.push((name.to_owned(), tmpdir.as_os_str().to_owned()));
    }
    set.push((crate::TASK_ID_ENV.to_owned(), task.task_id.as_str().into()));
    (unset, set)
}

/// A spawned task.
pub struct Spawned {
    pub pid: i32,
    pub stdout: OwnedFd,
    pub stderr: OwnedFd,
}

/// Step 3: spawns the task in its own process group, with stdin
/// `/dev/null`, stdout/stderr on blocking pipes, `oom_score_adj` raised to
/// `oom_score_adj` and the task's environment.
pub fn spawn(
    task: &Task,
    tmpdir: &Path,
    oom_score_adj: i32,
    nofile: Option<libc::rlimit>,
) -> io::Result<Spawned> {
    let mut command = Command::new(&task.executable);
    command.arg0(&task.argv0);
    match (&task.args, &task.script_file) {
        (Some(args), _) => {
            command.args(args);
        }
        (None, Some(script)) => {
            command.arg(script);
        }
        (None, None) => {}
    }
    command.current_dir(&task.workdir);
    let (unset, set) = environment(task, tmpdir, |name| std::env::var_os(name));
    for name in unset {
        command.env_remove(name);
    }
    command.envs(set);
    command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .process_group(0);
    let adj = format!("{oom_score_adj}\n").into_bytes();
    let empty = crate::sys::sigset(&[]);
    // SAFETY: only async-signal-safe calls (sigprocmask, open, write, close)
    // between fork and exec; the buffers were allocated before the fork.
    unsafe {
        command.pre_exec(move || {
            // The worker blocks the signals it reads through its signalfd;
            // `std::process` does not reset the mask, so the task would
            // inherit them blocked (and ignore SIGTERM).
            libc::sigprocmask(libc::SIG_SETMASK, &empty, std::ptr::null_mut());
            // The worker raised its own open-files limit; the task gets the
            // original one back.
            if let Some(limit) = &nofile {
                libc::setrlimit(libc::RLIMIT_NOFILE, limit);
            }
            let fd = libc::open(
                c"/proc/self/oom_score_adj".as_ptr(),
                libc::O_WRONLY | libc::O_CLOEXEC,
            );
            if fd >= 0 {
                libc::write(fd, adj.as_ptr().cast(), adj.len());
                libc::close(fd);
            }
            Ok(())
        });
    }
    let mut child = command.spawn()?;
    let stdout = child.stdout.take().expect("piped stdout").into();
    let stderr = child.stderr.take().expect("piped stderr").into();
    // The worker reaps its children itself (wait4, for the rusage); `Child`
    // is dropped without waiting.
    Ok(Spawned {
        pid: child.id() as i32,
        stdout,
        stderr,
    })
}

/// Whether a spawn error is the task's own fault (missing or not
/// executable program: ENOENT, EACCES, ENOEXEC, ENOTDIR), so the task is an
/// `error`. Anything else (EAGAIN, EMFILE, ENOMEM, …) is a problem of the
/// worker or node and the task is `interrupted`, to be run again.
pub fn spawn_error_is_permanent(error: &io::Error) -> bool {
    matches!(
        error.raw_os_error(),
        Some(libc::ENOENT | libc::EACCES | libc::ENOEXEC | libc::ENOTDIR)
    )
}

/// The worker's own `oom_score_adj` + 500, at most 1000 (plan §3.3 step 3).
pub fn task_oom_score_adj() -> i32 {
    let own = fs::read_to_string("/proc/self/oom_score_adj")
        .ok()
        .and_then(|t| t.trim().parse::<i32>().ok())
        .unwrap_or(0);
    (own + 500).min(1000)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sls_schema::batch::{Output, TaskKind};
    use std::collections::BTreeMap;

    fn task(workdir: &Path) -> Task {
        Task {
            task_id: "3-1".parse().unwrap(),
            rule: "r".into(),
            kind: TaskKind::Shell,
            workdir: workdir.to_str().unwrap().into(),
            executable: "/bin/sh".into(),
            argv0: "/bin/sh".into(),
            args: Some(vec!["-c".into(), "true".into()]),
            script_file: None,
            env_set: BTreeMap::from([("A".into(), "1".into()), ("TMPDIR".into(), "/x".into())]),
            env_unset: vec!["B".into()],
            env_prepend: Some(BTreeMap::from([
                ("PATH".into(), "/env/bin".into()),
                ("EMPTY".into(), "/e".into()),
                ("UNSET".into(), "/u".into()),
            ])),
            outputs: vec![
                Output {
                    path: "out/file".into(),
                    is_directory: false,
                },
                Output {
                    path: "out/dir".into(),
                    is_directory: true,
                },
            ],
            logs: vec!["logs/sub/log".into()],
            threads: 1,
            mem_limit_bytes: 1,
            admission_mem_bytes: 1,
            time_limit_s: 1.0,
            planned_time_s: 1.0,
            order: 0,
        }
    }

    #[test]
    fn environment_prepends_and_tags() {
        let t = task(Path::new("/w"));
        let (unset, set) = environment(&t, Path::new("/wd/tmp"), |name| match name {
            "PATH" => Some("/usr/bin:/bin".into()),
            "EMPTY" => Some("".into()),
            _ => None,
        });
        assert_eq!(unset, ["B"]);
        let get = |name: &str| {
            set.iter()
                .rev()
                .find(|(k, _)| k == name)
                .map(|(_, v)| v.to_str().unwrap().to_owned())
        };
        assert_eq!(get("A").as_deref(), Some("1"));
        assert_eq!(get("PATH").as_deref(), Some("/env/bin:/usr/bin:/bin"));
        assert_eq!(get("EMPTY").as_deref(), Some("/e"));
        assert_eq!(get("UNSET").as_deref(), Some("/u"));
        // The worker's tmp dir wins over env_set (applied last).
        for name in TMP_VARS {
            assert_eq!(get(name).as_deref(), Some("/wd/tmp"));
        }
        assert_eq!(get("SLS_TASK_ID").as_deref(), Some("3-1"));
    }

    #[test]
    fn prepare_removes_and_creates() {
        let dir = tempfile::tempdir().unwrap();
        let t = task(dir.path());
        fs::create_dir_all(dir.path().join("out/dir/deep")).unwrap();
        fs::write(dir.path().join("out/dir/deep/x"), "x").unwrap();
        fs::write(dir.path().join("out/file"), "x").unwrap();
        prepare(&t, false).unwrap();
        assert!(!dir.path().join("out/file").exists());
        assert!(!dir.path().join("out/dir").exists());
        assert!(!dir.path().join("logs/sub").exists());
        prepare(&t, true).unwrap();
        assert!(dir.path().join("logs/sub").is_dir());
        assert!(dir.path().join("out").is_dir());
        // A non-empty directory where a file output is expected is an error.
        fs::create_dir_all(dir.path().join("out/file/x")).unwrap();
        assert!(prepare(&t, false).is_err());
    }
}
