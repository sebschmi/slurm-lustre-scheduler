//! The worker's side of `manifest.jsonl` (plan §3.3 step 8, W7): created
//! with its header line and fsynced before the first task is spawned, one
//! `write()` per line, fsync every `fsync_interval_s` (on a separate thread,
//! so a slow file system never delays the watchdog) and at the end.

use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use sls_schema::jsonl::{append_line, to_line};
use sls_schema::manifest::{ManifestHeader, ManifestLine};

pub struct Manifest {
    file: File,
    dirty: Arc<AtomicBool>,
    stop: Arc<(Mutex<bool>, Condvar)>,
    /// A previous line may be incomplete: start the next write with `\n`,
    /// so a torn fragment never swallows it.
    torn: std::cell::Cell<bool>,
}

impl Manifest {
    /// Creates the manifest (it must not exist yet), writes the header and
    /// fsyncs it and its directory.
    pub fn create(
        path: &Path,
        header: &ManifestHeader,
        fsync_interval: Duration,
    ) -> io::Result<Manifest> {
        let file = OpenOptions::new()
            .read(true)
            .append(true)
            .create_new(true)
            .mode(0o644)
            .open(path)?;
        append_line(&file, header)?;
        file.sync_all()?;
        if let Some(dir) = path.parent() {
            File::open(dir)?.sync_all()?;
        }
        let dirty = Arc::new(AtomicBool::new(false));
        let stop = Arc::new((Mutex::new(false), Condvar::new()));
        {
            let (file, dirty, stop) = (file.try_clone()?, dirty.clone(), stop.clone());
            std::thread::Builder::new()
                .name("sls-fsync".into())
                .spawn(move || {
                    let (lock, condvar) = &*stop;
                    let mut stopped = lock.lock().unwrap();
                    loop {
                        stopped = condvar.wait_timeout(stopped, fsync_interval).unwrap().0;
                        if *stopped {
                            return;
                        }
                        if dirty.swap(false, Ordering::SeqCst) {
                            if let Err(e) = file.sync_data() {
                                crate::log(&format!("manifest fsync failed: {e}"));
                            }
                        }
                    }
                })?;
        }
        Ok(Manifest {
            file,
            dirty,
            stop,
            torn: std::cell::Cell::new(false),
        })
    }

    /// Appends one line with a single `write()`. The worker created the
    /// file and is its only writer, so it needs no `fstat` per line as
    /// `append_line` does: it remembers itself whether a write was short
    /// (K4). The remainder of a short write is retried; if that fails too,
    /// the next line starts with `\n`.
    pub fn write(&self, line: &ManifestLine) {
        let mut bytes = match to_line(line) {
            Ok(bytes) => bytes,
            Err(e) => {
                crate::log(&format!("manifest: invalid line {line:?}: {e}"));
                return;
            }
        };
        if self.torn.get() {
            bytes.insert(0, b'\n');
        }
        self.dirty.store(true, Ordering::SeqCst);
        let mut rest = &bytes[..];
        while !rest.is_empty() {
            match (&self.file).write(rest) {
                Ok(0) => break,
                Ok(n) => rest = &rest[n..],
                Err(e) if e.kind() == io::ErrorKind::Interrupted => {}
                Err(e) => {
                    crate::log(&format!("manifest write failed: {e}"));
                    break;
                }
            }
            if !rest.is_empty() {
                crate::log(&format!("manifest: short write, {} bytes left", rest.len()));
            }
        }
        self.torn.set(!rest.is_empty());
    }

    /// fsyncs now.
    pub fn sync(&self) {
        self.dirty.store(false, Ordering::SeqCst);
        if let Err(e) = self.file.sync_data() {
            crate::log(&format!("manifest fsync failed: {e}"));
        }
    }
}

impl Drop for Manifest {
    fn drop(&mut self) {
        let (lock, condvar) = &*self.stop;
        *lock.lock().unwrap() = true;
        condvar.notify_all();
    }
}
