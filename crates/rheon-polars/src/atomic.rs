//! Replace a file, or leave it exactly as it was.
//!
//! `fs::write` truncates the destination and then writes into it, so an
//! interrupted write -- a kill, a full disk, a quota -- leaves a truncated
//! file *and* destroys what was there. For a state file in a `--load-state` loop
//! that is the difference between "this save failed, keep going" and "start
//! the stream over": measured, with the write cut a third of the way through,
//! the file is unloadable ("failed to fill whole buffer") and the previous
//! state is gone.
//!
//! So write a temporary sibling, then rename it over the destination. Rust's
//! `fs::rename` "renames a file or directory to a new name, replacing the
//! original file if `to` already exists" on both target platforms (`rename`
//! on Unix, `MoveFileExW` on Windows), and a rename either happens or does
//! not, so a reader sees the old file or the new one and never a half of
//! either.
//!
//! Three limits, said here rather than found (review 2026-09-12, S12). On
//! Windows the rename fails while another process holds the destination
//! open without `FILE_SHARE_DELETE` -- a Python `open(path, "rb")`, a
//! viewer, an indexer -- and the save reports that error once the rename
//! has been tried for about a second (`rename_over`); Rust's own `File`
//! shares delete, so two writers in this library never meet it. The rename
//! is not flushed to its directory, so on POSIX a power loss just after it
//! can leave the old file: "old or new" holds, and "new" is durable once the
//! directory is, which `AtomicFile::commit_durable` waits for (a pipeline
//! checkpoint's save, and the CLI runner's output and state saves). And a
//! process killed between creating the temporary and renaming it leaves
//! `.name.tmpPID-TOKEN-seq` beside the destination: the first save of a
//! destination in that directory by a later process removes any stale
//! `.name.tmp*` of that destination and any stale tokened temporary
//! `.<any>.tmp<pid>-<16hex>-<seq>` in the same directory once unmodified for a
//! week (`AtomicFile::create`), so dated state files also sweep older dead
//! temporaries. A pid alone does not name one process across PID namespaces
//! (two containers on one volume, both pid 1), so each process's names carry
//! a random token too, and no process removes or reuses a name another may
//! be writing (review 2026-12-05, IMP-21 (3)).
//!
//! What a rename does not carry over is said too. The new file is the
//! temporary, so it has the owner and group a new file gets, not the old
//! file's. Its mode is the old file's, copied onto the temporary before
//! the rename on Unix (a no-op elsewhere): created with the process's
//! default, a state file made private came back world-readable, 600
//! becoming 644 under a umask of 022 (review round 4, PA4). A destination
//! that is not there yet takes the default, as `fs::write` gives a new file.

use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};

/// Numbers the temporaries this process creates, so that two writers of one
/// destination in one process never share one. The pid alone was the name
/// once, and two threads saving the same state file at the same moment --
/// which a plan used twice in one query does, `lf.rheon.fit_predict(..,
/// save_state=)` under a self-join or `collect_all` -- both created and
/// wrote the same temporary, and the rename published whichever mixture
/// resulted.
static NEXT_TEMP: AtomicU64 = AtomicU64::new(0);

/// This process's token, in every temporary's name beside the pid: a pid
/// names one live process only inside its PID namespace, and two containers
/// writing one volume may both be pid 1. Drawn once from std's `RandomState`,
/// whose keys come from the operating system's randomness, with the pid and
/// the time mixed in.
fn token() -> u64 {
    static TOKEN: OnceLock<u64> = OnceLock::new();
    *TOKEN.get_or_init(|| {
        use std::hash::{BuildHasher, Hasher};
        let mut h = std::collections::hash_map::RandomState::new().build_hasher();
        h.write_u32(std::process::id());
        if let Ok(t) = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
            h.write_u128(t.as_nanos());
        }
        h.finish()
    })
}

/// The temporary for `dest`: a sibling, so the rename stays on one
/// filesystem (`fs::rename` does not cross mount points), named by pid,
/// this process's [`token`] and a sequence number, so no two writers --
/// processes in any namespace, or threads -- share one.
fn temp_name(dest: &Path, seq: u64) -> io::Result<PathBuf> {
    // The path is not in the message: every caller names it itself, and
    // one that did too read it twice.
    let not_a_file = || io::Error::new(io::ErrorKind::InvalidInput, "not a file path");
    // `out/` names a folder, though `file_name` reads `out` from it: the
    // temporary was written beside it and the rename over it failed at the
    // end, after a run's every row (review 2026-11-23, CLI-5).
    if names_a_folder(dest) {
        return Err(not_a_file());
    }
    let name = dest.file_name().ok_or_else(not_a_file)?;
    Ok(dest.with_file_name(format!(
        ".{}.tmp{}-{:016x}-{seq}",
        name.to_string_lossy(),
        std::process::id(),
        token()
    )))
}

/// Whether `name` has the shape [`temp_name`] writes for some destination:
/// `.<dest>.tmp<pid>-<16 lowercase hex digits>-<seq>`, with non-empty `<dest>`,
/// ASCII-digit `<pid>` and `<seq>`, and the 16-hex-digit process token.
fn is_tokened_temp(name: &str) -> bool {
    let Some(rest) = name.strip_prefix('.') else {
        return false;
    };
    let Some((dest, suffix)) = rest.rsplit_once(".tmp") else {
        return false;
    };
    if dest.is_empty() {
        return false;
    }
    let mut parts = suffix.split('-');
    let (Some(pid), Some(tok), Some(seq), None) =
        (parts.next(), parts.next(), parts.next(), parts.next())
    else {
        return false;
    };
    !pid.is_empty()
        && pid.bytes().all(|b| b.is_ascii_digit())
        && tok.len() == 16
        && tok.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
        && !seq.is_empty()
        && seq.bytes().all(|b| b.is_ascii_digit())
}

/// Open a stale-temp candidate read-only and verify on Unix that the opened
/// inode still matches `meta` (so a symlink swap between `symlink_metadata`
/// and `open` cannot be followed).
#[cfg(unix)]
fn open_for_stale_probe(path: &Path, meta: &fs::Metadata) -> io::Result<File> {
    use std::os::unix::fs::MetadataExt;
    let file = fs::OpenOptions::new().read(true).open(path)?;
    let opened = file.metadata()?;
    if opened.dev() != meta.dev() || opened.ino() != meta.ino() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            "temporary replaced before lock probe",
        ));
    }
    Ok(file)
}

#[cfg(not(unix))]
fn open_for_stale_probe(path: &Path, _meta: &fs::Metadata) -> io::Result<File> {
    fs::OpenOptions::new().read(true).open(path)
}

/// Directories already swept for stale temporaries by this process. Keyed by
/// parent directory rather than destination filename so long-lived daemons
/// writing uniquely named or dated state files keep bounded memory.
static CLEARED: Mutex<Option<std::collections::HashSet<PathBuf>>> = Mutex::new(None);

/// Remove the temporaries in `dest`'s directory that a killed writer left:
/// each `.name.tmp*` sibling of `dest` and each tokened temporary
/// `.<other>.tmp<pid>-<token>-<seq>` (including from earlier dated files in the
/// same directory) unmodified for [`STALE_AFTER`], provided no live writer
/// holds an advisory lock on the file (`File::try_lock`).
/// Once per parent directory per process, so a process saving often (including
/// under uniquely named state files) reads its folder once and keeps bounded
/// memory; errors are passed over, since litter left is no failure of the save.
fn clear_stale(dest: &Path) {
    let Some(name) = dest.file_name() else { return };
    let dir = dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    {
        let mut cleared = CLEARED
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !cleared
            .get_or_insert_with(Default::default)
            .insert(dir.to_path_buf())
        {
            return;
        }
    }
    let prefix = format!(".{}.tmp", name.to_string_lossy());
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let now = std::time::SystemTime::now();
    for entry in entries.flatten() {
        let entry_name = entry.file_name();
        let entry_name = entry_name.to_string_lossy();
        if !entry_name.starts_with(&prefix) && !is_tokened_temp(&entry_name) {
            continue;
        }
        let path = entry.path();
        let Ok(meta) = path.symlink_metadata() else {
            continue;
        };
        let old = meta
            .modified()
            .ok()
            .and_then(|m| now.duration_since(m).ok())
            .is_some_and(|age| age > STALE_AFTER);
        if !old || meta.is_dir() {
            continue;
        }
        if meta.file_type().is_symlink() {
            let _ = fs::remove_file(&path);
            continue;
        }
        let Ok(probe) = open_for_stale_probe(&path, &meta) else {
            continue;
        };
        match probe.try_lock() {
            Ok(()) => {
                // On Windows, close the probe handle before unlinking so the
                // delete completes immediately; on Unix, unlink while holding
                // the lock so no concurrent opener can race with us.
                #[cfg(not(unix))]
                drop(probe);
                let _ = fs::remove_file(&path);
                #[cfg(unix)]
                drop(probe);
            }
            Err(fs::TryLockError::WouldBlock) => {
                // Held open and locked by a live writer: leave untouched.
            }
            Err(fs::TryLockError::Error(e)) if e.kind() == io::ErrorKind::Unsupported => {
                drop(probe);
                let _ = fs::remove_file(&path);
            }
            Err(_) => {}
        }
    }
}

/// Whether `path` ends in a separator, which names a folder whether or not
/// one is there.
pub(crate) fn names_a_folder(path: &Path) -> bool {
    path.as_os_str()
        .as_encoded_bytes()
        .last()
        .is_some_and(|&b| std::path::is_separator(char::from(b)))
}

/// How long a temporary beside a destination goes unmodified before
/// [`AtomicFile::create`] reads it as a killed writer's litter and removes
/// it: a week, far past any write in progress, which touches its file as it
/// goes.
const STALE_AFTER: std::time::Duration = std::time::Duration::from_secs(7 * 24 * 3600);

/// How many taken names [`AtomicFile::create`] passes over before it gives
/// up with the filesystem's `AlreadyExists`: more than any process leaves
/// by accident, so only a directory filled on purpose reaches it.
const TEMP_TRIES: u32 = 1024;

/// `tmp`, created new, with `dest`'s permission bits where it has some.
#[cfg(unix)]
fn create_new(tmp: &Path, dest: &Path) -> io::Result<File> {
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
    let mut options = fs::OpenOptions::new();
    options.write(true).create_new(true);
    if let Ok(m) = fs::metadata(dest) {
        options.mode((m.permissions().mode() & 0o777) | 0o200);
    }
    options.open(tmp)
}

#[cfg(not(unix))]
fn create_new(tmp: &Path, _dest: &Path) -> io::Result<File> {
    fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(tmp)
}

/// A file being written next to `dest`, renamed over it by [`Self::commit`].
///
/// Dropped without committing -- an error on the way, an early `?` -- the
/// temporary is removed and the destination is untouched.
pub(crate) struct AtomicFile {
    dest: PathBuf,
    tmp: PathBuf,
    /// A second handle on the temporary as created, so `commit` syncs and
    /// checks the file this writer made rather than whatever `tmp` names by
    /// then.
    handle: Option<File>,
    /// Cleared by `commit`, so `Drop` knows whether to clean up.
    pending: bool,
}

impl AtomicFile {
    /// Create the temporary and hand back the handle to write into. The
    /// caller owns the handle (a `ParquetWriter` consumes one), so `commit`
    /// takes the paths rather than the file.
    ///
    /// The temporary is created new (`O_EXCL`): a name already taken -- a
    /// file or a link planted there, or left by a process of the same pid
    /// -- is passed over for the next, so nothing is written through a link
    /// and renamed over the destination (review 2026-11-23, IO-2). On Unix
    /// it is created with the destination's permission bits (and the
    /// owner's write, to write it), so a private file's new bytes are never
    /// readable by others while they are written.
    pub(crate) fn create(dest: &Path) -> io::Result<(File, Self)> {
        let dest = resolve_symlink(dest);
        // A name is checked before anything is made: a folder path makes
        // no temporary and clears nothing.
        temp_name(&dest, 0)?;
        clear_stale(&dest);
        let mut tries = 0;
        loop {
            let tmp = temp_name(&dest, NEXT_TEMP.fetch_add(1, Ordering::Relaxed))?;
            // A name built from this process's pid, its token and a
            // sequence number it has not handed out yet belongs to no live
            // writer: only one planted there could hold it. It is removed --
            // which never follows a link -- and taken new (review 584,
            // P5-8); `O_EXCL` still keeps IO-2's guarantee. The token is
            // what makes that so: P5-8 read the pid alone as this process's,
            // which another PID namespace's process of the same pid is not
            // (review 2026-12-05, IMP-21 (3)).
            let made = match create_new(&tmp, &dest) {
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                    if fs::remove_file(&tmp).is_ok() {
                        create_new(&tmp, &dest)
                    } else {
                        Err(e)
                    }
                }
                made => made,
            };
            match made {
                Ok(file) => {
                    let handle = match file.try_clone() {
                        Ok(h) => h,
                        Err(e) => {
                            drop(file);
                            let _ = fs::remove_file(&tmp);
                            return Err(e);
                        }
                    };
                    // Hold an exclusive advisory lock while this temporary is
                    // live, so a concurrent stale-temp sweep never removes an
                    // open writer's file even if it goes idle past STALE_AFTER.
                    let _ = handle.try_lock();
                    return Ok((
                        file,
                        Self {
                            dest,
                            tmp,
                            handle: Some(handle),
                            pending: true,
                        },
                    ));
                }
                Err(e) if e.kind() == io::ErrorKind::AlreadyExists && tries < TEMP_TRIES => {
                    tries += 1;
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// Flush the temporary to disk and rename it over the destination.
    ///
    /// The caller's handle is gone by now -- a `ParquetWriter` consumes the
    /// one it is given -- so the sync goes through a second handle on the
    /// same file, taken when it was created. Reopened by path, it synced and
    /// published whatever the path named by then, which another writer may
    /// have replaced with its own part-written file (review 2026-12-05,
    /// IMP-21 (3)); a temporary that is no longer this writer's is refused,
    /// and left where it is. The sync is what costs, and without it the
    /// rename can reach the disk while the contents have not, so a power loss
    /// replaces a good state file with an empty one.
    ///
    /// It is not free. On Apple targets std's `sync_all` is
    /// `fcntl(F_FULLFSYNC)` -- and so is `sync_data`, so there is no cheaper
    /// honest option -- which flushes the drive's own cache: measured here,
    /// writing 396 KiB costs 0.10 ms, plain `fsync` 0.13 ms, `F_FULLFSYNC`
    /// 4.0 ms. A save is therefore ~4 ms rather than ~0.5 ms, and a caller
    /// saving after every small chunk should save less often instead. The
    /// alternative is a state file that is not there after the crash it
    /// exists for.
    pub(crate) fn commit(self) -> io::Result<()> {
        self.commit_with(false)
    }

    /// [`Self::commit`], the rename written through to the disk where the
    /// platform's rename can be asked to (`durable`, Windows).
    fn commit_with(mut self, durable: bool) -> io::Result<()> {
        let handle = self
            .handle
            .take()
            .ok_or_else(|| io::Error::other("internal: a temporary committed twice"))?;
        handle.sync_all()?;
        #[cfg(test)]
        record_commit(&self.dest, CommitEvent::SyncFile(self.dest.clone()));
        if !still_ours(&handle, &self.tmp)? {
            // Another's file: neither published nor removed.
            self.pending = false;
            return Err(io::Error::other(
                "the temporary file was replaced while it was written, by another process \
                 writing the same file; the destination is left as it was",
            ));
        }
        keep_mode(&self.dest, &handle)?;
        // Released and closed before the rename, so no handle or lock of this
        // process is open on the file Windows renames.
        let _ = handle.unlock();
        drop(handle);
        rename_over(&self.tmp, &self.dest, durable)?;
        #[cfg(test)]
        record_commit(
            &self.dest,
            CommitEvent::Rename {
                dest: self.dest.clone(),
                durable,
            },
        );
        self.pending = false;
        Ok(())
    }

    /// [`Self::commit`], and the rename made durable as well: on Unix the
    /// directory is synced after it, so a power loss just after the call
    /// returns cannot bring the old file back. A pipeline checkpoint needs
    /// this, since the caller commits its input's offsets once the call
    /// returns, and an old checkpoint under new offsets would skip the rows
    /// between. It costs a second sync: on macOS arm64 a directory's
    /// `sync_all` (`F_FULLFSYNC`) took 4.0 ms, as a small file's did (PLAN
    /// 542, the median of 21 after a small write). On Windows, where the
    /// standard library cannot sync a directory, the rename is asked to
    /// write through (`MoveFileExW` with `MOVEFILE_WRITE_THROUGH`, which
    /// Microsoft documents as not returning until the move is on the disk),
    /// falling back to the plain rename where that is refused.
    ///
    /// What can fail without touching the file fails before the rename: the
    /// directory is opened first, so one that cannot be opened (a folder of
    /// mode 0300) is refused with the old file in place (review 584, P5-2).
    /// Once the rename is done the save is done, and only its durability is
    /// open: a filesystem that cannot sync a directory (`EINVAL`,
    /// `ENOTSUP`) gives Windows' weaker guarantee and no error, and any
    /// other failure of the sync is an error whose message says the new
    /// file is in place and not known to be on the disk.
    pub(crate) fn commit_durable(self) -> io::Result<()> {
        #[cfg(test)]
        let dest = self.dest.clone();
        let dir = self
            .dest
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map_or_else(|| PathBuf::from("."), Path::to_path_buf);
        let handle = open_dir(&dir)?;
        #[cfg(test)]
        let has_dir_handle = handle.is_some();
        self.commit_with(true)?;
        match sync_dir(handle) {
            Ok(()) => {
                #[cfg(test)]
                if has_dir_handle {
                    record_commit(
                        &dest,
                        CommitEvent::SyncDir {
                            dir,
                            dest: dest.clone(),
                        },
                    );
                }
                Ok(())
            }
            Err(e) if cannot_sync_a_dir(&e) => Ok(()),
            Err(e) => Err(io::Error::new(
                e.kind(),
                format!(
                    "the new file is in place, but syncing its folder failed, so it is not \
                     known to survive a power loss: {e}"
                ),
            )),
        }
    }
}

/// A directory opened to be synced once a rename inside it is done: opened
/// first, so a directory that cannot be opened refuses the save before it
/// touches the file.
#[cfg(unix)]
fn open_dir(dir: &Path) -> io::Result<Option<File>> {
    File::open(dir).map(Some)
}

#[cfg(not(unix))]
fn open_dir(_dir: &Path) -> io::Result<Option<File>> {
    Ok(None)
}

/// Sync a directory opened by [`open_dir`], so a rename inside it is on the
/// disk.
fn sync_dir(dir: Option<File>) -> io::Result<()> {
    dir.map_or(Ok(()), |d| d.sync_all())
}

/// Whether a failed directory sync is the filesystem's own "cannot": a
/// system call's `EINVAL` or `ENOTSUP`, which some filesystems return for a
/// directory's `fsync`.
fn cannot_sync_a_dir(e: &io::Error) -> bool {
    // Only a Unix opens a directory to sync it, and its `fsync` reports the
    // system's code, so the code is read rather than the kind std maps it to.
    matches!(e.raw_os_error(), Some(code) if is_einval_or_enotsup(code))
}

#[cfg(unix)]
fn is_einval_or_enotsup(code: i32) -> bool {
    // EINVAL is 22 on every Unix; ENOTSUP is 45 on macOS and the BSDs, 95
    // on Linux (where it is EOPNOTSUPP).
    code == 22 || code == if cfg!(target_os = "linux") { 95 } else { 45 }
}

#[cfg(not(unix))]
fn is_einval_or_enotsup(_code: i32) -> bool {
    false
}

/// How many times a rename that Windows refused for a moment is tried, and
/// the pause before the first retry, doubled after each: about 0.8 s in
/// all.
#[cfg_attr(not(windows), allow(dead_code))]
const RENAME_TRIES: u32 = 7;
#[cfg_attr(not(windows), allow(dead_code))]
const RENAME_PAUSE: std::time::Duration = std::time::Duration::from_millis(12);

/// Rename `tmp` over `dest`, replacing it.
///
/// On Unix `rename` replaces the destination atomically, and its failures
/// are not passing, so it is tried once. On Windows std's `rename`
/// replaces it too (`MoveFileExW` with `MOVEFILE_REPLACE_EXISTING`, or a
/// POSIX-semantics rename where the filesystem has one), but fails with an
/// access-denied or sharing-violation error while another process holds
/// the destination open without sharing delete: a virus scanner or a
/// search indexer that opens each new file for a moment, as much as a
/// reader that keeps it. So there it is tried again, a few times over
/// about a second, before the error is returned. The temporary stays
/// whole meanwhile; the destination is never removed first, which would
/// leave no file at all if the process died between the two steps.
fn rename_over(tmp: &Path, dest: &Path, durable: bool) -> io::Result<()> {
    #[cfg(windows)]
    {
        if durable {
            match retry_while_held(|| rename_write_through(tmp, dest), std::thread::sleep) {
                Ok(()) => return Ok(()),
                // Held past the retries: the plain rename would be too.
                Err(e) if held_by_another(&e) => return Err(e),
                // Refused for another reason (a filesystem that does not
                // take the flag): the plain rename, its weaker guarantee.
                Err(_) => {}
            }
        }
        retry_while_held(|| fs::rename(tmp, dest), std::thread::sleep)
    }
    #[cfg(not(windows))]
    {
        let _ = durable;
        fs::rename(tmp, dest)
    }
}

/// `MoveFileExW(tmp, dest, MOVEFILE_REPLACE_EXISTING |
/// MOVEFILE_WRITE_THROUGH)`: the rename std makes, and one that does not
/// return until the move is on the disk, as Microsoft documents the flag.
/// Its check on Windows is a separate task; [`rename_over`] falls back to
/// std's rename where it is refused.
#[cfg(windows)]
fn rename_write_through(tmp: &Path, dest: &Path) -> io::Result<()> {
    use std::os::windows::ffi::OsStrExt;
    const MOVEFILE_REPLACE_EXISTING: u32 = 0x1;
    const MOVEFILE_WRITE_THROUGH: u32 = 0x8;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn MoveFileExW(existing: *const u16, new: *const u16, flags: u32) -> i32;
    }
    let wide = |p: &Path| -> Vec<u16> { p.as_os_str().encode_wide().chain(Some(0)).collect() };
    let (from, to) = (wide(tmp), wide(dest));
    // SAFETY: both are NUL-terminated wide strings that outlive the call,
    // which reads them and keeps no pointer.
    let ok = unsafe {
        MoveFileExW(
            from.as_ptr(),
            to.as_ptr(),
            MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
        )
    };
    if ok != 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// Whether a failed rename is Windows refusing it while another process
/// holds the destination: `ERROR_ACCESS_DENIED` (5) or
/// `ERROR_SHARING_VIOLATION` (32).
#[cfg_attr(not(windows), allow(dead_code))]
fn held_by_another(e: &io::Error) -> bool {
    matches!(e.raw_os_error(), Some(5 | 32))
}

/// `rename` tried until it succeeds, fails otherwise than
/// [`held_by_another`], or has been tried [`RENAME_TRIES`] times, with
/// `pause` between the tries. Generic in both, so the rule is tested on
/// every platform.
#[cfg_attr(not(windows), allow(dead_code))]
fn retry_while_held(
    mut rename: impl FnMut() -> io::Result<()>,
    mut pause: impl FnMut(std::time::Duration),
) -> io::Result<()> {
    let mut wait = RENAME_PAUSE;
    let mut tries = 1;
    loop {
        match rename() {
            Err(e) if held_by_another(&e) && tries < RENAME_TRIES => {
                pause(wait);
                wait *= 2;
                tries += 1;
            }
            other => return other,
        }
    }
}

/// Whether `path` still names the file `handle` was opened on: the same
/// device and inode, on Unix. Elsewhere std has no stable file identity to
/// compare (Windows' file index is unstable), so it is taken as the same:
/// there the token in the name is the guard.
#[cfg(unix)]
fn still_ours(handle: &File, path: &Path) -> io::Result<bool> {
    use std::os::unix::fs::MetadataExt;
    let (a, b) = (handle.metadata()?, fs::symlink_metadata(path));
    Ok(b.is_ok_and(|b| a.dev() == b.dev() && a.ino() == b.ino()))
}

#[cfg(not(unix))]
fn still_ours(_handle: &File, _path: &Path) -> io::Result<bool> {
    Ok(true)
}

impl Drop for AtomicFile {
    fn drop(&mut self) {
        if self.pending {
            let _ = fs::remove_file(&self.tmp);
        }
    }
}

/// Give the temporary the mode of the file it replaces, on Unix, so a save
/// does not change who may read the state (review round 4, PA4): renamed
/// over a file made private (`chmod 600`), the temporary published it with
/// the process's default mode, 644 under a umask of 022. Set through the
/// writer's own handle once the temporary is written and synced. A destination that is not there yet, or
/// cannot be read, keeps the default, as `fs::write` would give a new file.
/// Elsewhere a no-op: there is no Unix mode to copy.
#[cfg(unix)]
fn keep_mode(dest: &Path, tmp: &File) -> io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    match fs::metadata(dest) {
        Ok(m) => tmp.set_permissions(
            // The permission bits alone: setuid, setgid and sticky are not
            // a state file's to carry, and setting them can be refused
            // (review 2026-11-23, IO-2).
            fs::Permissions::from_mode(m.permissions().mode() & 0o777),
        ),
        Err(_) => Ok(()),
    }
}

#[cfg(not(unix))]
fn keep_mode(_dest: &Path, _tmp: &File) -> io::Result<()> {
    Ok(())
}

/// Write `bytes` to `path`, atomically.
pub(crate) fn write(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let (mut file, pending) = AtomicFile::create(path)?;
    file.write_all(bytes)?;
    drop(file); // Closed, so `commit` reopens exactly one handle to sync.
    pending.commit()
}

/// `fs::write` follows a symlink and writes its target; a rename would
/// replace the link itself. Resolve first, so switching to a rename changes
/// when the destination changes and nothing else. A dangling link has no
/// target to resolve to, and is replaced.
fn resolve_symlink(path: &Path) -> PathBuf {
    match fs::symlink_metadata(path) {
        Ok(m) if m.file_type().is_symlink() => {
            fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf())
        }
        _ => path.to_path_buf(),
    }
}

#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum CommitEvent {
    SyncFile(PathBuf),
    Rename { dest: PathBuf, durable: bool },
    SyncDir { dir: PathBuf, dest: PathBuf },
}

#[cfg(test)]
struct RecorderSlot {
    id: u64,
    root: PathBuf,
    canon: Option<PathBuf>,
    events: Vec<CommitEvent>,
}

#[cfg(test)]
static COMMIT_RECORDERS: Mutex<Vec<RecorderSlot>> = Mutex::new(Vec::new());
#[cfg(test)]
static NEXT_RECORDER_ID: AtomicU64 = AtomicU64::new(1);

#[cfg(test)]
fn record_commit(dest: &Path, event: CommitEvent) {
    let mut slots = COMMIT_RECORDERS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for slot in slots.iter_mut() {
        let matches = dest.starts_with(&slot.root)
            || slot.canon.as_ref().is_some_and(|c| dest.starts_with(c));
        if matches {
            slot.events.push(event.clone());
        }
    }
}

/// Test-only observer recording file syncs, renames, and directory syncs for
/// destinations under `root`, across threads.
#[cfg(test)]
pub(crate) struct CommitRecorder {
    id: u64,
}

#[cfg(test)]
impl CommitRecorder {
    pub(crate) fn under(root: &Path) -> Self {
        let id = NEXT_RECORDER_ID.fetch_add(1, Ordering::Relaxed);
        let canon = fs::canonicalize(root).ok();
        let mut slots = COMMIT_RECORDERS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        slots.push(RecorderSlot {
            id,
            root: root.to_path_buf(),
            canon,
            events: Vec::new(),
        });
        Self { id }
    }

    pub(crate) fn events(&self) -> Vec<CommitEvent> {
        let slots = COMMIT_RECORDERS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        slots
            .iter()
            .find(|s| s.id == self.id)
            .map_or_else(Vec::new, |s| s.events.clone())
    }
}

#[cfg(test)]
impl Drop for CommitRecorder {
    fn drop(&mut self) {
        let mut slots = COMMIT_RECORDERS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        slots.retain(|s| s.id != self.id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The retry Windows takes: a held destination is tried again, with
    /// the pause doubled, until the rename succeeds or the tries run out;
    /// any other error is returned at once.
    #[test]
    fn a_rename_refused_while_held_is_tried_again() {
        let held = || io::Error::from_raw_os_error(32);
        let mut pauses = Vec::new();
        let mut left = 3;
        let r = retry_while_held(
            || {
                if left > 0 {
                    left -= 1;
                    Err(held())
                } else {
                    Ok(())
                }
            },
            |d| pauses.push(d.as_millis()),
        );
        assert!(r.is_ok());
        assert_eq!(pauses, [12, 24, 48]);

        let mut tries = 0;
        let mut pauses = 0;
        let r = retry_while_held(
            || {
                tries += 1;
                Err(io::Error::from_raw_os_error(5))
            },
            |_| pauses += 1,
        );
        assert_eq!(r.unwrap_err().raw_os_error(), Some(5));
        assert_eq!((tries, pauses), (RENAME_TRIES, RENAME_TRIES - 1));

        let mut tries = 0;
        let r = retry_while_held(
            || {
                tries += 1;
                Err(io::Error::from(io::ErrorKind::NotFound))
            },
            |_| panic!("no pause for another error"),
        );
        assert_eq!(r.unwrap_err().kind(), io::ErrorKind::NotFound);
        assert_eq!(tries, 1);
    }

    /// A durable commit replaces the file as a plain one does, in a
    /// directory named or in the working one.
    #[test]
    fn a_durable_commit_replaces_the_file() {
        let dir = std::env::temp_dir().join(format!("rheon-atomic-durable-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("checkpoint");
        fs::write(&dest, b"old").unwrap();
        let (mut f, pending) = AtomicFile::create(&dest).unwrap();
        f.write_all(b"new").unwrap();
        drop(f);
        pending.commit_durable().unwrap();
        assert_eq!(fs::read(&dest).unwrap(), b"new");
        assert_eq!(fs::read_dir(&dir).unwrap().count(), 1);
        fs::remove_dir_all(&dir).unwrap();
    }

    /// Review 584, P5-8: a temporary left at this process's next name by a
    /// dead writer of the same pid -- a file, or a link planted there -- is
    /// removed and the name taken new, so the save succeeds, writes
    /// nothing through the link, and leaves no temporary.
    #[test]
    fn a_stale_temporary_at_the_next_name_is_taken_over() {
        let dir = std::env::temp_dir().join(format!("rheon-atomic-stale-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("state.msgpack");
        fs::write(&dest, b"old").unwrap();
        let elsewhere = dir.join("elsewhere");
        fs::write(&elsewhere, b"not to be written").unwrap();
        for planted_link in [false, true] {
            let next = NEXT_TEMP.load(Ordering::Relaxed);
            // The next few names: other tests take some in between.
            let names: Vec<PathBuf> = (next..next + 64)
                .map(|n| temp_name(&dest, n).unwrap())
                .collect();
            for n in &names {
                #[cfg(unix)]
                if planted_link {
                    std::os::unix::fs::symlink(&elsewhere, n).unwrap();
                    continue;
                }
                let _ = planted_link;
                fs::write(n, b"a dead writer's").unwrap();
            }
            write(&dest, b"new").unwrap();
            assert_eq!(fs::read(&dest).unwrap(), b"new");
            assert_eq!(fs::read(&elsewhere).unwrap(), b"not to be written");
            for n in &names {
                let _ = fs::remove_file(n);
            }
        }
        let left: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().starts_with('.'))
            .collect();
        assert!(left.is_empty(), "a temporary was left: {left:?}");
        fs::remove_dir_all(&dir).unwrap();
    }

    /// Review 584, P5-2: a folder that cannot be opened to be synced
    /// refuses a durable save before the rename, so the old file is left
    /// as it was and the error is the filesystem's.
    #[cfg(unix)]
    #[test]
    fn a_durable_save_whose_folder_cannot_be_synced_leaves_the_old_file() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("rheon-atomic-0300-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("checkpoint");
        fs::write(&dest, b"OLD").unwrap();
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o300)).unwrap();
        let (mut f, pending) = AtomicFile::create(&dest).unwrap();
        f.write_all(b"NEW").unwrap();
        drop(f);
        let got = pending.commit_durable();
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).unwrap();
        // Run as root, the folder opens: nothing to hold then.
        if let Err(e) = got {
            assert_eq!(e.kind(), io::ErrorKind::PermissionDenied, "{e}");
            assert_eq!(fs::read(&dest).unwrap(), b"OLD");
            assert_eq!(
                fs::read_dir(&dir).unwrap().count(),
                1,
                "a temporary was left"
            );
        }
        fs::remove_dir_all(&dir).unwrap();
    }

    /// Review 584, P5-2: a filesystem's "cannot sync a folder" is the
    /// weaker guarantee, not a failure; any other sync error is one.
    #[test]
    fn a_folder_that_cannot_be_synced_is_the_weaker_guarantee() {
        #[cfg(unix)]
        {
            let enotsup = if cfg!(target_os = "linux") { 95 } else { 45 };
            assert!(cannot_sync_a_dir(&io::Error::from_raw_os_error(22)));
            assert!(cannot_sync_a_dir(&io::Error::from_raw_os_error(enotsup)));
            // EACCES and EIO are failures of the sync, not the filesystem's "cannot".
            assert!(!cannot_sync_a_dir(&io::Error::from_raw_os_error(13)));
            assert!(!cannot_sync_a_dir(&io::Error::from_raw_os_error(5)));
        }
        // A kind with no system code is never the filesystem's "cannot".
        assert!(!cannot_sync_a_dir(&io::Error::other("x")));
    }

    #[test]
    fn a_failed_write_leaves_the_destination_alone() {
        let dir = std::env::temp_dir().join(format!("rheon-atomic-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("state.msgpack");
        fs::write(&dest, b"the good state").unwrap();

        // Make creating the temporary fail, by putting a folder where it
        // goes. That is the same shape as a full disk: the failure happens
        // on the temporary, before the destination is touched. A file there
        // is a dead writer's and is taken over (review 584, P5-8); a folder
        // cannot be removed as a file, so on Unix the name is passed over
        // for the next, up to `TEMP_TRIES` of them, and the name carries a
        // process-wide sequence number, so block that many and a few
        // hundred more: other tests in this binary take some in between.
        // Windows refuses to create a file where a folder stands with
        // ERROR_ACCESS_DENIED (`PermissionDenied`), which ends the search at
        // once; either way the save fails and the file is left as it was.
        let first = NEXT_TEMP.load(Ordering::Relaxed);
        let blockers: Vec<PathBuf> = (first..first + u64::from(TEMP_TRIES) + 512)
            .map(|n| temp_name(&dest, n).unwrap())
            .collect();
        for b in &blockers {
            fs::create_dir(b).unwrap();
        }

        let err = write(&dest, b"the new state").unwrap_err();
        #[cfg(unix)]
        assert_eq!(err.kind(), io::ErrorKind::AlreadyExists, "{err}");
        assert_eq!(fs::read(&dest).unwrap(), b"the good state", "{err}");

        for b in &blockers {
            fs::remove_dir(b).unwrap();
        }
        write(&dest, b"the new state").unwrap();
        assert_eq!(fs::read(&dest).unwrap(), b"the new state");
        assert_eq!(
            fs::read_dir(&dir).unwrap().count(),
            1,
            "the temporary was left behind"
        );
        fs::remove_dir_all(&dir).unwrap();
    }

    /// Two threads saving to one destination at the same moment: each
    /// write succeeds, the file is always exactly one of the two contents,
    /// and no temporary is left. With the pid-only name they shared a
    /// temporary, and the file could be a mixture.
    #[test]
    fn two_writers_of_one_destination_do_not_share_a_temporary() {
        let dir = std::env::temp_dir().join(format!("rheon-atomic-two-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("state.msgpack");
        let a = vec![b'a'; 200_000];
        let b = vec![b'b'; 200_000];

        let (a, b, dest) = (&a, &b, &dest);
        std::thread::scope(|s| {
            for bytes in [a, b] {
                s.spawn(move || {
                    for _ in 0..50 {
                        write(dest, bytes).unwrap();
                        let got = fs::read(dest).unwrap();
                        assert!(&got == a || &got == b, "a mixture of the two writes");
                    }
                });
            }
        });

        let got = fs::read(dest).unwrap();
        assert!(&got == a || &got == b);
        assert_eq!(
            fs::read_dir(&dir).unwrap().count(),
            1,
            "a temporary was left behind"
        );
        fs::remove_dir_all(&dir).unwrap();
    }

    /// A save keeps the mode of the file it replaces (review round 4, PA4).
    /// The temporary was created with the process's default mode and renamed
    /// over the destination, so a state file a user had made private came
    /// back world-readable: 600 became 644 under a umask of 022. A file that
    /// is not there yet takes the default, as `fs::write` gives it; and a
    /// read-only one stays read-only, which is why the mode goes on after
    /// the temporary is written and synced.
    #[cfg(unix)]
    #[test]
    fn a_save_keeps_the_destinations_mode() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("rheon-atomic-mode-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("state.msgpack");
        let mode = |p: &Path| {
            format!(
                "{:o}",
                fs::metadata(p).unwrap().permissions().mode() & 0o7777
            )
        };
        write(&dest, b"first").unwrap();
        let fresh = dir.join("plain.msgpack");
        fs::write(&fresh, b"first").unwrap();
        assert_eq!(mode(&dest), mode(&fresh), "a new file takes the default");
        for want in [0o600, 0o640, 0o604, 0o400] {
            fs::set_permissions(&dest, fs::Permissions::from_mode(want)).unwrap();
            write(&dest, format!("mode {want:o}").as_bytes()).unwrap();
            assert_eq!(mode(&dest), format!("{want:o}"), "the mode after the save");
            assert_eq!(
                fs::read(&dest).unwrap(),
                format!("mode {want:o}").as_bytes()
            );
        }
        fs::set_permissions(&dest, fs::Permissions::from_mode(0o600)).unwrap();
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_symlink_is_written_through_not_replaced() {
        let dir = std::env::temp_dir().join(format!("rheon-atomic-link-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let target = dir.join("real.msgpack");
        let link = dir.join("current.msgpack");
        fs::write(&target, b"old").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&target, &link).unwrap();
        #[cfg(not(unix))]
        // Windows needs a privilege for symlinks; without it there is nothing
        // to test, and the resolve path is the same code either way.
        if std::os::windows::fs::symlink_file(&target, &link).is_err() {
            fs::remove_dir_all(&dir).unwrap();
            return;
        }

        write(&link, b"new").unwrap();
        assert_eq!(fs::read(&target).unwrap(), b"new", "wrote past the link");
        assert!(
            fs::symlink_metadata(&link)
                .unwrap()
                .file_type()
                .is_symlink(),
            "the link was replaced by a regular file"
        );
        fs::remove_dir_all(&dir).unwrap();
    }

    /// Review 2026-11-23, IO-2 (1): the temporary is created new
    /// (`O_EXCL`), so a file or a link already at its name -- planted, or
    /// left by a process of the same pid -- is never written through: the
    /// name after it is taken. `File::create` followed a planted link,
    /// wrote into its target, and renamed the link over the destination.
    #[cfg(unix)]
    #[test]
    fn a_temporary_is_created_new_and_never_through_a_planted_link() {
        let dir = std::env::temp_dir().join(format!("rheon-atomic-excl-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("state.msgpack");
        let victim = dir.join("victim");
        fs::write(&victim, b"untouched").unwrap();
        let first = NEXT_TEMP.load(Ordering::Relaxed);
        for seq in first..first + 64 {
            std::os::unix::fs::symlink(&victim, temp_name(&dest, seq).unwrap()).unwrap();
        }
        write(&dest, b"new").unwrap();
        assert_eq!(fs::read(&victim).unwrap(), b"untouched");
        assert_eq!(fs::read(&dest).unwrap(), b"new");
        assert!(fs::symlink_metadata(&dest).unwrap().file_type().is_file());
        fs::remove_dir_all(&dir).unwrap();
    }

    /// Review 2026-11-23, IO-2 (2) and (3): the temporary is created with
    /// the destination's mode, so a private file's new bytes are never
    /// readable by others while they are written (it was the process's
    /// default, 644 under a umask of 022, until the commit); and the mode
    /// copied is the permission bits alone, not setuid, setgid or sticky.
    #[cfg(unix)]
    #[test]
    fn the_temporary_is_as_private_as_the_destination_while_written() {
        use std::os::unix::fs::PermissionsExt;
        let dir = std::env::temp_dir().join(format!("rheon-atomic-priv-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("state.msgpack");
        let mode = |p: &Path| fs::metadata(p).unwrap().permissions().mode() & 0o7777;
        fs::write(&dest, b"old").unwrap();
        fs::set_permissions(&dest, fs::Permissions::from_mode(0o600)).unwrap();
        let (file, pending) = AtomicFile::create(&dest).unwrap();
        assert_eq!(mode(&pending.tmp), 0o600, "while it is written");
        drop(file);
        pending.commit().unwrap();
        assert_eq!(mode(&dest), 0o600);
        fs::set_permissions(&dest, fs::Permissions::from_mode(0o4755)).unwrap();
        assert_eq!(mode(&dest), 0o4755, "the setuid bit took");
        write(&dest, b"new").unwrap();
        assert_eq!(mode(&dest), 0o755, "no special bit is copied");
        fs::remove_dir_all(&dir).unwrap();
    }

    /// Review 2026-11-23, CLI-5: a path ending in a separator names a
    /// folder, and no file is made for it. Its temporary was made beside it,
    /// and the rename at the end failed (`ENOTDIR`), after the run.
    #[test]
    fn a_path_ending_in_a_separator_is_refused_at_once() {
        let dir = std::env::temp_dir().join(format!("rheon-atomic-slash-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let mut slashed = dir.join("out").into_os_string();
        slashed.push(std::path::MAIN_SEPARATOR_STR);
        let err = AtomicFile::create(Path::new(&slashed))
            .map(drop)
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert_eq!(
            fs::read_dir(&dir).unwrap().count(),
            0,
            "a temporary was made"
        );
        assert!(AtomicFile::create(&dir.join("out")).is_ok());
        fs::remove_dir_all(&dir).unwrap();
    }

    /// Review 2026-12-05, IMP-21 (3): a pid names no single process across
    /// PID namespaces (two containers on one volume, both pid 1), so a file
    /// at a name built from this pid and a sequence number may be another
    /// live writer's. It is left alone: this process's names carry a token
    /// of its own.
    #[test]
    fn another_namespaces_writer_of_the_same_pid_is_left_alone() {
        let dir = std::env::temp_dir().join(format!("rheon-atomic-ns-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("state.msgpack");
        fs::write(&dest, b"old").unwrap();
        let next = NEXT_TEMP.load(Ordering::Relaxed);
        let theirs: Vec<PathBuf> = (next..next + 64)
            .map(|n| dir.join(format!(".state.msgpack.tmp{}-{n}", std::process::id())))
            .collect();
        for n in &theirs {
            fs::write(n, b"another writer's, half written").unwrap();
        }
        write(&dest, b"new").unwrap();
        assert_eq!(fs::read(&dest).unwrap(), b"new");
        for n in &theirs {
            assert_eq!(fs::read(n).unwrap(), b"another writer's, half written");
        }
        fs::remove_dir_all(&dir).unwrap();
    }

    /// A temporary replaced under its writer -- removed and made again by
    /// anyone -- is not what the writer wrote, and is not published: the
    /// commit syncs and checks the file it created, through its own handle,
    /// rather than whatever the path names by then.
    #[cfg(unix)]
    #[test]
    fn a_temporary_replaced_under_its_writer_is_not_published() {
        let dir = std::env::temp_dir().join(format!("rheon-atomic-swap-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("state.msgpack");
        fs::write(&dest, b"old").unwrap();
        let (mut f, pending) = AtomicFile::create(&dest).unwrap();
        f.write_all(b"ours, whole").unwrap();
        drop(f);
        fs::remove_file(&pending.tmp).unwrap();
        fs::write(&pending.tmp, b"theirs, torn").unwrap();
        let tmp = pending.tmp.clone();
        assert!(pending.commit().is_err());
        assert_eq!(fs::read(&dest).unwrap(), b"old");
        assert_eq!(
            fs::read(&tmp).unwrap(),
            b"theirs, torn",
            "another's file was removed"
        );
        fs::remove_dir_all(&dir).unwrap();
    }

    /// A temporary a killed writer left -- by any process, of any pid --
    /// is removed once it is older than [`STALE_AFTER`], the first time this
    /// process writes the destination; a younger one, which may be a live
    /// writer's, and another destination's are left.
    #[test]
    fn a_temporary_left_long_ago_is_cleared() {
        let dir = std::env::temp_dir().join(format!("rheon-atomic-litter-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("state.msgpack");
        let old = dir.join(".state.msgpack.tmp1-0");
        let old_tokened = dir.join(".state.msgpack.tmp1-00000000deadbeef-0");
        let young = dir.join(".state.msgpack.tmp2-0");
        let other = dir.join(".other.msgpack.tmp1-0");
        let long_ago =
            std::time::SystemTime::now() - STALE_AFTER - std::time::Duration::from_secs(60);
        for p in [&old, &old_tokened, &young, &other] {
            fs::write(p, b"litter").unwrap();
        }
        for p in [&old, &old_tokened, &other] {
            File::options()
                .write(true)
                .open(p)
                .unwrap()
                .set_modified(long_ago)
                .unwrap();
        }
        write(&dest, b"new").unwrap();
        assert!(!old.exists() && !old_tokened.exists());
        assert!(young.exists() && other.exists());
        fs::remove_dir_all(&dir).unwrap();
    }

    /// A temporary beside a destination is a killed writer's litter after a
    /// week unmodified and not before: one of six days stays, one of eight
    /// goes, and a folder of either age and a file of another name stay.
    #[test]
    fn a_temporary_is_litter_after_a_week() {
        assert_eq!(STALE_AFTER, std::time::Duration::from_secs(604_800));
        let dir = std::env::temp_dir().join(format!("rheon-atomic-week-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let day = std::time::Duration::from_secs(86_400);
        let aged = |name: &str, days: u32| {
            let path = dir.join(name);
            let f = File::create(&path).unwrap();
            f.set_modified(std::time::SystemTime::now() - day * days)
                .unwrap();
            path
        };
        let dest = dir.join("state");
        let young = aged(".state.tmp1-0-0", 6);
        let old = aged(".state.tmp2-0-0", 8);
        let other = aged(".other.tmp3-0-0", 8);
        let plain = aged("state.bak", 8);
        let folder = dir.join(".state.tmp4-0-0");
        fs::create_dir_all(&folder).unwrap();
        clear_stale(&dest);
        assert!(young.exists(), "six days is not a week");
        assert!(!old.exists(), "eight days is");
        assert!(other.exists() && plain.exists() && folder.exists());
        // Once per destination per process: a litter made after is left.
        let later = aged(".state.tmp5-0-0", 9);
        clear_stale(&dest);
        assert!(later.exists());
        fs::remove_dir_all(&dir).unwrap();
    }

    /// The process's token is one number, drawn once, and not a number a
    /// constant would be.
    #[test]
    fn the_token_is_one_drawn_number() {
        let t = token();
        assert!(t > 1);
        assert_eq!(token(), t);
        let a = temp_name(Path::new("out/state"), 3).unwrap();
        assert!(a.to_string_lossy().contains(&format!("{t:016x}")), "{a:?}");
    }

    /// Review 2026-12-11, GAP2-03: `commit_durable` syncs the temporary file,
    /// renames it with `durable = true`, and syncs the parent directory after
    /// the rename; plain `commit` syncs the file and renames with
    /// `durable = false` and no directory sync.
    #[test]
    fn commit_durable_syncs_file_renames_then_syncs_dir() {
        let dir = std::env::temp_dir().join(format!("rheon-atomic-hook-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let plain = dir.join("plain.state");
        let durable = dir.join("durable.state");
        let rec = CommitRecorder::under(&dir);

        let (mut f, pending) = AtomicFile::create(&plain).unwrap();
        f.write_all(b"plain").unwrap();
        drop(f);
        pending.commit().unwrap();

        let (mut f, pending) = AtomicFile::create(&durable).unwrap();
        f.write_all(b"durable").unwrap();
        drop(f);
        pending.commit_durable().unwrap();

        let events = rec.events();
        let mut expected = vec![
            CommitEvent::SyncFile(plain.clone()),
            CommitEvent::Rename {
                dest: plain,
                durable: false,
            },
            CommitEvent::SyncFile(durable.clone()),
            CommitEvent::Rename {
                dest: durable.clone(),
                durable: true,
            },
        ];
        #[cfg(unix)]
        expected.push(CommitEvent::SyncDir {
            dir: dir.clone(),
            dest: durable,
        });
        assert_eq!(events, expected);
        drop(rec);
        fs::remove_dir_all(&dir).unwrap();
    }

    /// Review 2026-12-11, GAP2-03: writing a new dated state file sweeps stale
    /// tokened temporaries (` .<name>.tmp<pid>-<16hex>-<seq> `) left by killed
    /// writers of *other* dated names and PIDs in the same directory once they
    /// are past `STALE_AFTER`, while leaving younger temporaries, plain files,
    /// and non-matching dotfiles untouched.
    #[test]
    fn stale_temp_of_another_dated_name_and_pid_is_cleared() {
        let dir = std::env::temp_dir().join(format!("rheon-atomic-dated-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let day = std::time::Duration::from_secs(86_400);
        let aged = |name: &str, days: u32| {
            let path = dir.join(name);
            let f = File::create(&path).unwrap();
            f.set_modified(std::time::SystemTime::now() - day * days)
                .unwrap();
            path
        };
        let old_dated = aged(".ridge-2026-01-01.state.tmp99999-0123456789abcdef-0", 8);
        let old_other_seq = aged(".foo.tmp.state.tmp42-abcdef0123456789-17", 10);
        let young_dated = aged(".ridge-2026-01-08.state.tmp88888-fedcba9876543210-2", 6);
        let non_matching = aged(".other.tmp1-0", 8);
        let plain_dated = aged("ridge-2026-01-01.state", 8);
        let old_dir = dir.join(".ridge-2026-01-01.state.tmp77777-0123456789abcdef-0");
        fs::create_dir_all(&old_dir).unwrap();

        let today = dir.join("ridge-2026-01-09.state");
        write(&today, b"fresh").unwrap();

        assert!(!old_dated.exists(), "stale dated temp should be cleared");
        assert!(
            !old_other_seq.exists(),
            "stale temp with .tmp inside dest name should be cleared"
        );
        assert!(young_dated.exists(), "young dated temp must stay");
        assert!(non_matching.exists(), "non-tokened dotfile must stay");
        assert!(plain_dated.exists(), "real dated state file must stay");
        assert!(
            old_dir.exists(),
            "directory matching temp pattern must stay"
        );
        fs::remove_dir_all(&dir).unwrap();
    }

    /// CLK-04: an open `AtomicFile` holds an advisory lock on its temp handle,
    /// so even if its mtime is older than `STALE_AFTER`, another writer's
    /// stale sweep does not delete it and it commits cleanly; once dropped
    /// (unlocked), an equally old orphan temp is swept as expected.
    #[test]
    fn clk04_live_locked_temp_is_not_swept_while_unlocked_orphan_is() {
        let dir = std::env::temp_dir().join(format!("rheon-atomic-clk04-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let day = std::time::Duration::from_secs(86_400);

        let dest_live = dir.join("live.state");
        let (mut live_file, live_guard) = AtomicFile::create(&dest_live).unwrap();
        live_file.write_all(b"still-writing").unwrap();
        live_file
            .set_modified(std::time::SystemTime::now() - day * 8)
            .unwrap();
        let live_tmp = live_guard.tmp.clone();

        // Also create an unlocked orphan temp file aged 8 days.
        let dest_orphan = dir.join("orphan.state");
        let orphan_tmp = {
            let (mut f, guard) = AtomicFile::create(&dest_orphan).unwrap();
            f.write_all(b"abandoned").unwrap();
            let p = guard.tmp.clone();
            // Simulate a crashed writer by recreating the same tokened path
            // without an advisory lock (since Drop removes `guard.tmp`).
            drop(f);
            drop(guard);
            let f2 = File::create(&p).unwrap();
            f2.set_modified(std::time::SystemTime::now() - day * 8)
                .unwrap();
            p
        };
        assert!(live_tmp.exists() && orphan_tmp.exists());

        // Another writer (simulated by clearing the per-process directory memo)
        // in the same directory sweeps stale temps.
        {
            let mut cleared = CLEARED
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(set) = cleared.as_mut() {
                set.remove(&dir);
            }
        }
        let other = dir.join("other.state");
        write(&other, b"other").unwrap();

        assert!(
            live_tmp.exists(),
            "active locked temp file must not be deleted by stale sweep"
        );
        assert!(
            !orphan_tmp.exists(),
            "unlocked stale temp file must be swept"
        );

        // The live writer closes its write handle and commits cleanly.
        drop(live_file);
        live_guard.commit().unwrap();
        assert_eq!(fs::read(&dest_live).unwrap(), b"still-writing");
        fs::remove_dir_all(&dir).unwrap();
    }

    /// Repeated writes to distinct filenames in the same parent directory keep
    /// `CLEARED` bounded to one entry for that directory.
    #[test]
    fn repeated_writes_to_distinct_names_keep_cleared_bounded() {
        let dir = std::env::temp_dir().join(format!("rheon-atomic-bounded-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        for i in 0..10 {
            let dest = dir.join(format!("state-{i}.bin"));
            write(&dest, format!("payload-{i}").as_bytes()).unwrap();
        }
        // A stale temp created after the directory was already swept is left
        // alone on further writes to distinct names in the same directory.
        let later = dir.join(".state-late.bin.tmp99999-0123456789abcdef-0");
        let f = File::create(&later).unwrap();
        f.set_modified(
            std::time::SystemTime::now() - STALE_AFTER - std::time::Duration::from_secs(60),
        )
        .unwrap();
        write(&dir.join("state-10.bin"), b"payload-10").unwrap();
        assert!(later.exists(), "directory should be swept only once");

        let cleared = CLEARED
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let set = cleared.as_ref().expect("CLEARED initialized");
        let under_dir = set.iter().filter(|p| p.starts_with(&dir)).count();
        assert_eq!(
            under_dir, 1,
            "CLEARED must keep exactly 1 entry per parent directory"
        );
        assert!(set.contains(&dir));
        drop(cleared);

        fs::remove_dir_all(&dir).unwrap();
    }
}
