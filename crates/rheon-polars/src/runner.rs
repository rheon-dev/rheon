//! Streaming runner behind the `rheon` CLI (docs/PLAN.md
//! §11 task 15; docs/ENHANCEMENTS.md E32).
//!
//! Any source polars can scan comes in, any file format polars can write goes
//! out, and the numbers in between are the bank's. A run is a three-stage
//! pipeline:
//!
//! 1. a reader thread hands over frames in stream order: polars' streaming
//!    engine reading a plan in `chunk_size` rows (`sink_batches`), or an
//!    iterator of frames the caller already has ([`Input::Batches`], for a
//!    Rust caller; the Python runner that fed it was removed in task 83);
//! 2. this thread feeds each frame to the [`Bank`] and appends the outputs;
//! 3. a writer thread encodes and writes the augmented frame in the output
//!    format, through a temporary that is renamed into place at the end.
//!
//! Each stage holds one frame and passes the next over a channel of capacity
//! one, so memory stays O(chunk) rather than O(data), and the read, the fit
//! and the write overlap. Chunking never changes the numbers (docs/PLAN.md §9
//! class 2); it only trades memory for overhead.

use std::fs::File;
use std::io::{BufReader, BufWriter, Cursor, Read as IoRead, Write};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use polars::prelude::*;
use polars_utils::pl_path::PlRefPath;
use serde::{Deserialize, Serialize};

use crate::arrow::InputRows;
use crate::atomic::AtomicFile;
use crate::bank::{Bank, GroupKey, Learned};
use crate::spec::Spec;

/// Whether `path` names standard input or standard output (`-`).
pub fn is_stdio(path: &Path) -> bool {
    path == Path::new("-")
}

/// Writing the output through a temporary is filesystem work, and polars'
/// error type is what the runner returns: its `IO` variant, kind intact, so
/// a caller can tell a file that could not be written or read from a run
/// that was refused. `what` and `path` say which file: the `io::Error`
/// alone does not.
fn io_err(what: &str, path: &Path, e: std::io::Error) -> PolarsError {
    let msg = format!("{what} {}: {e}", path.display());
    PolarsError::IO {
        error: Arc::new(e),
        msg: Some(msg.into()),
    }
}

/// Whether `path` can be written once the run is done, or the error naming
/// it: a directory that is not there is reported before a run, not after the
/// stream it would have cost, and so is a path that is a directory itself,
/// which the write at the end cannot replace -- a `--save-state` naming a
/// directory was found after the output had been published (task 160,
/// YB7). `what` is as for [`io_err`].
fn check_parent(what: &str, path: &Path) -> PolarsResult<()> {
    // A path ending in a separator that is no directory yet names one all
    // the same: it passed here, and the rename at the end failed after the
    // run (review 2026-11-23, CLI-5).
    if !path.is_dir() && crate::atomic::names_a_folder(path) {
        let e = std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            format!(
                "{} ends in a separator, so it names a directory, not a file. Name a file.",
                path.display()
            ),
        );
        return Err(io_err(what, path, e));
    }
    if path.is_dir() {
        let e = std::io::Error::new(
            std::io::ErrorKind::IsADirectory,
            format!("{} is a directory. Name a file in it.", path.display()),
        );
        return Err(io_err(what, path, e));
    }
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    if parent.is_dir() {
        return Ok(());
    }
    let e = std::io::Error::new(
        std::io::ErrorKind::NotFound,
        format!(
            "{} is not a directory. Create the directory, or name a path in one that exists.",
            parent.display()
        ),
    );
    Err(io_err(what, path, e))
}

/// [`check_parent`], and then that a file can be made beside `path`: a
/// temporary sibling, as the writer at the end makes, created and removed
/// at once. A directory the process may not write passed `check_parent`
/// and was found by the save after the output had been published, the
/// state lost (review P9).
fn check_writable(what: &str, path: &Path) -> PolarsResult<()> {
    check_parent(what, path)?;
    AtomicFile::create(path)
        .map(drop)
        .map_err(|e| io_err(what, path, e))
}

/// The path `path` names, for telling whether two of a run's paths are one
/// file: the file's own canonical path where it is there, its directory's
/// with its name where only the directory is, and the path as given where
/// neither is.
fn file_identity(path: &Path) -> PathBuf {
    if let Ok(p) = path.canonicalize() {
        return p;
    }
    let parent = match path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    match (parent.canonicalize(), path.file_name()) {
        (Ok(dir), Some(name)) => dir.join(name),
        _ => path.to_path_buf(),
    }
}

/// A file format the runner reads and writes.
///
/// Reading goes through polars' lazy scans, so a source is read the way
/// `scan_parquet` / `scan_ipc` / `scan_csv` / `scan_ndjson` read it, with
/// their defaults (a CSV's dtypes are inferred from its first rows). Writing
/// carries the bank's struct columns as they are in every format but CSV,
/// which has no nested values: there each spec's struct is flattened into
/// `<spec>.<field>` columns, and a list field (`coef`) is refused with a
/// message naming it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Format {
    Parquet,
    Ipc,
    #[serde(rename = "ipc_stream")]
    IpcStream,
    Csv,
    Ndjson,
}

impl Format {
    /// Every format, in the order the docs list them.
    pub const ALL: [Format; 5] = [
        Format::Parquet,
        Format::Ipc,
        Format::IpcStream,
        Format::Csv,
        Format::Ndjson,
    ];

    /// The spec / TOML name: `parquet`, `ipc`, `ipc_stream`, `csv`, `ndjson`.
    pub fn name(self) -> &'static str {
        match self {
            Format::Parquet => "parquet",
            Format::Ipc => "ipc",
            Format::IpcStream => "ipc_stream",
            Format::Csv => "csv",
            Format::Ndjson => "ndjson",
        }
    }

    /// The format a path's extension names: `parquet`/`pq`, `ipc`/`arrow`/
    /// `feather`, `arrows`, `csv`, `ndjson`/`jsonl`. Case-insensitive. The
    /// refusal names the path as a file; [`Self::from_path_named`] names its
    /// role.
    pub fn from_path(path: &Path) -> Result<Format, String> {
        Self::from_path_named(path, "file", "")
    }

    /// [`Self::from_path`], its refusal naming the path by `who` -- the
    /// setting that gave it, such as `config: input` or `closed_groups` --
    /// and ending its remedy with `or`, the other way out where that
    /// setting has one, such as `", or set input_format"`.
    pub fn from_path_named(path: &Path, who: &str, or: &str) -> Result<Format, String> {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase)
            .unwrap_or_default();
        match ext.as_str() {
            "parquet" | "pq" => Ok(Format::Parquet),
            "ipc" | "arrow" | "feather" => Ok(Format::Ipc),
            "arrows" => Ok(Format::IpcStream),
            "csv" => Ok(Format::Csv),
            "ndjson" | "jsonl" => Ok(Format::Ndjson),
            _ => {
                let why = if ext.is_empty() {
                    "it has no extension".to_string()
                } else {
                    format!("its extension, {ext:?}, names none")
                };
                Err(format!(
                    "{who} \"{}\": rheon cannot tell its format, since {why}. Name the \
                     file with one of the extensions parquet, pq, ipc, arrow, feather, arrows, \
                     csv, ndjson or jsonl{or}.",
                    path.display()
                ))
            }
        }
    }

    /// A lazy scan of `path` in this format, with polars' defaults.
    ///
    /// Arrow IPC streams (`ipc_stream`) carry no footer and have no lazy scan:
    /// run them through [`run_config_in`] or [`run_config_reported_in`], which stream
    /// them batch by batch.
    pub fn scan(self, path: &Path) -> PolarsResult<LazyFrame> {
        if self == Format::IpcStream {
            polars_bail!(
                ComputeError: "input \"{}\": ipc_stream cannot be opened as a lazy query, since \
                 an Arrow IPC stream carries no footer. Run it through run_config or the command \
                 line instead.",
                path.display()
            );
        }
        let path = PlRefPath::try_from_pathbuf(path.to_path_buf())?;
        match self {
            Format::Parquet => LazyFrame::scan_parquet(path, ScanArgsParquet::default()),
            Format::Ipc => {
                LazyFrame::scan_ipc(path, IpcScanOptions::default(), UnifiedScanArgs::default())
            }
            Format::IpcStream => unreachable!(),
            Format::Csv => LazyCsvReader::new(path).finish(),
            Format::Ndjson => LazyJsonLineReader::new(path).finish(),
        }
    }
}

/// How a file output lays out each struct column the bank adds, one per
/// spec: `struct` (the default) keeps the column, `flat` writes each of its
/// fields as a column of its own, named `<spec>.<field>`, as a CSV output
/// always is ([`csv_flat`]).
///
/// Flat is for a wide spec. Polars' parquet writer encodes a struct's
/// fields at several times the cost of the same values as plain columns --
/// measured on an `ew_cov` over 20 series, 233 fields, 2,785 ns a row as
/// the struct against 365 flat, and over 50 series, 1,328 fields, 44,642
/// against 2,914 -- so the writer, not the bank, set such a run's pace. IPC
/// writes the struct at about the cost of the flat columns (325 against 467
/// at 20 series). A list field (`coef`) stays one list column either way.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OutputLayout {
    /// One struct column per spec, as the bank writes it.
    #[default]
    Struct,
    /// Each struct column's fields as `<spec>.<field>` columns.
    Flat,
}

impl OutputLayout {
    /// Every layout, the default first.
    pub const ALL: [OutputLayout; 2] = [OutputLayout::Struct, OutputLayout::Flat];

    /// The flag's and the TOML's name: `struct`, `flat`.
    pub fn name(self) -> &'static str {
        match self {
            OutputLayout::Struct => "struct",
            OutputLayout::Flat => "flat",
        }
    }
}

/// The URL scheme `path` begins with, as `https` in
/// `https://host/x.parquet`: two or more of a letter then letters, digits,
/// `+`, `-` or `.`, before `://` (RFC 3986's scheme, at least two long).
/// `None` for a path with none -- among them a Windows path, whose drive
/// letter is one character (`C:\data\x.parquet`, `C:/data/x.parquet`) --
/// and for a path that is not UTF-8. Read from the text alone, so it says
/// the same on every OS.
pub fn url_scheme(path: &Path) -> Option<&str> {
    let s = path.to_str()?;
    let scheme = &s[..s.find("://")?];
    let mut chars = scheme.chars();
    let first = chars.next()?;
    (scheme.len() >= 2
        && first.is_ascii_alphabetic()
        && chars.all(|c| c.is_ascii_alphanumeric() || matches!(c, '+' | '-' | '.')))
    .then_some(scheme)
}

/// The refusal of a URL given as the runner's `what` path. The runner reads
/// and writes local files: handed to polars' scan, a URL went to its cloud
/// reader, which fetched an `https://` input over its own client with ten
/// retries before anything here refused it.
fn url_refusal(what: &str, path: &Path) -> String {
    format!(
        "config: {what} {} is a URL, but the command line reads and writes local files only. \
         Copy the file to a local path and give that path.",
        path.display()
    )
}

/// `path` with a `file://` URL read as the local path it names
/// (`file:///data/x.parquet` is `/data/x.parquet`, `file:///C:/data/x.parquet`
/// is `C:/data/x.parquet`, and `localhost` is the empty host), and any other
/// URL refused naming it ([`url_refusal`]). A path with no scheme is
/// returned as it is. The text after the host is taken as written: no
/// percent-decoding.
fn local_path(what: &str, path: &Path) -> Result<PathBuf, String> {
    match url_scheme(path) {
        None => Ok(path.to_path_buf()),
        Some(scheme) if scheme.eq_ignore_ascii_case("file") => {
            let s = path.to_str().unwrap_or_default();
            let rest = &s[scheme.len() + 3..];
            let (host, local) = rest.split_at(rest.find('/').unwrap_or(rest.len()));
            if !(host.is_empty() || host.eq_ignore_ascii_case("localhost")) || local.is_empty() {
                return Err(url_refusal(what, path));
            }
            // `/C:/...`: a drive letter after the root slash is a Windows
            // path's, and the slash is the URL's.
            let b = local.as_bytes();
            let local = if b.len() >= 3 && b[1].is_ascii_alphabetic() && b[2] == b':' {
                &local[1..]
            } else {
                local
            };
            Ok(PathBuf::from(local))
        }
        Some(_) => Err(url_refusal(what, path)),
    }
}

/// A run description, deserialized from TOML by the CLI (and, until task 83
/// removed it, from JSON by the Python runner). An unknown key is refused,
/// naming the keys there
/// are, so a misspelt one cannot silently fall back to its default.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RunConfig {
    /// Input path. Empty when the caller supplies the source itself
    /// ([`run_config_on_in`]), as a Rust caller with a `LazyFrame` of its own
    /// does.
    #[serde(default)]
    pub input: PathBuf,
    /// Output path. Empty for a run whose product is its state
    /// (docs/ENHANCEMENTS.md E50): `save_state` is then required, since a run
    /// that writes nothing and saves nothing has done nothing.
    #[serde(default)]
    pub output: PathBuf,
    /// How to read `input`; its extension decides when unset.
    #[serde(default)]
    pub input_format: Option<Format>,
    /// How to write `output`; its extension decides when unset.
    #[serde(default)]
    pub output_format: Option<Format>,
    /// How `output` lays out each spec's struct column ([`OutputLayout`]):
    /// the struct itself unless set. A CSV is flat whatever this says.
    #[serde(default)]
    pub output_layout: OutputLayout,
    /// Rows per chunk, [`DEFAULT_CHUNK_SIZE`] when unset. Chunking never
    /// changes the numbers (docs/PLAN.md §9 class 2); it only trades memory
    /// for overhead.
    #[serde(default = "default_chunk_size")]
    pub chunk_size: usize,
    /// Threads the bank runs on: a pool of that many, or, unset, the
    /// process default (`RHEON_MAX_THREADS`, else one thread per
    /// core). The numbers are the same at any count. Not saved with the
    /// state: a resumed run takes the config's.
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "threads_count"
    )]
    pub threads: Option<usize>,
    /// What the bank may hold in all, in bytes (`inf` for no bound); unset,
    /// 1 GiB, said in a notice and not refused. Not saved with the state: a
    /// resumed run takes the config's (review 584, P5-4).
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "rheon_core::humanfloat::opt_f64_or_tag"
    )]
    pub max_total_bytes: Option<f64>,
    /// Load the bank state from here before running (resume).
    #[serde(default)]
    pub load_state: Option<PathBuf>,
    /// Drop the rows of the input the loaded state has learned, so a resume
    /// on input that overlaps it learns each row once: in every spec that
    /// reads a clock, a row is kept when its clock is after its group's last
    /// one, its group is new to the bank, or its clock is null
    /// (`ModelBank.skip_learned` in Python; docs/PLAN.md task 196, N26).
    /// Requires `load_state` and a spec that reads a clock. Right only where,
    /// within a group, the clock never goes back: under a spec with `session`
    /// or `restart_after_step_back` it is refused unless `clock_runs_on`
    /// declares that (review fable2, Y2).
    #[serde(default)]
    pub skip_learned: bool,
    /// Declares, for `skip_learned`, that within each group the clock never
    /// goes back, across sessions and step backs included
    /// (`ModelBank.skip_learned(clock_runs_on=True)` in Python). Requires
    /// `skip_learned`.
    #[serde(default)]
    pub clock_runs_on: bool,
    /// Save the bank state here after running.
    #[serde(default)]
    pub save_state: Option<PathBuf>,
    /// Columns to keep from the input; all of them when empty.
    #[serde(default)]
    pub keep_columns: Vec<String>,
    /// Score instead of learn: every row gets the prediction the loaded bank
    /// makes for it as it stands, and the bank is not updated
    /// (docs/ENHANCEMENTS.md E31). Requires `load_state`; `save_state` is
    /// refused, since there is nothing new to save.
    #[serde(default)]
    pub predict: bool,
    /// Write the groups that closed during the run here, as a sidecar frame
    /// beside `output` (docs/ENHANCEMENTS.md E54). Its format comes from the
    /// extension, exactly as `output`'s does.
    ///
    /// Needs at least one spec with `group_close`; refused with `predict`,
    /// which closes nothing. `output` may be empty at the same time: that is
    /// the accumulate-only pass whose product is the closed rows and the
    /// state.
    #[serde(default)]
    pub closed_groups: Option<PathBuf>,
    /// The model specs to run.
    pub specs: Vec<Spec>,
}

/// Rows per chunk when a config does not say: enough to amortize the
/// per-chunk work, small enough to keep three frames of it in memory.
pub const DEFAULT_CHUNK_SIZE: usize = 100_000;

fn default_chunk_size() -> usize {
    DEFAULT_CHUNK_SIZE
}

/// The run keys task 196 renamed (docs/PLAN.md §18, N2): `chunk_size` is
/// Polars' name on the call it feeds (`collect_batches(chunk_size=)`). A
/// config naming the old key is refused naming the new one, as a spec's old
/// key is ([`crate::RENAMED`]).
pub const RENAMED_RUN_KEYS: &[(&str, &str)] = &[("chunk_rows", "chunk_size")];

/// `msg`, a config's deserialization error, with the rename named when the
/// key it refuses as unknown is an old run key.
pub fn name_renamed_run_key(msg: &str) -> String {
    for (old, new) in RENAMED_RUN_KEYS {
        if msg.contains(&format!("unknown field `{old}`")) {
            return format!("{msg}; {old} was renamed {new}");
        }
    }
    msg.to_string()
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RunStats {
    pub rows: usize,
    pub chunks: usize,
}

impl RunConfig {
    /// Everything but the input, which [`run_config_in`] checks and
    /// [`run_config_on_in`] does not need.
    /// [`Spec::fill_defaults`] for every spec, so a config parsed from TOML
    /// carries the same specs a Python caller would have built
    /// (docs/ENHANCEMENTS.md E53). Called by the CLI after the config is
    /// read; idempotent.
    pub fn fill_defaults(&mut self) {
        for s in self.specs.iter_mut() {
            s.fill_defaults();
        }
    }

    /// Every path this config names -- `input`, `output`, `load_state`,
    /// `save_state`, `closed_groups` -- with a `file://` URL read as the
    /// local path it names, or the refusal of the first that is any other
    /// URL, naming it: the runner reads and writes local files. The command
    /// line calls it once the flags are applied; [`Self::validate`] refuses
    /// what it would refuse, and a `file://` URL besides.
    pub fn localize(&mut self) -> Result<(), String> {
        self.input = local_path("input", &self.input)?;
        self.output = local_path("output", &self.output)?;
        for (what, p) in [
            ("load_state", &mut self.load_state),
            ("save_state", &mut self.save_state),
            ("closed_groups", &mut self.closed_groups),
        ] {
            if let Some(p) = p {
                *p = local_path(what, p)?;
            }
        }
        Ok(())
    }

    /// The refusal of the first path that is a URL ([`url_scheme`]), naming
    /// it, `file://` among them: [`Self::localize`] reads those.
    fn check_local(&self) -> Result<(), String> {
        let named = [
            ("input", Some(&self.input)),
            ("output", Some(&self.output)),
            ("load_state", self.load_state.as_ref()),
            ("save_state", self.save_state.as_ref()),
            ("closed_groups", self.closed_groups.as_ref()),
        ];
        match named
            .into_iter()
            .find_map(|(what, p)| p.filter(|p| url_scheme(p).is_some()).map(|p| (what, p)))
        {
            Some((what, p)) => Err(url_refusal(what, p)),
            None => Ok(()),
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        // Before anything reads a path: a URL went to polars' cloud reader.
        self.check_local()?;
        if self.specs.is_empty() {
            return Err(
                "config: there are no [[specs]] entries, so the run has no model to fit. \
                 Add a [[specs]] table for each spec."
                    .into(),
            );
        }
        if self.chunk_size == 0 {
            return Err(CHUNK_SIZE_ZERO.into());
        }
        if let Some(n) = self.threads {
            crate::pool::check_threads(n).map_err(|e| e.to_string())?;
        }
        // Named first: a scoring run learns nothing, so it can save no state
        // and close no group, and the refusal below asked for one of the two
        // (task 160, YB13).
        if self.no_output() && self.predict {
            return Err(
                "config: predict = true (--predict) predicts the rows and learns nothing, so its \
                 output is its only product, but the run has no output path (--no-output, or no \
                 output in the config). Give an output path, or leave out predict."
                    .into(),
            );
        }
        if self.no_output() && self.save_state.is_none() && self.closed_groups.is_none() {
            return Err(
                "config: a run must write something, but this one has no output path \
                 (--no-output, or no output in the config), no closed_groups and no save_state. \
                 Give an output path, closed_groups, or save_state for a run whose product is \
                 the state."
                    .into(),
            );
        }
        if self.load_state.as_deref().is_some_and(is_stdio) {
            return Err(
                "config: load_state cannot be \"-\", since a saved state is read from a file. \
                 Give a file path for load_state."
                    .into(),
            );
        }
        if self.save_state.as_deref().is_some_and(is_stdio) {
            return Err(
                "config: save_state cannot be \"-\", since a saved state is written to a file. \
                 Give a file path for save_state."
                    .into(),
            );
        }
        if let Some(p) = &self.closed_groups {
            if is_stdio(p) {
                return Err(
                    "config: closed_groups cannot be \"-\", since closed groups are written to a \
                     file of their own. Give a file path for closed_groups."
                        .into(),
                );
            }
            if self.predict {
                return Err(
                    "config: predict = true learns nothing, so no group ever closes, but \
                     closed_groups names a file it would leave empty. Leave out closed_groups, \
                     or leave out predict."
                        .into(),
                );
            }
            if !self.specs.iter().any(|s| s.group_close.is_some()) {
                return Err(
                    "config: closed_groups names a file, but no spec closes groups. Set \
                     group_close = \"monotone\", \"session\", [\"idle\"] or [\"flag\"] on the \
                     spec whose closed groups should be written, or leave out closed_groups."
                        .into(),
                );
            }
            Format::from_path_named(p, "config: closed_groups", "")?;
        }
        if self.skip_learned && self.load_state.is_none() {
            return Err(
                "config: skip_learned = true (--skip-learned) needs load_state (--load-state), \
                 but load_state is not set, and a bank that starts with nothing learned has no \
                 rows to skip. Set load_state, or leave out skip_learned."
                    .into(),
            );
        }
        if self.clock_runs_on && !self.skip_learned {
            return Err(
                "config: clock_runs_on = true (--clock-runs-on) says how skip_learned reads the \
                 saved state's clocks, but skip_learned is not set, so nothing reads it. Set \
                 skip_learned (--skip-learned), or leave out clock_runs_on."
                    .into(),
            );
        }
        if self.predict {
            if self.load_state.is_none() {
                return Err(
                    "config: predict = true needs load_state, but load_state is not set, and a \
                     bank that starts with nothing learned has nothing to predict with. Set \
                     load_state, or leave out predict."
                        .into(),
                );
            }
            if self.save_state.is_some() {
                return Err(
                    "config: predict = true learns nothing, so save_state has nothing to save. \
                     Leave out save_state, or leave out predict."
                        .into(),
                );
            }
        }
        if !self.no_output() {
            self.output_format()?;
        }
        self.check_distinct_paths()?;
        // Each spec's checks and the bank's -- a duplicate name, a `seqtest`
        // comparison naming a spec the bank has not got or a residual a side
        // does not emit -- so that a dry run reports them and not the first
        // chunk. `Bank::new` fills each spec before it checks it
        // (`Spec::check`); a validation of its own here refused a spec the
        // bank would have filled (review 2026-09-12, S25).
        // A run that resumes a saved state is not refused what a load spares
        // (`Bank::resuming`): the state's own load says it.
        // Check the run's total cap against every spec's caps BEFORE building
        // any model so oversized caps fail immediately without allocating.
        crate::bank::total::check_total_cap(self.max_total_bytes)?;
        crate::bank::total::check_specs_caps_within(&self.specs, self.max_total_bytes)?;
        let bank = if self.load_state.is_some() {
            Bank::resuming(self.specs.clone())?
        } else {
            Bank::new(self.specs.clone())?
        };
        // And each group's cap against the run's total, as the run holds
        // them when it opens the bank (`Bank::set_max_total_bytes`).
        bank.check_caps_within(self.max_total_bytes)?;
        // And what the bank refuses at the first chunk of a run that keeps
        // its predictions, a formula target's embargo short of its window:
        // the dry run passed it and the run then refused it (task 154).
        if !self.no_output()
            && !self.predict
            && let Some(why) = bank.fit_predict_refusal()
        {
            return Err(why.to_string());
        }
        Ok(())
    }

    /// The refusal of two of the run's paths that name one file (review
    /// P4): the input, the output, `load_state`, `save_state` and
    /// `closed_groups` each its own, since whichever is written last would
    /// replace the other -- a state saved over the output, an output over
    /// its input or over the state the next run resumes from. `load_state`
    /// and `save_state` may be one file: a run that goes on from a state
    /// and saves it again.
    fn check_distinct_paths(&self) -> Result<(), String> {
        let named: Vec<(&str, &Path)> = [
            ("input", Some(self.input.as_path())),
            ("output", Some(self.output.as_path())),
            ("load_state", self.load_state.as_deref()),
            ("save_state", self.save_state.as_deref()),
            ("closed_groups", self.closed_groups.as_deref()),
        ]
        .into_iter()
        .filter_map(|(what, p)| {
            p.filter(|p| {
                !p.as_os_str().is_empty() && !(matches!(what, "input" | "output") && is_stdio(p))
            })
            .map(|p| (what, p))
        })
        .collect();
        let ids: Vec<PathBuf> = named.iter().map(|(_, p)| file_identity(p)).collect();
        for i in 0..named.len() {
            for j in i + 1..named.len() {
                let pair = (named[i].0, named[j].0);
                if pair == ("load_state", "save_state") || ids[i] != ids[j] {
                    continue;
                }
                return Err(format!(
                    "config: {} and {} both name {}, but each is a file of its own, and the run \
                     would write one over the other. Give {} a path of its own.",
                    pair.0,
                    pair.1,
                    named[j].1.display(),
                    pair.1
                ));
            }
        }
        Ok(())
    }

    /// Does this run write per-row output at all (docs/ENHANCEMENTS.md E50)?
    ///
    /// An accumulator-only spec emits `weight_sum` a row and nothing else; over a
    /// billion rows that is 8 GB of file written so it can be deleted. When
    /// the product of the run is the state, there is nothing to write.
    pub fn no_output(&self) -> bool {
        self.output.as_os_str().is_empty()
    }

    /// `input_format`, or what the input path's extension says.
    pub fn input_format(&self) -> Result<Format, String> {
        if self.input.as_os_str().is_empty() {
            return Err(
                "config: the run has no input. Set input in the config, or pass --input.".into(),
            );
        }
        if url_scheme(&self.input).is_some() {
            return Err(url_refusal("input", &self.input));
        }
        if is_stdio(&self.input) {
            return match self.input_format {
                Some(Format::IpcStream) => Ok(Format::IpcStream),
                Some(f @ (Format::Parquet | Format::Ipc)) => Err(format!(
                    "config: input \"-\" cannot read {}, since {} needs a seekable file. Set \
                     input_format (--input-format) to \"ipc_stream\", or read from a file.",
                    f.name(),
                    f.name()
                )),
                Some(f) => Err(format!(
                    "config: input \"-\" cannot stream {} from standard input. Set input_format \
                     (--input-format) to \"ipc_stream\", or read from a file.",
                    f.name()
                )),
                None => Err(
                    "config: input \"-\" reads standard input, which has no extension to name \
                     its format. Set input_format (--input-format) to \"ipc_stream\"."
                        .into(),
                ),
            };
        }
        self.input_format.map_or_else(
            || Format::from_path_named(&self.input, "config: input", ", or set input_format"),
            Ok,
        )
    }

    /// `output_format`, or what the output path's extension says.
    pub fn output_format(&self) -> Result<Format, String> {
        if is_stdio(&self.output) {
            return match self.output_format {
                Some(f @ (Format::IpcStream | Format::Csv | Format::Ndjson)) => Ok(f),
                Some(f @ (Format::Parquet | Format::Ipc)) => Err(format!(
                    "config: output \"-\" cannot write {}, since {} needs a seekable file rather \
                     than a stream. Set output_format (--output-format) to \"ipc_stream\", \
                     \"csv\" or \"ndjson\", or write to a file.",
                    f.name(),
                    f.name()
                )),
                None => Err(
                    "config: output \"-\" writes standard output, which has no extension to name \
                     its format. Set output_format (--output-format) to \"ipc_stream\", \"csv\" \
                     or \"ndjson\"."
                        .into(),
                ),
            };
        }
        self.output_format.map_or_else(
            || Format::from_path_named(&self.output, "config: output", ", or set output_format"),
            Ok,
        )
    }

    /// The `closed_groups` sidecar's path and format, when there is one.
    pub fn closed_groups_target(&self) -> Result<Option<(&Path, Format)>, String> {
        match &self.closed_groups {
            Some(p) => Ok(Some((
                p.as_path(),
                Format::from_path_named(p, "config: closed_groups", "")?,
            ))),
            None => Ok(None),
        }
    }

    /// The lazy scan of `input` this config describes, `keep_columns` applied.
    pub fn scan(&self) -> PolarsResult<LazyFrame> {
        let format = self
            .input_format()
            .map_err(|e| polars_err!(ComputeError: "{}", e))?;
        Ok(self.keep(format.scan(&self.input)?))
    }

    /// `keep_columns` as a projection; the frame itself when empty.
    fn keep(&self, lf: LazyFrame) -> LazyFrame {
        if self.keep_columns.is_empty() {
            lf
        } else {
            let cols: Vec<Expr> = self.keep_columns.iter().map(|c| col(c.as_str())).collect();
            lf.select(cols)
        }
    }

    /// What `rheon --dry-run` checks beyond [`Self::validate`], reading no
    /// row: the input's schema as the run's scan resolves it -- a parquet
    /// footer, a CSV's first rows, a glob's first file, `keep_columns`
    /// applied -- the bank as the run opens it ([`Self::open_bank_in`]), and
    /// that bank run, as the run would run it, on a frame of no rows of that
    /// schema. So a `load_state` that is not there or holds other specs, and
    /// an input or a `keep_columns` without a column a spec reads, are
    /// refused here as the run refuses them at its first step; a dry run
    /// said "config OK" for all three (review round 4, SF2). The bank is
    /// dropped: nothing is written.
    ///
    /// # Errors
    ///
    /// The scan's error, its message led by `input <path>: `; then
    /// [`Self::open_bank_in`]'s; then [`Bank::fit_predict`]'s, or
    /// [`Bank::predict`]'s for a scoring run.
    pub fn dry_run_in<C: crate::Codec>(&self) -> PolarsResult<()> {
        let input_format = self
            .input_format()
            .map_err(|e| polars_err!(ComputeError: "{}", e))?;
        if is_stdio(&self.input) {
            let bank = self.open_bank_in::<C>()?;
            if self.skip_learned {
                bank.learned(self.clock_runs_on)
                    .map_err(|e| polars_err!(ComputeError: "{}", e))?;
            }
            if let Some(p) = &self.save_state {
                check_writable("saving state", p)?;
            }
            if !self.no_output() && !is_stdio(&self.output) {
                check_writable("writing output", &self.output)?;
            }
            if let Some(p) = &self.closed_groups {
                check_writable("writing closed groups", p)?;
            }
            return Ok(());
        }
        let schema = match input_format {
            Format::IpcStream => {
                let raw = read_ipc_stream_file_schema(&self.input)?;
                if self.keep_columns.is_empty() {
                    Arc::new(raw)
                } else {
                    DataFrame::empty_with_schema(&raw)
                        .select(self.keep_columns.iter().map(String::as_str))
                        .map_err(|e| {
                            e.wrap_msg(|m| format!("input {}: {m}", self.input.display()))
                        })?
                        .schema()
                        .clone()
                }
            }
            _ => self
                .scan()
                .and_then(|mut lf| lf.collect_schema())
                .map_err(|e| e.wrap_msg(|m| format!("input {}: {m}", self.input.display())))?,
        };
        let mut bank = self.open_bank_in::<C>()?;
        let empty = DataFrame::empty_with_schema(&schema);
        if self.skip_learned {
            // What the run takes before its first row: a bank with no clock
            // to resume by is refused here too.
            let learned = bank
                .learned(self.clock_runs_on)
                .map_err(|e| polars_err!(ComputeError: "{}", e))?;
            learned.unlearned(&empty)?;
        }
        // The files the run writes, as it checks them before its first
        // row; the output's and the sidecar's writers make their temporaries
        // at the start, and the save its at the end (review P9).
        if let Some(p) = &self.save_state {
            check_writable("saving state", p)?;
        }
        if !self.no_output() && !is_stdio(&self.output) {
            check_writable("writing output", &self.output)?;
        }
        if let Some(p) = &self.closed_groups {
            check_writable("writing closed groups", p)?;
        }
        let out = augment(
            &mut bank,
            empty,
            self.predict,
            self.no_output(),
            InputRows::default(),
        )?;
        // And the output laid out as its writer lays it out: a flattened
        // name that is already a column passed the dry run, and the run then
        // failed on it (review P13).
        if !self.no_output() {
            let format = self
                .output_format()
                .map_err(|e| polars_err!(ComputeError: "{}", e))?;
            let who = format!("config: output \"{}\"", self.output.display());
            lay_out(out, format, self.output_layout, &who)?;
        }
        Ok(())
    }

    /// The bank this config starts from: loaded from `load_state`, or fresh.
    /// A file that cannot be read is an `IO` error; one that is not a bank
    /// this build loads, or whose specs are not the config's, is a
    /// `ComputeError` saying why (`Bank::load_bytes`).
    pub fn open_bank_in<C: crate::Codec>(&self) -> PolarsResult<Bank> {
        let mut bank = self.open_bank_state::<C>()?;
        bank.set_threads(self.threads)?;
        Ok(bank)
    }

    /// [`Self::open_bank_in`] before its pool is set.
    fn open_bank_state<C: crate::Codec>(&self) -> PolarsResult<Bank> {
        match &self.load_state {
            Some(p) => {
                let bytes = std::fs::read(p).map_err(|e| io_err("loading state", p, e))?;
                Bank::load_bytes_with_total_in::<C>(&bytes, Some(&self.specs), self.max_total_bytes)
                    .map_err(|e| {
                        // The bank's refusal names the state file; this names
                        // which one, in its place.
                        let e = e.to_string();
                        let body = e.strip_prefix("state file: ").unwrap_or(&e);
                        polars_err!(ComputeError: "state file \"{}\": {}", p.display(), body)
                    })
            }
            None => Bank::new_with_total(self.specs.clone(), self.max_total_bytes)
                .map_err(|e| polars_err!(ComputeError: "{}", e)),
        }
    }
}

/// Where a run's rows come from.
// One per run, so the variant sizes are irrelevant; `Input::Lazy(lf)` reads
// better than a `Box` at every call site.
#[allow(clippy::large_enum_variant)]
pub enum Input<'a> {
    /// A polars plan, read by the streaming engine in chunks of
    /// `chunk_size` rows: a scan, a query, an in-memory frame's `lazy()`.
    Lazy(LazyFrame),
    /// Frames the caller produces, in stream order and in whatever sizes it
    /// has them (`chunk_size` does not re-chunk them). `schema` is the frames'
    /// schema, for the output of a stream that turns out to have none. An
    /// error ends the run with that error. The iterator is pulled on the
    /// reader thread, so it must be `Send`; it is dropped there when the run
    /// ends, early or not.
    Batches {
        frames: Box<dyn Iterator<Item = PolarsResult<DataFrame>> + Send + 'a>,
        schema: Schema,
    },
}

/// Where a run's augmented frames go.
pub enum Output<'a> {
    /// A file in `format`, written through a temporary sibling that is
    /// renamed into place once the run has completed, so a run that fails
    /// leaves any previous output where it was; each struct column laid out
    /// as `layout` says.
    File {
        path: &'a Path,
        format: Format,
        layout: OutputLayout,
    },
    /// Each augmented frame, in stream order, on the calling thread. For a
    /// destination polars cannot write to: a database, a socket, a test.
    Batches(&'a mut dyn FnMut(DataFrame) -> PolarsResult<()>),
    /// Nowhere: the run's product is the state it saves, and the per-row
    /// output would be I/O nobody reads (docs/ENHANCEMENTS.md E50). An
    /// accumulator-only spec over a billion rows still emits `weight_sum` a row,
    /// which is 8 GB of file to write and delete.
    Discard,
}

/// The knobs of [`run`] that are not the source or the destination.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RunOptions {
    /// Rows per chunk. See [`RunConfig::chunk_size`].
    pub chunk_size: usize,
    /// Score instead of learn. See [`RunConfig::predict`].
    pub predict: bool,
    /// The run keeps no prediction (`--no-output`): `ModelBank.fit`'s run,
    /// which takes any embargo under a formula target (review R2, P4).
    pub learn_only: bool,
}

impl Default for RunOptions {
    fn default() -> Self {
        Self {
            chunk_size: default_chunk_size(),
            predict: false,
            learn_only: false,
        }
    }
}

/// Run a config end to end: scan `input`, run the bank, write `output`, save
/// the state. `progress` is called after each chunk with the running stats,
/// so the CLI can print without this crate knowing about stdout; an error
/// from it ends the run with that error (the output is not published).
///
/// # Errors
///
/// Before a row is read: `ComputeError` for a config [`RunConfig::validate`]
/// refuses or a bank [`Bank::new`] does; `PolarsError::IO` -- carrying the
/// `io::Error` under a message naming the path -- for a `load_state` that
/// cannot be read, and for a `save_state` whose directory is not there or
/// that is a directory itself, checked before the run because finding out
/// after it would leave the output written and the state lost (the output
/// and `closed_groups` paths are held to the same); `ComputeError` as `state file
/// "<path>": ...` for a `load_state` that is not a bank this build loads or
/// whose specs are not the config's. During the run (the scan is lazy):
/// polars' own error for `input` (a missing file is its `IO`, naming the
/// path; `keep_columns` naming a column it has not got is `ColumnNotFound`),
/// `PolarsError::IO` as `writing <output>: ...` for the output, and
/// [`Bank::fit_predict`]'s for the data. Whatever ends the run leaves the
/// previous `output` in place and `save_state` unwritten: the output (and any
/// `closed_groups` sidecar) is committed durably before the state is saved and
/// committed durably, as `PolarsError::IO` `saving state <path>: ...` if that
/// fails, so a crash or power loss never advances the state without durable
/// output.
pub fn run_config_in<C: crate::Codec>(
    cfg: &RunConfig,
    progress: impl FnMut(RunStats) -> PolarsResult<()>,
) -> PolarsResult<RunStats> {
    run_config_reported_in::<C>(cfg, progress).map(|(stats, _)| stats)
}

/// [`run_config_in`], with the run's closing lines on readiness
/// (docs/WARMUP-AND-CONVERGENCE.md §7.9; docs/PLAN.md task 116, H): one per
/// spec with something to say -- the groups whose last row was withheld,
/// counted by `withheld_reason`, and the groups whose smallest data share
/// is below 0.5 -- and none for a spec with neither. What the command line
/// prints after "wrote N rows".
///
/// # Errors
///
/// [`run_config_in`]'s.
pub fn run_config_reported_in<C: crate::Codec>(
    cfg: &RunConfig,
    progress: impl FnMut(RunStats) -> PolarsResult<()>,
) -> PolarsResult<(RunStats, Vec<String>)> {
    cfg.validate()
        .map_err(|e| polars_err!(ComputeError: "{}", e))?;
    let format = cfg
        .input_format()
        .map_err(|e| polars_err!(ComputeError: "{}", e))?;
    run_config_inner::<C>(
        cfg,
        || match format {
            Format::IpcStream => open_ipc_stream(&cfg.input, cfg.chunk_size),
            _ => Ok(Input::Lazy(format.scan(&cfg.input)?)),
        },
        progress,
    )
}

/// [`run_config_in`] over a source of the caller's choosing instead of the
/// config's `input` path: any `LazyFrame` -- a scan of something the config
/// cannot name, a query, an in-memory frame -- or frames the caller already
/// has. `keep_columns` still applies, to a plan as a `select` (so the scan
/// reads only those columns) and to frames one by one.
///
/// # Errors
///
/// [`run_config_in`]'s, with the source's own in place of the scan's.
pub fn run_config_on_in<C: crate::Codec>(
    cfg: &RunConfig,
    input: Input<'_>,
    progress: impl FnMut(RunStats) -> PolarsResult<()>,
) -> PolarsResult<RunStats> {
    run_config_on_reported_in::<C>(cfg, input, progress).map(|(stats, _)| stats)
}

/// [`run_config_on_in`], with [`run_config_reported_in`]'s closing lines.
///
/// # Errors
///
/// [`run_config_on_in`]'s.
pub fn run_config_on_reported_in<C: crate::Codec>(
    cfg: &RunConfig,
    input: Input<'_>,
    progress: impl FnMut(RunStats) -> PolarsResult<()>,
) -> PolarsResult<(RunStats, Vec<String>)> {
    run_config_inner::<C>(cfg, || Ok(input), progress)
}

/// Shared body of [`run_config_reported_in`] and [`run_config_on_reported_in`]:
/// validates paths and opens the bank before calling `open_input` so a bad
/// state or output path is refused before reading standard input.
fn run_config_inner<'a, C: crate::Codec>(
    cfg: &RunConfig,
    open_input: impl FnOnce() -> PolarsResult<Input<'a>>,
    progress: impl FnMut(RunStats) -> PolarsResult<()>,
) -> PolarsResult<(RunStats, Vec<String>)> {
    cfg.validate()
        .map_err(|e| polars_err!(ComputeError: "{}", e))?;
    // A run with no output has no format to work out (E50).
    let format = if cfg.no_output() {
        Format::Parquet
    } else {
        cfg.output_format()
            .map_err(|e| polars_err!(ComputeError: "{}", e))?
    };
    if let Some(p) = &cfg.save_state {
        check_writable("saving state", p)?;
    }
    // The output directory too, so an unwritable one is refused before the
    // bank learns a chunk rather than by the writer thread mid-run (review
    // 2026-09-18, minor). Skipped under `--no-output` and standard output.
    if !cfg.no_output() && !is_stdio(&cfg.output) {
        check_parent("writing output", &cfg.output)?;
    }
    let closed_target = cfg
        .closed_groups_target()
        .map_err(|e| polars_err!(ComputeError: "{}", e))?;
    if let Some((p, _)) = closed_target {
        check_parent("writing closed groups", p)?;
    }
    let mut bank = cfg.open_bank_in::<C>()?;
    // What the loaded state has learned, taken once before the first row,
    // so every chunk is filtered against the same positions.
    let learned = if cfg.skip_learned {
        Some(
            bank.learned(cfg.clock_runs_on)
                .map_err(|e| polars_err!(ComputeError: "{}", e))?,
        )
    } else {
        None
    };
    let input = match open_input()? {
        Input::Lazy(lf) => Input::Lazy(cfg.keep(lf)),
        Input::Batches { frames, schema } if cfg.keep_columns.is_empty() => {
            Input::Batches { frames, schema }
        }
        Input::Batches { frames, schema } => {
            let cols = cfg.keep_columns.clone();
            let schema = DataFrame::empty_with_schema(&schema)
                .select(cols.iter().map(String::as_str))?
                .schema()
                .as_ref()
                .clone();
            let frames =
                frames.map(move |r| r.and_then(|df| df.select(cols.iter().map(String::as_str))));
            Input::Batches {
                frames: Box::new(frames),
                schema,
            }
        }
    };
    let opts = RunOptions {
        chunk_size: cfg.chunk_size,
        predict: cfg.predict,
        learn_only: cfg.no_output(),
    };
    let out = if cfg.no_output() {
        Output::Discard
    } else {
        Output::File {
            path: &cfg.output,
            format,
            layout: cfg.output_layout,
        }
    };
    // The sidecar is written as the run goes -- drained after every chunk --
    // and published with the output, before the state, so a state file
    // always has the closed rows that go with it. A run in which nothing
    // closed writes an empty frame with the schema, as an empty output does.
    let mut last = LastReasons::default();
    // A closed group's row goes to the sidecar, or into the saved state; a
    // run with neither has no reader for it, and kept it in the bank to the
    // end of the stream.
    let discard_closed = closed_target.is_none() && cfg.save_state.is_none();
    let stats = run_with(
        &mut bank,
        input,
        out,
        closed_target,
        discard_closed,
        learned.as_ref(),
        Some(&mut last),
        opts,
        progress,
    )?;
    if let Some(p) = &cfg.save_state {
        bank.save_durable::<C>(p)
            .map_err(|e| io_err("saving state", p, e))?;
    }
    Ok((stats, readiness_lines(&bank, &last)))
}

/// The run's error when the writer thread went away mid-run; the writer's
/// own error replaces it on the way out.
const WRITER_STOPPED: &str = "the writer stopped";

/// The refusal of a `chunk_size` of 0, by the config's check and by a run
/// given one directly.
const CHUNK_SIZE_ZERO: &str =
    "config: chunk_size must be at least 1, but it is 0. Set chunk_size to 1 or more.";

/// Where an internal error sends its reader: the project's issues.
const ISSUES: &str = "https://github.com/rheon-dev/rheon/issues";

/// What the reader hands the run: frames in stream order, then how the
/// query ended.
enum Read {
    Chunk(DataFrame),
    End(PolarsResult<()>),
}

/// What the run hands the writer. A sender dropped without `End` is a run
/// that failed: the writer discards its temporary instead of publishing it.
enum Write_ {
    Chunk(DataFrame),
    End,
}

/// Stream `input` through `bank` and deliver the augmented frames -- the
/// input columns plus one struct column per spec -- to `output`. The bank is
/// left where the stream ended, so the caller can save it or keep feeding
/// it. `progress` is called after each chunk; an error from it ends the run.
///
/// The read and the write each run on a thread of their own, a chunk ahead
/// of and behind the bank; see the module docs.
///
/// # Errors
///
/// The source's, the bank's ([`Bank::fit_predict`] or [`Bank::predict`]),
/// the writer's (`PolarsError::IO` naming the file) or `progress`'s,
/// whichever comes first; the bank is left as it was after the last chunk
/// it accepted -- unless a window passed a refusing `window_budget`, which
/// is found as the rows go in and leaves the bank refusing to go on
/// ([`Bank::fit_predict`]) -- and a file output is not published. A
/// `closed_groups` sidecar is: the bank's closed groups are drained into it
/// as the run goes, so it is published with whatever it drained, complete
/// or not, and the bank's queue holds none of them.
pub fn run(
    bank: &mut Bank,
    input: Input<'_>,
    output: Output<'_>,
    opts: RunOptions,
    progress: impl FnMut(RunStats) -> PolarsResult<()>,
) -> PolarsResult<RunStats> {
    run_with(bank, input, output, None, false, None, None, opts, progress)
}

/// [`run`], with the bank's closed groups (E54) drained after every chunk
/// into `closed` -- a file, in its format -- written through the output's
/// atomic path and published by a run that reached its end, and by one that
/// failed after draining anything (the second review of 2026-09-15, F2). The
/// bank's queue is one chunk deep, where a drain after the last chunk held
/// every row that closed for the length of the run (review 2026-09-12, P5).
/// With `skip`, each chunk keeps only the rows the loaded state has not
/// learned before the bank sees it (`--skip-learned`, docs/PLAN.md task
/// 196), and a chunk with none left is not fed. With `last`, each chunk's
/// output notes each spec's groups' last `withheld_reason` for the run's
/// closing lines (docs/PLAN.md task 116, H). With `discard_closed`, the
/// closed groups no file and no state will carry are drained after every
/// chunk and dropped, rather than kept in the bank for nobody.
#[allow(clippy::too_many_arguments)]
fn run_with(
    bank: &mut Bank,
    input: Input<'_>,
    output: Output<'_>,
    closed: Option<(&Path, Format)>,
    discard_closed: bool,
    skip: Option<&Learned>,
    mut last: Option<&mut LastReasons>,
    opts: RunOptions,
    mut progress: impl FnMut(RunStats) -> PolarsResult<()>,
) -> PolarsResult<RunStats> {
    let chunk_size = NonZeroUsize::new(opts.chunk_size)
        .ok_or_else(|| polars_err!(ComputeError: "{}", CHUNK_SIZE_ZERO))?;
    // The schema of an empty output, when the source turns out to be empty
    // and no frame ever reaches the bank.
    let empty_input = match &input {
        Input::Lazy(lf) => Empty::Plan(Box::new(lf.clone().limit(0))),
        Input::Batches { schema, .. } => Empty::Frame(DataFrame::empty_with_schema(schema)),
    };
    // Where the run's time goes, to stderr under RHEON_TIMING=1: how
    // long this thread waited for the reader, spent in the bank, and waited
    // for the writer, and how long the writer was busy. The waits are the
    // pipeline's slack -- a run that waits on the reader is read-bound, one
    // that waits on the writer is write-bound (docs/records/PERFORMANCE-LOG.md §10).
    let timing = crate::timing::timing_on();
    let t_start = Instant::now();
    let mut t_read_wait = Duration::ZERO;
    let mut t_bank = Duration::ZERO;
    let mut t_deliver_wait = Duration::ZERO;

    std::thread::scope(|scope| {
        let (read_tx, read_rx) = sync_channel::<Read>(1);
        scope.spawn(move || match input {
            Input::Lazy(lf) => read_plan(lf, chunk_size, read_tx),
            Input::Batches { frames, .. } => read_frames(frames, read_tx),
        });

        let (write_tx, write_rx) = sync_channel::<Write_>(1);
        let discarding = matches!(output, Output::Discard);
        let (mut sink, writer) = match output {
            Output::File {
                path,
                format,
                layout,
            } => (
                None,
                Some(scope.spawn(move || {
                    let who = format!("config: output \"{}\"", path.display());
                    write_file(path, format, layout, write_rx, &who)
                })),
            ),
            Output::Batches(f) => (Some(f), None),
            // No writer thread and no sink: `deliver` drops the frame.
            Output::Discard => (None, None),
        };
        // The closed groups' writer, fed a drained frame after every chunk.
        let (closed_tx, closed_rx) = sync_channel::<Write_>(1);
        let closed_writer = closed.map(|(path, format)| {
            scope.spawn(move || {
                let who = format!("config: closed_groups \"{}\"", path.display());
                write_file(path, format, OutputLayout::Struct, closed_rx, &who)
            })
        });
        let mut closed_sent = false;
        // Hand a frame on, to the writer thread or the caller's callback.
        // A closed writer channel means the writer failed; its own error is
        // the one to report, and `join` below has it.
        let mut deliver = |df: DataFrame| -> PolarsResult<()> {
            match &mut sink {
                Some(f) => f(df),
                None if discarding => Ok(()),
                None => write_tx
                    .send(Write_::Chunk(df))
                    .map_err(|_| polars_err!(ComputeError: "{}", WRITER_STOPPED)),
            }
        };

        let mut stats = RunStats::default();
        let mut rows_read = 0usize;
        let run = || -> PolarsResult<()> {
            loop {
                let t = Instant::now();
                let msg = read_rx.recv();
                t_read_wait += t.elapsed();
                let chunk = match msg {
                    Ok(Read::Chunk(c)) => c,
                    Ok(Read::End(r)) => {
                        r?;
                        break;
                    }
                    // The reader thread is gone without a word: a panic.
                    Err(_) => polars_bail!(
                        ComputeError: "internal: the reader thread stopped without an error, \
                         which is a defect in rheon. Open an issue at {ISSUES} with this \
                         message."
                    ),
                };
                // The input's rows before this chunk, so an error names the
                // input's row (task 120): the rows read, which under `skip`
                // are more than the rows fed, and each kept row is named by
                // its own place among them (review P12).
                let read_before = rows_read;
                rows_read += chunk.height();
                let (chunk, rows) = match skip {
                    Some(learned) => {
                        let mask = learned.unlearned(&chunk)?;
                        let kept = chunk.filter(&mask)?;
                        if kept.height() == 0 {
                            continue;
                        }
                        let places: Vec<usize> = mask
                            .iter()
                            .enumerate()
                            .filter(|(_, m)| *m == Some(true))
                            .map(|(i, _)| read_before + i)
                            .collect();
                        (kept, InputRows::kept(places))
                    }
                    None => (chunk, InputRows::from_base(read_before)),
                };
                let height = chunk.height();
                let t = Instant::now();
                let queued = bank.closed_queued();
                let out = augment(bank, chunk, opts.predict, opts.learn_only, rows)?;
                if let Some(last) = last.as_deref_mut() {
                    last.note(bank.specs(), &out)?;
                    last.forget_closed(bank, queued);
                }
                t_bank += t.elapsed();
                let t = Instant::now();
                deliver(out)?;
                t_deliver_wait += t.elapsed();
                if discard_closed && bank.closed_queued() > 0 {
                    // Nobody reads them: no sidecar and no state to save
                    // them with (review P8's pile, on the command line).
                    bank.closed_groups(None, true)
                        .map_err(|e| polars_err!(ComputeError: "{}", e))?;
                }
                if closed_writer.is_some() {
                    let rows = bank
                        .closed_groups(None, true)
                        .map_err(|e| polars_err!(ComputeError: "{}", e))?;
                    if rows.height() > 0 {
                        closed_tx
                            .send(Write_::Chunk(rows))
                            .map_err(|_| polars_err!(ComputeError: "{}", WRITER_STOPPED))?;
                        closed_sent = true;
                    }
                }
                stats.rows += height;
                stats.chunks += 1;
                progress(stats)?;
            }
            if stats.chunks == 0 && !discarding {
                // Empty input: still produce a valid, empty output with the
                // right schema. Nothing to do when there is no output --
                // collecting the plan only to drop it would be a read of the
                // source for no one.
                let empty = match empty_input {
                    Empty::Plan(lf) => lf.collect()?,
                    Empty::Frame(df) => df,
                };
                deliver(augment(
                    bank,
                    empty,
                    opts.predict,
                    opts.learn_only,
                    InputRows::default(),
                )?)?;
            }
            if closed_writer.is_some() && !closed_sent {
                // Nothing closed: the empty frame with the schema, as an
                // empty output has.
                let rows = bank
                    .closed_groups(None, true)
                    .map_err(|e| polars_err!(ComputeError: "{}", e))?;
                closed_tx
                    .send(Write_::Chunk(rows))
                    .map_err(|_| polars_err!(ComputeError: "{}", WRITER_STOPPED))?;
            }
            Ok(())
        };
        let result = run();
        // Dropping the receiver is what stops a reader still at work: its
        // next `send` fails and the query is told to stop.
        drop(read_rx);
        // The closed groups' file goes the output's way: published by a run
        // that got here in full, discarded by one that did not. Its own
        // failure, when that is what stopped the run, is the one to report.
        if let Some(w) = closed_writer {
            // Published by a run that got here in full, and by one that did
            // not when it drained anything: a drained row has left the bank,
            // and the file is the only place it is -- what
            // `fit_predict_batches` does on a `break` or an error (the second
            // review of 2026-09-15, F2). The output keeps its whole-run rule
            // below.
            if result.is_ok() || closed_sent {
                let _ = closed_tx.send(Write_::End);
            }
            drop(closed_tx);
            let written = w.join().expect("the closed-groups writer thread panicked");
            match (&result, written) {
                (Ok(()), Err(e)) => return Err(e),
                (Err(e), Err(we)) if e.to_string() == WRITER_STOPPED => return Err(we),
                _ => {}
            }
        }
        let t_writer = match (result, writer) {
            (Ok(()), Some(w)) => {
                // Only a run that got here in full publishes the output.
                let _ = write_tx.send(Write_::End);
                drop(write_tx);
                w.join().expect("the writer thread panicked")?
            }
            (Err(e), Some(w)) => {
                drop(write_tx);
                // The writer's failure, if that is what stopped the run, is
                // the one to report; otherwise the run's own.
                match w.join().expect("the writer thread panicked") {
                    Err(we) if e.to_string() == WRITER_STOPPED => return Err(we),
                    _ => return Err(e),
                }
            }
            (r, None) => {
                r?;
                Duration::ZERO
            }
        };
        if timing {
            eprintln!(
                "RHEON_TIMING run rows={} chunks={} read_wait={:.2}s bank={:.2}s \
                 write_wait={:.2}s writer_busy={:.2}s total={:.2}s",
                stats.rows,
                stats.chunks,
                t_read_wait.as_secs_f64(),
                t_bank.as_secs_f64(),
                t_deliver_wait.as_secs_f64(),
                t_writer.as_secs_f64(),
                t_start.elapsed().as_secs_f64(),
            );
        }
        Ok(stats)
    })
}

/// Each spec's open groups' last `withheld_reason` in the run, as the
/// output carried it (docs/PLAN.md task 116, H): the summary keeps no
/// reason per group, so the runner reads it off each chunk it writes,
/// `O(open groups)`. A group's entry goes when it closes
/// ([`Self::forget_closed`]): kept, the map grew by a group for every group
/// a `group_close` run ever closed, about 190 bytes each, so the memory of
/// a stream of many groups grew with the stream (review P5).
#[derive(Debug, Default)]
struct LastReasons(Vec<std::collections::HashMap<GroupKey, Option<String>>>);

impl LastReasons {
    /// Note `out`'s rows, the bank's columns among them, in row order: a
    /// group's last row in the chunk is the one kept. A spec writes its
    /// first instance's `withheld_reason` first; a group is its key as the
    /// bank keys it, the null key apart from every text, and a spec without
    /// a group one key, [`GroupKey::ungrouped`].
    fn note(&mut self, specs: &[Spec], out: &DataFrame) -> PolarsResult<()> {
        if self.0.len() != specs.len() {
            self.0.resize_with(specs.len(), Default::default);
        }
        for (si, spec) in specs.iter().enumerate() {
            let Some(col) = out.column(&spec.name).ok() else {
                continue;
            };
            let Ok(st) = col.struct_() else {
                continue;
            };
            let Some(field) = st
                .fields_as_series()
                .into_iter()
                .find(|f| f.name().starts_with("withheld_reason"))
            else {
                continue;
            };
            let reasons = field.cast(&DataType::String)?;
            let reasons = reasons.str()?;
            // A row the spec skipped (a feature not usable: no prediction,
            // no reason, no `weight_sum`) says nothing of the group's
            // readiness, and as its last row it erased the reason the row
            // before it was withheld for (review 2026-11-23, CLI-3). A row of
            // weight 0 is predicted, with a `weight_sum`, and is noted.
            let skipped = st
                .fields_as_series()
                .into_iter()
                .find(|f| f.name().starts_with("weight_sum"))
                .map(|w| w.is_null());
            let skipped = |i: usize| skipped.as_ref().is_some_and(|m| m.get(i) == Some(true));
            // The key's text as the bank reads it: a zoned Datetime's is its
            // instant in UTC, which a plain cast to String could not write
            // in this build (review P3).
            let keys = match &spec.group {
                Some(g) => Some(crate::arrow::key_text(
                    out.column(g)?.as_materialized_series(),
                )?),
                None => None,
            };
            let keys = keys.as_ref().map(|k| k.str()).transpose()?;
            let map = &mut self.0[si];
            let mut seen = std::collections::HashSet::new();
            for i in (0..out.height()).rev() {
                let key = match keys {
                    Some(k) => k.get(i),
                    None => Some(""),
                };
                if skipped(i) {
                    continue;
                }
                if seen.insert(key) {
                    map.insert(
                        GroupKey(key.map(str::to_string)),
                        reasons.get(i).map(str::to_string),
                    );
                }
            }
        }
        Ok(())
    }

    /// Drop the entry of each group the bank closed since its queue held
    /// `queued` rows and holds no stream for now -- a session's close that
    /// the same chunk reopened keeps its group, and its entry.
    fn forget_closed(&mut self, bank: &Bank, queued: usize) {
        for (si, key) in bank.closed_keys_from(queued) {
            if let Some(map) = self.0.get_mut(si)
                && !bank.has_group(si, key)
            {
                map.remove(key);
            }
        }
    }
}

/// The run's closing lines (docs/WARMUP-AND-CONVERGENCE.md §7.9): per spec,
/// the groups whose last row in the run was withheld, counted by reason, and
/// the groups whose smallest data share (`support_coef_min` in the summary)
/// is below 0.5; nothing for a spec with neither.
fn readiness_lines(bank: &Bank, last: &LastReasons) -> Vec<String> {
    let groups = |n: usize| if n == 1 { "group" } else { "groups" };
    let mut lines = Vec::new();
    for (si, spec) in bank.specs().iter().enumerate() {
        let mut by_reason = std::collections::BTreeMap::<&str, usize>::new();
        if let Some(map) = last.0.get(si) {
            for reason in map.values().flatten() {
                *by_reason.entry(reason.as_str()).or_default() += 1;
            }
        }
        let low = bank
            .summary(si, None)
            .ok()
            .and_then(|df| {
                let c = df.column("support_coef_min").ok()?.f64().ok()?.clone();
                Some(c.iter().flatten().filter(|v| *v < 0.5).count())
            })
            .unwrap_or(0);
        let mut parts = Vec::new();
        if !by_reason.is_empty() {
            let n: usize = by_reason.values().sum();
            let each: Vec<String> = by_reason.iter().map(|(r, c)| format!("{r} {c}")).collect();
            parts.push(format!(
                "{n} {} whose last row was withheld ({})",
                groups(n),
                each.join(", ")
            ));
        }
        if low > 0 {
            parts.push(format!("{low} {} with support_coef_min < 0.5", groups(low)));
        }
        if !parts.is_empty() {
            lines.push(format!("spec {:?}: {}", spec.name, parts.join("; ")));
        }
    }
    lines
}

/// The bank's columns appended to `chunk`, aligned for the writers, which
/// walk the columns' chunks in lockstep: an input frame that spans a
/// row-group boundary arrives as several arrow chunks per column, and the
/// bank's columns are one chunk each.
fn augment(
    bank: &mut Bank,
    chunk: DataFrame,
    predict: bool,
    learn_only: bool,
    rows: InputRows,
) -> PolarsResult<DataFrame> {
    let cols = if predict {
        bank.predict_rows(&chunk, rows)?
    } else {
        // A run with no output keeps no prediction: `ModelBank.fit`'s
        // run, which takes any embargo (review R2, P4).
        bank.fit_predict_rows(&chunk, rows, learn_only)?
    };
    // A readiness notice is a line on stderr, once per (spec, group,
    // instance) -- under `group_close = "session"` once per span, which it
    // names -- as the Python layer warns once (docs/WARMUP-AND-CONVERGENCE.md
    // §3): a coefficient more ridge than data, or a noise gate that cannot
    // be met. Led as the command line leads every other warning.
    for notice in bank.take_notices() {
        eprintln!("rheon: warning: {notice}");
    }
    let mut out = with_columns(chunk, cols)?;
    out.align_chunks_par();
    Ok(out)
}

/// `frame` with each of `cols` added in turn, as `DataFrame::with_column`
/// adds one -- a column of a name the frame has replaces it where it
/// stands, any other goes after the last, a unit-length column is
/// broadcast, and a frame of no columns and no rows takes the first
/// column's height -- in one pass over the names. Called once a column,
/// `with_column` looks the name up through the frame's cached schema, which
/// the insert before it dropped, so each spec's struct column rebuilt the
/// schema of every column before it, copying their fields: a call cost
/// O(specs²), 24,770 allocations at 128 specs.
fn with_columns(frame: DataFrame, cols: Vec<Column>) -> PolarsResult<DataFrame> {
    let mut height = frame.height();
    let mut columns = frame.into_columns();
    let mut at: PlHashMap<PlSmallStr, usize> = columns
        .iter()
        .enumerate()
        .map(|(i, c)| (c.name().clone(), i))
        .collect();
    for mut column in cols {
        if columns.is_empty() && height == 0 {
            height = column.len();
        }
        if column.len() != height && column.len() == 1 {
            column = column.new_from_index(0, height);
        }
        // Polars' own text for the refusal, word for word: this stands in for
        // `DataFrame::with_column`, and its test holds the two errors equal.
        polars_ensure!(
            column.len() == height,
            ShapeMismatch: "unable to add a column of length {} to a DataFrame of height {}",
            column.len(), height,
        );
        match at.get(column.name()) {
            Some(&i) => columns[i] = column,
            None => {
                at.insert(column.name().clone(), columns.len());
                columns.push(column);
            }
        }
    }
    DataFrame::new(height, columns)
}

/// The empty output's schema, when no frame ever reaches the bank: a plan
/// to collect, or a frame already made.
enum Empty {
    Plan(Box<LazyFrame>),
    Frame(DataFrame),
}

/// Stage 1, for a plan: run `input` on the streaming engine, handing over
/// every `chunk_size` rows in order. Blocks while the engine works, so it
/// gets a thread of its own.
fn read_plan(input: LazyFrame, chunk_size: NonZeroUsize, tx: SyncSender<Read>) {
    let chunks = tx.clone();
    let callback = PlanCallback::new(move |df: DataFrame| {
        // A closed channel is the run giving up; `true` tells the engine to
        // stop.
        Ok(chunks.send(Read::Chunk(df)).is_err())
    });
    let result = input
        .sink_batches(callback, true, Some(chunk_size))
        .and_then(|lf| lf.collect_with_engine(Engine::Streaming))
        .map(|_| ());
    let _ = tx.send(Read::End(result));
}

/// Stage 1, for frames the caller produces: pull them in order until the
/// iterator ends or fails. A closed channel is the run giving up, and the
/// iterator is dropped without being drained.
fn read_frames(
    frames: Box<dyn Iterator<Item = PolarsResult<DataFrame>> + Send + '_>,
    tx: SyncSender<Read>,
) {
    for frame in frames {
        let end = match frame {
            Ok(df) => {
                if tx.send(Read::Chunk(df)).is_err() {
                    return;
                }
                continue;
            }
            Err(e) => Err(e),
        };
        let _ = tx.send(Read::End(end));
        return;
    }
    let _ = tx.send(Read::End(Ok(())));
}

/// `df` written to `path` in `format` as the runner writes a file: through
/// its writer -- a CSV's lists as JSON text ([`csv_flat`]) -- and a
/// temporary renamed into place, so the file is the runner's to the byte.
/// What Python's surfaces write a closed-groups CSV with, so theirs is the
/// CLI's.
///
/// # Errors
///
/// The writer's: `IO` naming the file, or [`csv_flat`]'s refusal of a
/// column CSV cannot carry.
pub fn write_frame(path: &Path, format: Format, df: DataFrame, who: &str) -> PolarsResult<()> {
    let (tx, rx) = sync_channel::<Write_>(2);
    // Both fit in the channel, so neither send waits for the writer.
    tx.send(Write_::Chunk(df))
        .and_then(|()| tx.send(Write_::End))
        .map_err(|_| {
            polars_err!(ComputeError: "internal: the writer's channel closed, which is a defect \
             in rheon. Open an issue at {ISSUES} with this message.")
        })?;
    drop(tx);
    write_file(path, format, OutputLayout::Struct, rx, who).map(|_| ())
}

/// A config's `threads`, read from any value so that what is no count --
/// a negative or fractional number, a word, a bool -- is refused in
/// [`crate::threads_refusal`]'s words, as 0 is ([`RunConfig::validate`])
/// and as Python's surfaces refuse it, and not as serde's "expected usize"
/// (task 269, D-5). Null, which JSON can give, is no count given.
fn threads_count<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<usize>, D::Error> {
    use serde::de::Error;
    struct Count;
    impl<'de> serde::de::Visitor<'de> for Count {
        type Value = Option<usize>;
        fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str("a number of threads, an integer of 1 or more")
        }
        fn visit_u64<E: Error>(self, v: u64) -> Result<Self::Value, E> {
            usize::try_from(v)
                .map(Some)
                .map_err(|_| E::custom(crate::threads_refusal(&v.to_string())))
        }
        fn visit_i64<E: Error>(self, v: i64) -> Result<Self::Value, E> {
            match u64::try_from(v) {
                Ok(v) => self.visit_u64(v),
                Err(_) => Err(E::custom(crate::threads_refusal(&v.to_string()))),
            }
        }
        fn visit_f64<E: Error>(self, v: f64) -> Result<Self::Value, E> {
            Err(E::custom(crate::threads_refusal(&format!("{v:?}"))))
        }
        fn visit_bool<E: Error>(self, v: bool) -> Result<Self::Value, E> {
            Err(E::custom(crate::threads_refusal(&v.to_string())))
        }
        fn visit_str<E: Error>(self, v: &str) -> Result<Self::Value, E> {
            Err(E::custom(crate::threads_refusal(&format!("{v:?}"))))
        }
        fn visit_unit<E: Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }
        fn visit_none<E: Error>(self) -> Result<Self::Value, E> {
            Ok(None)
        }
        fn visit_some<D2: serde::Deserializer<'de>>(self, d: D2) -> Result<Self::Value, D2::Error> {
            d.deserialize_any(self)
        }
    }
    d.deserialize_any(Count)
}

/// Arrow IPC continuation marker preceding each encapsulated message.
const IPC_CONTINUATION: [u8; 4] = [0xff; 4];

/// Maximum bytes reserved per incremental step when reading an IPC message
/// from a stream, so a corrupt length prefix never forces a gigabyte
/// allocation before EOF is detected.
const IPC_READ_STEP: usize = 1024 * 1024;

/// Buffer capacity for streaming reads and writes (standard input, standard
/// output, and IPC stream files).
const STREAM_BUF_CAP: usize = 64 * 1024;

/// Read `len` bytes into `buf` from `reader` in bounded reservation steps.
fn read_ipc_bytes(
    reader: &mut impl IoRead,
    len: usize,
    buf: &mut Vec<u8>,
    who: &str,
) -> PolarsResult<()> {
    buf.clear();
    while buf.len() < len {
        let want = (len - buf.len()).min(IPC_READ_STEP);
        let start = buf.len();
        buf.try_reserve(want).map_err(|_| {
            polars_err!(
                ComputeError: "{who}: Arrow IPC stream message length ({len} bytes) could not be \
                 allocated. Check that the input is a valid Arrow IPC stream."
            )
        })?;
        buf.resize(start + want, 0);
        let mut filled = 0;
        while filled < want {
            match reader.read(&mut buf[start + filled..start + want]) {
                Ok(0) => {
                    buf.truncate(start + filled);
                    polars_bail!(
                        ComputeError: "{who}: Arrow IPC stream ended early after {} of {len} \
                         bytes. Send a complete Arrow IPC stream.",
                        buf.len()
                    );
                }
                Ok(n) => filled += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(PolarsError::from(e)),
            }
        }
    }
    Ok(())
}

/// Read up to 4 bytes at a message boundary: `Ok(None)` on clean EOF at byte
/// 0, `Ok(Some(bytes))` on 4 bytes, or a truncation error on 1..=3 bytes.
fn read_optional_four_bytes(reader: &mut impl IoRead, who: &str) -> PolarsResult<Option<[u8; 4]>> {
    let mut out = [0u8; 4];
    let mut got = 0;
    while got < 4 {
        match reader.read(&mut out[got..]) {
            Ok(0) if got == 0 => return Ok(None),
            Ok(0) => polars_bail!(
                ComputeError: "{who}: Arrow IPC stream ended inside a message header ({got} of 4 \
                 bytes). Send a complete Arrow IPC stream."
            ),
            Ok(n) => got += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(PolarsError::from(e)),
        }
    }
    Ok(Some(out))
}

/// Read exactly 4 bytes, refusing EOF with an actionable message.
fn read_four_bytes(reader: &mut impl IoRead, who: &str) -> PolarsResult<[u8; 4]> {
    match read_optional_four_bytes(reader, who)? {
        Some(b) => Ok(b),
        None => polars_bail!(
            ComputeError: "{who}: Arrow IPC stream ended before its message length. Send a \
             complete Arrow IPC stream."
        ),
    }
}

/// Read the leading schema message of an Arrow IPC stream without requiring
/// `Seek` or trusting an arbitrary length prefix to allocate gigabytes.
fn read_ipc_stream_metadata(
    reader: &mut impl IoRead,
    who: &str,
) -> PolarsResult<polars_arrow::io::ipc::read::StreamMetadata> {
    let prefix = match read_optional_four_bytes(reader, who)? {
        Some(b) => b,
        None => polars_bail!(
            ComputeError: "{who}: Arrow IPC stream is empty and holds no schema. Write an Arrow \
             IPC stream beginning with a schema message."
        ),
    };
    if prefix == *b"PAR1" {
        polars_bail!(
            ComputeError: "{who}: input starts with Parquet magic bytes, not an Arrow IPC stream. \
             Send an Arrow IPC stream, or read the Parquet file by path."
        );
    }
    if prefix == *b"ARRO" {
        polars_bail!(
            ComputeError: "{who}: input starts with Arrow IPC file magic bytes, not an Arrow IPC \
             stream. Write it in Arrow IPC stream format, or read the file with --input-format \
             ipc."
        );
    }
    let len_bytes = if prefix == IPC_CONTINUATION {
        read_four_bytes(reader, who)?
    } else {
        prefix
    };
    let meta_len = i32::from_le_bytes(len_bytes);
    if meta_len <= 0 {
        polars_bail!(
            ComputeError: "{who}: Arrow IPC stream schema length is {meta_len}, which is not \
             positive. Send a valid Arrow IPC stream."
        );
    }
    let mut meta_buf = Vec::new();
    read_ipc_bytes(reader, meta_len as usize, &mut meta_buf, who)?;
    let mut framed = Vec::with_capacity(8 + meta_buf.len());
    framed.extend_from_slice(&IPC_CONTINUATION);
    framed.extend_from_slice(&len_bytes);
    framed.extend_from_slice(&meta_buf);
    polars_arrow::io::ipc::read::read_stream_metadata(&mut Cursor::new(&framed)).map_err(|e| {
        polars_err!(
            ComputeError: "{who}: invalid Arrow IPC stream schema ({e}). Send a valid Arrow IPC \
             stream."
        )
    })
}

/// Read only the schema message of an Arrow IPC stream file (for `--dry-run`).
fn read_ipc_stream_file_schema(path: &Path) -> PolarsResult<Schema> {
    let file = File::open(path).map_err(|e| io_err("reading", path, e))?;
    let mut reader = BufReader::with_capacity(STREAM_BUF_CAP, file);
    let who = format!("input \"{}\"", path.display());
    let meta = read_ipc_stream_metadata(&mut reader, &who)?;
    Ok(Schema::from_arrow_schema(&meta.schema))
}

/// Convert a decoded Arrow record batch into a Polars `DataFrame`.
fn record_batch_to_df(rb: polars_arrow::record_batch::RecordBatch) -> PolarsResult<DataFrame> {
    let height = rb.height();
    let (schema, arrays) = rb.into_schema_and_arrays();
    let columns: Vec<Column> = arrays
        .into_iter()
        .zip(schema.iter())
        .map(|(arr, (name, field))| {
            // SAFETY: `read_record_batch` built each array to match `field.dtype()`.
            let s = unsafe {
                Series::_try_from_arrow_unchecked_with_md(
                    name.clone(),
                    vec![arr],
                    field.dtype(),
                    field.metadata.as_deref(),
                )
            }?;
            Ok(s.into_column())
        })
        .collect::<PolarsResult<_>>()?;
    DataFrame::new(height, columns)
}

/// Streaming Arrow IPC batch iterator over any `Read` (including non-seekable
/// standard input): buffers one IPC message at a time, slices any batch larger
/// than `chunk_size` zero-copy, and forwards smaller batches immediately with
/// no cross-batch buffering.
struct IpcStreamBatchIter<R: IoRead> {
    reader: R,
    metadata: polars_arrow::io::ipc::read::StreamMetadata,
    dictionaries: polars_arrow::io::ipc::read::Dictionaries,
    message_buf: Vec<u8>,
    body_buf: Vec<u8>,
    scratch: Vec<u8>,
    pending: Option<(DataFrame, usize)>,
    chunk_size: usize,
    who: String,
    finished: bool,
}

impl<R: IoRead> IpcStreamBatchIter<R> {
    fn open(mut reader: R, chunk_size: usize, who: String) -> PolarsResult<(Self, Schema)> {
        let metadata = read_ipc_stream_metadata(&mut reader, &who)?;
        let schema = Schema::from_arrow_schema(&metadata.schema);
        let iter = Self {
            reader,
            metadata,
            dictionaries: Default::default(),
            message_buf: Vec::new(),
            body_buf: Vec::new(),
            scratch: Vec::new(),
            pending: None,
            chunk_size: chunk_size.max(1),
            who,
            finished: false,
        };
        Ok((iter, schema))
    }

    fn next_batch(&mut self) -> PolarsResult<Option<DataFrame>> {
        use polars_arrow::io::ipc::format::ipc::{
            MessageHeaderRef, MessageRef, planus::ReadAsRoot,
        };
        use polars_arrow::io::ipc::read::common::{read_dictionary, read_record_batch};

        if let Some((df, offset)) = &mut self.pending {
            let take = (df.height() - *offset).min(self.chunk_size);
            let slice = df.slice(*offset as i64, take);
            *offset += take;
            if *offset >= df.height() {
                self.pending = None;
            }
            return Ok(Some(slice));
        }
        if self.finished {
            return Ok(None);
        }
        let who = &self.who;
        loop {
            let Some(prefix) = read_optional_four_bytes(&mut self.reader, who)? else {
                self.finished = true;
                return Ok(None);
            };
            let len_bytes = if prefix == IPC_CONTINUATION {
                read_four_bytes(&mut self.reader, who)?
            } else {
                prefix
            };
            let meta_len = i32::from_le_bytes(len_bytes);
            if meta_len < 0 {
                polars_bail!(
                    ComputeError: "{who}: Arrow IPC stream message length is {meta_len}, which is \
                     negative. Send a valid Arrow IPC stream."
                );
            }
            if meta_len == 0 {
                self.finished = true;
                return Ok(None);
            }
            read_ipc_bytes(
                &mut self.reader,
                meta_len as usize,
                &mut self.message_buf,
                who,
            )?;
            let message = MessageRef::read_as_root(&self.message_buf).map_err(|e| {
                polars_err!(
                    ComputeError: "{who}: invalid Arrow IPC message ({e}). Send a valid Arrow IPC \
                     stream."
                )
            })?;
            let header = message
                .header()
                .map_err(|e| {
                    polars_err!(
                        ComputeError: "{who}: invalid Arrow IPC header ({e}). Send a valid Arrow \
                         IPC stream."
                    )
                })?
                .ok_or_else(|| {
                    polars_err!(
                        ComputeError: "{who}: Arrow IPC message is missing its header. Send a \
                         valid Arrow IPC stream."
                    )
                })?;
            let body_len: usize = message
                .body_length()
                .map_err(|e| {
                    polars_err!(
                        ComputeError: "{who}: invalid Arrow IPC body length ({e}). Send a valid \
                         Arrow IPC stream."
                    )
                })?
                .try_into()
                .map_err(|_| {
                    polars_err!(
                        ComputeError: "{who}: Arrow IPC body length is negative. Send a valid \
                         Arrow IPC stream."
                    )
                })?;
            read_ipc_bytes(&mut self.reader, body_len, &mut self.body_buf, who)?;
            let mut body = Cursor::new(&self.body_buf[..]);
            let checked = polars_utils::bool::UnsafeBool::default();
            match header {
                MessageHeaderRef::DictionaryBatch(batch) => {
                    read_dictionary(
                        batch,
                        &self.metadata.schema,
                        &self.metadata.ipc_schema,
                        &mut self.dictionaries,
                        &mut body,
                        0,
                        &mut self.scratch,
                        checked,
                    )
                    .map_err(|e| {
                        polars_err!(
                            ComputeError: "{who}: invalid Arrow IPC dictionary batch ({e}). Send \
                             a valid Arrow IPC stream."
                        )
                    })?;
                }
                MessageHeaderRef::RecordBatch(batch) => {
                    let rb = read_record_batch(
                        batch,
                        &self.metadata.schema,
                        &self.metadata.ipc_schema,
                        None,
                        None,
                        &self.dictionaries,
                        self.metadata.version,
                        &mut body,
                        0,
                        &mut self.scratch,
                        checked,
                    )
                    .map_err(|e| {
                        polars_err!(
                            ComputeError: "{who}: invalid Arrow IPC record batch ({e}). Send a \
                             valid Arrow IPC stream."
                        )
                    })?;
                    if rb.is_empty() {
                        continue;
                    }
                    let df = record_batch_to_df(rb)?;
                    if df.height() > self.chunk_size {
                        let first = df.slice(0, self.chunk_size);
                        self.pending = Some((df, self.chunk_size));
                        return Ok(Some(first));
                    }
                    return Ok(Some(df));
                }
                _ => polars_bail!(
                    ComputeError: "{who}: Arrow IPC stream carries an unexpected message kind. \
                     Send a valid Arrow IPC stream."
                ),
            }
        }
    }
}

impl<R: IoRead> Iterator for IpcStreamBatchIter<R> {
    type Item = PolarsResult<DataFrame>;

    fn next(&mut self) -> Option<Self::Item> {
        self.next_batch().transpose()
    }
}

/// Open an Arrow IPC stream from standard input (`-`) or a local file as a
/// streaming [`Input::Batches`].
fn open_ipc_stream(path: &Path, chunk_size: usize) -> PolarsResult<Input<'static>> {
    let who = format!("input \"{}\"", path.display());
    if is_stdio(path) {
        let reader = BufReader::with_capacity(STREAM_BUF_CAP, std::io::stdin());
        let (iter, schema) = IpcStreamBatchIter::open(reader, chunk_size, who)?;
        Ok(Input::Batches {
            frames: Box::new(iter),
            schema,
        })
    } else {
        let file = File::open(path).map_err(|e| io_err("reading", path, e))?;
        let reader = BufReader::with_capacity(STREAM_BUF_CAP, file);
        let (iter, schema) = IpcStreamBatchIter::open(reader, chunk_size, who)?;
        Ok(Input::Batches {
            frames: Box::new(iter),
            schema,
        })
    }
}

/// Shared handle to a single-thread `BufWriter<W>`, so streaming writers
/// (`StreamWriter`, CSV, NDJSON) can flush after each chunk without breaking
/// ownership of the writer.
struct SharedWriter<W: Write>(Rc<Mutex<BufWriter<W>>>);

impl<W: Write> Write for SharedWriter<W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).write(buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).flush()
    }
}

/// Stage 3: write the frames to `path` (or standard output when `path` is `-`)
/// in `format`. For a file, writes through a temporary that is renamed into
/// place on `End`; a sender that goes away without `End` is a failed run, and
/// the temporary is removed instead. For standard output, flushes after every
/// chunk so downstream consumers receive batches immediately. Returns the time
/// spent writing, for the timing line.
fn write_file(
    path: &Path,
    format: Format,
    layout: OutputLayout,
    rx: Receiver<Write_>,
    who: &str,
) -> PolarsResult<Duration> {
    let res = if is_stdio(path) {
        let stdout = std::io::stdout().lock();
        write_frames_to(stdout, format, layout, rx, who, true).map(|(busy, _)| busy)
    } else {
        write_frames_file(path, format, layout, rx, who)
    };
    res.map_err(|e| match e {
        // Polars' writers report the filesystem without the file; name it.
        PolarsError::IO { error, msg } => {
            let inner = msg.map_or_else(|| error.to_string(), |m| m.to_string());
            PolarsError::IO {
                error,
                msg: Some(format!("writing {}: {inner}", path.display()).into()),
            }
        }
        e => e,
    })
}

fn write_frames_file(
    path: &Path,
    format: Format,
    layout: OutputLayout,
    rx: Receiver<Write_>,
    who: &str,
) -> PolarsResult<Duration> {
    let (file, pending) = AtomicFile::create(path)?;
    let (mut busy, complete) = write_frames_to(file, format, layout, rx, who, false)?;
    if complete {
        let t = Instant::now();
        // The output is complete, footer and all, and its handle is closed;
        // publish it durably before any `--save-state` commit runs.
        pending.commit_durable()?;
        busy += t.elapsed();
    }
    Ok(busy)
}

fn write_frames_to<W: Write>(
    raw: W,
    format: Format,
    layout: OutputLayout,
    rx: Receiver<Write_>,
    who: &str,
    flush_each: bool,
) -> PolarsResult<(Duration, bool)> {
    // Each frame as the layout and the format have it, before the writer
    // sees it.
    let laid_out = |df: DataFrame| lay_out(df, format, layout, who);
    let buf = Rc::new(Mutex::new(BufWriter::with_capacity(STREAM_BUF_CAP, raw)));
    let flush_buf = || buf.lock().unwrap_or_else(|e| e.into_inner()).flush();
    let mut busy = Duration::ZERO;
    // The run always sends a frame before `End` -- an empty one for an empty
    // source -- so the first message is what the writer is opened on.
    let first = match rx.recv() {
        Ok(Write_::Chunk(df)) => laid_out(df)?,
        Ok(Write_::End) => polars_bail!(
            ComputeError: "internal: a run with no frames, which is a defect in rheon. \
             Open an issue at {ISSUES} with this message."
        ),
        Err(_) => return Ok((busy, false)),
    };
    let t = Instant::now();
    let mut writer = FormatWriter::open(format, SharedWriter(Rc::clone(&buf)), &first)?;
    writer.write(&first)?;
    if flush_each {
        flush_buf()?;
    }
    busy += t.elapsed();
    let mut complete = false;
    for msg in rx {
        match msg {
            Write_::Chunk(df) => {
                let t = Instant::now();
                writer.write(&laid_out(df)?)?;
                if flush_each {
                    flush_buf()?;
                }
                busy += t.elapsed();
            }
            Write_::End => {
                complete = true;
                break;
            }
        }
    }
    if !complete {
        return Ok((busy, false));
    }
    let t = Instant::now();
    writer.finish()?;
    flush_buf()?;
    busy += t.elapsed();
    Ok((busy, true))
}

/// One of polars' batched writers, over the runner's sink.
enum FormatWriter<W: Write> {
    Parquet(Box<ParquetSink<W>>),
    Ipc(polars::io::ipc::BatchedWriter<W>),
    /// Streaming Arrow IPC (`CompatLevel::oldest()`, so strings and enum
    /// dictionaries emit `LargeUtf8` rather than `Utf8View`).
    IpcStream(Box<polars_arrow::io::ipc::write::StreamWriter<W>>),
    /// Over frames [`csv_flat`] has laid out ([`lay_out`]).
    Csv(polars::io::csv::write::BatchedWriter<W>),
    /// The writer itself: NDJSON has no header or footer (`ndjson_write`).
    Ndjson(W),
}

impl<W: Write> FormatWriter<W> {
    /// Open a writer for frames shaped like `first`, which [`lay_out`] has
    /// laid out for `format`.
    fn open(format: Format, sink: W, first: &DataFrame) -> PolarsResult<Self> {
        Ok(match format {
            Format::Parquet => FormatWriter::Parquet(Box::new(ParquetSink::open(sink, first)?)),
            Format::Ipc => {
                let schema = first.schema();
                let arrow = schema.to_arrow(CompatLevel::newest());
                let fields = polars_arrow::io::ipc::write::default_ipc_fields(arrow.iter_values());
                FormatWriter::Ipc(IpcWriter::new(sink).batched(schema, fields)?)
            }
            Format::IpcStream => {
                let arrow = first.schema().to_arrow(CompatLevel::oldest());
                let mut w = polars_arrow::io::ipc::write::StreamWriter::new(
                    sink,
                    polars_arrow::io::ipc::write::WriteOptions { compression: None },
                );
                w.start(&arrow, None)?;
                FormatWriter::IpcStream(Box::new(w))
            }
            Format::Csv => FormatWriter::Csv(CsvWriter::new(sink).batched(first.schema())?),
            Format::Ndjson => FormatWriter::Ndjson(sink),
        })
    }

    fn write(&mut self, df: &DataFrame) -> PolarsResult<()> {
        if df.height() == 0 {
            // Nothing to encode; opening on the empty frame fixed the schema.
            return Ok(());
        }
        match self {
            FormatWriter::Parquet(w) => w.write(df),
            FormatWriter::Ipc(w) => w.write_batch(df),
            FormatWriter::IpcStream(w) => {
                for batch in df.iter_chunks(CompatLevel::oldest(), true) {
                    w.write(&batch, None)?;
                }
                Ok(())
            }
            FormatWriter::Csv(w) => w.write_batch(df),
            FormatWriter::Ndjson(sink) => ndjson_write(sink, df),
        }
    }

    fn finish(self) -> PolarsResult<()> {
        match self {
            FormatWriter::Parquet(w) => w.writer.finish().map(|_| ()),
            FormatWriter::Ipc(mut w) => w.finish(),
            FormatWriter::IpcStream(mut w) => w.finish(),
            FormatWriter::Csv(mut w) => w.finish(),
            FormatWriter::Ndjson(_) => Ok(()),
        }
    }
}

/// `df` as JSON lines, by polars' batched NDJSON writer on this thread
/// (docs/IMPROVEMENTS.md C8, docs/PLAN.md task 115 (g)).
///
/// It serialized a slice per thread of polars' pool, which on macOS's
/// system allocator -- the CLI had no allocator of its own until task 270 -- ran anywhere
/// from 4.8 s to 54 s on 3M rows (2026-09-02): every thread grew and freed
/// multi-megabyte buffers, which that allocator hands to the kernel. Measured
/// again on 2026-09-28, the three-spec example bank over 3M rows: this
/// writer 4.65-4.78 s wall and 1.1-1.2 s system time against the slices'
/// 4.98-5.50 s and 2.1 s, where parquet takes 4.65-4.73 s.
fn ndjson_write<W: Write>(sink: &mut W, df: &DataFrame) -> PolarsResult<()> {
    polars::io::json::BatchedWriter::new(sink).write_batch(df)
}

/// Polars' batched parquet writer, encoding the columns of each row group in
/// parallel.
///
/// `BatchedWriter::write_batch` builds the page iterators in parallel but
/// *drives* them -- the encoding and the zstd compression, which is where the
/// time goes -- one column after another on the writing thread; at k=20 that
/// serial work took longer than the bank and set the runner's pace. This is
/// what polars' own streaming sink does instead: encode and compress every
/// leaf column to pages on polars' thread pool (`POLARS_MAX_THREADS`, like
/// its readers; the bank's pool is separate), then hand the finished row
/// group to the writer. Same pages, same file; measured in
/// docs/records/PERFORMANCE-LOG.md §10.
struct ParquetSink<W: Write> {
    writer: polars::io::parquet::write::BatchedWriter<W>,
    fields: Vec<polars_parquet::write::ParquetType>,
    encodings: Vec<Vec<polars_parquet::write::Encoding>>,
    options: polars_parquet::write::WriteOptions,
}

impl<W: Write> ParquetSink<W> {
    fn open(sink: W, first: &DataFrame) -> PolarsResult<Self> {
        use polars::io::parquet::write::{ParquetCompression, get_encodings};
        use polars_parquet::write::{StatisticsOptions, Version, WriteOptions};
        let mut writer = ParquetWriter::new(sink).batched(first.schema())?;
        let fields = writer.parquet_schema().fields().to_vec();
        let arrow = first.schema().to_arrow(CompatLevel::newest());
        let encodings = get_encodings(&arrow).as_ref().to_vec();
        // `ParquetWriter`'s own defaults, so the file is the one
        // `write_batch` would have written.
        let options = WriteOptions {
            statistics: StatisticsOptions::default(),
            version: Version::V1,
            compression: ParquetCompression::default().into(),
            data_page_size: None,
        };
        Ok(Self {
            writer,
            fields,
            encodings,
            options,
        })
    }

    /// Each aligned chunk of `df` as one row group.
    fn write(&mut self, df: &DataFrame) -> PolarsResult<()> {
        use polars_parquet::parquet::error::{ParquetError, ParquetResult};
        use polars_parquet::write::{CompressedPage, Compressor, array_to_columns};
        use rayon::prelude::*;
        let options = self.options;
        for batch in df.iter_chunks(CompatLevel::newest(), false) {
            let rows = batch.len();
            if rows == 0 {
                continue;
            }
            let columns: Vec<Vec<Vec<CompressedPage>>> = polars_core::runtime::THREAD_POOL
                .install(|| {
                    batch
                        .columns()
                        .par_iter()
                        .zip(&self.fields)
                        .zip(&self.encodings)
                        .map(|((array, field), encoding)| {
                            // A nested column (`coef`) is more than one leaf.
                            array_to_columns(array, field.clone(), options, encoding)?
                                .into_iter()
                                .map(|pages| {
                                    let pages = pages.map(|p| {
                                        p.map_err(|e| {
                                            ParquetError::FeatureNotSupported(format!(
                                                "reraised in polars: {e}"
                                            ))
                                        })
                                    });
                                    Compressor::new_from_vec(pages, options.compression, vec![])
                                        .collect::<ParquetResult<Vec<CompressedPage>>>()
                                        .map_err(PolarsError::from)
                                })
                                .collect::<PolarsResult<Vec<_>>>()
                        })
                        .collect::<PolarsResult<_>>()
                })?;
            let leaves: Vec<Vec<CompressedPage>> = columns.into_iter().flatten().collect();
            self.writer.write_row_group(rows as u64, &leaves)?;
        }
        Ok(())
    }
}

/// `df` as CSV can carry it: each struct column flattened into
/// `<name>.<field>` columns, each numeric list column -- `coef` -- as JSON
/// text (`[1.5,-0.25]`, empty for null), which
/// `str.json_decode(pl.List(pl.Float64))` reads back, and each string list --
/// a closed Gram's `columns` -- as JSON text too (`["x0","x1"]`), which
/// `str.json_decode(pl.List(pl.String))` reads back. Anything else nested
/// has no CSV form, and the error says which column and what to do.
///
/// # Errors
///
/// `ComputeError` naming a nested column that is neither a struct nor a
/// list of numbers or strings.
pub fn csv_flat(df: &DataFrame, who: &str) -> PolarsResult<DataFrame> {
    let mut flat = unnest_structs(df)?;
    for i in 0..flat.width() {
        let c = &flat.columns()[i];
        if let Some(text) = temporal_text(c.as_materialized_series(), TextFormat::Csv)? {
            flat.replace_column(i, text.into_column())?;
            continue;
        }
        match c.dtype() {
            DataType::List(inner) if inner.is_primitive_numeric() => {
                let text = list_as_json(c)?;
                flat.replace_column(i, text)?;
            }
            DataType::List(inner) if matches!(inner.as_ref(), DataType::String) => {
                let text = string_list_as_json(c)?;
                flat.replace_column(i, text)?;
            }
            dt if dt.is_nested() => polars_bail!(
                ComputeError:
                "{who}: CSV cannot carry column \"{}\", since its type is {}. {}",
                c.name(),
                crate::arrow::dtype_name(dt),
                // The run's output takes its format from output_format where
                // that is set, and from the extension only otherwise.
                if who.starts_with("config: output") {
                    "Set output_format to parquet, ipc or ndjson, or, where output_format is not \
                     set, name the file with a .parquet, .arrow or .ndjson extension."
                } else {
                    "Name the file with a .parquet, .arrow or .ndjson extension instead."
                }
            ),
            _ => {}
        }
    }
    Ok(flat)
}

/// `df` as the writer of `format` takes it under `layout`: a CSV flat with
/// its lists and instants as text ([`csv_flat`]); any other format's
/// structs taken apart under [`OutputLayout::Flat`]; an IPC file's
/// Categorical columns as String, since Arrow's IPC file holds one
/// dictionary a column for all its batches, and a category first seen in a
/// later chunk would end the run there -- so the file would depend on the
/// chunk size (review P2); and NDJSON's zoned instants as text in UTC
/// ([`temporal_text`]). What the writer does to each frame and the dry run
/// to its frame of no rows, so a layout the writer would refuse -- a
/// flattened name that is already a column -- is refused by both alike.
///
/// # Errors
///
/// [`csv_flat`]'s, polars' refusal of a duplicate name, or a cast's.
fn lay_out(
    df: DataFrame,
    format: Format,
    layout: OutputLayout,
    who: &str,
) -> PolarsResult<DataFrame> {
    if format == Format::Csv {
        return csv_flat(&df, who);
    }
    let df = match layout {
        OutputLayout::Flat => unnest_structs(&df)?,
        OutputLayout::Struct => df,
    };
    let convert = |s: &Series| -> PolarsResult<Option<Series>> {
        match format {
            Format::Ipc | Format::IpcStream => {
                let want = without_categorical(s.dtype());
                Ok((&want != s.dtype()).then(|| s.cast(&want)).transpose()?)
            }
            Format::Ndjson => temporal_text(s, TextFormat::Ndjson),
            Format::Parquet | Format::Csv => Ok(None),
        }
    };
    if format == Format::Parquet {
        return Ok(df);
    }
    let height = df.height();
    let mut columns = df.into_columns();
    for c in columns.iter_mut() {
        if let Some(s) = convert(c.as_materialized_series())? {
            *c = s.into_column();
        }
    }
    DataFrame::new(height, columns)
}

/// `dtype` with every Categorical in it, nested ones too, as String.
fn without_categorical(dtype: &DataType) -> DataType {
    match dtype {
        DataType::Categorical(..) => DataType::String,
        DataType::List(inner) => DataType::List(Box::new(without_categorical(inner))),
        DataType::Array(inner, n) => DataType::Array(Box::new(without_categorical(inner)), *n),
        DataType::Struct(fields) => DataType::Struct(
            fields
                .iter()
                .map(|f| Field::new(f.name().clone(), without_categorical(f.dtype())))
                .collect(),
        ),
        d => d.clone(),
    }
}

/// Whether [`temporal_text`] writes a value of `dtype` as text, itself or
/// anywhere inside it.
fn temporal_text_reaches(dtype: &DataType, format: TextFormat) -> bool {
    let csv = format == TextFormat::Csv;
    match dtype {
        DataType::Datetime(_, tz) => csv || tz.is_some(),
        DataType::Date | DataType::Time => csv,
        DataType::List(inner) | DataType::Array(inner, _) => temporal_text_reaches(inner, format),
        DataType::Struct(fields) => fields
            .iter()
            .any(|f| temporal_text_reaches(f.dtype(), format)),
        _ => false,
    }
}

/// Which text format [`temporal_text`] writes for.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TextFormat {
    Csv,
    Ndjson,
}

/// A temporal column as text, the way Polars' writers write it, for the
/// columns this build's writers cannot: a CSV's `Date`, `Time` and
/// `Datetime`, and a zoned `Datetime` in either text format. `None` for a
/// column the writer takes as it is; a struct's fields are each looked at.
///
/// The text is Polars' own, `2024-01-01`, `01:02:03.000004000`, and for a
/// `Datetime` `2024-01-01T00:00:00.000` in a CSV, its unit's digits, and
/// `2024-01-01T00:00:00+00:00` in NDJSON. An instant with a zone is written
/// as Polars' writers write it, in the zone's own wall time and offset
/// (`-0500` in a CSV, `-05:00` in NDJSON): Polars' `timezones` feature, which
/// the workspace links, holds the zones' rules (review 584, P5-9; it was
/// written in UTC when the command line carried no zone database).
///
/// # Errors
///
/// A cast's or a format's, which the formats here do not give.
fn temporal_text(s: &Series, format: TextFormat) -> PolarsResult<Option<Series>> {
    let csv = format == TextFormat::Csv;
    let text = match s.dtype() {
        DataType::Datetime(unit, tz) if csv || tz.is_some() => {
            let fraction = match (format, unit) {
                (TextFormat::Ndjson, _) => "%.f",
                (TextFormat::Csv, TimeUnit::Milliseconds) => "%.3f",
                (TextFormat::Csv, TimeUnit::Microseconds) => "%.6f",
                (TextFormat::Csv, TimeUnit::Nanoseconds) => "%.9f",
            };
            let offset = match (tz.is_some(), format) {
                (false, _) => "",
                (true, TextFormat::Csv) => "%z",
                (true, TextFormat::Ndjson) => "%:z",
            };
            // A zoned column is formatted in its zone, as Polars' writers
            // write it.
            s.datetime()?
                .to_string(&format!("%Y-%m-%dT%H:%M:%S{fraction}{offset}"))?
                .into_series()
        }
        DataType::Date if csv => s.date()?.to_string("%Y-%m-%d")?.into_series(),
        DataType::Time if csv => s.time()?.to_string("%T%.9f").into_series(),
        DataType::Struct(_) => {
            let ca = s.struct_()?;
            let fields = ca.fields_as_series();
            let mut changed = false;
            let mut out = Vec::with_capacity(fields.len());
            for f in &fields {
                match temporal_text(f, format)? {
                    Some(t) => {
                        changed = true;
                        out.push(t);
                    }
                    None => out.push(f.clone()),
                }
            }
            if !changed {
                return Ok(None);
            }
            StructChunked::from_series(s.name().clone(), s.len(), out.iter())?
                .with_outer_validity(ca.rechunk_validity())
                .into_series()
        }
        // In NDJSON, a list's or an array's elements as a column's values:
        // a zoned instant inside one was written in its zone's wall time
        // where the column beside it is in UTC (review 2026-11-23, CLI-2). A
        // CSV takes no list of instants (`csv_flat`).
        DataType::List(inner) if !csv && temporal_text_reaches(inner, format) => s
            .list()?
            .apply_to_inner(&|e| Ok(temporal_text(&e, format)?.unwrap_or(e)))?
            .into_series(),
        DataType::Array(inner, _) if !csv && temporal_text_reaches(inner, format) => s
            .array()?
            .apply_to_inner(&|e| Ok(temporal_text(&e, format)?.unwrap_or(e)))?
            .into_series(),
        _ => return Ok(None),
    };
    Ok(Some(text.with_name(s.name().clone())))
}

/// `df` with each struct column taken apart into `<name>.<field>` columns
/// in its place: what CSV writes and [`OutputLayout::Flat`] asks for.
fn unnest_structs(df: &DataFrame) -> PolarsResult<DataFrame> {
    let structs: Vec<PlSmallStr> = df
        .columns()
        .iter()
        .filter(|c| matches!(c.dtype(), DataType::Struct(_)))
        .map(|c| c.name().clone())
        .collect();
    if structs.is_empty() {
        Ok(df.clone())
    } else {
        df.unnest(structs, Some("."))
    }
}

/// A string list column as JSON arrays of JSON strings in a string column,
/// null for null and for a null element alike within an array (`null`).
fn string_list_as_json(c: &Column) -> PolarsResult<Column> {
    let ca = c.list()?;
    let mut out = StringChunkedBuilder::new(c.name().clone(), ca.len());
    let mut text = String::new();
    for row in ca.amortized_iter() {
        match row {
            None => out.append_null(),
            Some(s) => {
                text.clear();
                text.push('[');
                for (j, v) in s.as_ref().str()?.iter().enumerate() {
                    if j > 0 {
                        text.push(',');
                    }
                    match v {
                        Some(v) => text.push_str(
                            &serde_json::to_string(v)
                                .map_err(|e| polars_err!(ComputeError: "{e}"))?,
                        ),
                        None => text.push_str("null"),
                    }
                }
                text.push(']');
                out.append_value(&text);
            }
        }
    }
    Ok(out.finish().into_column())
}

/// A numeric list column as JSON arrays in a string column, null for null.
/// Rust's `{}` for an `f64` is the shortest text that reads back to the same
/// value, so nothing is lost on the way through.
fn list_as_json(c: &Column) -> PolarsResult<Column> {
    let ca = c.list()?;
    let mut out = StringChunkedBuilder::new(c.name().clone(), ca.len());
    let mut text = String::new();
    for row in ca.amortized_iter() {
        match row {
            None => out.append_null(),
            Some(s) => {
                text.clear();
                text.push('[');
                let s = s.as_ref().cast(&DataType::Float64)?;
                for (j, v) in s.f64()?.iter().enumerate() {
                    if j > 0 {
                        text.push(',');
                    }
                    match v {
                        Some(v) if v.is_finite() => text.push_str(&format!("{v}")),
                        // JSON has no NaN or infinity; null is the nearest.
                        _ => text.push_str("null"),
                    }
                }
                text.push(']');
                out.append_value(&text);
            }
        }
    }
    Ok(out.finish().into_column())
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use polars::prelude::*;

    use super::{local_path, url_scheme, with_columns};

    /// Review P5: under `group_close`, the closing lines' map kept an entry
    /// for every group the run ever saw, closed ones too, so a run over a
    /// stream of many groups grew with it. A closed group's entry goes; an
    /// open group's, and one a session reopened in the same chunk, stays.
    #[test]
    fn the_closing_lines_keep_only_the_open_groups() {
        use super::{Input, LastReasons, Output, RunOptions, run_with};
        use crate::bank::{Bank, GroupKey};
        // 200 groups of three rows each, in key order: under `monotone` a
        // group closes when the next key comes, so one is open at the end.
        let n = 600;
        let g: Vec<i64> = (0..n).map(|i| i / 3).collect();
        let x0: Vec<f64> = (0..n).map(|i| ((i * 7) % 11) as f64).collect();
        let x1: Vec<f64> = (0..n).map(|i| ((i * 5) % 13) as f64).collect();
        let df = df!("g" => g, "x0" => x0, "x1" => x1).expect("a frame");
        let close = |how: &str, session: &str| -> crate::Spec {
            serde_json::from_str(&format!(
                r#"{{"name": "c", "model": {{"type": "ew_cov"}}, "features": ["x0", "x1"],
                    "half_life": 40.0, "group": "g", "group_close": "{how}"{session}}}"#
            ))
            .expect("a spec")
        };
        let run = |spec: crate::Spec, df: DataFrame| -> (LastReasons, Bank) {
            let mut bank = Bank::new(vec![spec]).expect("a bank");
            let mut last = LastReasons::default();
            let opts = RunOptions {
                chunk_size: 50,
                ..RunOptions::default()
            };
            run_with(
                &mut bank,
                Input::Lazy(df.lazy()),
                Output::Discard,
                None,
                true,
                None,
                Some(&mut last),
                opts,
                |_| Ok(()),
            )
            .expect("the run");
            (last, bank)
        };
        let (last, bank) = run(close("monotone", ""), df.clone());
        assert_eq!(
            last.0[0].len(),
            1,
            "{:?}",
            last.0[0].keys().collect::<Vec<_>>()
        );
        assert!(last.0[0].contains_key(&GroupKey(Some("199".into()))));
        assert_eq!(
            bank.closed_queued(),
            0,
            "nobody reads them, so none is kept"
        );
        // Under `session`, a group whose session changes closes a span and
        // goes on: it keeps its entry. One group, a session every 3 rows.
        let mut one = df.clone();
        one.with_column(Column::new("g".into(), vec![7i64; n as usize]))
            .expect("a column");
        one.with_column(Column::new(
            "s".into(),
            (0..n).map(|i| i / 3).collect::<Vec<i64>>(),
        ))
        .expect("a column");
        let (last, _) = run(close("session", r#", "session": "s""#), one);
        assert_eq!(last.0[0].len(), 1);
        assert!(last.0[0].contains_key(&GroupKey(Some("7".into()))));
    }

    /// Review 2026-11-23, CLI-3: a group's last row in the run that its
    /// spec skipped (a feature null: no prediction, no `weight_sum`, no
    /// reason) erased the reason its last predicted row was withheld for,
    /// so the closing lines left the group out. A skipped row is not noted.
    #[test]
    fn a_skipped_last_row_keeps_the_reason_before_it() {
        use super::{LastReasons, readiness_lines};
        use crate::bank::{Bank, GroupKey};
        let spec: crate::Spec = serde_json::from_str(
            r#"{"name": "m", "model": {"type": "ewridge"}, "targets": ["y"],
                "features": ["x"], "half_life": 10.0, "min_weight": 100.0}"#,
        )
        .expect("a spec");
        let n = 12;
        let x: Vec<Option<f64>> = (0..n)
            .map(|i| (i + 1 < n).then(|| f64::from(i % 5)))
            .collect();
        let y: Vec<f64> = (0..n).map(|i| f64::from(i % 3)).collect();
        let df = df!("x" => x, "y" => y).expect("a frame");
        let mut bank = Bank::new(vec![spec]).expect("a bank");
        let cols = bank.fit_predict(&df).expect("the run");
        let out = df.hstack(&cols).expect("the output");
        let mut last = LastReasons::default();
        last.note(bank.specs(), &out).expect("noted");
        assert_eq!(
            last.0[0].get(&GroupKey::ungrouped()),
            Some(&Some("below_min_weight".to_string()))
        );
        let lines = readiness_lines(&bank, &last);
        assert!(
            lines
                .iter()
                .any(|l| l.contains("1 group whose last row was withheld")),
            "{lines:?}"
        );
    }

    /// `with_columns` against `DataFrame::with_column` called once a
    /// column, the loop it replaced: the same frame -- its columns, their
    /// order and their values -- or the same error, for every shape a call's
    /// output can meet.
    #[test]
    fn with_columns_is_with_column_once_a_column() {
        fn looped(mut df: DataFrame, cols: Vec<Column>) -> PolarsResult<DataFrame> {
            for c in cols {
                df.with_column(c)?;
            }
            Ok(df)
        }
        let n = 5;
        let input = || {
            df!(
                "t" => (0..n).map(f64::from).collect::<Vec<_>>(),
                "m3" => vec![9i64; n as usize],
                "x" => vec![1.5f64; n as usize],
            )
            .expect("a frame")
        };
        let spec = |name: &str, v: f64| -> Column {
            let fields = [
                Series::new("pred".into(), vec![v; n as usize]),
                Series::new("weight_sum".into(), vec![v + 1.0; n as usize]),
            ];
            StructChunked::from_series(name.into(), n as usize, fields.iter())
                .expect("a struct")
                .into_series()
                .into_column()
        };
        let many: Vec<Column> = (0..64)
            .map(|i| spec(&format!("m{i}"), f64::from(i)))
            .collect();
        let cases: Vec<(&str, DataFrame, Vec<Column>)> = vec![
            ("no output", input(), vec![]),
            (
                "64 specs, the fourth named as an input column",
                input(),
                many.clone(),
            ),
            (
                "a name twice, the later replacing the earlier where it went",
                input(),
                vec![spec("a", 1.0), spec("b", 2.0), spec("a", 3.0)],
            ),
            ("an input column replaced", input(), vec![spec("x", 4.0)]),
            (
                "a unit column broadcast",
                input(),
                vec![Column::new("c".into(), [7.0f64])],
            ),
            (
                "an empty frame takes the first height",
                DataFrame::empty(),
                many[..3].to_vec(),
            ),
            (
                "a frame of no rows",
                input().head(Some(0)),
                vec![Column::new("e".into(), Vec::<f64>::new())],
            ),
            // A frame of no columns keeps its height: polars takes the first
            // column's height only at shape (0, 0), and so does this (task
            // 335, F1, read in polars-core's `DataFrame::with_column`).
            (
                "a frame of no columns and n rows",
                DataFrame::new(n as usize, vec![]).expect("a frame"),
                many[..3].to_vec(),
            ),
            (
                "a frame of no columns and n rows, a unit column broadcast",
                DataFrame::new(n as usize, vec![]).expect("a frame"),
                vec![Column::new("c".into(), [7.0f64])],
            ),
        ];
        for (what, df, cols) in cases {
            let want = looped(df.clone(), cols.clone()).expect(what);
            let got = with_columns(df, cols).expect(what);
            assert_eq!(got.get_column_names(), want.get_column_names(), "{what}");
            assert_eq!(got.height(), want.height(), "{what}");
            assert!(got.equals_missing(&want), "{what}");
        }
        // A length neither the frame's nor one is refused as the loop
        // refuses it.
        let bad = vec![spec("a", 1.0), Column::new("b".into(), [1.0f64, 2.0])];
        let want = looped(input(), bad.clone()).expect_err("a shape mismatch");
        let got = with_columns(input(), bad).expect_err("a shape mismatch");
        assert_eq!(got.to_string(), want.to_string());
        // A frame of no columns and n rows refuses a column of another
        // length, as polars does: its height is not the first column's.
        let empty = || DataFrame::new(3, vec![]).expect("a frame");
        let five = vec![Column::new("a".into(), [1.0f64, 2.0, 3.0, 4.0, 5.0])];
        let want = looped(empty(), five.clone()).expect_err("a shape mismatch");
        let got = with_columns(empty(), five).expect_err("a shape mismatch");
        assert_eq!(got.to_string(), want.to_string());
    }

    /// Review 9, H-1: a scheme is two or more characters before `://`, read
    /// from the text on every OS, so a Windows path -- its drive letter one
    /// character, with or without a slash after the colon -- is a path
    /// wherever it is read, and so is a UNC or extended-length one.
    #[test]
    fn a_url_has_a_scheme_and_a_windows_path_has_none() {
        for (path, scheme) in [
            ("https://127.0.0.1:9/x.parquet", Some("https")),
            ("s3://bucket/x.parquet", Some("s3")),
            ("abfss://c@a.dfs.core.windows.net/x", Some("abfss")),
            ("hf://datasets/x", Some("hf")),
            ("git+ssh://h/x", Some("git+ssh")),
            ("file:///data/x.parquet", Some("file")),
            (r"C:\data\x.parquet", None),
            ("C:/data/x.parquet", None),
            ("C://data/x.parquet", None),
            (r"\\server\share\x.parquet", None),
            (r"\\?\C:\data\x.parquet", None),
            ("data/x.parquet", None),
            ("/abs/x.parquet", None),
            ("1s://x", None),
            ("a b://x", None),
            ("", None),
        ] {
            assert_eq!(url_scheme(Path::new(path)), scheme, "{path}");
        }
    }

    /// A `file://` URL is the local path it names, a Windows drive's
    /// included; one naming another host, and every other URL, is refused
    /// naming it; a path with no scheme is itself.
    #[test]
    fn a_file_url_is_its_path_and_another_url_is_refused() {
        for (path, local) in [
            ("file:///data/x.parquet", "/data/x.parquet"),
            ("file://localhost/data/x.parquet", "/data/x.parquet"),
            ("FILE:///data/x.parquet", "/data/x.parquet"),
            ("file:///C:/data/x.parquet", "C:/data/x.parquet"),
            (r"C:\data\x.parquet", r"C:\data\x.parquet"),
            ("rel/x.parquet", "rel/x.parquet"),
        ] {
            assert_eq!(
                local_path("input", Path::new(path)),
                Ok(PathBuf::from(local)),
                "{path}"
            );
        }
        for path in [
            "file://host/data/x.parquet",
            "file://",
            "https://127.0.0.1:9/x.parquet",
            "s3://bucket/x.parquet",
        ] {
            let err = local_path("output", Path::new(path)).unwrap_err();
            assert!(
                err.starts_with(&format!("config: output {path} is a URL"))
                    && err.contains("local files"),
                "{err}"
            );
        }
    }

    /// Review 2026-12-11, GAP2-03: the runner must commit its output (and any
    /// `closed_groups` sidecar) durably (`SyncFile` -> durable `Rename` ->
    /// `SyncDir`) strictly *before* committing `save_state` durably, including
    /// when output and state sit in different directories.
    #[test]
    fn runner_commits_output_durably_before_saving_state_durably() {
        use super::{Input, RunConfig};
        use crate::atomic::{CommitEvent, CommitRecorder};
        use crate::codec::run_config_on;

        let root =
            std::env::temp_dir().join(format!("rheon-runner-commit-order-{}", std::process::id()));
        let out_dir = root.join("out");
        let state_dir = root.join("state");
        let closed_dir = root.join("closed");
        std::fs::create_dir_all(&out_dir).unwrap();
        std::fs::create_dir_all(&state_dir).unwrap();
        std::fs::create_dir_all(&closed_dir).unwrap();

        let out_path = out_dir.join("preds.parquet");
        let state_path = state_dir.join("bank.state");
        let closed_path = closed_dir.join("closed.parquet");

        let df = df!(
            "g" => [1i64, 1, 2, 2, 3, 3],
            "x0" => [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "y" => [2.0, 4.0, 6.0, 8.0, 10.0, 12.0],
        )
        .unwrap();
        let spec: crate::Spec = serde_json::from_str(
            r#"{"name": "m", "model": {"type": "ewridge"}, "targets": ["y"],
                "features": ["x0"], "half_life": 10.0, "group": "g",
                "group_close": "monotone"}"#,
        )
        .unwrap();

        let cfg = RunConfig {
            input: PathBuf::from("unused.parquet"),
            input_format: None,
            output: out_path.clone(),
            output_format: None,
            output_layout: super::OutputLayout::Struct,
            closed_groups: Some(closed_path.clone()),
            keep_columns: Vec::new(),
            chunk_size: 2,
            threads: None,
            load_state: None,
            save_state: Some(state_path.clone()),
            predict: false,
            skip_learned: false,
            clock_runs_on: false,
            specs: vec![spec],
            max_total_bytes: None,
        };

        let rec = CommitRecorder::under(&root);
        run_config_on(&cfg, Input::Lazy(df.lazy()), |_| Ok(())).unwrap();
        let events = rec.events();
        drop(rec);

        let check_durable = |path: &Path, dir: &Path| -> (usize, usize) {
            let sf = events
                .iter()
                .position(|e| e == &CommitEvent::SyncFile(path.to_path_buf()))
                .unwrap_or_else(|| panic!("missing SyncFile for {}: {events:#?}", path.display()));
            let rn = events
                .iter()
                .position(|e| {
                    e == &CommitEvent::Rename {
                        dest: path.to_path_buf(),
                        durable: true,
                    }
                })
                .unwrap_or_else(|| {
                    panic!("missing durable Rename for {}: {events:#?}", path.display())
                });
            assert!(
                sf < rn,
                "expected SyncFile < Rename for {}: ({sf}, {rn}) in {events:#?}",
                path.display()
            );
            #[cfg(unix)]
            let done = {
                let sd = events
                    .iter()
                    .position(|e| {
                        e == &CommitEvent::SyncDir {
                            dir: dir.to_path_buf(),
                            dest: path.to_path_buf(),
                        }
                    })
                    .unwrap_or_else(|| {
                        panic!("missing SyncDir for {}: {events:#?}", path.display())
                    });
                assert!(
                    rn < sd,
                    "expected Rename < SyncDir for {}: ({rn}, {sd}) in {events:#?}",
                    path.display()
                );
                sd
            };
            #[cfg(not(unix))]
            let done = {
                let _ = dir;
                rn
            };
            (sf, done)
        };

        let (_, closed_done) = check_durable(&closed_path, &closed_dir);
        let (_, out_done) = check_durable(&out_path, &out_dir);
        let (state_start, _) = check_durable(&state_path, &state_dir);

        assert!(
            out_done < state_start,
            "output durable commit ({out_done}) must finish strictly before state commit starts ({state_start}): {events:#?}"
        );
        assert!(
            closed_done < state_start,
            "closed_groups durable commit ({closed_done}) must finish strictly before state commit starts ({state_start}): {events:#?}"
        );

        std::fs::remove_dir_all(&root).unwrap();
    }
}
