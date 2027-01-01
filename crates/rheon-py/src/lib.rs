//! Python bindings: the `ModelBank` class. Specs cross the boundary as JSON
//! (Python dicts are serialized by the thin wrapper in
//! `python/rheon/`), and frames cross on the Arrow C Data Interface.

mod class_metrics;
mod gbdt;
mod gramfit;
mod gw_metrics;

use polars::prelude::PolarsError;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyCapsule};
use pyo3_polars::{PyDataFrame, PySeries};
use rheon_codec::{BankFiles, WindowsFiles};
use rheon_polars::rheon_core::ClockValue;
use rheon_polars::{Bank, GroupKey, Spec, StructArray, chunk_from_frame, export_struct_to_c};

/// Route this extension's allocations through the allocator py-polars is
/// using, imported from its `polars.polars._allocator` capsule (falling back
/// to the system allocator when it is absent).
///
/// **This is not what makes the two copies of Polars safe** — that is the
/// Arrow C Data Interface. Every `Series` crossing the boundary travels as a
/// `SeriesExport`: a `#[repr(C)]` struct of `ArrowSchema`/`ArrowArray`
/// pointers carrying a `release` callback *into the binary that produced it*.
/// Each side therefore frees its own memory with its own allocator, and no
/// Rust `DataFrame`, no `Drop` impl and no raw buffer ownership ever crosses.
/// Verified against py-polars 1.28.1 through 1.44.1.
///
/// What this does buy: one allocator arena in the process instead of two.
/// Polars uses jemalloc on Linux and mimalloc on Windows, so without this our
/// allocations came from a second, independent heap that could neither reuse
/// nor return pages to the first.
#[global_allocator]
static ALLOC: pyo3_polars::PolarsAllocator = pyo3_polars::PolarsAllocator::new();

/// Parse a spec (or a list of them) from the JSON the Python builders emit.
///
/// The error names the field, not a JSON offset: `targets="y"` reads
/// `invalid spec: targets: invalid type: string "y", expected a sequence`
/// rather than `... at line 1 column 42` (docs/IMPROVEMENTS.md U2).
pub(crate) fn from_json<T: serde::de::DeserializeOwned>(json: &str) -> Result<T, String> {
    parse_json(json, "spec")
}

/// [`from_json`] for any `what` the Python side sends: the error says
/// `invalid {what}: <path>: <message>`.
fn parse_json<T: serde::de::DeserializeOwned>(json: &str, what: &str) -> Result<T, String> {
    let mut de = serde_json::Deserializer::from_str(json);
    let value = parse_value(&mut de, json, what)?;
    // Text after the value is refused, not dropped.
    de.end()
        .map_err(|e| format!("invalid {what}: {}", message_of(&e.to_string())))?;
    Ok(value)
}

/// [`parse_json`]'s value, before the end of the text is checked.
fn parse_value<T: serde::de::DeserializeOwned>(
    de: &mut serde_json::Deserializer<serde_json::de::StrRead<'_>>,
    json: &str,
    what: &str,
) -> Result<T, String> {
    serde_path_to_error::deserialize(de).map_err(|e| {
        let mut path = e.path().to_string();
        // serde_json appends " at line L column C" to every message; the
        // path replaces it.
        let model = model_key(json, e.path(), &message_of(&e.inner().to_string()));
        let inner = e.into_inner().to_string();
        let msg = message_of(&inner);
        if let Some(key) = &model {
            path = format!("{path}.{key}");
        }
        // A word outside the ones a parameter takes is refused in the one
        // shape every surface gives it, naming the spec (task 244, P-4):
        // serde's own words for it named neither the spec nor, beyond the
        // path, the parameter.
        // A word refused for a reason of its own (`closed = "left"`) names
        // the spec the same way.
        if let Some(param) = path.rsplit('.').next()
            && msg.starts_with(&format!("{param} = "))
            && let Some(spec) = spec_name(json, &path)
        {
            return format!("spec {spec:?}: {msg}");
        }
        if let Some(body) = rheon_polars::word_refusal_body(&msg)
            && let Some(param) = path
                .rsplit('.')
                .next()
                .filter(|p| !p.is_empty() && *p != "type")
            && let Some(spec) = spec_name(json, &path)
        {
            return format!("spec {spec:?}: {param} {body}");
        }
        let at = if path == "." {
            String::new()
        } else {
            format!("{path}: ")
        };
        format!("invalid {what}: {at}{}", rheon_polars::name_renamed(&msg))
    })
}

/// The name of the spec an error's `path` is inside: the spec's own when
/// the JSON is one spec, the indexed one's when it is a list.
fn spec_name(json: &str, path: &str) -> Option<String> {
    let root: serde_json::Value = serde_json::from_str(json).ok()?;
    let spec = match path.strip_prefix('[') {
        Some(rest) => root.get(rest.split_once(']')?.0.parse::<usize>().ok()?)?,
        None => &root,
    };
    spec.get("name")?.as_str().map(str::to_string)
}

/// A serde_json message without the " at line L column C" it ends with.
fn message_of(inner: &str) -> String {
    inner
        .rsplit_once(" at line ")
        .map_or(inner, |(m, _)| m)
        .to_string()
}

/// The key of a spec's model an error is about, where the path stops at
/// `model`: serde reads an internally tagged enum into a buffer before it
/// reads the variant, so a type error inside it named no key -- `[0].model:
/// invalid type: string "inf", expected f64` for `micro`'s `eps` (review
/// 2026-10-06, PC11). Each key is read again alone beside the tag, and the
/// one that gives the same message is the one; `None` where none does.
fn model_key(json: &str, path: &serde_path_to_error::Path, msg: &str) -> Option<String> {
    use serde_path_to_error::Segment;
    let segments: Vec<&Segment> = path.iter().collect();
    if !matches!(segments.last(), Some(Segment::Map { key }) if key == "model") {
        return None;
    }
    let root: serde_json::Value = serde_json::from_str(json).ok()?;
    let mut node = &root;
    for s in &segments {
        node = match s {
            Segment::Seq { index } => node.get(*index)?,
            Segment::Map { key } => node.get(key.as_str())?,
            Segment::Enum { .. } | Segment::Unknown => return None,
        };
    }
    let model = node.as_object()?;
    let tag = model.get("type")?;
    model
        .iter()
        .filter(|(k, _)| k.as_str() != "type")
        .find(|(k, v)| {
            let mut alone = serde_json::Map::new();
            alone.insert("type".into(), tag.clone());
            alone.insert((*k).clone(), (*v).clone());
            serde_json::from_value::<rheon_polars::ModelKind>(serde_json::Value::Object(alone))
                .is_err_and(|e| e.to_string() == msg)
        })
        .map(|(k, _)| k.clone())
}

fn parse_specs(specs_json: &str) -> PyResult<Vec<Spec>> {
    from_json(specs_json).map_err(PyValueError::new_err)
}

/// `(group, instance, k, n_eff, n_kish, means, comoments, cross_moments,
/// target_weights, target_means, target_vars, target_n_kish)` — the flat
/// shape `ModelBank.gram` reshapes into numpy arrays. `comoments` comes as
/// bytes, float64 or float32, whole or packed (docs/PLAN.md task 229), which
/// numpy reads in one copy where a list costs a Python float an entry. The target moments are
/// always there: `Bank::gram` gives `None` for them only from a window
/// snapshot written before task 136 (schema 20), and no file the bank loads
/// holds one (`MIN_BANK_SCHEMA_VERSION`; the sentences about states written
/// before task 38 went in review round 4, SF9). A damaged file that still
/// does reads as NaN, "this state cannot say", as a target with no weighted
/// row reads in `target_n_kish`.
type GramRow<'py> = (
    Option<String>,
    String,
    usize,
    f64,
    Option<f64>,
    Vec<f64>,
    Bound<'py, PyByteArray>,
    Vec<Vec<f64>>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<Option<f64>>,
);

/// One [`GramRow`] with its lag block beside it (docs/ENHANCEMENTS.md E56):
/// `(lags, L*k*k cross-moments)`, or `None` for a spec without lags; and the
/// Gram's targets with their column means (docs/PLAN.md task 81) and their
/// cross-moments centred at those means (review 2026-09-12, N4): indices
/// into the spec's targets, and one `k`-long list of each per target.
/// Beside the row rather than in it because pyo3 converts tuples up to
/// twelve elements and the row is already twelve.
type GramRowWithLags<'py> = (
    GramRow<'py>,
    Option<(Vec<usize>, Bound<'py, PyByteArray>)>,
    (Vec<usize>, Vec<Vec<f64>>, Vec<Vec<f64>>),
);

/// `(group, instance, n_eff, coef)` — one decay instance's flat `coef` list,
/// `None` before its first solve; `ModelBank.coef` lays it out with
/// `coef_index`.
type CoefRow = (Option<String>, String, f64, Option<Vec<f64>>);

/// Chunk-fed model bank: feed ordered chunks, get the input chunk back with one
/// struct column appended per spec. Memory is O(state), not O(data).
// `module` matters for pickle: `__reduce__` hands back `ModelBank.load_bytes`,
// and pickle serializes that by qualified name -- which fails while the class
// claims to live in `builtins` (pyo3's default).
#[pyclass(name = "ModelBank", module = "rheon._rheon")]
struct PyModelBank {
    inner: Bank,
}

/// `e` as the `OSError` Python raises for its kind -- pyo3 chooses the
/// subclass (`FileNotFoundError`, `PermissionError`, ...) -- carrying `msg`,
/// since an `io::Error`'s own message has no path in it.
/// `group=` as the bank's readers take it: `None` for every group, else
/// the keys, `None` among them for the null group (review round 4, N21).
fn keys(group: Option<Vec<Option<String>>>) -> Option<Vec<GroupKey>> {
    group.map(|g| g.into_iter().map(GroupKey).collect())
}

/// `e` as the `OSError` Python's own `open` raises for the same failure:
/// built from `(errno, strerror, filename)`, so Python picks the subclass
/// from the errno (`FileNotFoundError` for `ENOENT`, `PermissionError` for
/// `EACCES`, ...) and `e.errno`, `e.strerror` and `e.filename` are set, and
/// `str(e)` reads `[Errno 2] No such file or directory: 'path'`.
///
/// The errno is the operating system's own (`raw_os_error`) where the error
/// came from a system call, and the kind's POSIX errno where the library
/// built the error itself (a path with no file name is `EINVAL`), as
/// Python's `errno` module spells it on this platform. `strerror` is the
/// system's text without the ` (os error N)` Rust appends, or `text` where
/// given. On Windows the system's code is a Windows error code, which
/// Python takes as the fourth argument, `winerror`, and derives the errno
/// and the subclass from, as CPython does for its own errors; that branch
/// is the one only a Windows build compiles. An error with neither (a kind
/// with no POSIX errno) is pyo3's own mapping of the kind, the message
/// alone.
fn os_err(e: &std::io::Error, filename: Option<&str>, text: Option<String>) -> PyErr {
    let strerror = text.unwrap_or_else(|| {
        let shown = e.to_string();
        match e.raw_os_error() {
            Some(code) => shown
                .strip_suffix(&format!(" (os error {code})"))
                .map_or(shown.clone(), str::to_string),
            None => shown,
        }
    });
    #[cfg(windows)]
    if let Some(winerror) = e.raw_os_error() {
        return pyo3::exceptions::PyOSError::new_err((
            winerror,
            strerror,
            filename.map(String::from),
            winerror,
        ));
    }
    let errno = e.raw_os_error().or_else(|| kind_errno(e.kind()));
    match errno {
        Some(code) => {
            pyo3::exceptions::PyOSError::new_err((code, strerror, filename.map(String::from)))
        }
        None => {
            let msg = match filename {
                Some(path) => format!("{path}: {strerror}"),
                None => strerror,
            };
            PyErr::from(std::io::Error::new(e.kind(), msg))
        }
    }
}

/// The errno `std::io::ErrorKind` `kind` stands for, as Python's `errno`
/// module has it on this platform, for an error the library built from a
/// kind and no system call.
fn kind_errno(kind: std::io::ErrorKind) -> Option<i32> {
    use std::io::ErrorKind::{
        AlreadyExists, InvalidInput, IsADirectory, NotADirectory, NotFound, PermissionDenied,
    };
    let name = match kind {
        NotFound => "ENOENT",
        PermissionDenied => "EACCES",
        IsADirectory => "EISDIR",
        NotADirectory => "ENOTDIR",
        AlreadyExists => "EEXIST",
        InvalidInput => "EINVAL",
        _ => return None,
    };
    Python::attach(|py| {
        py.import("errno")
            .and_then(|m| m.getattr(name))
            .and_then(|v| v.extract::<i32>())
            .ok()
    })
}

/// A saver's error as Python sees it, one rule for the three --
/// `ModelBank.save`, `RefreshTime.save`, `Windows.save` -- which had three
/// (review round 4, SF10). A state that refuses to be written, a bank a
/// refused chunk broke or a windows state of another input, is the
/// `ValueError` `save_bytes` and pickle raise, and the file is not touched;
/// the savers hand it over as `ErrorKind::Other` (`io::Error::other`) or
/// `ErrorKind::InvalidData`. Anything else is the filesystem's: the `OSError`
/// of its kind, with the path. `Other` is a kind "not used by the standard
/// library" (the `ErrorKind` docs), so a filesystem's error never carries
/// it, and the savers make `InvalidData` only for a refusal; the two are
/// told apart without serializing the state a second time to ask.
fn save_err(path: &str, e: std::io::Error) -> PyErr {
    match e.kind() {
        std::io::ErrorKind::Other | std::io::ErrorKind::InvalidData => {
            PyValueError::new_err(e.to_string())
        }
        _ => os_err(&e, Some(path), None),
    }
}

/// A polars error as Python sees it: a file that could not be read or written
/// (`IO` errors, kind intact) is an `OSError`; everything else -- a column a
/// spec names that the frames lack, a bank error mid-stream -- is a
/// `ValueError` with the message.
///
/// `filename` is the file the call wrote, where the caller knows it: the
/// `OSError` then carries it, as Python's `open` does. Without it the
/// message the runner built, which names the file, is its `strerror`.
fn run_err(e: &PolarsError, filename: Option<&str>) -> PyErr {
    match e {
        PolarsError::IO { error, .. } if filename.is_some() => os_err(error, filename, None),
        PolarsError::IO { error, .. } => os_err(error, None, Some(e.to_string())),
        _ => bank_err(e),
    }
}

/// A bank's error as Python sees it: a column a spec reads that the frame
/// has not got is `rheon.ColumnNotFoundError`, which is both
/// Polars' `ColumnNotFoundError` and a `ValueError`, with the message alone
/// (a `PolarsError`'s display puts `not found: ` in front of it, and
/// `duplicate: ` in front of a spec named as an input column); every
/// other refusal is the `ValueError` with the message (task 244, M-1),
/// but for a value or a column of the wrong type
/// ([`rheon_polars::is_wrong_type`]), which is
/// `rheon.WrongTypeError`, a `TypeError` and a `ValueError` both
/// (task 355).
/// The clock a read at `kind` names, as `drain_to` names its own: `None`
/// for no clock.
fn read_clock(
    who: &str,
    kind: Option<&str>,
    f64_val: f64,
    i64_val: i64,
) -> PyResult<Option<ClockValue>> {
    match kind {
        None => Ok(None),
        Some("f64") => Ok(Some(ClockValue::F64(f64_val))),
        Some("i64") => Ok(Some(ClockValue::I64(i64_val))),
        Some("ns") => Ok(Some(ClockValue::Ns(i64_val))),
        Some(other) => Err(PyValueError::new_err(format!(
            "{who}: unknown clock kind {other:?}. Pass one of \"f64\", \"i64\", or \"ns\"."
        ))),
    }
}

fn bank_err(e: &PolarsError) -> PyErr {
    match e {
        PolarsError::ColumnNotFound(msg) => column_not_found(msg.to_string()),
        // A spec named as an input column: the display's `duplicate: ` is
        // polars' variant name, not the bank's sentence (review fable2, Y4).
        PolarsError::Duplicate(msg) => PyValueError::new_err(msg.to_string()),
        _ if rheon_polars::is_wrong_type(e) => wrong_type(e.to_string()),
        _ => PyValueError::new_err(e.to_string()),
    }
}

/// A refusal made before any row is read ([`rheon_polars::Refused`]):
/// `rheon.WrongTypeError` for a value or a column of the wrong
/// type, else the `ValueError`, with the message.
fn refused_err(r: rheon_polars::Refused) -> PyErr {
    if r.is_wrong_type() {
        wrong_type(r.into_string())
    } else {
        PyValueError::new_err(r.into_string())
    }
}

/// `rheon.ColumnNotFoundError(msg)`, or `rheon.polars`' subclass of it, which
/// derives from Polars' Python class too, once `rheon.polars` is imported
/// (`_errors.py`, `flavoured`); should the module not import, the
/// `ValueError` the class derives from is raised instead, with the same
/// message.
fn column_not_found(msg: String) -> PyErr {
    errors_class("ColumnNotFoundError", msg)
}

/// `rheon.WrongTypeError(msg)`, a `TypeError` and a `ValueError`
/// (`_errors.py`); should the module not import, the `ValueError` these
/// refusals raised before, with the same message.
pub(crate) fn wrong_type(msg: String) -> PyErr {
    errors_class("WrongTypeError", msg)
}

/// An instance of the class `name` that `rheon._errors.flavoured` picks (the
/// Polars-parented one once `rheon.polars` is imported, else the neutral
/// one), or the `ValueError` each of them derives from where it cannot be had.
fn errors_class(name: &str, msg: String) -> PyErr {
    Python::attach(|py| {
        match py
            .import("rheon._errors")
            .and_then(|m| m.call_method1("flavoured", (name,)))
            .and_then(|c| Ok(c.cast_into::<pyo3::types::PyType>()?))
        {
            Ok(cls) => PyErr::from_type(cls, msg),
            Err(_) => PyValueError::new_err(msg),
        }
    })
}

/// The error for a bank reached from a second thread while `fit_predict` is
/// running on the first (the GIL is released for the run), or for a
/// `fit_predict` reached while `predict` calls are still returning. Every
/// method takes its borrow this way, so the refusal is this message and not
/// pyo3's "Already mutably borrowed".
fn busy(what: &str) -> PyErr {
    let who = format!("ModelBank.{what}");
    PyRuntimeError::new_err(format!(
        "{who}: the bank is in use on another thread, and a bank is one ordered stream, \
         which cannot learn from two places at once (concurrent `predict` calls are fine). \
         Wait for the call to return, or give each thread its own bank."
    ))
}

/// One spec's output column, as an Arrow struct array a consumer reads once.
///
/// Use it to read a bank's output without Polars, from
/// ``ModelBank.fit_predict_arrow`` and ``ModelBank.predict_arrow``, which
/// return one per spec. For the output as Polars columns, use
/// ``ModelBank.fit_predict`` and ``ModelBank.predict``.
///
/// .. warning::
///     The Arrow output is **unstable**: it may change in any release
///     without that counting as a breaking change. Its input still arrives
///     as a Polars frame, since the path that would take Arrow in is not
///     built, so the pair is not yet in its final form. Under
///     ``RHEON_WARN_UNSTABLE=1``, the calls that return one issue
///     ``rheon.UnstableWarning``.
///
/// .. rubric:: Examples
///
/// This code reads ``df`` from `Example data
/// <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:
///
/// .. code-block:: python
///
///     spec = rp.spec.ewridge("ridge", targets=["y"], features=["x0", "x1"], half_life=100.0)
///     bank = rp.ModelBank([spec])
///     (struct,) = bank.fit_predict_arrow(df)        # one ArrowStruct per spec
///     column = pl.Series(struct.name, struct)        # read once, through __arrow_c_array__
///     print(struct.name, column.len())
///
/// .. code-block:: text
///
///     ridge 400
///
/// .. rubric:: See also
///
/// - ``ModelBank.fit_predict_arrow`` and ``ModelBank.predict_arrow``, which
///   return it.
///
/// .. rubric:: Notes
///
/// A consumer, such as ``pl.Series`` or pyarrow's ``pa.array``, calls
/// ``__arrow_c_array__`` and takes ownership of the two C structures it
/// returns. DuckDB reads only ``__arrow_c_stream__``, so give it
/// ``pl.Series(struct)``. Reading the array hands its buffers to the
/// consumer, so a second read raises ``ValueError`` rather than hand out
/// buffers already given away.
#[pyclass(name = "ArrowStruct", module = "rheon._rheon")]
struct PyArrowStruct {
    name: String,
    array: Option<StructArray>,
}

#[pymethods]
impl PyArrowStruct {
    /// The spec this struct is the output of. The capsule carries the field
    /// name, but `pl.Series(obj)` does not read it, so the caller names the
    /// series itself.
    #[getter]
    fn name(&self) -> &str {
        &self.name
    }

    /// The Arrow PyCapsule interface: a `(schema, array)` pair of capsules
    /// named `"arrow_schema"` and `"arrow_array"`, as the specification
    /// requires.
    ///
    /// `requested_schema` is accepted and ignored. The bank emits one layout,
    /// and the specification lets a producer return its own when it cannot
    /// honour a request.
    #[pyo3(signature = (requested_schema=None))]
    fn __arrow_c_array__(
        slf: &Bound<'_, Self>,
        requested_schema: Option<Bound<'_, PyAny>>,
    ) -> PyResult<(Py<PyAny>, Py<PyAny>)> {
        let _ = requested_schema;
        let py = slf.py();
        // The exclusive borrow, refused with a message of its own rather than
        // pyo3's "Already borrowed", as every `ModelBank` method takes its.
        let mut this = slf.try_borrow_mut().map_err(|_| {
            PyRuntimeError::new_err(
                "ArrowStruct.__arrow_c_array__(): this struct is being exported on another \
                 thread, and a struct exports once. Wait for that call to return, and read \
                 the array it gives.",
            )
        })?;
        let st = this.array.take().ok_or_else(|| {
            PyValueError::new_err(
                "ArrowStruct.__arrow_c_array__(): this struct has already been exported, and the \
                 Arrow PyCapsule interface hands its buffers to the consumer, so it can be read \
                 once. Keep what the first read built, such as its pl.Series or pyarrow \
                 array, and read that.",
            )
        })?;
        let (schema, array) = export_struct_to_c(&this.name, st);
        let schema = PyCapsule::new_with_value(py, schema, c"arrow_schema")?;
        let array = PyCapsule::new_with_value(py, array, c"arrow_array")?;
        Ok((schema.into_any().unbind(), array.into_any().unbind()))
    }
}

/// Each spec's struct array as an `ArrowStruct`, named after its spec.
fn wrap_arrow(specs: &[Spec], arrays: Vec<StructArray>) -> Vec<PyArrowStruct> {
    specs
        .iter()
        .zip(arrays)
        .map(|(s, st)| PyArrowStruct {
            name: s.name.clone(),
            array: Some(st),
        })
        .collect()
}

#[pymethods]
impl PyModelBank {
    /// A bank of `specs_json`'s specs, on the pool `threads` names
    /// (`threads_arg`).
    #[new]
    #[pyo3(signature = (specs_json, threads=None, max_total_bytes=None))]
    fn new(
        specs_json: &str,
        threads: Option<&Bound<'_, PyAny>>,
        max_total_bytes: Option<f64>,
    ) -> PyResult<Self> {
        let threads = threads_arg(threads)?;
        let specs = parse_specs(specs_json)?;
        let mut inner =
            Bank::new_with_total(specs, max_total_bytes).map_err(PyValueError::new_err)?;
        inner
            .set_threads(threads)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    /// The bytes the bank holds in all, as `max_total_bytes` counts them.
    fn total_bytes(slf: &Bound<'_, Self>) -> PyResult<u64> {
        let this = slf.try_borrow().map_err(|_| busy("total_bytes"))?;
        Ok(this.inner.total_bytes())
    }

    /// Run all specs over one chunk; returns the output struct columns only.
    ///
    /// The GIL is released for the run, so a second thread can reach this
    /// method while the first is inside it. The borrow refuses it -- a bank is
    /// one ordered stream and cannot be fed from two places at once -- and the
    /// refusal says so, rather than pyo3's "Already borrowed".
    ///
    /// `row_base` is the input row the chunk's first row is, for a caller
    /// that feeds an input in chunks: an error names the input's row.
    /// `learn_only` says the run keeps no prediction (`ModelBank.fit`):
    /// a spec whose embargo does not cover its formula targets' longest
    /// forward window then runs (docs/PLAN.md task 104). A parameter of the
    /// call, never a flag on the bank (review R2, P1).
    #[pyo3(signature = (df, row_base=0, learn_only=false))]
    fn fit_predict(
        slf: &Bound<'_, Self>,
        df: PyDataFrame,
        row_base: usize,
        learn_only: bool,
    ) -> PyResult<Vec<PySeries>> {
        let mut this = slf.try_borrow_mut().map_err(|_| busy("fit_predict"))?;
        let bank = &mut this.inner;
        let df = df.into();
        let cols = slf
            .py()
            .detach(|| bank.fit_predict_from_with(&df, row_base, learn_only))
            .map_err(|e| bank_err(&e))?;
        Ok(cols
            .into_iter()
            .map(|c| PySeries(c.take_materialized_series()))
            .collect())
    }

    /// Score one chunk against the bank as it stands (`Bank::predict`): the
    /// output columns `fit_predict` would produce, and no learning. A shared
    /// borrow, so scoring threads never refuse each other; only a
    /// `fit_predict` in flight does.
    #[pyo3(signature = (df, row_base=0))]
    fn predict(slf: &Bound<'_, Self>, df: PyDataFrame, row_base: usize) -> PyResult<Vec<PySeries>> {
        let this = slf.try_borrow().map_err(|_| busy("predict"))?;
        let bank = &this.inner;
        let df = df.into();
        let cols = slf
            .py()
            .detach(|| bank.predict_from(&df, row_base))
            .map_err(|e| bank_err(&e))?;
        Ok(cols
            .into_iter()
            .map(|c| PySeries(c.take_materialized_series()))
            .collect())
    }

    /// `fit_predict` with the output handed back as Arrow: one `ArrowStruct`
    /// per spec, each exposing `__arrow_c_array__`.
    ///
    /// The values are `fit_predict`'s exactly; what differs is the way out.
    /// `PySeries` reaches py-polars' private `_export`/`_import`, which is why
    /// this package carries a polars floor and why that interface promises no
    /// stability. The PyCapsule interface is public and standardised, and any
    /// Arrow consumer can read it (docs/PLAN.md task 86).
    ///
    /// The frame still arrives as a `PyDataFrame`; moving the input over is
    /// the other half of the work.
    fn fit_predict_arrow(slf: &Bound<'_, Self>, df: PyDataFrame) -> PyResult<Vec<PyArrowStruct>> {
        let mut this = slf
            .try_borrow_mut()
            .map_err(|_| busy("fit_predict_arrow"))?;
        let bank = &mut this.inner;
        let df = df.into();
        let arrays = slf
            .py()
            .detach(|| {
                bank.refuse_if_broken()?;
                let chunk = chunk_from_frame(&df, bank.specs())?;
                bank.fit_predict_arrow(&chunk)
            })
            .map_err(|e| bank_err(&e))?;
        Ok(wrap_arrow(bank.specs(), arrays))
    }

    /// `predict` with the output handed back as Arrow, as
    /// `fit_predict_arrow` is to `fit_predict`.
    fn predict_arrow(slf: &Bound<'_, Self>, df: PyDataFrame) -> PyResult<Vec<PyArrowStruct>> {
        let this = slf.try_borrow().map_err(|_| busy("predict_arrow"))?;
        let bank = &this.inner;
        let df = df.into();
        let arrays = slf
            .py()
            .detach(|| {
                bank.refuse_if_broken()?;
                let chunk = chunk_from_frame(&df, bank.specs())?;
                bank.predict_arrow(&chunk)
            })
            .map_err(|e| bank_err(&e))?;
        Ok(wrap_arrow(bank.specs(), arrays))
    }

    /// `Bank::save`: the filesystem's error becomes the `OSError` of its
    /// kind, with the path. A bank that refuses to be saved -- one a refused
    /// chunk left broken, or a state that cannot be written -- raises the
    /// `ValueError` `save_bytes` and pickle raise, and the file is not
    /// touched (review 2026-10-05, YA2: it raised a bare `OSError`).
    /// `Bank::save` serializes before it writes, so the refusal comes first,
    /// wrapped in `io::Error::other` ([`save_err`]).
    fn save(slf: &Bound<'_, Self>, path: &str) -> PyResult<()> {
        let this = slf.try_borrow().map_err(|_| busy("save"))?;
        // The serialization and the file's write run without the GIL, as
        // `fit_predict` does, so other threads run meanwhile (review
        // 2026-11-23, PYO3-3).
        let bank = &this.inner;
        slf.py()
            .detach(|| bank.save(std::path::Path::new(path)))
            .map_err(|e| save_err(path, e))
    }

    fn save_bytes(slf: &Bound<'_, Self>) -> PyResult<Vec<u8>> {
        let this = slf.try_borrow().map_err(|_| busy("save_bytes"))?;
        let bank = &this.inner;
        slf.py()
            .detach(|| bank.save_bytes())
            .map_err(PyValueError::new_err)
    }

    /// The state as JSON, for reading. `ValueError` when the state holds a
    /// value JSON cannot carry, rather than a quietly lossy export, and for
    /// a bank that refuses to be saved: a broken bank's state holds rows
    /// whose output was never returned, and the export handed out what
    /// `save` refuses (review 2026-10-05, YA2). `Bank::save_json_string`
    /// refuses it itself (review round 4, PA12), where this asked
    /// `save_bytes` first and paid a second msgpack encode of the whole
    /// state for the answer.
    #[pyo3(signature = (pretty = true))]
    fn save_json_string(slf: &Bound<'_, Self>, pretty: bool) -> PyResult<String> {
        let this = slf.try_borrow().map_err(|_| busy("save_json_string"))?;
        let bank = &this.inner;
        slf.py()
            .detach(|| bank.save_json_string(pretty))
            .map_err(PyValueError::new_err)
    }

    /// `Bank::load_bytes`; a refusal is a `ValueError` with its reason. The
    /// file itself is read on the Python side (`ModelBank.load`), so that a
    /// missing one is the `FileNotFoundError` `open` raises.
    #[staticmethod]
    ///
    /// `threads` is the loaded bank's pool, as for a new bank: the count is
    /// not in the state, so the file says nothing about it.
    #[pyo3(signature = (bytes, specs_json=None, threads=None, max_total_bytes=None))]
    fn load_bytes(
        py: Python<'_>,
        bytes: &[u8],
        specs_json: Option<&str>,
        threads: Option<&Bound<'_, PyAny>>,
        max_total_bytes: Option<f64>,
    ) -> PyResult<Self> {
        let threads = threads_arg(threads)?;
        let specs = specs_json.map(parse_specs).transpose()?;
        let mut inner = py
            .detach(|| Bank::load_bytes_with_total(bytes, specs.as_deref(), max_total_bytes))
            .map_err(PyValueError::new_err)?;
        inner
            .set_threads(threads)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    /// The `threads` count the bank was given, `None` for the process
    /// default.
    #[getter]
    fn threads(slf: &Bound<'_, Self>) -> PyResult<Option<usize>> {
        // Read under the bank's borrow as every other method is: a `&self`
        // read during a `fit_predict` on another thread raised PyO3's
        // "Already mutably borrowed" (review 2026-11-23, PYO3-1).
        let this = slf.try_borrow().map_err(|_| busy("threads"))?;
        Ok(this.inner.threads().asked())
    }

    /// Pickle and `copy.deepcopy` support, routed through the same versioned
    /// msgpack as `save_bytes`/`load_bytes` -- the state file already carries
    /// the specs, so one blob reconstructs the whole bank. Production users
    /// reach for pickle without asking (multiprocessing, joblib, caching), and
    /// "cannot pickle" is a worse answer than reusing the serialization that
    /// is already tested for exact resume. The `threads` count and
    /// `max_total_bytes` ride beside the state, not in it, so a copy runs on
    /// the pool the original did, under the same bound.
    #[allow(clippy::type_complexity)]
    fn __reduce__<'py>(
        slf: &Bound<'py, Self>,
    ) -> PyResult<(
        Bound<'py, PyAny>,
        (Vec<u8>, Option<String>, Option<usize>, Option<f64>),
    )> {
        let this = slf.try_borrow().map_err(|_| busy("pickle"))?;
        let bytes = this.inner.save_bytes().map_err(PyValueError::new_err)?;
        let loader = slf.py().get_type::<PyModelBank>().getattr("load_bytes")?;
        Ok((
            loader,
            (
                bytes,
                None,
                this.inner.threads().asked(),
                this.inner.max_total_bytes(),
            ),
        ))
    }

    /// Whether a chunk was refused, or its call stopped, after the bank had
    /// learned part of it (`Bank::is_broken`).
    #[getter]
    fn is_broken(slf: &Bound<'_, Self>) -> PyResult<bool> {
        let this = slf.try_borrow().map_err(|_| busy("is_broken"))?;
        Ok(this.inner.is_broken())
    }

    /// The readiness notices raised since the last call
    /// (`Bank::take_notices`), for the Python layer to warn with.
    fn take_notices(slf: &Bound<'_, Self>) -> PyResult<Vec<String>> {
        let mut this = slf.try_borrow_mut().map_err(|_| busy("take_notices"))?;
        Ok(this.inner.take_notices())
    }

    /// Hold the stale-row summary for a run's end, or not
    /// (`Bank::set_defer_step_back`).
    fn set_defer_step_back(slf: &Bound<'_, Self>, on: bool) -> PyResult<()> {
        let mut this = slf
            .try_borrow_mut()
            .map_err(|_| busy("set_defer_step_back"))?;
        this.inner.set_defer_step_back(on);
        Ok(())
    }

    /// The held stale-row summary (`Bank::take_step_back_summary`).
    fn take_step_back_summary(slf: &Bound<'_, Self>) -> PyResult<Vec<String>> {
        let mut this = slf
            .try_borrow_mut()
            .map_err(|_| busy("take_step_back_summary"))?;
        Ok(this.inner.take_step_back_summary())
    }

    /// Output struct field names per spec (in order), for schema inspection.
    fn output_fields(slf: &Bound<'_, Self>) -> PyResult<Vec<Vec<String>>> {
        let this = slf.try_borrow().map_err(|_| busy("output_fields"))?;
        Ok(this
            .inner
            .specs()
            .iter()
            .map(rheon_polars::output_fields)
            .collect())
    }

    /// The solves each group's failures are drawn from, where the model
    /// counts them (`lasso`), for `check()`'s failure rate.
    #[allow(clippy::type_complexity)]
    fn solve_attempts(slf: &Bound<'_, Self>) -> PyResult<Vec<Vec<(Option<String>, Option<u64>)>>> {
        let this = slf.try_borrow().map_err(|_| busy("solve_attempts"))?;
        this.inner
            .refuse_reading_if_broken()
            .map_err(PyValueError::new_err)?;
        Ok(this
            .inner
            .solve_attempts()
            .into_iter()
            .map(|per_spec| per_spec.into_iter().map(|(k, n)| (k.0, n)).collect())
            .collect())
    }

    /// Per spec, `(group_key_or_None, kinds)`: `tobit`'s rows per target by
    /// kind (exact, lower limit, upper limit, between a bracket's ends,
    /// crossed brackets), `None` for every other model, for `check()`.
    #[allow(clippy::type_complexity)]
    fn row_kinds(
        slf: &Bound<'_, Self>,
    ) -> PyResult<Vec<Vec<(Option<String>, Option<Vec<[u64; 5]>>)>>> {
        let this = slf.try_borrow().map_err(|_| busy("row_kinds"))?;
        this.inner
            .refuse_reading_if_broken()
            .map_err(PyValueError::new_err)?;
        Ok(this
            .inner
            .row_kinds()
            .into_iter()
            .map(|per_spec| per_spec.into_iter().map(|(k, n)| (k.0, n)).collect())
            .collect())
    }

    /// Per spec, `(group_key_or_None, held_rows)` waiting for delayed labels.
    #[allow(clippy::type_complexity)]
    fn held_counts(slf: &Bound<'_, Self>) -> PyResult<Vec<Vec<(Option<String>, u64)>>> {
        let this = slf.try_borrow().map_err(|_| busy("held_counts"))?;
        Ok(this
            .inner
            .held_counts()
            .into_iter()
            .map(|per_spec| per_spec.into_iter().map(|(k, n)| (k.0, n)).collect())
            .collect())
    }

    /// Per spec, `{group_key_or_None: count}` of jittered/failed solves.
    #[allow(clippy::type_complexity)]
    fn solve_failures(slf: &Bound<'_, Self>) -> PyResult<Vec<Vec<(Option<String>, u64)>>> {
        let this = slf.try_borrow().map_err(|_| busy("solve_failures"))?;
        this.inner
            .refuse_reading_if_broken()
            .map_err(PyValueError::new_err)?;
        Ok(this
            .inner
            .solve_failures()
            .into_iter()
            .map(|per_spec| per_spec.into_iter().map(|(k, n)| (k.0, n)).collect())
            .collect())
    }

    /// The EW accumulators behind a spec's fit (ENHANCEMENTS E30, E45), as
    /// flat tuples the Python layer reshapes into numpy arrays: see
    /// [`GramRow`]. `float32` writes the co-moment matrices (and the lagged
    /// ones) as float32, and `packed` the co-moments' upper triangle with the
    /// diagonal, row by row (task 229). Under `float32` an entry float32
    /// would round to infinity or below its normal range is refused,
    /// naming the column from `columns`, the Gram's axes (review 6, E-3).
    #[pyo3(signature = (spec, group=None, float32=false, packed=false, columns=None))]
    fn gram<'py>(
        slf: &Bound<'py, Self>,
        spec: usize,
        group: Option<Vec<Option<String>>>,
        float32: bool,
        packed: bool,
        columns: Option<Vec<String>>,
    ) -> PyResult<Vec<GramRowWithLags<'py>>> {
        let py = slf.py();
        let this = slf.try_borrow().map_err(|_| busy("gram"))?;
        let bytes = |v: &[f64]| gramfit::matrix_bytes(py, v, float32);
        let grams = this
            .inner
            .gram(spec, keys(group).as_deref())
            .map_err(PyValueError::new_err)?;
        if float32 {
            let names = columns.unwrap_or_default();
            for g in &grams {
                gramfit::check_float32(&g.comoments, g.k, None, &names)?;
                if let (Some(lags), Some(l)) = (&g.lags, &g.lag_comoments) {
                    gramfit::check_float32(l, g.k, Some(lags), &names)?;
                }
            }
        }
        Ok(grams
            .into_iter()
            .map(|g| {
                let m = g.targets.len();
                let como = if packed {
                    bytes(&rheon_polars::vech(&g.comoments, g.k))
                } else {
                    bytes(&g.comoments)
                };
                (
                    (
                        g.group.0,
                        g.instance,
                        g.k,
                        g.n_eff,
                        g.n_kish,
                        g.means,
                        como,
                        g.cross_moments,
                        g.target_weights,
                        g.target_means.unwrap_or_else(|| vec![f64::NAN; m]),
                        g.target_vars.unwrap_or_else(|| vec![f64::NAN; m]),
                        g.target_n_kish.unwrap_or_else(|| vec![None; m]),
                    ),
                    g.lags.zip(g.lag_comoments.map(|l| bytes(&l))),
                    (g.targets, g.means_by_target, g.cross_centred),
                )
            })
            .collect())
    }

    /// The coefficients behind a spec's fit, per (group, instance): the flat
    /// `coef` list the output reports, as of the last row learned from.
    #[pyo3(signature = (spec, group=None))]
    fn coef(
        slf: &Bound<'_, Self>,
        spec: usize,
        group: Option<Vec<Option<String>>>,
    ) -> PyResult<Vec<CoefRow>> {
        let this = slf.try_borrow().map_err(|_| busy("coef"))?;
        Ok(this
            .inner
            .coef(spec, keys(group).as_deref())
            .map_err(PyValueError::new_err)?
            .into_iter()
            .map(|c| (c.group.0, c.instance, c.n_eff, c.coef))
            .collect())
    }

    /// The output struct on the last row each stream learned from, per
    /// group (`Bank::last_row`): the sorted group keys and a struct series
    /// with one row per key.
    #[pyo3(signature = (spec, group=None))]
    fn last_row(
        slf: &Bound<'_, Self>,
        spec: usize,
        group: Option<Vec<Option<String>>>,
    ) -> PyResult<(Vec<Option<String>>, PySeries)> {
        let this = slf.try_borrow().map_err(|_| busy("last_row"))?;
        let (keys, col) = this
            .inner
            .last_row(spec, keys(group).as_deref())
            .map_err(PyValueError::new_err)?;
        Ok((
            keys.into_iter().map(|k| k.0).collect(),
            PySeries(col.take_materialized_series()),
        ))
    }

    /// What each group of these specs has been fed (`Bank::summary_table`),
    /// one row per (spec, group).
    #[pyo3(signature = (specs, group=None))]
    fn summary(
        slf: &Bound<'_, Self>,
        specs: Vec<usize>,
        group: Option<Vec<Option<String>>>,
    ) -> PyResult<PyDataFrame> {
        let this = slf.try_borrow().map_err(|_| busy("summary"))?;
        this.inner
            .summary_table(&specs, keys(group).as_deref())
            .map(PyDataFrame)
            .map_err(PyValueError::new_err)
    }

    /// Per-column statistics of what each group of a spec has been fed
    /// (`Bank::describe`), one row per (group, column).
    #[pyo3(signature = (spec, group=None))]
    fn describe(
        slf: &Bound<'_, Self>,
        spec: usize,
        group: Option<Vec<Option<String>>>,
    ) -> PyResult<PyDataFrame> {
        let this = slf.try_borrow().map_err(|_| busy("describe"))?;
        this.inner
            .describe(spec, keys(group).as_deref())
            .map(PyDataFrame)
            .map_err(PyValueError::new_err)
    }

    /// The groups that have closed and not been read (`Bank::closed_groups`),
    /// oldest first, as one long frame. `drop` removes them from the queue.
    #[pyo3(signature = (spec=None, drop=true))]
    fn closed_groups(
        slf: &Bound<'_, Self>,
        spec: Option<usize>,
        drop: bool,
    ) -> PyResult<PyDataFrame> {
        // A peek changes nothing, so it takes the shared borrow and runs
        // beside `predict` on other threads; only a drain needs the bank alone.
        let frame = if drop {
            let mut this = slf.try_borrow_mut().map_err(|_| busy("closed_groups"))?;
            this.inner.closed_groups(spec, true)
        } else {
            let this = slf.try_borrow().map_err(|_| busy("closed_groups"))?;
            this.inner.peek_closed_groups(spec)
        };
        Ok(PyDataFrame(frame.map_err(PyValueError::new_err)?))
    }

    /// The pairs of a `marginal` spec (`Bank::marginal`), one row per
    /// (group, instance, feature, target).
    #[pyo3(signature = (spec, group=None))]
    fn marginal(
        slf: &Bound<'_, Self>,
        spec: usize,
        group: Option<Vec<Option<String>>>,
    ) -> PyResult<PyDataFrame> {
        let this = slf.try_borrow().map_err(|_| busy("marginal"))?;
        this.inner
            .marginal(spec, keys(group).as_deref())
            .map(PyDataFrame)
            .map_err(PyValueError::new_err)
    }

    /// The nonlinear dependence table of a `dependence` spec (`Bank::dependence`),
    /// one row per (group, instance, feature, target).
    #[pyo3(signature = (spec, group=None))]
    fn dependence(
        slf: &Bound<'_, Self>,
        spec: usize,
        group: Option<Vec<Option<String>>>,
    ) -> PyResult<PyDataFrame> {
        let this = slf.try_borrow().map_err(|_| busy("dependence"))?;
        this.inner
            .dependence(spec, keys(group).as_deref())
            .map(PyDataFrame)
            .map_err(PyValueError::new_err)
    }

    /// A `kalman` spec's last observations, smoothed with every row so far
    /// (`Bank::smoothed_tail`): one row per group, instance, target and
    /// observation whose lag no row has yet completed.
    #[pyo3(signature = (spec, group=None))]
    fn smoothed_tail(
        slf: &Bound<'_, Self>,
        spec: usize,
        group: Option<Vec<Option<String>>>,
    ) -> PyResult<PyDataFrame> {
        let this = slf.try_borrow().map_err(|_| busy("smoothed_tail"))?;
        this.inner
            .smoothed_tail(spec, keys(group).as_deref())
            .map(PyDataFrame)
            .map_err(PyValueError::new_err)
    }

    /// An `audit` spec's counts (`Bank::audit`): `table` is `"columns"`,
    /// `"pairs"` or `"clock"`, and `pooled` merges the groups into one.
    #[pyo3(signature = (spec, group=None, table="columns", pooled=false))]
    fn audit(
        slf: &Bound<'_, Self>,
        spec: usize,
        group: Option<Vec<Option<String>>>,
        table: &str,
        pooled: bool,
    ) -> PyResult<PyDataFrame> {
        let this = slf.try_borrow().map_err(|_| busy("audit"))?;
        let table = rheon_polars::AuditTable::parse(table).map_err(PyValueError::new_err)?;
        this.inner
            .audit(spec, keys(group).as_deref(), table, pooled)
            .map(PyDataFrame)
            .map_err(PyValueError::new_err)
    }

    /// A `vector_ar` spec's fit read as a frame (`Bank::vector_ar`): `table`
    /// is `"irf"`, `"orth_irf"`, `"fevd"`, `"stability"`, `"mean"`,
    /// `"order"` or `"causality"`.
    #[pyo3(signature = (
        spec, group=None, table="irf", steps=10, se=false, caused=None, causing=None,
        kind=None
    ))]
    #[allow(clippy::too_many_arguments)]
    fn vector_ar(
        slf: &Bound<'_, Self>,
        spec: usize,
        group: Option<Vec<Option<String>>>,
        table: &str,
        steps: usize,
        se: bool,
        caused: Option<Vec<String>>,
        causing: Option<Vec<String>>,
        kind: Option<String>,
    ) -> PyResult<PyDataFrame> {
        let this = slf.try_borrow().map_err(|_| busy("vector_ar"))?;
        let table =
            rheon_polars::rheon_core::VectorArTable::parse(table).map_err(PyValueError::new_err)?;
        let read = rheon_polars::VectorArRead {
            steps,
            se,
            caused: caused.unwrap_or_default(),
            causing,
            kind,
        };
        this.inner
            .vector_ar(spec, keys(group).as_deref(), table, &read)
            .map(PyDataFrame)
            .map_err(PyValueError::new_err)
    }

    fn spec_names(slf: &Bound<'_, Self>) -> PyResult<Vec<String>> {
        let this = slf.try_borrow().map_err(|_| busy("spec_names"))?;
        Ok(this.inner.specs().iter().map(|s| s.name.clone()).collect())
    }

    /// The specs as JSON, so a loaded bank can show them as dicts again: as
    /// their writer gave them, without the defaults the bank pinned beside
    /// them (`Spec::pinned`), which the state file keeps.
    fn specs_json(slf: &Bound<'_, Self>) -> PyResult<String> {
        let this = slf.try_borrow().map_err(|_| busy("specs_json"))?;
        let given: Vec<Spec> = this
            .inner
            .specs()
            .iter()
            .map(|s| {
                let mut s = s.clone();
                s.pinned = None;
                s
            })
            .collect();
        serde_json::to_string(&given).map_err(|e| PyValueError::new_err(e.to_string()))
    }

    /// The groups these specs hold state for (`Bank::groups_table_at`), one
    /// row per (spec, group), the clock in the clock column's own dtype, and
    /// where `kind` names a clock, `ready` and `age` read at it.
    #[pyo3(signature = (specs, kind=None, f64_val=0.0, i64_val=0))]
    fn groups(
        slf: &Bound<'_, Self>,
        specs: Vec<usize>,
        kind: Option<&str>,
        f64_val: f64,
        i64_val: i64,
    ) -> PyResult<PyDataFrame> {
        let at = read_clock("groups", kind, f64_val, i64_val)?;
        let this = slf.try_borrow().map_err(|_| busy("groups"))?;
        this.inner
            .groups_table_at(&specs, at)
            .map(PyDataFrame)
            .map_err(|e| bank_err(&e))
    }

    /// Each group of a spec read at a clock (`Bank::readiness`): the sorted
    /// group keys, whether each would be ready, and its age as a series in
    /// the clock column's difference type.
    #[pyo3(signature = (spec, group=None, kind=None, f64_val=0.0, i64_val=0))]
    fn readiness(
        slf: &Bound<'_, Self>,
        spec: usize,
        group: Option<Vec<Option<String>>>,
        kind: Option<&str>,
        f64_val: f64,
        i64_val: i64,
    ) -> PyResult<(Vec<Option<String>>, Vec<bool>, PySeries)> {
        let at = read_clock("last_row", kind, f64_val, i64_val)?;
        let this = slf.try_borrow().map_err(|_| busy("readiness"))?;
        let r = this
            .inner
            .readiness(spec, keys(group).as_deref(), at)
            .map_err(|e| bank_err(&e))?;
        let dtype = this.inner.clock_dtypes().get(spec).and_then(Option::as_ref);
        let age = rheon_polars::age_column(dtype, "age", &r.age)
            .map_err(|e| bank_err(&e))?
            .take_materialized_series();
        Ok((
            r.groups.into_iter().map(|k| k.0).collect(),
            r.ready,
            PySeries(age),
        ))
    }

    /// The number of groups each spec holds state for.
    fn group_counts(slf: &Bound<'_, Self>) -> PyResult<Vec<usize>> {
        let this = slf.try_borrow().map_err(|_| busy("group_counts"))?;
        Ok(this.inner.group_counts())
    }

    /// Per spec: `(group, float clock, temporal clock in ns, integer
    /// clock)` for every group held, one of the three clocks set, or none
    /// before the first row and on a row-count clock. An integer clock is
    /// handed over as its integer (task 200), which a double would round.
    #[allow(clippy::type_complexity)]
    fn last_clocks(
        slf: &Bound<'_, Self>,
    ) -> PyResult<Vec<Vec<(Option<String>, Option<f64>, Option<i64>, Option<i64>)>>> {
        let this = slf.try_borrow().map_err(|_| busy("last_clocks"))?;
        this.inner
            .refuse_reading_if_broken()
            .map_err(PyValueError::new_err)?;
        Ok(this
            .inner
            .last_clocks()
            .into_iter()
            .map(|v| {
                v.into_iter()
                    .map(|(k, c)| match c {
                        Some(ClockValue::F64(t)) => (k.0, Some(t), None, None),
                        Some(ClockValue::Ns(ns)) => (k.0, None, Some(ns), None),
                        Some(ClockValue::I64(v)) => (k.0, None, None, Some(v)),
                        None => (k.0, None, None, None),
                    })
                    .collect()
            })
            .collect())
    }

    /// Per spec under `group_close = "monotone"`: `(largest group key read,
    /// whether the keys order as numbers)`, or `None` (review 2026-11-23,
    /// BANK-1).
    #[allow(clippy::type_complexity)]
    fn group_marks(slf: &Bound<'_, Self>) -> PyResult<Vec<Option<(Option<String>, bool)>>> {
        let this = slf.try_borrow().map_err(|_| busy("group_marks"))?;
        this.inner
            .refuse_reading_if_broken()
            .map_err(PyValueError::new_err)?;
        Ok(this
            .inner
            .group_marks()
            .into_iter()
            .map(|m| m.map(|(k, integer)| (k.0, integer)))
            .collect())
    }

    /// Per spec under `group_close = ["idle"]`: `(float clock, temporal
    /// clock in ns, integer clock)` of the newest row of weight above 0 it
    /// has read, one of the three set; `None` for every other spec and
    /// before the first such row. Every row before it was read, in
    /// whichever group (PLAN 707).
    #[allow(clippy::type_complexity)]
    fn close_floors(
        slf: &Bound<'_, Self>,
    ) -> PyResult<Vec<Option<(Option<f64>, Option<i64>, Option<i64>)>>> {
        let this = slf.try_borrow().map_err(|_| busy("close_floors"))?;
        this.inner
            .refuse_reading_if_broken()
            .map_err(PyValueError::new_err)?;
        Ok(this
            .inner
            .close_floors()
            .into_iter()
            .map(|c| {
                c.map(|c| match c {
                    ClockValue::F64(t) => (Some(t), None, None),
                    ClockValue::Ns(ns) => (None, Some(ns), None),
                    ClockValue::I64(v) => (None, None, Some(v)),
                })
            })
            .collect())
    }

    /// Per spec under `group_close = ["idle", "flag"]`, the groups a flag
    /// closed at a row at the spec's `close_floors` clock (PLAN 709):
    /// their rows there were learned. Empty for every other spec.
    fn close_flagged(slf: &Bound<'_, Self>) -> PyResult<Vec<Vec<Option<String>>>> {
        let this = slf.try_borrow().map_err(|_| busy("close_flagged"))?;
        this.inner
            .refuse_reading_if_broken()
            .map_err(PyValueError::new_err)?;
        Ok(this
            .inner
            .close_flagged()
            .into_iter()
            .map(|keys| keys.into_iter().map(|k| k.0).collect())
            .collect())
    }

    #[pyo3(signature = (keys, spec=None))]
    fn drop_groups(
        slf: &Bound<'_, Self>,
        keys: Vec<Option<String>>,
        spec: Option<usize>,
    ) -> PyResult<usize> {
        let mut this = slf.try_borrow_mut().map_err(|_| busy("drop_groups"))?;
        let keys: Vec<GroupKey> = keys.into_iter().map(GroupKey).collect();
        this.inner
            .drop_groups(&keys, spec)
            .map_err(PyValueError::new_err)
    }

    /// `Bank::drop_groups_before`: forget every group whose last counted
    /// row's clock is before the given one, `kind` as `drain_to` takes it.
    #[pyo3(signature = (kind, f64_val, i64_val, spec=None))]
    fn drop_groups_before(
        slf: &Bound<'_, Self>,
        kind: &str,
        f64_val: f64,
        i64_val: i64,
        spec: Option<usize>,
    ) -> PyResult<usize> {
        let cv = match kind {
            "f64" => ClockValue::F64(f64_val),
            "i64" => ClockValue::I64(i64_val),
            "ns" => ClockValue::Ns(i64_val),
            other => {
                return Err(PyValueError::new_err(format!(
                    "drop_groups: unknown clock kind {other:?}. Pass one of \"f64\", \"i64\", or \"ns\"."
                )));
            }
        };
        let mut this = slf.try_borrow_mut().map_err(|_| busy("drop_groups"))?;
        this.inner
            .drop_groups_before(cv, spec)
            .map_err(|e| bank_err(&e))
    }

    /// Per spec: `(clock_dtype_kind, tz, has_clock, has_duration)` so Python
    /// can validate and convert temporal / integer / float clock arguments
    /// cleanly for [`Self::drain_to`].
    #[allow(clippy::type_complexity)]
    fn clock_dtypes(
        slf: &Bound<'_, Self>,
    ) -> PyResult<Vec<(Option<String>, Option<String>, bool, bool)>> {
        let this = slf.try_borrow().map_err(|_| busy("clock_dtypes"))?;
        let dtypes = this.inner.clock_dtypes();
        Ok(this
            .inner
            .specs()
            .iter()
            .enumerate()
            .map(|(si, spec)| {
                let has_clock = spec.clock.is_some();
                let has_duration = spec.clock_spans().iter().any(|(_, sp)| sp.is_duration());
                let (kind, tz) = match dtypes.get(si).and_then(Option::as_ref) {
                    None => (None, None),
                    Some(rheon_polars::ClockDtype::Rows) => (Some("rows".to_string()), None),
                    Some(rheon_polars::ClockDtype::Numeric) => (Some("numeric".to_string()), None),
                    Some(rheon_polars::ClockDtype::Int(_)) => (Some("int".to_string()), None),
                    Some(rheon_polars::ClockDtype::Date) => (Some("date".to_string()), None),
                    Some(rheon_polars::ClockDtype::Datetime { tz, .. }) => {
                        (Some("datetime".to_string()), tz.clone())
                    }
                    Some(rheon_polars::ClockDtype::Duration { .. }) => {
                        (Some("duration".to_string()), None)
                    }
                };
                (kind, tz, has_clock, has_duration)
            })
            .collect())
    }

    /// Advance the clock to a time without feeding a row, releasing and
    /// learning every held row whose wait has matured (`Bank::drain_to`).
    #[pyo3(signature = (kind, f64_val, i64_val, spec=None, keys=None))]
    fn drain_to(
        slf: &Bound<'_, Self>,
        kind: &str,
        f64_val: f64,
        i64_val: i64,
        spec: Option<usize>,
        keys: Option<Vec<Option<String>>>,
    ) -> PyResult<u64> {
        let cv = match kind {
            "f64" => ClockValue::F64(f64_val),
            "i64" => ClockValue::I64(i64_val),
            "ns" => ClockValue::Ns(i64_val),
            other => {
                return Err(PyValueError::new_err(format!(
                    "drain_to: unknown clock kind {other:?}. Pass one of \"f64\", \"i64\", or \"ns\"."
                )));
            }
        };
        let mut this = slf.try_borrow_mut().map_err(|_| busy("drain_to"))?;
        let key_vec = keys.map(|ks| ks.into_iter().map(GroupKey).collect::<Vec<_>>());
        this.inner
            .drain_to_selected(cv, spec, key_vec.as_deref())
            .map_err(|e| bank_err(&e))
    }

    fn rows_fed(slf: &Bound<'_, Self>) -> PyResult<u64> {
        let this = slf.try_borrow().map_err(|_| busy("rows_fed"))?;
        Ok(this.inner.rows_fed())
    }
}

/// Refresh-time sampling (`rheon_polars::RefreshTime`, E58): fed frames of
/// the long input in stream order, it returns the grid points each chunk
/// completed. State lives across calls, so any chunking gives one grid.
#[pyclass(name = "RefreshTime", module = "rheon._rheon")]
struct PyRefreshTime {
    inner: rheon_polars::RefreshTime,
    series: String,
    clock: String,
    value: String,
    group: Option<String>,
    keep: Vec<String>,
}

#[pymethods]
impl PyRefreshTime {
    #[new]
    #[pyo3(signature = (names, series, clock, value, group=None, pairs=false, keep=None, age=false, skip_step_back=false, max_total_bytes=None, monotone=false))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        names: Vec<String>,
        series: String,
        clock: String,
        value: String,
        group: Option<String>,
        pairs: bool,
        keep: Option<Vec<String>>,
        age: bool,
        skip_step_back: bool,
        max_total_bytes: Option<f64>,
        monotone: bool,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: rheon_polars::RefreshTime::new(names, pairs)
                .map_err(PyValueError::new_err)?
                .with_age(age)
                .with_skip_step_back(skip_step_back)
                .with_monotone_close(monotone)
                .with_max_total_bytes(max_total_bytes)
                .map_err(PyValueError::new_err)?,
            series,
            clock,
            value,
            group,
            keep: keep.unwrap_or_default(),
        })
    }

    /// A sampler that goes on from a saved state (`RefreshTime::load_bytes`):
    /// `names` and `pairs` must be the ones it was saved with.
    #[staticmethod]
    #[pyo3(signature = (state, names, series, clock, value, group=None, pairs=false, keep=None, age=false, skip_step_back=false, max_total_bytes=None, monotone=false))]
    #[allow(clippy::too_many_arguments)]
    fn load_bytes(
        state: &[u8],
        names: Vec<String>,
        series: String,
        clock: String,
        value: String,
        group: Option<String>,
        pairs: bool,
        keep: Option<Vec<String>>,
        age: bool,
        skip_step_back: bool,
        max_total_bytes: Option<f64>,
        monotone: bool,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: rheon_polars::RefreshTime::load_bytes_with_close(
                state,
                names,
                pairs,
                group.is_some(),
                age,
                skip_step_back,
                monotone,
            )
            .and_then(|r| r.with_max_total_bytes(max_total_bytes))
            .map_err(PyValueError::new_err)?,
            series,
            clock,
            value,
            group,
            keep: keep.unwrap_or_default(),
        })
    }

    /// The state, written to `path` whole or not at all ([`save_err`]),
    /// without the GIL: the write syncs the file to disk, and other Python
    /// threads run meanwhile.
    fn save(slf: &Bound<'_, Self>, path: &str) -> PyResult<()> {
        let this = slf.try_borrow().map_err(|_| refresh_busy("save"))?;
        let inner = &this.inner;
        slf.py()
            .detach(|| inner.save(std::path::Path::new(path)))
            .map_err(|e| save_err(path, e))
    }

    /// The grid points completed by this chunk, in order; with `limit`, the
    /// rows after the one that completed the `limit`-th are not read
    /// (`RefreshTime::feed_limited`).
    ///
    /// The GIL is released for the run, as `fit_predict` releases it: the
    /// frame is owned here, and a chunk of an IO-plugin source otherwise
    /// stopped every other Python thread for its length (review round 4,
    /// SF12). A second thread that reaches the sampler meanwhile is
    /// refused by the borrow, with a sentence.
    #[pyo3(signature = (df, limit=None))]
    fn feed(slf: &Bound<'_, Self>, df: PyDataFrame, limit: Option<usize>) -> PyResult<PyDataFrame> {
        let mut this = slf.try_borrow_mut().map_err(|_| refresh_busy("feed"))?;
        // Destructured so the sampler and the column names are separate
        // borrows: `feed` needs `&mut` on the one and `&` on the others.
        let PyRefreshTime {
            inner,
            series,
            clock,
            value,
            group,
            keep,
        } = &mut *this;
        let cols = rheon_polars::RefreshCols {
            series,
            clock,
            value,
            group: group.as_deref(),
            keep,
        };
        let df = df.0;
        let out = slf
            .py()
            .detach(|| inner.feed_limited(&df, &cols, limit))
            .map_err(|e| run_err(&e, None))?;
        Ok(PyDataFrame(out))
    }

    /// Summary notices for stale rows dropped under `on_step_back = "skip"`.
    fn take_notices(slf: &Bound<'_, Self>) -> PyResult<Vec<String>> {
        let mut this = slf
            .try_borrow_mut()
            .map_err(|_| refresh_busy("take_notices"))?;
        Ok(this.inner.take_notices())
    }
}

/// The error for a sampler reached from a second thread while a call is on
/// the first (`feed` releases the GIL): one stream, fed from one place. It
/// was the bank's sentence, naming `ModelBank`, unreachable while `feed`
/// held the GIL (review round 4, SF12).
fn refresh_busy(what: &str) -> PyErr {
    // The class is private: its reader called `rp.stream.refresh_time`.
    let _ = what;
    PyRuntimeError::new_err(
        "rp.stream.refresh_time: a run of rp.stream.refresh_time is one ordered stream, and \
         this one is in use on another thread, so it cannot be fed from two places at once. \
         Wait for the call to return, or call rp.stream.refresh_time once in each thread.",
    )
}

/// `rp.stream.merge` (`rheon_polars::Merge`, docs/PLAN.md task 541): fed
/// chunks of each input, it gives the merged rows in clock order and says
/// which input's next chunk it needs.
#[pyclass(name = "Merge", module = "rheon._rheon")]
struct PyMerge {
    inner: rheon_polars::Merge,
}

#[derive(FromPyObject)]
enum PyRestart {
    Int(i128),
    Float(f64),
}

impl From<PyRestart> for rheon_polars::Restart {
    fn from(r: PyRestart) -> Self {
        match r {
            PyRestart::Int(n) => Self::Int(n),
            PyRestart::Float(x) => Self::Float(x),
        }
    }
}

/// The settings `Merge` and `Merge.load_bytes` take, and the schemas of
/// `frames`, empty frames of each input's columns.
#[allow(clippy::too_many_arguments)]
fn merge_parts(
    frames: Vec<PyDataFrame>,
    clock: String,
    source: String,
    group: Option<String>,
    restart: Option<PyRestart>,
    restart_text: Option<String>,
    carry: Option<Vec<String>>,
    skip_step_back: bool,
    monotone: bool,
    group_idle: Option<String>,
    group_close_on: Option<String>,
) -> PyResult<(Vec<polars::prelude::Schema>, rheon_polars::MergeConfig)> {
    // `group_idle` as the JSON of a span: a number of clock units or a
    // duration's text, as a spec's.
    let idle = group_idle
        .map(|t| serde_json::from_str::<rheon_polars::Span>(&t))
        .transpose()
        .map_err(|e| {
            PyValueError::new_err(format!(
                "rp.stream.merge: group_idle cannot be read ({e}). Give it as a number of clock \
                 units, or as a duration such as \"30m\"."
            ))
        })?;
    let schemas = frames
        .into_iter()
        .map(|f| f.0.schema().as_ref().clone())
        .collect();
    let cfg = rheon_polars::MergeConfig {
        clock,
        source,
        group,
        restart: restart.map(Into::into),
        restart_text,
        carry: carry.unwrap_or_default(),
        skip_step_back,
        monotone,
        close: rheon_polars::MergeClose {
            idle,
            flag: group_close_on,
        },
    };
    Ok((schemas, cfg))
}

#[pymethods]
impl PyMerge {
    #[new]
    #[pyo3(signature = (names, frames, clock, source, group=None, restart=None, restart_text=None, carry=None, skip_step_back=false, max_total_bytes=None, monotone=false, group_idle=None, group_close_on=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        names: Vec<String>,
        frames: Vec<PyDataFrame>,
        clock: String,
        source: String,
        group: Option<String>,
        restart: Option<PyRestart>,
        restart_text: Option<String>,
        carry: Option<Vec<String>>,
        skip_step_back: bool,
        max_total_bytes: Option<f64>,
        monotone: bool,
        group_idle: Option<String>,
        group_close_on: Option<String>,
    ) -> PyResult<Self> {
        let (schemas, cfg) = merge_parts(
            frames,
            clock,
            source,
            group,
            restart,
            restart_text,
            carry,
            skip_step_back,
            monotone,
            group_idle,
            group_close_on,
        )?;
        Ok(Self {
            inner: rheon_polars::Merge::new(names, schemas, cfg)
                .map_err(|e| run_err(&e, None))?
                .with_max_total_bytes(max_total_bytes)
                .map_err(PyValueError::new_err)?,
        })
    }

    /// A merge that goes on from a saved state (`Merge::load_bytes`).
    #[staticmethod]
    #[pyo3(signature = (state, names, frames, clock, source, group=None, restart=None, restart_text=None, carry=None, skip_step_back=false, max_total_bytes=None, monotone=false, group_idle=None, group_close_on=None))]
    #[allow(clippy::too_many_arguments)]
    fn load_bytes(
        state: &[u8],
        names: Vec<String>,
        frames: Vec<PyDataFrame>,
        clock: String,
        source: String,
        group: Option<String>,
        restart: Option<PyRestart>,
        restart_text: Option<String>,
        carry: Option<Vec<String>>,
        skip_step_back: bool,
        max_total_bytes: Option<f64>,
        monotone: bool,
        group_idle: Option<String>,
        group_close_on: Option<String>,
    ) -> PyResult<Self> {
        let (schemas, cfg) = merge_parts(
            frames,
            clock,
            source,
            group,
            restart,
            restart_text,
            carry,
            skip_step_back,
            monotone,
            group_idle,
            group_close_on,
        )?;
        Ok(Self {
            inner: rheon_polars::Merge::load_bytes(state, names, schemas, cfg)
                .map_err(|e| run_err(&e, None))?
                .with_max_total_bytes(max_total_bytes)
                .map_err(PyValueError::new_err)?,
        })
    }

    /// An empty frame of the merged rows' columns.
    fn empty(slf: &Bound<'_, Self>) -> PyResult<PyDataFrame> {
        let this = slf.try_borrow().map_err(|_| merge_busy())?;
        Ok(PyDataFrame(polars::prelude::DataFrame::empty_with_schema(
            this.inner.schema(),
        )))
    }

    /// The next chunk of input `i`.
    fn push(slf: &Bound<'_, Self>, i: usize, df: PyDataFrame) -> PyResult<()> {
        let mut this = slf.try_borrow_mut().map_err(|_| merge_busy())?;
        if i >= this.inner.len() {
            return Err(no_input(i));
        }
        let df = df.0;
        let inner = &mut this.inner;
        slf.py()
            .detach(|| inner.push(i, df))
            .map_err(|e| run_err(&e, None))
    }

    /// Input `i` has no more rows in this run.
    fn end(slf: &Bound<'_, Self>, i: usize) -> PyResult<()> {
        let mut this = slf.try_borrow_mut().map_err(|_| merge_busy())?;
        if i >= this.inner.len() {
            return Err(no_input(i));
        }
        this.inner.end(i);
        Ok(())
    }

    /// Merged rows, at most `limit`, and the input whose next chunk is
    /// needed, or `None` once every input's rows are out (`Merge::pull`).
    /// The GIL is released for the merge, as `RefreshTime.feed` releases it.
    #[pyo3(signature = (limit=None, hold=false))]
    fn pull(
        slf: &Bound<'_, Self>,
        limit: Option<usize>,
        hold: bool,
    ) -> PyResult<(PyDataFrame, Option<usize>)> {
        let mut this = slf.try_borrow_mut().map_err(|_| merge_busy())?;
        let inner = &mut this.inner;
        let (df, want) = slf
            .py()
            .detach(|| inner.pull(limit, hold))
            .map_err(|e| run_err(&e, None))?;
        Ok((PyDataFrame(df), want))
    }

    /// The state's bytes, made without the GIL, as a bank's are (review
    /// 584, P5-16).
    fn save_bytes(slf: &Bound<'_, Self>) -> PyResult<Vec<u8>> {
        let this = slf.try_borrow().map_err(|_| merge_busy())?;
        let inner = &this.inner;
        slf.py()
            .detach(|| inner.save_bytes())
            .map_err(PyValueError::new_err)
    }

    /// The state, written to `path` whole or not at all ([`save_err`]),
    /// without the GIL.
    fn save(slf: &Bound<'_, Self>, path: &str) -> PyResult<()> {
        let this = slf.try_borrow().map_err(|_| merge_busy())?;
        let inner = &this.inner;
        slf.py()
            .detach(|| inner.save(std::path::Path::new(path)))
            .map_err(|e| save_err(path, e))
    }

    /// Summary notices for stale rows dropped under `on_step_back = "skip"`.
    fn take_notices(slf: &Bound<'_, Self>) -> PyResult<Vec<String>> {
        let mut this = slf.try_borrow_mut().map_err(|_| merge_busy())?;
        Ok(this.inner.take_notices())
    }
}

/// The error for an input index past the merge's inputs.
fn no_input(i: usize) -> PyErr {
    PyValueError::new_err(format!(
        "rp.stream.merge: there is no input {i}. Give the index of an input the merge was built with."
    ))
}

/// The error for a merge reached from a second thread while a call is on
/// the first (`push` and `pull` release the GIL).
fn merge_busy() -> PyErr {
    PyRuntimeError::new_err(
        "rp.stream.merge: a run of rp.stream.merge is one ordered stream, and this one is in \
         use on another thread, so it cannot be fed from two places at once. Wait for the call \
         to return, or call rp.stream.merge once in each thread.",
    )
}

/// `rp.stream.with_windows` (`rheon_polars::WindowsRun`, docs/PLAN.md task 78):
/// fed a stream's chunks in order, it returns the rows each chunk resolved,
/// with every window's columns beside them. The rows a forward window holds
/// stay here, as the input's own chunks, until their horizons pass.
#[pyclass(name = "Windows", module = "rheon._rheon")]
struct PyWindows {
    inner: rheon_polars::WindowsRun,
}

/// The error for a run reached from a second thread while a call is on the
/// first: one stream, fed from one place.
fn windows_busy(what: &str) -> PyErr {
    // The class is private: its reader called `rp.stream.with_windows`.
    let _ = what;
    PyRuntimeError::new_err(
        "with_windows: the window run is in use on another thread, and a window run \
         is one ordered stream, which cannot be fed from two places at once. Wait for the call \
         to return, or give each thread a window run of its own.",
    )
}

#[pymethods]
impl PyWindows {
    /// A run of `config` (the JSON `rp.stream.with_windows` writes) over an input
    /// whose schema is `input`'s, a frame of no rows.
    #[new]
    #[pyo3(signature = (config, input, max_total_bytes=None))]
    fn new(config: &str, input: PyDataFrame, max_total_bytes: Option<f64>) -> PyResult<Self> {
        let config: rheon_polars::WindowsConfig =
            parse_json(config, "windows").map_err(PyValueError::new_err)?;
        // After the run is built, so the call's other refusals come first.
        let unread = config.refuse_unread_session_gap();
        let inner = rheon_polars::WindowsRun::new(config, input.0.schema()).map_err(refused_err)?;
        unread.map_err(refused_err)?;
        let inner = inner
            .with_max_total_bytes(max_total_bytes)
            .map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    /// A run that goes on from a saved state, which must have been saved by
    /// the same call.
    #[staticmethod]
    #[pyo3(signature = (state, config, input, max_total_bytes=None))]
    fn load_bytes(
        state: &[u8],
        config: &str,
        input: PyDataFrame,
        max_total_bytes: Option<f64>,
    ) -> PyResult<Self> {
        let config: rheon_polars::WindowsConfig =
            parse_json(config, "windows").map_err(PyValueError::new_err)?;
        let unread = config.refuse_unread_session_gap();
        let inner = rheon_polars::WindowsRun::load_bytes(state, config, input.0.schema())
            .map_err(refused_err)?;
        unread.map_err(refused_err)?;
        let inner = inner
            .with_max_total_bytes(max_total_bytes)
            .map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    /// The state, written to `path` whole or not at all. A run resumed on
    /// the same input skips its first `skip_on_resume` rows: under a slice,
    /// the rows of the input consumed so far (`consumed`). The state knows
    /// the input by its first row's clock and session, and by the last rows
    /// it read. A run on an
    /// input that starts elsewhere skips nothing when the clock policy
    /// takes its first row as a new start, or as a step forward on a clock
    /// column, and is refused otherwise. `input_ended` says the input ran out rather than a slice
    /// being satisfied: a skip still pending is then another input, refused
    /// (`ValueError`).
    #[pyo3(signature = (path, skip_on_resume=0, input_ended=false))]
    fn save(
        slf: &Bound<'_, Self>,
        path: &str,
        skip_on_resume: usize,
        input_ended: bool,
    ) -> PyResult<()> {
        let this = slf.try_borrow().map_err(|_| windows_busy("save"))?;
        // Without the GIL, as every save: the write syncs the file to disk.
        let inner = &this.inner;
        slf.py()
            .detach(|| inner.save_with(std::path::Path::new(path), skip_on_resume, input_ended))
            .map_err(|e| save_err(path, e))
    }

    /// The rows this chunk resolved, in order; with `limit`, rows are fed
    /// only until `limit` are out (`WindowsRun::feed`). The GIL is released
    /// for the run, as `fit_predict` releases it (review round 4, SF12): a
    /// 100,000-row chunk of the IO-plugin source otherwise stopped every
    /// other Python thread for its length.
    #[pyo3(signature = (df, limit=None))]
    fn feed(slf: &Bound<'_, Self>, df: PyDataFrame, limit: Option<usize>) -> PyResult<PyDataFrame> {
        let mut this = slf.try_borrow_mut().map_err(|_| windows_busy("feed"))?;
        let run = &mut this.inner;
        let df = df.0;
        let out = slf
            .py()
            .detach(|| run.feed(&df, limit))
            .map_err(|e| run_err(&e, None))?;
        Ok(PyDataFrame(out))
    }

    /// The end of the input: every row still held, its open forward windows
    /// null. The GIL is released for it, as for `feed`.
    fn finish(slf: &Bound<'_, Self>) -> PyResult<PyDataFrame> {
        let mut this = slf.try_borrow_mut().map_err(|_| windows_busy("finish"))?;
        let run = &mut this.inner;
        let out = slf
            .py()
            .detach(|| run.finish())
            .map_err(|e| run_err(&e, None))?;
        Ok(PyDataFrame(out))
    }

    /// The whole input is fed and the state is about to be saved: the rows
    /// resolved by reading the windows waiting on the last stamp as they
    /// stand. The GIL is released for it, as for `feed`.
    fn settle(slf: &Bound<'_, Self>) -> PyResult<PyDataFrame> {
        let mut this = slf.try_borrow_mut().map_err(|_| windows_busy("settle"))?;
        let run = &mut this.inner;
        let out = slf
            .py()
            .detach(|| run.settle())
            .map_err(|e| run_err(&e, None))?;
        Ok(PyDataFrame(out))
    }

    /// The columns the windows read: what a source reads however narrow
    /// the query's projection.
    fn needed(slf: &Bound<'_, Self>) -> PyResult<Vec<String>> {
        let this = slf.try_borrow().map_err(|_| windows_busy("needed"))?;
        Ok(this.inner.needed())
    }

    /// Rows of this run's input the run consumed, skipped or fed: what a
    /// run resumed on the same input must skip.
    fn consumed(slf: &Bound<'_, Self>) -> PyResult<usize> {
        let this = slf.try_borrow().map_err(|_| windows_busy("consumed"))?;
        Ok(this.inner.consumed())
    }

    /// The warning a cross-group operator or a profile raised, once a run,
    /// when a stamp or a row took its state past half of its
    /// `max_state_bytes`; taken by the call.
    fn take_warning(slf: &Bound<'_, Self>) -> PyResult<Option<String>> {
        let mut this = slf
            .try_borrow_mut()
            .map_err(|_| windows_busy("take_warning"))?;
        Ok(this.inner.take_warning())
    }

    /// Summary notices for stale rows skipped under `on_step_back = "skip"`.
    fn take_notices(slf: &Bound<'_, Self>) -> PyResult<Vec<String>> {
        let mut this = slf
            .try_borrow_mut()
            .map_err(|_| windows_busy("take_notices"))?;
        Ok(this.inner.take_notices())
    }
}

/// The name of the format `path`'s extension says it is, or a `ValueError`
/// naming the extensions the runner knows. One extension table, in Rust.
#[pyfunction]
#[pyo3(signature = (path, who="closed_groups"))]
fn format_of_path(path: &str, who: &str) -> PyResult<&'static str> {
    // Python reads a path's format only for `closed_groups=`; `who` is the
    // call and its keyword, `lf.rheon.fit_predict: closed_groups`.
    rheon_polars::Format::from_path_named(std::path::Path::new(path), who, "")
        .map(|f| f.name())
        .map_err(PyValueError::new_err)
}

/// `df` as the runner's CSV carries it (`rheon_polars::csv_flat`): each
/// list column as JSON text. A nested column it cannot carry is a
/// `ValueError` naming it.
#[pyfunction]
#[pyo3(signature = (df, who="closed_groups"))]
fn csv_flat(df: PyDataFrame, who: &str) -> PyResult<PyDataFrame> {
    rheon_polars::csv_flat(&df.0, who)
        .map(PyDataFrame)
        .map_err(|e| run_err(&e, None))
}

/// `df` written to `path` in the format its extension names, by the
/// runner's own writer (`rheon_polars::write_frame`), so the bytes are
/// the command line's. A file that cannot be written is the `OSError` of
/// its kind, naming it.
#[pyfunction]
#[pyo3(signature = (df, path, who="closed_groups"))]
fn write_frame(py: Python<'_>, df: PyDataFrame, path: &str, who: &str) -> PyResult<()> {
    let name = path;
    let path = std::path::Path::new(path);
    let format =
        rheon_polars::Format::from_path_named(path, who, "").map_err(PyValueError::new_err)?;
    let who = format!("{who} \"{}\"", path.display());
    py.detach(|| rheon_polars::write_frame(path, format, df.0, &who))
        .map_err(|e| run_err(&e, Some(name)))
}

/// One of `rheon_core::special`'s functions, elementwise over equal-length
/// lists (`a`, `b` ignored where the function does not take them), for the
/// tests that check each against `scipy.special`. A name it does not know
/// is a `ValueError`.
#[pyfunction]
fn special_function(name: &str, a: Vec<f64>, b: Vec<f64>, x: Vec<f64>) -> PyResult<Vec<f64>> {
    use rheon_polars::rheon_core::special as sp;
    let f: fn(f64, f64, f64) -> f64 = match name {
        "ln_gamma" => |_, _, x| sp::ln_gamma(x),
        "digamma" => |_, _, x| sp::digamma(x),
        "trigamma" => |_, _, x| sp::trigamma(x),
        "ln_beta" => |a, b, _| sp::ln_beta(a, b),
        "gamma_p" => |a, _, x| sp::gammainc(a, x),
        "gamma_q" => |a, _, x| sp::gammaincc(a, x),
        "gamma_p_inv" => |a, _, x| sp::gamma_p_inv(a, x),
        "gamma_q_inv" => |a, _, x| sp::gamma_q_inv(a, x),
        "beta_inc" => sp::betainc,
        "beta_inc_c" => sp::beta_inc_c,
        "beta_inc_inv" => sp::beta_inc_inv,
        "norm_cdf" => |_, _, x| sp::norm_cdf(x),
        "ndtri" => |_, _, x| sp::ndtri(x),
        "norm_ppf" => |_, _, x| sp::norm_ppf(x),
        "bessel_k0e" => |_, _, x| sp::bessel_k0e(x),
        "bessel_k1e" => |_, _, x| sp::bessel_k1e(x),
        _ => {
            return Err(PyValueError::new_err(format!(
                "special_function: there is no special function {name:?}. Give one of ln_gamma, \
                 digamma, trigamma, ln_beta, gamma_p, gamma_q, gamma_p_inv, gamma_q_inv, \
                 beta_inc, beta_inc_c, beta_inc_inv, norm_cdf, ndtri, norm_ppf, bessel_k0e or \
                 bessel_k1e."
            )));
        }
    };
    let n = x.len();
    if a.len() != n || b.len() != n {
        return Err(PyValueError::new_err(
            "special_function: a, b and x have different lengths. Give three lists of one length.",
        ));
    }
    Ok((0..n).map(|i| f(a[i], b[i], x[i])).collect())
}

/// The bank's `chunk_size` when a caller does not say.
#[pyfunction]
fn default_chunk_size() -> usize {
    rheon_polars::DEFAULT_CHUNK_SIZE
}

/// Fill, validate and build a single spec, as the bank does
/// (`Spec::check`; raises ValueError with the reason).
#[pyfunction]
fn validate_spec(spec_json: &str) -> PyResult<()> {
    let mut spec: Spec = from_json(spec_json).map_err(PyValueError::new_err)?;
    spec.check().map_err(PyValueError::new_err)
}

/// The output index as a frame: one row per field with the machine values
/// its name encodes (`rheon_polars::output_index_frame`). A frame rather
/// than JSON, which has no infinity: an infinite half-life read null.
#[pyfunction]
fn spec_output_index(spec_json: &str) -> PyResult<PyDataFrame> {
    let mut spec: Spec = from_json(spec_json).map_err(PyValueError::new_err)?;
    spec.check().map_err(PyValueError::new_err)?;
    rheon_polars::output_index_frame(&spec)
        .map(PyDataFrame)
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Every coefficient of a spec's output as a frame: the `coef` field and
/// position it sits at, the column name `unnest` gives it, and the machine
/// values (`rheon_polars::coef_fields_frame`).
#[pyfunction]
fn spec_coef_fields(spec_json: &str) -> PyResult<PyDataFrame> {
    let mut spec: Spec = from_json(spec_json).map_err(PyValueError::new_err)?;
    spec.check().map_err(PyValueError::new_err)?;
    rheon_polars::coef_fields_frame(&spec)
        .map(PyDataFrame)
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Output field names for a spec, without building a bank.
#[pyfunction]
fn spec_output_fields(spec_json: &str) -> PyResult<Vec<String>> {
    let mut spec: Spec = from_json(spec_json).map_err(PyValueError::new_err)?;
    spec.check().map_err(PyValueError::new_err)?;
    Ok(rheon_polars::output_fields(&spec))
}

/// What a spec resolves to where it leaves a parameter out, as JSON: the
/// model's configuration as the bank builds it, the values the model derives
/// from it, the stream's settings and the clock policy
/// (`rheon_polars::resolved_defaults`). The API snapshot renders it for
/// every kind, so a moved default is a diff there.
#[pyfunction]
fn resolved_defaults(spec_json: &str) -> PyResult<String> {
    let spec: Spec = from_json(spec_json).map_err(PyValueError::new_err)?;
    let resolved = rheon_codec::resolved_defaults(&spec).map_err(PyValueError::new_err)?;
    serde_json::to_string(&resolved).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// The version of the compiled extension, which equals
/// ``rheon.__version__`` in a consistent install.
///
/// Use it to check that the Python package and its compiled part come from
/// the same build, such as after a partial upgrade.
///
/// .. rubric:: Returns
///
/// ``str``: the version, such as ``"1.4.0"``.
///
/// .. rubric:: Examples
///
/// .. code-block:: python
///
///     print(rp.native_version() == rp.__version__)
///
/// .. code-block:: text
///
///     True
#[pyfunction]
fn native_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// A duration's length in nanoseconds, from polars' duration text
/// (`"10m"`, `"1h30m"`); ValueError says what is wrong with the text.
#[pyfunction]
fn parse_duration(text: &str) -> PyResult<i64> {
    rheon_polars::parse_duration(text).map_err(PyValueError::new_err)
}

/// The text a duration of `ns` nanoseconds is written as: `"10m"`.
#[pyfunction]
fn format_duration(ns: i128) -> String {
    rheon_polars::format_duration(ns)
}

/// The P² estimate (Jain and Chlamtac 1985) at each of `levels`, read after
/// every one of `values` in turn: one list a level, as long as `values`. A
/// value that is not finite is not seen, and the read before it repeats.
/// The core's estimate itself, with no clock, weight or group: what the
/// comparison with river's `stats.Quantile` runs, row for row.
#[pyfunction]
fn psquared_reads(values: Vec<f64>, levels: Vec<f64>) -> PyResult<Vec<Vec<Option<f64>>>> {
    let mut est =
        rheon_polars::rheon_core::PSquared::new(&levels).map_err(PyValueError::new_err)?;
    let mut out = vec![Vec::with_capacity(values.len()); levels.len()];
    for v in values {
        est.update(v);
        for (l, reads) in out.iter_mut().enumerate() {
            reads.push(est.get(l));
        }
    }
    Ok(out)
}

/// The SARIMA(X) filter at fixed parameters over one series, row by row:
/// each row's prediction of the differenced value and of the value, from
/// the rows before it (NaN where none can be formed). `params` is
/// statsmodels' flat vector in `SARIMAX(...).param_names`' order, `exog`
/// a row of regressors a row, and a null value a slot not observed. The
/// core's filter itself, with no clock, weight or group: what the
/// comparison with statsmodels' `SARIMAX.filter` runs, row for row.
#[pyfunction]
#[pyo3(signature = (y, order, seasonal_order, params, exog=None))]
fn sarima_filter(
    y: Vec<Option<f64>>,
    order: [usize; 3],
    seasonal_order: [usize; 4],
    params: Vec<f64>,
    exog: Option<Vec<Vec<f64>>>,
) -> PyResult<(Vec<f64>, Vec<f64>)> {
    use rheon_polars::rheon_core::{Sarima, SarimaCfg, SarimaParams};
    let k = exog.as_ref().and_then(|x| x.first()).map_or(0, Vec::len);
    if exog
        .as_ref()
        .is_some_and(|x| x.len() != y.len() || x.iter().any(|r| r.len() != k))
    {
        return Err(PyValueError::new_err(
            "sarima_filter: exog must hold one row of the same length for each value of y. \
             Give one row of features for each value of y.",
        ));
    }
    let prm = SarimaParams::from_flat(&params, k, order, seasonal_order).ok_or_else(|| {
        PyValueError::new_err(format!(
            "sarima_filter: params holds {} values, which is not the orders' count. Give one \
             value for each parameter of the orders, in SARIMAX's param_names order.",
            params.len()
        ))
    })?;
    let mut model = Sarima::new(SarimaCfg {
        n_targets: 1,
        n_features: k,
        order,
        seasonal_order,
        params: vec![prm],
        spacing: 1.0,
        min_weight: 0.0,
        // The most a group's state may hold: a season of 168 or more is
        // filtered here whatever the bank's default cap would say.
        max_state_bytes: Some(64 << 20),
        decay: rheon_core::Decay::Halflife(f64::INFINITY),
        estimate: None,
    })
    .map_err(PyValueError::new_err)?;
    let (mut w_hat, mut y_hat) = (Vec::with_capacity(y.len()), Vec::with_capacity(y.len()));
    let none: Vec<f64> = Vec::new();
    for (t, v) in y.into_iter().enumerate() {
        let x = exog.as_ref().map_or(&none, |x| &x[t]);
        let (w, p) = model.filter_row(x, &[v.filter(|v| v.is_finite())], 0)[0];
        w_hat.push(w);
        y_hat.push(p);
    }
    Ok((w_hat, y_hat))
}

/// The merging t-digest's estimate at each of `levels` after every one of
/// `values` (each of weight 1) at `compression`: the core's digest itself,
/// with no clock, weight or group, which the agreement test with the
/// `tdigest` package reads.
#[pyfunction]
fn tdigest_quantiles(
    values: Vec<f64>,
    compression: f64,
    levels: Vec<f64>,
) -> PyResult<Vec<Option<f64>>> {
    let mut est =
        rheon_polars::rheon_core::TDigest::new(compression).map_err(PyValueError::new_err)?;
    for v in values {
        est.update(v, 1.0);
    }
    Ok(est.quantiles(&levels))
}

/// What the merging t-digest reads after `values` (each of weight 1) at
/// `compression`, as `(mean, weight)`: the rows themselves before the first
/// merge, the centroids with the buffer merged into a copy after it. What
/// the partial-mass tail mean is read from, for the definition test.
#[pyfunction]
fn tdigest_centroids(values: Vec<f64>, compression: f64) -> PyResult<Vec<(f64, f64)>> {
    let mut est =
        rheon_polars::rheon_core::TDigest::new(compression).map_err(PyValueError::new_err)?;
    for v in values {
        est.update(v, 1.0);
    }
    Ok(est.read_points())
}

/// The merging t-digest's tail mean (expected shortfall) at each of
/// `levels` after `values` (each of weight 1) at `compression`, the lower
/// tail below a level of 0.5 and the upper at or above it: the core's digest
/// itself, which the agreement test with the `tdigest` package's trimmed
/// mean and the exact tail mean reads.
#[pyfunction]
fn tdigest_tail_means(
    values: Vec<f64>,
    compression: f64,
    levels: Vec<f64>,
) -> PyResult<Vec<Option<f64>>> {
    let mut est =
        rheon_polars::rheon_core::TDigest::new(compression).map_err(PyValueError::new_err)?;
    for v in values {
        est.update(v, 1.0);
    }
    Ok(est
        .quantiles_and_tails(&levels)
        .into_iter()
        .map(|r| r.map(|(_, es)| es))
        .collect())
}

/// A store's buckets as `(key, weight)`, ascending by key.
type Buckets = Vec<(i32, f64)>;

/// The DDSketch's buckets after `values` (each of weight 1) at `relative_accuracy`: the
/// positive store's and the negative store's `(key, weight)` pairs and the
/// zero count, which the agreement test with the `ddsketch` package reads.
#[pyfunction]
fn ddsketch_buckets(values: Vec<f64>, relative_accuracy: f64) -> PyResult<(Buckets, Buckets, f64)> {
    use rheon_polars::rheon_core::{DdSketch, DdSketchMapping, DdSketchSlot};
    let map = DdSketchMapping::new(relative_accuracy).map_err(PyValueError::new_err)?;
    let mut d = DdSketch::default();
    for v in values.into_iter().filter(|v| v.is_finite()) {
        d.add(&map, DdSketchSlot::of(&map, v), 1.0, false);
    }
    Ok((
        d.positive().buckets().collect(),
        d.negative().buckets().collect(),
        d.zero_weight(),
    ))
}

/// The decayed DDSketch's positive buckets after `values` (each of weight
/// 1, a clock step of 1 apart) at `relative_accuracy` and `half_life`, and the factor
/// each step multiplied by: the model's own decayed form, which the
/// rounding-bound test holds against exact sums.
#[pyfunction]
fn ddsketch_decayed_buckets(
    values: Vec<f64>,
    relative_accuracy: f64,
    half_life: f64,
) -> PyResult<(Buckets, f64)> {
    use rheon_polars::rheon_core::{
        DdSketchModel, DdSketchModelCfg, Decay, OnlineModel, WindowClosed,
    };
    let decay = Decay::Halflife(half_life);
    let mut m = DdSketchModel::new(DdSketchModelCfg {
        n_targets: 1,
        relative_accuracy,
        levels: vec![0.25],
        window_rows: None,
        window_clock: None,
        closed: WindowClosed::Right,
        decay,
        max_state_bytes: Some(1 << 26),
    })
    .map_err(PyValueError::new_err)?;
    for v in values {
        m.step(&[], &[Some(v)], 1.0, 1.0);
    }
    Ok((
        m.sketch(0).positive().buckets().collect(),
        decay.factor(1.0),
    ))
}

/// The mapping's `gamma` and multiplier `ln 2 / ln gamma` at `relative_accuracy`, the
/// two doubles its representatives are read from.
#[pyfunction]
fn ddsketch_mapping(relative_accuracy: f64) -> PyResult<(f64, f64)> {
    let map = rheon_polars::rheon_core::DdSketchMapping::new(relative_accuracy)
        .map_err(PyValueError::new_err)?;
    Ok((map.gamma(), map.multiplier()))
}

/// The representative of each of `keys` at `relative_accuracy`.
#[pyfunction]
fn ddsketch_values(keys: Vec<i32>, relative_accuracy: f64) -> PyResult<Vec<f64>> {
    let map = rheon_polars::rheon_core::DdSketchMapping::new(relative_accuracy)
        .map_err(PyValueError::new_err)?;
    Ok(keys.into_iter().map(|k| map.value(k)).collect())
}

/// The DDSketch's quantile and tail mean at each of `levels` after `values`
/// of `weights` at `relative_accuracy`: the core's sketch itself, with no clock or
/// group, which the agreement tests read.
#[pyfunction]
fn ddsketch_reads(
    values: Vec<f64>,
    weights: Vec<f64>,
    relative_accuracy: f64,
    levels: Vec<f64>,
) -> PyResult<Vec<Option<(f64, f64)>>> {
    use rheon_polars::rheon_core::{DdSketch, DdSketchMapping, DdSketchSlot};
    if values.len() != weights.len() {
        return Err(PyValueError::new_err(
            "ddsketch_reads: values and weights must be as long as each other. Give one \
             weight a value.",
        ));
    }
    let map = DdSketchMapping::new(relative_accuracy).map_err(PyValueError::new_err)?;
    let mut d = DdSketch::default();
    for (v, w) in values.into_iter().zip(weights) {
        if v.is_finite() && w > 0.0 && w.is_finite() {
            d.add(&map, DdSketchSlot::of(&map, v), w, false);
        }
    }
    Ok(d.reads(&levels))
}

/// The parameters measured in clock units, which take a duration under a
/// temporal clock, keyed `"*"` for the shared ones and by model `type` for
/// the rest; and the rates per clock unit, which a temporal clock refuses
/// (docs/PLAN.md task 88).
#[pyfunction]
#[allow(clippy::type_complexity)]
fn spec_clock_fields() -> (
    Vec<(&'static str, Vec<&'static str>)>,
    Vec<(&'static str, Vec<&'static str>)>,
) {
    let table = |t: &[(&'static str, &'static [&'static str])]| {
        t.iter()
            .map(|(owner, fields)| (*owner, fields.to_vec()))
            .collect()
    };
    (
        table(rheon_polars::CLOCK_FIELDS),
        table(rheon_polars::CLOCK_RATES),
    )
}

/// The version of the state file's layout that this build writes.
///
/// Use it to tell whether this build can load a state file:
/// :meth:`rheon.ModelBank.load` refuses a file written under a
/// higher version, and one below the oldest version this build loads.
///
/// .. rubric:: Returns
///
/// ``int``: the version, which rises with every change to the layout.
///
/// .. rubric:: Examples
///
/// .. code-block:: python
///
///     version = rp.schema_version()     # the layout a saved state file has
#[pyfunction]
fn schema_version() -> u32 {
    rheon_core::SCHEMA_VERSION
}

/// Size of the thread pool a ``threads`` argument names.
///
/// ``threads=None`` is the process default, built at the first call that
/// uses it from ``RHEON_MAX_THREADS`` (unset or ``0``: one thread
/// per core) and never resized; this builds it if nothing has yet. An
/// integer ``n`` is a pool of ``n`` threads, which this checks and does not
/// build. Polars' own pool, ``POLARS_MAX_THREADS``, is separate --
/// ``pl.thread_pool_size()`` reports that one.
///
/// Raises ``ValueError`` when the variable is set to anything but a
/// non-negative integer, and as ``ModelBank`` does for a ``threads`` it
/// refuses.
#[pyfunction]
#[pyo3(signature = (threads=None))]
fn thread_pool_size(threads: Option<&Bound<'_, PyAny>>) -> PyResult<usize> {
    rheon_polars::thread_pool_size(threads_arg(threads)?)
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// A `threads` argument as a count: `None`, or an integer of 1 or more --
/// anything `operator.index` reads as one, numpy's integers included (task
/// 269, D-6). A bool, a float or any other type is a `TypeError`, and 0 or
/// a negative integer a `ValueError`, each with
/// `rheon_polars::threads_refusal`'s text, which
/// `rheon._bank._check_threads` raises too; a count above
/// `rheon_polars::max_threads` is a `ValueError` with
/// `rheon_polars::threads_too_many`'s, before any pool is built.
pub(crate) fn threads_arg(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Option<usize>> {
    let Some(obj) = obj.filter(|o| !o.is_none()) else {
        return Ok(None);
    };
    let shown = || {
        obj.repr()
            .map_or_else(|_| "?".to_string(), |r| r.to_string())
    };
    let refused =
        || pyo3::exceptions::PyTypeError::new_err(rheon_polars::threads_refusal(&shown()));
    if obj.is_instance_of::<pyo3::types::PyBool>() {
        return Err(refused());
    }
    let index = obj
        .py()
        .import("operator")
        .and_then(|m| m.getattr("index"))
        .and_then(|f| f.call1((obj,)))
        .map_err(|_| refused())?;
    match index.extract::<i64>() {
        Ok(n) if n >= 1 => match usize::try_from(n) {
            Ok(n) if n <= rheon_polars::max_threads() => Ok(Some(n)),
            _ => Err(PyValueError::new_err(rheon_polars::threads_too_many(
                &shown(),
            ))),
        },
        Ok(_) => Err(PyValueError::new_err(rheon_polars::threads_refusal(
            &shown(),
        ))),
        // An integer too large for i64 is a count above the bound, refused
        // as one, before any pool is built.
        Err(_) if index.gt(0).unwrap_or(false) => Err(PyValueError::new_err(
            rheon_polars::threads_too_many(&shown()),
        )),
        Err(_) => Err(PyValueError::new_err(rheon_polars::threads_refusal(
            &shown(),
        ))),
    }
}

/// The most threads one pool may have (`rheon_polars::max_threads`).
#[pyfunction]
fn max_threads() -> usize {
    rheon_polars::max_threads()
}

/// The text that refuses a `threads` above [`max_threads`], `shown` as the
/// caller wrote it, which `rheon._bank._check_threads` raises.
#[pyfunction]
fn threads_too_many(shown: &str) -> String {
    rheon_polars::threads_too_many(shown)
}

/// The pool a `threads` argument names ([`threads_arg`]).
pub(crate) fn threads_pool(obj: Option<&Bound<'_, PyAny>>) -> PyResult<rheon_polars::Threads> {
    rheon_polars::Threads::new(threads_arg(obj)?).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Every model this build can construct, as spec `type` names. What the
/// Python builders and the per-model test sweeps are checked against
/// (docs/EXTENDING.md).
#[pyfunction]
fn model_kinds() -> Vec<&'static str> {
    rheon_polars::ModelKind::KINDS.to_vec()
}

/// The stages, each `(name, state)`, as one pipeline checkpoint at `path`,
/// written whole or not at all (`rheon_polars::save_checkpoint`). A stage
/// refused -- no stage, an empty or repeated name, a state that is not one
/// -- is a `ValueError`; the filesystem's own failure an `OSError`, the old
/// file left as it was.
#[pyfunction]
fn save_checkpoint(
    py: Python<'_>,
    path: &str,
    stages: Vec<(String, pyo3::pybacked::PyBackedBytes)>,
) -> PyResult<()> {
    let views: Vec<(&str, &[u8])> = stages.iter().map(|(n, b)| (n.as_str(), &b[..])).collect();
    py.detach(|| rheon_polars::save_checkpoint(std::path::Path::new(path), &views))
        .map_err(|e| match e.kind() {
            // The library's refusal of the stages; a system call's own
            // EINVAL (a filesystem that cannot sync a directory) is the
            // filesystem's `OSError` (review 2026-11-23, IO-2).
            std::io::ErrorKind::InvalidInput if e.raw_os_error().is_none() => {
                PyValueError::new_err(e.to_string())
            }
            _ => save_err(path, e),
        })
}

/// The stages of a pipeline checkpoint's bytes, in order, each `(name,
/// kind, state)`; a refusal is a `ValueError` with its reason.
#[pyfunction]
fn load_checkpoint(
    py: Python<'_>,
    data: &[u8],
) -> PyResult<Vec<(String, &'static str, Py<pyo3::types::PyBytes>)>> {
    // The file's hash, its decode and each stage's hash run without the
    // GIL, as `save_checkpoint` does (review 584, P5-16).
    let stages = py
        .detach(|| rheon_polars::load_checkpoint(data))
        .map_err(PyValueError::new_err)?;
    Ok(stages
        .into_iter()
        .map(|s| {
            let state = pyo3::types::PyBytes::new(py, &s.state).unbind();
            (s.name, s.kind.tag(), state)
        })
        .collect())
}

/// `rp.stream.bars` (`rheon_polars::Bars`): fed a stream's chunks in
/// order, it returns the bars each chunk closed. Each group's open bar stays
/// here, and in the state file, until a later row closes it.
#[pyclass(name = "Bars", module = "rheon._rheon")]
struct PyBars {
    inner: rheon_polars::Bars,
}

/// The error for a run reached from a second thread while a call is on the
/// first: one stream, fed from one place.
fn bars_busy() -> PyErr {
    PyRuntimeError::new_err(
        "rp.stream.bars: a run of rp.stream.bars is one ordered stream, and this one is in use \
         on another thread, so it cannot be fed from two places at once. Wait for the call to \
         return, or call rp.stream.bars once in each thread.",
    )
}

#[pymethods]
impl PyBars {
    /// A run of `config` (the JSON `rp.stream.bars` writes) over an input
    /// whose schema is `input`'s, a frame of no rows.
    #[new]
    fn new(config: &str, input: PyDataFrame) -> PyResult<Self> {
        let config: rheon_polars::BarsConfig =
            parse_json(config, "bars").map_err(PyValueError::new_err)?;
        let inner =
            rheon_polars::Bars::new(config, input.0.schema()).map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    /// A run that goes on from a saved state, which must have been saved by
    /// the same call.
    #[staticmethod]
    fn load_bytes(state: &[u8], config: &str, input: PyDataFrame) -> PyResult<Self> {
        let config: rheon_polars::BarsConfig =
            parse_json(config, "bars").map_err(PyValueError::new_err)?;
        let inner = rheon_polars::Bars::load_bytes(state, config, input.0.schema())
            .map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    /// The state, written to `path` whole or not at all ([`save_err`]),
    /// without the GIL: the write syncs the file to disk, and other Python
    /// threads run meanwhile.
    fn save(slf: &Bound<'_, Self>, path: &str) -> PyResult<()> {
        let this = slf.try_borrow().map_err(|_| bars_busy())?;
        let inner = &this.inner;
        slf.py()
            .detach(|| inner.save(std::path::Path::new(path)))
            .map_err(|e| save_err(path, e))
    }

    /// The state's bytes.
    fn save_bytes<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, pyo3::types::PyBytes>> {
        let this = slf.try_borrow().map_err(|_| bars_busy())?;
        let bytes = this.inner.save_bytes().map_err(PyValueError::new_err)?;
        Ok(pyo3::types::PyBytes::new(slf.py(), &bytes))
    }

    /// The bars this chunk closed, in order; with `limit`, rows are read
    /// only until `limit` bars are out (`Bars::feed`). The GIL is released
    /// for the run.
    #[pyo3(signature = (df, limit=None))]
    fn feed(slf: &Bound<'_, Self>, df: PyDataFrame, limit: Option<usize>) -> PyResult<PyDataFrame> {
        let mut this = slf.try_borrow_mut().map_err(|_| bars_busy())?;
        let inner = &mut this.inner;
        let df = df.0;
        let out = slf
            .py()
            .detach(|| inner.feed(&df, limit))
            .map_err(|e| run_err(&e, None))?;
        Ok(PyDataFrame(out))
    }

    /// The open bars at the input's end, each with `complete = false`;
    /// with `limit`, at most that many, the rest left open (`Bars::finish`).
    #[pyo3(signature = (limit=None))]
    fn finish(slf: &Bound<'_, Self>, limit: Option<usize>) -> PyResult<PyDataFrame> {
        let mut this = slf.try_borrow_mut().map_err(|_| bars_busy())?;
        let out = this.inner.finish(limit).map_err(|e| run_err(&e, None))?;
        Ok(PyDataFrame(out))
    }

    /// The readiness notices since the last call.
    fn take_notices(slf: &Bound<'_, Self>) -> PyResult<Vec<String>> {
        let mut this = slf.try_borrow_mut().map_err(|_| bars_busy())?;
        Ok(this.inner.take_notices())
    }

    /// Summary notices for stale rows dropped under `on_step_back = "skip"`.
    fn take_step_back_notices(slf: &Bound<'_, Self>) -> PyResult<Vec<String>> {
        let mut this = slf.try_borrow_mut().map_err(|_| bars_busy())?;
        Ok(this.inner.take_step_back_notices())
    }

    /// The bytes a group holds at most, with a key of `key_len` bytes.
    fn group_bytes(slf: &Bound<'_, Self>, key_len: usize) -> PyResult<u64> {
        let this = slf.try_borrow().map_err(|_| bars_busy())?;
        Ok(this.inner.group_bytes(key_len))
    }
}

/// Regularized incomplete beta function ``I_x(a, b)``.
#[pyfunction]
fn special_betainc(a: f64, b: f64, x: f64) -> f64 {
    rheon_polars::rheon_core::special::betainc(a, b, x)
}

/// Regularized lower incomplete gamma function ``P(a, x)``.
#[pyfunction]
fn special_gammainc(a: f64, x: f64) -> f64 {
    rheon_polars::rheon_core::special::gammainc(a, x)
}

/// Regularized upper incomplete gamma function ``Q(a, x)``.
#[pyfunction]
fn special_gammaincc(a: f64, x: f64) -> f64 {
    rheon_polars::rheon_core::special::gammaincc(a, x)
}

/// Upper tail survival function ``P(T_df > t)`` of Student's t distribution.
#[pyfunction]
fn special_student_t_sf(t: f64, df: f64) -> f64 {
    rheon_polars::rheon_core::special::student_t_sf(t, df)
}

/// Finite-sample critical-value inflation ``c*(nu, alpha) / q_0(1 - alpha)``
/// for ``sup_{0<=s<=1} |W(s)| / S_nu`` with ``S_nu^2 ~ chi2_nu / nu``.
#[pyfunction]
fn special_sup_inflation(nu: f64, alpha: f64) -> f64 {
    rheon_polars::rheon_core::boundary::sup_inflation(nu, alpha)
}

/// Upper tail survival function ``P(X > x)`` of the chi-squared distribution.
#[pyfunction]
fn special_chi2_sf(x: f64, df: f64) -> f64 {
    rheon_polars::rheon_core::special::chi2_sf(x, df)
}

/// Conjugate-mixture empirical Bernstein uniform half-width at variance proxy ``v``.
#[pyfunction]
fn special_cm_eb_bound(v: f64, v_opt: f64, alpha: f64) -> f64 {
    rheon_polars::rheon_core::special::cm_eb_bound(v, v_opt, alpha)
}

type CmEbChunkOut = (Vec<f64>, Vec<f64>, u64, f64, f64, f64, f64, f64);

/// Advance a streaming conjugate-mixture empirical Bernstein confidence sequence
/// over one chunk of observations in ``[0, 1]``.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn special_cm_eb_chunk(
    rs: Vec<f64>,
    v_opt: f64,
    alpha: f64,
    running_intersection: bool,
    t: u64,
    s: f64,
    v: f64,
    mu_prev: f64,
    lower: f64,
    upper: f64,
) -> CmEbChunkOut {
    let mut state = rheon_polars::rheon_core::special::CmEbState {
        t,
        s,
        v,
        mu_prev,
        lower,
        upper,
    };
    let (lowers, uppers) = rheon_polars::rheon_core::special::cm_eb_chunk(
        &rs,
        v_opt,
        alpha,
        running_intersection,
        &mut state,
    );
    (
        lowers,
        uppers,
        state.t,
        state.s,
        state.v,
        state.mu_prev,
        state.lower,
        state.upper,
    )
}

/// Every reason a `withheld_reason` can name, by its code: one list for
/// every spec, append-only, each code fixed for good. The column is a
/// `Categorical`, so its dtype does not list them; this does.
#[pyfunction]
fn withheld_reasons() -> Vec<&'static str> {
    rheon_polars::withheld_reasons().to_vec()
}

#[pymodule]
fn _rheon(m: &Bound<'_, PyModule>) -> PyResult<()> {
    rheon_polars::init_host_memory();
    // The `ddsketch` builder's default, from its one definition.
    m.add(
        "DDSKETCH_RELATIVE_ACCURACY",
        rheon_polars::rheon_core::DDSKETCH_RELATIVE_ACCURACY,
    )?;
    // `pa`'s and `sgd`'s `eps_outlier_threshold`, likewise.
    m.add(
        "EPS_OUTLIER_THRESHOLD",
        rheon_polars::rheon_core::EPS_OUTLIER_THRESHOLD,
    )?;
    // `sgd`'s `start_outlier_threshold`, likewise.
    m.add(
        "SGD_START_OUTLIER_THRESHOLD",
        rheon_polars::rheon_core::SGD_START_OUTLIER_THRESHOLD,
    )?;
    m.add_class::<PyModelBank>()?;
    m.add_class::<PyArrowStruct>()?;
    m.add_class::<PyRefreshTime>()?;
    m.add_class::<PyMerge>()?;
    m.add_class::<PyWindows>()?;
    m.add_class::<PyBars>()?;
    m.add_class::<class_metrics::PyClassMetrics>()?;
    m.add_class::<gw_metrics::PyGwRunner>()?;
    gbdt::register(m)?;
    m.add_function(wrap_pyfunction!(withheld_reasons, m)?)?;
    m.add_function(wrap_pyfunction!(gramfit::gram_lars_paths, m)?)?;
    m.add_function(wrap_pyfunction!(gramfit::gram_cd_path, m)?)?;
    m.add_function(wrap_pyfunction!(gramfit::gram_ridge_subsets, m)?)?;
    m.add_function(wrap_pyfunction!(gramfit::gram_path_subsets, m)?)?;
    m.add_function(wrap_pyfunction!(gramfit::gram_ridge_jobs, m)?)?;
    m.add_function(wrap_pyfunction!(gramfit::gram_path_jobs, m)?)?;
    m.add_function(wrap_pyfunction!(gramfit::gram_qp_solve, m)?)?;
    m.add_function(wrap_pyfunction!(gramfit::validate_constraints, m)?)?;
    m.add_function(wrap_pyfunction!(native_version, m)?)?;
    m.add_function(wrap_pyfunction!(schema_version, m)?)?;
    m.add_function(wrap_pyfunction!(thread_pool_size, m)?)?;
    m.add_function(wrap_pyfunction!(max_threads, m)?)?;
    m.add_function(wrap_pyfunction!(threads_too_many, m)?)?;
    m.add_function(wrap_pyfunction!(model_kinds, m)?)?;
    m.add_function(wrap_pyfunction!(validate_spec, m)?)?;
    m.add_function(wrap_pyfunction!(parse_duration, m)?)?;
    m.add_function(wrap_pyfunction!(psquared_reads, m)?)?;
    m.add_function(wrap_pyfunction!(sarima_filter, m)?)?;
    m.add_function(wrap_pyfunction!(tdigest_quantiles, m)?)?;
    m.add_function(wrap_pyfunction!(tdigest_tail_means, m)?)?;
    m.add_function(wrap_pyfunction!(tdigest_centroids, m)?)?;
    m.add_function(wrap_pyfunction!(ddsketch_buckets, m)?)?;
    m.add_function(wrap_pyfunction!(ddsketch_mapping, m)?)?;
    m.add_function(wrap_pyfunction!(ddsketch_values, m)?)?;
    m.add_function(wrap_pyfunction!(ddsketch_decayed_buckets, m)?)?;
    m.add_function(wrap_pyfunction!(ddsketch_reads, m)?)?;
    m.add_function(wrap_pyfunction!(format_duration, m)?)?;
    m.add_function(wrap_pyfunction!(spec_clock_fields, m)?)?;
    m.add_function(wrap_pyfunction!(format_of_path, m)?)?;
    m.add_function(wrap_pyfunction!(csv_flat, m)?)?;
    m.add_function(wrap_pyfunction!(write_frame, m)?)?;
    m.add_function(wrap_pyfunction!(default_chunk_size, m)?)?;
    m.add_function(wrap_pyfunction!(special_function, m)?)?;
    m.add_function(wrap_pyfunction!(spec_output_fields, m)?)?;
    m.add_function(wrap_pyfunction!(spec_output_index, m)?)?;
    m.add_function(wrap_pyfunction!(spec_coef_fields, m)?)?;
    m.add_function(wrap_pyfunction!(resolved_defaults, m)?)?;
    m.add_function(wrap_pyfunction!(save_checkpoint, m)?)?;
    m.add_function(wrap_pyfunction!(load_checkpoint, m)?)?;
    m.add_function(wrap_pyfunction!(special_betainc, m)?)?;
    m.add_function(wrap_pyfunction!(special_gammainc, m)?)?;
    m.add_function(wrap_pyfunction!(special_gammaincc, m)?)?;
    m.add_function(wrap_pyfunction!(special_student_t_sf, m)?)?;
    m.add_function(wrap_pyfunction!(special_sup_inflation, m)?)?;
    m.add_function(wrap_pyfunction!(special_chi2_sf, m)?)?;
    m.add_function(wrap_pyfunction!(special_cm_eb_bound, m)?)?;
    m.add_function(wrap_pyfunction!(special_cm_eb_chunk, m)?)?;
    Ok(())
}
