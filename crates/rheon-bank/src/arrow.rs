//! The bank over Arrow arrays: the supported interface **tied to the Polars
//! version this crate is built with** ([`POLARS_VERSION`]).
//!
//! The rest of the crate takes and returns plain Rust types, so a program
//! that uses it is free of the Polars this crate links. This module is for a
//! program that already holds its data as Arrow arrays of the same
//! `polars-arrow` crate and wants no copy into a [`crate::Batch`]: it takes
//! an [`ArrowChunk`] of those arrays and returns one [`StructArray`] a spec.
//!
//! **Every type here is `polars-arrow`'s, at the exact version
//! `rheon-polars` pins** (`polars-arrow = "=0.55.2"` today). When rheon
//! moves that pin -- each time it takes a new Polars -- these types move
//! with it, and a program using this module moves its own `polars-arrow`
//! in step, or Cargo builds two copies whose arrays are different types. A
//! program that cannot follow the pin uses the plain columns instead, which
//! do not change with it.
//!
//! What is supported, and stays as it is between Polars versions but for
//! the types it names: the items this module exports, the methods of
//! [`ArrowChunk`], and the methods of [`ArrowBank`]. The output arrays have
//! the fields, in the order, that [`crate::Spec::output_fields`] names; a
//! field's Arrow type is the one [`crate::DType`] describes.
//!
//! ```
//! use rheon_bank::arrow::{ArrowBank, ArrowChunk, ArrowCol, Float64Array};
//! use rheon_bank::{Bank, Spec};
//!
//! let spec = Spec::from_json(r#"{"name": "m", "model": {"type": "ewridge"},
//!     "targets": ["y"], "features": ["x"], "half_life": 20.0}"#)?;
//! let mut bank = Bank::new(vec![spec])?;
//! let x: Vec<f64> = (0..30).map(|i| (i % 5) as f64).collect();
//! let y: Vec<f64> = x.iter().map(|x| 1.0 + 2.0 * x).collect();
//! let chunk = ArrowChunk::new(
//!     x.len(),
//!     vec![
//!         ("x", ArrowCol::F64(Float64Array::from_vec(x))),
//!         ("y", ArrowCol::F64(Float64Array::from_vec(y))),
//!     ],
//!     vec!["x", "y"],
//! )?;
//! let out = bank.fit_predict_arrow(&chunk)?;
//! assert_eq!(out.len(), 1, "one struct array a spec");
//! assert_eq!(out[0].len(), 30);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

pub use polars::prelude::{PlSmallStr, PolarsError};
pub use polars_arrow::array::{
    Array, BooleanArray, DictionaryArray, Float32Array, Float64Array, Int8Array, Int16Array,
    Int32Array, Int64Array, ListArray, StructArray, UInt8Array, UInt16Array, UInt32Array,
    UInt64Array, Utf8ViewArray,
};
pub use polars_arrow::ffi::{ArrowArray, ArrowSchema};
pub use rheon_polars::{ArrowCol, NumArray, POLARS_VERSION};

use crate::bank::Bank;
use crate::error::Error;
use crate::input::Batch;
use crate::output::Output;

/// The columns of one call, as Arrow arrays, in the forms the bank reads:
/// numbers as [`ArrowCol::F64`] (or a feature in its own type,
/// [`ArrowCol::Num`]), keys and labels as [`ArrowCol::Str`], an integer
/// group key or clock as [`ArrowCol::I64`] or [`ArrowCol::U64`], a temporal
/// clock as [`ArrowCol::Nanos`] (nanoseconds since 1970-01-01 UTC), a
/// formula target's boolean as [`ArrowCol::Bool`], and `ewridge`'s
/// `coef_prior` column as [`ArrowCol::ListF64`]. A null is missing.
///
/// A chunk carries no Polars type beyond its arrays, so each clock is the
/// type its form is: [`ArrowCol::Nanos`] a naive `Datetime("ns")`,
/// [`ArrowCol::I64`] an `Int64`, [`ArrowCol::U64`] a `UInt64`,
/// [`ArrowCol::F64`] a `Float64`. A bank keeps the clock type of the first
/// call that named it, and writes its clock fields (`emit_clocks`) in it:
/// a bank loaded from a state, or fed a [`Batch`] of a zoned or coarser
/// `Datetime` first, goes on writing them in that type. To give a clock
/// another unit or a zone from Arrow arrays, build the chunk from a
/// [`Batch`] ([`ArrowBank::chunk`]), whose `Datetime` column carries both.
#[derive(Debug)]
pub struct ArrowChunk(pub(crate) rheon_polars::ArrowChunk);

impl ArrowChunk {
    /// A chunk of `height` rows of `cols`.
    ///
    /// `names` is every column the input has, which may be more than the
    /// columns given but never fewer: it is what a missing column's error
    /// lists, and what a spec named like an input column is refused
    /// against. A name may be given in two forms, a column one spec reads
    /// as a feature and another as a group key.
    ///
    /// # Errors
    ///
    /// A column of another length than `height`, a column given but not in
    /// `names`, or a name given twice in one form.
    pub fn new<N: Into<PlSmallStr>, M: Into<PlSmallStr>>(
        height: usize,
        cols: Vec<(N, ArrowCol)>,
        names: Vec<M>,
    ) -> Result<Self, Error> {
        rheon_polars::ArrowChunk::new(height, cols, names)
            .map(Self)
            .map_err(|e| Error::from_polars(&e))
    }

    /// The chunk, as rows `row_base..` of a longer input: a refusal that
    /// names a row names the input's row.
    #[must_use]
    pub fn with_row_base(self, row_base: usize) -> Self {
        Self(self.0.with_row_base(row_base))
    }

    #[must_use]
    pub fn height(&self) -> usize {
        self.0.height()
    }

    /// Every column name of the input.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.0.names().iter().map(PlSmallStr::as_str)
    }
}

mod sealed {
    pub trait Sealed {}
    impl Sealed for crate::Bank {}
}

/// The bank's calls over Arrow: [`Bank::predict`], [`Bank::fit_predict`]
/// and [`Bank::fit`] with the columns in and the output out as Arrow
/// arrays. The values and the state are the same to the bit.
pub trait ArrowBank: sealed::Sealed {
    /// `batch` as the chunk the bank reads it as, every column in the form
    /// and with the type its role takes, as the plain-column calls read it.
    ///
    /// # Errors
    ///
    /// A column of a type its role cannot read, as [`Bank::fit_predict`]
    /// refuses it.
    fn chunk(&self, batch: &Batch) -> Result<ArrowChunk, Error>;

    /// [`Bank::predict`] over Arrow: one struct array a spec, in spec order.
    ///
    /// # Errors
    ///
    /// As [`Bank::predict`]'s.
    fn predict_arrow(&self, chunk: &ArrowChunk) -> Result<Vec<StructArray>, Error>;

    /// [`Bank::fit_predict`] over Arrow.
    ///
    /// # Errors
    ///
    /// As [`Bank::fit_predict`]'s.
    fn fit_predict_arrow(&mut self, chunk: &ArrowChunk) -> Result<Vec<StructArray>, Error> {
        self.fit_predict_arrow_with(chunk, false)
    }

    /// [`Self::fit_predict_arrow`], or, with `learn_only`, [`Bank::fit`]:
    /// the output arrays are still returned, and the run is the one that
    /// keeps no prediction.
    ///
    /// # Errors
    ///
    /// As [`Bank::fit_predict`]'s or [`Bank::fit`]'s.
    fn fit_predict_arrow_with(
        &mut self,
        chunk: &ArrowChunk,
        learn_only: bool,
    ) -> Result<Vec<StructArray>, Error>;
}

impl ArrowBank for Bank {
    fn chunk(&self, batch: &Batch) -> Result<ArrowChunk, Error> {
        Bank::chunk(self, batch).map(ArrowChunk)
    }

    fn predict_arrow(&self, chunk: &ArrowChunk) -> Result<Vec<StructArray>, Error> {
        self.inner
            .predict_arrow(&chunk.0)
            .map_err(|e| Error::from_polars(&e))
    }

    fn fit_predict_arrow_with(
        &mut self,
        chunk: &ArrowChunk,
        learn_only: bool,
    ) -> Result<Vec<StructArray>, Error> {
        self.inner
            .fit_predict_arrow_with(&chunk.0, learn_only)
            .map_err(|e| Error::from_polars(&e))
    }
}

/// One spec's struct array, as [`Bank::fit_predict`] returns it: the
/// output fields as plain Rust vectors.
///
/// # Errors
///
/// An array of a type the bank does not emit.
pub fn output(spec: &str, array: &StructArray) -> Result<Output, Error> {
    crate::output::output(spec, array)
}

/// One spec's struct array as the two structures of the Arrow C Data
/// Interface, the field (its name and type) and the array, for a consumer
/// built on another Arrow implementation. Ownership passes to the caller:
/// each carries a release callback into this binary, so what this binary
/// allocated is freed by its own allocator.
#[must_use]
pub fn export_to_c(spec: &str, array: StructArray) -> (ArrowSchema, ArrowArray) {
    rheon_polars::export_struct_to_c(spec, array)
}
