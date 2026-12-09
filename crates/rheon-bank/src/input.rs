//! The columns a bank is fed: plain Rust slices, gathered into a [`Batch`].

use polars::prelude::{
    CompatLevel, DataFrame, Int32Chunked, Int64Chunked, IntoColumn, IntoSeries, PlSmallStr, Series,
    TimeZone,
};
use polars_arrow::array::{Array, BooleanArray, ListArray, PrimitiveArray, Utf8ViewArray};
use polars_arrow::bitmap::Bitmap;
use polars_arrow::datatypes::ArrowDataType;
use polars_arrow::offset::{Offsets, OffsetsBuffer};
use polars_arrow::types::NativeType;

use crate::error::{Error, ErrorKind};
use crate::output::Field;

/// The unit of a temporal column's integers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TimeUnit {
    Milliseconds,
    Microseconds,
    Nanoseconds,
}

impl TimeUnit {
    pub(crate) fn polars(self) -> polars::prelude::TimeUnit {
        match self {
            Self::Milliseconds => polars::prelude::TimeUnit::Milliseconds,
            Self::Microseconds => polars::prelude::TimeUnit::Microseconds,
            Self::Nanoseconds => polars::prelude::TimeUnit::Nanoseconds,
        }
    }
}

/// One column's values, borrowed from the caller, in the type they are in.
///
/// Each variant is read as the Polars type it names (`F64` as `Float64`,
/// `I32` as `Int32`, `Str` as `String`, and so on), so a column given here
/// is read by the bank exactly as the same column of a Polars frame is: an
/// integer group key is bucketed on its integer, an integer clock steps in
/// integers and writes its clock fields in its own width, a `Datetime`
/// clock is read in nanoseconds and keeps its unit and zone. A state file
/// keeps a clock column's type, so a stream continued from a Python bank's
/// state is given its clock in the type that bank was given it.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub enum Data<'a> {
    F64(&'a [f64]),
    F32(&'a [f32]),
    I64(&'a [i64]),
    I32(&'a [i32]),
    I16(&'a [i16]),
    I8(&'a [i8]),
    U64(&'a [u64]),
    U32(&'a [u32]),
    U16(&'a [u16]),
    U8(&'a [u8]),
    Bool(&'a [bool]),
    /// Text: a group or session key, a class label, a bandit's arm.
    Str(&'a [&'a str]),
    /// An instant: integers of `unit` since 1970-01-01 UTC, shown in the
    /// zone `tz` (an IANA name such as `"America/New_York"`), or naive.
    Datetime {
        values: &'a [i64],
        unit: TimeUnit,
        tz: Option<&'a str>,
    },
    /// Days since 1970-01-01.
    Date(&'a [i32]),
    /// A length of time, in integers of `unit`.
    Duration {
        values: &'a [i64],
        unit: TimeUnit,
    },
    /// A list of numbers a row: row `i` is `values[offsets[i]..offsets[i +
    /// 1]]`, so `offsets` has one entry more than there are rows. The form
    /// of `ewridge`'s `coef_prior` read from a column.
    ListF64 {
        offsets: &'a [usize],
        values: &'a [f64],
    },
}

impl Data<'_> {
    /// The rows: the values' length, or, for a list, one fewer than its
    /// offsets'.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::F64(v) => v.len(),
            Self::F32(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::I32(v) => v.len(),
            Self::I16(v) => v.len(),
            Self::I8(v) => v.len(),
            Self::U64(v) => v.len(),
            Self::U32(v) => v.len(),
            Self::U16(v) => v.len(),
            Self::U8(v) => v.len(),
            Self::Bool(v) => v.len(),
            Self::Str(v) => v.len(),
            Self::Datetime { values, .. } | Self::Duration { values, .. } => values.len(),
            Self::Date(v) => v.len(),
            Self::ListF64 { offsets, .. } => offsets.len().saturating_sub(1),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// One named column of a [`Batch`].
///
/// A value is missing where `valid` is `false`: a null, as in a Polars
/// frame. A `NaN` among `f64` values with no mask is a `NaN`, as in a
/// Polars frame too. Every model takes either as a missing value -- a
/// feature, a target or a weight is used only where it is finite -- and the
/// one place the two differ is an `audit` spec, which counts the nulls and
/// the `NaN`s of a column apart. So a column of numbers whose only missing
/// values are `NaN`s needs no mask, and a column of any other type marks
/// its missing values with one. Built by its constructors ([`Column::new`],
/// [`Column::f64`] and the rest, [`Column::with_valid`]): a field added later
/// is no break, since no caller builds one by its fields.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct Column<'a> {
    pub name: &'a str,
    pub data: Data<'a>,
    /// `true` where the row has a value; `None` when every row has one.
    pub valid: Option<&'a [bool]>,
}

impl<'a> Column<'a> {
    #[must_use]
    pub fn new(name: &'a str, data: Data<'a>) -> Self {
        Self {
            name,
            data,
            valid: None,
        }
    }

    /// The column, with its values present only where `valid` is `true`.
    /// A batch keeps nothing of a value where `valid` is `false`: it holds
    /// the type's zero there (an empty text, `false`), as a Polars frame
    /// built from options does.
    #[must_use]
    pub fn with_valid(mut self, valid: &'a [bool]) -> Self {
        self.valid = Some(valid);
        self
    }

    #[must_use]
    pub fn f64(name: &'a str, values: &'a [f64]) -> Self {
        Self::new(name, Data::F64(values))
    }

    #[must_use]
    pub fn i64(name: &'a str, values: &'a [i64]) -> Self {
        Self::new(name, Data::I64(values))
    }

    #[must_use]
    pub fn u64(name: &'a str, values: &'a [u64]) -> Self {
        Self::new(name, Data::U64(values))
    }

    #[must_use]
    pub fn bool(name: &'a str, values: &'a [bool]) -> Self {
        Self::new(name, Data::Bool(values))
    }

    #[must_use]
    pub fn str(name: &'a str, values: &'a [&'a str]) -> Self {
        Self::new(name, Data::Str(values))
    }

    #[must_use]
    pub fn datetime(name: &'a str, values: &'a [i64], unit: TimeUnit, tz: Option<&'a str>) -> Self {
        Self::new(name, Data::Datetime { values, unit, tz })
    }
}

/// The columns of one call, checked and held ready for a bank to read.
///
/// Built once, a batch can be fed to any number of banks: each reads the
/// columns its specs name and ignores the rest. The values are copied in,
/// so the batch borrows nothing.
#[derive(Debug, Clone)]
pub struct Batch {
    pub(crate) frame: DataFrame,
    pub(crate) row_base: usize,
}

impl Batch {
    /// A batch of `columns`, every one of the same number of rows.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Shape`]: two columns of different lengths, a mask of
    /// another length than its column, or list offsets that do not rise
    /// from 0 to within their values. [`ErrorKind::Duplicate`]: a name
    /// given twice. [`ErrorKind::WrongType`]: a `Datetime` zone that is not
    /// a time zone's name.
    pub fn new(columns: &[Column<'_>]) -> Result<Self, Error> {
        let height = columns.first().map_or(0, |c| c.data.len());
        let mut cols = Vec::with_capacity(columns.len());
        let mut names = std::collections::HashSet::with_capacity(columns.len());
        for c in columns {
            if !names.insert(c.name) {
                return Err(Error::new(
                    ErrorKind::Duplicate,
                    format!(
                        "batch: column {:?} is given twice, and a batch holds one column of each \
                         name. Give it once.",
                        c.name
                    ),
                ));
            }
            if c.data.len() != height {
                return Err(Error::new(
                    ErrorKind::Shape,
                    format!(
                        "batch: column {:?} has {} rows, but column {:?} has {height}. Give every \
                         column the same number of rows.",
                        c.name,
                        c.data.len(),
                        columns[0].name
                    ),
                ));
            }
            cols.push(series(c)?.into_column());
        }
        let frame = DataFrame::new(height, cols).map_err(|e| Error::from_polars(&e))?;
        Ok(Self { frame, row_base: 0 })
    }

    /// The batch, as rows `row_base..` of a longer input: a refusal that
    /// names a row names the input's row, not the batch's.
    #[must_use]
    pub fn with_row_base(mut self, row_base: usize) -> Self {
        self.row_base = row_base;
        self
    }

    /// The rows each column has.
    #[must_use]
    pub fn height(&self) -> usize {
        self.frame.height()
    }

    /// The input row the batch's first row is ([`Self::with_row_base`]).
    #[must_use]
    pub fn row_base(&self) -> usize {
        self.row_base
    }

    /// The columns' names, in order.
    #[must_use]
    pub fn names(&self) -> Vec<String> {
        self.frame
            .get_column_names()
            .into_iter()
            .map(ToString::to_string)
            .collect()
    }

    /// The column named `name`, read out as an output's field is: its
    /// values in the widest Rust type of their kind, its type as Polars
    /// names it, and which rows have a value. What a transform's batch
    /// ([`crate::Windows`], [`crate::ops`]) holds is read here.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::ColumnNotFound`]: the batch has no such column; the
    /// message lists the ones it has.
    pub fn field(&self, name: &str) -> Result<Field, Error> {
        let col = self.frame.column(name).map_err(|_| {
            Error::new(
                ErrorKind::ColumnNotFound,
                format!(
                    "batch: there is no column {name:?}. The batch has {}. Name one of those.",
                    self.names()
                        .iter()
                        .map(|n| format!("{n:?}"))
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
            )
        })?;
        let series = col.as_materialized_series().rechunk();
        let array = series.to_arrow(0, CompatLevel::newest());
        crate::output::field(name, array.as_ref())
    }

    /// Every column, in order, each as [`Self::field`] reads it.
    ///
    /// # Errors
    ///
    /// As [`Self::field`]'s.
    pub fn fields(&self) -> Result<Vec<Field>, Error> {
        self.names().iter().map(|n| self.field(n)).collect()
    }

    /// A batch of `frame`'s columns as they are, for a transform's output.
    pub(crate) fn from_frame(frame: DataFrame) -> Self {
        Self { frame, row_base: 0 }
    }
}

/// The validity bitmap of `c`, `None` when every row is valid.
fn validity(c: &Column<'_>) -> Result<Option<Bitmap>, Error> {
    let Some(valid) = c.valid else {
        return Ok(None);
    };
    if valid.len() != c.data.len() {
        return Err(Error::new(
            ErrorKind::Shape,
            format!(
                "batch: column {:?} has {} rows, but its mask has {}. Give the mask one entry a \
                 row.",
                c.name,
                c.data.len(),
                valid.len()
            ),
        ));
    }
    Ok(valid
        .iter()
        .any(|v| !v)
        .then(|| valid.iter().copied().collect::<Bitmap>()))
}

/// The values of a column, each missing one written as the type's zero: what
/// lies under a null is no part of the data, so a batch holds the same bytes
/// whatever the caller left there, as a Polars frame built from options does
/// -- a state that keeps rows, such as a window run's, saves them as they lie.
fn primitive<T: NativeType>(values: &[T], valid: Option<Bitmap>) -> Box<dyn Array> {
    let values = match &valid {
        None => values.to_vec(),
        Some(ok) => values
            .iter()
            .zip(ok.iter())
            .map(|(&v, ok)| if ok { v } else { T::default() })
            .collect(),
    };
    PrimitiveArray::<T>::from_vec(values)
        .with_validity(valid)
        .boxed()
}

/// One column as the Polars `Series` of its type.
fn series(c: &Column<'_>) -> Result<Series, Error> {
    let name: PlSmallStr = c.name.into();
    let valid = validity(c)?;
    let polars = |e: polars::prelude::PolarsError| Error::from_polars(&e);
    let array: Box<dyn Array> = match c.data {
        Data::F64(v) => primitive(v, valid),
        Data::F32(v) => primitive(v, valid),
        Data::I64(v) => primitive(v, valid),
        Data::I32(v) => primitive(v, valid),
        Data::I16(v) => primitive(v, valid),
        Data::I8(v) => primitive(v, valid),
        Data::U64(v) => primitive(v, valid),
        Data::U32(v) => primitive(v, valid),
        Data::U16(v) => primitive(v, valid),
        Data::U8(v) => primitive(v, valid),
        Data::Bool(v) => {
            let v: Vec<bool> = match &valid {
                None => v.to_vec(),
                Some(ok) => v.iter().zip(ok.iter()).map(|(&v, ok)| v && ok).collect(),
            };
            BooleanArray::from_slice(&v).with_validity(valid).boxed()
        }
        Data::Str(v) => {
            let v: Vec<&str> = match &valid {
                None => v.to_vec(),
                Some(ok) => v
                    .iter()
                    .zip(ok.iter())
                    .map(|(&v, ok)| if ok { v } else { "" })
                    .collect(),
            };
            Utf8ViewArray::from_slice_values(&v)
                .with_validity(valid)
                .boxed()
        }
        Data::Datetime { values, unit, tz } => {
            let tz = TimeZone::opt_try_new(tz).map_err(|e| {
                Error::new(
                    ErrorKind::WrongType,
                    format!(
                        "batch: column {:?} is given the time zone {:?}, which is not one ({e}). \
                         Give an IANA zone name, such as \"UTC\" or \"America/New_York\", or none.",
                        c.name,
                        tz.unwrap_or_default()
                    ),
                )
            })?;
            let ints = Series::from_arrow(name, primitive(values, valid)).map_err(polars)?;
            return Ok(ints
                .i64()
                .map_err(polars)?
                .clone()
                .into_datetime(unit.polars(), tz)
                .into_series());
        }
        Data::Date(values) => {
            let ints: Int32Chunked = Series::from_arrow(name, primitive(values, valid))
                .map_err(polars)?
                .i32()
                .map_err(polars)?
                .clone();
            return Ok(ints.into_date().into_series());
        }
        Data::Duration { values, unit } => {
            let ints: Int64Chunked = Series::from_arrow(name, primitive(values, valid))
                .map_err(polars)?
                .i64()
                .map_err(polars)?
                .clone();
            return Ok(ints.into_duration(unit.polars()).into_series());
        }
        Data::ListF64 { offsets, values } => list(c.name, offsets, values, valid)?,
    };
    Series::from_arrow(name, array).map_err(polars)
}

/// A list column from its offsets, which must start at 0, never fall, and
/// end within the values.
fn list(
    name: &str,
    offsets: &[usize],
    values: &[f64],
    valid: Option<Bitmap>,
) -> Result<Box<dyn Array>, Error> {
    let bad = |why: &str| {
        Error::new(
            ErrorKind::Shape,
            format!(
                "batch: list column {name:?} has offsets that {why}. Give one offset a row and \
                 one more, rising from 0 to the number of values."
            ),
        )
    };
    if offsets.is_empty() {
        return Err(bad("are empty, where even no rows need the one offset 0"));
    }
    if offsets[0] != 0 {
        return Err(bad("do not start at 0"));
    }
    if offsets.windows(2).any(|w| w[1] < w[0]) {
        return Err(bad("fall"));
    }
    if offsets[offsets.len() - 1] != values.len() {
        return Err(bad("do not end at the number of values"));
    }
    let wide: Vec<i64> = offsets.iter().map(|&o| o as i64).collect();
    let offsets: OffsetsBuffer<i64> = Offsets::try_from(wide)
        .map_err(|e| bad(&e.to_string()))?
        .into();
    let dtype = ListArray::<i64>::default_datatype(ArrowDataType::Float64);
    let items = PrimitiveArray::<f64>::from_vec(values.to_vec()).boxed();
    ListArray::<i64>::try_new(dtype, offsets, items, valid)
        .map(|a| a.boxed())
        .map_err(|e| bad(&e.to_string()))
}
