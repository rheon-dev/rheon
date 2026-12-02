//! Shared by the facade's tests: a table of owned columns that gives both a
//! [`Batch`] and a Polars frame built independently of the facade, and the
//! comparison of a facade output with a frame-path output, field by field
//! and bit by bit.

#![allow(dead_code)]

use polars::prelude::{self as pl, DataFrame, IntoColumn, IntoSeries, NamedFrom, Series};
use rheon_bank::{Batch, Column, DType, Data, Field, Output, TimeUnit, Values};

/// A deterministic stream of uniforms in `[0, 1)`.
pub fn lcg(seed: u64) -> impl FnMut() -> f64 {
    let mut x = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    move || {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (x >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// One owned column: values, and `false` where a row is null.
#[derive(Clone, Debug)]
pub enum Owned {
    F64(Vec<f64>),
    F32(Vec<f32>),
    I64(Vec<i64>),
    I32(Vec<i32>),
    I16(Vec<i16>),
    I8(Vec<i8>),
    U64(Vec<u64>),
    U32(Vec<u32>),
    U16(Vec<u16>),
    U8(Vec<u8>),
    Bool(Vec<bool>),
    Str(Vec<String>),
    Datetime(Vec<i64>, TimeUnit, Option<String>),
    Date(Vec<i32>),
    Duration(Vec<i64>, TimeUnit),
    /// Offsets and values.
    ListF64(Vec<usize>, Vec<f64>),
}

impl Owned {
    pub fn len(&self) -> usize {
        match self {
            Self::F64(v) => v.len(),
            Self::F32(v) => v.len(),
            Self::I64(v) | Self::Datetime(v, ..) | Self::Duration(v, _) => v.len(),
            Self::I32(v) | Self::Date(v) => v.len(),
            Self::I16(v) => v.len(),
            Self::I8(v) => v.len(),
            Self::U64(v) => v.len(),
            Self::U32(v) => v.len(),
            Self::U16(v) => v.len(),
            Self::U8(v) => v.len(),
            Self::Bool(v) => v.len(),
            Self::Str(v) => v.len(),
            Self::ListF64(o, _) => o.len() - 1,
        }
    }

    fn slice(&self, lo: usize, hi: usize) -> Self {
        match self {
            Self::F64(v) => Self::F64(v[lo..hi].to_vec()),
            Self::F32(v) => Self::F32(v[lo..hi].to_vec()),
            Self::I64(v) => Self::I64(v[lo..hi].to_vec()),
            Self::I32(v) => Self::I32(v[lo..hi].to_vec()),
            Self::I16(v) => Self::I16(v[lo..hi].to_vec()),
            Self::I8(v) => Self::I8(v[lo..hi].to_vec()),
            Self::U64(v) => Self::U64(v[lo..hi].to_vec()),
            Self::U32(v) => Self::U32(v[lo..hi].to_vec()),
            Self::U16(v) => Self::U16(v[lo..hi].to_vec()),
            Self::U8(v) => Self::U8(v[lo..hi].to_vec()),
            Self::Bool(v) => Self::Bool(v[lo..hi].to_vec()),
            Self::Str(v) => Self::Str(v[lo..hi].to_vec()),
            Self::Datetime(v, u, tz) => Self::Datetime(v[lo..hi].to_vec(), *u, tz.clone()),
            Self::Date(v) => Self::Date(v[lo..hi].to_vec()),
            Self::Duration(v, u) => Self::Duration(v[lo..hi].to_vec(), *u),
            Self::ListF64(o, v) => {
                let (a, b) = (o[lo], o[hi]);
                Self::ListF64(o[lo..=hi].iter().map(|x| x - a).collect(), v[a..b].to_vec())
            }
        }
    }
}

/// Named owned columns, each with an optional mask.
#[derive(Clone, Debug, Default)]
pub struct Table {
    pub cols: Vec<(String, Owned, Option<Vec<bool>>)>,
}

fn pl_unit(u: TimeUnit) -> pl::TimeUnit {
    match u {
        TimeUnit::Milliseconds => pl::TimeUnit::Milliseconds,
        TimeUnit::Microseconds => pl::TimeUnit::Microseconds,
        TimeUnit::Nanoseconds => pl::TimeUnit::Nanoseconds,
    }
}

/// `values` with `None` where `valid` says.
fn opts<T: Copy>(values: &[T], valid: Option<&Vec<bool>>) -> Vec<Option<T>> {
    values
        .iter()
        .enumerate()
        .map(|(i, &v)| valid.is_none_or(|m| m[i]).then_some(v))
        .collect()
}

impl Table {
    pub fn push(&mut self, name: &str, data: Owned, valid: Option<Vec<bool>>) -> &mut Self {
        self.cols.push((name.to_string(), data, valid));
        self
    }

    pub fn height(&self) -> usize {
        self.cols.first().map_or(0, |c| c.1.len())
    }

    pub fn slice(&self, lo: usize, hi: usize) -> Self {
        Self {
            cols: self
                .cols
                .iter()
                .map(|(n, c, m)| {
                    (
                        n.clone(),
                        c.slice(lo, hi),
                        m.as_ref().map(|m| m[lo..hi].to_vec()),
                    )
                })
                .collect(),
        }
    }

    /// The batch, through the facade.
    pub fn batch(&self) -> Batch {
        self.try_batch().expect("the table is a batch")
    }

    pub fn try_batch(&self) -> Result<Batch, rheon_bank::Error> {
        let strs: Vec<Vec<&str>> = self
            .cols
            .iter()
            .map(|(_, c, _)| match c {
                Owned::Str(v) => v.iter().map(String::as_str).collect(),
                _ => Vec::new(),
            })
            .collect();
        let cols: Vec<Column<'_>> = self
            .cols
            .iter()
            .zip(&strs)
            .map(|((n, c, m), s)| {
                let data = match c {
                    Owned::F64(v) => Data::F64(v),
                    Owned::F32(v) => Data::F32(v),
                    Owned::I64(v) => Data::I64(v),
                    Owned::I32(v) => Data::I32(v),
                    Owned::I16(v) => Data::I16(v),
                    Owned::I8(v) => Data::I8(v),
                    Owned::U64(v) => Data::U64(v),
                    Owned::U32(v) => Data::U32(v),
                    Owned::U16(v) => Data::U16(v),
                    Owned::U8(v) => Data::U8(v),
                    Owned::Bool(v) => Data::Bool(v),
                    Owned::Str(_) => Data::Str(s),
                    Owned::Datetime(v, unit, tz) => Data::Datetime {
                        values: v,
                        unit: *unit,
                        tz: tz.as_deref(),
                    },
                    Owned::Date(v) => Data::Date(v),
                    Owned::Duration(v, unit) => Data::Duration {
                        values: v,
                        unit: *unit,
                    },
                    Owned::ListF64(o, v) => Data::ListF64 {
                        offsets: o,
                        values: v,
                    },
                };
                let col = Column::new(n, data);
                match m {
                    Some(m) => col.with_valid(m),
                    None => col,
                }
            })
            .collect();
        Batch::new(&cols)
    }

    /// The same columns as a Polars frame, built with Polars' own
    /// constructors from `Option` values: no code of the facade's.
    pub fn frame(&self) -> DataFrame {
        let cols: Vec<pl::Column> = self
            .cols
            .iter()
            .map(|(n, c, m)| {
                let n = n.as_str();
                let m = m.as_ref();
                let s: Series = match c {
                    Owned::F64(v) => Series::new(n.into(), opts(v, m)),
                    Owned::F32(v) => Series::new(n.into(), opts(v, m)),
                    Owned::I64(v) => Series::new(n.into(), opts(v, m)),
                    Owned::I32(v) => Series::new(n.into(), opts(v, m)),
                    Owned::I16(v) => Series::new(n.into(), opts(v, m)),
                    Owned::I8(v) => Series::new(n.into(), opts(v, m)),
                    Owned::U64(v) => Series::new(n.into(), opts(v, m)),
                    Owned::U32(v) => Series::new(n.into(), opts(v, m)),
                    Owned::U16(v) => Series::new(n.into(), opts(v, m)),
                    Owned::U8(v) => Series::new(n.into(), opts(v, m)),
                    Owned::Bool(v) => Series::new(n.into(), opts(v, m)),
                    Owned::Str(v) => {
                        let o: Vec<Option<&str>> = v
                            .iter()
                            .enumerate()
                            .map(|(i, s)| m.is_none_or(|m| m[i]).then_some(s.as_str()))
                            .collect();
                        Series::new(n.into(), o)
                    }
                    Owned::Datetime(v, unit, tz) => pl::Int64Chunked::new(n.into(), opts(v, m))
                        .into_datetime(
                            pl_unit(*unit),
                            pl::TimeZone::opt_try_new(tz.clone()).unwrap(),
                        )
                        .into_series(),
                    Owned::Date(v) => pl::Int32Chunked::new(n.into(), opts(v, m))
                        .into_date()
                        .into_series(),
                    Owned::Duration(v, unit) => pl::Int64Chunked::new(n.into(), opts(v, m))
                        .into_duration(pl_unit(*unit))
                        .into_series(),
                    Owned::ListF64(o, v) => {
                        let rows: Vec<Option<Series>> = (0..o.len() - 1)
                            .map(|i| {
                                m.is_none_or(|m| m[i])
                                    .then(|| Series::new("".into(), &v[o[i]..o[i + 1]]))
                            })
                            .collect();
                        Series::new(n.into(), rows)
                            .cast(&pl::DataType::List(Box::new(pl::DataType::Float64)))
                            .unwrap()
                    }
                };
                s.into_column()
            })
            .collect();
        DataFrame::new(self.height(), cols).expect("the table is a frame")
    }
}

/// The DType a frame field of `dtype` is.
fn dtype_of(dtype: &pl::DataType) -> DType {
    let unit = |u: &pl::TimeUnit| match u {
        pl::TimeUnit::Milliseconds => TimeUnit::Milliseconds,
        pl::TimeUnit::Microseconds => TimeUnit::Microseconds,
        pl::TimeUnit::Nanoseconds => TimeUnit::Nanoseconds,
    };
    match dtype {
        pl::DataType::Float64 => DType::Float64,
        pl::DataType::Float32 => DType::Float32,
        pl::DataType::Int8 => DType::Int8,
        pl::DataType::Int16 => DType::Int16,
        pl::DataType::Int32 => DType::Int32,
        pl::DataType::Int64 => DType::Int64,
        pl::DataType::UInt8 => DType::UInt8,
        pl::DataType::UInt16 => DType::UInt16,
        pl::DataType::UInt32 => DType::UInt32,
        pl::DataType::UInt64 => DType::UInt64,
        pl::DataType::Boolean => DType::Boolean,
        pl::DataType::String => DType::String,
        pl::DataType::Datetime(u, tz) => DType::Datetime {
            unit: unit(u),
            tz: tz.as_ref().map(|z| z.to_string()),
        },
        pl::DataType::Date => DType::Date,
        pl::DataType::Duration(u) => DType::Duration { unit: unit(u) },
        pl::DataType::Enum(fc, _) => DType::Enum {
            categories: fc.categories().values_iter().map(str::to_string).collect(),
        },
        pl::DataType::List(inner) => DType::List(Box::new(dtype_of(inner))),
        other => panic!("a frame field of {other:?}, which no test expects"),
    }
}

/// `field`'s rows `lo..hi` as a field of their own.
fn sub(field: &Field, lo: usize, hi: usize) -> Field {
    let valid: Vec<bool> = (lo..hi).map(|i| field.is_valid(i)).collect();
    let values = match &field.values {
        Values::F64(v) => Values::F64(v[lo..hi].to_vec()),
        Values::I64(v) => Values::I64(v[lo..hi].to_vec()),
        Values::U64(v) => Values::U64(v[lo..hi].to_vec()),
        Values::Bool(v) => Values::Bool(v[lo..hi].to_vec()),
        Values::Str(v) => Values::Str(v[lo..hi].to_vec()),
        Values::Codes(v) => Values::Codes(v[lo..hi].to_vec()),
        Values::List { offsets, items } => {
            let (a, b) = (offsets[lo], offsets[hi]);
            Values::List {
                offsets: offsets[lo..=hi].iter().map(|o| o - a).collect(),
                items: Box::new(sub(items, a, b)),
            }
        }
        other => panic!("values {other:?}, which no test expects"),
    };
    let mut out = field.clone();
    out.values = values;
    out.valid = Some(valid);
    out
}

/// Whether the facade's `field` holds what the frame path's `s` does: the
/// same type, the same nulls, and every value the same to the bit. A
/// missing number's slot is NaN.
pub fn assert_field(field: &Field, s: &Series, ctx: &str) {
    let ctx = format!("{ctx}, field {:?}", field.name);
    assert_eq!(field.name, s.name().as_str(), "{ctx}");
    // A `Categorical` (`withheld_reason`) reaches the facade as an Arrow
    // dictionary, an `Enum` of the words the bank's output lists; the frame's
    // dtype lists none (its mapping is the process's), so the words are held
    // row by row below.
    if matches!(s.dtype(), pl::DataType::Categorical(..)) {
        assert!(
            matches!(field.dtype, DType::Enum { .. }),
            "{ctx}: type {:?} for a Categorical",
            field.dtype
        );
    } else {
        assert_eq!(field.dtype, dtype_of(s.dtype()), "{ctx}: type");
    }
    assert_eq!(field.len(), s.len(), "{ctx}: rows");
    let nulls: Vec<bool> = s.is_not_null().iter().map(|v| v == Some(true)).collect();
    let valid: Vec<bool> = (0..field.len()).map(|i| field.is_valid(i)).collect();
    assert_eq!(valid, nulls, "{ctx}: which rows have a value");
    match (&field.values, s.dtype()) {
        (Values::F64(v), _) => {
            let want = s.cast(&pl::DataType::Float64).unwrap();
            for (i, w) in want.f64().unwrap().iter().enumerate() {
                match w {
                    Some(w) => assert_eq!(v[i].to_bits(), w.to_bits(), "{ctx}: row {i}"),
                    None => assert!(v[i].is_nan(), "{ctx}: row {i}'s missing slot is NaN"),
                }
            }
        }
        (Values::I64(v), _) => {
            let want = s.to_physical_repr().cast(&pl::DataType::Int64).unwrap();
            for (i, w) in want.i64().unwrap().iter().enumerate() {
                if let Some(w) = w {
                    assert_eq!(v[i], w, "{ctx}: row {i}");
                }
            }
        }
        (Values::U64(v), _) => {
            let want = s.cast(&pl::DataType::UInt64).unwrap();
            for (i, w) in want.u64().unwrap().iter().enumerate() {
                if let Some(w) = w {
                    assert_eq!(v[i], w, "{ctx}: row {i}");
                }
            }
        }
        (Values::Bool(v), _) => {
            for (i, w) in s.bool().unwrap().iter().enumerate() {
                if let Some(w) = w {
                    assert_eq!(v[i], w, "{ctx}: row {i}");
                }
            }
        }
        (Values::Codes(_) | Values::Str(_), _) => {
            let want = s.cast(&pl::DataType::String).unwrap();
            for (i, w) in want.str().unwrap().iter().enumerate() {
                assert_eq!(field.text_at(i), w, "{ctx}: row {i}");
            }
        }
        (Values::List { offsets, items }, _) => {
            let l = s.list().unwrap();
            for i in 0..field.len() {
                let Some(got) = l.get_as_series(i) else {
                    continue;
                };
                let mut item = sub(items, offsets[i], offsets[i + 1]);
                item.name = got.name().to_string();
                assert_field(&item, &got, &format!("{ctx}, row {i}"));
            }
        }
        (other, d) => panic!("{ctx}: values {other:?} for a frame field of {d:?}"),
    }
}

/// Whether the facade's outputs hold what the frame path's columns do,
/// spec by spec.
pub fn assert_outputs(got: &[Output], want: &[pl::Column], ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: one output a spec");
    for (o, c) in got.iter().zip(want) {
        assert_eq!(o.spec(), c.name().as_str(), "{ctx}");
        let st = c.as_materialized_series().struct_().unwrap();
        let fields = st.fields_as_series();
        assert_eq!(
            o.fields().len(),
            fields.len(),
            "{ctx}, spec {:?}: fields",
            o.spec()
        );
        assert_eq!(o.rows(), c.len(), "{ctx}, spec {:?}: rows", o.spec());
        for (f, s) in o.fields().iter().zip(&fields) {
            assert_field(f, s, &format!("{ctx}, spec {:?}", o.spec()));
        }
    }
}
