//! What a bank returns: one [`Output`] a spec, its fields as plain Rust
//! vectors.

use polars_arrow::array::{
    Array, BooleanArray, DictionaryArray, ListArray, PrimitiveArray, StructArray, Utf8ViewArray,
};
use polars_arrow::datatypes::{ArrowDataType, IntegerType, TimeUnit as ArrowUnit};
use polars_arrow::types::NativeType;

use crate::error::{Error, ErrorKind};
use crate::input::TimeUnit;

/// One spec's output for one call: a field per quantity, in the order
/// [`crate::Spec::output_fields`] names them, each with a value a row.
#[derive(Debug, Clone, PartialEq)]
pub struct Output {
    spec: String,
    rows: usize,
    fields: Vec<Field>,
}

impl Output {
    /// The spec this is the output of.
    #[must_use]
    pub fn spec(&self) -> &str {
        &self.spec
    }

    /// The rows: the batch's.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows
    }

    #[must_use]
    pub fn fields(&self) -> &[Field] {
        &self.fields
    }

    /// The field named `name`, such as `"pred_y"`.
    #[must_use]
    pub fn field(&self, name: &str) -> Option<&Field> {
        self.fields.iter().find(|f| f.name == name)
    }

    #[must_use]
    pub fn into_fields(self) -> Vec<Field> {
        self.fields
    }
}

/// The type of an output field, named as Polars names it: what the same
/// field of the Python package's output column is.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum DType {
    Float64,
    Float32,
    Int8,
    Int16,
    Int32,
    Int64,
    UInt8,
    UInt16,
    UInt32,
    UInt64,
    Boolean,
    String,
    /// An instant, in [`Values::I64`] integers of `unit` since 1970-01-01
    /// UTC; a clock field of a `Datetime` clock.
    Datetime {
        unit: TimeUnit,
        tz: Option<String>,
    },
    /// Days since 1970-01-01, in [`Values::I64`].
    Date,
    /// A length of time, in [`Values::I64`] integers of `unit`.
    Duration {
        unit: TimeUnit,
    },
    /// One of a fixed list of words, such as a class label or the reason a
    /// prediction was withheld: [`Values::Codes`] are positions in
    /// `categories`.
    Enum {
        categories: Vec<String>,
    },
    /// A list a row, such as `coef`.
    List(Box<DType>),
}

/// The values of a field, in the widest Rust type of their kind. A missing
/// value's slot holds `NaN` for a number and 0 (or `false`, or `""`) for
/// any other kind; [`Field::valid`] says which slots those are.
///
/// Two are equal when they are the same to the bit: numbers are compared
/// by their bits, so a `NaN` equals the same `NaN`, and `0.0` is not
/// `-0.0`. That makes `==` on two [`Output`]s the test that two runs agree
/// exactly.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum Values {
    /// `Float64` and `Float32`.
    F64(Vec<f64>),
    /// Every signed integer, and `Datetime`, `Date` and `Duration`.
    I64(Vec<i64>),
    /// Every unsigned integer.
    U64(Vec<u64>),
    Bool(Vec<bool>),
    Str(Vec<String>),
    /// An `Enum`'s positions in its categories.
    Codes(Vec<u32>),
    /// Row `i` is `items` `offsets[i]..offsets[i + 1]`.
    List {
        offsets: Vec<usize>,
        items: Box<Field>,
    },
}

impl PartialEq for Values {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::F64(a), Self::F64(b)) => {
                a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
            }
            (Self::I64(a), Self::I64(b)) => a == b,
            (Self::U64(a), Self::U64(b)) => a == b,
            (Self::Bool(a), Self::Bool(b)) => a == b,
            (Self::Str(a), Self::Str(b)) => a == b,
            (Self::Codes(a), Self::Codes(b)) => a == b,
            (
                Self::List {
                    offsets: oa,
                    items: ia,
                },
                Self::List {
                    offsets: ob,
                    items: ib,
                },
            ) => oa == ob && ia == ib,
            _ => false,
        }
    }
}

/// One named output field.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct Field {
    pub name: String,
    pub dtype: DType,
    pub values: Values,
    /// `false` where the row has no value -- a prediction withheld, a row
    /// skipped; `None` when every row has one.
    pub valid: Option<Vec<bool>>,
}

impl Field {
    /// The rows.
    #[must_use]
    pub fn len(&self) -> usize {
        match &self.values {
            Values::F64(v) => v.len(),
            Values::I64(v) => v.len(),
            Values::U64(v) => v.len(),
            Values::Bool(v) => v.len(),
            Values::Str(v) => v.len(),
            Values::Codes(v) => v.len(),
            Values::List { offsets, .. } => offsets.len().saturating_sub(1),
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Whether row `i` has a value: `false` past the last row.
    #[must_use]
    pub fn is_valid(&self, i: usize) -> bool {
        i < self.len()
            && self
                .valid
                .as_ref()
                .is_none_or(|v| v.get(i).copied().unwrap_or(false))
    }

    /// The numbers of a `Float64` or `Float32` field, `NaN` where a row has
    /// none; `None` for a field of another kind.
    #[must_use]
    pub fn as_f64(&self) -> Option<&[f64]> {
        match &self.values {
            Values::F64(v) => Some(v),
            _ => None,
        }
    }

    /// Row `i` of a number field, `None` where it has no value, past the
    /// last row, or where the field holds no numbers.
    #[must_use]
    pub fn f64_at(&self, i: usize) -> Option<f64> {
        let v = self.as_f64()?;
        if self.is_valid(i) {
            v.get(i).copied()
        } else {
            None
        }
    }

    /// Row `i` of an `Enum` or `String` field as its text, `None` where it
    /// has no value, past the last row, or where the field holds no text.
    #[must_use]
    pub fn text_at(&self, i: usize) -> Option<&str> {
        if !self.is_valid(i) {
            return None;
        }
        match (&self.values, &self.dtype) {
            (Values::Str(v), _) => v.get(i).map(String::as_str),
            (Values::Codes(c), DType::Enum { categories }) => {
                categories.get(*c.get(i)? as usize).map(String::as_str)
            }
            _ => None,
        }
    }
}

/// One spec's struct array as an [`Output`].
pub(crate) fn output(spec: &str, st: &StructArray) -> Result<Output, Error> {
    let fields = st
        .fields()
        .iter()
        .zip(st.values())
        .map(|(f, a)| field(f.name.as_str(), a.as_ref()))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Output {
        spec: spec.to_string(),
        rows: st.len(),
        fields,
    })
}

fn unit(u: ArrowUnit) -> TimeUnit {
    match u {
        ArrowUnit::Millisecond => TimeUnit::Milliseconds,
        ArrowUnit::Microsecond => TimeUnit::Microseconds,
        // Polars has no seconds; a clock field is never in them.
        ArrowUnit::Nanosecond | ArrowUnit::Second => TimeUnit::Nanoseconds,
    }
}

fn downcast<'a, T: 'static>(a: &'a dyn Array, name: &str) -> Result<&'a T, Error> {
    a.as_any()
        .downcast_ref::<T>()
        .ok_or_else(|| unknown(name, a))
}

/// The refusal of a field type this reader does not know: the bank emits
/// none, and a test runs every model's output through this reader to hold
/// it so.
fn unknown(name: &str, a: &dyn Array) -> Error {
    Error::new(
        ErrorKind::Refused,
        format!(
            "output: field {name:?} is of the Arrow type {:?}, which this reader does not know. \
             Read it with the Arrow interface (`rheon_bank::arrow`), and report it.",
            a.dtype()
        ),
    )
}

fn valid_of(a: &dyn Array) -> Option<Vec<bool>> {
    a.validity()
        .filter(|v| v.unset_bits() > 0)
        .map(|v| v.iter().collect())
}

/// The values of a primitive array, each widened by `wide`, `fill` where a
/// row has none.
fn widened<T: NativeType, W: Copy>(
    a: &dyn Array,
    name: &str,
    wide: impl Fn(T) -> W,
    fill: W,
) -> Result<(Vec<W>, Option<Vec<bool>>), Error> {
    let p = downcast::<PrimitiveArray<T>>(a, name)?;
    let valid = valid_of(a);
    let values = match &valid {
        None => p.values().iter().map(|&x| wide(x)).collect(),
        Some(ok) => p
            .values()
            .iter()
            .zip(ok)
            .map(|(&x, &ok)| if ok { wide(x) } else { fill })
            .collect(),
    };
    Ok((values, valid))
}

/// One Arrow array as a [`Field`].
pub(crate) fn field(name: &str, a: &dyn Array) -> Result<Field, Error> {
    let make = |dtype: DType, (values, valid): (Values, Option<Vec<bool>>)| Field {
        name: name.to_string(),
        dtype,
        values,
        valid,
    };
    let f64s = |(v, ok): (Vec<f64>, _)| (Values::F64(v), ok);
    let i64s = |(v, ok): (Vec<i64>, _)| (Values::I64(v), ok);
    let u64s = |(v, ok): (Vec<u64>, _)| (Values::U64(v), ok);
    Ok(match a.dtype() {
        ArrowDataType::Float64 => make(
            DType::Float64,
            f64s(widened(a, name, |x: f64| x, f64::NAN)?),
        ),
        ArrowDataType::Float32 => make(
            DType::Float32,
            f64s(widened(a, name, |x: f32| f64::from(x), f64::NAN)?),
        ),
        ArrowDataType::Int8 => make(
            DType::Int8,
            i64s(widened(a, name, |x: i8| i64::from(x), 0)?),
        ),
        ArrowDataType::Int16 => make(
            DType::Int16,
            i64s(widened(a, name, |x: i16| i64::from(x), 0)?),
        ),
        ArrowDataType::Int32 => make(
            DType::Int32,
            i64s(widened(a, name, |x: i32| i64::from(x), 0)?),
        ),
        ArrowDataType::Int64 => make(DType::Int64, i64s(widened(a, name, |x: i64| x, 0)?)),
        ArrowDataType::UInt8 => make(
            DType::UInt8,
            u64s(widened(a, name, |x: u8| u64::from(x), 0)?),
        ),
        ArrowDataType::UInt16 => make(
            DType::UInt16,
            u64s(widened(a, name, |x: u16| u64::from(x), 0)?),
        ),
        ArrowDataType::UInt32 => make(
            DType::UInt32,
            u64s(widened(a, name, |x: u32| u64::from(x), 0)?),
        ),
        ArrowDataType::UInt64 => make(DType::UInt64, u64s(widened(a, name, |x: u64| x, 0)?)),
        ArrowDataType::Timestamp(u, tz) => make(
            DType::Datetime {
                unit: unit(*u),
                tz: tz.as_ref().map(|z| z.to_string()),
            },
            i64s(widened(a, name, |x: i64| x, 0)?),
        ),
        ArrowDataType::Date32 => make(
            DType::Date,
            i64s(widened(a, name, |x: i32| i64::from(x), 0)?),
        ),
        ArrowDataType::Duration(u) => make(
            DType::Duration { unit: unit(*u) },
            i64s(widened(a, name, |x: i64| x, 0)?),
        ),
        ArrowDataType::Boolean => {
            let b = downcast::<BooleanArray>(a, name)?;
            let valid = valid_of(a);
            let values = b
                .values()
                .iter()
                .enumerate()
                .map(|(i, x)| x && valid.as_ref().is_none_or(|v| v[i]))
                .collect();
            make(DType::Boolean, (Values::Bool(values), valid))
        }
        ArrowDataType::Utf8View => {
            let s = downcast::<Utf8ViewArray>(a, name)?;
            let valid = valid_of(a);
            let values = (0..s.len())
                .map(|i| {
                    if valid.as_ref().is_none_or(|v| v[i]) {
                        s.value(i).to_string()
                    } else {
                        String::new()
                    }
                })
                .collect();
            make(DType::String, (Values::Str(values), valid))
        }
        ArrowDataType::Dictionary(IntegerType::UInt32, inner, _)
            if **inner == ArrowDataType::Utf8View =>
        {
            let d = downcast::<DictionaryArray<u32>>(a, name)?;
            let words = downcast::<Utf8ViewArray>(d.values().as_ref(), name)?;
            let categories = words.values_iter().map(str::to_string).collect();
            let (codes, valid) = widened(d.keys(), name, |x: u32| x, 0)?;
            make(DType::Enum { categories }, (Values::Codes(codes), valid))
        }
        ArrowDataType::LargeList(_) => {
            let l = downcast::<ListArray<i64>>(a, name)?;
            let raw = l.offsets().as_slice();
            let (first, last) = (raw[0], raw[raw.len() - 1]);
            let offsets = raw.iter().map(|&o| (o - first) as usize).collect();
            let child = l.values().sliced(first as usize, (last - first) as usize);
            let items = field("item", child.as_ref())?;
            make(
                DType::List(Box::new(items.dtype.clone())),
                (
                    Values::List {
                        offsets,
                        items: Box::new(items),
                    },
                    valid_of(a),
                ),
            )
        }
        _ => return Err(unknown(name, a)),
    })
}

#[cfg(test)]
mod tests {
    use super::{DType, Field, Values};

    fn field(values: Values, dtype: DType, valid: Option<Vec<bool>>) -> Field {
        Field {
            name: "f".into(),
            dtype,
            values,
            valid,
        }
    }

    /// Past the last row there is no value: `is_valid` is `false` and the
    /// accessors `None`, with a validity mask or without one, where
    /// `is_valid` said `true` without one and every one of them panicked
    /// with one.
    #[test]
    fn past_the_end_a_field_has_no_value() {
        for valid in [None, Some(vec![true, false])] {
            let num = field(Values::F64(vec![1.5, 2.5]), DType::Float64, valid.clone());
            assert!(num.is_valid(0));
            assert_eq!(num.f64_at(0), Some(1.5));
            for i in [2, 3, usize::MAX] {
                assert!(!num.is_valid(i), "{i}");
                assert_eq!(num.f64_at(i), None, "{i}");
            }
            let text = field(
                Values::Str(vec!["a".into(), "b".into()]),
                DType::String,
                valid.clone(),
            );
            assert_eq!(text.text_at(0), Some("a"));
            assert_eq!(text.text_at(2), None);
            let codes = field(
                Values::Codes(vec![1, 0]),
                DType::Enum {
                    categories: vec!["x".into(), "y".into()],
                },
                valid,
            );
            assert_eq!(codes.text_at(0), Some("y"));
            assert_eq!(codes.text_at(2), None);
        }
        // A mask shorter than the values (a field built by hand) is no row
        // past its end either.
        let short = field(
            Values::F64(vec![1.0, 2.0]),
            DType::Float64,
            Some(vec![true]),
        );
        assert!(!short.is_valid(1));
        assert_eq!(short.f64_at(1), None);
    }
}
