//! Fourier terms of a clock column: the Python package's
//! `rheon.polars.ops.fourier` and `calendar_fourier`, over a [`Batch`].
//!
//! A row's terms are a function of its own clock alone, so they need no
//! state and no window, and are the same however the stream is cut into
//! batches. Each function returns the batch with the terms added after its
//! columns, as Polars' `with_columns` adds the Python functions' terms: a
//! term named like a column of the batch replaces it in place.
//!
//! ```text
//! fourier(clock, period = P, harmonics = K), a clock t in integer units,
//! an origin t0:
//!     b   = (t - t0) mod P          a floor mod, in [0, P)
//!     r_i = (i b) mod P             exact in i64, since P K < 2^63
//!     u_i = r_i / P                 one IEEE division of the two doubles
//!     sin(2 pi u_i), cos(2 pi u_i)  i = 1 .. K
//!
//! calendar_fourier(clock, every = F, harmonics = K):
//!     s = t truncated to F,  e = s + F,  in the column's own unit
//!     x = 2 pi ((t - s) / (e - s))
//!     sin(i x), cos(i x)            i = 1 .. K
//! ```
//!
//! The phase is reduced in whole numbers before it is turned into an angle,
//! so its rounding does not grow with the clock. These are statsmodels'
//! `Fourier` at the reduced phase and `CalendarFourier`, as the Python
//! functions are, and the Python functions' values to the bit on the same
//! platform: the same integer reduction, the same division and products,
//! and the platform's own `sin` and `cos`, which Polars calls too. A zoned
//! `Datetime` is read on its wall clock in its own zone, so a daily term
//! peaks at the same local hour in summer and winter; a `Date` is read as
//! its midnight. A null clock gives null terms.

use chrono::{Datelike, NaiveDate, Offset, TimeZone as _};
use polars::prelude::{
    Column as PlColumn, DataFrame, DataType, Float64Chunked, IntoColumn, IntoSeries,
    NewChunkedArray, TimeUnit as PlUnit,
};

use crate::error::{Error, ErrorKind};
use crate::input::Batch;

/// `2 * pi` as a double, the factor statsmodels and the Python functions
/// multiply by.
const TWO_PI: f64 = std::f64::consts::TAU;

/// A temporal clock's values on its wall clock, and their unit.
type Wall = (Vec<Option<i64>>, PlUnit);

/// Nanoseconds in a week, and from the epoch (a Thursday) to Monday
/// 1970-01-05, where Polars' `dt.truncate("1w")` starts a week.
const WEEK_NS: i64 = 7 * 86_400 * 1_000_000_000;
const MONDAY_NS: i64 = 4 * 86_400 * 1_000_000_000;

/// The calendar units [`calendar_fourier`] takes, as Polars writes them.
const CALENDAR: [&str; 6] = ["1h", "1d", "1w", "1mo", "1q", "1y"];

/// The period of [`fourier`]'s terms.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Period<'a> {
    /// A whole number of an integer clock's units. The terms are named with
    /// the number: `t_sin1_24`.
    Units(i64),
    /// A fixed duration of a temporal clock, as Polars writes one: `"1d"`,
    /// `"1w"`, `"90m"`. The terms are named with the text as written:
    /// `t_sin1_1w`. A calendar unit (`"1mo"`, `"1q"`, `"1y"`) has no fixed
    /// length; [`calendar_fourier`] takes it.
    Duration(&'a str),
}

fn argument(who: &str, msg: String) -> Error {
    Error::new(ErrorKind::Argument, format!("{who}: {msg}"))
}

fn check_harmonics(harmonics: usize, who: &str) -> Result<i64, Error> {
    if harmonics < 1 {
        return Err(argument(
            who,
            "harmonics must be at least 1, but it is 0. Give 1 or more.".into(),
        ));
    }
    i64::try_from(harmonics).map_err(|_| {
        argument(
            who,
            format!("harmonics {harmonics} is too large. Give fewer pairs."),
        )
    })
}

fn check_prefix<'a>(
    prefix: Option<&'a str>,
    default: &'a str,
    who: &str,
) -> Result<&'a str, Error> {
    match prefix {
        None => Ok(default),
        Some("") => Err(argument(
            who,
            "prefix must be a non-empty string, but it is ''. Pass a non-empty prefix, or leave \
             prefix as None."
                .into(),
        )),
        Some(p) => Ok(p),
    }
}

/// The clock column of `batch` named `clock`.
fn clock_of<'b>(batch: &'b Batch, clock: &str, who: &str) -> Result<&'b PlColumn, Error> {
    batch.frame.column(clock).map_err(|_| {
        Error::new(
            ErrorKind::ColumnNotFound,
            format!(
                "{who}: there is no clock column {clock:?}. The batch has {}. Name the clock as the \
                 batch names it.",
                batch
                    .names()
                    .iter()
                    .map(|n| format!("{n:?}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        )
    })
}

fn wrong_type(who: &str, msg: String) -> Error {
    Error::new(ErrorKind::WrongType, format!("{who}: {msg}"))
}

/// Units of `unit` in a second.
fn per_second(unit: PlUnit) -> i64 {
    match unit {
        PlUnit::Milliseconds => 1_000,
        PlUnit::Microseconds => 1_000_000,
        PlUnit::Nanoseconds => 1_000_000_000,
    }
}

/// A temporal clock on its wall clock, each value in `Option`: a `Date` as
/// its midnight in milliseconds, a naive `Datetime` as it is, a zoned one as
/// the local time of its instant in its zone, in its own unit. `None` for a
/// column of no temporal type.
fn wall(col: &PlColumn) -> Result<Option<Wall>, Error> {
    let polars = |e: polars::prelude::PolarsError| Error::from_polars(&e);
    match col.dtype() {
        DataType::Date => {
            let days = col.as_materialized_series().to_physical_repr();
            let days = days.i32().map_err(polars)?;
            Ok(Some((
                days.iter()
                    .map(|d| d.map(|d| i64::from(d) * 86_400_000))
                    .collect(),
                PlUnit::Milliseconds,
            )))
        }
        DataType::Datetime(unit, tz) => {
            let unit = *unit;
            let phys = col.as_materialized_series().to_physical_repr();
            let ints = phys.i64().map_err(polars)?;
            let values = match tz {
                None => ints.iter().collect(),
                Some(tz) => {
                    let zone = tz.to_chrono().map_err(polars)?;
                    let per = per_second(unit);
                    ints.iter()
                        .map(|v| {
                            v.map(|v| {
                                let secs = v.div_euclid(per);
                                let at = chrono::DateTime::from_timestamp(secs, 0)
                                    .map_or_else(|| chrono::NaiveDateTime::MIN, |d| d.naive_utc());
                                let shift = zone.offset_from_utc_datetime(&at).fix();
                                v.wrapping_add(i64::from(shift.local_minus_utc()) * per)
                            })
                        })
                        .collect()
                }
            };
            Ok(Some((values, unit)))
        }
        _ => Ok(None),
    }
}

/// `batch` with the f64 `terms` added after its columns, as Polars'
/// `with_columns` adds them: a term named like a column replaces it.
fn with_terms(batch: &Batch, terms: Vec<(String, Vec<Option<f64>>)>) -> Result<Batch, Error> {
    let mut frame: DataFrame = batch.frame.clone();
    let cols: Vec<PlColumn> = terms
        .into_iter()
        .map(|(name, values)| {
            Float64Chunked::from_iter_options(name.as_str().into(), values.into_iter())
                .into_series()
                .into_column()
        })
        .collect();
    for col in cols {
        frame.with_column(col).map_err(|e| Error::from_polars(&e))?;
    }
    let mut out = Batch::from_frame(frame);
    out.row_base = batch.row_base;
    Ok(out)
}

/// Fourier terms of a fixed period, the sine and cosine of each row's phase:
/// the Python package's `rheon.polars.ops.fourier`.
///
/// `clock` is a `Datetime` or `Date` column, read in nanoseconds of its
/// wall clock, under a [`Period::Duration`]; or an integer column, read in
/// its own units, under a [`Period::Units`]. `origin` is where every term's
/// phase is 0, in the clock's integer units -- an integer clock's own, or
/// nanoseconds of the wall clock since 1970-01-01 on a temporal one --
/// and `None` is 0, or on a temporal clock Monday 1970-01-05 when the
/// period is a whole number of weeks, as Polars' `dt.truncate` starts one.
/// `prefix` is the stem of the terms' names, `None` the clock's name.
///
/// Returns the batch with `2 * harmonics` columns added, named
/// `{prefix}_sin{i}_{period}` and `{prefix}_cos{i}_{period}` in the order
/// `sin1, cos1, sin2, ...` (the module docs give the definition).
///
/// ```
/// use rheon_bank::{Batch, Column, ops};
///
/// let hours: Vec<i64> = vec![0, 6, 12, 18];
/// let batch = Batch::new(&[Column::i64("h", &hours)])?;
/// let out = ops::fourier(&batch, "h", ops::Period::Units(24), 1, None, None)?;
/// let sin = out.field("h_sin1_24")?;
/// assert_eq!(sin.f64_at(1), Some(1.0));
/// # Ok::<(), rheon_bank::Error>(())
/// ```
///
/// # Errors
///
/// [`ErrorKind::Argument`]: `harmonics` is 0; the period is a calendar
/// unit, not a duration, or not above 0; `period * harmonics` reaches
/// `2^63`; `prefix` is empty. [`ErrorKind::ColumnNotFound`]: no column
/// `clock`. [`ErrorKind::WrongType`]: the clock is not of the period's kind
/// (a float clock, an integer clock with a duration, a temporal clock with
/// a number of units).
pub fn fourier(
    batch: &Batch,
    clock: &str,
    period: Period<'_>,
    harmonics: usize,
    origin: Option<i64>,
    prefix: Option<&str>,
) -> Result<Batch, Error> {
    let who = "fourier";
    let order = check_harmonics(harmonics, who)?;
    let stem = check_prefix(prefix, clock, who)?;
    let (p, label) = match period {
        Period::Units(p) => (p, p.to_string()),
        Period::Duration(text) => {
            let p = rheon_polars::parse_duration(text).map_err(|e| {
                if text.ends_with("mo") || text.ends_with('q') || text.ends_with('y') {
                    argument(
                        who,
                        format!(
                            "period {text:?} is a calendar unit, whose length varies. Use \
                             calendar_fourier for it."
                        ),
                    )
                } else {
                    argument(
                        who,
                        format!(
                            "period {}. Give a fixed duration such as \"1d\".",
                            e.trim_end_matches('.')
                        ),
                    )
                }
            })?;
            (p, text.to_string())
        }
    };
    if p <= 0 {
        return Err(argument(
            who,
            format!("period must be above 0, but it is {label}. Give a positive period."),
        ));
    }
    if p.checked_mul(order).is_none() {
        return Err(argument(
            who,
            format!(
                "period {label} times harmonics {order} must stay below 2**63 so the reduction \
                 is exact in Int64. Lower harmonics."
            ),
        ));
    }
    let col = clock_of(batch, clock, who)?;
    let polars = |e: polars::prelude::PolarsError| Error::from_polars(&e);
    let (t, t0): (Vec<Option<i64>>, i64) = match period {
        Period::Units(_) => {
            let dtype = col.dtype();
            if !dtype.is_integer() {
                return Err(wrong_type(
                    who,
                    format!(
                        "clock {clock:?} is not an integer column, but the period is an int. A \
                         float clock has no exact reduction, so cast it to integer units first; \
                         give a temporal clock a duration period."
                    ),
                ));
            }
            let series = col.as_materialized_series();
            let values: Vec<Option<i64>> = if *dtype == DataType::UInt64 {
                // A clock past 2^63 has no i64 value, but its residue does:
                // reduced modulo the period first, exactly.
                let u = series.u64().map_err(polars)?;
                u.iter()
                    .map(|v| v.map(|v| (v % p.unsigned_abs()) as i64))
                    .collect()
            } else {
                let wide = series.cast(&DataType::Int64).map_err(polars)?;
                wide.i64().map_err(polars)?.iter().collect()
            };
            (values, origin.unwrap_or(0))
        }
        Period::Duration(_) => {
            let Some((values, unit)) = wall(col)? else {
                return Err(wrong_type(
                    who,
                    format!(
                        "clock {clock:?} is not a Date or Datetime column, but the period is a \
                         duration. Use a temporal clock, or an integer clock with an int period."
                    ),
                ));
            };
            let to_ns = 1_000_000_000 / per_second(unit);
            let ns = values
                .into_iter()
                .map(|v| v.map(|v| v.wrapping_mul(to_ns)))
                .collect();
            let t0 = origin.unwrap_or(if p % WEEK_NS == 0 { MONDAY_NS } else { 0 });
            (ns, t0)
        }
    };
    let pf = p as f64;
    let base: Vec<Option<i64>> = t
        .iter()
        .map(|v| v.map(|v| (v.rem_euclid(p) - t0.rem_euclid(p)).rem_euclid(p)))
        .collect();
    let mut terms = Vec::with_capacity(2 * harmonics);
    for i in 1..=order {
        let x: Vec<Option<f64>> = base
            .iter()
            .map(|b| b.map(|b| ((b * i).rem_euclid(p) as f64 / pf) * TWO_PI))
            .collect();
        terms.push((
            format!("{stem}_sin{i}_{label}"),
            x.iter().map(|x| x.map(f64::sin)).collect(),
        ));
        terms.push((
            format!("{stem}_cos{i}_{label}"),
            x.iter().map(|x| x.map(f64::cos)).collect(),
        ));
    }
    with_terms(batch, terms)
}

/// The start of the calendar period of `every` that holds the naive wall
/// time `t` (in units of which `per` make a second), and the next start.
fn calendar_span(t: i64, per: i64, every: &str) -> (i64, i64) {
    let fixed = |len: i64, from: i64| {
        let s = t - (t - from).rem_euclid(len);
        (s, s + len)
    };
    match every {
        "1h" => fixed(3_600 * per, 0),
        "1d" => fixed(86_400 * per, 0),
        "1w" => fixed(7 * 86_400 * per, 4 * 86_400 * per),
        _ => {
            let months = match every {
                "1mo" => 1,
                "1q" => 3,
                _ => 12,
            };
            let day = 86_400 * per;
            let date = NaiveDate::from_ymd_opt(1970, 1, 1)
                .expect("the epoch is a date")
                .checked_add_signed(chrono::TimeDelta::days(t.div_euclid(day)))
                .unwrap_or(NaiveDate::MIN);
            let total = i64::from(date.year()) * 12 + i64::from(date.month0());
            let first = total - total.rem_euclid(months);
            let at = |total: i64| {
                let year = i32::try_from(total.div_euclid(12)).unwrap_or(i32::MAX);
                let month = total.rem_euclid(12) as u32 + 1;
                NaiveDate::from_ymd_opt(year, month, 1).map_or(i64::MAX, |d| {
                    d.signed_duration_since(NaiveDate::from_ymd_opt(1970, 1, 1).unwrap())
                        .num_days()
                        .wrapping_mul(day)
                })
            };
            (at(first), at(first + months))
        }
    }
}

/// Fourier terms of a calendar period, the share of its hour, day, week
/// (Monday to Sunday), month, quarter or year elapsed at each row: the
/// Python package's `rheon.polars.ops.calendar_fourier`.
///
/// `clock` is a `Datetime` or `Date` column; `every` the calendar unit as
/// Polars' `dt.truncate` writes it, `"1h"`, `"1d"`, `"1w"`, `"1mo"`,
/// `"1q"` or `"1y"`; `prefix` the stem of the terms' names, `None` for
/// `{clock}_cal`. These are statsmodels' `CalendarFourier(every,
/// harmonics).in_sample`.
///
/// Returns the batch with `2 * harmonics` columns added, named
/// `{prefix}_sin{i}_{every}` and `{prefix}_cos{i}_{every}` in the order
/// `sin1, cos1, sin2, ...` (the module docs give the definition).
///
/// # Errors
///
/// [`ErrorKind::Argument`]: `harmonics` is 0, `every` is not one of the
/// six units, or `prefix` is empty. [`ErrorKind::ColumnNotFound`]: no
/// column `clock`. [`ErrorKind::WrongType`]: the clock is not a `Date` or
/// `Datetime` column.
pub fn calendar_fourier(
    batch: &Batch,
    clock: &str,
    every: &str,
    harmonics: usize,
    prefix: Option<&str>,
) -> Result<Batch, Error> {
    let who = "calendar_fourier";
    let order = check_harmonics(harmonics, who)?;
    let default = format!("{clock}_cal");
    let stem = check_prefix(prefix, &default, who)?;
    if !CALENDAR.contains(&every) {
        return Err(argument(
            who,
            format!(
                "every must be one of {}, but it is {every:?}. For a fixed span of several \
                 units, use fourier's period.",
                CALENDAR.join(", ")
            ),
        ));
    }
    let col = clock_of(batch, clock, who)?;
    let Some((t, unit)) = wall(col)? else {
        return Err(wrong_type(
            who,
            format!(
                "clock {clock:?} is not a Date or Datetime column, but the terms read the \
                 calendar, which only a temporal clock has. Use a Date or Datetime clock."
            ),
        ));
    };
    let per = per_second(unit);
    let x: Vec<Option<f64>> = t
        .iter()
        .map(|v| {
            v.map(|t| {
                let (s, e) = calendar_span(t, per, every);
                ((t - s) as f64 / (e - s) as f64) * TWO_PI
            })
        })
        .collect();
    let mut terms = Vec::with_capacity(2 * harmonics);
    for i in 1..=order {
        let k = i as f64;
        let xi: Vec<Option<f64>> = x.iter().map(|x| x.map(|x| x * k)).collect();
        terms.push((
            format!("{stem}_sin{i}_{every}"),
            xi.iter().map(|x| x.map(f64::sin)).collect(),
        ));
        terms.push((
            format!("{stem}_cos{i}_{every}"),
            xi.iter().map(|x| x.map(f64::cos)).collect(),
        ));
    }
    with_terms(batch, terms)
}
