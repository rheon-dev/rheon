//! Readiness at read time: whether a group's next row, at a clock, would
//! reach the model with the gates that read no feature open, and how long
//! the group has been quiet by that clock (`ModelBank.groups` and
//! `ModelBank.last_row`, `ready` and `age`).

use super::drain::check_clock_dtype;
use super::*;
use crate::stream::{ClockDtype, ClockUnit};

/// A group's age: the clock it is read at less its last clock, in the form
/// the clock has, exactly.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Age {
    F64(f64),
    I64(i64),
    /// Nanoseconds.
    Ns(i64),
}

impl Age {
    /// `at` less `last`; `None` where the two are of different forms or the
    /// difference does not fit an `i64`.
    fn between(at: ClockValue, last: ClockValue) -> Option<Self> {
        match (at, last) {
            (ClockValue::F64(a), ClockValue::F64(l)) => Some(Self::F64(a - l)),
            (ClockValue::I64(a), ClockValue::I64(l)) => a.checked_sub(l).map(Self::I64),
            (ClockValue::Ns(a), ClockValue::Ns(l)) => a.checked_sub(l).map(Self::Ns),
            _ => None,
        }
    }
}

/// The `age` column over `ages`, as Polars would type a difference of two
/// values of the clock column: a number clock's in `Float64`, a temporal
/// one's in a `Duration` (a `Date`'s in microseconds, as Polars takes a
/// difference of dates), and an integer clock's in `Int64`, whatever its
/// width, so that a difference of unsigned values below 0 is not wrapped. A
/// `Float64` of nulls where there is no clock column or no chunk has said
/// what it is.
pub fn age_column(
    dtype: Option<&ClockDtype>,
    name: &str,
    ages: &[Option<Age>],
) -> PolarsResult<Column> {
    use polars::prelude::{DataType as D, TimeUnit as T};
    let ns_of = |a: &Option<Age>| match a {
        Some(Age::Ns(n)) => Some(*n),
        _ => None,
    };
    let duration = |per: i64, unit: T| -> PolarsResult<Column> {
        let v: Vec<Option<i64>> = ages
            .iter()
            .map(|a| ns_of(a).map(|n| n.div_euclid(per)))
            .collect();
        Column::new(name.into(), v).cast(&D::Duration(unit))
    };
    match dtype {
        Some(ClockDtype::Numeric) => Ok(Column::new(
            name.into(),
            ages.iter()
                .map(|a| match a {
                    Some(Age::F64(x)) => Some(*x),
                    _ => None,
                })
                .collect::<Vec<Option<f64>>>(),
        )),
        Some(ClockDtype::Int(_)) => Ok(Column::new(
            name.into(),
            ages.iter()
                .map(|a| match a {
                    Some(Age::I64(x)) => Some(*x),
                    _ => None,
                })
                .collect::<Vec<Option<i64>>>(),
        )),
        Some(ClockDtype::Date) => duration(1_000, T::Microseconds),
        Some(ClockDtype::Datetime { unit, .. } | ClockDtype::Duration { unit }) => match unit {
            ClockUnit::Ms => duration(1_000_000, T::Milliseconds),
            ClockUnit::Us => duration(1_000, T::Microseconds),
            ClockUnit::Ns => duration(1, T::Nanoseconds),
        },
        Some(ClockDtype::Rows) | None => {
            Ok(Column::new(name.into(), vec![None::<f64>; ages.len()]))
        }
    }
}

/// Each group of a spec, read at a clock: sorted by key as
/// [`Bank::groups`] is.
pub struct Readiness {
    pub groups: Vec<GroupKey>,
    /// Whether a row at the clock would reach the model with every gate
    /// that reads no feature open ([`Bank::readiness`]).
    pub ready: Vec<bool>,
    /// The clock less the group's last clock, `None` where the spec has no
    /// clock column or the group no last clock.
    pub age: Vec<Option<Age>>,
}

impl Bank {
    /// The dtype the clock columns of a frame over `specs` take (review
    /// round 4, N18): the clock column's own, as the bank keeps it from the
    /// first chunk (task 152), which every spec among them that reads a clock
    /// and has seen a chunk shares, one column holding one type. `None`,
    /// a `Float64` of nulls, where none has.
    pub(super) fn frame_clock(&self, specs: &[usize]) -> Result<Option<&ClockDtype>, String> {
        if let Some(si) = specs.iter().find(|&&si| si >= self.specs.len()) {
            return Err(spec_index_out_of_range(*si, self.specs.len()));
        }
        let mut found: Option<(usize, &ClockDtype)> = None;
        for &si in specs {
            let Some(d) = self.clock_dtypes[si]
                .as_ref()
                .filter(|d| **d != ClockDtype::Rows)
            else {
                continue;
            };
            match found {
                Some((first, f)) if f != d => {
                    return Err(format!(
                        "spec: spec {:?} keeps its clock as {} and spec {:?} as {}, but one clock \
                         column of the result holds one type. Read the two specs one at a time, \
                         with spec=.",
                        self.specs[first].name,
                        crate::arrow::dtype_name(&f.dtype()),
                        self.specs[si].name,
                        crate::arrow::dtype_name(&d.dtype())
                    ));
                }
                Some(_) => {}
                None => found = Some((si, d)),
            }
        }
        Ok(found.map(|(_, d)| d))
    }

    /// Check `at` against the clock of every spec in `specs` that reads one,
    /// and refuse it where none does.
    fn check_read_clock(&self, specs: &[usize], at: Option<ClockValue>) -> PolarsResult<()> {
        const WHO: &str = "at";
        let Some(at) = at else { return Ok(()) };
        if let ClockValue::F64(x) = at
            && !x.is_finite()
        {
            polars_bail!(ComputeError:
                "{WHO}: {x} is not a finite clock value. Pass a finite number."
            );
        }
        let mut clocked = false;
        for &si in specs {
            if self.specs[si].clock.is_some() {
                clocked = true;
                check_clock_dtype(
                    WHO,
                    &self.specs[si],
                    self.clock_dtypes[si].as_ref(),
                    at,
                    false,
                )?;
            }
        }
        if !clocked {
            polars_bail!(ComputeError:
                "{WHO}: no spec being read has a clock column, so there is no clock to read at. Leave \
                 at out; a spec with no clock column is read at its next row."
            );
        }
        Ok(())
    }

    /// Every group of spec `spec` -- or those `group` names, a key the bank
    /// has never seen giving nothing -- read at the clock `at`.
    ///
    /// `ready` is whether a row of the group at `at` would be withheld by
    /// none of the gates that read no feature: `min_settled_frac`,
    /// `min_weight` and a model's own waits (its warm-up, a start that has
    /// not converged, a fit not yet identified). It is read by scoring
    /// such a row as `predict` scores one, with no target and every feature
    /// 0 ([`Stream::ready_at`]), so a gate that reads the row's own
    /// features is not judged; [`Self::predict`] with a real row answers
    /// for it. The weight a gate reads is the stored one -- the row's decay
    /// comes after its read (hard rule 8) -- so `at` does not decay it; it
    /// moves the answer where the fit is a window of clock units, which the
    /// row's stamp cuts, and where a gap past `gap_cap` or a session change
    /// would break the group's rows. An `at` before a group's last clock
    /// reads as that clock does, a step of 0, as `predict` reads a row
    /// behind the state.
    ///
    /// `at` is `None` for each group's own last clock, and the age is then
    /// 0. A spec with no clock column has no `at`: it is read at its next
    /// row, and has no age.
    ///
    /// # Errors
    ///
    /// A broken bank, a `spec` out of range, an `at` of another type than
    /// the clock column's, one that is not finite, or one given where the
    /// spec reads no clock column.
    pub fn readiness(
        &self,
        spec: usize,
        group: Option<&[GroupKey]>,
        at: Option<ClockValue>,
    ) -> PolarsResult<Readiness> {
        let refused = |e: String| polars_err!(ComputeError: "{e}");
        self.refuse_reading_if_broken().map_err(refused)?;
        let keys = self.sorted_keys(spec, group).map_err(refused)?;
        self.check_read_clock(&[spec], at)?;
        let (s, cfg) = (&self.specs[spec], &self.clock_cfgs[spec]);
        let clocked = s.clock.is_some();
        let mut out = Readiness {
            groups: Vec::with_capacity(keys.len()),
            ready: Vec::with_capacity(keys.len()),
            age: Vec::with_capacity(keys.len()),
        };
        for key in keys {
            let stream = &self.states[spec][key];
            // The age is read from the group's last row, which a drain does
            // not move; with no `at`, the group is read where its clock is.
            let (last, row) = (
                stream.persisted.clock.last_clock(),
                stream.persisted.clock.last_row_clock(),
            );
            let read_at = if clocked { at.or(last) } else { None };
            out.groups.push(key.clone());
            out.ready.push(stream.ready_at(s, cfg, read_at));
            out.age.push(match (read_at, row) {
                (Some(a), Some(l)) if clocked => Age::between(a, l),
                _ => None,
            });
        }
        Ok(out)
    }

    /// [`Self::groups_table`] with two columns more, read at the clock `at`
    /// ([`Self::readiness`]): `ready`, a `Boolean`, and `age`, in the clock
    /// column's difference type ([`age_column`]). With no `at`, the table
    /// alone: a read at no clock has no age to give, and the table keeps the
    /// columns it had before the read at a clock was added.
    ///
    /// # Errors
    ///
    /// As [`Self::groups_table`]'s and [`Self::readiness`]'s.
    pub fn groups_table_at(
        &self,
        specs: &[usize],
        at: Option<ClockValue>,
    ) -> PolarsResult<DataFrame> {
        let refused = |e: String| polars_err!(ComputeError: "{e}");
        let mut df = self.groups_table(specs).map_err(refused)?;
        let Some(at) = at else {
            return Ok(df);
        };
        let at = Some(at);
        self.check_read_clock(specs, at)?;
        let clock = self.frame_clock(specs).map_err(refused)?;
        let (mut ready, mut ages) = (Vec::new(), Vec::new());
        for &si in specs {
            // A spec with no clock column has no `at`: it is read at its next row.
            let r = self.readiness(si, None, at.filter(|_| self.specs[si].clock.is_some()))?;
            ready.extend(r.ready);
            ages.extend(r.age);
        }
        df.with_column(Column::new("ready".into(), ready))?;
        df.with_column(age_column(clock, "age", &ages)?)?;
        Ok(df)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use polars::prelude::{DataType as D, TimeUnit as T};

    #[test]
    fn an_age_is_the_clock_less_the_last_clock_in_its_own_form() {
        assert_eq!(
            Age::between(ClockValue::F64(7.5), ClockValue::F64(2.0)),
            Some(Age::F64(5.5))
        );
        assert_eq!(
            Age::between(ClockValue::I64(3), ClockValue::I64(10)),
            Some(Age::I64(-7))
        );
        assert_eq!(
            Age::between(ClockValue::Ns(-5), ClockValue::Ns(5)),
            Some(Age::Ns(-10))
        );
        // Two forms are no age, and a difference that overflows is none.
        assert_eq!(Age::between(ClockValue::F64(1.0), ClockValue::I64(1)), None);
        assert_eq!(
            Age::between(ClockValue::I64(i64::MIN), ClockValue::I64(1)),
            None
        );
        assert_eq!(
            Age::between(ClockValue::Ns(i64::MAX), ClockValue::Ns(-1)),
            None
        );
    }

    #[test]
    fn the_age_column_takes_the_dtype_polars_gives_a_difference() {
        let ns = [Some(Age::Ns(1_500_000_000)), None, Some(Age::Ns(-2_500))];
        let col = |dtype: ClockDtype| age_column(Some(&dtype), "age", &ns).unwrap();
        let dt = |unit| ClockDtype::Datetime { unit, tz: None };
        assert_eq!(col(dt(ClockUnit::Ns)).dtype(), &D::Duration(T::Nanoseconds));
        assert_eq!(
            col(dt(ClockUnit::Us)).dtype(),
            &D::Duration(T::Microseconds)
        );
        assert_eq!(
            col(dt(ClockUnit::Ms)).dtype(),
            &D::Duration(T::Milliseconds)
        );
        assert_eq!(col(ClockDtype::Date).dtype(), &D::Duration(T::Microseconds));
        let us = col(dt(ClockUnit::Us));
        let us = us.as_materialized_series().cast(&D::Int64).unwrap();
        // Floored, so that an age before the last clock is not rounded up.
        assert_eq!(
            us.i64().unwrap().to_vec(),
            vec![Some(1_500_000), None, Some(-3)]
        );
        let nums = [Some(Age::F64(0.25)), None];
        let f = age_column(Some(&ClockDtype::Numeric), "age", &nums).unwrap();
        assert_eq!(f.dtype(), &D::Float64);
        assert_eq!(f.f64().unwrap().to_vec(), vec![Some(0.25), None]);
        let ints = [Some(Age::I64(-46)), Some(Age::I64(2))];
        let i = age_column(
            Some(&ClockDtype::Int(crate::stream::IntWidth::U8)),
            "age",
            &ints,
        )
        .unwrap();
        assert_eq!(i.i64().unwrap().to_vec(), vec![Some(-46), Some(2)]);
        for none in [None, Some(&ClockDtype::Rows)] {
            let c = age_column(none, "age", &ints).unwrap();
            assert_eq!(c.null_count(), 2);
            assert_eq!(c.dtype(), &D::Float64);
        }
    }
}
