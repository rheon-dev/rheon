//! The instant a row's target is known, which `emit_clocks` writes as
//! `known_clock` (docs/PLAN.md task 672; docs/records/TIME-RULES.md, a
//! row's known time `k`).
//!
//! It is shown, never decided on: the release compares the delay as a
//! difference of two clock values ([`Embargo::passed`]), never by forming
//! `clock + embargo` (TIME-RULES rule 8). On a float clock the sum here is
//! rounded once, as any sum of two doubles is.

use super::*;

impl Embargo {
    /// `at` plus the embargo: in integer nanoseconds on a temporal clock
    /// (exact for a duration), in the column's own units on an integer
    /// clock, rounded up to a whole unit, since a fractional delay is known
    /// at the first whole value at or past it; one addition on a float
    /// clock. `None` where the sum leaves the clock's range.
    fn known_at(self, at: ClockValue) -> Option<ClockValue> {
        match at {
            ClockValue::Ns(ns) => {
                let d = self.ns.unwrap_or_else(|| (self.units * 1e9).ceil() as i128);
                i64::try_from(i128::from(ns) + d).ok().map(ClockValue::Ns)
            }
            ClockValue::I64(v) => {
                let d = self.units.ceil();
                (d.is_finite() && d.abs() < 9.0e18)
                    .then(|| v.checked_add(d as i64))
                    .flatten()
                    .map(ClockValue::I64)
            }
            ClockValue::F64(v) => Some(ClockValue::F64(v + self.units)),
        }
    }
}

impl Stream {
    /// When the target of the row at clock `at` is known: `at` with no
    /// delay, `at` plus the `embargo`, or the row's `label_clock` value
    /// (`label`, `None` where it is null or not read). `None` for a spec
    /// with a formula target, which is known only once its window closes,
    /// after the row is written.
    pub(super) fn known_clock(
        &self,
        spec: &Spec,
        at: Option<ClockValue>,
        label: Option<ClockValue>,
    ) -> Option<ClockValue> {
        if spec.label_clock.is_some() {
            return label;
        }
        if spec.targets.defs().iter().any(|d| d.is_formula()) {
            return None;
        }
        match self.shared.embargo {
            Some(e) => at.and_then(|c| e.known_at(c)),
            None => at,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn embargo(units: f64, ns: Option<i128>) -> Embargo {
        Embargo { units, ns }
    }

    #[test]
    fn a_duration_adds_its_nanoseconds_exactly() {
        let e = embargo(300.0, Some(300_000_000_000));
        assert_eq!(
            e.known_at(ClockValue::Ns(1_700_000_000_123_456_789)),
            Some(ClockValue::Ns(1_700_000_300_123_456_789))
        );
    }

    #[test]
    fn an_integer_clock_rounds_a_fractional_delay_up() {
        assert_eq!(
            embargo(2.5, None).known_at(ClockValue::I64(10)),
            Some(ClockValue::I64(13))
        );
        assert_eq!(
            embargo(2.0, None).known_at(ClockValue::I64(10)),
            Some(ClockValue::I64(12))
        );
        assert_eq!(embargo(1.0, None).known_at(ClockValue::I64(i64::MAX)), None);
    }

    #[test]
    fn a_float_clock_adds_once() {
        assert_eq!(
            embargo(0.5, None).known_at(ClockValue::F64(3.25)),
            Some(ClockValue::F64(3.75))
        );
    }
}
