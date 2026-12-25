//! Page-Hinkley drift detection (docs/ENHANCEMENTS.md E20), on the model's
//! clock (docs/PLAN.md task 146), and the other detectors a stream can keep
//! in its place (docs/PLAN.md task 508): ADWIN, DDM, EDDM, KSWIN and Page's
//! tabular CUSUM, each in its own file, and [`DriftDetector`], any of them.
//!
//! Decay and drift detection answer different questions. A half-life forgets
//! *smoothly and always*, which is right when the world moves gradually; it is
//! slow when the world breaks. A drift detector watches for a break and says so,
//! which lets a caller react at once — flag the row, or reset the state.
//!
//! Page-Hinkley on a stream of non-negative error values `e_t`, each arriving
//! `d_t` clock units after the last with decay `λ_t` over that step:
//!
//! ```text
//! W_t    = λ_t W_{t-1} + 1                       the mean's weight
//! mean_t = mean_{t-1} + (e_t − mean_{t-1}) / W_t the error's EW mean
//! m_t    = m_{t-1} + d_t (e_t − mean_t − delta)  cumulative signed excess
//! M_t    = min(M_{t-1}, m_t)                     the running low-water mark
//! detect when  m_t − M_t > threshold
//! ```
//!
//! An error learned late, behind newer ones, comes with the decay `λ^a` its
//! age `a` has taken and no step of the clock: it is `λ^a` of one in `W_t` and
//! in the mean, which is then the mean of the errors at their own times, and
//! it adds no excess.
//!
//! `delta` is the size of change to tolerate before accumulating, so ordinary
//! noise does not drift the statistic upward; `threshold` is how much
//! accumulated excess counts as a break, in error units times clock units.
//! The excess is integrated over the clock, so the same burst counts the
//! same whether the rows during it are one or a thousand to a clock unit;
//! and the mean decays at the model's half-life, so it forgets on the clock
//! as the model does. At rows one unit apart with no decay this is the
//! classic test, a running mean and one excess a row. A step with no error
//! to score ages the mean and adds no excess. This detects error going
//! *up*, which is the direction that matters for a model that has stopped
//! fitting.

use serde::{Deserialize, Serialize};

mod adwin;
mod calibrate;
mod cusum;
mod ddm;
mod detector;
mod eddm;
mod kswin;

pub use adwin::{Adwin, AdwinCfg, AdwinRange};
pub use calibrate::{
    DEFAULT_DRIFT_FALSE_ALARM_RATE, DEFAULT_KSWIN_MIN_EFFECT_SIZE, DEFAULT_PAGE_HINKLEY_CAP,
    DEFAULT_PAGE_HINKLEY_DELTA, DEFAULT_PAGE_HINKLEY_THRESHOLD, PAGE_HINKLEY_NO_DECAY_C0,
    cusum_threshold, kswin_stat_size, kswin_window_size, page_hinkley_capped_mean,
    page_hinkley_default_threshold, page_hinkley_threshold, page_hinkley_wald_exponent,
};
pub use cusum::Cusum;
pub use ddm::Ddm;
pub use detector::{DriftDetector, ErrorRate};
pub use eddm::Eddm;
pub use kswin::{Kswin, KswinCfg, ks_critical_h, ks_equal_tail};

fn uncapped() -> f64 {
    f64::INFINITY
}

fn is_uncapped(v: &f64) -> bool {
    *v == f64::INFINITY
}

/// Page-Hinkley state for one monitored signal.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PageHinkley {
    /// Tolerated magnitude of change before excess accumulates.
    pub delta: f64,
    /// Accumulated excess that counts as drift, in error units times clock
    /// units.
    pub threshold: f64,
    /// Upper bound on each scored error `min(e, cap)`; `f64::INFINITY` leaves
    /// scores uncapped. Omitted when infinite so uncapped states keep the
    /// seven-field wire form, and pre-cap states deserialize as uncapped.
    #[serde(
        default = "uncapped",
        skip_serializing_if = "is_uncapped",
        with = "crate::humanfloat::f64_or_tag"
    )]
    pub cap: f64,
    n: f64,
    /// The weight behind `mean`, decayed on the clock.
    w: f64,
    mean: f64,
    cum: f64,
    min_cum: f64,
}

impl PageHinkley {
    /// An uncapped Page-Hinkley detector (`cap = f64::INFINITY`).
    pub fn new(delta: f64, threshold: f64) -> Self {
        Self::with_cap(delta, threshold, f64::INFINITY)
    }

    /// A Page-Hinkley detector whose increment score is censored at `cap`
    /// (`min(e, cap)`), limiting any single outlier's leverage on the running
    /// excess. Pass `f64::INFINITY` for the uncapped form.
    pub fn with_cap(delta: f64, threshold: f64, cap: f64) -> Self {
        Self {
            delta,
            threshold,
            cap,
            n: 0.0,
            w: 0.0,
            mean: 0.0,
            cum: 0.0,
            min_cum: 0.0,
        }
    }

    /// Observations seen since the last reset.
    pub fn n(&self) -> f64 {
        self.n
    }

    /// How far the accumulated excess is above its low-water mark.
    pub fn statistic(&self) -> f64 {
        self.cum - self.min_cum
    }

    /// A step of the clock with no error to score: the mean's weight decays
    /// by `lam`, and nothing accumulates.
    pub fn age(&mut self, lam: f64) {
        self.w *= lam;
    }

    /// Feed one error value `e`, `d` clock units after the last step, whose
    /// decay is `lam`. Returns true when drift is detected, and clears the
    /// state so detection restarts from the new regime. A non-finite `e`
    /// ages the mean as [`PageHinkley::age`] does and is otherwise not seen.
    pub fn update(&mut self, e: f64, d: f64, lam: f64) -> bool {
        self.step(e, d, lam, 1.0)
    }

    /// [`PageHinkley::update`] for an error learned behind newer ones,
    /// `row` the decay it has already taken (`0 < row < 1`): it is `row` of
    /// one in the mean, `W = λ W + row`, as it would be had it come in its
    /// place. Its step of the clock `d` is 0, so it adds no excess. One whose
    /// decay is 0 or not a number is none, and the clock passes alone.
    #[cold]
    pub fn update_late(&mut self, e: f64, d: f64, lam: f64, row: f64) -> bool {
        if row > 0.0 {
            self.step(e, d, lam, row)
        } else {
            self.age(lam);
            false
        }
    }

    /// One error that is `row` of one in the mean.
    #[inline(always)]
    fn step(&mut self, e: f64, d: f64, lam: f64, row: f64) -> bool {
        if !e.is_finite() {
            self.age(lam);
            return false;
        }
        let e = e.min(self.cap);
        self.n += 1.0;
        self.w = lam * self.w + row;
        self.mean += row * (e - self.mean) / self.w;
        self.cum += d * (e - self.mean - self.delta);
        if self.cum < self.min_cum {
            self.min_cum = self.cum;
        }
        // An excess past the doubles below (a mean of `1e305` and a long
        // step at an error of 0) left both at `−∞` and the statistic NaN
        // for good. At a low the statistic is 0, so both start again there.
        if self.cum == f64::NEG_INFINITY {
            self.cum = 0.0;
            self.min_cum = 0.0;
        }
        if self.statistic() > self.threshold {
            self.reset();
            true
        } else {
            false
        }
    }

    /// Whether a restored state keeps the shape every row relies on: the
    /// settings a spec takes (`delta` finite and at least 0, `threshold`
    /// finite and above 0, `cap` above 0 and not NaN — finite or `+inf`),
    /// counts and a weight that are finite and at least 0, a finite mean, and
    /// a low-water mark at or below both 0 and the excess it marks. Both may
    /// be `−∞`, as 2.0.0 left an excess past the doubles below: the next
    /// error starts the two again at 0, as a step that reaches it does.
    pub fn sound(&self) -> bool {
        self.delta.is_finite()
            && self.delta >= 0.0
            && self.threshold.is_finite()
            && self.threshold > 0.0
            && !self.cap.is_nan()
            && self.cap > 0.0
            && self.n.is_finite()
            && self.n >= 0.0
            && self.w.is_finite()
            && self.w >= 0.0
            && self.mean.is_finite()
            && (self.cum == f64::NEG_INFINITY || self.cum.is_finite() && self.min_cum.is_finite())
            && self.min_cum <= 0.0
            && self.min_cum <= self.cum
    }

    pub fn reset(&mut self) {
        self.n = 0.0;
        self.w = 0.0;
        self.mean = 0.0;
        self.cum = 0.0;
        self.min_cum = 0.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An error learned behind newer ones is in the mean at its age, whatever
    /// order the errors came in, and neither adds excess nor fires.
    #[test]
    fn a_late_error_is_in_the_mean_at_its_age() {
        let decay = crate::Decay::Halflife(5.0);
        let e = |i: usize| 0.5 + (i as f64 * 0.618_033_988_749_895).fract();
        let mut p = PageHinkley::new(0.5, 20.0);
        // Every third error comes four places late.
        let late = |i: usize| i % 3 == 1 && i + 4 < 40;
        let (mut newest, mut step) = (0, 0.0);
        for i in 0..40 {
            step += 1.0;
            if !late(i) {
                p.update(e(i), step, decay.factor(step));
                (newest, step) = (i, 0.0);
            }
            // The row four on from a late one is in its place.
            if i >= 4 && late(i - 4) {
                let before = p.clone();
                let row = decay.factor((newest - (i - 4)) as f64);
                assert!(!p.update_late(e(i - 4), 0.0, 1.0, row));
                assert_eq!((p.cum, p.min_cum), (before.cum, before.min_cum));
                assert_eq!(p.n, before.n + 1.0);
            }
        }
        let at = |i: usize| 0.5f64.powf((newest - i) as f64 / 5.0);
        let w: f64 = (0..40).map(at).sum();
        let mean = (0..40).map(|i| at(i) * e(i)).sum::<f64>() / w;
        assert!((p.w / w - 1.0).abs() < 1e-13, "{} against {w}", p.w);
        assert!((p.mean - mean).abs() < 1e-13, "{} against {mean}", p.mean);
        // An age past the smallest double leaves nothing of the error, on a
        // detector that has seen none too, whose mean it would make 0/0.
        for row in [0.0, f64::NAN] {
            let mut none = PageHinkley::new(0.5, 20.0);
            assert!(!none.update_late(2.0, 0.0, 1.0, row));
            assert_eq!(none, PageHinkley::new(0.5, 20.0));
        }
    }

    /// A restored detector whose numbers are not finite is refused, each on
    /// its own (review 2026-11-23, DRIFT-5).
    #[test]
    fn a_restored_detectors_numbers_are_finite() {
        let mut a = PageHinkley::new(0.5, 20.0);
        for e in [1.0, 3.0, 0.5, 2.0] {
            a.update(e, 1.0, 0.9);
        }
        assert!(a.sound());
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for edit in [
                &(|p: &mut PageHinkley, v: f64| p.n = v) as &dyn Fn(&mut PageHinkley, f64),
                &|p, v| p.w = v,
                &|p, v| p.mean = v,
                &|p, v| p.cum = v,
                &|p, v| p.min_cum = v,
                &|p, v| p.delta = v,
                &|p, v| p.threshold = v,
            ] {
                let mut d = a.clone();
                edit(&mut d, bad);
                assert!(!d.sound(), "{d:?}");
            }
        }
    }

    /// 2.0.0 kept an excess past the doubles below as `−∞` and saved it: the
    /// pair restores, and the next error starts both again at 0, while an
    /// excess of `−∞` above a finite low is no detector's.
    #[test]
    fn an_excess_past_the_doubles_below_restores_and_starts_again() {
        let mut a = PageHinkley::new(0.5, 20.0);
        a.update(1.0, 1.0, 0.9);
        a.cum = f64::NEG_INFINITY;
        assert!(!a.sound());
        a.min_cum = f64::NEG_INFINITY;
        assert!(a.sound());
        assert!(!a.update(1.0, 1.0, 0.9));
        assert_eq!((a.cum, a.min_cum, a.statistic()), (0.0, 0.0, 0.0));
        assert!(a.sound());
    }

    fn lcg(state: &mut u64) -> f64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    #[test]
    fn the_statistic_is_the_excess_above_its_low_water_mark() {
        // Page-Hinkley written out: a running mean, a cumulative sum of
        // (e - mean - delta), and the distance of that sum above the lowest
        // value it has reached. Each piece is checked against a longhand
        // recomputation, and `n` counts the observations since the last reset.
        let (delta, threshold) = (0.05, 1e9); // never fires: measure, don't trip
        let mut ph = PageHinkley::new(delta, threshold);
        let (mut mean, mut cum, mut min_cum, mut n) = (0.0, 0.0, 0.0f64, 0.0);
        let mut s = 7u64;
        for i in 0..300 {
            let e = (1.0 + 0.5 * lcg(&mut s)).abs();
            assert!(!ph.update(e, 1.0, 1.0));
            n += 1.0;
            mean += (e - mean) / n;
            cum += e - mean - delta;
            min_cum = min_cum.min(cum);
            assert!((ph.n() - n).abs() < 1e-12, "row {i}: n");
            assert!(
                (ph.statistic() - (cum - min_cum)).abs() < 1e-9,
                "row {i}: {} vs {}",
                ph.statistic(),
                cum - min_cum
            );
            assert!(ph.statistic() >= 0.0, "row {i}: never negative");
        }
        assert!(
            n > 0.0 && min_cum < 0.0,
            "the low-water mark should have moved"
        );
    }

    #[test]
    fn a_non_finite_error_is_ignored_entirely() {
        let mut ph = PageHinkley::new(0.05, 5.0);
        let mut s = 11u64;
        for _ in 0..50 {
            ph.update((1.0 + 0.2 * lcg(&mut s)).abs(), 1.0, 1.0);
        }
        let (n, stat) = (ph.n(), ph.statistic());
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(
                !ph.update(bad, 1.0, 1.0),
                "a non-finite error must not signal drift"
            );
        }
        assert_eq!(ph.n(), n, "and must not count as an observation");
        assert_eq!(ph.statistic(), stat);
    }

    #[test]
    fn delta_sets_the_size_of_change_that_is_ignored() {
        // The allowance subtracted from every observation: a drift smaller
        // than delta must never accumulate, and a larger one must.
        let run = |delta: f64, jump: f64| {
            let mut ph = PageHinkley::new(delta, 5.0);
            let mut s = 13u64;
            for _ in 0..500 {
                ph.update(1.0 + 0.05 * lcg(&mut s), 1.0, 1.0);
            }
            (0..3000).any(|_| ph.update(1.0 + jump + 0.05 * lcg(&mut s), 1.0, 1.0))
        };
        assert!(!run(0.5, 0.1), "a jump well under delta must be absorbed");
        assert!(run(0.01, 0.1), "a jump well over delta must be caught");
    }

    #[test]
    fn quiet_stream_does_not_drift() {
        let mut ph = PageHinkley::new(0.01, 5.0);
        let mut s = 1u64;
        for _ in 0..20000 {
            let e = (1.0 + 0.2 * lcg(&mut s)).abs();
            assert!(
                !ph.update(e, 1.0, 1.0),
                "false positive on a stationary stream"
            );
        }
    }

    #[test]
    fn detects_a_step_change_in_error() {
        let mut ph = PageHinkley::new(0.01, 5.0);
        let mut s = 2u64;
        for _ in 0..2000 {
            ph.update((1.0 + 0.2 * lcg(&mut s)).abs(), 1.0, 1.0);
        }
        let mut detected_at = None;
        for i in 0..2000 {
            if ph.update((4.0 + 0.2 * lcg(&mut s)).abs(), 1.0, 1.0) {
                detected_at = Some(i);
                break;
            }
        }
        let at = detected_at.expect("no drift detected after a 4x error jump");
        assert!(at < 50, "took {at} rows to notice a 4x jump");
    }

    #[test]
    fn resets_after_detecting() {
        let mut ph = PageHinkley::new(0.01, 5.0);
        for _ in 0..100 {
            ph.update(1.0, 1.0, 1.0);
        }
        while !ph.update(10.0, 1.0, 1.0) {}
        assert_eq!(ph.n(), 0.0, "state should clear on detection");
        assert_eq!(ph.statistic(), 0.0);
    }

    #[test]
    fn a_bigger_threshold_is_slower() {
        let time_to_detect = |threshold: f64| {
            let mut ph = PageHinkley::new(0.01, threshold);
            for _ in 0..500 {
                ph.update(1.0, 1.0, 1.0);
            }
            (0..10000).position(|_| ph.update(3.0, 1.0, 1.0)).unwrap()
        };
        assert!(time_to_detect(50.0) > time_to_detect(5.0));
    }

    #[test]
    fn delta_absorbs_small_shifts() {
        // A shift smaller than delta must never accumulate into a detection.
        let mut ph = PageHinkley::new(1.0, 5.0);
        for _ in 0..500 {
            ph.update(1.0, 1.0, 1.0);
        }
        for _ in 0..20000 {
            assert!(
                !ph.update(1.5, 1.0, 1.0),
                "a shift below delta should be absorbed"
            );
        }
    }

    #[test]
    fn non_finite_values_are_ignored() {
        let mut ph = PageHinkley::new(0.01, 5.0);
        assert!(!ph.update(f64::NAN, 1.0, 1.0));
        assert!(!ph.update(f64::INFINITY, 1.0, 1.0));
        assert_eq!(ph.n(), 0.0);
    }

    /// Task 146 written out: the mean an EW mean whose weight decays by each
    /// step's `λ`, and the excess each error's distance above it less
    /// `delta`, times the clock since the last; checked against a longhand
    /// recomputation on irregular steps.
    #[test]
    fn the_statistic_is_the_clock_weighted_excess_against_a_decayed_mean() {
        let (delta, threshold, h) = (0.05, 1e9, 20.0);
        let mut ph = PageHinkley::new(delta, threshold);
        let (mut w, mut mean, mut cum, mut min_cum) = (0.0, 0.0, 0.0, 0.0f64);
        let mut s = 17u64;
        for i in 0..500 {
            let d = 1.5 * (lcg(&mut s) + 1.0);
            let lam = (-(d / h)).exp2();
            let e = (1.0 + 0.5 * lcg(&mut s)).abs();
            assert!(!ph.update(e, d, lam));
            w = lam * w + 1.0;
            mean += (e - mean) / w;
            cum += d * (e - mean - delta);
            min_cum = min_cum.min(cum);
            assert!(
                (ph.statistic() - (cum - min_cum)).abs() < 1e-9,
                "row {i}: {} vs {}",
                ph.statistic(),
                cum - min_cum
            );
        }
    }

    /// The same 30-unit burst, rows one and four to a clock unit: found at
    /// the same clock, to within a unit. Counting rows found it four times
    /// sooner at four to a unit.
    #[test]
    fn a_burst_is_found_at_the_same_clock_at_any_row_density() {
        let found = |per_unit: f64| {
            let d = 1.0 / per_unit;
            let lam = (-(d / 50.0)).exp2();
            let mut ph = PageHinkley::new(0.5, 20.0);
            let mut t = 0.0;
            while t < 100.0 {
                t += d;
                assert!(!ph.update(1.0, d, lam), "nothing to find before the burst");
            }
            while t < 130.0 {
                t += d;
                if ph.update(3.0, d, lam) {
                    return t - 100.0;
                }
            }
            f64::INFINITY
        };
        let (one, four) = (found(1.0), found(4.0));
        assert!(one < 30.0, "the burst was not found at one row a unit");
        assert!(
            (one - four).abs() <= 1.0,
            "{one} against {four} clock units"
        );
    }

    /// A step with no error to score ages the mean, so the clock reaches it
    /// on every row: two steps' decay before an error is one step's decay
    /// of their product.
    #[test]
    fn a_step_without_an_error_ages_the_mean() {
        let (mut aged, mut once) = (PageHinkley::new(0.1, 1e9), PageHinkley::new(0.1, 1e9));
        let mut s = 19u64;
        for i in 0..400 {
            let e = (1.0 + lcg(&mut s)).abs();
            if i % 4 == 0 {
                aged.age(0.9);
                aged.update(e, 1.0, 0.8);
                once.update(e, 1.0, 0.9 * 0.8);
            } else {
                aged.update(e, 1.0, 0.95);
                once.update(e, 1.0, 0.95);
            }
        }
        assert!((aged.mean - once.mean).abs() < 1e-12);
        assert!((aged.statistic() - once.statistic()).abs() < 1e-9);
        let mut nan = once.clone();
        nan.update(f64::NAN, 1.0, 0.5);
        once.age(0.5);
        assert_eq!(nan, once, "a non-finite error is a step with no error");
    }

    /// Drift is a statistic strictly above the threshold, the module doc's
    /// `m_t − M_t > threshold`: at the threshold exactly it is not.
    #[test]
    fn the_threshold_itself_is_not_drift() {
        let mut ph = PageHinkley::new(0.0, 1.0);
        assert!(!ph.update(0.0, 1.0, 1.0));
        // The mean is 1 after the second error, whose excess is `2 − 1`.
        assert!(!ph.update(2.0, 1.0, 1.0));
        assert_eq!(ph.statistic(), 1.0);
        assert_eq!(ph.n(), 2.0, "not reset");
        assert!(ph.update(5.0, 1.0, 1.0), "past it");
    }

    /// Capping censors each score to `min(e, cap)`, so one 50-sigma outlier
    /// cannot trip a threshold of 8 at `cap = 4`, while uncapped trips on the
    /// single spike.
    #[test]
    fn cap_censors_single_outliers_and_roundtrips_cleanly() {
        let mut capped = PageHinkley::with_cap(0.5, 8.0, 4.0);
        let mut uncapped = PageHinkley::new(0.5, 20.0);
        for _ in 0..200 {
            assert!(!capped.update(0.8, 1.0, 1.0));
            assert!(!uncapped.update(0.8, 1.0, 1.0));
        }
        assert!(!capped.update(50.0, 1.0, 1.0), "capped ignores one spike");
        assert!(
            uncapped.update(50.0, 1.0, 1.0),
            "uncapped trips on one spike"
        );

        // Capped state round-trips through msgpack and JSON preserving `cap`.
        let mp = rmp_serde::to_vec_named(&capped).unwrap();
        let back: PageHinkley = rmp_serde::from_slice(&mp).unwrap();
        assert_eq!(back, capped);
        let js = serde_json::to_string(&capped).unwrap();
        assert!(js.contains("\"cap\":4.0"), "{js}");
        let back_js: PageHinkley = serde_json::from_str(&js).unwrap();
        assert_eq!(back_js, capped);

        // Uncapped omits `cap`, and a legacy 7-field state deserializes as
        // uncapped (`f64::INFINITY`).
        let legacy_js = serde_json::to_string(&uncapped).unwrap();
        assert!(!legacy_js.contains("cap"), "{legacy_js}");
        let restored: PageHinkley = serde_json::from_str(&legacy_js).unwrap();
        assert_eq!(restored.cap, f64::INFINITY);
        assert!(restored.sound());

        // `sound` checks `cap`: +inf and finite positive pass; <=0, -inf, NaN fail.
        for bad in [0.0, -1.0, f64::NEG_INFINITY, f64::NAN] {
            let mut d = capped.clone();
            d.cap = bad;
            assert!(!d.sound(), "cap={bad}");
        }
    }
}
