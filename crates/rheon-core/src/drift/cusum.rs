//! The tabular two-sided CUSUM (Page 1954), on the clock.
//!
//! On a stream of standardized errors `z_t` (a residual over its scale, so 0
//! when the model is right on average), each arriving `d_t` clock units after
//! the one before:
//!
//! ```text
//! C⁺_t = max(0, C⁺_{t−1} + d_t (z_t − k))      an upward shift
//! C⁻_t = max(0, C⁻_{t−1} + d_t (−z_t − k))     a downward one
//! flag when  C⁺_t > h  or  C⁻_t > h
//! ```
//!
//! and both sums start again from 0 after a flag. `k`, Page's reference
//! value, is the shift tolerated, in units of the scale (half the shift to be
//! found, 0.5 by custom); `h`, the decision interval, how much accumulated
//! excess counts. At rows one clock unit apart this is Page's scheme exactly,
//! whose average run length on a standard normal stream at `k = 0.5` is about
//! 168 rows at `h = 4` and 465 at `h = 5`. Integrating over the clock, as the
//! library's Page-Hinkley detector does, makes the same shift held for the
//! same time count the same however many rows fall in it. The target mean is
//! 0: the errors of a model that is right on average.
//!
//! **The false-alarm run depends on the clock's steps.** A step `d` scales
//! the row's noise as well as its drift, so `d (z − k)` has variance `d²`,
//! and the sums are reflected at 0 and tested against `h` only at the rows.
//! At `h = 5`, `k = 0.5` and a mean step of 1, the average run on standard
//! normal errors (2,000 simulated runs each) is 469 rows at steps of 1, 79
//! at steps drawn from `Exp(1)`, and 30 at steps of 0.1 nine times in ten
//! and 9.1 otherwise. Scaling the noise by `√d` instead, as a Brownian
//! increment's, does not hold it either (472, 577 and 1,840 rows), since
//! the reflection and the test at the rows alone still depend on the steps.
//! Where a steady false-alarm rate matters, read the errors on a regular
//! clock or a row clock.

use serde::{Deserialize, Serialize};

fn is_zero(v: &f64) -> bool {
    *v == 0.0
}

/// The two-sided CUSUM on one stream: the module doc has the equations.
///
/// When `autocorr_adjust` is enabled, the detector also maintains an
/// exponentially weighted lag-1 autocorrelation estimate `rho = s_lag / s_sq`
/// over consecutive standardized residuals and divides each incoming `z` by
/// the exact AR(1) long-run standard deviation factor
/// `sqrt((1 + rho_pos) / (1 - rho_pos))` with `rho_pos = rho.clamp(0.0, 0.99)`.
/// Clipping at `0.0` from below ensures negative autocorrelation never loosens
/// the test. All four adjustment fields default to inactive/zero and are
/// omitted from serialization when inactive so pre-schema-74 and unadjusted
/// states keep their exact four-field wire form.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Cusum {
    /// The reference value `k`, in units of the scale.
    k: f64,
    /// The decision interval `h`, in units of the scale times the clock.
    h: f64,
    /// `C⁺`.
    up: f64,
    /// `C⁻`.
    down: f64,
    /// Scale CUSUM increments by the AR(1) long-run standard deviation factor.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    autocorr_adjust: bool,
    /// Previous finite standardized residual `z_{t-1}` for lag-1 pairing;
    /// cleared on gaps/session breaks (`clear_lags`) and resets.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    prev_z: Option<f64>,
    /// Decayed sum of adjacent products `Σ λ^{t-i} z_{i-1} z_i`.
    #[serde(default, skip_serializing_if = "is_zero")]
    s_lag: f64,
    /// Decayed sum of pair mean squares `Σ λ^{t-i} ½(z_{i-1}² + z_i²)`.
    /// By AM-GM, `|s_lag| <= s_sq` holds on every step.
    #[serde(default, skip_serializing_if = "is_zero")]
    s_sq: f64,
}

impl Cusum {
    /// An unadjusted two-sided tabular CUSUM (`autocorr_adjust = false`),
    /// implementing Page's (1954) recursion directly.
    pub fn new(k: f64, h: f64) -> Self {
        Self::with_autocorr_adjust(k, h, false)
    }

    /// A two-sided tabular CUSUM with optional AR(1) long-run variance scaling.
    pub fn with_autocorr_adjust(k: f64, h: f64, autocorr_adjust: bool) -> Self {
        Self {
            k,
            h,
            up: 0.0,
            down: 0.0,
            autocorr_adjust,
            prev_z: None,
            s_lag: 0.0,
            s_sq: 0.0,
        }
    }

    /// Whether AR(1) long-run variance scaling is enabled.
    pub fn autocorr_adjust(&self) -> bool {
        self.autocorr_adjust
    }

    /// Current exponentially weighted lag-1 autocorrelation estimate `rho` in
    /// `[-1, 1]`, or `0.0` when disabled or before any pair has been folded.
    pub fn autocorr(&self) -> f64 {
        if self.autocorr_adjust && self.s_sq > 0.0 {
            (self.s_lag / self.s_sq).clamp(-1.0, 1.0)
        } else {
            0.0
        }
    }

    /// `(C⁺, C⁻)`.
    pub fn sums(&self) -> (f64, f64) {
        (self.up, self.down)
    }

    /// Whether a restored state keeps the shape every row relies on: `k`
    /// finite and at least 0 and `h` finite and above 0, as a spec takes
    /// them, both sums finite and at least 0, and finite autocorrelation
    /// moments with `s_sq >= 0`.
    pub fn sound(&self) -> bool {
        self.k.is_finite()
            && self.k >= 0.0
            && self.h.is_finite()
            && self.h > 0.0
            && self.up.is_finite()
            && self.up >= 0.0
            && self.down.is_finite()
            && self.down >= 0.0
            && self.prev_z.is_none_or(f64::is_finite)
            && self.s_lag.is_finite()
            && self.s_sq.is_finite()
            && self.s_sq >= 0.0
    }

    /// Reset all mutable state (sums and autocorrelation moments) to fresh.
    pub fn reset(&mut self) {
        self.up = 0.0;
        self.down = 0.0;
        self.prev_z = None;
        self.s_lag = 0.0;
        self.s_sq = 0.0;
    }

    /// A step of the clock with no error to score: decay the autocorrelation
    /// moments by `lam` while preserving lag pairing (so a zero-weight row with
    /// `lam = 1.0` leaves the detector bit-identical).
    pub fn age(&mut self, lam: f64) {
        if self.autocorr_adjust {
            self.s_lag *= lam;
            self.s_sq *= lam;
        }
    }

    /// Break adjacency across a clock gap (`gap_cap`) or session boundary:
    /// drops `prev_z` while keeping the learned autocorrelation moments.
    pub fn clear_lags(&mut self) {
        self.prev_z = None;
    }

    /// Feed one standardized error `z`, `d` clock units after the one before,
    /// without decay (`lam = 1.0`).
    pub fn update(&mut self, z: f64, d: f64) -> bool {
        self.update_with_decay(z, d, 1.0)
    }

    /// Feed one standardized error `z`, `d` clock units after the one before,
    /// with autocorrelation decay factor `lam`. Returns whether either sum
    /// passed `h`, clearing both sums on a flag.
    ///
    /// A step of 0 adds nothing to either sum, whatever `z`: `0 · ∞` would
    /// be NaN, which `max(0, ·)` read as 0 and so wiped both.
    pub fn update_with_decay(&mut self, z: f64, d: f64, lam: f64) -> bool {
        if d == 0.0 {
            return false;
        }
        let z_eff = if self.autocorr_adjust && self.s_sq > 0.0 {
            let rho_pos = (self.s_lag / self.s_sq).clamp(0.0, 0.99);
            if rho_pos > 0.0 {
                let factor = ((1.0 + rho_pos) / (1.0 - rho_pos)).sqrt();
                z / factor
            } else {
                z
            }
        } else {
            z
        };
        self.up = (self.up + d * (z_eff - self.k)).max(0.0);
        self.down = (self.down + d * (-z_eff - self.k)).max(0.0);
        let flagged = self.up > self.h || self.down > self.h;
        if flagged {
            self.up = 0.0;
            self.down = 0.0;
        }
        if self.autocorr_adjust {
            self.s_lag *= lam;
            self.s_sq *= lam;
            if let Some(prev) = self.prev_z {
                let prod = prev * z;
                let sq = 0.5 * prev * prev + 0.5 * z * z;
                if prod.is_finite() && sq.is_finite() {
                    let new_lag = self.s_lag + prod;
                    let new_sq = self.s_sq + sq;
                    if new_lag.is_finite() && new_sq.is_finite() {
                        self.s_lag = new_lag;
                        self.s_sq = new_sq;
                    } else {
                        self.s_lag = 0.5 * self.s_lag + 0.5 * prod;
                        self.s_sq = 0.5 * self.s_sq + 0.5 * sq;
                    }
                }
            }
            self.prev_z = (z * z).is_finite().then_some(z);
        }
        flagged
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::SplitMix64;

    /// The false-alarm run depends on the clock's steps: on standard normal
    /// errors, irregular steps of mean 1 (`Exp(1)`, and 0.1 or 9.1) run
    /// shorter than steps of 1, which the module doc measures. Direction
    /// alone is held (review 2026-11-23, DRIFT-3; the user, 2026-11-23:
    /// keep `d (z − k)` and say so).
    #[test]
    fn irregular_steps_run_to_a_false_alarm_sooner_than_regular_ones() {
        let run = |step: &dyn Fn(&mut SplitMix64) -> f64, seed: u64| -> f64 {
            let mut g = SplitMix64::new(seed);
            let mut total = 0u64;
            let runs = 300;
            for _ in 0..runs {
                let mut c = Cusum::new(0.5, 5.0);
                let mut n = 0u64;
                loop {
                    n += 1;
                    let d = step(&mut g);
                    if c.update(normal(&mut g), d) {
                        break;
                    }
                }
                total += n;
            }
            total as f64 / f64::from(runs)
        };
        let unit = run(&|_| 1.0, 11);
        let exp = run(&|g| -(1.0 - g.uniform()).ln(), 11);
        let bursty = run(&|g| if g.uniform() < 0.9 { 0.1 } else { 9.1 }, 11);
        assert!(exp < unit, "Exp(1) {exp} against unit {unit}");
        assert!(bursty < unit, "bursty {bursty} against unit {unit}");
    }

    /// A restored CUSUM whose numbers are not finite is refused, each on its
    /// own (review 2026-11-23, DRIFT-5).
    #[test]
    fn a_restored_cusums_numbers_are_finite() {
        let mut a = Cusum::new(0.5, 5.0);
        a.update(1.5, 1.0);
        assert!(a.sound());
        for bad in [f64::NAN, f64::INFINITY] {
            for edit in [
                &(|c: &mut Cusum, v: f64| c.k = v) as &dyn Fn(&mut Cusum, f64),
                &|c, v| c.h = v,
                &|c, v| c.up = v,
                &|c, v| c.down = v,
            ] {
                let mut d = a.clone();
                edit(&mut d, bad);
                assert!(!d.sound(), "{d:?}");
            }
        }
    }

    /// A standard normal by Box-Muller from a seeded `SplitMix64`.
    fn normal(g: &mut SplitMix64) -> f64 {
        let u = 1.0 - g.uniform();
        let v = g.uniform();
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }

    /// Page's sums written out, each from its definition, on an irregular
    /// clock and a stream that shifts both ways.
    #[test]
    fn the_sums_are_pages_definitions() {
        let (k, h) = (0.5, 1e9);
        let mut c = Cusum::new(k, h);
        let (mut up, mut down) = (0.0f64, 0.0f64);
        let mut g = SplitMix64::new(3);
        for i in 0..2000 {
            let shift = match i / 500 {
                1 => 1.0,
                3 => -1.0,
                _ => 0.0,
            };
            let z = normal(&mut g) + shift;
            let d = 0.25 + 2.0 * g.uniform();
            assert!(!c.update(z, d));
            up = (up + d * (z - k)).max(0.0);
            down = (down + d * (-z - k)).max(0.0);
            let (u, w) = c.sums();
            assert_eq!(u.to_bits(), up.to_bits(), "row {i}");
            assert_eq!(w.to_bits(), down.to_bits(), "row {i}");
        }
    }

    /// The decision interval, both sides: a sum at `h` is not a flag, past it
    /// is, upward and downward, and a flag starts both sums again.
    #[test]
    fn h_itself_is_not_a_flag() {
        let mut c = Cusum::new(0.5, 2.0);
        assert!(!c.update(2.5, 1.0), "C+ = 2 = h");
        assert!(c.update(0.5 + 1e-9, 1.0), "C+ past h");
        assert_eq!(c.sums(), (0.0, 0.0));
        assert!(!c.update(-2.5, 1.0), "C- = 2 = h");
        assert!(c.update(-0.5 - 1e-9, 1.0), "C- past h");
        assert_eq!(c.sums(), (0.0, 0.0));
        // The clock weighs the excess: one unit of z - k over two units of
        // clock is two.
        let mut c = Cusum::new(0.5, 1.9);
        assert!(c.update(1.5, 2.0));
    }

    /// Page's average run length at `k = 0.5`, two-sided, on a standard
    /// normal stream: about 168 rows at `h = 4` and 465 at `h = 5`
    /// (Montgomery, *Introduction to Statistical Quality Control*, table of
    /// the tabular CUSUM's ARL). Each run is a geometric-like count whose
    /// standard deviation is about its mean, so 4,000 runs hold the mean to
    /// within 1.6% (one standard error); the bound is four.
    #[test]
    fn the_average_run_length_is_pages() {
        for (h, arl) in [(4.0, 168.0), (5.0, 465.0)] {
            let mut g = SplitMix64::new(h as u64 * 7919);
            let runs = 4000;
            let mut total = 0u64;
            let mut c = Cusum::new(0.5, h);
            for _ in 0..runs {
                let mut n = 0u64;
                loop {
                    n += 1;
                    // A run is geometric-like: 100,000 rows is hundreds of
                    // times its mean, so a detector that never flags fails
                    // here and does not hang.
                    assert!(n <= 100_000, "h = {h}: no flag in {n} rows");
                    if c.update(normal(&mut g), 1.0) {
                        break;
                    }
                }
                total += n;
            }
            let mean = total as f64 / runs as f64;
            let se = arl / (runs as f64).sqrt();
            assert!(
                (mean - arl).abs() < 4.0 * se,
                "h = {h}: {mean} rows against {arl}"
            );
        }
    }

    /// A shift of one standard deviation is found in about 10 rows at `h = 5`
    /// (the same table: 10.4).
    #[test]
    fn a_shift_of_one_scale_is_found_quickly() {
        let mut g = SplitMix64::new(5);
        let mut total = 0u64;
        let runs = 2000;
        for _ in 0..runs {
            let mut c = Cusum::new(0.5, 5.0);
            let mut n = 0u64;
            while !c.update(normal(&mut g) + 1.0, 1.0) {
                n += 1;
                assert!(n <= 100_000, "no flag in {n} rows of a shift");
            }
            total += n + 1;
        }
        let mean = total as f64 / runs as f64;
        assert!((mean - 10.4).abs() < 0.6, "{mean}");
    }

    #[test]
    fn a_saved_detector_goes_on_to_the_bit() {
        let mut a = Cusum::new(0.5, 5.0);
        let mut g = SplitMix64::new(13);
        for _ in 0..300 {
            a.update(normal(&mut g), 1.0);
        }
        let mut b: Cusum = rmp_serde::from_slice(&rmp_serde::to_vec_named(&a).unwrap()).unwrap();
        for _ in 0..3000 {
            let z = normal(&mut g) + 0.3;
            assert_eq!(a.update(z, 0.5), b.update(z, 0.5));
        }
        assert_eq!(a, b);
    }

    #[test]
    fn drf02_autocorr_adjust_calibrates_ar1_clips_negative_and_roundtrips() {
        let h = crate::cusum_threshold(crate::DEFAULT_DRIFT_FALSE_ALARM_RATE, 0.5).unwrap();
        let lam = (-1.0f64 / 200.0).exp2();

        // 1. AR(1) rho = 0.3 and 0.5: unadjusted spikes far past 1e-4, adjusted holds near/below target.
        for &(rho, min_unadj) in &[(0.3f64, 120usize), (0.5f64, 400usize)] {
            let mut g = SplitMix64::new((rho * 1000.0) as u64 + 17);
            let s = (1.0 - rho * rho).sqrt();
            let mut raw = Cusum::new(0.5, h);
            let mut adj = Cusum::with_autocorr_adjust(0.5, h, true);
            let mut z = normal(&mut g);
            let (mut f_raw, mut f_adj) = (0usize, 0usize);
            for _ in 0..200_000 {
                z = rho * z + s * normal(&mut g);
                f_raw += usize::from(raw.update_with_decay(z, 1.0, lam));
                f_adj += usize::from(adj.update_with_decay(z, 1.0, lam));
            }
            assert!(
                f_raw >= min_unadj,
                "rho={rho}: unadjusted flags {f_raw} too low"
            );
            assert!(
                f_adj <= 30,
                "rho={rho}: adjusted flags {f_adj} / 200k still inflated (raw={f_raw})"
            );
            assert!(
                (adj.autocorr() - rho).abs() < 0.25,
                "rho={rho}: estimated {}",
                adj.autocorr()
            );
        }

        // 2. Negative autocorrelation clips at 0 so the test is never loosened (matches raw).
        let mut raw_neg = Cusum::new(0.5, 5.0);
        let mut adj_neg = Cusum::with_autocorr_adjust(0.5, 5.0, true);
        for i in 0..400 {
            let z = if i % 2 == 0 { 1.2 } else { -1.2 };
            assert_eq!(
                raw_neg.update_with_decay(z, 1.0, lam),
                adj_neg.update_with_decay(z, 1.0, lam),
                "step {i}"
            );
            assert_eq!(raw_neg.sums(), adj_neg.sums());
        }
        assert!(adj_neg.autocorr() < -0.9);

        // 3. Unadjusted omits new fields (legacy 4-field wire form); adjusted roundtrips to the bit.
        let unadj_js = serde_json::to_string(&raw_neg).unwrap();
        assert!(!unadj_js.contains("autocorr_adjust"), "{unadj_js}");
        assert!(!unadj_js.contains("prev_z"), "{unadj_js}");
        assert!(!unadj_js.contains("s_lag"), "{unadj_js}");
        assert!(!unadj_js.contains("s_sq"), "{unadj_js}");
        let back_legacy: Cusum = serde_json::from_str(&unadj_js).unwrap();
        assert!(!back_legacy.autocorr_adjust());
        assert_eq!(back_legacy, raw_neg);

        let mut a = Cusum::with_autocorr_adjust(0.5, h, true);
        let mut g = SplitMix64::new(99);
        let mut z = 0.0;
        for _ in 0..300 {
            z = 0.4 * z + 0.916_515_139 * normal(&mut g);
            a.update_with_decay(z, 1.0, lam);
        }
        let mp = rmp_serde::to_vec_named(&a).unwrap();
        let mut b: Cusum = rmp_serde::from_slice(&mp).unwrap();
        assert_eq!(a, b);
        for _ in 0..1000 {
            z = 0.4 * z + 0.916_515_139 * normal(&mut g);
            assert_eq!(
                a.update_with_decay(z, 1.0, lam),
                b.update_with_decay(z, 1.0, lam)
            );
        }
        assert_eq!(a, b);

        // 4. age(1.0) is a no-op, clear_lags drops prev_z while keeping moments, reset restores fresh,
        // overflow stays finite, and sound() catches damaged autocorr fields.
        let before = a.clone();
        a.age(1.0);
        assert_eq!(a, before);
        let rho_before = a.autocorr();
        a.clear_lags();
        assert!(a.prev_z.is_none());
        assert_eq!(a.autocorr(), rho_before);

        assert!(a.update_with_decay(f64::MAX, 1.0, 1.0));
        assert!(a.sound());
        assert!(a.prev_z.is_none());

        a.reset();
        assert_eq!(a, Cusum::with_autocorr_adjust(0.5, h, true));

        let mut bad = before.clone();
        bad.prev_z = Some(f64::NAN);
        assert!(!bad.sound());
        let mut bad = before.clone();
        bad.s_lag = f64::INFINITY;
        assert!(!bad.sound());
        let mut bad = before.clone();
        bad.s_sq = -1.0;
        assert!(!bad.sound());
    }
}

#[cfg(test)]
#[path = "cusum_mutant_tests.rs"]
mod mutant_tests;
