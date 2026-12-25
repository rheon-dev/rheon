//! [`SignedConformal`]'s recursion against its definition (the module docs),
//! its shape and accessors, what a [`ConformalSlot`] does with each level's
//! tracker, the default p-value window of a grid of decays, and the bounds
//! of the [`ConformalPRing`].

use super::*;
use crate::conformal::upper_z;

fn uniform(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*state >> 11) as f64 / (1u64 << 53) as f64
}

/// The signed recursion written from its definition: the means over the rows
/// counted and the coverage over the rows scored, each a sum over the rows
/// held, a row's share halving with each decay of a half after it.
struct Defined {
    alpha: f64,
    rate: f64,
    /// `(share, own weight, rows waiting)` of each row counted.
    counted: Vec<(f64, f64, f64)>,
    /// `(weight, hit)` of each row scored, the weight decayed to now.
    scored: Vec<(f64, f64)>,
    released: f64,
    m: Option<(f64, f64)>,
}

/// One row as [`SignedConformal`] takes it.
#[derive(Clone, Copy)]
struct Row {
    resid: f64,
    sigma: f64,
    lam: f64,
    own: f64,
    /// `Some(age)`: learned late, its weight `own · age`.
    late: Option<f64>,
    shown: Option<(f64, f64)>,
    emitted: Option<(f64, f64)>,
    hit: Option<Option<bool>>,
    held: usize,
}

impl Defined {
    fn row(&mut self, r: Row) {
        let age = r.late.unwrap_or(1.0);
        let w = r.own * age;
        for c in &mut self.counted {
            c.0 *= r.lam;
        }
        for s in &mut self.scored {
            s.0 *= r.lam;
        }
        if !(r.resid.is_finite() && r.own > 0.0) {
            return;
        }
        self.counted.push((age, r.own, r.held as f64));
        let Some((mut lo, mut hi)) = self.m else {
            self.released += 1.0;
            if self.released >= 1.0 + self.held_mean() {
                let z = upper_z(self.alpha);
                self.m = Some((z, z));
                self.released = 0.0;
            }
            return;
        };
        let own_sigma = r.sigma.is_finite() && r.sigma > 0.0;
        let q = r
            .shown
            .or_else(|| own_sigma.then_some((lo * r.sigma, hi * r.sigma)));
        let Some((q_lo, q_hi)) = q.filter(|q| q.0.is_finite() && q.1.is_finite()) else {
            return;
        };
        let hit = r.hit.unwrap_or_else(|| {
            let (e_lo, e_hi) = r.emitted.unwrap_or((q_lo, q_hi));
            let (a, b) = ((-e_lo).min(e_hi), (-e_lo).max(e_hi));
            (e_lo.is_finite() && e_hi.is_finite()).then_some(r.resid >= a && r.resid <= b)
        });
        if let Some(hit) = hit {
            self.scored.push((w, f64::from(u8::from(hit))));
        }
        let z = upper_z(self.alpha);
        // φ(z), the density of one tail at its quantile.
        let density = (-0.5 * z * z).exp() / (2.0 * std::f64::consts::PI).sqrt();
        let eta = self.rate / (1.0 + self.rate * density * self.held_mean() / HELD_GAIN_BOUND);
        let mean = self.weight_mean();
        let rel = if mean > 0.0 { r.own / mean } else { 1.0 };
        let step =
            |m: f64, miss: bool| m + eta * rel * (f64::from(u8::from(miss)) - self.alpha / 2.0);
        hi = step(hi, r.resid > q_hi);
        lo = step(lo, -r.resid > q_lo);
        self.m = Some((lo, hi));
    }

    fn mean_over(&self, f: impl Fn(&(f64, f64, f64)) -> f64) -> f64 {
        let n: f64 = self.counted.iter().map(|c| c.0).sum();
        if n > 0.0 {
            self.counted.iter().map(|c| c.0 * f(c)).sum::<f64>() / n
        } else {
            0.0
        }
    }

    fn weight_mean(&self) -> f64 {
        self.mean_over(|c| c.1)
    }

    fn held_mean(&self) -> f64 {
        self.mean_over(|c| c.2)
    }

    fn coverage(&self) -> Option<f64> {
        let total: f64 = self.scored.iter().map(|s| s.0).sum();
        (total > 0.0).then(|| self.scored.iter().map(|s| s.0 * s.1).sum::<f64>() / total)
    }
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * b.abs().max(1.0)
}

/// Every row of a mixed stream, against the definition: weights that are not
/// 1, rows of no weight or no residual, rows waiting for labels before and
/// after the start, late rows, no error scale of each kind, offsets shown at
/// score time with a side missing or a residual on one, emitted offsets, and
/// a caller's hit or none.
#[test]
fn the_signed_recursion_is_its_definition() {
    let nan = f64::NAN;
    for waiting in [false, true] {
        let mut s = 17u64;
        let (alpha, rate) = (1.0 - 0.8, 0.3);
        let mut c = SignedConformal::new(0.8, rate).unwrap();
        let mut d = Defined {
            alpha,
            rate,
            counted: Vec::new(),
            scored: Vec::new(),
            released: 0.0,
            m: None,
        };
        let (mut late, mut ties) = (0, 0);
        for t in 0..700 {
            let mut r = Row {
                resid: 5.0 * uniform(&mut s) - 2.0,
                sigma: 0.25 + 2.0 * uniform(&mut s),
                lam: 0.85 + 0.14 * uniform(&mut s),
                own: 0.2 + 3.0 * uniform(&mut s),
                late: (t % 7 == 4).then_some(0.6),
                shown: None,
                emitted: None,
                hit: None,
                held: if waiting || t > 350 {
                    (7.0 * uniform(&mut s)) as usize
                } else {
                    0
                },
            };
            let side = 2.0 * uniform(&mut s);
            match t % 29 {
                3 => r.resid = nan,
                5 => r.own = 0.0,
                7 => r.sigma = 0.0,
                9 => r.sigma = nan,
                11 => r.sigma = f64::INFINITY,
                13 => r.sigma = -1.0,
                15 => r.shown = Some((side, nan)),
                16 => r.shown = Some((nan, side)),
                17 | 18 => {
                    // The residual on the offset it is compared with: no miss.
                    r.shown = Some((r.resid.abs(), r.resid.abs()));
                    ties += 1;
                }
                19 => r.shown = Some((side, 2.0 - side)),
                21 => r.emitted = Some((side, 2.0 - side)),
                22 => r.emitted = Some((nan, side)),
                23 => r.hit = Some(Some(t % 2 == 0)),
                25 => r.hit = Some(None),
                _ => {}
            }
            let w = r.own * r.late.unwrap_or(1.0);
            if let Some(age) = r.late {
                c.hold_late_row(r.own, age);
                late += 1;
            }
            match r.hit {
                Some(hit) => {
                    c.update_against_hit(r.resid, r.sigma, r.lam, w, r.shown, hit, r.held);
                }
                None => c.update_against(r.resid, r.sigma, r.lam, w, r.shown, r.emitted, r.held),
            }
            d.row(r);
            let at = format!("waiting {waiting}, row {t}");
            match (c.multipliers(), d.m) {
                (Some(g), Some(w)) => {
                    assert!(close(g.0, w.0) && close(g.1, w.1), "{at}: {g:?} vs {w:?}");
                }
                (g, w) => assert_eq!(g, w, "{at}"),
            }
            match (c.coverage(), d.coverage()) {
                (Some(g), Some(w)) => assert!(close(g, w), "{at}: coverage {g} vs {w}"),
                (g, w) => assert_eq!(g, w, "{at}: coverage"),
            }
            assert!(close(c.w_mean, d.weight_mean()), "{at}: {}", c.w_mean);
            assert!(close(c.held_mean, d.held_mean()), "{at}: {}", c.held_mean);
        }
        assert!(late > 80 && ties > 40, "{late} {ties}");
        assert!(c.coverage().is_some_and(|v| v > 0.0 && v < 1.0));
    }
}

/// A late row so old that its decay is 0, before any row has left a mean
/// weight: it steps by its own weight over a mean read as that weight, not
/// over 0.
#[test]
fn a_signed_late_row_with_no_mean_weight_yet_steps_as_a_mean_row() {
    let (alpha, rate) = (1.0 - 0.8, 0.3);
    for resid in [0.1, 5.0, -5.0] {
        let mut c = SignedConformal::new(0.8, rate).unwrap();
        for _ in 0..2 {
            c.hold_late_row(2.0, 0.0);
            c.update(resid, 1.0, 1.0, 0.0);
        }
        let z = upper_z(alpha);
        let step = |miss: bool| z + rate * (f64::from(u8::from(miss)) - alpha / 2.0);
        assert_eq!(c.multipliers(), Some((step(-resid > z), step(resid > z))));
        assert_eq!(c.coverage(), None);
        c.update(0.1, 1.0, 1.0, 1.0);
        assert_eq!(c.coverage(), Some(1.0), "resid {resid}");
    }
}

/// A multiplier that overflows on one side starts both again, and the row
/// after it, which is scored against them, weighs in the coverage beside
/// what was kept.
#[test]
fn a_side_that_overflows_starts_both_multipliers_again() {
    let z = upper_z(1.0 - 0.9);
    let mut c = SignedConformal::new(0.9, 1e308).unwrap();
    c.update(1.0, 1.0, 1.0, 1.0); // the start
    c.update(5.0, 1.0, 1.0, 1.0); // a miss above: m_hi is about 9.5e307
    let (lo, hi) = c.multipliers().unwrap();
    assert!(hi > 9e307 && lo < 0.0 && lo.is_finite(), "{lo} {hi}");
    // Above again, against a radius of about 0.0095: past the largest
    // double, while the lower side stays finite.
    c.update(5.0, 1e-310, 1.0, 1.0);
    assert_eq!(c.multipliers(), Some((z, z)));
}

/// A row before the start, whether the first or one that starts a tracker
/// again, is not scored: it only ages the coverage's weight.
#[test]
fn a_row_before_the_start_ages_the_signed_coverages_weight() {
    let mut c = SignedConformal::new(0.9, 0.05).unwrap();
    // A tracker with coverage kept and no multiplier.
    c.cov = 0.5;
    c.cov_w = 4.0;
    assert!(c.multipliers().is_none());
    c.update(1.0, 1.0, 0.5, 1.0);
    assert_eq!((c.cov, c.cov_w), (0.5, 2.0));
}

/// Every field has its bound, each held on its own: a level strictly inside
/// (0, 1), a finite step above 0, multipliers of either sign that are unset
/// together, a coverage in [0, 1] and finite weights and counts of at least
/// 0.
#[test]
fn a_restored_signed_tracker_is_held_to_each_bound() {
    let nan = f64::NAN;
    let inf = f64::INFINITY;
    let mut sound = SignedConformal::new(0.9, 0.05).unwrap();
    assert!(sound.has_shape(), "not started");
    for t in 0..20 {
        sound.update(f64::from(t % 5) - 1.0, 1.0, 0.9, 1.0);
    }
    assert!(sound.has_shape());
    // `1 − c` of a coverage `c` under the rounding of 1.
    let mut whole = sound.clone();
    whole.alpha = 1.0;
    assert!(whole.has_shape());
    let mut negative = sound.clone();
    (negative.m_lo, negative.m_hi) = (-1.0, -2.0);
    assert!(negative.has_shape(), "no clamp at 0");
    type Edit = fn(&mut SignedConformal, f64);
    let damage: [(&str, Edit, &[f64]); 9] = [
        (
            "alpha",
            |c, v| c.alpha = v,
            &[0.0, 1.0 + f64::EPSILON, -0.5, nan],
        ),
        ("rate", |c, v| c.rate = v, &[0.0, -1.0, inf, nan]),
        ("m_lo", |c, v| c.m_lo = v, &[inf, nan]),
        ("m_hi", |c, v| c.m_hi = v, &[-inf, nan]),
        ("cov", |c, v| c.cov = v, &[1.5, -0.1, nan]),
        ("cov_w", |c, v| c.cov_w = v, &[-1.0, inf, nan]),
        ("w_mean", |c, v| c.w_mean = v, &[-1.0, inf]),
        ("w_rows", |c, v| c.w_rows = v, &[-1.0, inf]),
        ("held_mean", |c, v| c.held_mean = v, &[-1.0, inf]),
    ];
    for (field, edit, values) in damage {
        for &v in values {
            let mut c = sound.clone();
            edit(&mut c, v);
            assert!(!c.has_shape(), "{field} = {v}");
        }
    }
    for v in [-1.0, inf, nan] {
        let mut c = sound.clone();
        c.released = v;
        assert!(!c.has_shape(), "released = {v}");
    }
    let mut least = sound.clone();
    (least.alpha, least.rate) = (f64::MIN_POSITIVE, f64::MIN_POSITIVE);
    assert!(least.has_shape());
}

/// The offsets are `(m_lo · σ, m_hi · σ)` for a finite `σ > 0` once
/// started, the coverage `None` until a row is scored, and `alpha` what the
/// target leaves out.
#[test]
fn the_signed_accessors_read_the_multipliers() {
    let mut c = SignedConformal::new(0.9, 0.3).unwrap();
    assert_eq!(c.alpha(), 1.0 - 0.9);
    assert_eq!(
        (c.offsets(1.0), c.multipliers(), c.coverage()),
        (None, None, None)
    );
    c.update(1.0, 1.0, 1.0, 1.0);
    c.update(5.0, 1.0, 1.0, 1.0);
    let (lo, hi) = c.multipliers().unwrap();
    assert!(lo != hi);
    assert_eq!(c.offsets(2.0), Some((lo * 2.0, hi * 2.0)));
    for sigma in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(c.offsets(sigma), None, "sigma {sigma}");
    }
    assert_eq!(c.coverage(), Some(0.0));
    c.update(0.0, 1.0, 1.0, 1.0);
    assert_eq!(c.coverage(), Some(0.5));
    let mut one_side = c.clone();
    one_side.m_hi = f64::NAN;
    assert_eq!(
        (one_side.offsets(1.0), one_side.multipliers()),
        (None, None)
    );
}

/// Two trackers are equal when every field is the same bits, unset
/// multipliers included; one saved and loaded is the one saved, its derived
/// gain and start with it; and a count that is 0 is not written.
#[test]
fn signed_trackers_are_equal_to_the_bit_and_load_as_saved() {
    let fresh = SignedConformal::new(0.9, 0.05).unwrap();
    assert!(fresh == fresh.clone(), "NaN multipliers equal themselves");
    let load = |c: &SignedConformal| -> SignedConformal {
        rmp_serde::from_slice(&rmp_serde::to_vec_named(c).unwrap()).unwrap()
    };
    let keys = |c: &SignedConformal| -> Vec<String> {
        let bytes = rmp_serde::to_vec_named(c).unwrap();
        let map: std::collections::BTreeMap<String, f64> = rmp_serde::from_slice(&bytes).unwrap();
        map.into_keys().collect()
    };
    let mut c = fresh.clone();
    assert!(load(&c) == c);
    for k in ["held_mean", "released"] {
        assert!(!keys(&c).iter().any(|x| x == k), "{k} of 0 is not written");
    }
    // Waiting for its start with rows held: both counts are kept.
    c.update_against(1.0, 1.0, 0.9, 1.0, None, None, 3);
    assert!(c.held_mean == 3.0 && c.released == 1.0);
    assert!(keys(&c).iter().any(|x| x == "held_mean"));
    assert!(keys(&c).iter().any(|x| x == "released"));
    assert!(load(&c) == c);
    for t in 0..40 {
        c.update_against(f64::from(t % 5) - 2.0, 1.2, 0.97, 1.5, None, None, 3);
    }
    assert!(c.multipliers().is_some());
    assert!(load(&c) == c);
    let edits: [fn(&mut SignedConformal); 12] = [
        |c| c.alpha = c.alpha.next_up(),
        |c| c.rate = c.rate.next_up(),
        |c| c.m_lo = c.m_lo.next_up(),
        |c| c.m_hi = c.m_hi.next_up(),
        |c| c.cov = c.cov.next_up(),
        |c| c.cov_w = c.cov_w.next_up(),
        |c| c.w_mean = c.w_mean.next_up(),
        |c| c.w_rows = c.w_rows.next_up(),
        |c| c.held_mean = c.held_mean.next_up(),
        |c| c.released = c.released.next_up(),
        |c| c.gain = c.gain.next_up(),
        |c| c.z = c.z.next_up(),
    ];
    for (i, edit) in edits.iter().enumerate() {
        let mut other = c.clone();
        edit(&mut other);
        assert!(other != c, "field {i}");
    }
}

/// A slot of `levels` and the trackers it is documented to hold, one a level.
fn slot_and_levels(symmetric: bool) -> (ConformalSlot, ConformalSlot) {
    let slot = ConformalSlot::new(&[0.8, 0.95], 0.05, symmetric).unwrap();
    (slot.clone(), slot)
}

/// Feed both the same rows until they have started and scored.
fn warm(slot: &mut ConformalSlot) {
    for t in 0..30 {
        let resid = f64::from(t % 7) - 3.0;
        slot.update_against(resid, 1.0, 0.95, 1.0, None, None, 0);
    }
}

/// `shown` holds `[q_lo_0, q_hi_0, q_lo_1, q_hi_1]`: each level's tracker is
/// given its own pair, the symmetric one its lower entry, with the sorted
/// offsets the caller was shown at that level.
#[test]
fn a_slot_gives_each_level_its_own_shown_and_emitted_offsets() {
    for symmetric in [true, false] {
        for missed in 0..4 {
            let (mut slot, mut alone) = slot_and_levels(symmetric);
            warm(&mut slot);
            warm(&mut alone);
            let mut shown = [2.0; 4];
            shown[missed] = -2.5;
            let emitted = ([0.5, 1.5], [3.0, 0.25]);
            for resid in [1.0, -1.0] {
                slot.update_against(
                    resid,
                    1.0,
                    0.9,
                    1.0,
                    Some(&shown),
                    Some((&emitted.0, &emitted.1)),
                    0,
                );
                match &mut alone {
                    ConformalSlot::Symmetric(v) => {
                        for (li, c) in v.iter_mut().enumerate() {
                            let e = Some((emitted.0[li], emitted.1[li]));
                            c.update_against_emitted(
                                resid,
                                1.0,
                                0.9,
                                1.0,
                                Some(shown[2 * li]),
                                e,
                                0,
                            );
                        }
                    }
                    ConformalSlot::Asymmetric(v) => {
                        for (li, c) in v.iter_mut().enumerate() {
                            let pair = Some((shown[[0, 2][li]], shown[[1, 3][li]]));
                            let e = Some((emitted.0[li], emitted.1[li]));
                            c.update_against(resid, 1.0, 0.9, 1.0, pair, e, 0);
                        }
                    }
                }
                assert_eq!(slot, alone, "symmetric {symmetric}, shown[{missed}]");
            }
        }
    }
}

/// A late row held on a slot is held by every level's tracker.
#[test]
fn a_slot_holds_a_late_row_in_every_levels_tracker() {
    for symmetric in [true, false] {
        let (mut slot, mut alone) = slot_and_levels(symmetric);
        let (_, mut in_place) = slot_and_levels(symmetric);
        warm(&mut slot);
        warm(&mut alone);
        warm(&mut in_place);
        slot.hold_late_row(3.0, 0.5);
        slot.update_against(9.0, 1.0, 1.0, 1.5, None, None, 0);
        match &mut alone {
            ConformalSlot::Symmetric(v) => v.iter_mut().for_each(|c| {
                c.hold_late_row(3.0, 0.5);
                c.update_against(9.0, 1.0, 1.0, 1.5, None, 0);
            }),
            ConformalSlot::Asymmetric(v) => v.iter_mut().for_each(|c| {
                c.hold_late_row(3.0, 0.5);
                c.update(9.0, 1.0, 1.0, 1.5);
            }),
        }
        in_place.update_against(9.0, 1.0, 1.0, 1.5, None, None, 0);
        assert_eq!(slot, alone, "symmetric {symmetric}");
        assert_ne!(slot, in_place, "symmetric {symmetric}");
    }
}

/// A slot's length is its levels', its offsets each level's at the row's
/// `σ`, and its coverage each level's, none past the last level.
#[test]
fn a_slot_reads_each_levels_tracker() {
    for symmetric in [true, false] {
        let (mut slot, _) = slot_and_levels(symmetric);
        assert_eq!((slot.len(), slot.is_empty()), (2, false));
        let three = ConformalSlot::new(&[0.5, 0.8, 0.95], 0.05, symmetric).unwrap();
        assert_eq!(three.len(), 3);
        let (mut lo, mut hi) = (vec![7.0; 5], vec![7.0; 5]);
        slot.raw_offsets(1.0, &mut lo, &mut hi);
        assert_eq!((lo.len(), hi.len()), (2, 2));
        assert!(lo.iter().chain(&hi).all(|v| v.is_nan()));
        assert_eq!(slot.coverage(0), None);
        slot.update_against(1.0, 1.0, 1.0, 1.0, None, None, 0);
        slot.raw_offsets(2.0, &mut lo, &mut hi);
        for (li, level) in [0.8, 0.95].into_iter().enumerate() {
            let want = 2.0 * upper_z(1.0 - level);
            assert_eq!((lo[li], hi[li]), (want, want), "level {li}");
        }
        // Inside the wide level's interval, outside the narrow one's.
        slot.update_against(1.5, 1.0, 1.0, 1.0, None, None, 0);
        slot.update_against(0.0, 1.0, 1.0, 1.0, None, None, 0);
        assert_eq!(slot.coverage(0), Some(0.5));
        assert_eq!(slot.coverage(1), Some(1.0));
        assert_eq!(slot.coverage(2), None);
    }
}

/// A slot matches a fresh one of the same kind, the same number of levels
/// and sound trackers, and no other.
#[test]
fn a_restored_slot_matches_only_its_own_shape() {
    for symmetric in [true, false] {
        let (mut slot, fresh) = slot_and_levels(symmetric);
        warm(&mut slot);
        assert!(slot.matches_shape(&fresh));
        let fewer = ConformalSlot::new(&[0.8], 0.05, symmetric).unwrap();
        assert!(!slot.matches_shape(&fewer));
        assert!(!fewer.matches_shape(&slot));
        let (_, other) = slot_and_levels(!symmetric);
        assert!(!slot.matches_shape(&other));
        // Damage in the second level alone.
        let mut damaged = slot.clone();
        match &mut damaged {
            ConformalSlot::Symmetric(v) => {
                v[1] = Conformal::new(0.95, 0.05).unwrap();
                let bytes = rmp_serde::to_vec_named(&v[1]).unwrap();
                let mut map: std::collections::BTreeMap<String, f64> =
                    rmp_serde::from_slice(&bytes).unwrap();
                map.insert("cov".into(), 2.0);
                let bytes = rmp_serde::to_vec_named(&map).unwrap();
                v[1] = rmp_serde::from_slice(&bytes).unwrap();
            }
            ConformalSlot::Asymmetric(v) => v[1].cov = 2.0,
        }
        assert!(!damaged.matches_shape(&fresh), "symmetric {symmetric}");
    }
}

/// The default window of a grid of decays is that of its longest half-life,
/// ten of them; a grid holding any decay without a finite half-life above 0,
/// or none at all, keeps the default.
#[test]
fn a_grids_default_window_needs_every_decays_half_life() {
    let cap = DEFAULT_STATE_BYTES;
    let of = |d: &[Decay]| default_conformal_p_window_rows_for_grid(Some(d), cap);
    let nan = f64::NAN;
    let inf = f64::INFINITY;
    let good = Decay::Halflife(20.0);
    for bad in [
        Decay::Halflife(inf),
        Decay::Halflife(0.0),
        Decay::Halflife(-5.0),
        Decay::Halflife(nan),
        Decay::Lam(0.0),
        Decay::Lam(1.0),
        Decay::Lam(1.5),
        Decay::Lam(-0.5),
        Decay::Lam(nan),
        Decay::Lam(inf),
    ] {
        assert_eq!(of(&[bad, good]), DEFAULT_CONFORMAL_P_WINDOW_ROWS, "{bad:?}");
        assert_eq!(of(&[good, bad]), DEFAULT_CONFORMAL_P_WINDOW_ROWS, "{bad:?}");
    }
    assert_eq!(of(&[good]), 200);
    assert_eq!(of(&[good, Decay::Halflife(7.0)]), 200);
    // λ = 1/2 is a half-life of 1 row, λ = 2^(-1/64) of 64.
    assert_eq!(of(&[Decay::Lam(0.5)]), MIN_CONFORMAL_P_WINDOW_ROWS);
    let slow = Decay::Lam(0.5f64.powf(1.0 / 64.0));
    assert!((of(&[Decay::Halflife(7.0), slow]) as i64 - 640).abs() <= 1);
    assert_eq!(
        default_conformal_p_window_rows_for_grid(None, cap),
        DEFAULT_CONFORMAL_P_WINDOW_ROWS
    );
    assert_eq!(of(&[]), DEFAULT_CONFORMAL_P_WINDOW_ROWS);
}

fn rows_ring(n: usize) -> ConformalPRing {
    ConformalPRing::new(ConformalPWindow::Rows(n), DEFAULT_STATE_BYTES)
}

fn clock_ring(span: f64, cap: u64) -> ConformalPRing {
    ConformalPRing::new(
        ConformalPWindow::Clock {
            span,
            span_ns: Some(1),
        },
        cap,
    )
}

/// A ring of `n` rows holds the last `n` scores, however many have passed.
#[test]
fn a_rows_window_holds_the_last_n_scores() {
    for n in [1, 3, 4] {
        let mut ring = rows_ring(n);
        for i in 0..10u32 {
            ring.push(f64::from(i), 1.0, None, 1.0);
            let held: Vec<f64> = ring.entries.iter().map(|e| e.score).collect();
            let first = (i as usize + 1).saturating_sub(n) as u32;
            let want: Vec<f64> = (first..=i).map(f64::from).collect();
            assert_eq!(held, want, "n {n}, row {i}");
            assert_eq!((ring.len(), ring.is_empty()), (want.len(), false));
        }
    }
}

/// A ring is 64 bytes and 24 a score, its cap the bytes it was given, the
/// default the state default, and its span the clock's alone.
#[test]
fn a_ring_reports_its_bytes_its_cap_and_its_span() {
    assert_eq!(ConformalPRing::default_cap_bytes(), DEFAULT_STATE_BYTES);
    let mut ring = clock_ring(10.0, 500);
    assert_eq!((ring.state_bytes(), ring.cap_bytes()), (64, 500));
    ring.push(1.0, 1.0, None, 1.0);
    ring.push(1.0, 1.0, None, 1.0);
    assert_eq!((ring.state_bytes(), ring.cap_bytes()), (64 + 2 * 24, 500));
    assert_eq!(ring.clock_span(), Some((10.0, Some(1))));
    assert!(ring.is_clocked());
    assert_eq!(rows_ring(3).clock_span(), None);
}

/// The half-cap warning is taken once, with the bytes that crossed and the
/// cap; before that there is none. A reset leaves a ring as new.
#[test]
fn the_half_cap_warning_is_taken_once_and_a_reset_ring_is_new() {
    let cap = ConformalPRing::bytes_for(4);
    let mut ring = clock_ring(100.0, cap);
    assert_eq!(ring.take_state_warning(), None);
    assert!(ring.is_empty());
    for i in 0..5 {
        ring.push(1.0, 1.0, Some(Stamp::from(f64::from(i))), 1.0);
    }
    // 88 bytes, one score, is past half of 160.
    assert_eq!(ring.take_state_warning(), Some((88, cap)));
    assert_eq!(ring.take_state_warning(), None);
    assert!(ring.warned() && ring.state_over_cap().is_some());
    ring.reset();
    assert_eq!(ring, clock_ring(100.0, cap));
}

/// A p-value is read only of a score that is a number at least 0; a score
/// that is none, and a test weight that is none, do not stop the others.
#[test]
fn a_p_value_needs_a_finite_score_of_at_least_zero() {
    let inf = Decay::Halflife(f64::INFINITY);
    let mut ring = rows_ring(10);
    ring.push(1.0, 0.0, None, 1.0);
    assert_eq!(ring.p_value_at(1.0, 1.0, None, inf, 1.0), Some(1.0));
    assert_eq!(ring.p_value_at(0.0, 1.0, None, inf, 1.0), Some(1.0));
    for a in [-1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(ring.p_value_at(a, 1.0, None, inf, 1.0), None, "{a}");
    }
}

/// A weightless row is read at the mean weight of the entries that weigh
/// anything: one decayed to nothing is in the window and in neither sum.
#[test]
fn an_entry_decayed_to_nothing_is_not_in_the_entries_mean() {
    let hl = Decay::Halflife(1.0);
    let mut ring = rows_ring(10);
    ring.push(1.0, 0.0, None, 1.0);
    ring.push(2.0, 2000.0, None, 1.0);
    assert_eq!(hl.factor(2000.0), 0.0);
    // At the second score's own stamp: ω = (0, 1), the test row's weight 1.
    assert_eq!(ring.p_value_at(1.5, 0.0, None, hl, 0.0), Some(1.0));
    assert_eq!(ring.p_value_at(3.0, 0.0, None, hl, 0.0), Some(0.5));
}

/// A row with no score adds nothing, so it is never refused for the cap,
/// even where a lower cap was set on a restored ring: it advances the clock
/// and expires what has aged out.
#[test]
fn a_row_with_no_score_is_never_past_the_cap() {
    let mut ring = clock_ring(100.0, DEFAULT_STATE_BYTES);
    for i in 0..4 {
        ring.push(1.0, 1.0, Some(Stamp::from(f64::from(i))), 1.0);
    }
    ring.set_cap(ConformalPRing::bytes_for(1));
    ring.push(f64::NAN, 1.0, Some(Stamp::from(101.5)), 1.0);
    assert_eq!(ring.state_over_cap(), None);
    assert_eq!(ring.len(), 2, "the rows 100 old are gone");
    assert_eq!(ring.place.last(), Some(Stamp::from(101.5)));
}

/// A restored ring is held to each bound on its own: its window to the one
/// expected and to a size that is one, its entries to that window, its cap
/// to what it holds, and each entry to a score of at least 0, a weight above
/// 0 and a finite stamp.
#[test]
fn a_restored_ring_is_held_to_each_bound() {
    let filled = |mut ring: ConformalPRing| {
        for i in 0..3 {
            ring.push(1.0, 1.0, Some(Stamp::from(f64::from(i))), 1.0);
        }
        ring
    };
    for fresh in [rows_ring(3), clock_ring(10.0, DEFAULT_STATE_BYTES)] {
        let sound = filled(fresh.clone());
        assert_eq!(sound.len(), 3);
        assert!(sound.matches_shape(&fresh));
        type Edit = fn(&mut ConformalPEntry, f64);
        let damage: [(&str, Edit, &[f64]); 2] = [
            (
                "score",
                |e, v| e.score = v,
                &[-1.0, f64::INFINITY, f64::NAN],
            ),
            (
                "weight",
                |e, v| e.weight = v,
                &[0.0, -1.0, f64::INFINITY, f64::NAN],
            ),
        ];
        for (field, edit, values) in damage {
            for &v in values {
                let mut ring = sound.clone();
                edit(&mut ring.entries[1], v);
                assert!(!ring.matches_shape(&fresh), "{field} = {v}");
            }
        }
        let mut zero = sound.clone();
        zero.entries[1].score = 0.0;
        assert!(zero.matches_shape(&fresh), "a score of 0 is one");
        let mut endless = sound.clone();
        endless.entries[2].stamp = Stamp::from(f64::INFINITY);
        assert!(!endless.matches_shape(&fresh), "a stamp past every one");
        let mut capped = sound.clone();
        capped.cap_bytes = ConformalPRing::bytes_for(2);
        assert!(!capped.matches_shape(&fresh), "more than its cap");
        capped.cap_bytes = ConformalPRing::bytes_for(3);
        assert!(capped.matches_shape(&fresh), "exactly its cap");
        let mut below = fresh.clone();
        below.cap_bytes = CONFORMAL_P_FIXED_BYTES - 1;
        assert!(!below.matches_shape(&fresh), "a cap below an empty ring");
    }
    // Entries past a window of rows.
    let mut over = filled(rows_ring(3));
    over.window = ConformalPWindow::Rows(2);
    assert!(!over.matches_shape(&rows_ring(2)), "three rows in two");
    assert!(!over.matches_shape(&rows_ring(3)), "another window");
    assert!(!filled(rows_ring(3)).matches_shape(&rows_ring(4)));
    // Windows that are none, against their own kind.
    assert!(!rows_ring(0).matches_shape(&rows_ring(0)));
    assert!(rows_ring(1).matches_shape(&rows_ring(1)));
    for span in [0.0, -1.0, f64::INFINITY] {
        let ring = clock_ring(span, DEFAULT_STATE_BYTES);
        assert!(!ring.matches_shape(&ring), "span {span}");
    }
}

/// With rows waiting for their labels, the tracker starts once one more row
/// than the mean number waiting has been learned: with three waiting, on the
/// fourth.
#[test]
fn a_signed_tracker_with_rows_waiting_starts_after_one_more_than_they_are() {
    let mut c = SignedConformal::new(0.8, 0.3).unwrap();
    for row in 1..=4 {
        c.update_against(1.0, 1.0, 1.0, 1.0, None, None, 3);
        assert_eq!(c.multipliers().is_some(), row == 4, "row {row}");
    }
}
