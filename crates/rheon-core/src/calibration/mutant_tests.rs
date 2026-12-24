//! Behaviour of [`Calibration`] and [`Coverage`] around their clock ring, their
//! restore checks, their saved form and the variance a coverage's Wald
//! statistic reads.

use super::*;
use crate::{DEFAULT_STATE_BYTES, HacKernel, LagKernel};

/// One damage to a saved state: its name, and the edit that makes it.
type Damage<T> = (&'static str, fn(&mut T));

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
}

fn at(t: f64) -> Stamp {
    Stamp::Raw(t, 0.0)
}

const BW: f64 = 6.0;
const BW_NS: Option<i128> = Some(6_000_000_000);

fn clock_cal() -> Calibration {
    Calibration::with_clock_bandwidth(BW, BW_NS, DEFAULT_STATE_BYTES)
}

fn clock_cov(q: f64) -> Coverage {
    Coverage::with_clock_bandwidth(q, BW, BW_NS, DEFAULT_STATE_BYTES)
}

fn rows(c: &mut Calibration, n: usize) {
    let mut s = 5u64;
    for i in 0..n {
        let p = 2.0 * lcg(&mut s);
        c.update_at(p, p + lcg(&mut s), 0.95, 1.0, 1.0, Some(at(i as f64)));
    }
}

fn cov_rows(c: &mut Coverage, n: usize) {
    let mut s = 9u64;
    for i in 0..n {
        let y = lcg(&mut s);
        c.update_at(0.1, y, 0.95, 1.0, 1.0, Some(at(i as f64)));
    }
}

/// Both hold the clock ring only where made on a clock bandwidth, and
/// report its span, its bytes, its cap and its latch; without one they
/// report nothing.
#[test]
fn the_clock_ring_is_reported_where_there_is_one() {
    let (mut c, mut v) = (clock_cal(), clock_cov(0.8));
    assert!(c.holds_clock() && v.holds_clock());
    assert_eq!(
        (c.clock_span(), v.clock_span()),
        (Some((BW, BW_NS)), Some((BW, BW_NS)))
    );
    let plain = Calibration::with_clock_bandwidth(BW, None, DEFAULT_STATE_BYTES);
    assert_eq!(plain.clock_span(), Some((BW, None)));
    assert_eq!(c.clock_state(), Some((160, DEFAULT_STATE_BYTES)));
    assert_eq!(v.clock_state(), Some((128, DEFAULT_STATE_BYTES)));
    assert_eq!(
        (c.clock_warned(), v.clock_warned()),
        (Some(false), Some(false))
    );
    rows(&mut c, 2);
    cov_rows(&mut v, 2);
    assert_eq!(c.clock_state(), Some((160 + 2 * 48, DEFAULT_STATE_BYTES)));
    assert_eq!(v.clock_state(), Some((128 + 2 * 40, DEFAULT_STATE_BYTES)));
    c.set_clock_cap(5000);
    v.set_clock_cap(6000);
    assert_eq!(c.clock_state(), Some((256, 5000)));
    assert_eq!(v.clock_state(), Some((208, 6000)));
    c.mark_clock_warned();
    v.mark_clock_warned();
    assert_eq!(
        (c.clock_warned(), v.clock_warned()),
        (Some(true), Some(true))
    );

    for (mut c, mut v) in [
        (Calibration::new(), Coverage::new(0.8, 0)),
        (Calibration::with_lags(2), Coverage::new(0.8, 2)),
    ] {
        assert!(!c.holds_clock() && !v.holds_clock());
        assert_eq!((c.clock_span(), v.clock_span()), (None, None));
        assert_eq!((c.clock_state(), v.clock_state()), (None, None));
        assert_eq!((c.clock_warned(), v.clock_warned()), (None, None));
        assert_eq!((c.state_over_cap(), v.state_over_cap()), (None, None));
        c.set_clock_cap(5);
        v.set_clock_cap(5);
        c.mark_clock_warned();
        v.mark_clock_warned();
        assert_eq!((c.clock_warned(), v.clock_warned()), (None, None));
        assert_eq!(
            (c.take_state_warning(), v.take_state_warning()),
            (None, None)
        );
    }
}

/// Past half its cap each warns once, and the row that would pass the cap is
/// refused and recorded, leaving what was held.
#[test]
fn a_clock_ring_warns_once_and_refuses_past_its_cap() {
    let mut c = Calibration::with_clock_bandwidth(100.0, None, 250);
    let mut v = Coverage::with_clock_bandwidth(0.8, 100.0, None, 200);
    c.update_at(1.0, 2.0, 1.0, 1.0, 1.0, Some(at(0.0)));
    v.update_at(1.0, 2.0, 1.0, 1.0, 1.0, Some(at(0.0)));
    assert_eq!(c.take_state_warning(), Some((208, 250)));
    assert_eq!(v.take_state_warning(), Some((168, 200)));
    assert_eq!(
        (c.take_state_warning(), v.take_state_warning()),
        (None, None)
    );
    assert_eq!((c.state_over_cap(), v.state_over_cap()), (None, None));
    let (held_c, held_v) = (c.clone(), v.clone());
    c.update_at(1.0, 2.0, 1.0, 1.0, 1.0, Some(at(1.0)));
    v.update_at(1.0, 2.0, 1.0, 1.0, 1.0, Some(at(1.0)));
    assert_eq!(c.state_over_cap(), Some((256, 250)));
    assert_eq!(v.state_over_cap(), Some((208, 200)));
    assert_eq!(c.n_eff(), held_c.n_eff());
    assert_eq!((v.w, v.w2, v.d), (held_v.w, held_v.w2, held_v.d));
}

/// A window other than Bartlett's is read back from the rows form at its
/// horizon, and from the clock ring at a horizon of 0.
#[test]
fn a_declared_window_is_read_back() {
    let k = LagKernel {
        kernel: HacKernel::Truncated,
        horizon: 2,
    };
    let clock = LagKernel {
        kernel: HacKernel::Truncated,
        horizon: 0,
    };
    let bartlett = LagKernel {
        kernel: HacKernel::Bartlett,
        horizon: 2,
    };
    assert_eq!(Calibration::with_lags(4).with_window(k).window(), Some(k));
    assert_eq!(Calibration::with_lags(4).window(), None);
    assert_eq!(
        Calibration::with_lags(4).with_window(bartlett).window(),
        None
    );
    assert_eq!(Calibration::new().with_window(k).window(), None);
    assert_eq!(clock_cal().with_window(k).window(), Some(clock));
    assert_eq!(clock_cal().window(), None);

    assert_eq!(Coverage::new(0.8, 4).with_window(k).window(), Some(k));
    assert_eq!(Coverage::new(0.8, 4).window(), None);
    assert_eq!(Coverage::new(0.8, 4).with_window(bartlett).window(), None);
    assert_eq!(Coverage::new(0.8, 0).with_window(k).window(), None);
    assert_eq!(clock_cov(0.8).with_window(k).window(), Some(clock));
    assert_eq!(clock_cov(0.8).with_window(bartlett).window(), None);
}

/// A lagged calibration's covariance cannot be merged by shards; a plain one
/// can, and a merged one reads the joint moments it was given.
#[test]
fn only_a_plain_calibration_shard_merges() {
    let mut plain = Calibration::new();
    plain.update(1.0, 2.0, 1.0, 1.0);
    plain.update(3.0, 2.5, 1.0, 1.0);
    let joint = plain.joint_if_mergeable().expect("plain").clone();
    assert_eq!(Calibration::from_merged_joint(joint), plain);
    assert!(Calibration::with_lags(2).joint_if_mergeable().is_err());
    assert!(clock_cal().joint_if_mergeable().is_err());
}

/// A restored clock calibration is refused unless its moments are two wide
/// and it holds the clock ring of the asked bandwidth with no lag sandwich.
#[test]
fn a_restored_clock_calibration_must_be_at_its_bandwidth() {
    let mut good = clock_cal();
    rows(&mut good, 4);
    assert!(good.has_shape_clock(BW, BW_NS));
    assert!(!good.has_shape_clock(BW + 1.0, BW_NS));
    assert!(!good.has_shape_clock(BW, None));
    let mut with_hac = good.clone();
    with_hac.hac = Some(crate::Sandwich::new(1, true, 2));
    assert!(!with_hac.has_shape_clock(BW, BW_NS));
    let mut wide = good.clone();
    wide.joint = crate::EwCov::new(3).without_runs();
    assert!(!wide.has_shape_clock(BW, BW_NS));
    assert!(!Calibration::new().has_shape_clock(BW, BW_NS));
}

/// A restored coverage is refused where its lags, level, sums or lag 0 are
/// not what a fresh one at those lags could hold.
#[test]
fn a_damaged_coverage_is_refused() {
    let mut good = Coverage::new(0.8, 3);
    let mut s = 2u64;
    for _ in 0..10 {
        good.update(0.1, lcg(&mut s), 0.9, 1.0);
    }
    assert!(good.has_shape(0.8, 3));
    assert!(!good.has_shape(0.5, 3) && !good.has_shape(0.8, 2));
    let damage: Vec<Damage<Coverage>> = vec![
        ("lag 0 not finite", |c| c.g = Some(f64::NAN)),
        ("lag 0 negative", |c| c.g = Some(-1.0)),
        ("a lag product", |c| c.p[0] = f64::NAN),
        ("a ring value", |c| c.ring[0] = f64::INFINITY),
        ("negative weight", |c| c.w = -1.0),
        ("negative squares", |c| c.w2 = -1.0),
        ("a short lag list", |c| {
            c.p.pop();
        }),
        ("a long ring", |c| c.ring.push_back(0.0)),
    ];
    for (what, f) in damage {
        let mut c = good.clone();
        f(&mut c);
        assert!(!c.has_shape(0.8, 3), "{what}");
    }
    let mut c = good.clone();
    c.g = Some(0.0);
    assert!(c.has_shape(0.8, 3));
    // A lag 0 kept with no lags is not a shape a fresh one has.
    let mut none = Coverage::new(0.8, 0);
    assert!(none.has_shape(0.8, 0));
    none.g = Some(1.0);
    assert!(!none.has_shape(0.8, 0));
}

#[test]
fn a_restored_clock_coverage_must_be_at_its_bandwidth() {
    let mut good = clock_cov(0.8);
    cov_rows(&mut good, 4);
    assert!(good.has_shape_clock(0.8, BW, BW_NS));
    assert!(!good.has_shape_clock(0.5, BW, BW_NS));
    assert!(!good.has_shape_clock(0.8, BW + 1.0, BW_NS));
    assert!(!good.has_shape_clock(0.8, BW, None));
    let damage: Vec<Damage<Coverage>> = vec![
        ("lags", |c| c.lags = 1),
        ("a lag product", |c| c.p = vec![0.0]),
        ("a ring value", |c| c.ring.push_back(0.0)),
        ("a lag 0", |c| c.g = Some(0.0)),
        ("weight", |c| c.w = f64::NAN),
        ("negative weight", |c| c.w = -1.0),
        ("negative squares", |c| c.w2 = -1.0),
        ("no clock ring", |c| c.clock_hac = None),
    ];
    for (what, f) in damage {
        let mut c = good.clone();
        f(&mut c);
        assert!(!c.has_shape_clock(0.8, BW, BW_NS), "{what}");
    }
}

/// The keys of the map a coverage saves as, in order.
fn keys(c: &Coverage) -> Vec<String> {
    let bytes = rmp_serde::to_vec_named(c).unwrap();
    let value = rmpv::decode::read_value(&mut bytes.as_slice()).unwrap();
    value
        .as_map()
        .unwrap()
        .iter()
        .map(|(k, _)| k.as_str().unwrap().to_string())
        .collect()
}

fn round_trips(c: &Coverage) {
    let named: Coverage = rmp_serde::from_slice(&rmp_serde::to_vec_named(c).unwrap()).unwrap();
    assert_eq!(&named, c);
}

/// A coverage saves the fields a state holds: the lag parts where kept, and
/// all of them once the ratio form is written, so saved states hold the same
/// bytes.
#[test]
fn a_coverage_saves_every_field_it_has_written() {
    let base = ["q", "w", "w2", "d", "lags"];
    let with = |extra: &[&str]| -> Vec<String> {
        base.iter().chain(extra).map(|s| s.to_string()).collect()
    };
    let full = with(&["p", "ring", "g", "clock_hac", "ratio"]);

    let fresh = Coverage::new(0.5, 0);
    assert_eq!(keys(&fresh), full);
    round_trips(&fresh);

    let mut old = Coverage::new(0.5, 0);
    old.ratio = false;
    assert_eq!(keys(&old), with(&[]));
    round_trips(&old);
    let mut old = Coverage::new(0.5, 3);
    old.ratio = false;
    assert_eq!(keys(&old), with(&["p", "g"]));
    round_trips(&old);
    old.update(1.0, 0.0, 1.0, 1.0);
    assert_eq!(keys(&old), with(&["p", "ring", "g"]));
    round_trips(&old);

    let mut clock = clock_cov(0.5);
    clock.ratio = false;
    assert_eq!(keys(&clock), with(&["p", "ring", "g", "clock_hac"]));
    round_trips(&clock);

    let w = Coverage::new(0.5, 3).with_window(LagKernel {
        kernel: HacKernel::Truncated,
        horizon: 2,
    });
    assert_eq!(
        keys(&w),
        with(&["p", "ring", "g", "clock_hac", "ratio", "window"])
    );
    round_trips(&w);
}

/// A zero-weight row ages the moments and the lag part exactly as the clock
/// alone does, and adds nothing: rule 9.
#[test]
fn a_zero_weight_row_only_ages_a_calibration() {
    for mut c in [Calibration::new(), Calibration::with_lags(2)] {
        let mut s = 4u64;
        for _ in 0..6 {
            let p = lcg(&mut s);
            c.update(p, p + lcg(&mut s), 0.9, 1.0);
        }
        let mut aged = c.clone();
        aged.age(0.5);
        c.update(3.0, -2.0, 0.5, 0.0);
        assert_eq!(c, aged);
        // As the first row of all.
        let mut first = Calibration::with_lags(2);
        let mut alone = first.clone();
        alone.age(0.5);
        first.update(3.0, -2.0, 0.5, 0.0);
        assert_eq!(first, alone);
    }
    // On the clock the moments age, and the ring neither gains a row nor
    // moves.
    let mut c = clock_cal();
    rows(&mut c, 5);
    let before = c.clone();
    c.update_at(3.0, -2.0, 0.5, 0.0, 1.0, Some(at(99.0)));
    assert_eq!(c.n_eff(), before.n_eff() * 0.5);
    let ch = c.clock_hac.as_ref().unwrap();
    let was = before.clock_hac.as_ref().unwrap();
    assert_eq!(ch.ring_len(), was.ring_len());
    let mut alone = was.clone();
    alone.age(0.5);
    assert_eq!(ch, &alone);
}

/// The coverage's sums after `lam` and nothing learned.
fn aged(c: &Coverage, lam: f64) -> (f64, f64, f64) {
    (c.w * lam, c.w2 * lam * lam, c.d * lam)
}

/// On the clock, a zero-weight row ages a coverage's sums and leaves its
/// ring as it was; a row with a value not a number ages them, and moves the
/// clock.
#[test]
fn a_clock_coverage_ages_on_a_row_it_does_not_score() {
    let mut c = clock_cov(0.7);
    cov_rows(&mut c, 5);
    let before = c.clone();
    c.update_at(0.0, 1.0, 0.5, 0.0, 1.0, Some(at(99.0)));
    assert_eq!((c.w, c.w2, c.d), aged(&before, 0.5));
    let mut ring = before.clock_hac.clone().unwrap();
    ring.age(0.5);
    assert_eq!(c.clock_hac.as_ref().unwrap(), &ring);
    // A zero-weight row of no decay changes nothing at all.
    let kept = c.clone();
    c.update_at(0.0, 1.0, 1.0, 0.0, 1.0, Some(at(100.0)));
    assert_eq!(c, kept);

    for (pred, y) in [(f64::NAN, 1.0), (0.0, f64::NAN)] {
        let mut c = before.clone();
        c.update_at(pred, y, 0.5, 1.0, 100.0, Some(at(100.0)));
        assert_eq!((c.w, c.w2, c.d), aged(&before, 0.5), "{pred} {y}");
        assert_eq!(c.clock_hac.as_ref().unwrap().ring_len(), 0, "{pred} {y}");
    }
}

/// A scored row on the clock adds its weight to the sums after their decay,
/// its indicator below the prediction at `1{y < pred} − q`, an outcome at
/// the prediction not below it.
#[test]
fn a_clock_coverage_sums_are_their_definition() {
    let q = 0.7;
    let mut c = clock_cov(q);
    let mut s = 21u64;
    let mut held: Vec<(f64, f64)> = Vec::new();
    for i in 0..40 {
        let pred = 0.1;
        let y = if i % 7 == 3 { pred } else { lcg(&mut s) };
        let w = 0.5 + (lcg(&mut s) + 0.5) * 2.0;
        let lam = 0.93;
        c.update_at(pred, y, lam, w, 1.0, Some(at(f64::from(i))));
        held.iter_mut().for_each(|r| r.0 *= lam);
        held.push((w, f64::from(u8::from(y < pred)) - q));
        let (w_sum, w2, d) = held.iter().fold((0.0, 0.0, 0.0), |a, r| {
            (a.0 + r.0, a.1 + r.0 * r.0, a.2 + r.0 * r.1)
        });
        for (got, want) in [(c.w, w_sum), (c.w2, w2), (c.d, d)] {
            assert!(
                (got - want).abs() <= 1e-12 * want.abs().max(1.0),
                "row {i}: {got} {want}"
            );
        }
    }
}

/// A state saved before the lag 0 was kept starts it at the null's
/// `q (1 − q) Σ ω²`, which then decays with the weights' squares.
#[test]
fn a_saved_coverage_without_a_lag_0_starts_it_at_the_null() {
    let mut c = Coverage::new(0.8, 3);
    let mut s = 6u64;
    for _ in 0..8 {
        c.update(0.1, lcg(&mut s), 1.0, 1.5);
    }
    let w2 = c.w2;
    c.g = None;
    let mut half = c.clone();
    c.age(1.0);
    assert_eq!(c.g, Some(0.8 * (1.0 - 0.8) * w2));
    half.age(0.5);
    assert_eq!(half.g, Some(0.8 * (1.0 - 0.8) * w2 * 0.25));
    assert_eq!(half.w2, w2 * 0.25);
    let mut none = Coverage::new(0.8, 0);
    none.update(0.1, 0.0, 1.0, 1.0);
    none.age(0.5);
    assert_eq!(none.g, None);
}

/// A lag sum by definition over `u = ω d` of the scored rows, `Σ_l k_l Σ_t
/// u_t u_{t−l}`.
fn lag_sum(u: &[f64], lags: usize, k: impl Fn(usize) -> f64) -> f64 {
    (1..=lags)
        .map(|l| k(l) * (l..u.len()).map(|t| u[t] * u[t - l]).sum::<f64>())
        .sum()
}

/// Under a declared window the variance takes the larger of its lag sum and
/// Bartlett's, so a window above reads its own and one below reads
/// Bartlett's.
#[test]
fn a_windowed_coverage_takes_the_larger_of_the_two_lag_sums() {
    let (q, lags) = (0.6, 6usize);
    let bartlett = |l: usize| 1.0 - l as f64 / (lags as f64 + 1.0);
    // A positive autocorrelation puts a flat window of all six lags above
    // Bartlett's; an alternating series puts one of lag 1 alone below it.
    for (alternating, horizon, above) in [(false, 7, true), (true, 2, false)] {
        let mut c = Coverage::new(q, lags).with_window(LagKernel {
            kernel: HacKernel::Truncated,
            horizon,
        });
        let truncated = |l: usize| f64::from(u8::from(l < horizon));
        let mut s = 13u64;
        let (mut u, mut prev) = (Vec::new(), 0.0);
        for i in 0..120 {
            let y = if alternating {
                if i % 2 == 0 { -1.0 } else { 1.0 }
            } else {
                prev = 0.95 * prev + lcg(&mut s);
                prev
            };
            let lam = 0.995;
            c.update(0.0, y, lam, 1.0);
            u.iter_mut().for_each(|v| *v *= lam);
            u.push(f64::from(u8::from(y < 0.0)) - q);
        }
        let (win, bart) = (lag_sum(&u, lags, truncated), lag_sum(&u, lags, bartlett));
        assert_eq!(win > bart, above, "{win} {bart}");
        let g: f64 = u.iter().map(|v| v * v).sum();
        let w2: f64 = (0..u.len())
            .map(|t| 0.995f64.powi(2 * (u.len() - 1 - t) as i32))
            .sum();
        let sd: f64 = u.iter().sum();
        let want = sd * sd / (q * (1.0 - q) * w2 * (g + 2.0 * win.max(bart)) / g);
        let got = c.wald().unwrap();
        assert!((got - want).abs() <= 1e-9 * want, "{got} vs {want}");
    }
}

/// With no horizon the statistic is the binomial's at Kish's size.
#[test]
fn a_coverage_without_a_horizon_is_the_binomial_test() {
    let q = 0.3;
    let mut c = Coverage::new(q, 0);
    for y in [-1.0, 1.0, 1.0, 1.0, 1.0] {
        c.update(0.0, y, 1.0, 1.0);
    }
    let d = 1.0 - 5.0 * q;
    let want = d * d / (q * (1.0 - q) * 5.0);
    assert!((c.wald().unwrap() - want).abs() < 1e-12);
}

/// A coverage in the state's old form at chosen sums: `level = q(1−q) w2 = 1`,
/// one lag at Bartlett's 1/2, `lagged = p/2`, lag 0 `g`, and `d`.
fn old_form(p: f64, g: Option<f64>, d: f64) -> Coverage {
    let mut c = Coverage::new(0.5, 1);
    c.ratio = false;
    c.w = 4.0;
    c.w2 = 4.0;
    c.d = d;
    c.p = vec![p];
    c.g = g;
    c
}

/// A state saved before the ratio form reads the null's lag 0 plus twice
/// Bartlett's lag sum where that leaves a variance above 0, else the
/// indicators' own lag 0 plus it; neither above 0 reads nothing.
#[test]
fn an_old_coverage_state_keeps_the_form_it_was_written_under() {
    // 1 + 2 · 0.5 = 2.
    assert_eq!(old_form(1.0, Some(3.0), 3.0).wald(), Some(4.5));
    // 1 − 1 = 0: the indicators' own, 3 − 1 = 2.
    assert_eq!(old_form(-1.0, Some(3.0), 3.0).wald(), Some(4.5));
    // 1 − 2 < 0: their own, 3 − 2 = 1.
    assert_eq!(old_form(-2.0, Some(3.0), 3.0).wald(), Some(9.0));
    // Their own 1 − 1 = 0, and below: none.
    assert_eq!(old_form(-1.0, Some(1.0), 3.0).wald(), None);
    assert_eq!(old_form(-2.0, Some(1.0), 3.0).wald(), None);
    // No lag 0 kept: the null's stands in, 1 − 2 < 0.
    assert_eq!(old_form(-2.0, None, 3.0).wald(), None);
    // Under a window it still reads Bartlett's sum alone.
    let mut w = old_form(1.0, Some(3.0), 3.0);
    w.window = Some(LagKernel {
        kernel: HacKernel::Truncated,
        horizon: 5,
    });
    assert_eq!(w.wald(), Some(4.5));
}

/// With its own lag 0 at 0, the variance is the null's level while there is
/// no lag product to weigh, and there is none where there is one.
#[test]
fn a_coverage_with_no_lag_0_reads_the_null_only_without_lag_products() {
    let mut c = old_form(0.0, Some(0.0), 3.0);
    c.ratio = true;
    assert_eq!(c.wald(), Some(9.0));
    c.p = vec![1.0];
    assert_eq!(c.wald(), None);
}

/// Clock rings saved on the decayed clock are cut once and moved once,
/// through the accumulators that hold them.
#[test]
fn saved_clock_rings_are_cut_and_moved_through_their_holders() {
    let (mut c, mut v) = (clock_cal(), clock_cov(0.8));
    rows(&mut c, 3);
    cov_rows(&mut v, 3);
    let (held_c, held_v) = (c.clone(), v.clone());
    let elapsed = |c: &Calibration, v: &Coverage| {
        (
            c.clock_hac.as_ref().unwrap().ring_len(),
            v.clock_hac.as_ref().unwrap().ring_len(),
        )
    };
    c.cut();
    v.cut();
    assert_eq!(elapsed(&c, &v), (3, 3));
    let to = (Some(at(2.0)), Some(Stamp::Raw(2.0, -4.0)));
    c.to_elapsed(to);
    v.to_elapsed(to);
    assert_eq!((c, v), (held_c, held_v), "already on the elapsed clock");
}

/// A zero-weight row learns nothing, even one whose deviation from the means
/// overflows: rule 9. Folded at weight 0, its `0 · ∞` would be NaN.
#[test]
fn a_zero_weight_row_past_the_floats_learns_nothing() {
    let mut c = Calibration::new();
    c.update(1.0, -1e308, 1.0, 1.0);
    c.update(2.0, -1e308, 1.0, 1.0);
    let held = c.clone();
    c.update(0.0, 1e308, 1.0, 0.0);
    assert_eq!(c, held);
    assert_eq!(c.slope(), Some(0.0));
}
