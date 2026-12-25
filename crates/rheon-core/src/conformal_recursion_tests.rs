//! [`Conformal`]'s recursion where a test on one stream of well-behaved rows
//! does not reach: which rows are held as late, the rows that only age what
//! is kept, a tracker that restarts, a late row decayed to nothing, and
//! [`Conformal::update_against_hit`] against [`Conformal::update_against`],
//! whose step it is documented to share.

use super::*;

/// A row is held for the late path only for a decay already taken, `age` in
/// `[0, 1)`, and a finite weight above 0; any other is a row in its place.
#[test]
fn a_row_is_held_late_only_for_a_decay_below_one_and_a_weight_above_zero() {
    let inf = f64::INFINITY;
    let nan = f64::NAN;
    for (own, age, held) in [
        (1.0, 0.5, true),
        (2.5, 0.0, true),
        (1.0, 1.0, false),
        (1.0, 1.5, false),
        (1.0, -0.5, false),
        (1.0, nan, false),
        (0.0, 0.5, false),
        (-1.0, 0.5, false),
        (inf, 0.5, false),
        (nan, 0.5, false),
    ] {
        let mut row = HeldRow::default();
        row.hold(own, age);
        assert_eq!(row.is_held(), held, "own {own}, age {age}");
        let late = row.take();
        assert_eq!(late.map(|l| (l.own, l.age)), held.then_some((own, age)));
    }
}

/// The late row's path is out of line, and only a row held late takes it:
/// a row in its place does not, whichever way it is scored.
#[test]
fn only_a_row_held_late_takes_the_late_path() {
    let taken = || LATE_PATHS.with(std::cell::Cell::get);
    let mut c = Conformal::new(0.9, 0.05).unwrap();
    let before = taken();
    for t in 0..20 {
        c.update_against(0.5, 1.0, 0.9, 1.0, None, 0);
        c.update_against_hit(0.5, 1.0, 0.9, 1.0, None, Some(t % 2 == 0), 0);
        // Held with no decay taken: a row in its place.
        c.hold_late_row(1.0, 1.0);
        c.update_against(0.5, 1.0, 0.9, 1.0, None, 0);
    }
    assert_eq!(taken(), before);
    c.hold_late_row(1.0, 0.5);
    c.update_against(0.5, 1.0, 1.0, 0.5, None, 0);
    assert_eq!(taken(), before + 1);
    c.hold_late_row(1.0, 0.5);
    c.update_against_hit(0.5, 1.0, 1.0, 0.5, None, Some(true), 0);
    assert_eq!(taken(), before + 2);
    // The hold is for that update alone.
    c.update_against_hit(0.5, 1.0, 0.9, 1.0, None, Some(true), 0);
    assert_eq!(taken(), before + 2);
}

/// A level outside `(0, 1)` is damage at its lower end too.
#[test]
fn a_restored_tracker_with_a_level_of_zero_is_damaged() {
    let mut c = Conformal::new(0.9, 0.05).unwrap();
    c.alpha = 0.0;
    assert!(!c.has_shape());
    c.alpha = f64::MIN_POSITIVE;
    assert!(c.has_shape());
}

/// One row as [`Conformal::update_against`] scores it and as
/// [`Conformal::update_against_hit`] does, the caller's `hit` being what
/// the row's own radius says of it.
#[derive(Clone, Copy)]
struct Row {
    resid: f64,
    sigma: f64,
    lam: f64,
    w: f64,
    shown: Option<f64>,
    held: usize,
}

/// Feed `row` to both, `b` told the hit `a`'s radius gives it, and hold the
/// two to the same bits.
fn step_both(a: &mut Conformal, b: &mut Conformal, row: Row, at: &str) {
    let Row {
        resid,
        sigma,
        lam,
        w,
        shown,
        held,
    } = row;
    let against = shown.or_else(|| {
        let m = a.multiplier()?;
        (sigma.is_finite() && sigma > 0.0).then_some(m * sigma)
    });
    let hit = against.filter(|q| q.is_finite()).map(|q| resid.abs() <= q);
    a.update_against(resid, sigma, lam, w, shown, held);
    b.update_against_hit(resid, sigma, lam, w, shown, hit, held);
    assert_eq!(a, b, "{at}");
}

fn uniform(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    (*state >> 11) as f64 / (1u64 << 53) as f64
}

/// Given the hit its own radius gives each row, `update_against_hit` leaves
/// the tracker as `update_against` does, to the bit, on every row: rows
/// waiting for labels before and after the start, weights that are not 1,
/// rows with no residual, no weight or no error scale, rows shown a radius
/// their residual ties with or none at all, and late rows.
#[test]
fn a_caller_hit_that_agrees_with_the_radius_steps_as_update_against_does() {
    for waiting in [false, true] {
        let mut s = 41u64;
        let mut a = Conformal::new(0.8, 0.3).unwrap();
        let mut b = a.clone();
        let (mut ties, mut late, mut aged) = (0, 0, 0);
        for t in 0..600 {
            let mut row = Row {
                resid: 4.0 * uniform(&mut s) - 2.0,
                sigma: 0.25 + 2.0 * uniform(&mut s),
                lam: 0.8 + 0.19 * uniform(&mut s),
                w: 0.2 + 3.0 * uniform(&mut s),
                shown: None,
                held: if waiting || t > 300 {
                    (7.0 * uniform(&mut s)) as usize
                } else {
                    0
                },
            };
            match t % 23 {
                3 => row.resid = f64::NAN,
                5 => row.w = 0.0,
                7 => row.sigma = 0.0,
                9 => row.sigma = f64::NAN,
                11 => row.sigma = f64::INFINITY,
                13 => row.sigma = -1.0,
                15 => row.shown = Some(f64::NAN),
                17 => {
                    row.shown = Some(row.resid.abs());
                    ties += 1;
                }
                19 => row.shown = Some(3.0 * uniform(&mut s)),
                _ => {}
            }
            if t % 7 == 4 {
                a.hold_late_row(row.w, 0.6);
                b.hold_late_row(row.w, 0.6);
                row.w *= 0.6;
                late += 1;
            }
            aged += usize::from(row.resid.is_nan() || row.w == 0.0);
            step_both(&mut a, &mut b, row, &format!("waiting {waiting}, row {t}"));
        }
        assert!(ties > 20 && late > 50 && aged > 40, "{ties} {late} {aged}");
        assert!(a.multiplier().is_some() && a.held_mean() > 0.0);
        assert!(a.coverage().is_some_and(|c| c > 0.0 && c < 1.0));
    }
}

/// A row with no residual only ages: the coverage's weight and the count
/// behind the mean weight halve at `λ = 0.5`, so the next row is half again
/// as much of each. A row whose caller has no `hit` to give ages the
/// coverage the same way while the multiplier steps.
#[test]
fn a_row_that_is_no_evidence_halves_the_weights_kept_at_a_decay_of_a_half() {
    for by_hit in [false, true] {
        let mut c = Conformal::new(0.9, 0.05).unwrap();
        // The start, then four hits of weight 1.
        for _ in 0..5 {
            c.update_against_hit(0.1, 1.0, 1.0, 1.0, None, Some(true), 0);
        }
        assert_eq!((c.cov_w, c.w_rows), (4.0, 5.0));
        let m = c.multiplier().unwrap();
        if by_hit {
            c.update_against_hit(0.1, 1.0, 0.5, 1.0, None, None, 0);
            assert!(c.multiplier().unwrap() < m, "the multiplier stepped");
            assert_eq!((c.cov_w, c.w_rows), (2.0, 3.5));
        } else {
            c.update_against_hit(f64::NAN, 1.0, 0.5, 1.0, None, Some(false), 0);
            assert_eq!(c.multiplier(), Some(m));
            assert_eq!((c.cov_w, c.w_rows), (2.0, 2.5));
        }
        // A miss of weight 1 at no decay: 2 of 3.
        c.update_against_hit(0.1, 1.0, 1.0, 3.0, None, Some(false), 0);
        assert_eq!(c.coverage(), Some(2.0 / 5.0));
        let rows = if by_hit { 4.5 } else { 3.5 };
        assert_eq!(c.w_mean, (rows - 1.0 + 3.0) / rows);
    }
}

/// After a multiplier overflows, the row that starts it again is not scored:
/// it only ages the coverage, so the weight kept at 1.5 falls to 0.75 at
/// `λ = 0.5` and the next hit is 1 of 1.75.
#[test]
fn the_row_that_restarts_a_tracker_ages_its_coverages_weight() {
    for by_hit in [false, true] {
        let mut c = Conformal::new(0.9, 1e308).unwrap();
        let mut row = |resid: f64, sigma: f64, lam: f64| {
            if by_hit {
                let q = c.multiplier().map_or(0.0, |m| m * sigma);
                c.update_against_hit(resid, sigma, lam, 1.0, None, Some(resid <= q), 0);
            } else {
                c.update(resid, sigma, lam, 1.0);
            }
            (c.multiplier(), c.coverage())
        };
        row(1.0, 1.0, 0.5); // the start
        row(5.0, 1.0, 0.5); // a miss: m is about 9e307
        assert_eq!(row(5.0, 1e-310, 0.5), (None, Some(0.0))); // and past MAX
        assert_eq!(row(1.0, 1.0, 0.5), (Some(norm_ppf(0.95)), Some(0.0)));
        assert_eq!(row(1.0, 1.0, 1.0).1, Some(1.0 / 1.75), "by_hit {by_hit}");
    }
}

/// A late row so old that its decay is 0, before any row has left a mean
/// weight: it steps by its own weight over a mean read as that weight, as a
/// first row does, not over 0. It weighs nothing in the coverage, which
/// stays unscored until a row with weight is.
#[test]
fn a_late_row_decayed_to_nothing_with_no_mean_weight_yet_steps_as_a_mean_row() {
    let (alpha, rate) = (0.2, 0.3);
    for by_hit in [false, true] {
        for resid in [0.1, 5.0] {
            let mut c = Conformal::new(1.0 - alpha, rate).unwrap();
            let row = |c: &mut Conformal| {
                c.hold_late_row(2.0, 0.0);
                if by_hit {
                    c.update_against_hit(resid, 1.0, 1.0, 0.0, None, Some(resid < 1.0), 0);
                } else {
                    c.update_against(resid, 1.0, 1.0, 0.0, None, 0);
                }
            };
            row(&mut c); // the start
            let z = c.multiplier().unwrap();
            row(&mut c);
            let miss = f64::from(u8::from(resid > z));
            assert_eq!(c.multiplier(), Some(z + rate * (miss - alpha)));
            assert_eq!(c.coverage(), None);
            // The first row with weight is the whole coverage.
            c.update_against_hit(0.1, 1.0, 1.0, 1.0, None, Some(true), 0);
            assert_eq!(c.coverage(), Some(1.0), "by_hit {by_hit}, resid {resid}");
        }
    }
}
