//! The restart's hysteresis (the `restart` module docs; PLAN 900): the line
//! of one row is read only once a target's history, since its last start,
//! has weighed more than one row aged to a row about to teach it.
//!
//! On the build before it a target with no refit to run read its level
//! alone, which one Poisson count of 17 or more identifies: under any
//! half-life it started again on every row and served none.

use super::gap_tests::{CASES, H, bits, decayed_batch, gap_in_se, levels, spec, stream_at};
use super::prox_tests::lcg;
use super::*;

type Rows = Vec<(Vec<f64>, f64)>;

/// How the first rows are fitted.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Start {
    /// The default adaptive refit.
    Refit,
    /// `refit_rows=0`.
    NoRefit,
    /// The refit given up before it begins, as a group past `refit_budget`.
    GivenUp,
}

const STARTS: [Start; 3] = [Start::Refit, Start::NoRefit, Start::GivenUp];

fn model(c: &GlmCfg, start: Start) -> Glm {
    let mut c = c.clone();
    if start == Start::NoRefit {
        c.adaptive_refit = false;
        c.refit_rows = 0;
    }
    let mut m = Glm::new(c).unwrap();
    if start == Start::GivenUp {
        m.refit_give_up();
    }
    m
}

fn poisson(half: f64) -> GlmCfg {
    let mut c = spec(GlmFamily::Poisson, GlmLink::Log, true);
    c.decay = Decay::Halflife(half);
    c
}

/// The probit's mean at an intercept of −2 is about 0.02: at a half-life of
/// 200 rows its few events leave rows past `max_se`, which the gate
/// withholds with the restart or without it.
fn rare(link: GlmLink, level: f64) -> bool {
    link == GlmLink::Probit && level == -2.0
}

/// The largest coefficient, infinite where one is not finite.
fn worst(m: &Glm) -> f64 {
    m.coefficients()[0]
        .iter()
        .map(|v| {
            if v.is_finite() {
                v.abs()
            } else {
                f64::INFINITY
            }
        })
        .fold(0.0, f64::max)
}

/// Poisson streams of means `e^4` to `e^12` at half-lives of 20 to 1e6
/// rows, with no refit and with it given up: none starts again, every row
/// from the tenth is served, and every output is that of the recursion with
/// no restart in it, to the bit.
#[test]
fn a_poisson_of_large_counts_with_no_refit_is_served() {
    for level in [2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 12.0] {
        for half in [20.0, 200.0, 2000.0, 1e6] {
            let c = poisson(half);
            let rows = stream_at(&c, level, 600, 4);
            for start in [Start::NoRefit, Start::GivenUp] {
                let what = format!("e^{level}, half-life {half}, {start:?}");
                let (mut a, mut b) = (model(&c, start), model(&c, start));
                b.work.no_restart = true;
                for (i, (x, y)) in rows.iter().enumerate() {
                    let got = bits(&mut a, x, *y, 1.0);
                    assert_eq!(got, bits(&mut b, x, *y, 1.0), "{what}, row {i}");
                    assert!(
                        i < 10 || f64::from_bits(got.0).is_finite(),
                        "{what}: row {i} withheld"
                    );
                }
                assert_eq!(a.restarts(), 0, "{what}");
            }
        }
    }
}

/// Every family, with and without a refit, at small and large levels: the
/// fit after 3,000 rows at a half-life of 200 is within half a standard
/// error of the decayed maximum-likelihood fit of the same rows (Newton on
/// the oracle's LU; the worst read 0.37), and at least 90% are served.
#[test]
#[ignore = "extended: 7 families at 3 or 4 levels, 3 starts, a batch fit each"]
fn every_start_ends_at_the_decayed_maximum() {
    for (family, link) in CASES {
        let c = spec(family, link, true);
        for &level in levels(family) {
            let rows = stream_at(&c, level, 3000, 11);
            let (want, se) = decayed_batch(&c, &rows, 0, 0.0);
            for start in STARTS {
                let mut m = model(&c, start);
                let mut served = 0usize;
                for (x, y) in &rows {
                    served += usize::from(m.step(x, &[Some(*y)], 1.0, 1.0).pred[0].is_finite());
                }
                let off = gap_in_se(&m.coefficients()[0], &want, &se);
                let what = format!("{family:?} {link:?} at {level}, {start:?}");
                assert!(off < 0.5, "{what}: {off} standard errors off");
                assert!(
                    served >= 2700 || rare(link, level),
                    "{what}: served {served}"
                );
                assert_eq!(m.restarts(), 0, "{what}");
            }
        }
    }
}

/// The restart is kept where it belongs. With no refit, and with one given
/// up, a history of hundreds of rows a gap of 20 half-lives decays to less
/// than one starts again, once, and from the next row the target is a new
/// model fed the rows from the gap's row on, to the bit; at a gap that
/// leaves more than one row it does not. A second gap starts it again.
#[test]
fn a_target_with_no_refit_starts_again_after_a_gap() {
    for level in [-0.2, 4.0, 8.0] {
        let c = poisson(H);
        let rows = stream_at(&c, level, 1800, 5);
        for start in [Start::NoRefit, Start::GivenUp] {
            let what = format!("e^{level}, {start:?}");
            let mut m = model(&c, start);
            for (x, y) in &rows[..1000] {
                m.step(x, &[Some(*y)], 1.0, 1.0);
            }
            let mut near = m.clone();
            let (x, y) = &rows[1000];
            near.step(x, &[Some(*y)], 1.0 + 8.0 * H, 1.0);
            assert_eq!(near.restarts(), 0, "{what}: 8 half-lives keep a row");
            for from in [1000, 1400] {
                let mut fresh = model(&c, start);
                for (i, (x, y)) in rows[from..from + 400].iter().enumerate() {
                    let d = if i == 0 { 1.0 + 20.0 * H } else { 1.0 };
                    let (a, b) = (bits(&mut m, x, *y, d), bits(&mut fresh, x, *y, d));
                    assert_eq!(a.1, b.1, "{what}, row {i} after the gap");
                    assert!(i == 0 || a.0 == b.0, "{what}, row {i} after the gap");
                }
            }
            assert_eq!(m.restarts(), 2, "{what}");
        }
    }
}

/// At a half-life of a row or less the decayed count of a regular stream
/// never passes one row after a row's decay, `λ/(1 − λ) ≤ 1`: no target
/// starts again, whatever its refit has tried, and every output is the
/// recursion's own. With the refit's first check read as the hysteresis,
/// every family started again a row after each first check.
#[test]
fn a_half_life_under_a_row_never_starts_again() {
    for half in [1.0, 0.9, 0.5, 0.1] {
        for (family, link) in CASES {
            let mut c = spec(family, link, true);
            c.decay = Decay::Halflife(half);
            for &level in levels(family) {
                let rows = stream_at(&c, level, 300, 6);
                for start in STARTS {
                    let what = format!("{family:?} {link:?} at {level}, {half}, {start:?}");
                    let (mut a, mut b) = (model(&c, start), model(&c, start));
                    b.work.no_restart = true;
                    for (i, (x, y)) in rows.iter().enumerate() {
                        assert_eq!(
                            bits(&mut a, x, *y, 1.0),
                            bits(&mut b, x, *y, 1.0),
                            "{what}, row {i}"
                        );
                    }
                    assert_eq!(a.restarts(), 0, "{what}");
                }
            }
        }
    }
}

/// Feed `rows` at the steps and weights given, a row a step.
fn feed(m: &mut Glm, rows: &Rows, steps: &[(f64, f64)]) {
    for ((x, y), &(d, w)) in rows.iter().zip(steps) {
        m.step(x, &[Some(*y)], d, w);
    }
}

/// The hysteresis is strict: a single row that the clock has not aged is
/// one row, at the same stamp or learned late, and does not end the start;
/// a third row there finds two, and does.
#[test]
fn an_unaged_row_is_still_one_row() {
    let c = poisson(H);
    let rows = stream_at(&c, 6.0, 3, 7);
    let late = c.decay.factor(3.0);
    for age in [None, Some(late)] {
        let mut m = model(&c, Start::NoRefit);
        m.step(&rows[0].0, &[Some(rows[0].1)], 0.0, 1.0);
        assert_eq!(m.starting, [true]);
        for (i, (x, y)) in rows[1..].iter().enumerate() {
            if let Some(a) = age {
                m.hold_row_age(a);
            }
            m.step(x, &[Some(*y)], 0.0, age.unwrap_or(1.0));
            assert_eq!(m.starting.is_empty(), i == 1, "{age:?}, row {}", i + 1);
        }
        assert_eq!(m.restarts(), 0, "{age:?}");
    }
}

/// Never row after row, whatever the clock does: over steps from 0 to 30
/// half-lives in any order, a restart comes at the earliest on the third
/// learned row after another, and only on a row that finds less than one
/// row held where an earlier one since the last start found more.
#[test]
fn a_restart_needs_a_history_since_the_last() {
    let mut s = 0x0900_u64;
    let mut seen = 0u64;
    for half in [0.5, 2.0, 20.0] {
        let c = poisson(half);
        let rows = stream_at(&c, 6.0, 600, 10);
        for start in STARTS {
            let mut m = model(&c, start);
            // The decayed count of the rows, and the most a row has found of
            // it since the last start, kept here beside the model.
            let (mut count, mut most, mut since) = (0.0_f64, 0.0_f64, 0u32);
            for (x, y) in &rows {
                let d = match (lcg(&mut s) * 5.0) as u32 {
                    0 => 0.0,
                    1 => 1e-6,
                    2 => 1.0,
                    3 => half * lcg(&mut s),
                    _ => 30.0 * half * lcg(&mut s).powi(4),
                };
                let before = m.restarts();
                m.step(x, &[Some(*y)], d, 1.0);
                let held = (-d / half).exp2() * count;
                if m.restarts() > before {
                    assert!(held < 1.0 && most > 1.0, "{half} {start:?}: {held}, {most}");
                    assert!(since >= 2, "{half} {start:?}: {since} rows since the last");
                    (count, most, since) = (1.0, 0.0, 0);
                    seen += 1;
                } else {
                    most = most.max(held);
                    count = held + 1.0;
                    since += 1;
                }
            }
        }
    }
    assert!(seen > 20, "{seen} restarts seen");
}

/// The flag reads the decayed count of rows, `w / m`, whatever the rows
/// weigh: under weights that rise, fall, or put a light row second, the
/// start is not started again; and a heavy row, which takes the history's
/// Kish size to near 1, does not hide it from a later gap.
#[test]
fn the_flag_counts_rows_whatever_they_weigh() {
    let c = poisson(H);
    let rows = stream_at(&c, 6.0, 600, 8);
    type Weight = fn(usize) -> f64;
    let cases: [(&str, Weight); 6] = [
        ("rising", |i| 1.3_f64.powi((i % 40) as i32)),
        ("falling", |i| 0.7_f64.powi((i % 40) as i32)),
        ("a light second row", |i| if i == 1 { 1e-6 } else { 1.0 }),
        ("a heavy second row", |i| if i == 1 { 1e6 } else { 1.0 }),
        ("a heavy first row", |i| if i == 0 { 1e6 } else { 1.0 }),
        ("small", |_| 1e-4),
    ];
    for (name, w) in cases {
        for start in STARTS {
            let steps: Vec<(f64, f64)> = (0..600).map(|i| (1.0, w(i))).collect();
            let mut m = model(&c, start);
            feed(&mut m, &rows, &steps);
            assert_eq!(m.restarts(), 0, "{name}, {start:?}");
            assert!(m.starting.is_empty(), "{name}, {start:?}");
        }
    }
    for start in [Start::NoRefit, Start::GivenUp] {
        let mut m = model(&c, start);
        feed(&mut m, &rows, &[(1.0, 1.0); 500]);
        let (x, y) = &rows[500];
        m.step(x, &[Some(*y)], 1.0, 1e4);
        let (w, q) = (m.w_target[0], m.w_target_sq.count(0, m.w_target[0]));
        assert!(w > 1e4 && q < 1.1, "Kish's size {q}");
        let (x, y) = &rows[501];
        m.step(x, &[Some(*y)], 1.0 + 30.0 * H, 1.0);
        assert_eq!(m.restarts(), 1, "{start:?}");
    }
}

/// A row of weight 0, and one with the target null, begin no start and end
/// none; a target that joins late, or starts again, is at its start alone.
#[test]
fn only_a_taught_target_is_at_its_start() {
    let mut c = poisson(20.0);
    c.n_targets = 2;
    let rows = stream_at(&c, 6.0, 60, 9);
    let mut m = model(&c, Start::NoRefit);
    let at = |i: usize| (rows[i].0.as_slice(), Some(rows[i].1));
    let (x, y) = at(0);
    m.step(x, &[y, y], 1.0, 0.0);
    m.step(x, &[None, None], 1.0, 1.0);
    assert!(m.starting.is_empty());
    let (x, y) = at(1);
    m.step(x, &[y, None], 1.0, 1.0);
    assert_eq!(m.starting, [true, false]);
    // Neither a weight of 0 nor a null reads the line or ends the start.
    let (x, y) = at(2);
    m.step(x, &[y, None], 1.0, 0.0);
    m.step(x, &[None, None], 1.0, 1.0);
    assert_eq!(m.starting, [true, false]);
    for i in 3..20 {
        let (x, y) = at(i);
        m.step(x, &[y, None], 1.0, 1.0);
    }
    assert!(m.starting.is_empty());
    let (x, y) = at(20);
    m.step(x, &[y, y], 1.0, 1.0);
    assert_eq!(m.starting, [false, true], "the second target joins");
    for i in 21..40 {
        let (x, y) = at(i);
        m.step(x, &[y, y], 1.0, 1.0);
    }
    assert!(m.starting.is_empty());
    assert_eq!(m.restarts(), 0);
    // Across a gap only the target the row carries starts again.
    let (x, y) = at(40);
    m.step(x, &[y, None], 400.0, 1.0);
    assert_eq!(
        (m.starting.as_slice(), m.restarts()),
        (&[true, false][..], 1)
    );
    let (x, y) = at(41);
    m.step(x, &[y, y], 1.0, 1.0);
    assert_eq!(
        (m.starting.as_slice(), m.restarts()),
        (&[true, true][..], 2)
    );
}

/// A history that never weighed more than one row and meets a gap is
/// carried, as the start carries every second row: one or two rows, a gap
/// of 20 or 50 half-lives, then a stream. No coefficient runs away, the
/// last rows are served, and the fit ends where the decayed
/// maximum-likelihood fit does.
#[test]
fn a_gap_within_the_start_is_carried() {
    for (family, link) in CASES {
        let c = spec(family, link, true);
        for &level in levels(family) {
            for start in STARTS {
                for (first, gap) in [(1, 20.0), (1, 50.0), (2, 1200.0)] {
                    let what =
                        format!("{family:?} {link:?} at {level}, {start:?}, {first} rows, {gap}");
                    let rows = stream_at(&c, level, 1500, 12);
                    let mut m = model(&c, start);
                    let (mut top, mut served) = (0.0_f64, 0usize);
                    for (i, (x, y)) in rows.iter().enumerate() {
                        // The second of two first rows at the same stamp.
                        let d = match i {
                            i if i == first => 1.0 + gap * H,
                            1 => 0.0,
                            _ => 1.0,
                        };
                        let p = m.step(x, &[Some(*y)], d, 1.0).pred[0];
                        top = top.max(worst(&m));
                        served += usize::from(i >= 1000 && p.is_finite());
                    }
                    assert_eq!(m.restarts(), 0, "{what}");
                    assert!(top < 50.0, "{what}: |coef| {top}");
                    assert!(
                        served >= 475 || rare(link, level),
                        "{what}: served {served} of 500"
                    );
                }
            }
        }
    }
}

/// The flag through a save: at every row of a start the loaded model goes
/// on to the bit, and the flag is written only while a target is at its
/// start. A state with none (saved before the flag) reads as past it: one
/// saved after a single identifying row starts again on the next, and only
/// there.
#[test]
fn the_flag_is_saved_and_an_older_state_reads_as_past_its_start() {
    let c = poisson(H);
    let rows = stream_at(&c, 6.0, 40, 13);
    for cut in 0..6 {
        let mut m = model(&c, Start::NoRefit);
        feed(&mut m, &rows, &vec![(1.0, 1.0); cut]);
        let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
        let has = bytes.windows(8).any(|w| w == b"starting");
        assert_eq!(has, cut == 1 || cut == 2, "saved after {cut} rows");
        let mut loaded = Glm::restore(&rmp_serde::from_slice::<State>(&bytes).unwrap()).unwrap();
        assert_eq!(rmp_serde::to_vec_named(&loaded.state()).unwrap(), bytes);
        for (x, y) in &rows[cut..] {
            assert_eq!(bits(&mut m, x, *y, 1.0), bits(&mut loaded, x, *y, 1.0));
        }
        assert_eq!(loaded.restarts(), 0);
    }
    let mut old = model(&c, Start::NoRefit);
    feed(&mut old, &rows, &[(1.0, 1.0)]);
    old.starting = Vec::new();
    for (x, y) in &rows[1..] {
        old.step(x, &[Some(*y)], 1.0, 1.0);
    }
    assert_eq!(old.restarts(), 1);
    let mut later = model(&c, Start::NoRefit);
    for (x, y) in &rows[1..] {
        later.step(x, &[Some(*y)], 1.0, 1.0);
    }
    assert_eq!(old.coefficients(), later.coefficients());
}

/// A flag no stream writes is refused: of the wrong length, or held with no
/// target at its start.
#[test]
fn a_damaged_flag_is_refused() {
    let m = model(&poisson(H), Start::NoRefit);
    for bad in [vec![true, true], vec![false]] {
        let mut s = m.state();
        if let ModelState::Glm(ref mut g) = s.model {
            g.starting = bad.clone();
        }
        assert!(Glm::restore(&s).is_err(), "{bad:?}");
    }
}
