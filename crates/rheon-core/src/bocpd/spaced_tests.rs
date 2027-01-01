//! The runs kept by their place ([`super::spaced`]).

use super::spaced::keep_spaced;
use super::tests::{Normals, cfg, from_the_data, step_bits};
use super::*;
use crate::{ModelState, OnlineModel};

/// `c` with `max_break_date_error` at `tol`.
pub(super) fn with_tol(mut c: BocpdCfg, tol: f64) -> BocpdCfg {
    c.extras.get_or_insert_default().max_break_date_error = Some(tol);
    c
}

/// The defaults a spec gives, at `d` features and a tolerance.
fn defaults(d: usize, emission: BocpdEmission, tol: f64) -> BocpdCfg {
    let mut c = with_tol(from_the_data(d, emission), tol);
    c.extras.as_mut().unwrap().prior_level = BocpdPriorLevel::Birth;
    c.max_run = 10_000;
    c.prior_kappa = 0.01;
    c
}

fn runs_at(lens: &[f64]) -> Vec<Run> {
    lens.iter()
        .map(|&len| Run {
            len,
            n: len,
            ..Run::new(1, false)
        })
        .collect()
}

/// A level shift of `size` in every feature every `every` rows.
fn breaking(rng: &mut Normals, t: usize, every: usize, size: f64, d: usize) -> Vec<f64> {
    let up = (t / every) % 2 == 1;
    (0..d)
        .map(|_| rng.normal() + if up { size } else { 0.0 })
        .collect()
}

/// The ages of every row the oldest run or a later one may have begun on,
/// each within `tol` of its age of a younger run kept or its own.
fn assert_covered(m: &Bocpd, tol: f64, at: &str) {
    for w in m.runs.windows(2) {
        let (y, o) = (w[0].len, w[1].len);
        assert!(o > y, "{at}: lengths {y} then {o}");
        if o - y > 1.0 {
            // The worst of the ages between, `o - 1`.
            assert!(
                o - 1.0 - y < tol * (o - 1.0),
                "{at}: no run between {y} and {o} at a tolerance of {tol}"
            );
        }
    }
}

/// The rule's promise at any tolerance, whole `1/t` or not, on rows that
/// break and rows that do not: every row a break may have come on has a run
/// begun on it or later by less than `t` of its age. At 0 that is every run.
#[test]
fn every_row_a_break_may_have_come_on_has_a_run_begun_near_it() {
    for (d, emission) in [
        (1, BocpdEmission::Diag),
        (8, BocpdEmission::Diag),
        (3, BocpdEmission::Gaussian),
        (4, BocpdEmission::Robust),
    ] {
        for tol in [0.0, 0.013, 0.3, 0.5, 1.0 / 3.0, 0.77, 0.999] {
            let mut m = Bocpd::new(defaults(d, emission, tol)).unwrap();
            let mut rng = Normals::new(7);
            let (mut learned, mut light) = (0usize, 0);
            for t in 0..600 {
                let warming = m.warming();
                let x = breaking(&mut rng, t, 170, 2.0, d);
                m.step(&x, &[], 1.0, 1.0);
                if warming {
                    learned = m.runs.last().unwrap().len as usize;
                    continue;
                }
                learned += 1;
                assert_eq!(m.runs[0].len, 0.0);
                assert_eq!(
                    m.runs.last().unwrap().len as usize,
                    learned,
                    "the oldest run stays"
                );
                assert_covered(&m, tol, &format!("{emission:?} d {d} tol {tol} row {t}"));
                light += usize::from(m.runs.iter().any(|r| r.was_light));
                if tol == 0.0 {
                    assert_eq!(m.runs.len(), learned + 1);
                }
            }
            assert!(light > 50, "{emission:?} d {d} tol {tol}: no light run");
            assert_eq!(m.solve_failures, 0);
        }
    }
}

/// Either side of the gap: a light run of 10 rows at 0.5 goes where its
/// neighbours are 5 rows apart and stays where they are 6, and where it goes
/// its mass is the next younger run's.
#[test]
fn a_light_run_goes_where_the_gap_it_leaves_is_its_share_of_its_age() {
    let joint = [-3.0, 0.0, -40.0, -1.0];
    for (older, stays) in [(13.0, false), (14.0, true)] {
        let mut runs = runs_at(&[0.0, 8.0, 10.0, older]);
        let mut j = joint;
        let mut keep = [true, true, false, true];
        assert!(!keep_spaced(0.5, &mut runs, &mut j, &mut keep));
        assert_eq!(keep, [true, true, stays, true]);
        assert_eq!(runs[2].was_light, stays);
        if stays {
            assert_eq!(j, joint);
        } else {
            assert_eq!(j[1], log_sum_exp(&[0.0, -40.0]));
            assert_eq!((j[0], j[3]), (joint[0], joint[3]));
        }
    }
    // A real tolerance: 10 rows at 0.35 cover a gap of 3 and not of 4.
    for (older, stays) in [(12.0, false), (13.0, true)] {
        let mut runs = runs_at(&[0.0, 9.0, 10.0, older]);
        let mut keep = [true, true, false, true];
        keep_spaced(0.35, &mut runs, &mut joint.clone(), &mut keep);
        assert_eq!(keep[2], stays);
    }
}

/// The run beside the empty one stays however light, as do the oldest of any
/// mass and the likeliest; a run of no mass goes, and covers nothing.
#[test]
fn what_stays_whatever_the_gap() {
    let none = f64::NEG_INFINITY;
    let mut runs = runs_at(&[0.0, 1.0, 2.0, 3.0, 50.0, 51.0, 52.0]);
    let mut joint = [0.0, -90.0, none, -95.0, -80.0, -99.0, none];
    let mut keep = [true, false, false, false, false, false, false];
    keep_spaced(0.999, &mut runs, &mut joint, &mut keep);
    // 3 is not covered: its older neighbour is 50. 50 is covered by 3 and 51
    // (48 of 49.95); 51 is the oldest of any mass.
    assert_eq!(keep, [true, true, false, true, false, true, false]);
    assert_eq!(joint[3], log_sum_exp(&[-95.0, -80.0]));

    // Every run light, as under a `prune_below` above every share: the
    // likeliest stays though its neighbours cover it, and is not one that
    // `prune_below` dropped.
    let mut runs = runs_at(&[0.0, 98.0, 99.0, 100.0]);
    let mut joint = [-2.0, -1.0, -0.5, -1.0];
    let mut keep = [false; 4];
    assert!(!keep_spaced(0.5, &mut runs, &mut joint, &mut keep));
    assert_eq!(keep, [false, true, true, true]);
    assert!(!runs[2].was_light && runs[1].was_light);
}

/// The neighbour that covers a light run has mass: one of none, which goes,
/// stands for no row. 10 is between 8 and 20, 12 apart, whatever 11 is.
#[test]
fn a_run_of_no_mass_covers_no_other() {
    let mut runs = runs_at(&[0.0, 8.0, 10.0, 11.0, 20.0]);
    let mut joint = [-3.0, 0.0, -40.0, f64::NEG_INFINITY, -1.0];
    let want = joint;
    let mut keep = [true, true, false, false, true];
    keep_spaced(0.5, &mut runs, &mut joint, &mut keep);
    assert_eq!(keep, [true, true, true, false, true]);
    assert!(runs[2].was_light);
    assert_eq!(joint, want);
}

/// Of runs of equal mass the youngest is the likeliest, as `run_mode` reads
/// them: it stays as that and not for its place, and the next goes where it
/// is covered.
#[test]
fn the_first_of_equal_runs_is_the_likeliest() {
    let mut runs = runs_at(&[0.0, 98.0, 99.0, 100.0]);
    let mut keep = [false; 4];
    let mut joint = [-9.0, -1.0, -1.0, -1.0];
    keep_spaced(0.5, &mut runs, &mut joint, &mut keep);
    assert_eq!(keep, [false, true, false, true]);
    assert!(!runs[1].was_light && runs[3].was_light);
    assert_eq!(joint[1], log_sum_exp(&[-1.0, -1.0]));
}

/// The likeliest run is counted once each time it is one the rule kept.
#[test]
fn a_light_run_that_leads_is_counted_once() {
    let mut runs = runs_at(&[0.0, 5.0, 40.0]);
    let mut keep = [true, false, true];
    assert!(!keep_spaced(
        0.5,
        &mut runs,
        &mut [-3.0, -30.0, 0.0],
        &mut keep
    ));
    assert!(runs[1].was_light);
    // Back above `prune_below` and not yet the likeliest: still marked.
    let mut keep = [true; 3];
    assert!(!keep_spaced(
        0.5,
        &mut runs,
        &mut [-3.0, -3.0, 0.0],
        &mut keep
    ));
    assert!(runs[1].was_light);
    for want in [true, false] {
        let mut keep = [true; 3];
        let back = keep_spaced(0.5, &mut runs, &mut [-3.0, 0.0, -3.0], &mut keep);
        assert_eq!(back, want);
        assert!(!runs[1].was_light);
    }
}

/// The mass a dropped run held is kept: the joint sums to the same total, to
/// the rounding of its sums, on every row.
#[test]
fn the_mass_of_a_dropped_run_is_its_neighbours() {
    let mut m = Bocpd::new(defaults(8, BocpdEmission::Diag, 0.5)).unwrap();
    let mut whole = Bocpd::new(defaults(8, BocpdEmission::Diag, 0.0)).unwrap();
    let mut rng = Normals::new(3);
    for t in 0..400 {
        let x = breaking(&mut rng, t, 200, 1.0, 8);
        m.step(&x, &[], 1.0, 1.0);
        whole.step(&x, &[], 1.0, 1.0);
        if t < 200 {
            // Before a break the two differ by what the runs dropped would
            // have read of later rows, each under 1e-6 of the mass.
            let (a, b) = (log_sum_exp(&m.logjoint), log_sum_exp(&whole.logjoint));
            assert!((a - b).abs() < 1e-5 * (t + 1) as f64, "row {t}: {a} {b}");
        }
    }
    assert!(m.runs.len() * 8 < whole.runs.len());
}

/// What the rule is for: at 8 and 20 features `prune_below` alone misses a
/// break that halves every spread, whose own run it has dropped, and the rule
/// dates it within the tolerance.
#[test]
fn a_break_in_many_features_is_found_and_dated() {
    for (d, emission) in [
        (8, BocpdEmission::Diag),
        (20, BocpdEmission::Diag),
        (8, BocpdEmission::Gaussian),
    ] {
        let mut missed = 0;
        for seed in 0..6 {
            let mut lost = false;
            for tol in [f64::INFINITY, 0.5, 0.1, 0.0] {
                let mut m = Bocpd::new(defaults(d, emission, tol)).unwrap();
                let mut rng = Normals::new(100 + seed);
                let mut mode = 0.0;
                for t in 0..500 {
                    let sd = if t < 300 { 1.0 } else { 0.5 };
                    let x: Vec<f64> = (0..d).map(|_| sd * rng.normal()).collect();
                    mode = m.step(&x, &[], 1.0, 1.0).pred[1];
                }
                // The last row's `run_mode` counts the rows before it.
                let began = 499.0 - mode;
                if tol == f64::INFINITY {
                    lost = began < 290.0;
                    missed += usize::from(lost);
                    assert_eq!((m.n_recovered, m.n_recovered()), (0, None));
                    assert_eq!((m.n_capped, m.n_capped()), (0, None));
                } else {
                    let late = began - 300.0;
                    assert!(
                        (-3.0..=tol * 199.0 + 3.0).contains(&late),
                        "{emission:?} d {d} seed {seed} tol {tol}: dated to {began}"
                    );
                    // A run `prune_below` alone dropped is one it kept.
                    assert!(m.n_recovered >= u64::from(lost));
                    assert_eq!(m.n_recovered(), Some(m.n_recovered));
                    // At 0.5 and 0.1 the default cap is above the runs asked
                    // for. At 0 they are all 500, and only 8 features under
                    // the diagonal fit.
                    let short = tol == 0.0 && m.max_runs() < 500;
                    assert_eq!(
                        short,
                        tol == 0.0 && (d, emission) != (8, BocpdEmission::Diag)
                    );
                    assert_eq!(m.n_capped() > Some(0), short, "{d} {tol}");
                }
            }
        }
        assert!(missed >= 5, "{emission:?} d {d}: {missed} of 6 missed");
    }
}

/// Without a `prune_below` no run is dropped for its mass, those of none
/// included, which a step of 0 on a clock hazard leaves: a tolerance then
/// has nothing to spare and changes nothing.
#[test]
fn without_a_prune_below_a_tolerance_drops_nothing() {
    let run = |tol: f64| {
        let mut m = Bocpd::new(BocpdCfg {
            hazard: 50.0,
            hazard_on_clock: true,
            prune_below: 0.0,
            ..with_tol(cfg(1), tol)
        })
        .unwrap();
        let mut rng = Normals::new(5);
        for t in 0..40 {
            m.step(&[rng.normal()], &[], f64::from(t % 3), 1.0);
        }
        m
    };
    let (held, off) = (run(0.5), run(f64::INFINITY));
    assert!(off.logjoint[1..].contains(&f64::NEG_INFINITY));
    assert_eq!(held.runs.len(), 41);
    assert_eq!(held.logjoint, off.logjoint);
    assert_eq!(held.runs, off.runs);
}

/// `inf` and no tolerance are one rule, in every output and in the state but
/// for the setting.
#[test]
fn off_is_prune_below_alone() {
    let mut off = Bocpd::new(defaults(6, BocpdEmission::Diag, f64::INFINITY)).unwrap();
    let mut c = defaults(6, BocpdEmission::Diag, 0.5);
    c.extras.as_mut().unwrap().max_break_date_error = None;
    let mut none = Bocpd::new(c).unwrap();
    let mut rng = Normals::new(5);
    for t in 0..500 {
        let x = breaking(&mut rng, t, 120, 1.0, 6);
        let w = [1.0, 0.0, 2.5][t % 3];
        assert_eq!(
            step_bits(&off.step(&x, &[], 1.0, w)),
            step_bits(&none.step(&x, &[], 1.0, w))
        );
    }
    assert_eq!((&off.runs, &off.logjoint), (&none.runs, &none.logjoint));
    assert!(off.runs.iter().all(|r| !r.was_light));
}

/// The byte cap under a tolerance: never the empty run nor the likeliest
/// other; the lightest covered run first, its mass to the next younger; and
/// where nothing is covered the run that leaves the shortest gap for its age.
#[test]
fn the_cap_drops_covered_runs_first() {
    let model = |lens: &[f64], joint: &[f64]| {
        let mut m = Bocpd::new(with_tol(cfg(1), 0.5)).unwrap();
        m.runs = runs_at(lens);
        m.logjoint = joint.to_vec();
        m
    };
    let lens = |m: &Bocpd| m.runs.iter().map(|r| r.len).collect::<Vec<_>>();

    // 9 and 10 are covered (8 to 10, 9 to 20 is not): of them alone 9.
    let at = [0.0, 8.0, 9.0, 10.0, 20.0];
    let mut m = model(&at, &[-1.0, -9.0, -3.0, -4.0, 0.0]);
    m.cap_spaced(4, 0.5);
    assert_eq!(lens(&m), [0.0, 8.0, 10.0, 20.0]);
    assert_eq!(m.n_capped(), Some(0));
    assert_eq!(m.logjoint[1], log_sum_exp(&[-9.0, -3.0]));
    // None covered now: 8 would leave 10 of 8, 10 leaves 12 of 10, 20 (the
    // oldest, whose own rows alone would go) is the likeliest.
    m.cap_spaced(3, 0.5);
    assert_eq!(lens(&m), [0.0, 8.0, 20.0]);
    assert_eq!(m.n_capped(), Some(1));
    // The next younger is the empty run: the mass goes, as it does without
    // a tolerance, and is no change.
    m.cap_spaced(2, 0.5);
    assert_eq!(lens(&m), [0.0, 20.0]);
    assert_eq!(m.logjoint, [-1.0, 0.0]);
    // Never fewer than the two.
    m.cap_spaced(0, 0.5);
    assert_eq!(lens(&m), [0.0, 20.0]);
    assert_eq!(m.n_capped(), Some(2));
    // Two in one row are one row.
    let mut m = model(&[0.0, 8.0, 10.0, 20.0], &[-1.0, -9.0, -4.0, 0.0]);
    m.cap_spaced(2, 0.5);
    assert_eq!((lens(&m), m.n_capped()), (vec![0.0, 20.0], Some(1)));

    // The lightest covered, the older among equals, a run of no mass before
    // either, and the oldest like any other where it is not the likeliest.
    let at = [0.0, 50.0, 51.0, 52.0, 53.0, 54.0];
    let joint = [-1.0, 0.0, -5.0, -7.0, -7.0, -6.0];
    for (n, left) in [
        (5, vec![0.0, 50.0, 51.0, 52.0, 54.0]),
        (4, vec![0.0, 50.0, 51.0, 54.0]),
        (3, vec![0.0, 50.0, 51.0]),
    ] {
        let mut m = model(&at, &joint);
        m.cap_spaced(n, 0.5);
        assert_eq!(lens(&m), left);
        let gone = log_sum_exp(&joint[1..]) - log_sum_exp(&m.logjoint[1..]);
        assert!(gone.abs() < 1e-15, "{gone}");
    }
    let mut m = model(
        &[0.0, 1.0, 2.0, 30.0],
        &[-1.0, -2.0, f64::NEG_INFINITY, 0.0],
    );
    m.cap_spaced(3, 0.5);
    assert_eq!(lens(&m), [0.0, 1.0, 30.0]);
}

/// The oldest run goes by the cap as any other does, and the row it began on
/// is then one without a run of its own: 10 rows back with the next run 4
/// later is within less than half of its age, and with it 5 later is not, so
/// that row is counted.
#[test]
fn the_cap_counts_the_row_the_oldest_run_began_on() {
    for (next, past) in [(6.0, 0), (5.0, 1)] {
        let mut m = Bocpd::new(with_tol(cfg(1), 0.5)).unwrap();
        m.runs = runs_at(&[0.0, next, 10.0]);
        m.logjoint = vec![-1.0, 0.0, -3.0];
        m.cap_spaced(2, 0.5);
        assert_eq!(m.runs[1].len, next);
        assert_eq!((m.runs.len(), m.n_capped()), (2, Some(past)));
        assert_eq!(m.logjoint[1], log_sum_exp(&[0.0, -3.0]));
    }
}

/// Where no run is covered the one that goes leaves the shortest gap for its
/// age, wherever it stands: the younger of the two first runs, 10, leaves 0.7
/// of its age against 3.1 of 16's and 0.75 of the oldest's, and then the
/// oldest, 60, leaves 0.52 against 1.05 and 1.33.
#[test]
fn the_cap_takes_the_shortest_gap_wherever_it_is() {
    for (lens, left) in [
        ([0.0, 9.0, 10.0, 16.0, 60.0], [0.0, 9.0, 16.0, 60.0]),
        ([0.0, 9.0, 20.0, 30.0, 60.0], [0.0, 9.0, 20.0, 30.0]),
    ] {
        let mut m = Bocpd::new(with_tol(cfg(1), 0.1)).unwrap();
        m.runs = runs_at(&lens);
        m.logjoint = vec![-1.0, 0.0, -3.0, -3.0, -3.0];
        // By hand, each run but the likeliest: the gap over the age.
        let share = |i: usize| {
            let older = lens.get(i + 1).copied().unwrap_or(lens[i] + 1.0);
            (older - lens[i - 1]) / lens[i]
        };
        let goes = (2..5).find(|&i| !left.contains(&lens[i])).unwrap();
        assert!((2..5).all(|i| i == goes || share(i) > share(goes)));
        m.cap_spaced(4, 0.1);
        let got: Vec<f64> = m.runs.iter().map(|r| r.len).collect();
        assert_eq!((got.as_slice(), m.n_capped()), (&left[..], Some(1)));
    }
}

/// At a byte cap the state holds to it, and the date still found is as near
/// as the runs allow: 12 runs keep a run within half of each age to
/// thousands of rows.
#[test]
fn a_capped_model_still_finds_the_break() {
    let d = 8;
    let cap_runs = 12;
    for seed in 0..4 {
        let mut c = defaults(d, BocpdEmission::Diag, 0.5);
        let per = 8 * (3 + 4 * d as u64);
        c.extras.as_mut().unwrap().max_state_bytes = Some(per * cap_runs);
        let mut m = Bocpd::new(c).unwrap();
        let mut rng = Normals::new(11 + seed);
        let mut mode = 0.0;
        let mut at_cap = 0;
        for t in 0..900 {
            let x = breaking(&mut rng, t, 600, 1.0, d);
            mode = m.step(&x, &[], 1.0, 1.0).pred[1];
            assert!(m.runs.len() as u64 <= cap_runs);
            at_cap += usize::from(m.runs.len() as u64 == cap_runs);
        }
        let began = 899.0 - mode;
        assert!((595.0..=760.0).contains(&began), "{seed}: {began}");
        assert!(at_cap > 300, "{at_cap} rows at the cap");
        // The tolerance needs more than 12 runs from some age on: until then
        // no row is counted, and after it most are.
        let n = m.n_capped().unwrap();
        assert!((100..at_cap as u64).contains(&n), "{n} of {at_cap}");
    }
}

/// A state saved part way goes on to the bit, and holds the marks and the
/// count; a row of no weight moves none of it.
#[test]
fn a_saved_model_goes_on_to_the_bit() {
    for emission in [
        BocpdEmission::Diag,
        BocpdEmission::Gaussian,
        BocpdEmission::Robust,
    ] {
        let mut m = Bocpd::new(defaults(8, emission, 0.5)).unwrap();
        let mut rng = Normals::new(21);
        let mut marked = 0;
        for t in 0..420 {
            let x = breaking(&mut rng, t, 130, 1.0, 8);
            if t % 50 == 49 {
                let before = (m.runs.clone(), m.logjoint.clone(), m.n_recovered);
                m.step(&[1e6; 8], &[], 1.0, 0.0);
                assert_eq!(before, (m.runs.clone(), m.logjoint.clone(), m.n_recovered));
                let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
                let state: crate::State = rmp_serde::from_slice(&bytes).unwrap();
                let ModelState::Bocpd(b) = &state.model else {
                    unreachable!()
                };
                marked += b.runs.iter().filter(|r| r.was_light).count();
                let back = Bocpd::restore(&state).unwrap();
                assert_eq!(back.n_recovered, m.n_recovered);
                assert_eq!(back, m);
                m = back;
            }
            let w = [1.0, 0.3, 4.0, 1.0][t % 4];
            let mut twin = m.clone();
            assert_eq!(
                step_bits(&twin.step(&x, &[], 1.0, w)),
                step_bits(&m.step(&x, &[], 1.0, w))
            );
        }
        assert!(marked > 5, "{emission:?}: {marked} marks saved");
        assert!(m.n_recovered >= 1, "{emission:?}");
    }
}

/// Light runs stay through values at the input bound: no row is refused, and
/// the break after one is found.
#[test]
fn a_light_run_refuses_no_row() {
    for emission in [BocpdEmission::Diag, BocpdEmission::Gaussian] {
        let mut m = Bocpd::new(defaults(6, emission, 0.5)).unwrap();
        let mut rng = Normals::new(31);
        for t in 0..500 {
            let mut x = breaking(&mut rng, t, 200, 1.5, 6);
            if t == 90 {
                x[2] = 1e12;
            }
            m.step(&x, &[], 1.0, 1.0);
        }
        assert_eq!(m.solve_failures, 0, "{emission:?}");
    }
}

/// The settings refused and the ones on either side of them that are not.
#[test]
fn the_tolerance_is_a_share_below_one_or_inf() {
    for bad in [-1e-300, -1.0, 1.0, 2.0, f64::NAN, f64::NEG_INFINITY] {
        let e = Bocpd::new(with_tol(cfg(2), bad)).unwrap_err();
        assert!(
            e.contains(&format!(
                "bocpd: max_break_date_error is a share of a break's age, at least 0 and below \
                 1, or inf for no limit, but it is {bad}"
            )),
            "{e}"
        );
    }
    for good in [0.0, 1e-300, 1.0 - f64::EPSILON / 2.0, f64::INFINITY] {
        let c = with_tol(cfg(2), good);
        assert_eq!(c.max_break_date_error(), (good < 1.0).then_some(good));
        Bocpd::new(c).unwrap();
    }
}
