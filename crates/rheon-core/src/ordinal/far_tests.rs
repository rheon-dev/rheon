//! `ordinal` about references near the data: a fit is the same fit
//! wherever its features lie, by a twin of the same rows near 0; a feature
//! that never changes is a column of zeros; and what a move carries.

use super::tests::rows;
use super::*;
use crate::OnlineModel;

/// Rounded to `2^-12`, so that a whole level far from 0 moves a value exactly.
fn grid(v: f64) -> f64 {
    (v * 4096.0).round() / 4096.0
}

/// `n` rows of two features on the grid and a class among three.
fn data(seed: u64, n: usize) -> Vec<(Vec<f64>, usize)> {
    rows(
        seed,
        n,
        OrdinalLink::Logit,
        &[0.9, -0.6],
        &[-0.7, 0.8],
        false,
    )
    .into_iter()
    .map(|(x, y)| (x.into_iter().map(grid).collect(), y))
    .collect()
}

fn cfg(decay: Decay) -> OrdinalCfg {
    OrdinalCfg {
        n_features: 2,
        n_classes: 3,
        decay,
        ..OrdinalCfg::default()
    }
}

const DECAYS: [Decay; 2] = [Decay::Lam(1.0), Decay::Halflife(300.0)];

/// A start's room of 60 rows, which slides.
fn sliding(decay: Decay) -> OrdinalCfg {
    OrdinalCfg {
        max_state_bytes: Some(8 * 5 * 60),
        ..cfg(decay)
    }
}

/// The two predictions, served alike and within `tol`.
fn same(a: &Step, b: &Step, tol: f64, what: &str) {
    assert_eq!(a.withheld, b.withheld, "{what}");
    for (a, b) in a.pred.iter().zip(&b.pred) {
        assert!(
            (a - b).abs() <= tol || (a.is_nan() && b.is_nan()),
            "{what}: {a} against {b}"
        );
    }
}

/// The largest gap of two models' slopes and gaps between thresholds.
fn slope_gap(a: &Ordinal, b: &Ordinal) -> f64 {
    let both = a.params[1..].iter().zip(&b.params[1..]);
    both.map(|(a, b)| (a - b).abs()).fold(0.0, f64::max)
}

/// A stream far from 0 has the predictions, the served rows and the slopes of
/// the same rows near 0, with a decay and without, its start committed on its
/// rules or sliding at its room, its sums of frozen rows moved with the rest.
/// About 0 the ridge pulled the slope to 0 from some 1e4 spreads.
#[test]
fn a_fit_is_the_same_wherever_its_features_lie() {
    for (decay, link) in [
        (DECAYS[0], OrdinalLink::Logit),
        (DECAYS[1], OrdinalLink::Logit),
        (DECAYS[1], OrdinalLink::Probit),
        (DECAYS[0], OrdinalLink::Cloglog),
    ] {
        for slides in [false, true] {
            let mut c = if slides { sliding(decay) } else { cfg(decay) };
            c.link = link;
            for (a, b) in [
                (65_536.0, 0.0),
                (0.0, -1e6),
                (1e9, 0.0),
                (1e8, -1e8),
                (100.0, 1e5),
            ] {
                let what = format!("{decay:?} {link:?} {slides} {a:e} {b:e}");
                let mut near = Ordinal::new(c.clone()).unwrap();
                let mut far = near.clone();
                near.work.hook.replay_refused = slides;
                far.work.hook.replay_refused = slides;
                let mut frozen = false;
                for (i, (x, y)) in data(21, 3000).iter().enumerate() {
                    let y = [Some(*y as f64)];
                    let p = near.step(x, &y, 1.0, 1.0);
                    let q = far.step(&[x[0] + a, x[1] + b], &y, 1.0, 1.0);
                    same(&q, &p, 1e-9, &format!("{what} row {i}"));
                    frozen |= far.start.frozen > 0;
                }
                assert_eq!(frozen, slides, "{what}");
                assert!(near.about.is_empty(), "{what}");
                assert_eq!(far.about.level(0) != 0.0, a != 0.0, "{what}");
                assert_eq!(far.about.level(1) != 0.0, b != 0.0, "{what}");
                assert_eq!(far.solve_failures, near.solve_failures, "{what}");
                assert!(slope_gap(&far, &near) < 1e-9, "{what}");
            }
        }
    }
}

/// The feature jumps by 1,000 while the start slides, so its reference moves
/// beside sums of frozen rows. Before each row a twin is moved about another
/// 0, off by 3 and -2: it takes the same step.
#[test]
fn a_move_carries_the_frozen_rows() {
    let mut m = Ordinal::new(sliding(Decay::Halflife(40.0))).unwrap();
    m.work.hook.replay_refused = true;
    let rows = data(5, 700);
    let mut moves = 0;
    for (i, (x, y)) in rows.iter().enumerate() {
        let far = if i < 150 { 0.0 } else { 1000.0 };
        let x = [x[0] + far, x[1]];
        let mut twin = m.clone();
        twin.carry(Move {
            x: vec![3.0, -2.0],
            t: 0.0,
            line: Vec::new(),
        });
        assert!(twin.about != m.about);
        let before = m.about.clone();
        let y = [Some(*y as f64)];
        let (a, b) = (m.step(&x, &y, 1.0, 1.0), twin.step(&x, &y, 1.0, 1.0));
        same(&a, &b, 1e-9, &format!("row {i}"));
        if m.start.installed {
            assert!(slope_gap(&m, &twin) < 1e-7, "row {i}");
        }
        moves += usize::from(before != m.about && m.start.frozen > 0);
    }
    assert!(moves > 0, "a reference moved beside frozen rows");
}

/// A feature that holds one value is a column of zeros, to the bit: its start
/// commits on the same row and every prediction is the same.
#[test]
fn a_constant_feature_is_a_column_of_zeros() {
    for decay in DECAYS {
        for value in [3.0, 7e5, -1e-3] {
            let mut zero = Ordinal::new(cfg(decay)).unwrap();
            let mut held = zero.clone();
            let mut commits = [0, 0];
            for (i, (x, y)) in data(7, 2500).iter().enumerate() {
                let y = [Some(*y as f64)];
                let p = zero.step(&[x[0], 0.0], &y, 1.0, 1.0);
                let q = held.step(&[x[0], value], &y, 1.0, 1.0);
                assert_eq!(format!("{p:?}"), format!("{q:?}"), "{value} row {i}");
                commits[0] += usize::from(!zero.started());
                commits[1] += usize::from(!held.started());
            }
            assert_eq!(commits[0], commits[1]);
            assert!(zero.started() && held.solve_failures == 0);
            assert_eq!(held.about.level(1), value);
            assert_eq!(held.params, zero.params);
        }
    }
}

/// Every weight the state holds times `by`: the state of so many times the
/// rows, all alike, without a decay.
fn repeat(m: &mut Ordinal, by: f64) {
    for v in m.gram.iter_mut().chain(&mut m.class_w) {
        *v *= by;
    }
    m.class_w2 *= by;
    m.w_d2 *= by;
    m.w_label *= by;
    m.w_sum *= by;
    m.work.read_ok = false;
}

/// A constant feature stops no fit however many rows an undecayed stream has
/// learned: about 0 its ridge fell under the pivot's floor beside the
/// intercept's information after 2 to 4 million rows, and every step after
/// failed.
#[test]
fn a_constant_feature_never_stops_an_undecayed_fit() {
    let mut m = Ordinal::new(cfg(Decay::Lam(1.0))).unwrap();
    let all = data(9, 6000);
    for (x, y) in &all[..4000] {
        m.step(&[x[0], 3.0], &[Some(*y as f64)], 1.0, 1.0);
    }
    assert!(m.started());
    for rows in [1e6, 1e7, 1e8, 1e9] {
        let mut m = m.clone();
        repeat(&mut m, rows / 4000.0);
        let at = m.params.clone();
        for (x, y) in &all[4000..4500] {
            let p = m.step(&[x[0], 3.0], &[Some(*y as f64)], 1.0, 1.0);
            assert_eq!(p.withheld, Reason::None, "{rows:e}");
        }
        assert_eq!(m.solve_failures, 0, "{rows:e}");
        assert_ne!(m.params, at, "{rows:e}: it goes on learning");
    }
}

/// Two features that all but repeat each other, from the first row: the rows
/// served and the predictions are those of the pair near 0.
#[test]
fn a_far_pair_starts_as_it_does_near_zero() {
    for decay in DECAYS {
        for far in [1e5, 8e5, 1e8] {
            let mut near = Ordinal::new(cfg(decay)).unwrap();
            let mut m = near.clone();
            for (i, (x, y)) in data(13, 2000).iter().enumerate() {
                let (a, b) = (x[0], x[0] + grid(0.015 * x[1]));
                let y = [Some(*y as f64)];
                let p = near.step(&[a, b], &y, 1.0, 1.0);
                let q = m.step(&[a + far, b + far], &y, 1.0, 1.0);
                same(&q, &p, 1e-8, &format!("{decay:?} {far:e} row {i}"));
            }
            assert_eq!(m.started(), near.started());
            assert_eq!(m.solve_failures, near.solve_failures);
        }
    }
}

/// A feature that stands still for 40 half-lives and varies again keeps the
/// fit of the same feature about 0, and every step is solved.
#[test]
fn a_feature_that_stands_still_and_varies_again() {
    for at in [3.0, 1000.0, 1e6] {
        let mut near = Ordinal::new(cfg(Decay::Halflife(50.0))).unwrap();
        let mut far = near.clone();
        for (i, (x, y)) in data(17, 6000).iter().enumerate() {
            let held = if (2000..4000).contains(&i) { 0.0 } else { x[1] };
            let y = [Some(*y as f64)];
            let p = near.step(&[x[0], held], &y, 1.0, 1.0);
            let q = far.step(&[x[0], held + at], &y, 1.0, 1.0);
            same(&q, &p, 1e-6, &format!("{at:e} row {i}"));
        }
        assert_eq!(far.solve_failures, 0, "{at:e}");
    }
}

/// An offset is read beside far features as beside near ones; its mean is
/// about 0 whatever the features' references.
#[test]
fn an_offset_is_read_beside_far_features() {
    let c = OrdinalCfg {
        offset: true,
        ..cfg(Decay::Halflife(300.0))
    };
    let mut near = Ordinal::new(c).unwrap();
    let mut far = near.clone();
    for (i, (x, y)) in data(23, 2500).iter().enumerate() {
        let o = 40.0 + 0.3 * x[1];
        let y = [Some(*y as f64)];
        let p = near.step(&[x[0], x[1], o], &y, 1.0, 1.0);
        let q = far.step(&[x[0] + 1e6, x[1], o], &y, 1.0, 1.0);
        same(&q, &p, 1e-9, &format!("row {i}"));
    }
    assert_eq!(far.mean[2..], near.mean[2..]);
    assert_eq!(far.about.numbers(), 2);
    assert!(near.about.is_empty());
}

/// The coefficients are of the features as given, whatever the references:
/// the scores they make at a row are the model's own.
#[test]
fn the_coefficients_are_of_the_features_as_given() {
    let mut m = Ordinal::new(cfg(Decay::Lam(1.0))).unwrap();
    for (x, y) in data(29, 1500) {
        m.step(&[x[0] + 4096.0, x[1] - 512.0], &[Some(y as f64)], 1.0, 1.0);
    }
    let x = [4097.5, -511.0];
    let got = m.predict(&x, 0.0).pred;
    let b = m.coefficients().remove(0);
    let mut row = vec![0.0; b.len()];
    assert!(m.coefficient_row_into(0, &mut row));
    assert_eq!(row, b);
    assert_eq!(b[2..], m.thresholds()[..]);
    let eta = b[0] * x[0] + b[1] * x[1];
    let up_to = |t: f64| 1.0 / (1.0 + (eta - t).exp());
    let (lo, hi) = (up_to(b[2]), up_to(b[3]));
    for (p, want) in got[1..].iter().zip([lo, hi - lo, 1.0 - hi]) {
        assert!((p - want).abs() < 1e-9);
    }
}

/// A row of weight 0, or with no label, moves no reference, wherever it lies;
/// nor does it change a later row's step.
#[test]
fn a_row_that_teaches_nothing_moves_no_reference() {
    for decay in DECAYS {
        let mut m = Ordinal::new(cfg(decay)).unwrap();
        let mut plain = m.clone();
        for (i, (x, y)) in data(31, 900).iter().enumerate() {
            let x = [x[0] + 1e6, x[1]];
            let y = [Some(*y as f64)];
            let far = [-1e9, 1e9];
            let before = m.about.clone();
            m.step(&far, &y, 0.0, 0.0);
            m.step(&far, &[None], 0.0, 1.0);
            assert_eq!(m.about, before, "row {i}");
            let (a, b) = (m.step(&x, &y, 1.0, 1.0), plain.step(&x, &y, 1.0, 1.0));
            assert_eq!(a.pred.map_nan(), b.pred.map_nan(), "row {i}");
        }
        assert_eq!(m.about, plain.about);
        assert_eq!(m.params, plain.params);
    }
}

/// `pred`'s bits, a NaN equal to itself.
trait Bits {
    fn map_nan(&self) -> Vec<u64>;
}

impl Bits for Vec<f64> {
    fn map_nan(&self) -> Vec<u64> {
        self.iter().map(|v| v.to_bits()).collect()
    }
}

/// A state saved after any row loads and goes on to the bit: before the first
/// try, beside frozen rows, after the commit, across moves.
#[test]
fn a_state_with_references_goes_on_to_the_bit() {
    for (c, refused) in [
        (cfg(Decay::Halflife(30.0)), false),
        (sliding(Decay::Halflife(30.0)), true),
    ] {
        let mut whole = Ordinal::new(c).unwrap();
        whole.work.hook.replay_refused = refused;
        let mut saved = whole.clone();
        let (mut frozen, mut moves) = (0, 0);
        for (i, (x, y)) in data(37, 500).iter().enumerate() {
            let x = [x[0] + if i < 250 { 1e4 } else { -1e5 }, x[1]];
            let y = [Some(*y as f64)];
            let before = whole.about.clone();
            let a = whole.step(&x, &y, 1.0, 1.0);
            let b = saved.step(&x, &y, 1.0, 1.0);
            assert_eq!(a.pred.map_nan(), b.pred.map_nan(), "row {i}");
            let bytes = rmp_serde::to_vec_named(&saved.state()).unwrap();
            saved = Ordinal::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
            saved.work.hook.replay_refused = refused;
            assert!(saved == whole, "row {i}");
            frozen += usize::from(whole.start.frozen > 0 && !whole.about.is_empty());
            moves += usize::from(before != whole.about);
        }
        assert_eq!(frozen > 0, refused);
        assert!(moves >= 2, "{moves}");
    }
}

/// A state saved before references were held has its sums about 0. The next
/// learned row moves them, and the fit goes on as the one that held
/// references all along.
#[test]
fn a_state_saved_about_zero_moves_at_its_next_row() {
    let all = data(41, 3000);
    let far = |x: &[f64]| [x[0] + 128.0, x[1]];
    let mut m = Ordinal::new(cfg(Decay::Halflife(200.0))).unwrap();
    for (x, y) in &all[..1000] {
        m.step(&far(x), &[Some(*y as f64)], 1.0, 1.0);
    }
    let mut old = m.clone();
    old.carry(Move {
        x: m.about.x.iter().map(|v| -v).collect(),
        t: 0.0,
        line: Vec::new(),
    });
    assert!(old.about.is_empty() && !m.about.is_empty());
    let mut state = old.state();
    state.schema_version = 77;
    let mut loaded = Ordinal::restore(&state).unwrap();
    // A row that teaches nothing leaves it as it is.
    loaded.step(&far(&all[0].0), &[None], 0.0, 1.0);
    assert!(loaded.about.is_empty());
    for (i, (x, y)) in all[1000..].iter().enumerate() {
        let y = [Some(*y as f64)];
        let a = loaded.step(&far(x), &y, 1.0, 1.0);
        let b = m.step(&far(x), &y, 1.0, 1.0);
        same(&a, &b, 1e-9, &format!("row {i}"));
        assert!(!loaded.about.is_empty());
    }
}

/// The model with its sums about 0, as one saved before references were held.
fn about_zero(m: &Ordinal) -> Ordinal {
    let mut old = m.clone();
    old.carry(Move {
        x: m.about.x.iter().map(|v| -v).collect(),
        t: 0.0,
        line: Vec::new(),
    });
    assert!(old.about.is_empty());
    old
}

/// A state saved about 0 so far out that its sums hold no digit of the far
/// slope goes on. Where its steps were being solved, that slope is held as
/// firmly as its rows' spread says, and every row is served; where they were
/// not, the slope's information is dropped and new rows place it. Either way
/// every later step is solved. A second feature some 40 spreads out keeps its
/// own sums, and one at 1e5 its own beside them.
#[test]
fn a_state_whose_sums_lost_a_slope_goes_on() {
    let all = data(41, 6000);
    for (decay, far, noise, stood) in [
        // Short of the rounding's bound, and no information matrix.
        (Decay::Lam(1.0), 1e6, -2e-12, true),
        (Decay::Lam(1.0), 1e7, -1.2e-13, true),
        (Decay::Lam(1.0), 1e9, -1e-6, false),
        (Decay::Lam(1.0), 1e9, 1e-13, true),
        (Decay::Halflife(500.0), 1e9, -1e-6, false),
        (Decay::Halflife(500.0), 1e9, 1e-13, true),
    ] {
        for second in [40.0, 1e5] {
            let what = format!("{decay:?} {far:e} {noise:e} {second:e}");
            let at = |x: &[f64]| [x[0] + far, x[1] + second];
            let mut m = Ordinal::new(cfg(decay)).unwrap();
            for (x, y) in &all[..2000] {
                m.step(&at(x), &[Some(*y as f64)], 1.0, 1.0);
            }
            // The noise of sums about 0, on either side.
            let mut old = about_zero(&m);
            lose(&mut old, noise);
            old.solve_failures = 0;
            let mut loaded = Ordinal::restore(&old.state()).unwrap();
            assert_eq!(loaded.solvable(), stood, "{what}");
            let mut served = 0;
            for (i, (x, y)) in all[2000..].iter().enumerate() {
                let y = [Some(*y as f64)];
                let a = loaded.step(&at(x), &y, 1.0, 1.0);
                let b = m.step(&at(x), &y, 1.0, 1.0);
                served += usize::from(a.withheld == Reason::None);
                if i == 0 {
                    let share = info(&loaded, 0) / info(&m, 0);
                    if stood {
                        assert!((0.5..2.0).contains(&share), "{what}: {share}");
                    } else {
                        assert_eq!(share, 0.0, "{what}: the far slope's");
                    }
                    let share = info(&loaded, 1) / info(&m, 1);
                    assert!((share - 1.0).abs() < 0.01, "{what}: {share}");
                }
                if i > 3500 {
                    // The class may differ where two are even.
                    for (a, b) in a.pred[1..].iter().zip(&b.pred[1..]) {
                        assert!((a - b).abs() < 0.1, "{what} row {i}: {a} {b}");
                    }
                }
            }
            let failed = loaded.solve_failures;
            assert!(failed <= u64::from(!stood), "{what}: {failed}");
            assert!(served > if stood { 3999 } else { 3800 }, "{what}: {served}");
        }
    }
}

/// A state of a million rows about 0 and 1e5 spreads out holds its slope to
/// some five digits: it is carried, and goes on as the model that held
/// references all along.
#[test]
fn a_long_history_keeps_its_slope() {
    let all = data(47, 2600);
    for decay in DECAYS {
        let far = |x: &[f64]| [x[0] + 1e5, x[1]];
        let mut m = Ordinal::new(cfg(decay)).unwrap();
        for (x, y) in &all[..2000] {
            m.step(&far(x), &[Some(*y as f64)], 1.0, 1.0);
        }
        let held: f64 = m.class_w.iter().sum();
        let by = 1e6 * m.class_w2 / (held * held);
        repeat(&mut m, by);
        let mut loaded = Ordinal::restore(&about_zero(&m).state()).unwrap();
        for (i, (x, y)) in all[2000..].iter().enumerate() {
            let y = [Some(*y as f64)];
            let a = loaded.step(&far(x), &y, 1.0, 1.0);
            let b = m.step(&far(x), &y, 1.0, 1.0);
            same(&a, &b, 1e-6, &format!("{decay:?} row {i}"));
            if i == 0 {
                let share = info(&loaded, 0) / info(&m, 0);
                assert!((share - 1.0).abs() < 1e-3, "{decay:?}: {share}");
            }
        }
    }
}

/// Where no matrix had a factor before the move, and where none has one
/// whichever far feature is stated again, the sums stay as they were carried.
#[test]
fn a_factor_the_move_did_not_take_costs_no_sums() {
    let mut m = Ordinal::new(cfg(Decay::Lam(1.0))).unwrap();
    for (x, y) in &data(53, 2000) {
        m.step(&[x[0] + 1e3, x[1] - 200.0], &[Some(*y as f64)], 1.0, 1.0);
    }
    let mut stood = about_zero(&m);
    assert!(stood.solvable());
    let mut never = stood.clone();
    never.gram[0] = -1.0;
    assert!(!never.solvable());
    stood.work.hook.no_factor_moved = true;
    for (what, mut old) in [("none after", stood), ("none before", never)] {
        let mut carried = old.clone();
        carried.carry(Move::of_levels(&old.mean[..2], &old.spread));
        old.move_levels();
        assert!(!old.about.is_empty() && !old.solvable(), "{what}");
        assert_eq!(old.gram, carried.gram, "{what}");
    }
}

/// The state's information on feature `i`'s slope, the first threshold taken
/// out.
fn info(m: &Ordinal, i: usize) -> f64 {
    let first = m.gram[fit::at(2 + i, 0)];
    m.gram[fit::at(2 + i, 2 + i)] - first * first / m.gram[0]
}

/// The far slope's sum about 0 off by `noise` of itself.
fn lose(m: &mut Ordinal, noise: f64) {
    m.gram[fit::at(2, 2)] *= 1.0 + noise;
}

/// A fit that starts again after its history has faded starts with no
/// reference, and takes the new rows' own.
#[test]
fn a_restart_drops_the_references() {
    let mut m = Ordinal::new(cfg(Decay::Halflife(20.0))).unwrap();
    let all = data(43, 600);
    for (x, y) in &all[..300] {
        m.step(&[x[0] + 1e6, x[1]], &[Some(*y as f64)], 1.0, 1.0);
    }
    assert!(!m.about.is_empty());
    let mut fresh = Ordinal::new(cfg(Decay::Halflife(20.0))).unwrap();
    let mut gap = 4000.0;
    for (i, (x, y)) in all[300..].iter().enumerate() {
        let y = [Some(*y as f64)];
        let a = m.step(x, &y, gap, 1.0);
        let b = fresh.step(x, &y, 1.0, 1.0);
        gap = 1.0;
        // The gap's decay rounds the buffer's weights apart.
        if i > 0 {
            same(&a, &b, 1e-12, &format!("row {i}"));
        }
    }
    assert!(m.about.is_empty());
}

/// The references follow the features' scale and no weight's: a stream whose
/// far feature and weights are both scaled has the scaled references and the
/// same predictions.
#[test]
fn the_references_scale_with_the_features() {
    let two = |e: i32| 2f64.powi(e);
    for (fx, fw) in [(two(-60), 1.0), (two(60), two(40)), (1.0, two(-40))] {
        let mut m = Ordinal::new(cfg(Decay::Halflife(200.0))).unwrap();
        let mut scaled = m.clone();
        for (i, (x, y)) in data(47, 1200).iter().enumerate() {
            let x = [x[0] + 5000.0, x[1]];
            let y = [Some(*y as f64)];
            let p = m.step(&x, &y, 1.0, 1.0);
            let q = scaled.step(&[x[0] * fx, x[1] * fx], &y, 1.0, fw);
            same(&q, &p, 1e-9, &format!("{fx:e} {fw:e} row {i}"));
            assert_eq!(m.about.is_empty(), scaled.about.is_empty(), "row {i}");
        }
        assert_eq!(scaled.about.level(0), m.about.level(0) * fx);
    }
}

/// What no stream writes is refused: a reference of
/// another number of features, not finite, or with a target's parts.
#[test]
fn unsound_references_are_refused() {
    let mut m = Ordinal::new(cfg(Decay::Lam(1.0))).unwrap();
    for (x, y) in data(3, 300) {
        m.step(&[x[0] + 1e4, x[1]], &[Some(y as f64)], 1.0, 1.0);
    }
    assert!(Ordinal::restore(&m.state()).is_ok());
    let damage: [fn(&mut Ordinal); 5] = [
        |m| m.about.x.push(1.0),
        |m| m.about.x[0] = f64::NAN,
        |m| m.about.t = 1.0,
        |m| m.about.line = vec![1.0, 1.0],
        |m| m.about.x = vec![1.0],
    ];
    for (i, d) in damage.iter().enumerate() {
        let mut bad = m.clone();
        d(&mut bad);
        assert!(Ordinal::restore(&bad.state()).is_err(), "{i}");
        assert!(bad != m, "{i}");
    }
}

/// References add their eight bytes a feature to what a group holds beyond a
/// fresh one, and none where none is held.
#[test]
fn the_references_are_counted() {
    let bytes = |far: f64| {
        let mut m = Ordinal::new(cfg(Decay::Lam(1.0))).unwrap();
        for (x, y) in data(3, 2000) {
            m.step(&[x[0] + far, x[1]], &[Some(y as f64)], 1.0, 1.0);
        }
        assert!(m.started());
        m.grown_bytes().unwrap()
    };
    assert_eq!(bytes(1e4), bytes(0.0) + 16);
}

/// A level so far out that the information about it would pass the largest
/// double moves nothing, and leaves the state as it was.
#[test]
fn a_move_past_the_doubles_is_not_made() {
    let mut m = Ordinal::new(cfg(Decay::Lam(1.0))).unwrap();
    for (x, y) in data(3, 300) {
        m.step(&x, &[Some(y as f64)], 1.0, 1.0);
    }
    let was = m.clone();
    m.carry(Move {
        x: vec![1e200, 0.0],
        t: 0.0,
        line: Vec::new(),
    });
    assert!(m == was);
}
