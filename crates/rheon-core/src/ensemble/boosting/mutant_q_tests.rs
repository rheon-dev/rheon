//! Online boosting read through a member that records it: presets and
//! refusals, the vote weights, BOLE's order, the sequential `Poisson(lambda)`
//! recursion (Oza and Russell 2001), the drift replacement, the cap and the
//! soundness of a restored state.

use super::*;
use crate::ensemble::probe::Probe;

type Boost = OnlineBoostingClassifier<Probe>;

fn cfg() -> OnlineBoostingClassifierCfg {
    OnlineBoostingClassifierCfg {
        n_classes: 3,
        n_models: 4,
        seed: 11,
        group_id: 3,
        slot_id: 2,
        ..Default::default()
    }
}

fn boost(c: OnlineBoostingClassifierCfg, p: Probe) -> Boost {
    OnlineBoostingClassifier::new(c, p).unwrap()
}

/// A member whose read is class `c` of three, surely.
fn says(c: usize) -> Probe {
    let mut probs = [0.0; 3];
    probs[c] = 1.0;
    Probe::classifier(3, &probs)
}

fn set_read(p: &mut Probe, probs: &[f64]) {
    p.pred = std::iter::once(0.0).chain(probs.iter().copied()).collect();
}

fn halflife() -> Decay {
    Decay::Halflife(10.0)
}

/// The presets name their method, and BOLE watches no errors.
#[test]
fn a_preset_is_the_defaults_with_its_method() {
    let c = OnlineBoostingClassifierCfg::adwin(5);
    assert_eq!(
        (c.n_classes, c.method, c.adwin_delta),
        (5, BoostingMethod::Adwin, Some(0.002))
    );
    let c = OnlineBoostingClassifierCfg::bole(5);
    assert_eq!(
        (c.n_classes, c.method, c.adwin_delta),
        (5, BoostingMethod::Bole, None)
    );
    let want = OnlineBoostingClassifierCfg {
        n_classes: 5,
        method: BoostingMethod::Bole,
        adwin_delta: None,
        ..Default::default()
    };
    assert_eq!(c, want);
}

/// Oza's boosting watches no errors, ADWIN's does, and BOLE's where a
/// confidence is given; a detector's bytes are counted where there is one.
#[test]
fn detectors_are_kept_where_the_method_watches_errors() {
    for (method, delta, watches) in [
        (BoostingMethod::Oza, Some(0.002), false),
        (BoostingMethod::Adwin, Some(0.002), true),
        (BoostingMethod::Bole, Some(0.002), true),
        (BoostingMethod::Bole, None, false),
    ] {
        let c = OnlineBoostingClassifierCfg {
            method,
            adwin_delta: delta,
            ..cfg()
        };
        assert_eq!(c.uses_adwin(), watches, "{method:?} {delta:?}");
        let bytes = if watches {
            Adwin::state_bytes_with(c.adwin_max_width, c.adwin_max_buckets, false)
        } else {
            0
        };
        assert_eq!(c.member_adwin_bytes(), bytes, "{method:?} {delta:?}");
    }
}

/// Each setting is refused outside its range and taken at its ends, the
/// error bound's end being `1 - 1 / K`.
#[test]
fn a_boosting_setting_outside_its_range_is_refused() {
    let with = |change: &dyn Fn(&mut OnlineBoostingClassifierCfg)| {
        let mut c = cfg();
        change(&mut c);
        c.validate()
    };
    assert_eq!(with(&|_| {}), Ok(()));
    assert!(
        with(&|c| c.n_classes = 1)
            .unwrap_err()
            .contains("n_classes")
    );
    assert_eq!(with(&|c| c.n_classes = 2), Ok(()));
    for (k, most) in [(2usize, 0.5), (4, 0.75)] {
        let at = |e: f64| {
            with(&|c| {
                c.n_classes = k;
                c.error_bound = e;
            })
        };
        assert_eq!(at(most), Ok(()), "{k}");
        let err = at(most + 1e-6).unwrap_err();
        assert!(err.contains("error_bound"), "{k}: {err}");
    }
    for bad in [0.0, -0.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let err = with(&|c| c.error_bound = bad).unwrap_err();
        assert!(err.contains("error_bound"), "{bad}: {err}");
    }
    for bad in [0.0, 1.0, -0.5, 1.5, f64::NAN, f64::INFINITY] {
        let err = with(&|c| c.adwin_delta = Some(bad)).unwrap_err();
        assert!(err.contains("adwin_delta"), "{bad}: {err}");
    }
    assert_eq!(with(&|c| c.adwin_delta = Some(0.5)), Ok(()));
    assert_eq!(with(&|c| c.adwin_delta = None), Ok(()));
    let err = with(&|c| {
        c.method = BoostingMethod::Adwin;
        c.adwin_delta = None;
    })
    .unwrap_err();
    assert!(err.contains("adwin_delta must be set"), "{err}");
    assert_eq!(
        with(&|c| {
            c.method = BoostingMethod::Bole;
            c.adwin_delta = None;
        }),
        Ok(())
    );
}

/// The accessors are the members' and the wrapper's own, the bytes the
/// header, the lean, the calibration, the template, and each member's state,
/// weights and pending step.
#[test]
fn the_counts_and_bytes_are_the_members_and_the_wrappers_own() {
    let c = cfg();
    let m = boost(c.clone(), says(0));
    assert_eq!(m.cfg(), &c);
    assert_eq!(m.n_features(), 2);
    assert_eq!(m.n_classes(), 3);
    assert_eq!(m.n_targets(), 1);
    assert_eq!(m.n_outputs(), 4);
    assert_eq!(m.n_models(), 4);
    assert_eq!(m.members().len(), 4);
    assert_eq!(m.n_drifts_detected(), 0);
    let own = ENSEMBLE_HEADER_BYTES + ENSEMBLE_POOL_LEAN_BYTES + ENSEMBLE_POOL_CALIBRATOR_BYTES;
    let each = 100 + ENSEMBLE_BOOST_MEMBER_META_BYTES;
    assert_eq!(m.state_bytes(), own + 100 + 4 * each);
    assert_eq!(m.correct_weights(), [0.0; 4]);
    assert_eq!(m.wrong_weights(), [0.0; 4]);
}

/// A vote's weight is `ln((1 - eps) / eps) + ln(K - 1)` for the weighted
/// error `eps`, `eps` held above a floor, and 0 for a member untrained or at
/// or past the error bound.
#[test]
fn a_vote_weighs_the_log_odds_of_the_members_error() {
    let weight = |k: usize, bound: f64, correct: f64, wrong: f64| {
        let c = OnlineBoostingClassifierCfg {
            n_classes: k,
            error_bound: bound,
            ..cfg()
        };
        let mut p = Probe::classifier(k, &vec![1.0 / k as f64; k]);
        p.n_outputs = 1 + k;
        let mut m = boost(c, p);
        m.correct_weight[0] = correct;
        m.wrong_weight[0] = wrong;
        m.member_vote_weight(0)
    };
    let ln = libm::log;
    assert!((weight(2, 0.5, 3.0, 1.0) - ln(3.0)).abs() < 1e-12);
    assert!((weight(3, 0.5, 3.0, 1.0) - (ln(3.0) + ln(2.0))).abs() < 1e-12);
    assert!((weight(4, 0.5, 3.0, 1.0) - (ln(3.0) + ln(3.0))).abs() < 1e-12);
    // At the bound the vote is nothing, though `ln(K - 1)` is above 0.
    assert_eq!(weight(4, 0.5, 1.0, 1.0), 0.0);
    assert_eq!(weight(4, 0.5, 1.0, 3.0), 0.0);
    // A member never wrong votes at the floor's error.
    let floor = ln((1.0 - MIN_VOTE_EPS) / MIN_VOTE_EPS);
    assert!((weight(2, 0.5, 5.0, 0.0) - floor).abs() < 1e-9);
    // Untrained, or weights past the range.
    assert_eq!(weight(2, 0.5, 0.0, 0.0), 0.0);
    assert_eq!(weight(2, 0.5, f64::MAX, f64::MAX), 0.0);
    // A bound a hair above 2/3 lets an error past 2/3 through, whose log
    // odds with ln 2 are below 0: no vote.
    let bound = 2.0 / 3.0 + 1e-12;
    assert_eq!(weight(3, bound, 1.0, 2.0 + 4e-12), 0.0);
    // And there is no vote for a member that is not.
    let m = boost(cfg(), says(0));
    assert_eq!(m.member_vote_weight(4), 0.0);
}

/// The pool is the members' probabilities weighted by their votes, and their
/// plain mean where none has a vote.
#[test]
fn the_pool_weighs_each_member_by_its_vote() {
    let c = OnlineBoostingClassifierCfg {
        calibration: false,
        ..cfg()
    };
    let mut m = boost(c, says(0));
    let reads = [
        [0.6, 0.3, 0.1],
        [0.1, 0.8, 0.1],
        [0.2, 0.2, 0.6],
        [0.4, 0.4, 0.2],
    ];
    for (p, r) in m.members.iter_mut().zip(reads) {
        set_read(p, &r);
    }
    let mean = m.predict(&[0.5, 0.5], 1.0);
    for i in 0..3 {
        let want = reads.iter().map(|r| r[i]).sum::<f64>() / 4.0;
        assert!((mean.pred[1 + i] - want).abs() < 1e-12, "{:?}", mean.pred);
    }
    let weights = [(3.0, 1.0), (8.0, 1.0), (0.0, 1.0), (1.0, 1.0)];
    let mut votes = [0.0; 4];
    for (i, (c, w)) in weights.into_iter().enumerate() {
        m.correct_weight[i] = c;
        m.wrong_weight[i] = w;
        votes[i] = m.member_vote_weight(i);
    }
    assert!(votes[0] > 0.0 && votes[1] > 0.0 && votes[2] == 0.0);
    let total: f64 = votes.iter().sum();
    let got = m.predict(&[0.5, 0.5], 1.0);
    for i in 0..3 {
        let want = reads.iter().zip(&votes).map(|(r, v)| v * r[i]).sum::<f64>() / total;
        assert!((got.pred[1 + i] - want).abs() < 1e-12, "{:?}", got.pred);
    }
}

/// The pooled forecasts are the members' two, averaged by their votes, at
/// every class.
#[test]
fn the_pooled_forecasts_are_weighted_by_the_votes() {
    let mut m = boost(cfg(), says(0));
    let pairs = [
        [0.6, 0.3, 0.1, 0.2, 0.2, 0.6],
        [0.1, 0.8, 0.1, 0.3, 0.3, 0.4],
        [0.2, 0.2, 0.6, 0.5, 0.4, 0.1],
        [0.4, 0.4, 0.2, 0.1, 0.1, 0.8],
    ];
    for (p, pair) in m.members.iter_mut().zip(pairs) {
        p.pair = Some(pair.to_vec());
    }
    let (mut shares, mut nb) = (Vec::new(), Vec::new());
    let check = |m: &Boost, w: [f64; 4], shares: &[f64], nb: &[f64]| {
        let total: f64 = w.iter().sum();
        let pool = |off: usize, c: usize| {
            pairs
                .iter()
                .zip(w)
                .map(|(p, v)| v * p[off + c])
                .sum::<f64>()
                / total
        };
        for c in 0..3 {
            assert!((shares[c] - pool(0, c)).abs() < 1e-12, "{m:?} {shares:?}");
            assert!((nb[c] - pool(3, c)).abs() < 1e-12, "{m:?} {nb:?}");
        }
    };
    assert!(m.pooled_forecasts_into(&[0.5, 0.5], 1.0, &mut shares, &mut nb));
    check(&m, [1.0; 4], &shares, &nb);
    for (i, c) in [3.0, 8.0, 0.0, 2.0].into_iter().enumerate() {
        m.correct_weight[i] = c;
        m.wrong_weight[i] = 1.0;
    }
    let votes = [0, 1, 2, 3].map(|i| m.member_vote_weight(i));
    assert!(m.pooled_forecasts_into(&[0.5, 0.5], 1.0, &mut shares, &mut nb));
    check(&m, votes, &shares, &nb);
}

/// A row is read as no number where its features are too few or not usable,
/// or its clock is not a step forward; each member is read at its pending
/// step and the row's.
#[test]
fn an_unreadable_row_is_read_as_no_number() {
    let m = boost(cfg(), says(0));
    for (x, d) in [
        (vec![0.5], 1.0),
        (vec![0.5, 0.5, 0.5], 1.0),
        (vec![f64::NAN, 0.5], 1.0),
        (vec![0.5, 0.5], -1.0),
        (vec![0.5, 0.5], f64::INFINITY),
        (vec![0.5, 0.5], f64::NAN),
    ] {
        let got = m.predict(&x, d).pred;
        assert_eq!(got.len(), 4, "{x:?} {d}");
        assert!(got.iter().all(|v| v.is_nan()), "{x:?} {d}: {got:?}");
    }
    assert!(
        m.predict(&[0.5, 0.5], 0.0)
            .pred
            .iter()
            .all(|v| v.is_finite())
    );

    let mut m = boost(cfg(), says(0));
    m.step(&[0.5, 0.5], &[Some(1.0)], 3.0, 0.0);
    m.predict(&[0.5, 0.5], 2.0);
    for p in m.members() {
        assert_eq!(*p.predicted.borrow().last().unwrap(), 5.0);
    }

    for p in &mut m.members {
        set_read(p, &[f64::NAN, 0.0, 0.0]);
    }
    let got = m.predict(&[0.5, 0.5], 1.0);
    assert_eq!(got.pred.len(), 4);
    assert!(got.pred.iter().all(|v| v.is_nan()));
    assert_eq!(got.withheld, Reason::WarmRows);
}

/// `eps` of the chain, by the recursion of Oza and Russell's online AdaBoost
/// over members that answer as their index says.
#[test]
fn the_chain_boosts_by_the_oza_russell_recursion() {
    for calibration in [false, true] {
        let c = OnlineBoostingClassifierCfg {
            calibration,
            ..cfg()
        };
        let mut m = boost(c, says(0));
        for (i, p) in m.members.iter_mut().enumerate() {
            // Members 0 and 2 answer class 1, members 1 and 3 class 2.
            *p = says(1 + i % 2);
        }
        let (mut sc, mut sw) = ([0.0_f64; 4], [0.0_f64; 4]);
        let stream = DrawStream::new(11, 3, 2);
        for row in 0..40u64 {
            let y = 1 + usize::from(row % 3 == 0);
            let w = 1.0 + (row % 2) as f64;
            let before: Vec<usize> = m.members().iter().map(|p| p.calls.len()).collect();
            m.step(&[0.5, 0.5], &[Some(y as f64)], 1.0, w);
            let mut reader = stream.reader(LANE_ENSEMBLE_DRAW, row, 0);
            let mut lambda = 1.0_f64;
            for i in 0..4 {
                let k = reader.next_poisson(lambda.clamp(MIN_BOOST_LAMBDA, MAX_POISSON_LAMBDA));
                let got = m.members()[i].calls.get(before[i]).map(|c| (c.k, c.weight));
                assert_eq!(got, (k > 0).then_some((k, w)), "row {row} member {i}");
                let right = 1 + i % 2 == y;
                let held = if right { &mut sc } else { &mut sw };
                held[i] += lambda * w;
                let n = sc[i] + sw[i];
                let part = if right { sc[i] } else { sw[i] };
                lambda = (lambda * n / (2.0 * part)).clamp(MIN_BOOST_LAMBDA, MAX_POISSON_LAMBDA);
            }
            for i in 0..4 {
                let (a, b) = (m.correct_weights()[i], m.wrong_weights()[i]);
                assert!(
                    (a - sc[i]).abs() < 1e-9,
                    "row {row} member {i}: {a} {}",
                    sc[i]
                );
                assert!(
                    (b - sw[i]).abs() < 1e-9,
                    "row {row} member {i}: {b} {}",
                    sw[i]
                );
            }
        }
    }
}

/// A member whose two weights sum past the range leaves the row's `lambda`
/// as it was for the next member.
#[test]
fn weights_past_the_range_leave_lambda_as_it_was() {
    let stream = DrawStream::new(11, 3, 2);
    for y in [0.0, 1.0] {
        // Member 0 answers class 0: right on the first row, wrong on the other.
        let mut m = boost(cfg(), says(0));
        m.correct_weight[0] = f64::MAX;
        m.wrong_weight[0] = f64::MAX;
        m.step(&[0.5, 0.5], &[Some(y)], 1.0, 1.0);
        let mut reader = stream.reader(LANE_ENSEMBLE_DRAW, 0, 0);
        for i in 0..2 {
            let k = reader.next_poisson(1.0);
            let got = m.members()[i].calls.first().map(|c| c.k);
            assert_eq!(got, (k > 0).then_some(k), "class {y} member {i}");
        }
    }
}

/// The wrapper's sums and every member's weights age by the decay before the
/// row adds to them, `W <- f W + w`.
#[test]
fn the_wrappers_sums_and_vote_weights_age() {
    let c = OnlineBoostingClassifierCfg {
        decay: halflife(),
        ..cfg()
    };
    let mut m = boost(c, says(0));
    let (mut w, mut l) = (0.0_f64, 0.0_f64);
    for (d, weight, labelled) in [
        (1.0, 2.0, true),
        (5.0, 3.0, true),
        (7.0, 0.0, true),
        (2.0, 1.5, false),
        (3.0, 4.0, true),
    ] {
        let f = halflife().factor(d);
        let held: Vec<f64> = m
            .correct_weights()
            .iter()
            .chain(m.wrong_weights())
            .map(|v| f * v)
            .collect();
        w = f * w + weight;
        l = f * l
            + if labelled && weight > 0.0 {
                weight
            } else {
                0.0
            };
        m.step(&[0.5, 0.5], &[labelled.then_some(0.0)], d, weight);
        assert!((m.n_eff() - w).abs() < 1e-12, "{} {w}", m.n_eff());
        let mut got = vec![9.0; 3];
        assert!(m.target_n_eff_into(&mut got));
        assert_eq!(got.len(), 1);
        assert!((got[0] - l).abs() < 1e-12, "{got:?} {l}");
        if !labelled || weight == 0.0 {
            let now: Vec<f64> = m
                .correct_weights()
                .iter()
                .chain(m.wrong_weights())
                .copied()
                .collect();
            for (a, b) in now.iter().zip(&held) {
                assert!((a - b).abs() < 1e-12, "{now:?} {held:?}");
            }
        }
    }
}

/// A row that cannot be learned, or a clock that runs backwards, leaves the
/// state as it was.
#[test]
fn a_bad_clock_changes_nothing() {
    let c = OnlineBoostingClassifierCfg {
        decay: halflife(),
        ..cfg()
    };
    let mut m = boost(c, says(0));
    m.step(&[0.5, 0.5], &[Some(1.0)], 1.0, 1.0);
    let before = m.clone();
    for d in [-1.0, f64::INFINITY, f64::NAN] {
        m.step(&[0.5, 0.5], &[Some(1.0)], d, 1.0);
        assert_eq!(m, before, "{d}");
    }
}

/// The order of BOLE is by accuracy, highest first, a tie left in place and
/// an untrained or overflowing member at 0.
#[test]
fn boles_order_is_by_accuracy() {
    let c = OnlineBoostingClassifierCfg {
        n_models: 6,
        ..cfg()
    };
    let mut m = boost(c, says(0));
    let weights = [
        (1.0, 1.0),
        (3.0, 1.0),
        (0.0, 0.0),
        (1.0, 1.0),
        (f64::MAX, f64::MAX),
        (9.0, 1.0),
    ];
    for (i, (c, w)) in weights.into_iter().enumerate() {
        m.correct_weight[i] = c;
        m.wrong_weight[i] = w;
    }
    m.sort_bole_order();
    assert_eq!(m.order_position, [5, 1, 0, 3, 2, 4]);
    // From an order already mixed, ties keep the order they had.
    m.order_position = vec![3, 2, 0, 4, 1, 5];
    m.sort_bole_order();
    assert_eq!(m.order_position, [5, 1, 3, 0, 2, 4]);
}

/// The accuracy is the right weight's share of both, not the right weight,
/// and a member moved down keeps its own.
#[test]
fn boles_accuracy_is_the_share_of_the_right_weight() {
    let order = |weights: [(f64, f64); 3]| {
        let c = OnlineBoostingClassifierCfg {
            n_models: 3,
            ..cfg()
        };
        let mut m = boost(c, says(0));
        for (i, (c, w)) in weights.into_iter().enumerate() {
            m.correct_weight[i] = c;
            m.wrong_weight[i] = w;
        }
        m.sort_bole_order();
        m.order_position.clone()
    };
    // Accuracies 1, 0.9 and 0.3, the right weights rising the other way.
    assert_eq!(order([(1.0, 0.0), (9.0, 1.0), (30.0, 70.0)]), [0, 1, 2]);
    // Accuracies 0.1, 0.3 and 0.2: the last goes between the other two.
    assert_eq!(order([(1.0, 9.0), (3.0, 7.0), (2.0, 8.0)]), [1, 2, 0]);
}

/// BOLE gives the weakest member left the next misclassified row and the
/// strongest left the next right one, in the order of accuracy.
#[test]
fn bole_takes_the_weakest_after_a_mistake_and_the_strongest_after_a_hit() {
    let c = OnlineBoostingClassifierCfg {
        method: BoostingMethod::Bole,
        adwin_delta: None,
        ..cfg()
    };
    let mut m = boost(c, says(0));
    // Accuracy falls from member 0 to member 3: the order is 0, 1, 2, 3.
    for (i, (c, w)) in [(9.0, 1.0), (4.0, 1.0), (2.0, 1.0), (1.0, 1.0)]
        .into_iter()
        .enumerate()
    {
        m.correct_weight[i] = c;
        m.wrong_weight[i] = w;
        // Members 2 and 3 are right about class 1; 0 and 1 are wrong.
        m.members[i] = says(if i >= 2 { 1 } else { 2 });
    }
    m.step(&[0.5, 0.5], &[Some(1.0)], 1.0, 1.0);
    // First the weakest (3), right, so then the strongest (0), wrong, so
    // then the weakest left (2), right, so then the strongest left (1).
    // Each's lambda follows the recursion in that order.
    let stream = DrawStream::new(11, 3, 2);
    let mut reader = stream.reader(LANE_ENSEMBLE_DRAW, 0, 0);
    let mut lambda = 1.0_f64;
    let (mut sc, mut sw) = ([9.0, 4.0, 2.0, 1.0], [1.0, 1.0, 1.0, 1.0]);
    for i in [3, 0, 2, 1] {
        let k = reader.next_poisson(lambda.clamp(MIN_BOOST_LAMBDA, MAX_POISSON_LAMBDA));
        let got = m.members()[i].calls.first().map(|c| c.k);
        assert_eq!(got, (k > 0).then_some(k), "member {i}");
        let right = i >= 2;
        let held = if right { &mut sc } else { &mut sw };
        held[i] += lambda;
        let n = sc[i] + sw[i];
        lambda *= n / (2.0 * if right { sc[i] } else { sw[i] });
    }
    for i in 0..4 {
        assert!((m.correct_weights()[i] - sc[i]).abs() < 1e-12, "{i}");
        assert!((m.wrong_weights()[i] - sw[i]).abs() < 1e-12, "{i}");
    }
}

fn watched(classes: usize) -> OnlineBoostingClassifierCfg {
    OnlineBoostingClassifierCfg {
        n_classes: classes,
        n_models: 1,
        method: BoostingMethod::Adwin,
        ..cfg()
    }
}

/// A rise in a member's error after a cut replaces it with a fresh copy of no
/// weight; a rise with no cut, or a fall, replaces none.
#[test]
fn a_rise_in_the_error_after_a_cut_replaces_a_member() {
    let p = Probe::classifier(2, &[1.0, 0.0]);
    let mut m = boost(watched(2), p.clone());
    for y in [0.0, 0.0, 0.0, 0.0, 0.0, 1.0] {
        m.step(&[0.5, 0.5], &[Some(y)], 1.0, 1.0);
    }
    assert_eq!(m.n_drifts_detected(), 0);
    assert_eq!(m.detectors[0].estimation(), 1.0 / 6.0);

    let mut m = boost(watched(2), p.clone());
    for i in 0..600 {
        let y = if i < 300 { 1.0 } else { 0.0 };
        m.step(&[0.5, 0.5], &[Some(y)], 1.0, 1.0);
    }
    assert!(m.detectors[0].estimation() < 0.5);
    assert_eq!(m.n_drifts_detected(), 0);

    let mut m = boost(watched(2), p);
    for _ in 0..300 {
        m.step(&[0.5, 0.5], &[Some(0.0)], 1.0, 1.0);
    }
    assert_eq!(m.n_drifts_detected(), 0);
    let mut rows = 0;
    while m.n_drifts_detected() == 0 {
        m.step(&[0.5, 0.5], &[Some(1.0)], 1.0, 1.0);
        rows += 1;
        assert!(rows < 300, "no drift");
    }
    assert_eq!(m.n_drifts_detected(), 1);
    assert_eq!(m.correct_weights(), [0.0]);
    assert_eq!(m.wrong_weights(), [0.0]);
    assert!(m.members()[0].calls.len() <= 1, "a fresh copy");
    assert_eq!(m.detectors[0].estimation(), 0.0);
    assert_eq!(m.pending_d_clock[0], 0.0);
}

/// Setting a floor returns the old one, a cap is written as given, and a step
/// returns the row's read.
#[test]
fn the_floor_and_cap_are_set_as_given() {
    let mut m = boost(
        OnlineBoostingClassifierCfg {
            min_weight: 3.0,
            ..cfg()
        },
        says(0),
    );
    assert_eq!(m.replace_min_weight(7.0), 3.0);
    assert_eq!(m.cfg().min_weight, 7.0);
    assert_eq!(m.replace_min_weight(0.0), 7.0);
    m.replace_cap(Some(12_345));
    assert_eq!(m.cfg().max_state_bytes, Some(12_345));
    let got = m.step(&[0.5, 0.5], &[Some(1.0)], 1.0, 1.0);
    assert_eq!(got.pred.len(), 4);
    assert!(got.pred[1..].iter().all(|v| v.is_finite()));
}

/// The smallest cap is what the wrapper's own bytes and its members'
/// reserves need; a cap reaches each member as its share, and one a member
/// refuses leaves the wrapper as it was.
#[test]
fn the_cap_is_split_among_the_members() {
    let own = ENSEMBLE_HEADER_BYTES + ENSEMBLE_POOL_LEAN_BYTES + ENSEMBLE_POOL_CALIBRATOR_BYTES;
    let meta = ENSEMBLE_BOOST_MEMBER_META_BYTES;
    let mut p = says(0);
    p.bytes = 1000;
    let mut m = boost(cfg(), p.clone());
    let needed = own + 1000 + 4 * (meta + 1000);
    assert_eq!(m.reserved_bytes(), needed);
    assert_eq!(m.min_cap_now(), needed);
    let fixed = own + 1000 + 4 * meta;
    m.set_state_cap(Some(fixed + 4 * 5000 + 3)).unwrap();
    assert_eq!(m.cfg().max_state_bytes, Some(fixed + 4 * 5000 + 3));
    for p in m.members() {
        assert_eq!(p.cap, Some(5000));
    }
    assert_eq!(m.template().cap, Some(5000));
    let before = m.clone();
    assert!(m.set_state_cap(Some(needed - 1)).is_err());
    assert_eq!(m, before);
    p.least = 5000;
    let mut m = boost(cfg(), p);
    let before = m.clone();
    assert!(m.set_state_cap(Some(fixed + 4 * 4999)).is_err());
    assert_eq!(m, before);
}

/// A restored state is refused where any one part of it is not sound.
#[test]
fn each_unsound_part_is_told() {
    let c = OnlineBoostingClassifierCfg {
        method: BoostingMethod::Adwin,
        ..cfg()
    };
    let mut good = boost(c, says(0));
    good.step(&[0.5, 0.5], &[Some(1.0)], 1.0, 1.0);
    assert!(good.sound());
    assert!(good.clone().validate_restored().is_ok());
    type Change = fn(&mut Boost);
    let breaks: [(&str, Change); 23] = [
        ("cfg", |m| m.cfg.n_classes = 1),
        ("template outputs", |m| m.template.n_outputs = 2),
        ("lean", |m| m.pool_lean.age(f64::INFINITY)),
        ("calibrator", |m| m.pool_calibrator.age(-1.0)),
        ("weight below 0", |m| m.w_sum = -1.0),
        ("weight infinite", |m| m.w_sum = f64::INFINITY),
        ("labelled below 0", |m| m.labeled_weight = -1.0),
        ("labelled infinite", |m| m.labeled_weight = f64::INFINITY),
        ("a member missing", |m| {
            m.members.pop();
        }),
        ("a pending step missing", |m| {
            m.pending_d_clock.pop();
        }),
        ("a right weight missing", |m| {
            m.correct_weight.pop();
        }),
        ("a wrong weight missing", |m| {
            m.wrong_weight.pop();
        }),
        ("an order missing", |m| {
            m.order_position.pop();
        }),
        ("a pending step below 0", |m| m.pending_d_clock[0] = -1.0),
        ("a right weight below 0", |m| m.correct_weight[1] = -1.0),
        ("a right weight infinite", |m| {
            m.correct_weight[1] = f64::INFINITY;
        }),
        ("a wrong weight below 0", |m| m.wrong_weight[1] = -1.0),
        ("a wrong weight infinite", |m| {
            m.wrong_weight[1] = f64::INFINITY;
        }),
        ("an order out of range", |m| m.order_position[0] = 9),
        ("an order twice", |m| {
            m.order_position[0] = m.order_position[1];
        }),
        ("a detector too many", |m| {
            let d = m.detectors[0].clone();
            m.detectors.push(d);
        }),
        ("the template", |m| m.template.sound = false),
        ("a member", |m| m.members[2].sound = false),
    ];
    for (name, change) in breaks {
        let mut bad = good.clone();
        change(&mut bad);
        assert!(!bad.sound(), "{name}");
        assert!(bad.validate_restored().is_err(), "{name}");
    }
}

/// A cut that leaves the mean error where it was is no rise: the member and
/// its vote weights stay. 53 errors, 11 rows without one and 31 more: the
/// next error makes ADWIN at `delta = 0.5` cut and leaves the mean at 0.8.
#[test]
fn a_cut_that_leaves_the_mean_replaces_no_member() {
    let c = OnlineBoostingClassifierCfg {
        adwin_delta: Some(0.5),
        ..watched(2)
    };
    let mut m = boost(c, Probe::classifier(2, &[1.0, 0.0]));
    for i in 0..95 {
        m.detectors[0].update(if (53..64).contains(&i) { 0.0 } else { 1.0 });
    }
    assert_eq!(m.detectors[0].estimation(), 0.8);
    m.correct_weight[0] = 3.0;
    m.step(&[0.5, 0.5], &[Some(1.0)], 1.0, 1.0);
    assert_eq!(m.detectors[0].estimation(), 0.8);
    assert_eq!(m.n_drifts_detected(), 0);
    assert_eq!(m.correct_weights()[0], 3.0);
}
