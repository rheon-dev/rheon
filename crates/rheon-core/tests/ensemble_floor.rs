//! What the wrappers' `min_weight` floor is compared with: a default, a
//! count of rows, with Kish's size `W^2 / sum(w^2)` of the labelled rows,
//! decayed as their weight is and a target its own; a floor given, with their
//! weight. Expectations are sums over the rows, written here from the
//! definition.

use rheon_core::{
    BaggingClassifierModel, BaggingRegressorModel, BoostingClassifierModel, Decay, EnsembleBase,
    HoeffdingTreeClassifier, HoeffdingTreeClassifierCfg, OnlineBaggingClassifierCfg,
    OnlineBaggingRegressorCfg, OnlineBoostingClassifierCfg, OnlineModel, Pa, PaCfg, PaMode, State,
};

const FLOOR: f64 = 5.0;
const NONE: Decay = Decay::Halflife(f64::INFINITY);

fn tree() -> EnsembleBase {
    let cfg = HoeffdingTreeClassifierCfg {
        n_features: 1,
        n_classes: 2,
        ..Default::default()
    };
    EnsembleBase::HoeffdingTreeClassifier(Box::new(HoeffdingTreeClassifier::new(cfg).unwrap()))
}

fn pa(n_targets: usize, decay: Decay) -> EnsembleBase {
    let cfg = PaCfg {
        n_features: 1,
        n_targets,
        fit_intercept: true,
        decay,
        mode: PaMode::Pa1,
        c: 1.0,
        eps: 0.1,
        min_weight: 0.0,
        constraint: None,
        standardize: false,
        average: false,
        eps_outlier_threshold: rheon_core::EPS_OUTLIER_THRESHOLD,
    };
    EnsembleBase::Pa(Box::new(Pa::new(cfg).unwrap()))
}

fn bag() -> BaggingClassifierModel {
    let cfg = OnlineBaggingClassifierCfg {
        n_classes: 2,
        n_models: 3,
        min_weight: FLOOR,
        ..Default::default()
    };
    BaggingClassifierModel::over(cfg, tree()).unwrap()
}

fn boost() -> BoostingClassifierModel {
    let cfg = OnlineBoostingClassifierCfg {
        n_classes: 2,
        n_models: 3,
        min_weight: FLOOR,
        ..Default::default()
    };
    BoostingClassifierModel::over(cfg, tree()).unwrap()
}

fn regressor(n_targets: usize, decay: Decay) -> BaggingRegressorModel {
    let cfg = OnlineBaggingRegressorCfg {
        n_targets,
        n_models: 8,
        min_weight: FLOOR,
        decay,
        ..Default::default()
    };
    BaggingRegressorModel::over(cfg, pa(n_targets, decay)).unwrap()
}

/// A row's weight and its targets, each present or not.
type Row = (f64, Vec<bool>);

/// Which targets each row is served, and the bits of what it is served.
fn served(m: &mut impl OnlineModel, rows: &[Row]) -> (Vec<Vec<bool>>, Vec<u64>) {
    let mut bits = Vec::new();
    let at = rows
        .iter()
        .enumerate()
        .map(|(i, (w, there))| {
            let y: Vec<_> = there.iter().map(|t| t.then_some((i % 2) as f64)).collect();
            let x = [(i % 7) as f64];
            let read = m.predict(&x, 1.0).pred;
            let pred = m.step(&x, &y, 1.0, *w).pred;
            // A read without the step is held to the same floor.
            assert!(
                read.iter()
                    .zip(&pred)
                    .all(|(a, b)| a.is_nan() == b.is_nan())
            );
            bits.extend(pred.iter().map(|p| p.to_bits()));
            (0..there.len()).map(|t| pred[t].is_finite()).collect()
        })
        .collect();
    (at, bits)
}

/// Whether each target's rows before row `i` meet the floor, by Kish's size
/// or by weight, each row's weight `lam` a row less.
fn meets(rows: &[Row], i: usize, lam: f64, kish: bool) -> Vec<bool> {
    (0..rows[0].1.len())
        .map(|t| {
            let (mut w, mut w2) = (0.0, 0.0);
            for (age, (v, there)) in rows[..i].iter().rev().enumerate() {
                if there[t] {
                    let v = v * lam.powi(i32::try_from(age).unwrap());
                    w += v;
                    w2 += v * v;
                }
            }
            let n = if kish && w > 0.0 { w * w / w2 } else { w };
            n >= FLOOR * (1.0 - 1e-12)
        })
        .collect()
}

fn by_floor(rows: &[Row], lam: f64, kish: bool) -> Vec<Vec<bool>> {
    (0..rows.len()).map(|i| meets(rows, i, lam, kish)).collect()
}

fn equal(w: f64, n: usize) -> Vec<Row> {
    vec![(w, vec![true]); n]
}

/// Every wrapper under the default floor and under one given.
fn check(rows: &[Row]) {
    for kish in [true, false] {
        let want = by_floor(rows, 1.0, kish);
        let (mut a, mut b, mut c) = (bag(), boost(), regressor(1, NONE));
        a.set_min_weight_kish(kish);
        b.set_min_weight_kish(kish);
        c.set_min_weight_kish(kish);
        assert_eq!(a.min_weight_kish(), kish);
        for got in [
            served(&mut a, rows).0,
            served(&mut b, rows).0,
            served(&mut c, rows).0,
        ] {
            assert_eq!(got, want, "kish={kish} {rows:?}");
        }
    }
}

/// Rows of one weight, whatever it is, are served from the row the count
/// reaches the floor; a floor given is a weight, reached by it alone.
#[test]
fn a_default_floor_counts_rows_and_a_given_one_weighs_them() {
    for w in [2f64.powi(-10), 0.5, 1.0, 3.0, 1000.0] {
        let rows = equal(w, 40);
        check(&rows);
        let count = by_floor(&rows, 1.0, true);
        assert_eq!(count.iter().position(|r| r[0]), Some(5), "{w}");
    }
    let small = by_floor(&equal(2f64.powi(-10), 40), 1.0, false);
    assert!(small.iter().all(|r| !r[0]));
}

/// Uneven weights count as fewer rows: one of 100 among ones holds the floor
/// off for long after 5 rows, where the weight had met it at one.
#[test]
fn uneven_weights_count_as_fewer_rows() {
    let mut rows = equal(1.0, 400);
    rows[1].0 = 100.0;
    let want = by_floor(&rows, 1.0, true);
    let first = want.iter().position(|r| r[0]).unwrap();
    assert!(first > 100, "{first}");
    check(&rows);
}

/// A row with no label, and one of weight 0, count for nothing.
#[test]
fn rows_that_teach_nothing_do_not_count() {
    let mut rows = equal(0.01, 30);
    for i in [0, 2, 3, 6] {
        rows[i].1[0] = false;
    }
    rows[4].0 = 0.0;
    rows[7].0 = 0.0;
    check(&rows);
}

/// The size ages as the weight does, and each target has its own.
#[test]
fn the_size_decays_and_is_a_targets_own() {
    let mut rows: Vec<Row> = (0..80)
        .map(|i| (0.01 * (1.0 + (i % 3) as f64), vec![true, i % 4 == 1]))
        .collect();
    // Long without the second target: its size stands while its weight fades.
    rows[40..60].iter_mut().for_each(|r| r.1[1] = false);
    for half_life in [2.0, 6.0, 30.0] {
        let decay = Decay::Halflife(half_life);
        let lam = 0.5f64.powf(1.0 / half_life);
        for kish in [true, false] {
            let mut m = regressor(2, decay);
            m.set_min_weight_kish(kish);
            let want = by_floor(&rows, lam, kish);
            assert_eq!(served(&mut m, &rows).0, want, "{half_life} {kish}");
        }
        let own = by_floor(&rows, lam, true);
        if half_life > 5.0 {
            assert!(own.iter().any(|r| r[0] != r[1]), "{half_life}");
        }
    }
}

/// At weights of 1 with no decay the two are one, and no output moves.
#[test]
fn at_weights_of_one_nothing_moves() {
    let rows = equal(1.0, 300);
    let bits = |kish: bool| {
        let (mut a, mut b, mut c) = (bag(), boost(), regressor(1, NONE));
        a.set_min_weight_kish(kish);
        b.set_min_weight_kish(kish);
        c.set_min_weight_kish(kish);
        [
            served(&mut a, &rows).1,
            served(&mut b, &rows).1,
            served(&mut c, &rows).1,
        ]
    };
    assert_eq!(bits(true), bits(false));
}

fn bytes(m: &impl OnlineModel) -> Vec<u8> {
    rmp_serde::to_vec_named(&m.state()).unwrap()
}

fn again<M: OnlineModel>(m: &M) -> M {
    M::restore(&rmp_serde::from_slice::<State>(&bytes(m)).unwrap()).unwrap()
}

/// A state saved while the floor read the weight holds no squares. Loaded
/// where the floor is the default, it takes the count up from the weight it
/// holds, read as a count of rows, and the rows after it count by their
/// squares; one that holds the squares keeps them, and a floor given drops
/// them.
#[test]
fn a_state_saved_under_the_weight_takes_the_count_up_from_it() {
    fn check<M: OnlineModel>(build: impl Fn() -> M) {
        let rows = [equal(100.0, 2), equal(1.0, 30)].concat();
        let mut old = build();
        served(&mut old, &rows[..2]);
        let mut loaded = again(&old);
        assert!(!loaded.min_weight_kish());
        loaded.set_min_weight_kish(true);
        assert!(loaded.min_weight_kish());
        // The weight held is 200, so the count is 200; each row of 1 after
        // it adds 1 to the weight and 1 to the squares.
        let mut size = Vec::new();
        assert!(loaded.target_kish_into(&mut size));
        assert_eq!(size, [200.0]);
        let went_on = served(&mut loaded, &rows[2..]);
        assert!(went_on.0.iter().all(|r| r[0]));
        assert!(loaded.target_kish_into(&mut size));
        assert_eq!(size, [230.0]);

        let mut fresh = again(&build());
        fresh.set_min_weight_kish(true);
        assert!(fresh.min_weight_kish());
        served(&mut fresh, &rows[..2]);
        let mut loaded = again(&fresh);
        loaded.set_min_weight_kish(true);
        assert!(loaded.min_weight_kish());
        // Two rows of 100 are two rows: 30 of 1 after them reach 2.6.
        let went_on = served(&mut fresh, &rows[2..]);
        assert!(went_on.0.iter().all(|r| !r[0]));
        assert_eq!(served(&mut loaded, &rows[2..]), went_on);
        // A floor given after all drops them.
        loaded.set_min_weight_kish(false);
        assert!(!loaded.min_weight_kish());
    }
    check(bag);
    check(boost);
    check(|| regressor(1, NONE));
}
