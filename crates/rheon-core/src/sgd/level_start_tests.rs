//! The start of a sign-valued loss's level at the centre of its rows (PLAN
//! 985; `sgd/start.rs`): a wild target among them costs nothing that lasts,
//! up to the median's breakdown; the three places a stream can be when it is
//! saved -- before its first row, part way through the start, and part way
//! through the mean an older build took -- each go on as they must; and what
//! the held rows may not notice: a row of weight 0, one whose step is
//! refused, a feature's level, a unit of weight, a save and a load.

use super::*;

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

const MEDIAN: SgdLoss = SgdLoss::Quantile { tau: 0.5 };
const TUBE: SgdLoss = SgdLoss::EpsilonInsensitive { eps: 0.1 };

fn cfg(loss: SgdLoss) -> SgdCfg {
    SgdCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(30.0),
        loss,
        learning_rate: 0.05,
        schedule: LearningRate::Constant,
        l2: 0.0,
        min_weight: 0.0,
        clip_gradient: 1e3,
        constraint: None,
        standardize: true,
        strict_binary: false,
        huber_scale: crate::HuberScale::Rms,
        huber_scale_decay: None,
        refit_rows: 0,
        target_spread: true,
        mad_anchor: false,
        min_weight_holds_learning: false,
        refit_clock: None,
        max_state_bytes: None,
        average: false,
        invariant: false,
        l1: 0.0,
        start_outlier_threshold: crate::SGD_START_OUTLIER_THRESHOLD,
        eps_outlier_threshold: crate::EPS_OUTLIER_THRESHOLD,
    }
}

type Row = ([f64; 2], f64);

/// `y = 5 + x0 − x1 / 2` and uniform noise in ±1/2.
fn rows(n: usize, seed: u64) -> Vec<Row> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            let x = [2.0 * lcg(&mut s), 2.0 * lcg(&mut s)];
            (x, 5.0 + x[0] - 0.5 * x[1] + 0.5 * lcg(&mut s))
        })
        .collect()
}

/// The mean distance from the true line over the last 1,000 of `rows`.
fn late_error(cfg: SgdCfg, rows: &[Row], from: usize) -> f64 {
    let mut m = Sgd::new(cfg).unwrap();
    let mut sum = 0.0;
    for (i, (x, y)) in rows.iter().enumerate() {
        let p = m.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
        if i >= from {
            sum += (p - (5.0 + x[0] - 0.5 * x[1])).abs();
        }
    }
    sum / (rows.len() - from) as f64
}

/// The centre of `rows`, `(value, weight)` in any order, by other arithmetic
/// than `start.rs`'s: a median is the slope of the values' Lorenz curve,
/// `L(u)`, the sum over the lightest `u` of the weight, between the two ends of
/// its window; then the mean under Hampel's weights.
pub(super) fn longhand(rows: &[(f64, f64)]) -> f64 {
    longhand_at(rows, 2.0)
}

/// [`longhand`] at the cuts `d`, `2 d` and `4 d`.
fn longhand_at(rows: &[(f64, f64)], d: f64) -> f64 {
    let total: f64 = rows.iter().map(|r| r.1).sum();
    let width = rows.iter().map(|r| r.1 * r.1).sum::<f64>() / total;
    let median = |v: &[(f64, f64)]| {
        let lorenz = |u: f64| {
            // Each row adds what of its weight lies in the lightest `u`, the
            // rows of a smaller value, or of its own and an earlier place, first.
            let part = |i: usize| {
                let under = |j: usize| v[j].0 < v[i].0 || (v[j].0 == v[i].0 && j < i);
                let before: f64 = (0..v.len()).filter(|&j| under(j)).map(|j| v[j].1).sum();
                (u - before).clamp(0.0, v[i].1) * v[i].0
            };
            (0..v.len()).map(part).sum::<f64>()
        };
        (lorenz(0.5 * (total + width)) - lorenz(0.5 * (total - width))) / width
    };
    let m = median(rows);
    let away: Vec<_> = rows.iter().map(|r| ((r.0 - m).abs(), r.1)).collect();
    let s = median(&away) / 0.674_489_750_196_081_7;
    if s <= 1e-12 {
        return m;
    }
    // Hampel's weight, as his influence over the distance.
    let influence = |u: f64| u.min(d).min(0.5 * (4.0 * d - u)).max(0.0);
    let k: Vec<f64> = rows
        .iter()
        .map(|r| {
            let u = (r.0 - m).abs() / s;
            r.1 * if u == 0.0 { 1.0 } else { influence(u) / u }
        })
        .collect();
    rows.iter().zip(&k).map(|(r, k)| k * r.0).sum::<f64>() / k.iter().sum::<f64>()
}

fn save(m: &Sgd) -> Vec<u8> {
    rmp_serde::to_vec_named(m).unwrap()
}

fn load(b: &[u8]) -> Sgd {
    rmp_serde::from_slice(b).unwrap()
}

#[test]
fn a_wild_target_at_any_start_row_leaves_no_lasting_error() {
    let clean = rows(1500, 7);
    for loss in [MEDIAN, TUBE, SgdLoss::Quantile { tau: 0.9 }] {
        let quiet = late_error(cfg(loss), &clean, 1000);
        // The tube is in the target's own spread, which forgets a value 1e12
        // out in some 2,400 rows at this half-life.
        let far = if loss == TUBE { -1e5 } else { -1e12 };
        for at in [0, 1, 2, 4, 11, 21, 22] {
            for wild in [1e6, far] {
                let mut r = clean.clone();
                r[at].1 += wild;
                let e = late_error(cfg(loss), &r, 1000);
                assert!(
                    e < quiet + 0.1,
                    "{loss:?} {wild} at row {at}: {e}, {quiet} clean"
                );
            }
        }
    }
}

/// The same through the options that take their step on the other path.
#[test]
fn the_variants_start_at_the_centre_too() {
    let clean = rows(2000, 9);
    for schedule in [
        LearningRate::Optimal,
        LearningRate::Constant,
        LearningRate::AdaGrad,
    ] {
        let c = SgdCfg {
            schedule,
            learning_rate: 0.05,
            l1: 1e-3,
            l2: 1e-3,
            average: true,
            ..cfg(MEDIAN)
        };
        let quiet = late_error(c.clone(), &clean, 1500);
        let mut r = clean.clone();
        r[3].1 = 1e7;
        let e = late_error(c, &r, 1500);
        assert!(e < quiet + 0.2, "{schedule:?}: {e}, {quiet} clean");
    }
}

/// A median's breakdown point, both sides: 11 wild rows of the 23 the start
/// takes are outvoted, and 12 are not.
#[test]
fn eleven_wild_rows_of_twenty_three_are_outvoted_and_twelve_are_not() {
    for (wild, holds) in [(11, true), (12, false)] {
        let mut r = rows(1500, 3);
        for row in r.iter_mut().skip(2).take(wild) {
            row.1 = 1e6;
        }
        let e = late_error(cfg(MEDIAN), &r, 1000);
        assert_eq!(e < 1.0, holds, "{wild} wild rows: {e}");
    }
}

/// With slopes that stay 0 the intercept is the targets' centre after each
/// start row, and the start is dropped on the row that settles the level:
/// the 24th at weights all equal, which takes the rate's step.
#[test]
fn the_intercept_is_the_centre_until_the_level_settles() {
    let mut s = 11;
    for (loss, w) in [
        (MEDIAN, 1.0),
        (TUBE, 0.25),
        (SgdLoss::Quantile { tau: 0.99 }, 8.0),
    ] {
        let mut m = Sgd::new(cfg(loss)).unwrap();
        let mut ys = Vec::new();
        for n in 1..=30 {
            let y = 100.0 * lcg(&mut s);
            let before = m.coefficients()[0][0];
            m.step(&[0.0, 0.0], &[Some(y)], 1.0, w);
            let b0 = m.coefficients()[0][0];
            ys.push((y, w));
            if n < 24 {
                let want = longhand(&ys);
                assert!((b0 - want).abs() < 1e-12, "{loss:?} row {n}: {b0} {want}");
                assert!(!m.start[0].is_empty() && !m.level[0].done);
            } else {
                assert!(
                    (b0 - before).abs() <= 0.05 + 1e-12,
                    "row {n} takes the rate's step"
                );
                assert!(m.start[0].is_empty() && m.level[0].done);
            }
        }
        assert!(
            !save(&m).windows(5).any(|b| b == b"start"),
            "none is written once settled"
        );
    }
}

/// A stream saved and loaded at every row goes on to the bit: before its
/// first row, part way through the start, and after it.
#[test]
fn a_state_saved_at_any_start_row_goes_on_to_the_bit() {
    let mut r = rows(60, 21);
    r[5].1 = 1e6;
    for loss in [MEDIAN, TUBE] {
        for growing in [false, true] {
            let weight = |i: usize| if growing { 1.5f64.powi(i as i32) } else { 1.0 };
            let mut whole = Sgd::new(cfg(loss)).unwrap();
            let mut cut = whole.clone();
            for (i, (x, y)) in r.iter().enumerate() {
                let b = save(&cut);
                assert_eq!(b, save(&whole), "row {i}");
                assert_eq!(
                    b.windows(5).any(|b| b == b"start"),
                    cut.has_start(),
                    "row {i}"
                );
                cut = load(&b);
                let a = whole.step(x, &[Some(*y)], 1.0, weight(i)).pred[0];
                let b = cut.step(x, &[Some(*y)], 1.0, weight(i)).pred[0];
                assert_eq!(a.to_bits(), b.to_bits(), "row {i}");
            }
            // Weights that keep growing settle no level: the pairs stay, at
            // most their cap of them.
            assert_eq!(whole.start[0].is_empty(), !growing);
            assert!(whole.start[0].is_valid());
        }
    }
}

/// A state part way through its mean holds a weight and no rows, as a build
/// before schema 78 saved it. Even at a finite cut it takes the mean's step to
/// the level's end, holds no row and saves none; one of this schema before its
/// first row takes the centre; and one part way through the start goes on under it. The three
/// differ from the third row on.
#[test]
fn a_level_part_way_through_its_mean_goes_on_under_it() {
    let r = rows(40, 5);
    let mut fresh = Sgd::new(cfg(MEDIAN)).unwrap();
    for (x, y) in &r[..6] {
        fresh.step(x, &[Some(*y)], 1.0, 1.0);
    }
    assert!(fresh.has_start(), "part way through the start");
    let mut old = fresh.clone();
    old.start[0] = Start::default();
    let mut old = load(&save(&old));
    let mut w = 6.0;
    for (i, (x, y)) in r[6..].iter().enumerate() {
        // The step's own residual, from the prediction it reports.
        let zero = old.beta[0].clone();
        let p = old.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
        fresh.step(x, &[Some(*y)], 1.0, 1.0);
        w += 1.0;
        if i + 7 < 24 {
            assert_eq!(
                old.beta[0][0],
                zero[0] + (1.0 / w) * (y - p),
                "row {}",
                i + 7
            );
            assert_ne!(old.beta[0][0], fresh.beta[0][0], "row {}", i + 7);
            assert!(fresh.has_start());
        }
        assert!(!old.has_start(), "a mean's level holds no row");
        assert!(!save(&old).windows(5).any(|b| b == b"start"));
        assert_eq!(old.level[0].done, fresh.level[0].done);
        assert_eq!(old.level[0].done, i + 7 >= 24);
    }
    // Before its first row a state holds neither, and takes the centre.
    let none = Sgd::new(cfg(MEDIAN)).unwrap();
    let b = save(&none);
    assert!(!b.windows(5).any(|b| b == b"start"));
    let mut m = load(&b);
    for y in [0.0, 1e6, 1.0] {
        m.step(&[0.0, 0.0], &[Some(y)], 1.0, 1.0);
    }
    assert_eq!(m.beta[0][0], 0.5, "the mean of the two that are near");
}

/// Two states saved after ten rows by the build before schema 78, part way
/// through the mean, and what that build predicted on the twenty rows after
/// them: the last of its mean's steps and the first of its rate's. The rows are
/// [`rows`]'s from the seed 19, at a decay of 0.98 a row, so no step of either
/// calls the platform's math library.
const FROM_77: [(SgdLoss, &str, [u64; 20]); 2] = [
    (
        MEDIAN,
        concat!(
            "82ae736368656d615f76657273696f6e4da56d6f64656c81a35367648ea3636667de0013aa6e5f6665617475",
            "72657302a96e5f7461726765747301ad6669745f696e74657263657074c3a5646563617981a34c616dcb3fef",
            "5c28f5c28f5ca46c6f737381a87175616e74696c6581a3746175cb3fe0000000000000ad6c6561726e696e67",
            "5f72617465cb3fa999999999999aa87363686564756c65a8636f6e7374616e74a26c32cb0000000000000000",
            "aa6d696e5f776569676874cb0000000000000000ab7374616e64617264697a65c3ad636c69705f6772616469",
            "656e74cb408f400000000000aa636f6e73747261696e74c0ad7374726963745f62696e617279c2ab68756265",
            "725f7363616c65a3726d73b168756265725f7363616c655f6465636179c0aa72656669745f726f777300b96d",
            "696e5f7765696768745f686f6c64735f6c6561726e696e67c2ad7461726765745f737072656164c3aa6d6164",
            "5f616e63686f72c2a67363616c657285a16b03a5775f73756dcb40224aefa71cb4cda16d93cb3ff000000000",
            "0000cbbfd3fec845bc6c51cb3fe7ba063dc3e540a16393cb0000000000000000cb3ffca608591c2411cb3fef",
            "83baaf6d90e2a46d5f6c6f93cb0000000000000000cbbc70000000000000cb0000000000000000a67761726d",
            "757086a177cb4024000000000000a27732cb4024000000000000a87377697463686564c2a877325f7363616c",
            "6500a4726f7773cb40224aefa71cb4cda57465726d739382a27331cb40224aefa71cb4cda27332cb4020c998",
            "09dda53282a27331cb4030607b33186d9da27332cb4046760af877383a82a27331cb402203e5a6d158afa273",
            "32cb402d602fb583bbcea4626574619193cb4010558e63dfdaa4cb3fc9d039596e3095cb3f9891b210268ecc",
            "a2673290a5775f73756dcb40224aefa71cb4cda8775f74617267657491cb40224aefa71cb4cda47369673290",
            "a47773696790a36d616490a673707265616490a5726566697490a572756c657301a56c6576656c9182a177cb",
            "4024000000000000a27732cb4024000000000000",
        ),
        [
            0x400f_148f_56c9_5eb6,
            0x400e_beb6_1a2e_3ddb,
            0x4011_6932_edce_7304,
            0x4011_4684_2546_4080,
            0x4012_3624_44e8_9fc2,
            0x4011_52d8_5902_2f6b,
            0x4011_23a0_225e_5bc1,
            0x4012_3759_6b67_2d01,
            0x4011_20b0_8cb2_b4f0,
            0x4013_83c5_e1f4_37d6,
            0x4011_63e7_0ab7_055c,
            0x4012_d00b_5f25_afb0,
            0x4010_f543_9665_ccd7,
            0x4011_490a_b8fc_5ce0,
            0x4011_307a_3c22_f3b3,
            0x4014_89ce_615b_cc7a,
            0x4015_5292_1d6d_2c62,
            0x4015_09b2_bafb_4a06,
            0x4012_b94b_b272_e9a5,
            0x4010_9041_54e3_b9fc,
        ],
    ),
    (
        TUBE,
        concat!(
            "82ae736368656d615f76657273696f6e4da56d6f64656c81a35367648ea3636667de0013aa6e5f6665617475",
            "72657302a96e5f7461726765747301ad6669745f696e74657263657074c3a5646563617981a34c616dcb3fef",
            "5c28f5c28f5ca46c6f737381b3657073696c6f6e5f696e73656e73697469766581a3657073cb3fb999999999",
            "999aad6c6561726e696e675f72617465cb3fa999999999999aa87363686564756c65a8636f6e7374616e74a2",
            "6c32cb0000000000000000aa6d696e5f776569676874cb0000000000000000ab7374616e64617264697a65c3",
            "ad636c69705f6772616469656e74cb408f400000000000aa636f6e73747261696e74c0ad7374726963745f62",
            "696e617279c2ab68756265725f7363616c65a3726d73b168756265725f7363616c655f6465636179c0aa7265",
            "6669745f726f777300b96d696e5f7765696768745f686f6c64735f6c6561726e696e67c2ad7461726765745f",
            "737072656164c3aa6d61645f616e63686f72c2a67363616c657285a16b03a5775f73756dcb40224aefa71cb4",
            "cda16d93cb3ff0000000000000cbbfd3fec845bc6c51cb3fe7ba063dc3e540a16393cb0000000000000000cb",
            "3ffca608591c2411cb3fef83baaf6d90e2a46d5f6c6f93cb0000000000000000cbbc70000000000000cb0000",
            "000000000000a67761726d757086a177cb4024000000000000a27732cb4024000000000000a8737769746368",
            "6564c2a877325f7363616c6500a4726f7773cb40224aefa71cb4cda57465726d739382a27331cb40224aefa7",
            "1cb4cda27332cb4020c99809dda53282a27331cb4030607b33186d9da27332cb4046760af877383a82a27331",
            "cb402203e5a6d158afa27332cb402d602fb583bbcea4626574619193cb4010437776ddd84ccb3fd81a5f9dac",
            "37adcb3f8ad1b485288a58a2673290a5775f73756dcb40224aefa71cb4cda8775f74617267657491cb40224a",
            "efa71cb4cda47369673290a47773696790a36d616490a67370726561649185a16b01a5775f73756dcb40224a",
            "efa71cb4cda16d91cb401060ade485c249a16391cb3ffc9aae84a94a4aa46d5f6c6f91cb0000000000000000",
            "a5726566697490a572756c657301a56c6576656c9182a177cb4024000000000000a27732cb40240000000000",
            "00",
        ),
        [
            0x400d_f511_d1ec_28bd,
            0x400e_8fd3_428b_77b7,
            0x4011_dc53_b45d_e03e,
            0x4011_3b7a_3f50_208e,
            0x4013_4e38_cedd_cde5,
            0x4011_5dac_0b69_9248,
            0x4011_0e10_9bcd_1d8d,
            0x4012_43fa_8746_fbb6,
            0x4010_b2e7_a156_df04,
            0x4015_226f_aa41_e562,
            0x4010_bade_f50a_e84d,
            0x4012_bcd0_f3a5_f61f,
            0x400f_4bbb_97bd_8dbc,
            0x4010_5244_7be6_2b9d,
            0x400f_ced7_6b7c_f784,
            0x4016_9220_268b_a0f4,
            0x4018_8d9f_6b43_6961,
            0x4017_3648_870f_ed79,
            0x4013_1783_baf2_e2f5,
            0x400e_acd9_9119_169d,
        ],
    ),
];

fn unhex(hex: &str) -> Vec<u8> {
    (0..hex.len() / 2)
        .map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).unwrap())
        .collect()
}

#[test]
fn a_state_the_build_before_saved_mid_start_goes_on_as_it_did() {
    let rows = rows(30, 19);
    for (loss, hex, preds) in FROM_77 {
        let state: State = rmp_serde::from_slice(&unhex(hex)).unwrap();
        assert_eq!(state.schema_version, 77);
        let mut m = Sgd::restore(&state).unwrap();
        assert!(m.level[0].w > 0.0 && !m.level[0].done && !m.has_start());
        for (i, ((x, y), want)) in rows[10..].iter().zip(preds).enumerate() {
            let p = m.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
            assert_eq!(p.to_bits(), want, "{loss:?}, row {}", i + 10);
            // And on through a save by this build, at every row.
            m = Sgd::restore(&m.state()).unwrap();
        }
        assert!(m.level[0].done);
    }
}

/// A group that had learned no row when the build before saved it starts at
/// the mean too, and one that holds rows is no state of that build: refused.
#[test]
fn a_state_the_build_before_saved_with_no_row_starts_at_the_mean() {
    for loss in [MEDIAN, TUBE] {
        // That build wrote neither setting.
        let mut old = Sgd::new(cfg(loss)).unwrap().state();
        old.schema_version = 77;
        let mut m = Sgd::restore(&old).unwrap();
        assert_eq!(m.cfg.start_outlier_threshold, f64::INFINITY);
        let mut mean = cut(loss, f64::INFINITY);
        if loss == TUBE {
            assert_eq!(m.cfg.eps_outlier_threshold, f64::INFINITY);
            mean.eps_outlier_threshold = f64::INFINITY;
        } else {
            assert_eq!(m.cfg.eps_outlier_threshold, crate::EPS_OUTLIER_THRESHOLD);
        }
        let mut mean = Sgd::new(mean).unwrap();
        let mut r = rows(60, 19);
        r[3].1 += 1e6;
        for (i, (x, y)) in r.iter().enumerate() {
            let want = mean.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
            let got = m.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
            assert_eq!(got.to_bits(), want.to_bits(), "{loss:?}, row {i}");
            m = Sgd::restore(&m.state()).unwrap();
        }
        let mut held = Sgd::new(cfg(loss)).unwrap();
        held.step(&r[0].0, &[Some(r[0].1)], 1.0, 1.0);
        assert!(held.has_start());
        let mut held = held.state();
        held.schema_version = 77;
        assert!(Sgd::restore(&held).is_err(), "{loss:?}");
    }
    // Without an intercept there is no start, and the cut stays unwritten.
    let none = SgdCfg {
        fit_intercept: false,
        ..cfg(MEDIAN)
    };
    let mut old = Sgd::new(none).unwrap().state();
    old.schema_version = 77;
    let m = Sgd::restore(&old).unwrap();
    assert_eq!(
        m.cfg.start_outlier_threshold,
        crate::SGD_START_OUTLIER_THRESHOLD
    );
}

fn cut(loss: SgdLoss, d: f64) -> SgdCfg {
    SgdCfg {
        start_outlier_threshold: d,
        ..cfg(loss)
    }
}

/// At a cut of `inf` the level starts at its rows' weighted mean and holds no
/// row. With a tube that holds no far target it is the build before the centre
/// to the bit: fed [`rows`]'s first ten
/// and the twenty after them, it predicts what that build did ([`FROM_77`]);
/// and every young step is the mean's recursion.
#[test]
fn at_an_infinite_cut_the_level_is_the_build_befores_mean_to_the_bit() {
    let all = rows(30, 19);
    for (loss, hex, preds) in FROM_77 {
        let mut c = cut(loss, f64::INFINITY);
        if loss == TUBE {
            c.eps_outlier_threshold = f64::INFINITY;
        }
        // The decay those two states were saved with.
        let old: State = rmp_serde::from_slice(&unhex(hex)).unwrap();
        c.decay = Sgd::restore(&old).unwrap().cfg.decay;
        let mut m = Sgd::new(c).unwrap();
        for (i, (x, y)) in all.iter().enumerate() {
            let p = m.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
            assert!(!m.has_start() && m.start.is_empty());
            if i >= 10 {
                assert_eq!(p.to_bits(), preds[i - 10], "{loss:?}, row {i}");
            }
        }
        assert!(m.level[0].done);
    }
    // Weighted, and with a wild row, which it follows as a mean does.
    let mut m = Sgd::new(cut(MEDIAN, f64::INFINITY)).unwrap();
    let (mut b0, mut w_sum) = (0.0, 0.0);
    for (y, w) in [(3.0, 1.0), (1e6, 2.0), (-2.0, 0.5), (7.0, 1.0)] {
        m.step(&[0.0, 0.0], &[Some(y)], 1.0, w);
        w_sum += w;
        b0 += (w / w_sum) * (y - b0);
        assert_eq!(m.beta[0][0], b0);
    }
    assert!(b0 > 4e5);
    assert!(!save(&m).windows(6).any(|b| b == b"\xa5start"));
}

/// The cut of the spec is the one the start reads: at each, the intercept is
/// the longhand centre of the rows at it, and a row on either side of `d` and
/// of `4 d` scales counts in full or for less, or for less or not at all.
#[test]
fn the_start_reads_the_cut_it_is_given() {
    for d in [0.7, 2.0, 4.0, 30.0] {
        let mut s = 7;
        let mut seen: Vec<(f64, f64)> = Vec::new();
        let mut m = Sgd::new(cut(TUBE, d)).unwrap();
        for i in 0..20 {
            let y = 5.0 + lcg(&mut s) + if i % 6 == 4 { 9.0 } else { 0.0 };
            m.step(&[0.0, 0.0], &[Some(y)], 1.0, 1.0);
            seen.push((y, 1.0));
            let want = longhand_at(&seen, d);
            assert!((m.beta[0][0] - want).abs() < 1e-9, "row {i} at {d}");
        }
    }
    // The median of these five is 0 and their scale 1 over the normal's
    // quartile; the last is moved to either side of each corner.
    let q = 0.674_489_750_196_081_7;
    for d in [2.0, 4.0] {
        let at = |u: f64| {
            let mut m = Sgd::new(cut(MEDIAN, d)).unwrap();
            for y in [-1.0, 0.0, 0.5, -1.0, u / q] {
                m.step(&[0.0, 0.0], &[Some(y)], 1.0, 1.0);
            }
            m.beta[0][0]
        };
        let mean = |last: f64, n: f64| (-1.5 + last) / n;
        let just = |u: f64, by: f64| at(u * (1.0 + by));
        let full = mean(d * (1.0 - 1e-6) / q, 5.0);
        assert!((just(d, -1e-6) - full).abs() < 1e-12);
        // Past it a row pulls as one at `d` does, by a smaller weight.
        let past = mean(1.5 * d / q, 5.0);
        assert!(just(1.5 * d, 0.0) < past - 1e-3);
        assert_eq!(just(4.0 * d, 1e-6), mean(0.0, 4.0));
        assert!(just(4.0 * d, -1e-3) > mean(0.0, 4.0));
    }
}

/// Above 0, `inf` among them; and only under the two losses whose start reads
/// it, where any other loss takes the default alone.
#[test]
fn a_cut_is_above_0_and_only_for_the_losses_that_read_it() {
    for d in [f64::MIN_POSITIVE, 1.0, 1e300, f64::INFINITY] {
        for loss in [MEDIAN, TUBE] {
            Sgd::new(cut(loss, d)).unwrap();
        }
    }
    for d in [0.0, -0.0, -2.0, f64::NAN, f64::NEG_INFINITY] {
        let e = Sgd::new(cut(MEDIAN, d)).unwrap_err();
        assert!(e.contains("start_outlier_threshold must be above 0"), "{e}");
    }
    for loss in [SgdLoss::Squared, SgdLoss::Huber { delta: 1.0 }] {
        let plain = |d| SgdCfg {
            target_spread: false,
            ..cut(loss, d)
        };
        Sgd::new(plain(2.0)).unwrap();
        for d in [4.0, f64::INFINITY] {
            let e = Sgd::new(plain(d)).unwrap_err();
            assert!(e.contains("start_outlier_threshold applies only"), "{e}");
        }
    }
}

/// What a saved state says of the cut: nothing at the default, which is how
/// every state from before the setting reads, one of this schema with its rows
/// held among them; and its value otherwise, `inf` too, each going on to the
/// bit from a save at any row.
#[test]
fn a_state_without_the_cut_goes_on_at_the_default_and_one_with_it_at_its_own() {
    let r = rows(40, 11);
    let says = |b: &[u8]| b.windows(23).any(|b| b == b"start_outlier_threshold");
    for d in [2.0, 4.0, 0.5, f64::INFINITY] {
        let mut whole = Sgd::new(cut(MEDIAN, d)).unwrap();
        let mut saved = whole.clone();
        for (i, (x, y)) in r.iter().enumerate() {
            let y = Some(if i == 3 { 1e3 } else { *y });
            let p = whole.step(x, &[y], 1.0, 1.0).pred[0];
            let bytes = save(&saved);
            assert_eq!(says(&bytes), d != 2.0, "{d}");
            saved = load(&bytes);
            assert_eq!(saved.cfg.start_outlier_threshold, d);
            let q = saved.step(x, &[y], 1.0, 1.0).pred[0];
            assert_eq!(p.to_bits(), q.to_bits(), "row {i} at {d}");
        }
    }
}

/// A state whose level has rows held but whose cut is `inf` is no state this
/// build writes, and is refused.
#[test]
fn held_rows_under_an_infinite_cut_are_refused() {
    let mut m = Sgd::new(cfg(MEDIAN)).unwrap();
    for y in [1.0, 2.0, 4.0] {
        m.step(&[0.0, 0.0], &[Some(y)], 1.0, 1.0);
    }
    assert!(Sgd::restore(&m.state()).is_ok());
    m.cfg.start_outlier_threshold = f64::INFINITY;
    assert!(Sgd::restore(&m.state()).is_err());
}

/// A state saved before the step's cap keeps the rules it was saved under,
/// from its first row on.
#[test]
fn a_state_of_the_rules_before_the_cap_keeps_the_mean() {
    let mut m = Sgd::new(cfg(MEDIAN)).unwrap();
    m.legacy = true;
    for y in [0.0, 6.0, 3.0] {
        m.step(&[0.0, 0.0], &[Some(y)], 1.0, 1.0);
        assert!(!m.has_start());
    }
    assert_eq!(m.beta[0][0], 3.0);
    m.step(&[0.0, 0.0], &[Some(11.0)], 1.0, 1.0);
    assert_eq!(m.beta[0][0], 5.0, "the mean, where the centre is 4.5");
}

/// A row of weight 0 and a row with no target are not among the rows, and
/// neither moves the ones held.
#[test]
fn a_row_that_teaches_nothing_is_not_held() {
    let r = rows(40, 13);
    let mut a = Sgd::new(SgdCfg {
        standardize: false,
        ..cfg(MEDIAN)
    })
    .unwrap();
    let mut b = a.clone();
    b.step(&[1.0, 1.0], &[Some(1e6)], 1.0, 0.0);
    b.step(&[1.0, 1.0], &[None], 1.0, 1.0);
    assert!(!b.has_start());
    for (i, (x, y)) in r.iter().enumerate() {
        a.step(x, &[Some(*y)], 1.0, 1.0);
        b.step(x, &[Some(*y)], 1.0, 1.0);
        let held = b.start.clone();
        b.step(&[1.0, 1.0], &[Some(1e6)], 1.0, 0.0);
        b.step(&[1.0, 1.0], &[None], 1.0, 1.0);
        assert_eq!(b.start, held, "row {i}");
        assert_eq!(a.start, b.start, "row {i}");
        assert_eq!(a.beta, b.beta, "row {i}");
    }
}

/// A row whose step is refused leaves neither its weight in the level nor its
/// pair in the start; the row before it, whose step was taken, left both.
#[test]
fn a_refused_row_is_not_held() {
    for (l1, schedule) in [
        (0.0, LearningRate::Constant),
        (0.0, LearningRate::AdaGrad),
        (1e-3, LearningRate::AdaGrad),
    ] {
        for standardize in [false, true] {
            let mut m = Sgd::new(SgdCfg {
                standardize,
                clip_gradient: f64::INFINITY,
                l2: 10.0,
                l1,
                schedule,
                ..cfg(MEDIAN)
            })
            .unwrap();
            for (x, y) in rows(3, 1) {
                m.step(&x, &[Some(y)], 1.0, 1.0);
            }
            let (held, level) = (m.start.clone(), m.level[0]);
            m.step(&[0.5, 0.5], &[Some(1.0)], 1.0, 1.0);
            assert_ne!(m.start, held, "a taken row is held");
            assert_ne!(m.level[0], level);
            // A slope whose penalty is past the doubles, or an AdaGrad sum no
            // step can be divided by.
            match schedule {
                LearningRate::AdaGrad => m.g2[0][1] = f64::INFINITY,
                _ => m.beta[0][1] = 1e308,
            }
            let (beta, held, level) = (m.beta.clone(), m.start.clone(), m.level[0]);
            m.step(&[0.0, 0.5], &[Some(1.0)], 1.0, 1.0);
            let what = format!("{schedule:?}, l1 {l1}, standardize {standardize}");
            assert_eq!(m.beta, beta, "{what}: refused");
            assert_eq!(m.start, held, "{what}: the refused row is held");
            assert_eq!(m.level[0], level, "{what}");
        }
    }
}

/// The same once the scaler has switched the fit to the caller's units, where
/// the step is taken in the row's coordinates and mapped (`step_mapped`): for
/// a target whose first rows come after the switch.
#[test]
fn a_refused_row_is_not_held_where_the_step_is_mapped() {
    for (l1, schedule) in [
        (0.0, LearningRate::Constant),
        (0.0, LearningRate::AdaGrad),
        (1e-3, LearningRate::AdaGrad),
    ] {
        let mut m = Sgd::new(SgdCfg {
            clip_gradient: f64::INFINITY,
            l2: 10.0,
            l1,
            schedule,
            ..cfg(MEDIAN)
        })
        .unwrap();
        for (i, (x, y)) in rows(43, 1).iter().enumerate() {
            m.step(x, &[(i >= 40).then_some(*y)], 1.0, 1.0);
        }
        assert!(
            m.warmup.switched() && m.has_start(),
            "a mapped young target"
        );
        let (held, level) = (m.start.clone(), m.level[0]);
        m.step(&[0.5, 0.5], &[Some(1.0)], 1.0, 1.0);
        assert_ne!(m.start, held, "a taken row is held");
        assert_ne!(m.level[0], level);
        match schedule {
            LearningRate::AdaGrad => m.g2[0][1] = f64::INFINITY,
            _ => m.beta[0][1] = 1e308,
        }
        let (beta, held, level) = (m.beta.clone(), m.start.clone(), m.level[0]);
        m.step(&[0.0, 0.5], &[Some(1.0)], 1.0, 1.0);
        let what = format!("{schedule:?}, l1 {l1}");
        assert_eq!(m.beta, beta, "{what}: refused");
        assert_eq!(m.start, held, "{what}: the refused row is held");
        assert_eq!(m.level[0], level, "{what}");
    }
}

/// The start and the tube each leave a wild target out, and it takes both:
/// with a half-life or without, the fit ends where a clean stream's does. Held
/// to nothing (`eps_outlier_threshold` at `inf`), the spread the tube is drawn
/// in stays wide for good without a half-life, and the fit stops where the
/// start left it, though the start is right.
#[test]
fn a_wild_target_leaves_neither_the_start_nor_the_tube_off() {
    let clean = rows(3000, 7);
    let mut wild = clean.clone();
    wild[4].1 += 1e6;
    let error = |decay, eps_outlier_threshold, r: &[Row]| {
        let c = SgdCfg {
            decay,
            eps_outlier_threshold,
            ..cfg(TUBE)
        };
        late_error(c, r, 2000)
    };
    let held = crate::EPS_OUTLIER_THRESHOLD;
    let keeps = Decay::Lam(1.0);
    for decay in [Decay::Halflife(30.0), keeps] {
        let (e, quiet) = (error(decay, held, &wild), error(decay, held, &clean));
        assert!(e < quiet + 0.05, "{decay:?}: {e}, {quiet} clean");
    }
    let (e, quiet) = (
        error(keeps, f64::INFINITY, &wild),
        error(keeps, f64::INFINITY, &clean),
    );
    assert!(quiet < 0.2 && e > 3.0 * quiet, "{e}, {quiet} clean");
    // The start itself is not what is off: the mean would be 43,000 out.
    assert!(e < 3.0, "{e}");
}

/// At weights that keep growing no level settles, and past the cap the
/// lightest rows are merged: the level stays near the centre of all the rows,
/// unmerged, in units of the target's spread (here 1): 0.002 at the median and
/// 0.023 at the worst over 40 rows of 100 streams at weights growing by a
/// tenth a row, and less at faster growth.
#[test]
fn merged_rows_keep_the_level_near_the_centre_of_all() {
    for growth in [1.1f64, 1.3] {
        let mut off = Vec::new();
        for seed in 0..100 {
            let mut s = 1000 + seed;
            let mut m = Sgd::new(cfg(MEDIAN)).unwrap();
            let mut all = Vec::new();
            for i in 0..64 {
                // Six uniforms' sum, of spread 1.
                let y = (0..6).map(|_| lcg(&mut s)).sum::<f64>() / 2f64.sqrt();
                let w = growth.powi(i);
                m.step(&[0.0, 0.0], &[Some(y)], 1.0, w);
                all.push((y, w));
                if i >= HELD_ROWS_ALL && m.has_start() {
                    off.push((m.beta[0][0] - longhand(&all)).abs());
                }
            }
        }
        off.sort_by(f64::total_cmp);
        let (mid, worst) = (off[off.len() / 2], off[off.len() - 1]);
        println!("growth {growth}: {} rows, {mid}, {worst}", off.len());
        assert!(
            mid < 0.005 && worst < 0.05,
            "growth {growth}: {mid} {worst}"
        );
    }
}

/// The rows a target holds before any is merged.
const HELD_ROWS_ALL: i32 = 24;

/// The held offsets follow the intercept through every change of its
/// coordinates: a target whose first rows come after the scaler has switched
/// the fit to the caller's units, one whose start spans the switch, and
/// slopes held to a constraint. Were they values of the raw intercept, a
/// feature's level would enter them through every slope's step, so the fit
/// at features `2^10` further on would be another fit.
#[test]
fn a_features_level_does_not_enter_the_start() {
    let r = rows(120, 31);
    for bounded in [false, true] {
        for first in [0usize, 15, 40] {
            let c = SgdCfg {
                learning_rate: 0.2,
                constraint: bounded.then(|| Constraint {
                    lo: vec![-0.1, -0.1],
                    hi: vec![0.6, 0.6],
                    sum: None,
                }),
                ..cfg(MEDIAN)
            };
            let mut near = Sgd::new(c.clone()).unwrap();
            let mut far = Sgd::new(c).unwrap();
            let mut young_after_switch = 0;
            for (i, (x, y)) in r.iter().enumerate() {
                let y = (i >= first).then_some(if i % 7 == 3 { y + 1e3 } else { *y });
                let a = near.step(x, &[y], 1.0, 1.0).pred[0];
                let b = far
                    .step(&[x[0] + 1024.0, x[1] - 2048.0], &[y], 1.0, 1.0)
                    .pred[0];
                assert!(
                    (a - b).abs() < 1e-7,
                    "first {first}, bounded {bounded}, row {i}: {a} {b}"
                );
                young_after_switch += usize::from(near.has_start() && near.warmup.switched());
            }
            assert_eq!(young_after_switch > 0, first > 0, "first {first}");
        }
    }
}

/// A row learned late counts in the start at its own weight, as it counted
/// in the mean: handed at `w · λ^a` with its age, it is held at `w`.
#[test]
fn a_late_row_is_held_at_its_own_weight() {
    let lam = Decay::Halflife(30.0).factor(12.0);
    let mut late = Sgd::new(cfg(MEDIAN)).unwrap();
    let mut on_time = late.clone();
    for (i, (_, y)) in rows(15, 17).iter().enumerate() {
        let w = 1.0 + (i % 3) as f64;
        on_time.step(&[0.0, 0.0], &[Some(*y)], 1.0, w);
        if i % 4 == 2 {
            late.hold_row_age(lam, 12.0);
            late.step(&[0.0, 0.0], &[Some(*y)], 1.0, w * lam);
        } else {
            late.step(&[0.0, 0.0], &[Some(*y)], 1.0, w);
        }
        let (a, b) = (late.beta[0][0], on_time.beta[0][0]);
        assert!((a - b).abs() < 1e-12, "row {i}: {a} {b}");
    }
}

/// Weights times a power of two are the same rows, to the bit, and two
/// targets keep their own starts.
#[test]
fn the_start_reads_no_unit_of_weight_and_each_target_its_own() {
    let two = SgdCfg {
        n_targets: 2,
        ..cfg(TUBE)
    };
    let mut a = Sgd::new(two.clone()).unwrap();
    let mut b = Sgd::new(two).unwrap();
    let mut one = Sgd::new(cfg(TUBE)).unwrap();
    for (i, (x, y)) in rows(50, 41).iter().enumerate() {
        let w = 1.0 + (i % 5) as f64;
        let other = (i % 2 == 0).then_some(-3.0 * y);
        let p = a.step(x, &[Some(*y), other], 1.0, w).pred.clone();
        let q = b.step(x, &[Some(*y), other], 1.0, 1024.0 * w).pred.clone();
        let o = one.step(x, &[Some(*y)], 1.0, w).pred[0];
        for (p, q) in p.iter().zip(&q) {
            assert_eq!(p.to_bits(), q.to_bits(), "row {i}");
        }
        assert_eq!(p[0].to_bits(), o.to_bits(), "row {i}");
    }
    assert!(a.level.iter().any(|l| l.done));
}

/// The bytes a young level's rows add are counted before they are held and
/// while they are, so what a fresh model is counted at is never passed; a
/// model whose settings keep no start, or whose levels have settled, counts
/// none.
#[test]
fn the_rows_bytes_are_counted() {
    let size = |m: &Sgd| crate::encoded_len::encoded_len_bound(m);
    let c = SgdCfg {
        n_targets: 2,
        ..cfg(MEDIAN)
    };
    let mut m = Sgd::new(c).unwrap();
    let most = size(&m) + m.unsolved_fit_bytes();
    assert_eq!(m.grown_bytes(), Some(0));
    let mut w = 1.0;
    for (i, (x, y)) in rows(40, 2).iter().enumerate() {
        // The first target's weights grow, so its level never settles.
        m.step(x, &[Some(*y), (i >= 10).then_some(*y)], 1.0, w);
        w *= 1.5;
        assert!(size(&m) <= most, "row {i}: {} of {most}", size(&m));
        assert!(size(&m) + m.unsolved_fit_bytes() <= most, "row {i}");
    }
    let held: u64 = m
        .start
        .iter()
        .map(crate::encoded_len::encoded_len_bound)
        .sum();
    assert_eq!(m.grown_bytes(), Some(held));
    // Both at the cap: 24 pairs of two doubles, a header a pair and one more.
    assert_eq!(held, 2 * (5 + 24 * (5 + 2 * 9)));
    // A squared loss keeps none and counts none.
    let sq = |loss| {
        let m = Sgd::new(cfg(loss)).unwrap();
        (m.start.len(), m.unsolved_fit_bytes())
    };
    let ((none, plain), (one, more)) = (sq(SgdLoss::Squared), sq(MEDIAN));
    assert_eq!((none, one), (0, 1));
    assert!(more >= plain + 5 + 24 * 23, "{more} {plain}");
}

/// The bytes a level's rows have yet to add, target by target: all 24 pairs
/// before a first row, those not yet held part way, and none once the level
/// is settled, for one that began under the mean, as a state without the rows
/// does, or under the rules before the step's cap.
#[test]
fn the_rows_bytes_yet_to_come_are_those_of_the_levels_still_to_start() {
    // A pair: its header and two doubles; and a target's 24 with theirs.
    let pair = 5 + 2 * 9;
    let all = 5 + 24 * pair;
    // The field's name, and a list of two targets that hold nothing.
    let field = (5 + 5) + (5 + 2 * 5);
    let mut m = Sgd::new(SgdCfg {
        n_targets: 2,
        ..cfg(MEDIAN)
    })
    .unwrap();
    assert_eq!(m.unheld_start_bytes(), 2 * all + field);
    let legacy = |m: &Sgd| {
        let mut old = m.clone();
        old.legacy = true;
        old.start.fill(Start::default());
        old.unheld_start_bytes()
    };
    assert_eq!(legacy(&m), 0);
    // The second target's first row is the 31st.
    for (i, (x, y)) in rows(60, 3).iter().enumerate() {
        m.step(x, &[Some(*y), (i >= 30).then_some(*y)], 1.0, 1.0);
        // The pairs a target has yet to take `n` rows into its stream: its
        // level settles on the 24th and holds none from there.
        let due = |n: u64| if (1..24).contains(&n) { 24 - n } else { 0 } * pair;
        let (n, k) = (i as u64 + 1, (i as u64 + 1).saturating_sub(30));
        let second = if k == 0 { all } else { due(k) };
        let held = (1..24).contains(&n) || (1..24).contains(&k);
        let name = if held || second == 0 { 0 } else { field };
        assert_eq!(m.unheld_start_bytes(), due(n) + second + name, "row {i}");
        assert_eq!(legacy(&m), 0, "row {i}");
        let mut mean = m.clone();
        mean.start.fill(Start::default());
        let young = if k == 0 { all + field } else { 0 };
        assert_eq!(mean.unheld_start_bytes(), young, "row {i}");
    }
    assert!(m.level.iter().all(|l| l.done));
}

/// A state whose start is one no stream writes is refused in the words a
/// damaged state gets.
#[test]
fn a_start_no_stream_writes_is_refused() {
    let mut m = Sgd::new(cfg(MEDIAN)).unwrap();
    for (x, y) in rows(5, 1) {
        m.step(&x, &[Some(y)], 1.0, 1.0);
    }
    assert!(m.check_loaded().is_ok());
    type Damage = (&'static str, fn(&mut Sgd));
    let damage: [Damage; 6] = [
        ("settled", |m| m.level[0].done = true),
        ("no weight", |m| m.level[0] = Level::default()),
        ("old rules", |m| m.legacy = true),
        ("a loss with no start", |m| m.cfg.loss = SgdLoss::Squared),
        ("two starts for one target", |m| {
            m.start.push(Start::default())
        }),
        ("rows out of order", |m| {
            let b = rmp_serde::to_vec(&[(2.0, 1.0), (1.0, 1.0)]).unwrap();
            m.start[0] = rmp_serde::from_slice(&b).unwrap();
        }),
    ];
    for (what, f) in damage {
        let mut bad = m.clone();
        f(&mut bad);
        let e = bad.check_loaded().expect_err(what).to_string();
        assert!(e.contains("target's level"), "{what}: {e}");
    }
}
