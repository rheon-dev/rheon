//! PLAN 635 (review 2026-12-05, THY-08): each target of a multi-target
//! `glm` is its single-target twin, to the bit. A target's fit is read from
//! its own rows: its penalty from the mean squares of the rows that teach
//! it, so a row that teaches only the other targets moves nothing of it
//! (hard rule 9). With one mean square shared by the targets, a row with
//! target 1 null re-solved target 1's fit at the penalty the other
//! targets' rows set: on the review's stream its slope moved by +2% a null
//! row, past the truth.

use super::*;

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn normal(s: &mut u64) -> f64 {
    let (u, v) = (lcg(s), lcg(s));
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

/// A Poisson draw by inversion (Knuth), for the small means here.
fn poisson(s: &mut u64, mu: f64) -> f64 {
    let l = (-mu).exp();
    let (mut k, mut p) = (0.0, 1.0);
    loop {
        p *= lcg(s);
        if p <= l {
            return k;
        }
        k += 1.0;
    }
}

/// One row: features, a target each (null where it is missing), the clock
/// step and the weight.
type Row = (Vec<f64>, Vec<Option<f64>>, f64, f64);

/// `n` rows of two features and three targets of `family`, each at a mean
/// of its own on the features in their unit scale. The features' scale
/// moves by stretches (100 on rows 0-29, 10 on 60-74, 1 elsewhere), and
/// so does which targets each row carries: target 1 is null on rows 0-29,
/// 60-74 and 120-139, target 2 on 40-89; every target is null on each
/// row `i % 17 == 9`. Every ninth row has weight 0, some weigh 2.5 or 0.4,
/// and every 23rd steps the clock by 5.
fn stream(family: GlmFamily, n: usize, seed: u64) -> Vec<Row> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 635;
    (0..n)
        .map(|i| {
            let scale = match i {
                0..30 => 100.0,
                60..75 => 10.0,
                _ => 1.0,
            };
            let z: Vec<f64> = (0..2).map(|_| normal(&mut s)).collect();
            let x: Vec<f64> = z.iter().map(|v| v * scale).collect();
            let present = |j: usize| {
                i % 17 != 9
                    && match j {
                        1 => !matches!(i, 0..30 | 60..75 | 120..140),
                        2 => !matches!(i, 40..90),
                        _ => true,
                    }
            };
            let y = (0..3)
                .map(|j| {
                    let eta = 0.3 + 0.1 * j as f64 + 0.5 * z[0] - (0.2 + 0.1 * j as f64) * z[1];
                    let mu = eta.exp();
                    let v = match family {
                        GlmFamily::Poisson | GlmFamily::NegativeBinomial => poisson(&mut s, mu),
                        GlmFamily::Gamma | GlmFamily::Tweedie => {
                            -0.5 * mu * (lcg(&mut s).ln() + lcg(&mut s).ln())
                        }
                        GlmFamily::Binomial => f64::from(lcg(&mut s) < mu / (1.0 + mu)),
                    };
                    present(j).then_some(v)
                })
                .collect();
            let d = if i % 23 == 13 { 5.0 } else { 1.0 };
            let w = match i % 9 {
                4 => 0.0,
                2 => 2.5,
                6 => 0.4,
                _ => 1.0,
            };
            (x, y, d, w)
        })
        .collect()
}

fn base(family: GlmFamily, link: GlmLink) -> GlmCfg {
    GlmCfg {
        n_features: 2,
        n_targets: 3,
        fit_intercept: true,
        decay: Decay::Lam(1.0),
        family,
        link,
        var_power: 1.5,
        ridge: 1.0,
        min_weight: 0.0,
        refit_rows: 0,
        refit_clock: None,
        max_step: f64::INFINITY,
        max_state_bytes: None,
        adaptive_refit: false,
        standardize: None,
        solve_every: None,
        max_rows_between_solves: None,
        dispersion_confidence: 0.95,
        max_se: 1.0,
        emit_se_eta: false,
        se_gate: Default::default(),
        offset: false,
        exposure: false,
    }
}

/// The settings the twins are held under: every path a row's step takes
/// (the Fisher step re-solved at the row's penalty, the exact step under
/// the power and inverse links, the level before it is identified) after
/// each kind of refit, with and without decay.
fn settings() -> Vec<(&'static str, GlmCfg)> {
    let poisson = base(GlmFamily::Poisson, GlmLink::Log);
    let gamma = base(GlmFamily::Gamma, GlmLink::Log);
    vec![
        (
            "poisson, 25 rows",
            GlmCfg {
                refit_rows: 25,
                ..poisson.clone()
            },
        ),
        (
            "poisson, adaptive, decay",
            GlmCfg {
                adaptive_refit: true,
                decay: Decay::Halflife(40.0),
                ..poisson.clone()
            },
        ),
        (
            "poisson, span",
            GlmCfg {
                refit_clock: Some(30.0),
                ..poisson.clone()
            },
        ),
        (
            "gamma, level, decay",
            GlmCfg {
                max_step: 1.0,
                decay: Decay::Halflife(60.0),
                ..gamma.clone()
            },
        ),
        (
            "gamma, 20 rows, no intercept",
            GlmCfg {
                refit_rows: 20,
                fit_intercept: false,
                ..gamma.clone()
            },
        ),
        (
            "binomial, 20 rows, decay",
            GlmCfg {
                refit_rows: 20,
                decay: Decay::Halflife(50.0),
                ..base(GlmFamily::Binomial, GlmLink::Logit)
            },
        ),
        (
            "tweedie power, 20 rows",
            GlmCfg {
                refit_rows: 20,
                ..base(GlmFamily::Tweedie, GlmLink::Power)
            },
        ),
        (
            "gamma inverse, adaptive",
            GlmCfg {
                adaptive_refit: true,
                ..base(GlmFamily::Gamma, GlmLink::Inverse)
            },
        ),
    ]
}

fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan())
}

/// Each target's predictions and coefficients, row by row, are its
/// single-target twin's to the bit: the twin fed the same rows with that
/// target alone (a row where it is null steps the twin's clock and teaches
/// it nothing).
#[test]
fn each_target_is_its_single_target_twin_to_the_bit() {
    for (what, c) in settings() {
        for seed in 1..=3u64 {
            let fam = c.family();
            let rows = stream(c.family, 220, seed);
            let mut multi = Glm::new(c.clone()).unwrap();
            let mut twins: Vec<Glm> = (0..3)
                .map(|_| {
                    Glm::new(GlmCfg {
                        n_targets: 1,
                        ..c.clone()
                    })
                    .unwrap()
                })
                .collect();
            for (i, (x, y, d, w)) in rows.iter().enumerate() {
                // A target outside the family's support teaches nothing in
                // either model; the stream holds none.
                assert!(y.iter().flatten().all(|&t| fam.takes(t)));
                let got = multi.step(x, y, *d, *w);
                for (j, twin) in twins.iter_mut().enumerate() {
                    let want = twin.step(x, &[y[j]], *d, *w);
                    assert!(
                        same(got.pred[j], want.pred[0]),
                        "{what}, seed {seed}, row {i}, target {j}: pred {} vs its twin's {}",
                        got.pred[j],
                        want.pred[0]
                    );
                    let (a, b) = (&multi.beta[j], &twin.beta[0]);
                    assert!(
                        a.iter().zip(b).all(|(p, q)| same(*p, *q)),
                        "{what}, seed {seed}, row {i}, target {j}: {a:?} vs its twin's {b:?}"
                    );
                }
            }
        }
    }
}

/// The review's case, read as a user would see it: two Poisson targets,
/// the second null while the feature is `±100`, then both present at
/// `±1` until the refit at 25 rows; on the next rows, where the second is
/// null again, its coefficients do not move at all, where the shared mean
/// square moved its slope `0.4885`, `0.4980`, `0.5075` (+2% a row, past the
/// truth of 0.5).
#[test]
fn a_null_target_row_moves_nothing_of_that_target() {
    let c = GlmCfg {
        n_features: 1,
        n_targets: 2,
        refit_rows: 25,
        ..base(GlmFamily::Poisson, GlmLink::Log)
    };
    let mut m = Glm::new(c).unwrap();
    let sign = |i: usize| if i % 2 == 1 { 1.0 } else { -1.0 };
    for i in 0..25 {
        m.step(&[100.0 * sign(i)], &[Some(2.0), None], 1.0, 1.0);
    }
    for i in 0..25 {
        let x = sign(i);
        m.step(&[x], &[Some(2.0), Some((0.5 * x).exp())], 1.0, 1.0);
    }
    assert!(m.refit[1].done);
    let fitted = m.beta[1].clone();
    for i in 0..3 {
        m.step(&[sign(i)], &[Some(2.0), None], 1.0, 1.0);
        assert_eq!(m.beta[1], fitted, "null row {i}");
    }
}

/// The fixed-count refit hands over `G` at its fit with no curvature from
/// a row the link clips there, as the fit's own objective has none (review
/// 2026-12-05, THY-08 (2)). A Poisson stream at `x = 0` of 1, at `x = 1`
/// of `e²⁰`, and one row at `x = 2` of `1e14`, whose `η` at the fit, near
/// 40, is past the clip, where its score is 0: `G` is the sum over the
/// other rows of `v W x̃x̃'`, where the row past the clip added `e³⁰ x̃x̃'`,
/// `1.07e13` times its features' products.
#[test]
fn the_refits_gram_gives_a_clipped_row_no_curvature() {
    let c = GlmCfg {
        n_features: 1,
        n_targets: 1,
        refit_rows: 21,
        ..base(GlmFamily::Poisson, GlmLink::Log)
    };
    let mut rows: Vec<(f64, f64)> = (0..10).map(|_| (0.0, 1.0)).collect();
    rows.extend((0..10).map(|_| (1.0, 20f64.exp())));
    rows.push((2.0, 1e14));
    let mut m = Glm::new(c.clone()).unwrap();
    for (x, y) in &rows {
        m.step(&[*x], &[Some(*y)], 1.0, 1.0);
    }
    assert!(m.refit[0].done && !m.refit[0].failed);
    let b = &m.beta[0];
    let fam = c.family();
    let mut want = [0.0; 3];
    let mut clipped = 0;
    for (x, y) in &rows {
        let eta = b[0] + b[1] * x;
        let wk = fam.working(eta, *y).unwrap();
        if wk.eta != eta {
            clipped += 1;
            continue;
        }
        for (g, v) in want.iter_mut().zip([1.0, *x, x * x]) {
            *g += wk.w * v;
        }
    }
    assert_eq!(clipped, 1, "the row at x = 2 is past the clip at {b:?}");
    for (got, want) in m.gram[0].iter().zip(want) {
        assert!(
            (got - want).abs() <= 1e-12 * want.abs(),
            "{:?} vs {want:?}",
            m.gram[0]
        );
    }
}

/// Schema 72's loader: a multi-target state that holds one set of mean
/// squares and one weight, as 72 wrote, loads with them copied to each
/// target, its file's weight a number; at a later schema that form is no
/// state this build writes, and is refused. A model of one target writes
/// its weight as a number, as 72 did.
#[test]
fn a_shared_scale_of_schema_72_is_each_targets() {
    let c = base(GlmFamily::Poisson, GlmLink::Log);
    let mut m = Glm::new(c.clone()).unwrap();
    for (x, y, d, w) in stream(c.family, 40, 4) {
        m.step(&x, &y, d, w);
    }
    let mut shared = m.clone();
    shared.x_square.truncate(2);
    shared.x_weight.truncate(1);
    let file = |schema: u32| -> Vec<u8> {
        let mut s = shared.state();
        s.schema_version = schema;
        rmp_serde::to_vec_named(&s).unwrap()
    };
    let read = |b: &[u8]| Glm::restore(&rmp_serde::from_slice(b).unwrap());
    let loaded = read(&file(72)).unwrap();
    assert_eq!(loaded.x_square, shared.x_square.repeat(3));
    assert_eq!(loaded.x_weight, vec![shared.x_weight[0]; 3]);
    assert!(read(&file(crate::SCHEMA_VERSION)).is_err());
    let own = rmp_serde::to_vec_named(&m.state()).unwrap();
    assert_eq!(read(&own).unwrap(), m);
    let one = Glm::new(GlmCfg { n_targets: 1, ..c }).unwrap();
    let bytes = rmp_serde::to_vec_named(&one.state()).unwrap();
    let v = rmpv::decode::read_value(&mut bytes.as_slice()).unwrap();
    let field = |v: &rmpv::Value, key: &str| -> rmpv::Value {
        v.as_map()
            .and_then(|m| m.iter().find(|(k, _)| k.as_str() == Some(key)))
            .map(|(_, v)| v.clone())
            .unwrap_or_else(|| panic!("no {key}"))
    };
    let weight = field(&field(&field(&v, "model"), "Glm"), "x_weight");
    assert!(weight.is_f64(), "{weight:?}");
}

/// A row that takes no step into a target's mean squares (no weight) still
/// ages the weight they are held at, by the row's decay.
#[test]
fn a_row_without_weight_ages_the_weight_of_the_mean_squares() {
    let c = base(GlmFamily::Poisson, GlmLink::Log);
    let mut m = Glm::new(c.clone()).unwrap();
    for (x, y, d, w) in stream(c.family, 20, 7) {
        m.step(&x, &y, d, w);
    }
    let j = (0..m.x_weight.len())
        .find(|&j| m.x_weight[j] > 0.0)
        .expect("a target that learned");
    let (before, squares) = (m.x_weight[j], m.x_square.clone());
    m.learn_scales(j, &[1.0, 2.0], 0.25, 0.0, false, None);
    assert_eq!(m.x_weight[j], before * 0.25);
    assert_eq!(m.x_square, squares, "no mean square moves");
    m.learn_scales(j, &[f64::NAN, 2.0], 0.5, 3.0, false, None);
    assert_eq!(
        m.x_weight[j],
        before * 0.125,
        "a feature that is not finite is no row"
    );
}

/// A weight that is neither a number nor a list is refused in the words of
/// what a state file holds there.
#[test]
fn a_saved_weight_that_is_neither_a_number_nor_a_list_is_refused_by_name() {
    let c = base(GlmFamily::Poisson, GlmLink::Log);
    let m = Glm::new(GlmCfg { n_targets: 1, ..c }).unwrap();
    let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
    let mut v = rmpv::decode::read_value(&mut bytes.as_slice()).unwrap();
    fn set(v: &mut rmpv::Value, key: &str, to: &rmpv::Value) -> bool {
        match v {
            rmpv::Value::Map(entries) => entries.iter_mut().any(|(k, val)| {
                if k.as_str() == Some(key) {
                    *val = to.clone();
                    true
                } else {
                    set(val, key, to)
                }
            }),
            _ => false,
        }
    }
    assert!(set(&mut v, "x_weight", &rmpv::Value::from("seven")));
    let mut out = Vec::new();
    rmpv::encode::write_value(&mut out, &v).unwrap();
    let err = rmp_serde::from_slice::<crate::State>(&out)
        .unwrap_err()
        .to_string();
    assert!(err.contains("a weight, or a list of one a target"), "{err}");
}
