//! What a model says of itself, and the row's parts as their definitions.

use super::tests::rows;
use super::*;
use crate::OnlineModel;

fn cfg(k: usize, c: usize) -> MultinomialCfg {
    MultinomialCfg {
        n_features: k,
        n_classes: c,
        ..MultinomialCfg::default()
    }
}

fn truth3() -> Vec<Vec<f64>> {
    vec![
        vec![0.5, 1.0, -0.5],
        vec![-0.3, -1.0, 0.8],
        vec![-0.2, 0.0, -0.3],
    ]
}

/// The settings, weights and coefficients as the model holds them: the
/// weight of every row before the next, the weight of the rows that carried
/// a class, each class's, and the one label's coefficients.
#[test]
fn a_model_says_its_settings_weights_and_coefficients() {
    let c = cfg(2, 3);
    let mut m = Multinomial::new(c.clone()).unwrap();
    assert_eq!(m.cfg(), &c);
    assert_eq!((m.n_eff(), m.labeled_weight()), (0.0, 0.0));
    assert_eq!(m.class_weights(), &[0.0; 3]);
    assert!(!m.started() && !m.reports());
    let data = rows(5, 700, &truth3());
    let (mut all, mut labeled, mut each) = (0.0, 0.0, [0.0; 3]);
    for (i, (x, y)) in data.iter().enumerate() {
        let w = 1.0 + (i % 4) as f64 * 0.5;
        let label = (i % 5 != 0).then_some(*y as f64);
        m.step(x, &[label], 1.0, w);
        all += w;
        if label.is_some() {
            labeled += w;
            each[*y] += w;
        }
        assert_eq!(m.n_eff(), all, "row {i}");
        assert_eq!(m.labeled_weight(), labeled, "row {i}");
    }
    assert_eq!(m.class_weights(), &each);
    assert!(m.started() && m.reports());
    assert_eq!(m.coefficients(), vec![m.params().to_vec()]);
    assert_eq!(m.params().len(), 9);
    assert!(m.params().iter().any(|&b| b != 0.0));
}

/// The coefficients are written only for the one label, into a slice of
/// their length; anything else leaves it as it was.
#[test]
fn coefficients_go_only_where_they_fit() {
    let mut m = Multinomial::new(cfg(2, 3)).unwrap();
    for (x, y) in rows(5, 200, &truth3()) {
        m.step(&x, &[Some(y as f64)], 1.0, 1.0);
    }
    let mut row = vec![7.0; 9];
    assert!(m.coefficient_row_into(0, &mut row));
    assert_eq!(row, m.params());
    for (j, len) in [(1, 9), (0, 8), (0, 10), (1, 8)] {
        let mut row = vec![7.0; len];
        assert!(!m.coefficient_row_into(j, &mut row), "{j} {len}");
        assert_eq!(row, vec![7.0; len], "{j} {len}");
    }
}

/// A label is a class index: nothing for a null, a NaN, a negative or a
/// fraction, or past the last class.
#[test]
fn a_label_is_a_class_index() {
    let m = Multinomial::new(cfg(2, 3)).unwrap();
    for (y, want) in [
        (Some(0.0), Some(0)),
        (Some(2.0), Some(2)),
        (Some(-0.0), Some(0)),
        (Some(3.0), None),
        (Some(-1.0), None),
        (Some(1.5), None),
        (Some(f64::NAN), None),
        (None, None),
    ] {
        assert_eq!(m.label(&[y]), want, "{y:?}");
    }
    assert_eq!(m.label(&[]), None);
}

/// A row is its features then its offsets, one a class; a short row gives
/// what it has.
#[test]
fn a_row_splits_into_features_and_offsets() {
    let plain = cfg(2, 3);
    let offset = MultinomialCfg {
        offset: true,
        ..cfg(2, 3)
    };
    let x = [1.0, 2.0, 3.0, 4.0, 5.0];
    assert_eq!(split(&plain, &x), (&x[..2], &[][..]));
    assert_eq!(split(&offset, &x), (&x[..2], &x[2..5]));
    assert_eq!(split(&offset, &x[..3]), (&x[..2], &x[2..3]));
    assert_eq!(split(&offset, &x[..1]), (&x[..1], &[][..]));
    assert_eq!(split(&plain, &[]), (&[][..], &[][..]));
}

/// The batch fit's preconditioner scale is `(C − 1)/C`.
#[test]
fn the_preconditioners_scale_is_c_less_one_over_c() {
    for c in [2usize, 3, 7] {
        assert_eq!(cfg(1, c).s_cut(), (c - 1) as f64 / c as f64);
    }
}

/// The prior weighs `R` rows of the weights' own size, the ridge's diagonal
/// `R u` times each feature's spread, held over `10⁻⁶` of its mean square,
/// or 1 for a feature that is all 0.
#[test]
fn the_priors_weight_and_ridge() {
    let c = MultinomialCfg {
        ridge: 0.5,
        ..cfg(3, 3)
    };
    assert_eq!(Multinomial::prior_rows(&c, 4.0), 2.0);
    let mut out = vec![9.0];
    let (mean, spread) = ([2.0, 3.0, 0.0], [4.0, 0.0, 0.0]);
    Multinomial::ridge_into(&c, 4.0, &mean, &spread, &mut out);
    let want = [2.0 * 4.0, 2.0 * 1e-6 * 9.0, 2.0 * 1.0];
    assert_eq!(out.len(), 3);
    for (a, b) in out.iter().zip(want) {
        assert!((a - b).abs() < 1e-12 * b, "{a} {b}");
    }
    // A spread just past the floor is its own.
    let mut out = Vec::new();
    Multinomial::ridge_into(&c, 1.0, &[1000.0], &[2.0], &mut out);
    assert_eq!(out, [0.5 * 2.0]);
    Multinomial::ridge_into(&c, 1.0, &[1000.0], &[0.5], &mut out);
    assert!(
        (out[0] - 0.5 * 1e-6 * 1_000_000.5).abs() < 1e-12,
        "{}",
        out[0]
    );
}

/// The top-up `κ_c = max(scale R u/C − m_c, 0)`: what a class holds less
/// than its share of the prior.
#[test]
fn the_top_up_is_what_a_class_lacks() {
    let c = MultinomialCfg {
        ridge: 6.0,
        ..cfg(2, 3)
    };
    let mut out = vec![9.0];
    Multinomial::kappa_into(&c, 2.0, 0.5, &[0.0, 1.5, 7.0], &mut out);
    // scale R u / C = 0.5 · 6 · 2 / 3 = 2.
    assert_eq!(out, [2.0, 0.5, 0.0]);
}

/// The moments are the learned rows' weighted mean and spread about it, the
/// offsets' their weighted mean.
#[test]
fn the_moments_are_the_weighted_mean_and_spread() {
    let mut m = Multinomial::new(MultinomialCfg {
        offset: true,
        ..cfg(2, 2)
    })
    .unwrap();
    let data = [
        ([1.0, -2.0], [0.5, 1.0], 1.0),
        ([3.0, 4.0], [1.5, -1.0], 3.0),
        ([-2.0, 0.5], [0.0, 2.0], 0.5),
    ];
    let mut held = 0.0;
    for (x, o, w) in data {
        m.learn_moments(&x, &o, held, w);
        held += w;
    }
    let total: f64 = data.iter().map(|d| d.2).sum();
    for i in 0..2 {
        let mean = data.iter().map(|d| d.2 * d.0[i]).sum::<f64>() / total;
        let var = data
            .iter()
            .map(|d| d.2 * (d.0[i] - mean).powi(2))
            .sum::<f64>()
            / total;
        let off = data.iter().map(|d| d.2 * d.1[i]).sum::<f64>() / total;
        assert!((m.mean[i] - mean).abs() < 1e-14, "mean {i}");
        assert!((m.spread[i] - var).abs() < 1e-13, "spread {i}");
        assert!((m.mean[2 + i] - off).abs() < 1e-14, "offset {i}");
    }
}

/// A buffered row weighs its own weight times the decay since it came.
#[test]
fn a_buffered_row_weighs_its_decayed_weight() {
    let mut m = Multinomial::new(cfg(1, 2)).unwrap();
    // Rows of one feature, the class, the weight and the decay at arrival.
    m.start.rows = vec![0.1, 0.0, 2.0, 1.0, 0.2, 1.0, 3.0, 0.5];
    m.start.decay = 0.25;
    assert_eq!(m.buffer_weights(), [2.0 * 0.25, 3.0 * 0.5]);
    assert_eq!(m.buffered(), 2);
    assert_eq!(m.buffer_bytes(), 8 * 8);
    m.start.frozen = 1;
    m.start.frozen_info = vec![0.0; 3];
    m.start.frozen_score = vec![0.0; 2];
    assert_eq!(m.buffer_bytes(), 8 * (8 + 3 + 2));
}

/// The weights' own size is that of the weights the rows came with.
#[test]
fn the_weights_own_size_follows_them() {
    let mut m = Multinomial::new(cfg(2, 3)).unwrap();
    assert_eq!(m.unit(), 1.0);
    for (x, y) in rows(5, 50, &truth3()) {
        m.step(&x, &[Some(y as f64)], 1.0, 32.0);
    }
    assert_eq!(m.unit(), 32.0);
}

/// Where classes tie, the most probable is the first of them.
#[test]
fn a_tie_is_the_first_class() {
    let mut m = Multinomial::new(MultinomialCfg {
        max_se: f64::INFINITY,
        ..cfg(2, 3)
    })
    .unwrap();
    m.start.installed = true;
    let out = m.predict(&[0.3, 0.4], 1.0);
    assert_eq!(out.pred[0], 0.0);
    for c in 1..4 {
        assert!((out.pred[c] - 1.0 / 3.0).abs() < 1e-15, "{:?}", out.pred);
    }
}

/// The model's answers to the bank: the labeled weight it holds for the
/// target, and the Kish floor's switch.
#[test]
fn the_model_answers_for_the_bank() {
    let mut m = Multinomial::new(cfg(2, 3)).unwrap();
    for (x, y) in rows(5, 60, &truth3()) {
        m.step(&x, &[Some(y as f64)], 1.0, 2.0);
    }
    let mut out = vec![0.0];
    assert!(m.target_n_eff_into(&mut out));
    assert_eq!(out, [120.0]);
    assert!(!m.min_weight_kish());
    m.set_min_weight_kish(true);
    assert!(m.min_weight_kish());
}

/// The keys a settings' value is saved under.
fn keys(c: &MultinomialCfg) -> Vec<String> {
    let bytes = rmp_serde::to_vec_named(c).unwrap();
    let map = rmpv::decode::read_value(&mut bytes.as_slice()).unwrap();
    map.as_map()
        .unwrap()
        .iter()
        .map(|(k, _)| k.as_str().unwrap().to_owned())
        .collect()
}

/// A setting at its default is not written; away from it, it is, and loads
/// as it was.
#[test]
fn settings_at_their_defaults_are_not_written() {
    let plain = cfg(2, 3);
    for field in ["fit_intercept", "max_se", "offset"] {
        assert!(!keys(&plain).iter().any(|k| k == field), "{field}");
    }
    let other = MultinomialCfg {
        fit_intercept: false,
        max_se: 0.25,
        offset: true,
        ..cfg(2, 3)
    };
    for field in ["fit_intercept", "max_se", "offset"] {
        assert!(keys(&other).iter().any(|k| k == field), "{field}");
    }
    for c in [plain, other] {
        let bytes = rmp_serde::to_vec_named(&c).unwrap();
        assert_eq!(rmp_serde::from_slice::<MultinomialCfg>(&bytes).unwrap(), c);
    }
}
