//! Columns of linear models that disagree are refused.

use super::super::{LeafLinearCfg, LeafLinearKind, RegLeafPrediction};
use super::*;

fn grown(kind: LeafLinearKind) -> LeafLinear {
    let cfg = LeafLinearCfg {
        kind,
        ..LeafLinearCfg::default()
    };
    let mut m = LeafLinear::new(2, &cfg);
    for i in 0..5 {
        let x = [f64::from(i), f64::from(i % 3)];
        m.update(
            &x,
            f64::from(i),
            1.0,
            0.5,
            i > 0,
            RegLeafPrediction::Adaptive,
            &cfg,
        );
    }
    m
}

/// Every column of the shared fields and of each family must hold one entry a
/// model of its kind, and a family code must be known.
#[test]
fn a_column_of_another_length_is_refused() {
    let (p, r) = (
        grown(LeafLinearKind::Perceptron),
        grown(LeafLinearKind::Ridge),
    );
    let both = || {
        let mut c = LinearCols::default();
        c.push(Some(&p));
        c.push(Some(&r));
        c.push(None);
        c
    };
    assert_eq!(both().len(), 3);
    assert_eq!(
        both().read().unwrap(),
        [Some(p.clone()), Some(r.clone()), None]
    );
    let breaks: [fn(&mut LinearCols); 24] = [
        |c| {
            c.fmse_mean.pop();
        },
        |c| {
            c.fmse_model.pop();
        },
        |c| {
            c.resid.n.pop();
        },
        |c| {
            c.resid_w2.pop();
        },
        |c| {
            c.perceptron.w_sum.pop();
        },
        |c| {
            c.perceptron.bias.pop();
        },
        |c| {
            c.perceptron.weights_len.pop();
        },
        |c| {
            c.perceptron.x_mean_len.pop();
        },
        |c| {
            c.perceptron.x_s_len.pop();
        },
        |c| {
            c.perceptron.y_mean.pop();
        },
        |c| {
            c.perceptron.y_s.pop();
        },
        |c| {
            c.ridge.w_sum.pop();
        },
        |c| {
            c.ridge.y_mean.pop();
        },
        |c| {
            c.ridge.x_mean_len.pop();
        },
        |c| {
            c.ridge.c_xx_len.pop();
        },
        |c| {
            c.ridge.c_xy_len.pop();
        },
        |c| {
            c.ridge.intercept.pop();
        },
        |c| {
            c.ridge.coef_len.pop();
        },
        |c| {
            c.ridge.prior_coef_len.pop();
        },
        |c| {
            c.perceptron.weights.pop();
        },
        |c| {
            c.perceptron.x_mean.pop();
        },
        |c| {
            c.ridge.c_xx.pop();
        },
        |c| {
            c.ridge.coef.pop();
        },
        |c| c.kind[1] = Some(3),
    ];
    for (i, change) in breaks.iter().enumerate() {
        let mut bad = both();
        change(&mut bad);
        assert!(bad.read().is_err(), "{i}");
    }
}

/// Each model reads its own entry of its family's columns.
#[test]
fn two_models_of_a_family_read_their_own_entries() {
    let other = |kind| {
        let cfg = LeafLinearCfg {
            kind,
            ..LeafLinearCfg::default()
        };
        let mut m = grown(kind);
        m.update(
            &[7.0, -2.0],
            40.0,
            3.0,
            0.5,
            true,
            RegLeafPrediction::Adaptive,
            &cfg,
        );
        m
    };
    let models = [
        Some(grown(LeafLinearKind::Ridge)),
        Some(grown(LeafLinearKind::Perceptron)),
        Some(other(LeafLinearKind::Ridge)),
        Some(other(LeafLinearKind::Perceptron)),
    ];
    let mut c = LinearCols::default();
    for m in &models {
        c.push(m.as_ref());
    }
    assert_eq!(c.read().unwrap(), models);
    // Serde roundtrip preserves non-unit `own_size`, while a column mismatch
    // on `own_size` is refused and an omitted (empty) column defaults to 1.0.
    let bytes = rmp_serde::to_vec_named(&c).unwrap();
    let back: LinearCols = rmp_serde::from_slice(&bytes).unwrap();
    assert_eq!(back.read().unwrap(), models);

    let mut bad_p = c;
    bad_p.perceptron.own_size.pop();
    assert!(bad_p.read().is_err());

    let mut bad_r = back;
    bad_r.ridge.own_size.pop();
    assert!(bad_r.read().is_err());
}
