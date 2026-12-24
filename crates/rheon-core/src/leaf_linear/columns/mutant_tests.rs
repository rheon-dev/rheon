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
