//! The factored state's mean under stabilized forgetting: the forward step
//! while the history keeps a share of the weight, the step from the row back
//! once it keeps none; and the covariance words.

use super::factor::EwFactor;
use super::*;
use crate::Covariance;

/// A factored state over two features at weight `w_sum` with means `m`.
fn factor(w_sum: f64, m: [f64; 2]) -> EwFactor {
    #[derive(serde::Serialize)]
    struct Raw {
        w_sum: f64,
        m: Vec<f64>,
        m_lo: Vec<f64>,
        precision_scale: f64,
        sigma: f64,
        l: Vec<f64>,
    }
    let raw = Raw {
        w_sum,
        m: m.to_vec(),
        m_lo: vec![0.0; 2],
        precision_scale: 1.0,
        sigma: 1.0,
        l: vec![1.0, 0.0, 1.0],
    };
    rmp_serde::from_slice(&rmp_serde::to_vec_named(&raw).unwrap()).unwrap()
}

fn stepped(mut f: EwFactor, x: [f64; 2], w: f64) -> Vec<f64> {
    let mut v = Vec::new();
    assert!(f.update_stabilized(&x, w, 2.0, (&[1.0, 1.0], None), &mut v));
    f.means().to_vec()
}

/// While the history keeps a share `a` of the weight, the mean takes
/// `b (x − m)` forward; a history that keeps none takes the row and `−a d`,
/// so a mean far from the row lands on it.
#[test]
fn a_forgotten_history_is_stepped_from_the_row() {
    let mut differs = 0;
    for i in 0..40 {
        let t = f64::from(i);
        let m = [0.1 + t / 7.0, -3.3 + t / 11.0];
        let x = [0.7 - t / 13.0, 1.9 + t / 3.0];
        let (w_old, w) = (1.0 + t / 17.0, 0.3 + t / 19.0);
        let got = stepped(factor(w_old, m), x, w);
        let b = w / (w_old + w);
        let a = w_old / (w_old + w);
        for j in 0..2 {
            let d = x[j] - m[j];
            assert_eq!(got[j], m[j] + b * d, "row {i}, {j}");
            differs += usize::from(x[j] - a * d != m[j] + b * d);
        }
    }
    assert!(differs > 0, "the two forms never differed");
    // A history of 1e-20 rows beside a row of one: `a` is below a rounding.
    let got = stepped(factor(1e-20, [1e18, -1e18]), [1.0, -1.0], 1.0);
    let a = 1e-20 / (1e-20 + 1.0);
    for (got, (x, m)) in got.iter().zip([(1.0, 1e18), (-1.0, -1e18)]) {
        let want = x - a * (x - m);
        assert!((got - want).abs() <= 1e-12, "{got} {want}");
    }
}

#[test]
fn each_covariance_word_and_kind_is_its_shape() {
    use HmmCovariance::{Diagonal, Full, Shared, Spherical};
    for (word, shape) in [
        ("full", Full),
        ("tied", Shared),
        ("diag", Diagonal),
        ("spherical", Spherical),
    ] {
        assert_eq!(HmmCovariance::parse(word), Ok(shape));
    }
    assert!(HmmCovariance::parse("round").is_err());
    for (kind, shape) in [
        (Covariance::Full, Full),
        (Covariance::Shared, Shared),
        (Covariance::Diagonal, Diagonal),
    ] {
        assert_eq!(HmmCovariance::from(kind), shape);
    }
}
