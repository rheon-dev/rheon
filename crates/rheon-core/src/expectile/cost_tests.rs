//! What a refit costs, held where an output cannot show it: a cold start
//! reaches the same fit in more passes.

use super::tests::stream_of;
use super::*;

/// A refit warm-started at its own fit takes one weighted solve: the sides
/// at that fit give it back, and no row changes side. From least squares
/// (cold) it takes a pass for each change of sides.
#[test]
fn a_refit_from_its_own_fit_takes_one_pass() {
    let mut fit = Fit {
        ridge: 1e-6,
        icpt: true,
        ..Fit::default()
    };
    for (x, y) in &stream_of(2, 500, 6) {
        fit.z.push(1.0);
        fit.z.extend_from_slice(x);
        fit.y.push(*y);
        fit.v.push(1.0);
    }
    for tau in [0.1, 0.9, 0.99] {
        let cold = fit.refit(3, tau, None).unwrap();
        assert!(cold.converged && cold.passes > 1, "{tau}: {}", cold.passes);
        let warm = fit.refit(3, tau, Some(&cold.beta)).unwrap();
        assert!(warm.converged, "{tau}");
        assert_eq!(warm.passes, 1, "{tau}: warm");
        for (a, b) in warm.beta.iter().zip(&cold.beta) {
            assert!((a - b).abs() < 1e-9, "{tau}: {a} {b}");
        }
    }
}
