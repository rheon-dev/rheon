//! The generalized error distribution against scipy's `gennorm`.

use super::{cdf_sf, ln_scale_per_sigma, scores};

fn close(got: f64, want: f64, what: &str) {
    assert!(
        (got - want).abs() <= 1e-13 * want.abs(),
        "{what}: got {got:e}, want {want:e}"
    );
}

/// `ln(s/σ)` is `−½ ln gennorm.var(ν)`, scipy's variance at scale 1.
#[test]
fn the_scale_per_standard_deviation_matches_scipys_variance() {
    for (nu, want) in [
        (0.7, -1.141_443_819_426_550_4),
        (1.0, -0.346_573_590_279_972_64),
        (1.5, 0.151_575_137_573_761_8),
        (2.0, 0.346_573_590_279_972_53),
        (4.0, 0.542_370_786_633_391),
    ] {
        close(ln_scale_per_sigma(nu), want, &format!("nu = {nu}"));
    }
}

/// At the centre, where `T ln|z| → 0`, the shape's score is `g + g² ψ(g)`
/// with `g = 1/ν` (scipy's `digamma`), and the location's is 0.
#[test]
fn the_scores_at_the_centre() {
    for (nu, want) in [
        (0.7, 1.362_274_644_976_226_2),
        (1.5, 0.080_784_704_094_849_5),
        (3.0, -0.014_670_420_002_311_835),
    ] {
        let [d_mu, d_s, d_nu] = scores(0.0, nu);
        assert_eq!((d_mu, d_s), (0.0, -1.0), "nu = {nu}");
        close(d_nu, want, &format!("nu = {nu}"));
    }
}

/// Both tails, either side of the centre (`scipy.stats.gennorm.cdf` and
/// `sf`).
#[test]
fn the_distribution_function_matches_scipys_on_both_sides() {
    for (z, nu, p, q) in [
        (-1.3, 1.5, 0.063_656_735_103_479_81, 0.936_343_264_896_520_2),
        (-4.0, 0.7, 0.069_571_703_266_528_99, 0.930_428_296_733_471),
        (0.8, 2.5, 0.887_910_760_560_159_5, 0.112_089_239_439_840_55),
        (-9.0, 2.0, 2.068_515_873_256_909_2e-37, 1.0),
    ] {
        let (got_p, got_q) = cdf_sf(z, nu);
        close(got_p, p, &format!("P, z = {z}"));
        close(got_q, q, &format!("Q, z = {z}"));
    }
}
