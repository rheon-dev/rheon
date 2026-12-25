//! The pair of the distribution function and a lattice cell above a floor.

use super::*;

/// `(F, S)` adds to one, `S` the standard normal's upper tail.
#[test]
fn the_pair_adds_to_one() {
    for x in [0.01, 0.5, 1.0, 4.0, 50.0] {
        let (f, s) = cdf_sf(x, 0.3, 0.8);
        assert!((f + s - 1.0).abs() < 1e-14, "{x}: {f} {s}");
        assert!(
            (s - norm_cdf((0.3 - libm::log(x)) / 0.8)).abs() < 1e-15,
            "{x}"
        );
    }
}

/// A lattice cell is the mass of `[y − h/2, y + h/2]` above `floc`, and its
/// mid-probability.
#[test]
fn a_lattice_cell_is_the_mass_above_the_floor() {
    let (mu, s, floc, width) = (0.2, 0.6, 2.0, 0.5);
    let below = |x: f64| {
        if x <= 0.0 {
            0.0
        } else {
            norm_cdf((libm::log(x) - mu) / s)
        }
    };
    for y in [2.25, 3.0, 4.5] {
        let (pit, ll) = lattice_scores(y, floc, mu, s, width);
        let (lo, hi) = (y - 0.5 * width - floc, y + 0.5 * width - floc);
        let mass = below(hi) - below(lo);
        assert!(
            (libm::exp(ll) / mass - 1.0).abs() < 1e-7,
            "{y}: {ll} {mass}"
        );
        let mid = 0.5 * (below(lo) + below(hi));
        assert!((pit - mid).abs() < 1e-12, "{y}: {pit} {mid}");
    }
}
