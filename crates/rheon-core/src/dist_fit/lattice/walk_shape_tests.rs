//! The lattice information of laws whose sum runs on past the bins walked from
//! the mode, so that the panels past them decide it. The values are scipy's:
//! the first 200,000 bins summed (the gamma's from `gammainc` and Gauss-Legendre,
//! the Weibull's from its closed `S` and its derivatives), and the continuous
//! score's outer product integrated over the rest.

use super::super::fit2::Family2;
use super::super::gamma::GammaLattice;
use super::super::weibull::WeibullLattice;

fn assert_near(got: [f64; 3], want: [f64; 3], what: &str) {
    let root = (want[0] * want[2]).sqrt();
    for (i, scale) in [want[0], root, want[2]].into_iter().enumerate() {
        assert!(
            (got[i] - want[i]).abs() <= 1e-8 * scale.abs(),
            "{what}: entry {i}, {got:?} not {want:?}"
        );
    }
}

/// A Weibull law of shape 0.02 spans 70 decades and more, nearly all of it past
/// the bins: the panels there are one width long about the bulk.
#[test]
fn a_heavy_weibull_laws_information_is_the_integral_past_its_bins() {
    for (h, want) in [
        (
            0.01,
            [
                3.846_295_382_666e-4,
                -1.130_654_422_574e-2,
                1.043_500_989_609,
            ],
        ),
        (
            1.0,
            [
                3.806_224_478_411e-4,
                -1.168_613_943_219e-2,
                1.007_474_255_684,
            ],
        ),
    ] {
        let theta = [0.0, libm::log(0.02)];
        let got = WeibullLattice { floc: 0.0, h }.info(&theta).unwrap();
        assert_near(got, want, &format!("h={h}"));
    }
}

/// A gamma law of a small shape, under a step a millionth of its scale: the bins
/// cover a sliver by `floc`, and the panels past them are long, half the way to
/// the bulk at `ln scale` each.
#[test]
fn a_small_gamma_shapes_information_is_the_integral_past_its_bins() {
    for (a, want) in [
        (
            0.1,
            [
                9.999_999_999_994e-2,
                9.999_998_939_295e-2,
                7.679_469_833_078e-1,
            ],
        ),
        (
            0.05,
            [
                4.999_999_999_996e-2,
                4.999_998_852_135e-2,
                5.065_316_049_612e-1,
            ],
        ),
    ] {
        let theta = [libm::log(1e-3), libm::log(a)];
        let got = GammaLattice { floc: 0.0, h: 1e-9 }.info(&theta).unwrap();
        assert_near(got, want, &format!("a={a}"));
    }
}
