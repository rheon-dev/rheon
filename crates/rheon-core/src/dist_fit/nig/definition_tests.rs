//! The normal inverse Gaussian's integrals against their definitions.

use super::*;

/// The information is the scores' mean over the mass, so it moves smoothly
/// with the shape, at a tail weight `ζ` that is a whole multiple of `π` as
/// anywhere else.
#[test]
fn the_information_is_smooth_through_a_multiple_of_pi() {
    let zeta = (1..40)
        .map(|k| f64::from(k) * std::f64::consts::PI)
        .find(|&z| libm::exp(libm::log(z)) == z)
        .expect("some multiple of π is the exponential of its logarithm");
    let at = |z: f64| NigFree::info(&[0.0, 0.0, 0.0, libm::log(z)]).expect("a finite information");
    let (here, near) = (at(zeta), at(zeta * (1.0 + 1e-9)));
    let size = near.iter().fold(0.0_f64, |m, v| m.max(v.abs()));
    for (a, b) in here.iter().zip(&near) {
        assert!((a - b).abs() < 1e-6 * size, "{here:?} {near:?}");
    }
}

/// An integral over an empty range, or one with a bound that is no number,
/// is 0.
#[test]
fn an_integral_over_no_range_is_zero() {
    let g = Grid::of(&[0.0, 0.0, 0.0, 0.0]);
    for (lo, hi) in [
        (f64::NAN, 1.0),
        (0.0, f64::NAN),
        (f64::NAN, f64::NAN),
        (1.0, 1.0),
        (1.0, 0.0),
    ] {
        assert_eq!(g.integral(lo, hi, |_| 1.0), 0.0, "{lo} {hi}");
    }
}

/// Both tails are the density's integral, from the middle to where a tail
/// underflows, on both sides of where the panels give way to the integral
/// read outright: `(b, ζ, x, tail)` at a location of 0 and a scale of 1, the
/// tail below `x` where `x` is under `sinh τ₀ = b/ζ` and above it otherwise,
/// by mpmath's Bessel function and quadrature at 28 digits. Ten points a
/// panel read a tail of 1e-17 low by 1.4e-5 of it, one of 1e-35 by 2e-2, and
/// one of 1e-302 as 0.
#[test]
fn both_tails_are_the_densitys_integral_however_far() {
    let cases = [
        (0.0, 1.0, -0.5153882032022076, 0.2589859323337841),
        (0.0, 1.0, -2.8284271247461903, 0.008391584392427367),
        (0.0, 1.0, -5.408326913195983, 0.0002967570964198806),
        (0.0, 1.0, -13.462912017836263, 2.789994387779785e-08),
        (0.0, 1.0, -32.98484500494128, 2.5813646602922777e-17),
        (0.0, 1.0, -72.99315036357861, 3.3902431298556323e-35),
        (0.0, 1.0, -685.4992706050094, 1.1792764752281453e-302),
        (0.7, 1.0, 0.158388523391919, 0.34356184486171665),
        (0.7, 1.0, 1.4166114766080808, 0.20032354684344178),
        (0.7, 1.0, -1.3525353003264138, 0.013005714434611394),
        (0.7, 1.0, 5.552535300326414, 0.006414456838438355),
        (0.7, 1.0, -2.751704325399616, 0.000462968440435772),
        (0.7, 1.0, 10.451704325399618, 0.00022991964191558295),
        (0.7, 1.0, -6.983578429544795, 4.3235728961842384e-08),
        (0.7, 1.0, 25.883578429544798, 2.1936681238505877e-08),
        (0.7, 1.0, -17.16313450291718, 3.9755063620853584e-17),
        (0.7, 1.0, 63.36313450291719, 2.045313324420728e-17),
        (0.7, 1.0, -37.99949494806354, 5.205545166034286e-35),
        (0.7, 1.0, 140.19949494806352, 2.695003376317798e-35),
        (0.7, 1.0, -356.9084971184935, 1.8062274018108238e-302),
        (0.7, 1.0, 1316.608497118494, 9.398350519886814e-303),
        (0.0, 0.05, -3.3541019662496843, 0.07550788954527549),
        (0.0, 0.05, -40.98780306383838, 0.0006593818610504597),
        (0.0, 0.05, -90.9945053286186, 1.8961184705495097e-05),
        (0.0, 0.05, -250.99800796022274, 1.5448331421365091e-09),
        (0.0, 0.05, -640.9992199683239, 1.3466793496257426e-18),
        (0.0, 0.05, -1440.9996530186952, 1.7282656485181448e-36),
        (0.0, 0.05, -13690.999963479657, 5.908641255263102e-304),
        (-3.0, 4.0, -1.088369443292912, 0.2509019076118343),
        (-3.0, 4.0, -0.4585055567070879, 0.34615369531282897),
        (-3.0, 4.0, -2.522542485937368, 0.01265221391564292),
        (-3.0, 4.0, 0.2725424859373686, 0.02221833210475454),
        (-3.0, 4.0, -3.937499999999999, 0.0005594357103960215),
        (-3.0, 4.0, 0.75, 0.0010628305300149734),
        (-3.0, 4.0, -8.096190810494415, 6.72743058029737e-08),
        (-3.0, 4.0, 1.908690810494413, 1.3432392251784896e-07),
        (-3.0, 4.0, -17.93033988749895, 7.186977918697195e-17),
        (-3.0, 4.0, 4.430339887498948, 1.446365975716866e-16),
        (-3.0, 4.0, -37.96708245126285, 1.008432279935637e-34),
        (-3.0, 4.0, 9.467082451262844, 2.025939508502305e-34),
        (-3.0, 4.0, -344.24636888729714, 3.703741237459782e-302),
        (-3.0, 4.0, 86.05886888729708, 7.412194438416428e-302),
        (2.0, 300.0, -0.022201717451079104, 0.3083854354418649),
        (2.0, 300.0, 0.03554060633996799, 0.308250181769245),
        (2.0, 300.0, -0.1089538029539545, 0.022626282260833602),
        (2.0, 300.0, 0.12237602517617673, 0.022605733139358302),
        (2.0, 300.0, -0.16709058320613368, 0.0013343241574546457),
        (2.0, 300.0, 0.180623916539467, 0.0013326580955898097),
        (2.0, 300.0, -0.28472870363168884, 2.779341118905563e-07),
        (2.0, 300.0, 0.29861759252057773, 2.773965166711309e-07),
        (2.0, 300.0, -0.46666979185168983, 5.763751520142748e-16),
        (2.0, 300.0, 0.4814253474072454, 5.747067041454514e-16),
        (2.0, 300.0, -0.7249617379477027, 1.508838596471007e-33),
        (2.0, 300.0, 0.7414950712810361, 1.5028616329546923e-33),
        (2.0, 300.0, -3.103785400465706, 2.165912374251592e-300),
        (2.0, 300.0, 3.1475409560212624, 2.1521915687288834e-300),
        (0.0, 8000.0, -0.0055901917803081675, 0.30852928761924187),
        (0.0, 8000.0, -0.022362077273813362, 0.022745071494271633),
        (0.0, 8000.0, -0.033545736036790126, 0.0013492751046710288),
        (0.0, 8000.0, -0.0559235317755415, 2.8630356603864877e-07),
        (0.0, 8000.0, -0.08953211714239757, 6.202075090755542e-16),
        (0.0, 8000.0, -0.1344656089860898, 1.7644945550187294e-33),
        (0.0, 8000.0, -0.42242862285390886, 5.381155748646304e-300),
    ];
    let mut outright = [0; 2];
    for (b, zeta, x, want) in cases {
        let theta = [0.0, 0.0, b, libm::log(zeta)];
        let lower = x < b / zeta;
        let (f, s) = cdf_sf(x, &theta);
        let got = if lower { f } else { s };
        let g = Grid::of(&theta);
        let (d, h) = ((libm::asinh(x) - g.tau0).abs(), 0.5 * g.panel);
        let falls = zeta * (libm::cosh(d + h) - libm::cosh(d));
        // Read outright, the argument's own rounding moves the logarithm of a
        // tail by its slope, which grows with the logarithm.
        let slack = if falls > FOLLOWED {
            2e-14 - 8e-15 * libm::log(want)
        } else {
            2e-7
        };
        assert!(
            (got / want - 1.0).abs() < slack,
            "{b} {zeta} {x}: {got:e} {want:e}"
        );
        outright[usize::from(falls > FOLLOWED)] += 1;
    }
    assert!(outright.iter().all(|&n| n > 10), "{outright:?}");
}

/// The two ways of reading a tail meet where one gives way to the other: just
/// below a fall of [`FOLLOWED`] over a panel the grid's panels read it, just
/// above it the outright integral does, and each is the other to the panels'
/// `2·10⁻⁷`. The shapes take the widest panel, 1, and narrower ones.
#[test]
fn a_tail_does_not_jump_where_the_panels_give_way() {
    for theta in [
        [0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.7, -3.0],
        [0.0, 0.0, -3.0, 1.4],
        [0.0, 0.0, 2.0, 5.7],
    ] {
        let g = Grid::of(&theta);
        let h = 0.5 * g.panel;
        // `2 ζ sinh(d + h) sinh h = FOLLOWED`.
        let d = libm::asinh(0.5 * FOLLOWED / (g.zeta * libm::sinh(h))) - h;
        assert!(d > 0.0, "{theta:?}");
        for lower in [true, false] {
            for (d, outright) in [(d * (1.0 - 1e-9), false), (d * (1.0 + 1e-9), true)] {
                let tau = if lower { g.tau0 - d } else { g.tau0 + d };
                let panels = if lower {
                    g.integral(g.lo(tau), tau, |_| 1.0)
                } else {
                    g.integral(tau, g.hi(tau), |_| 1.0)
                };
                let (far, ..) = g.far(tau, lower, false).expect("a far tail");
                FAR_PANELS_TAKEN.with(|c| c.set(0));
                let (got, side) = g.tail(tau);
                assert_eq!(side, lower);
                let taken = FAR_PANELS_TAKEN.with(std::cell::Cell::get);
                assert_eq!(taken > 0, outright, "{theta:?} at {d}: {taken} panels");
                assert!(
                    (got / panels - 1.0).abs() < 3e-7,
                    "{theta:?} {got:e} {panels:e}"
                );
                assert!(
                    (got / libm::exp(far) - 1.0).abs() < 3e-7,
                    "{theta:?} {got:e}"
                );
            }
        }
    }
}

/// The family is one of location and scale: the distribution function at `y`
/// is the standard one at `(y − loc) / scale`.
#[test]
fn the_distribution_function_moves_with_location_and_scale() {
    let (loc, scale) = (1.5_f64, 0.5_f64.exp());
    let standard = [0.0, 0.0, 0.8, 0.3];
    let theta = [loc, 0.5, 0.8, 0.3];
    for z in [-3.0, -0.2, 0.0, 1.0, 4.0] {
        let (got, want) = (cdf_sf(loc + scale * z, &theta), cdf_sf(z, &standard));
        assert!(
            (got.0 - want.0).abs() < 1e-12 && (got.1 - want.1).abs() < 1e-12,
            "{z}: {got:?} {want:?}"
        );
    }
}

/// `∂θ/∂φ` is the derivative of `θ(φ)`, with the location fitted and with it
/// held, by central differences.
#[test]
fn the_jacobian_is_the_derivative_of_the_map() {
    fn check<const MEAN: bool>() {
        for phi in [[0.3, -0.7, 0.9, 0.5], [-1.0, 0.4, -1.3, -0.8]] {
            let j = NigFamily::<MEAN>::jacobian_at(&phi);
            for c in 0..4 {
                let h = 1e-6;
                let at = |d: f64| {
                    let mut p = phi;
                    p[c] += d;
                    NigFamily::<MEAN>::natural(&p)
                };
                let (up, down) = (at(h), at(-h));
                for r in 0..4 {
                    let want = (up[r] - down[r]) / (2.0 * h);
                    assert!(
                        (j[r][c] - want).abs() < 1e-7 * (1.0 + want.abs()),
                        "{MEAN} {phi:?} row {r} column {c}: {} {want}",
                        j[r][c]
                    );
                }
            }
        }
    }
    check::<true>();
    check::<false>();
}

/// The family's reads in scipy's coordinates: the two tails sum to 1, the
/// log density is the logarithm of the distribution function's slope, and the
/// scores are its derivatives in the four parameters.
#[test]
fn the_familys_density_scores_and_tails_agree() {
    let theta = [0.4, -0.3, 0.6, 0.2];
    let h = 1e-5;
    for y in [-2.0, -0.1, 0.4, 0.9, 3.0] {
        let (ll, sc) = NigFree::eval_natural(y, &theta);
        let (f, s) = NigFree::cdf_sf_natural(y, &theta);
        assert!(
            (f + s - 1.0).abs() < 1e-12 && f > 0.0 && s > 0.0,
            "{y}: {f} {s}"
        );
        let slope = (NigFree::cdf_sf_natural(y + h, &theta).0
            - NigFree::cdf_sf_natural(y - h, &theta).0)
            / (2.0 * h);
        assert!((libm::log(slope) - ll).abs() < 1e-6, "{y}: {slope} {ll}");
        for i in 0..4 {
            let at = |d: f64| {
                let mut t = theta;
                t[i] += d;
                NigFree::eval_natural(y, &t).0
            };
            let want = (at(h) - at(-h)) / (2.0 * h);
            assert!((sc[i] - want).abs() < 1e-6, "{y} {i}: {} {want}", sc[i]);
        }
    }
}

/// A row is not read in `φ` where its log density and scores are numbers but
/// a score in `φ` is not: far out against a strong skew the skew's score is
/// about `4 a x` where the log density is about `2 a x`, and at
/// `a x = 6·10³⁰⁷` only the first is past the doubles.
#[test]
fn a_row_with_a_score_past_the_doubles_is_not_read() {
    let ln_zeta = libm::log(1e4);
    let phi = [
        0.0,
        libm::log(libm::cosh(4.0)) - 0.5 * ln_zeta,
        -4.0,
        ln_zeta,
    ];
    let theta = NigAtLoc::natural(&phi);
    assert!(theta[1].abs() < 1e-12, "a scale of 1: {theta:?}");
    assert!(log_density(2.2e302, &theta).is_finite());
    assert!(scores(2.2e302, &theta).iter().all(|v| v.is_finite()));
    assert!(NigAtLoc::eval(2.2e302, &phi).is_none());
    assert!(NigAtLoc::eval(1.0, &phi).is_some());
}

/// The information is formed at a standard deviation of `1.4·10⁻¹⁵⁴`, where
/// the location's entry, a mean of `1 / scale²`, is near the largest double:
/// the sums it is formed from are no larger than it.
#[test]
fn the_information_is_formed_near_the_smallest_scale() {
    let phi = [
        0.0,
        libm::log(1.414_213_562_373_095_1e-154),
        0.0,
        libm::log(2.0),
    ];
    assert!(NigFree::info(&phi).is_some());
}
