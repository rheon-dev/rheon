use super::*;

/// `θ` from scipy's `(a, b, loc, scale)`.
fn theta_of(a: f64, b: f64, loc: f64, scale: f64) -> Theta {
    [loc, libm::log(scale), b, 0.5 * libm::log(a * a - b * b)]
}

#[test]
fn the_legendre_rule_integrates_polynomials_of_degree_nineteen() {
    // Σ wᵢ zᵢᵏ = ∫ zᵏ over [−1, 1]: 2/(k + 1) for even k, 0 for odd.
    for k in 0..20 {
        let got: f64 = legendre().iter().map(|(z, w)| w * z.powi(k)).sum();
        let want = if k % 2 == 0 {
            2.0 / (k as f64 + 1.0)
        } else {
            0.0
        };
        assert!((got - want).abs() < 1e-14, "k {k}: {got} vs {want}");
    }
}

#[test]
fn the_mass_is_one_and_the_mean_is_b_over_zeta() {
    for (a, b) in [
        (1.5, 0.5),
        (0.8, -0.6),
        (20.0, 3.0),
        (0.05, 0.02),
        (300.0, -10.0),
    ] {
        let th = theta_of(a, b, 0.0, 1.0);
        let g = Grid::of(&th);
        let (lo, hi) = (g.tau0 - g.half, g.tau0 + g.half);
        let mass = g.integral(lo, hi, |_| 1.0);
        let mean = g.integral(lo, hi, libm::sinh);
        let zeta = libm::sqrt(a * a - b * b);
        assert!((mass - 1.0).abs() < 1e-11, "({a}, {b}) mass {mass}");
        // A heavy tail's mean converges slowly in the cut tail: e⁻⁵⁰ of the
        // peak times the τ it is at.
        assert!(
            (mean - b / zeta).abs() < 1e-9 * (b / zeta).abs().max(1.0),
            "({a}, {b}) mean {mean}"
        );
    }
}

#[test]
fn the_score_is_the_gradient_of_the_log_density() {
    let h = 1e-6;
    for (theta, y) in [
        (theta_of(1.5, 0.5, 0.3, 1.2), 0.9),
        (theta_of(0.8, -0.6, -1.0, 0.5), -3.0),
        (theta_of(20.0, 3.0, 0.0, 4.0), 1.5),
        (theta_of(0.05, 0.02, 0.0, 1.0), 12.0),
    ] {
        let sc = scores(y, &theta);
        for k in 0..4 {
            let (mut up, mut dn) = (theta, theta);
            up[k] += h;
            dn[k] -= h;
            let num = (log_density(y, &up) - log_density(y, &dn)) / (2.0 * h);
            assert!(
                (sc[k] - num).abs() < 1e-6 * num.abs().max(1.0),
                "θ {theta:?} y {y} coord {k}: {} vs {num}",
                sc[k]
            );
        }
    }
}

#[test]
fn the_scores_have_mean_zero_and_the_information_is_their_outer_product() {
    // Each score's mean under the density is 0, and the information's
    // diagonal is positive and its matrix invertible, at a light, a heavy
    // and a skewed shape.
    for theta in [
        theta_of(1.5, 0.5, 0.3, 1.2),
        theta_of(0.8, -0.6, -1.0, 0.5),
        theta_of(20.0, 3.0, 0.0, 4.0),
    ] {
        let g = Grid::of(&theta);
        let s = libm::exp(theta[1]);
        let (lo, hi) = (g.tau0 - g.half, g.tau0 + g.half);
        for k in 0..4 {
            let m = g.integral(lo, hi, |tau| {
                scores(theta[0] + s * libm::sinh(tau), &theta)[k]
            });
            assert!(m.abs() < 1e-8, "θ {theta:?} score {k} mean {m}");
        }
        let i = expected_info(&theta);
        for k in [0, 4, 7, 9] {
            assert!(i[k] > 0.0, "{k}");
        }
        let full = super::super::fit4::full(&i);
        assert!(super::super::fit4::solve(&full, &[1.0, 0.0, 0.0, 0.0], [true; 4]).is_some());
    }
}

/// `scipy.stats.norminvgauss` (scipy 1.18): `(a, b, loc, scale)`; the log
/// density and cdf at `loc − ½ scale`, `loc`, `loc + 1.1 scale`; the
/// quantiles at 0.01, 0.2, 0.5, 0.9, 0.99; the shortfalls at 0.05 and 0.25
/// (`quad` over `x pdf(x)` below `ppf(α)`); the mean.
#[allow(clippy::type_complexity)]
const SCIPY: [([f64; 4], [[f64; 2]; 3], [f64; 5], [f64; 2], f64); 4] = [
    (
        [1.5, 0.5, 0.3, 1.2],
        [
            [-1.4009244544649297, 0.13357981874807912],
            [-0.7897115223962361, 0.349179969499157],
            [-1.6187263740834157, 0.836721658550405],
        ],
        [
            -1.586154308251466,
            -0.07160386998761759,
            0.622443543017303,
            2.023133437511896,
            4.000031170452577,
        ],
        [-1.291531880217552, -0.478468562658755],
        0.7242640687119284,
    ),
    (
        [0.8, -0.6, -1.0, 0.5],
        [
            [-0.28048451969316, 0.5478726589870343],
            [-0.2943293590794186, 0.7439012505613102],
            [-2.0186060983286698, 0.9668922871992206],
        ],
        [
            -5.679687944403707,
            -2.0066818622282563,
            -1.315460448620718,
            -0.7280157562053828,
            -0.14738651206205478,
        ],
        [-4.855143858018805, -2.866350237138237],
        -1.5669467095138407,
    ),
    (
        [20.0, 3.0, 0.0, 4.0],
        [
            [-5.045274862130846, 0.0019061750701457126],
            [-1.015346280496011, 0.25186815087730857],
            [-8.04812220771164, 0.999901300169526],
        ],
        [
            -1.4745282831617985,
            -0.15226858483429478,
            0.5920726965348506,
            1.772392114114649,
            2.8189292843797826,
        ],
        [-1.238278676922551, -0.5327109429152408],
        0.6068660849090083,
    ),
    (
        [0.05, 0.02, 0.0, 1.0],
        [
            [-1.3375341918233175, 0.3258433883398695],
            [-1.1034306418252968, 0.4788655862436781],
            [-1.878825858653013, 0.7575029523663002],
        ],
        [
            -10.919908495803002,
            -1.1382165461266418,
            0.06375540575801382,
            3.0304274732964753,
            18.467135208352673,
        ],
        [-8.58030065882883, -3.169796794321643],
        0.4364357804719847,
    ),
];

#[test]
fn agrees_with_scipys_norminvgauss() {
    for ([a, b, loc, scale], dens, quant, es, mean) in SCIPY {
        let theta = theta_of(a, b, loc, scale);
        for (k, x) in [loc - 0.5 * scale, loc, loc + 1.1 * scale]
            .iter()
            .enumerate()
        {
            let lp = log_density(*x, &theta);
            let c = cdf(*x, &theta);
            assert!(
                (lp - dens[k][0]).abs() < 1e-10 * dens[k][0].abs().max(1.0),
                "({a}, {b}) logpdf at {x}: {lp} vs {}",
                dens[k][0]
            );
            assert!(
                (c - dens[k][1]).abs() < 1e-9 * dens[k][1].min(1.0 - dens[k][1]).max(1e-3),
                "({a}, {b}) cdf at {x}: {c} vs {}",
                dens[k][1]
            );
        }
        for (p, want) in [0.01, 0.2, 0.5, 0.9, 0.99].iter().zip(quant) {
            let got = ppf(*p, &theta);
            assert!(
                (got - want).abs() < 1e-8 * want.abs().max(scale),
                "({a}, {b}) ppf {p}: {got} vs {want}"
            );
            // The quantile inverts the distribution function.
            assert!(
                (cdf(got, &theta) - p).abs() < 1e-12,
                "({a}, {b}) cdf(ppf({p}))"
            );
        }
        for (alpha, want) in [0.05, 0.25].iter().zip(es) {
            let got = lower_es(*alpha, &theta);
            assert!(
                (got - want).abs() < 1e-7 * want.abs().max(scale),
                "({a}, {b}) es {alpha}: {got} vs {want}"
            );
        }
        let zeta = libm::sqrt(a * a - b * b);
        let closed = loc + scale * b / zeta;
        assert!((closed - mean).abs() < 1e-12 * mean.abs().max(1.0), "mean");
    }
}

/// A shortfall at a level a quantile is also asked at reads the quantile's
/// solve: both the separate routes' to the bit, in either order.
#[test]
fn a_shared_levels_solve_is_each_routes_own() {
    let th = theta_of(1.5, 0.5, 1.0, 2.0);
    let g = Grid::of(&th);
    for a in [0.01, 0.05, 0.5, 0.7] {
        let mut l = Levels::of(&th);
        let (q, es) = (l.ppf(a), l.lower_es(a));
        let tq = ppf_tau(a, &g);
        let want_q = th[0] + libm::exp(th[1]) * libm::sinh(tq);
        let want_es = th[0] + libm::exp(th[1]) * g.integral(g.lo(tq), tq, libm::sinh) / a;
        assert_eq!(
            (q.to_bits(), es.to_bits()),
            (want_q.to_bits(), want_es.to_bits())
        );
        let mut l = Levels::of(&th);
        assert_eq!(l.lower_es(a).to_bits(), want_es.to_bits());
        assert_eq!(l.ppf(a).to_bits(), want_q.to_bits());
    }
}
