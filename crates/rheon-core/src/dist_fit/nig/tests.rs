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
        let solved = ppf_tau(a, &g).unwrap();
        let tq = solved.tau;
        let want_q = th[0] + libm::exp(th[1]) * libm::sinh(tq);
        let want_es = if solved.far {
            let (ln_p, _, mean) = g.far(tq, true, true).unwrap();
            th[0] + libm::exp(th[1]) * mean * libm::exp(ln_p - libm::log(a))
        } else {
            th[0] + libm::exp(th[1]) * g.integral(g.lo(tq), tq, libm::sinh) / a
        };
        assert_eq!(
            (q.to_bits(), es.to_bits()),
            (want_q.to_bits(), want_es.to_bits())
        );
        let mut l = Levels::of(&th);
        assert_eq!(l.lower_es(a).to_bits(), want_es.to_bits());
        assert_eq!(l.ppf(a).to_bits(), want_q.to_bits());
    }
}

/// The information in the fit's coordinates is the mean outer product of
/// its scores, so positive semi-definite: no direction may read a negative
/// curvature, or the trusted-share statistic `ḡᵀ I⁻¹ ḡ` can read below 0
/// and certify a fit as converged. Formed as `Jᵀ I(θ) J` after the
/// quadrature, scipy's `I(θ)` near the normal (`ζ` past 2,500, `|τ₀|` past
/// 2.6, inside the fit's box) is all but singular, and the product's
/// rounding left an eigenvalue of `−2.6·10⁻¹²` of the largest (the
/// eigensolver is faer's, `crate::oracle`).
#[test]
fn the_information_has_no_negative_direction() {
    use super::super::fit4::Family4;
    for lz in [
        NigFree::LO,
        0.0,
        4.0,
        7.828789316179756,
        8.51956484407797,
        NigFree::HI,
    ] {
        for t0 in [
            -10.0,
            -4.0,
            -3.0,
            -2.0,
            0.0,
            1.0,
            2.6666666666666667,
            3.0,
            4.0,
            10.0,
        ] {
            for (c, ls) in [(0.0, 0.0), (3.0, -2.0), (-1.0, 3.0)] {
                let phi = [c, ls, t0, lz];
                for info in [NigFree::info(&phi), NigAtLoc::info(&phi)]
                    .into_iter()
                    .flatten()
                {
                    let full = super::super::fit4::full(&info);
                    let flat: Vec<f64> = full.iter().flatten().copied().collect();
                    let (ev, _) = crate::oracle::sym_eigen(&flat);
                    let top = ev.iter().fold(0.0f64, |m, v| m.max(v.abs()));
                    let low = ev.iter().fold(f64::INFINITY, |m, v| m.min(*v));
                    assert!(
                        low >= -64.0 * f64::EPSILON * top,
                        "φ {phi:?}: {low:e} of {top:e}"
                    );
                }
            }
        }
    }
}

/// The upper tail is the lower tail of the reflected shape, `f(x; a, b) =
/// f(−x; a, −b)`: the quantile at `1 − 2⁻ᵏ` (exact in floats, as its
/// complement is) is minus the reflection's at `2⁻ᵏ`, from the median to
/// past `10⁻³⁰⁰`, read outright on the upper side as on the lower.
#[test]
fn the_upper_tail_is_the_reflected_lower_tail() {
    for (a, b) in [(1.5, 0.5), (8.0, 2.0), (0.05, 0.02), (3.0, -2.5)] {
        let (up, down) = (theta_of(a, b, 0.0, 1.0), theta_of(a, -b, 0.0, 1.0));
        for k in [2, 10, 30, 50] {
            let p = libm::ldexp(1.0, -k);
            let (hi, lo) = (ppf(1.0 - p, &up), ppf(p, &down));
            // Each within the solve's tolerance, `10⁻¹⁴ max(1, |τ|)` in `τ`.
            let (th, tl) = (libm::asinh(hi), libm::asinh(lo));
            assert!(
                (th + tl).abs() <= 2e-14 * th.abs().max(1.0),
                "({a}, {b}) 2^-{k}: {hi} {lo}"
            );
        }
        // Below 2⁻⁵³ the complement is not a double; the reflection alone.
        for p in [1e-20, 1e-150, 1e-300] {
            let (hi, lo) = (ppf(p, &up), ppf(p, &down));
            assert!(
                hi.is_finite() && lo.is_finite() && hi < 0.0 && lo < 0.0,
                "({a}, {b}) {p}: {hi} {lo}"
            );
        }
    }
}

/// 30-digit mpmath (tanh-sinh quadrature of the density in `τ = asinh x`
/// on intervals graded by the tail's rate at the end, Newton on `ln F`,
/// each quantile's tail back to `p` within `10⁻²⁷`) at moderate levels of
/// strongly skewed shapes, `(ln ζ, τ₀, p, q)` (loc 0, scale 1; scipy's `(a,
/// b)` are `(7.823648299202107, 7.210810618110253)` and `(4.8612174527537,
/// 4.480431262335011)`): the carried solve, whose strips' quadrature
/// leaves it 2.1·10⁻¹⁴ from mpmath in `τ` at worst here, a little past the
/// solve's own tolerance `10⁻¹⁴ max(1, |τ|)`: the levels moderate enough
/// that the carried tail keeps its digits are read as they were.
const MPMATH_MODERATE: [(f64, f64, f64, f64); 3] = [
    (
        1.110344827586208,
        1.5999999999999996,
        0.05,
        0.6550239384196614,
    ),
    (
        1.110344827586208,
        1.5999999999999996,
        0.01,
        0.30626043986683825,
    ),
    (
        0.63448275862069,
        1.5999999999999996,
        0.05,
        0.390931254292878,
    ),
];

#[test]
fn a_moderate_level_is_mpmaths() {
    for (lz, t0, p, want) in MPMATH_MODERATE {
        let th = [0.0, 0.0, libm::exp(lz) * libm::sinh(t0), lz];
        let (got, w) = (libm::asinh(ppf(p, &th)), libm::asinh(want));
        assert!(
            (got - w).abs() <= 3e-14 * w.abs().max(1.0),
            "({lz}, {t0}) {p}: {got} vs {w}"
        );
    }
}

/// 30-digit mpmath, as [`MPMATH_MODERATE`], `(a, b, p, q, ES)` at loc 0 and
/// scale 1, from `10⁻⁶` to `10⁻²⁰`: the tail carried from the median held
/// a few `10⁻¹⁶` of rounding, and below `10⁻⁹` quantiles repeated,
/// reversed or ran to `−3·10¹⁷³`, the shortfall above them (at `(1.5, 0.5)`
/// and `10⁻⁹`, `q = −19.29` against `−8.672`, `ES = −3.9·10⁻⁹`); from
/// `10⁻⁶` the carried strips were `10⁻¹¹` off. Read outright, the quantile
/// is within `1.3·10⁻¹⁵` and the shortfall `2.8·10⁻¹⁴` of mpmath here.
const MPMATH_DEEP: [(f64, f64, f64, f64, f64); 42] = [
    (1.5, 0.5, 1e-6, -5.516323363269407, -5.967390756734311),
    (1.5, 0.5, 1e-9, -8.672090705368547, -9.137316280492227),
    (1.5, 0.5, 1e-12, -11.907693085278982, -12.380920004709935),
    (1.5, 0.5, 1e-15, -15.190274308891167, -15.668577020425728),
    (1.5, 0.5, 1e-17, -17.396356342909915, -17.87711277745921),
    (1.5, 0.5, 1e-20, -20.72468715667316, -21.208249254352737),
    (2.0, 0.0, 1e-6, -5.8222011169568315, -6.276506402624586),
    (2.0, 0.0, 1e-9, -8.995706418350638, -9.462620003131931),
    (2.0, 0.0, 1e-12, -12.241048571649765, -12.715295469696557),
    (2.0, 0.0, 1e-15, -15.529719904663692, -16.00870104572791),
    (2.0, 0.0, 1e-17, -17.73872330190161, -18.22001674806043),
    (2.0, 0.0, 1e-20, -21.070377174168442, -21.55433396875147),
    (8.0, 2.0, 1e-6, -1.621148047579412, -1.724796478931013),
    (8.0, 2.0, 1e-9, -2.327246402682598, -2.42770227172123),
    (8.0, 2.0, 1e-12, -3.017805541530789, -3.117138246602145),
    (8.0, 2.0, 1e-15, -3.702651496867301, -3.8015396229844804),
    (8.0, 2.0, 1e-17, -4.157839982307175, -4.256593624562194),
    (8.0, 2.0, 1e-20, -4.839739073105297, -4.938407802471759),
    (0.8, -0.6, 1e-6, -45.31345103101011, -49.69862678298935),
    (0.8, -0.6, 1e-9, -76.2136020020258, -80.80797832768086),
    (0.8, -0.6, 1e-12, -108.24330180883616, -112.94276234998306),
    (0.8, -0.6, 1e-15, -140.87596472650247, -145.6380058121101),
    (0.8, -0.6, 1e-17, -162.84690673917666, -167.63816489413287),
    (0.8, -0.6, 1e-20, -196.03007028169478, -200.85395512250133),
    (20.0, 3.0, 1e-6, -0.9709681760419245, -1.0253439597533514),
    (20.0, 3.0, 1e-9, -1.3331227918758057, -1.3828895472083023),
    (20.0, 3.0, 1e-12, -1.6705938214960185, -1.718117072499123),
    (20.0, 3.0, 1e-15, -1.9953776589354502, -2.041628562788735),
    (20.0, 3.0, 1e-17, -2.207570539196535, -2.2532565267846723),
    (20.0, 3.0, 1e-20, -2.5215521786597748, -2.566639799953706),
    (0.05, 0.02, 1e-6, -100.97056921534575, -113.07912193662438),
    (0.05, 0.02, 1e-9, -187.10909435262732, -200.0558563916153),
    (0.05, 0.02, 1e-12, -277.62289580053726, -290.95218474428646),
    (0.05, 0.02, 1e-15, -370.2892575113225, -383.83425925601784),
    (0.05, 0.02, 1e-17, -432.80385781527707, -446.44652312412506),
    (0.05, 0.02, 1e-20, -527.3279787373107, -541.0774390083975),
    (3.0, -2.5, 1e-6, -21.96789261585871, -23.763484068046573),
    (3.0, -2.5, 1e-9, -34.547543541345576, -36.40494796465726),
    (3.0, -2.5, 1e-12, -47.470772697548036, -49.36184917367016),
    (3.0, -2.5, 1e-15, -60.59051509589219, -62.502614556879884),
    (3.0, -2.5, 1e-17, -69.4101192082694, -71.33230365842068),
    (3.0, -2.5, 1e-20, -82.71833142714908, -84.65199251469325),
];

#[test]
fn deep_quantiles_and_shortfalls_are_mpmaths() {
    for (a, b, p, q, es) in MPMATH_DEEP {
        let mut l = Levels::of(&theta_of(a, b, 0.0, 1.0));
        let (gq, ges) = (l.ppf(p), l.lower_es(p));
        assert!(
            (gq - q).abs() <= 4e-15 * q.abs(),
            "({a}, {b}) {p}: q {gq} vs {q}"
        );
        assert!(
            (ges - es).abs() <= 6e-14 * es.abs(),
            "({a}, {b}) {p}: es {ges} vs {es}"
        );
        assert!(ges < gq, "({a}, {b}) {p}");
    }
}

/// Deeper levels, 40-digit mpmath (the same integrand, its logarithm taken
/// out at the quantile, on intervals graded to `0.01` of the tail's rate,
/// both tanh-sinh and Gauss–Legendre, each tail back to `p` within
/// `2·10⁻³⁸`), `(a, b, p, q, ES)`: a tail below the smallest double read in
/// logs. The old solve ran each of these to `−10¹⁷⁰` or beyond.
const MPMATH_FAR: [(f64, f64, f64, f64, f64); 4] = [
    (1.5, 0.5, 1e-30, -31.924135064422646, -32.41310871522851),
    (1.5, 0.5, 1e-300, -341.0144181210341, -341.51332513788935),
    (0.05, 0.02, 1e-150, -4756.744982493777, -4770.9669422088955),
    (3.0, -2.5, 1e-300, -1363.854098279377, -1365.849724328742),
];

#[test]
fn far_quantiles_and_shortfalls_are_mpmaths() {
    for (a, b, p, q, es) in MPMATH_FAR {
        let mut l = Levels::of(&theta_of(a, b, 0.0, 1.0));
        let (gq, ges) = (l.ppf(p), l.lower_es(p));
        assert!(
            (gq - q).abs() <= 4e-15 * q.abs(),
            "({a}, {b}) {p}: q {gq} vs {q}"
        );
        // 2.3·10⁻¹³ the most, at (3, −2.5) and 10⁻³⁰⁰.
        assert!(
            (ges - es).abs() <= 4e-13 * es.abs(),
            "({a}, {b}) {p}: es {ges} vs {es}"
        );
        assert!(ges < gq, "({a}, {b}) {p}");
    }
}

/// The most Newton steps each level's solve needs on a spread of shapes,
/// measured: the solve is the same root however it gets there, so only its
/// step count tells a slower path from the intended one. Each row is one
/// shape at the levels `LEVELS`; a solve held to its row's steps meets its
/// tolerance, and one a step fewer is not asked.
const LEVELS: [f64; 16] = [
    1e-300,
    1e-200,
    1e-100,
    1e-50,
    1e-20,
    1e-10,
    1e-5,
    1e-3,
    0.05,
    0.3,
    0.5,
    0.7,
    0.95,
    1.0 - 1e-5,
    1.0 - 1e-10,
    1.0 - 1e-15,
];
const STEPS_NEEDED: [[usize; 16]; 5] = [
    [7, 7, 7, 7, 6, 6, 9, 4, 7, 6, 5, 6, 7, 9, 7, 6],
    [8, 7, 8, 8, 8, 10, 9, 7, 6, 4, 6, 7, 6, 9, 11, 8],
    [7, 7, 7, 6, 7, 9, 8, 7, 7, 6, 5, 6, 7, 8, 9, 7],
    [9, 9, 10, 11, 12, 9, 7, 7, 7, 6, 4, 6, 7, 8, 9, 7],
    [9, 9, 8, 8, 9, 10, 11, 6, 6, 6, 6, 5, 6, 10, 10, 13],
];

#[test]
fn the_quantile_solve_meets_its_tolerance_in_the_steps_it_was_measured_to_need() {
    let thetas = [
        theta_of(1.5, 0.5, 1.0, 2.0),
        theta_of(0.5, -0.4, 0.0, 1.0),
        theta_of(8.0, 3.0, -2.0, 0.3),
        theta_of(30.0, -10.0, 0.0, 1.0),
        theta_of(0.1, 0.05, 0.0, 5.0),
    ];
    for (th, row) in thetas.iter().zip(STEPS_NEEDED) {
        let g = Grid::of(th);
        for (p, steps) in LEVELS.iter().zip(row) {
            STEPS_CAP.with(|c| c.set(steps));
            let got = ppf_tau(*p, &g);
            STEPS_CAP.with(|c| c.set(STEPS));
            assert!(
                got.is_some(),
                "theta {th:?} level {p:e}: not in {steps} steps"
            );
        }
    }
}

/// The tail read outright against the tail on the panels, where both hold:
/// its logarithm, its slope and its mean, at depths down to `1e-14`, where
/// the panels are as accurate as it, and each side.
#[test]
fn the_far_tail_is_the_tail_on_the_panels() {
    let thetas = [
        theta_of(1.5, 0.5, 1.0, 2.0),
        theta_of(8.0, -3.0, 0.0, 1.0),
        theta_of(0.5, 0.2, 0.0, 1.0),
    ];
    let mut compared = 0;
    for th in &thetas {
        let g = Grid::of(th);
        for lower in [true, false] {
            for k in [3.0, 6.0, 10.0, 16.0, 24.0] {
                let tau = if lower {
                    g.tau0 - k / g.zeta.sqrt().max(0.3)
                } else {
                    g.tau0 + k / g.zeta.sqrt().max(0.3)
                };
                let Some((ln_p, slope, mean)) = g.far(tau, lower, true) else {
                    continue;
                };
                let p = if lower {
                    g.integral(g.lo(tau), tau, |_| 1.0)
                } else {
                    g.integral(tau, g.hi(tau), |_| 1.0)
                };
                if p <= 1e-14 {
                    continue;
                }
                compared += 1;
                assert!(
                    (ln_p - libm::log(p)).abs() <= 1e-9 * ln_p.abs().max(1.0),
                    "{th:?} {tau}: {ln_p} vs {}",
                    libm::log(p)
                );
                let w = g.w(tau);
                assert!(
                    (slope / (w / p) - 1.0).abs() < 1e-8,
                    "{th:?} {tau}: {slope} vs {}",
                    w / p
                );
                let (lo, hi) = if lower {
                    (g.lo(tau), tau)
                } else {
                    (tau, g.hi(tau))
                };
                let want = g.integral(lo, hi, libm::sinh) / p;
                assert!(
                    (mean - want).abs() <= 1e-8 * want.abs().max(1.0),
                    "{th:?} {tau}: {mean} vs {want}"
                );
            }
        }
    }
    assert!(compared >= 6, "{compared} depths compared");
}

/// A level's solve is read once and reused, and each level reads its own:
/// the levels asked in any order, and again, are each a fresh solve's.
#[test]
fn each_level_reads_its_own_solve() {
    let th = theta_of(1.5, 0.5, 1.0, 2.0);
    let levels = [0.05, 0.5, 0.95, 1e-8];
    let alone: Vec<(f64, f64)> = levels
        .iter()
        .map(|&p| (Levels::of(&th).ppf(p), Levels::of(&th).lower_es(p.min(0.5))))
        .collect();
    let mut shared = Levels::of(&th);
    for pass in 0..2 {
        for (&p, &(q, _)) in levels.iter().zip(&alone) {
            assert_eq!(
                shared.ppf(p).to_bits(),
                q.to_bits(),
                "pass {pass} level {p}"
            );
        }
    }
    for (&p, &(_, es)) in levels.iter().zip(&alone) {
        assert_eq!(shared.lower_es(p.min(0.5)).to_bits(), es.to_bits());
    }
}

/// The shortfall at a deep level is `loc + scale ×` the standard one's.
#[test]
fn a_deep_shortfall_is_the_standard_ones_moved_and_scaled() {
    let std = Levels::of(&theta_of(1.5, 0.5, 0.0, 1.0)).lower_es(1e-80);
    let moved = Levels::of(&theta_of(1.5, 0.5, 3.0, 2.5)).lower_es(1e-80);
    assert!(std.is_finite() && std < -10.0, "{std}");
    assert!(
        (moved - (3.0 + 2.5 * std)).abs() <= 1e-9 * moved.abs(),
        "{moved}"
    );
    let q = Levels::of(&theta_of(1.5, 0.5, 3.0, 2.5)).ppf(1e-80);
    let qs = Levels::of(&theta_of(1.5, 0.5, 0.0, 1.0)).ppf(1e-80);
    assert!((q - (3.0 + 2.5 * qs)).abs() <= 1e-9 * q.abs(), "{q}");
}

/// The information in `θ`'s own coordinates, through the quadrature that
/// takes any other, is the information: the identity Jacobian.
#[test]
fn the_information_through_the_identity_is_the_information() {
    for th in [
        theta_of(1.5, 0.5, 1.0, 2.0),
        theta_of(0.8, -0.3, -1.0, 0.4),
        theta_of(8.0, 3.0, 0.5, 1.5),
        theta_of(40.0, -10.0, -2.0, 0.7),
    ] {
        let eye: [[f64; 4]; 4] =
            std::array::from_fn(|r| std::array::from_fn(|c| f64::from(u8::from(r == c))));
        let got = expected_info_phi(&th, &eye);
        let want = expected_info(&th);
        for (k, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(
                (g - w).abs() <= 1e-12 * w.abs().max(1e-3),
                "{th:?} slot {k}: {g} vs {w}"
            );
        }
    }
}

/// A solve that is stalled on the panels is read outright (`ppf_tau`): the
/// residual `|ln P - ln p|` is the one the stall is judged by, and a step
/// that fails to close in on the root twice stalls it. At a level of 0.1 or
/// 0.9 of a law with a wide tail, a residual of the wrong sign (or a
/// quotient) leaves the solve without a root in its steps, which these four
/// have; and at 1 - 1e-4 of a skewed one the tail is still read on the
/// panels, `far` the flag of the outright read, where `||` for the stall's
/// `&&` reads it outright.
#[test]
fn a_solve_that_stalls_on_the_panels_reads_the_tail_outright_and_converges() {
    for (alpha, beta, p) in [
        (0.05, -0.0495, 0.1),
        (0.05, 0.0495, 0.9),
        (0.1, -0.099, 0.1),
        (0.1, 0.099, 0.9),
    ] {
        let g = Grid::of(&theta_of(alpha, beta, 0.0, 1.0));
        let solved = ppf_tau(p, &g);
        assert!(solved.is_some(), "({alpha}, {beta}) at {p}");
    }
    // The stall is read after two steps that do not close in, not one: at
    // this level a single step across the root fails to, and the tail is
    // still read on the panels (`far` is the flag of the outright read).
    let g = Grid::of(&theta_of(3.0, 2.97, 0.0, 1.0));
    let solved = ppf_tau(1.0 - 1e-4, &g).unwrap();
    assert!(!solved.far);
}
