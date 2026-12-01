use super::*;

/// Simpson's rule on `[a, b]` with `n` (even) panels.
fn simpson(f: impl Fn(f64) -> f64, a: f64, b: f64, n: usize) -> f64 {
    let h = (b - a) / n as f64;
    let mut s = f(a) + f(b);
    for i in 1..n {
        let x = a + h * i as f64;
        s += if i % 2 == 1 { 4.0 * f(x) } else { 2.0 * f(x) };
    }
    s * h / 3.0
}

const THETAS: [Theta; 3] = [
    [0.3, 0.405_465_108_108_164_4, 0.7, 0.336_472_236_621_212_9],
    [-1.0, -0.5, -0.4, 0.9],
    [0.0, 0.0, 1.2, -0.3],
];

/// The support's quadrature range: the quantiles at `1e-9` and `1 − 1e-9`.
fn range(theta: &Theta) -> (f64, f64) {
    (ppf(1e-9, theta), ppf(1.0 - 1e-9, theta))
}

#[test]
fn the_density_integrates_to_one() {
    for theta in THETAS {
        let (a, b) = range(&theta);
        let total = simpson(|x| log_density(x, &theta).exp(), a, b, 400_000);
        assert!((total - 1.0).abs() < 1e-6, "{theta:?}: {total}");
    }
}

#[test]
fn the_scores_are_the_gradient_of_the_log_density() {
    let h = 1e-6;
    for theta in THETAS {
        for &y in &[-0.8, 0.2, 1.7] {
            let sc = scores(y, &theta);
            for k in 0..4 {
                let mut up = theta;
                let mut dn = theta;
                up[k] += h;
                dn[k] -= h;
                let num = (log_density(y, &up) - log_density(y, &dn)) / (2.0 * h);
                assert!(
                    (sc[k] - num).abs() < 1e-6 * num.abs().max(1.0),
                    "{theta:?} y {y} coord {k}: {} vs {num}",
                    sc[k]
                );
            }
        }
    }
}

#[test]
fn the_observed_information_is_minus_the_derivative_of_the_scores() {
    let h = 1e-6;
    // Packed order: ξξ, ξλ, ξγ, ξδ, λλ, λγ, λδ, γγ, γδ, δδ (0 ξ, 1 ln λ, 2 γ, 3 ln δ).
    const PAIRS: [(usize, usize); 10] = [
        (0, 0),
        (0, 1),
        (0, 2),
        (0, 3),
        (1, 1),
        (1, 2),
        (1, 3),
        (2, 2),
        (2, 3),
        (3, 3),
    ];
    for theta in THETAS {
        for &y in &[-0.8, 0.2, 1.7] {
            let obs = observed(y, &theta);
            for (p, &(j, k)) in PAIRS.iter().enumerate() {
                // ∂(score_j)/∂θ_k, a central difference of the analytic scores.
                let mut up = theta;
                let mut dn = theta;
                up[k] += h;
                dn[k] -= h;
                let num = (scores(y, &up)[j] - scores(y, &dn)[j]) / (2.0 * h);
                assert!(
                    (obs[p] + num).abs() < 1e-5 * num.abs().max(1.0),
                    "{theta:?} y {y} pair ({j},{k}): {} vs {}",
                    obs[p],
                    -num
                );
            }
        }
    }
}

#[test]
fn the_cdf_is_the_integral_of_the_density() {
    for theta in THETAS {
        let (a, _) = range(&theta);
        for &x in &[theta[0] - 0.5, theta[0], theta[0] + 1.1] {
            let direct = simpson(|t| log_density(t, &theta).exp(), a, x, 200_000);
            let c = cdf(x, &theta);
            assert!(
                (c - direct).abs() < 1e-6,
                "{theta:?} x {x}: {c} vs {direct}"
            );
        }
    }
}

#[test]
fn the_quantile_inverts_the_cdf() {
    for theta in THETAS {
        for &p in &[0.01, 0.2, 0.5, 0.9, 0.99] {
            let x = ppf(p, &theta);
            let back = cdf(x, &theta);
            assert!((back - p).abs() < 1e-9, "{theta:?} p {p}: {back}");
        }
    }
}

#[test]
fn the_shortfall_is_the_mean_of_the_tail() {
    for theta in THETAS {
        let (a, _) = range(&theta);
        for &alpha in &[0.05, 0.25] {
            let q = ppf(alpha, &theta);
            let tail = simpson(|x| x * log_density(x, &theta).exp(), a, q, 400_000) / alpha;
            let got = lower_es(alpha, &theta);
            assert!(
                (got - tail).abs() < 1e-5 * tail.abs().max(1.0),
                "{theta:?} α {alpha}: {got} vs {tail}"
            );
        }
    }
}

#[test]
fn the_mean_is_the_closed_form() {
    for theta in THETAS {
        let (a, b) = range(&theta);
        let mean = simpson(|x| x * log_density(x, &theta).exp(), a, b, 400_000);
        let del = libm::exp(theta[3]);
        let lam = libm::exp(theta[1]);
        let want = theta[0] - lam * libm::exp(0.5 / (del * del)) * libm::sinh(theta[2] / del);
        assert!(
            (mean - want).abs() < 1e-5 * want.abs().max(1.0),
            "{theta:?}: {mean} vs {want}"
        );
    }
}

/// `scipy.stats.johnsonsu` (scipy 1.18), generated with `logpdf`, `cdf`,
/// `ppf` and `pdf` at the points below, and the shortfall by `quad` over
/// `pdf` from `ppf(1e-12)`. Per parameter set: the log density and cdf at
/// `ξ − ½`, `ξ`, `ξ + 1.1`; the quantiles at 0.01, 0.2, 0.5, 0.9, 0.99; the
/// shortfalls at 0.05 and 0.25; the mean.
#[allow(clippy::type_complexity)]
const SCIPY: [([f64; 4], [[f64; 2]; 3], [f64; 5], [f64; 2], f64); 3] = [
    (
        [0.3, 0.405_465_108_108_164_4, 0.7, 0.336_472_236_621_212_9],
        [
            [-1.069_789_644_160_619_2, 0.595_443_233_398_234_8],
            [-1.232_931_404_691_694_9, 0.758_036_347_776_927],
            [-2.567098697433298, 0.950_698_536_599_583_6],
        ],
        [
            -6.127_919_954_054_236,
            -1.706_370_825_927_442,
            -0.481_642_958_240_620_6,
            0.941_165_481_682_278_1,
            2.461_744_922_035_449_2,
        ],
        [-5.211_159_145_341_222, -2.799439358984727],
        -0.708_783_170_641_589,
    ),
    (
        [-1.0, -0.5, -0.4, 0.9],
        [
            [-2.306_271_086_382_863, 0.012_269_508_750_756_025],
            [0.401_061_466_795_331_4, 0.344_578_258_389_625_6],
            [-4.562_133_806_974_885, 0.998_346_922_306_648],
        ],
        [
            -1.525_106_470_690_609_2,
            -1.109_488_534_548_827_6,
            -0.900_925_842_247_245_9,
            -0.552_268_557_051_451_4,
            -0.181_308_036_493_799_9,
        ],
        [-1.447_712_474_732_736, -1.224_853_893_602_596_3],
        -0.892_389_515_556_816_6,
    ),
    (
        [0.0, 0.0, 1.2, -0.3],
        [
            [-1.686_264_457_269_183_6, 0.800_528_225_893_93],
            [-1.938_938_533_304_604_7, 0.884_930_329_800_530_8],
            [-3.428_108_139_847_62, 0.971_547_142_805_584],
        ],
        [
            -58.372_868_065_573_95,
            -7.835_825_395_962_828,
            -2.427_151_003_661_791,
            0.110_305_570_240_050_37,
            2.177_740_412_608_984,
        ],
        [-48.241_486_220_794_79, -18.832_910_143_530_03],
        -6.036_217_314_011_29,
    ),
];

#[test]
fn agrees_with_scipys_johnsonsu() {
    for (theta, dens, quant, es, mean) in SCIPY {
        let xs = [theta[0] - 0.5, theta[0], theta[0] + 1.1];
        for (k, x) in xs.iter().enumerate() {
            let lp = log_density(*x, &theta);
            let c = cdf(*x, &theta);
            assert!(
                (lp - dens[k][0]).abs() < 1e-9 * dens[k][0].abs().max(1.0),
                "{theta:?} logpdf at {x}: {lp} vs {}",
                dens[k][0]
            );
            assert!(
                (c - dens[k][1]).abs() < 1e-9,
                "{theta:?} cdf at {x}: {c} vs {}",
                dens[k][1]
            );
        }
        for (p, want) in [0.01, 0.2, 0.5, 0.9, 0.99].iter().zip(quant) {
            let got = ppf(*p, &theta);
            assert!(
                (got - want).abs() < 1e-8 * want.abs().max(1.0),
                "{theta:?} ppf {p}: {got} vs {want}"
            );
        }
        for (alpha, want) in [0.05, 0.25].iter().zip(es) {
            let got = lower_es(*alpha, &theta);
            assert!(
                (got - want).abs() < 1e-7 * want.abs().max(1.0),
                "{theta:?} es {alpha}: {got} vs {want}"
            );
        }
        let del = libm::exp(theta[3]);
        let lam = libm::exp(theta[1]);
        let closed = theta[0] - lam * libm::exp(0.5 / (del * del)) * libm::sinh(theta[2] / del);
        assert!(
            (closed - mean).abs() < 1e-9 * mean.abs().max(1.0),
            "{theta:?} mean: {closed} vs {mean}"
        );
    }
}
