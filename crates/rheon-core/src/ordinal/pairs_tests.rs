use super::*;

/// The cumulative share `F(u)` of a link, in its closed form.
fn cdf(link: OrdinalLink, u: f64) -> f64 {
    match link {
        OrdinalLink::Logit => 1.0 / (1.0 + (-u).exp()),
        OrdinalLink::Cloglog => -(-u.exp()).exp_m1(),
        OrdinalLink::Probit => unreachable!(),
    }
}

/// The density at a share's quantile over `p (1 − p)`: 1 under the logit,
/// `−ln(1 − p) / p` under the cloglog.
#[test]
fn the_link_factor_is_the_density_over_the_shares_variance() {
    for p in [0.05, 0.3, 0.5, 0.9] {
        assert!((link_factor(OrdinalLink::Logit, p, 1.0 - p) - 1.0).abs() < 1e-15);
        let want = -(1.0_f64 - p).ln() / p;
        let got = link_factor(OrdinalLink::Cloglog, p, 1.0 - p);
        assert!((got - want).abs() < 1e-14 * want, "{p}: {got} {want}");
    }
}

/// `A_c = k_{c−1} F_{c−1} S_{c−1} / p_c` and `B_c = k_c F_c S_c / p_c`, `k`
/// the link's factor at the stream's cumulative shares, 0 past the ends.
#[test]
fn the_share_ratios_put_the_factor_at_the_shares() {
    let link = OrdinalLink::Cloglog;
    let (theta, eta) = ([-1.0, 0.25, 1.5], 0.4);
    let shares = [0.1, 0.4, 0.3, 0.2];
    let mut cats = Cats::default();
    cats.eval(link, &theta, eta);
    let mut ratios = ShareRatios::default();
    // A read replaces what an earlier one left.
    ratios.read(link, &cats, &shares);
    ratios.read(link, &cats, &shares);
    let f: Vec<f64> = theta.iter().map(|t| cdf(link, t - eta)).collect();
    let p = [f[0], f[1] - f[0], f[2] - f[1], 1.0 - f[2]];
    let k: Vec<f64> = (0..3)
        .map(|j| {
            let below: f64 = shares[..=j].iter().sum();
            -(1.0 - below).ln() / below
        })
        .collect();
    assert_eq!((ratios.lo.len(), ratios.hi.len()), (4, 4));
    assert_eq!((ratios.lo[0], ratios.hi[3]), (0.0, 0.0));
    for c in 0..4 {
        if c > 0 {
            let want = k[c - 1] * f[c - 1] * (1.0 - f[c - 1]) / p[c];
            assert!((ratios.lo[c] - want).abs() < 1e-12 * want, "lo {c}");
        }
        if c < 3 {
            let want = k[c] * f[c] * (1.0 - f[c]) / p[c];
            assert!((ratios.hi[c] - want).abs() < 1e-12 * want, "hi {c}");
        }
    }
}

/// The variance of `ln p_a − ln p_b` is `v' Σ v`, `v` the gradient over the
/// cut values: `∇ ln p_c = B_c e_c − A_c e_{c−1}`.
#[test]
fn the_log_odds_variance_is_the_quadratic_form_of_the_gradients() {
    let link = OrdinalLink::Logit;
    let q = 4;
    let mut cats = Cats::default();
    cats.eval(link, &[-2.0, -0.5, 0.75, 2.0], 0.1);
    let lo = [0.0, 0.7, 1.3, 0.4, 2.1];
    let hi = [1.1, 0.6, 1.9, 0.8, 0.0];
    // Σ = L L' + I, packed lower.
    let l = |i: usize, j: usize| {
        if j > i {
            0.0
        } else {
            0.3 * (i as f64 + 1.0) - 0.45 * j as f64
        }
    };
    let dense = |i: usize, j: usize| {
        (0..q).map(|t| l(i, t) * l(j, t)).sum::<f64>() + f64::from(u8::from(i == j))
    };
    let cov: Vec<f64> = (0..q)
        .flat_map(|i| (0..=i).map(move |j| (i, j)))
        .map(|(i, j)| dense(i, j))
        .collect();
    for a in 0..5 {
        for b in a + 1..5 {
            let mut v = vec![0.0; q];
            for (c, sign) in [(a, 1.0), (b, -1.0)] {
                if c < q {
                    v[c] += sign * hi[c];
                }
                if c > 0 {
                    v[c - 1] -= sign * lo[c];
                }
            }
            let want: f64 = (0..q)
                .flat_map(|i| (0..q).map(move |j| (i, j)))
                .map(|(i, j)| v[i] * dense(i, j) * v[j])
                .sum();
            let got = log_odds_variance(&cats, (&lo, &hi), &cov, a, b);
            assert!((got - want).abs() < 1e-12 * want, "{a} {b}: {got} {want}");
        }
    }
    // A form that rounds below 0 reads 0.
    let negative = vec![-1.0, 0.0, -1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0];
    assert_eq!(log_odds_variance(&cats, (&lo, &hi), &negative, 1, 2), 0.0);
}

/// A class the doubles give no probability places no log-odds: its variance
/// is not a number, whichever of the pair it is.
#[test]
fn a_class_without_probability_has_no_variance() {
    let mut cats = Cats::default();
    cats.eval(OrdinalLink::Logit, &[0.0, 0.0], 0.0);
    assert!(!cats.scored(1) && cats.scored(0) && cats.scored(2));
    let (lo, hi) = ([0.0, 1.0, 1.0], [1.0, 1.0, 0.0]);
    let cov = [1.0, 0.0, 1.0];
    assert!(log_odds_variance(&cats, (&lo, &hi), &cov, 0, 1).is_nan());
    assert!(log_odds_variance(&cats, (&lo, &hi), &cov, 1, 2).is_nan());
    assert!(log_odds_variance(&cats, (&lo, &hi), &cov, 0, 2).is_finite());
}
