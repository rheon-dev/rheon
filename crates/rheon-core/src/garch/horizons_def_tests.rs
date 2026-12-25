//! `garch::horizons` held to its definitions: each form's forecasts and
//! their sums from explicit parameters, lags and inputs' means; the work of
//! a step; the spec's checks on both sides of each threshold; and the
//! reading of a state's `horizon`.

use super::filter::{Filter, figarch_weights};
use super::horizons::{
    HORIZON_WORK, HORIZON_WORK_CEILING, LIBM_CALL_COST, MAX_HORIZONS, check, egarch_mgf, forecasts,
    step_cost, work,
};
use super::{GarchCfg, GarchDist, GarchVol};

fn cfg(vol: GarchVol, horizons: Vec<usize>) -> GarchCfg {
    GarchCfg {
        n_inputs: 0,
        n_targets: 1,
        vol,
        dist: GarchDist::Normal,
        truncation: (vol == GarchVol::Figarch).then_some(5),
        variance_targeting: false,
        warm_rows: 500,
        warm_span: None,
        horizons,
        max_forecast_work: None,
        min_weight: 0.0,
        max_state_bytes: None,
        adaptive_start: false,
        decay: crate::Decay::Halflife(f64::INFINITY),
    }
}

/// The forecasts' output, each horizon's `(variance, sum)` in the order the
/// spec asks for them.
fn run(c: &GarchCfg, theta: &[f64], xbar: &[f64], filter: &Filter, s: f64) -> Vec<(f64, f64)> {
    let mut out = vec![f64::NAN; 2 * c.horizons.len()];
    let mut scratch = vec![f64::NAN; 3];
    forecasts(c, theta, xbar, filter, s, &mut out, &mut scratch);
    out.chunks(2).map(|p| (p[0], p[1])).collect()
}

fn near(got: f64, want: f64, rel: f64, what: &str) {
    assert!(
        (got - want).abs() <= rel * want.abs(),
        "{what}: {got} against {want}"
    );
}

/// GARCH's and GJR's forecasts are the closed form of their recursion, `f_h
/// = L + P^(h−1) (s − L)` with `L = ω̄/(1 − P)`, and their sums `h L + (s −
/// L)(1 − P^h)/(1 − P)`, where `ω̄ = ω + π'x̄` and `P = α + γ/2 + β`; the
/// horizons are read in the order asked, out of increasing order.
#[test]
fn a_garch_and_a_gjr_forecast_from_the_inputs_means_in_the_order_asked() {
    let hs = vec![7, 1, 30, 3, 2];
    let xbar = [0.5, 2.0];
    for (vol, theta, p) in [
        (GarchVol::Garch, vec![0.1, 0.12, 0.8, 0.3, 0.05], 0.12 + 0.8),
        (
            GarchVol::Gjr,
            vec![0.1, 0.05, 0.14, 0.8, 0.3, 0.05],
            0.05 + 0.07 + 0.8,
        ),
    ] {
        let mut c = cfg(vol, hs.clone());
        c.n_inputs = 2;
        let s = 1.7;
        let out = run(&c, &theta, &xbar, &Filter::empty(), s);
        let long = (0.1 + 0.3 * 0.5 + 0.05 * 2.0) / (1.0 - p);
        for (&h, &(f, sum)) in hs.iter().zip(&out) {
            let want = long + libm::pow(p, h as f64 - 1.0) * (s - long);
            let want_sum =
                h as f64 * long + (s - long) * (1.0 - libm::pow(p, h as f64)) / (1.0 - p);
            near(f, want, 1e-13, &format!("{vol:?} h {h}"));
            near(sum, want_sum, 1e-13, &format!("{vol:?} sum {h}"));
        }
    }
}

/// EGARCH's forecasts and their sums are mpmath's: `exp(L_h) Π M(β^(j−1))`
/// with `L_1 = ln s`, `L_h = ω̄ + β L_{h−1}`, `ω̄ = ω + π x̄`, and `M` the
/// integral of `exp(c g(z))` against the normal density, at `ω = −0.15`, `π
/// x̄ = 0.2·0.5`, `α = 0.35`, `γ = −0.25`, `β = 0.8`, `s = 1.7`.
#[test]
fn an_egarch_forecast_is_nelsons_closed_form() {
    let mut c = cfg(GarchVol::Egarch, vec![2, 9, 1, 4]);
    c.n_inputs = 1;
    let theta = [-0.15, 0.35, -0.25, 0.8, 0.2];
    let out = run(&c, &theta, &[0.5], &Filter::empty(), 1.7);
    let want = [
        (1.5524472651427206, 3.2524472651427206),
        (1.050201924456675, 11.673654079696827),
        (1.7, 1.7),
        (1.3231499021148459, 6.00187527337732),
    ];
    for ((f, sum), (wf, wsum)) in out.into_iter().zip(want) {
        near(f, wf, 1e-13, "variance");
        near(sum, wsum, 1e-13, "sum");
    }
}

/// FIGARCH's forecast at row `h` is `ω/(1 − β) + Σ_{j≤M} λ_j ê`, `ê` a
/// forecast at or after the row read and the ring's squared residual before
/// it, the ring read from its head; `λ_1 = φ − β + d`, `λ_j = β λ_{j−1} +
/// δ_j − φ δ_{j−1}`, `δ_j = d Π_{i=2..j} (i − 1 − d)/i`.
#[test]
fn a_figarch_forecast_is_its_arch_infinity_sum() {
    let m = 5;
    let (omega, phi, d, beta) = (0.2, 0.2, 0.45, 0.3);
    let theta = [omega, phi, d, beta];
    let delta = |j: usize| {
        d * (2..=j)
            .map(|i| (i as f64 - 1.0 - d) / i as f64)
            .product::<f64>()
    };
    let mut lam = vec![0.0, phi - beta + d];
    for j in 2..=m {
        lam.push(beta * lam[j - 1] + delta(j) - phi * delta(j - 1));
    }
    assert!(lam[1..].iter().all(|l| *l > 0.0), "{lam:?}");
    let mut filter = Filter::new(GarchVol::Figarch, 4, m, 1.0);
    filter.ring = vec![0.3, 2.5, 0.7, 1.9, 4.2];
    filter.head = 2;
    // the j-th squared residual back, the newest first
    let back = |j: usize| [0.7, 1.9, 4.2, 0.3, 2.5][j - 1];
    let s = 1.3;
    let mut f = vec![s];
    for i in 1..12 {
        let mut v = omega / (1.0 - beta);
        for j in 1..=m {
            v += lam[j] * if j <= i { f[i - j] } else { back(j - i) };
        }
        f.push(v);
    }
    let hs = vec![12, 1, 3, 7];
    let c = cfg(GarchVol::Figarch, hs.clone());
    let out = run(&c, &theta, &[], &filter, s);
    for (&h, &(got, sum)) in hs.iter().zip(&out) {
        near(got, f[h - 1], 1e-14, &format!("h {h}"));
        near(
            sum,
            crate::oracle::sum(f[..h].iter().copied()),
            1e-14,
            &format!("sum {h}"),
        );
    }
}

/// The work of a step: 4 multiply-adds for GARCH and GJR, four `exp`/`erfc`
/// calls and an `exp` for EGARCH, a dot product over `M` lags for FIGARCH;
/// the work of a target's forecasts is the largest horizon times that.
#[test]
fn a_steps_work_is_its_forms() {
    assert_eq!(LIBM_CALL_COST, 32);
    assert_eq!(HORIZON_WORK, 1 << 20);
    assert_eq!(HORIZON_WORK_CEILING, 1 << 30);
    assert_eq!(MAX_HORIZONS, 64);
    assert_eq!(step_cost(GarchVol::Garch, 0), 4);
    assert_eq!(step_cost(GarchVol::Gjr, 0), 4);
    assert_eq!(step_cost(GarchVol::Egarch, 0), 164);
    assert_eq!(step_cost(GarchVol::Figarch, 1000), 1002);
    assert_eq!(work(&cfg(GarchVol::Garch, vec![3, 10, 2])), 40);
    assert_eq!(work(&cfg(GarchVol::Egarch, vec![7, 1])), 7 * 164);
    assert_eq!(work(&cfg(GarchVol::Figarch, vec![4])), 4 * 7);
    assert_eq!(work(&cfg(GarchVol::Gjr, Vec::new())), 0);
}

/// The spec's checks, each on both sides of its threshold: at most 64
/// horizons, none 0 and none twice; `max_forecast_work` above 0 and at most
/// 2³⁰; and the largest horizon's work at most that.
#[test]
fn a_specs_horizons_are_checked_on_both_sides_of_each_bound() {
    let ok = |hs: Vec<usize>, cap: Option<u64>| {
        let mut c = cfg(GarchVol::Garch, hs);
        c.max_forecast_work = cap;
        check(&c)
    };
    assert_eq!(ok(Vec::new(), None), Ok(()));
    assert_eq!(ok((1..=64).collect(), None), Ok(()));
    assert!(
        ok((1..=65).collect(), None)
            .unwrap_err()
            .contains("at most 64")
    );
    assert!(ok(vec![3, 0], None).unwrap_err().contains("at least 1"));
    assert!(ok(vec![3, 2, 3], None).unwrap_err().contains("twice"));
    assert_eq!(ok(vec![3, 2], None), Ok(()));
    assert!(ok(vec![1], Some(0)).unwrap_err().contains("above 0"));
    assert_eq!(ok(vec![1], Some(4)), Ok(()));
    assert_eq!(ok(vec![1], Some(1 << 30)), Ok(()));
    assert!(
        ok(vec![1], Some((1 << 30) + 1))
            .unwrap_err()
            .contains("2^30")
    );
    // 10 rows of 4 multiply-adds: at the cap, not over it
    assert_eq!(ok(vec![10], Some(40)), Ok(()));
    let over = ok(vec![10], Some(39)).unwrap_err();
    assert!(over.contains("would take 40 multiply-adds"), "{over}");
    assert!(over.contains("horizon to 9 or below"), "{over}");
    // the default cap is 2^20, which 2^18 rows of 4 reach
    assert_eq!(ok(vec![1 << 18], None), Ok(()));
    assert!(ok(vec![(1 << 18) + 1], None).is_err());
    let mut e = cfg(GarchVol::Egarch, vec![10]);
    e.max_forecast_work = Some(1000);
    let msg = check(&e).unwrap_err();
    assert!(msg.contains("four exp and erfc calls"), "{msg}");
    assert!(msg.contains("counted as 32"), "{msg}");
    let mut f = cfg(GarchVol::Figarch, vec![10]);
    f.max_forecast_work = Some(10);
    let msg = check(&f).unwrap_err();
    assert!(msg.contains("a dot product over 5 lags"), "{msg}");
}

/// A state of before the horizons named one row count ahead: above 1 it is
/// that one horizon; 1 or 0 is none. A list reads as itself.
#[test]
fn a_states_one_horizon_reads_as_a_list_of_it() {
    #[derive(serde::Deserialize)]
    struct W {
        #[serde(deserialize_with = "super::horizons::read")]
        h: Vec<usize>,
    }
    #[derive(serde::Serialize)]
    struct One {
        h: usize,
    }
    #[derive(serde::Serialize)]
    struct Many {
        h: Vec<usize>,
    }
    let read = |bytes: Vec<u8>| rmp_serde::from_slice::<W>(&bytes).unwrap().h;
    for (old, want) in [(0, vec![]), (1, vec![]), (2, vec![2]), (7, vec![7])] {
        let bytes = rmp_serde::to_vec_named(&One { h: old }).unwrap();
        assert_eq!(read(bytes), want, "{old}");
    }
    for list in [vec![], vec![0], vec![1], vec![5, 2]] {
        let bytes = rmp_serde::to_vec_named(&Many { h: list.clone() }).unwrap();
        assert_eq!(read(bytes), list);
    }
}

/// The sum to a horizon is compensated, in each form's pass: over 200,000
/// rows it is the exact sum of the variances (`oracle::sum`) to two
/// roundings, where a plain running sum of the same numbers is more than 100
/// of them off. Each term is its recursion's, to the bit at the last row.
#[test]
fn a_long_sum_is_the_variances_exact_sum_to_a_rounding() {
    let n = 200_000;
    for s in [0.3, 25.0] {
        let garch = {
            let (omega, alpha, beta) = (0.01, 0.0993, 0.9);
            let mut f = vec![s];
            for i in 1..n {
                f.push(omega + (alpha + beta) * f[i - 1]);
            }
            let theta = vec![omega, alpha, beta];
            (GarchVol::Garch, theta, f, Filter::empty())
        };
        let egarch = {
            let theta = vec![-0.02, 0.2, -0.1, 0.97];
            let (mut ln_s, mut prod, mut c) = (super::math::ln(s), 1.0, 1.0);
            let mut f = vec![s];
            for _ in 1..n {
                prod *= egarch_mgf(theta[1], theta[2], c);
                c *= theta[3];
                ln_s = theta[0] + theta[3] * ln_s;
                f.push(super::math::exp(ln_s) * prod);
            }
            (GarchVol::Egarch, theta, f, Filter::empty())
        };
        let figarch = {
            let theta = vec![0.01, 0.2, 0.45, 0.3];
            let mut lam = Vec::new();
            figarch_weights(&theta, 5, false, |_, l, _, _, _| lam.push(l.max(0.0)));
            let mut filter = Filter::new(GarchVol::Figarch, 4, 5, 1.0);
            filter.ring = vec![0.3, 2.5, 0.7, 1.9, 4.2];
            let mut f = vec![s];
            for i in 1..n {
                let mut v = theta[0] / (1.0 - theta[3]);
                for j in 1..=5 {
                    let x = if j <= i { f[i - j] } else { filter.back(j - i) };
                    v += lam[j - 1] * x;
                }
                f.push(v);
            }
            (GarchVol::Figarch, theta, f, filter)
        };
        for (vol, theta, f, filter) in [garch, egarch, figarch] {
            let out = run(&cfg(vol, vec![n]), &theta, &[], &filter, s);
            let at = format!("{vol:?} {s}");
            assert_eq!(out[0].0.to_bits(), f[n - 1].to_bits(), "{at}");
            let want = crate::oracle::sum(f.iter().copied());
            let naive: f64 = f.iter().sum();
            assert!(
                (naive - want).abs() > 100.0 * f64::EPSILON * want,
                "{at}: {naive} {want}"
            );
            let sum = out[0].1;
            assert!(
                (sum - want).abs() <= 2.0 * f64::EPSILON * want,
                "{at}: {sum} against {want}"
            );
        }
    }
}
