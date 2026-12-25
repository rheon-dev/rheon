//! Review 584's `hmm` findings (M2), each test written before its fix: it
//! failed on the build before it, for the review's reason.

use super::*;
use crate::OnlineModel;

fn cfg(d: usize) -> HmmCfg {
    HmmCfg {
        n_features: d,
        k: 2,
        decay: Decay::Halflife(50.0),
        covariance: Covariance::Full,
        precision_prior: 1e-3,
        min_weight: 0.0,
        learn: true,
        transition_prior: 1.0,
        transition: None,
        means: None,
        covs: None,
        warm_rows: 10,
        seed_rule: SeedRule::First,
        seed: 7,
        tvtp: None,
        prior_rows: None,
        warm_clock: None,
        extras: None,
    }
}

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 11) as f64) / ((1u64 << 53) as f64)
}

/// M2-4: at `means_weight = 0` the given means weigh nothing, so the
/// first learned row's step has `a = 0, b = 1` and every state with any
/// posterior took that row as its mean: after one row all the means were
/// equal. A weight of 0 is refused, by name and with the reason, in every
/// shape; the default weight keeps the states apart.
#[test]
fn a_means_weight_of_zero_is_refused() {
    for covariance in [
        Covariance::Full,
        Covariance::Diagonal,
        Covariance::Spherical,
    ] {
        let with = |mw: Option<f64>| HmmCfg {
            covariance,
            means: Some(vec![-1.0, 1.0]),
            covs: Some(vec![1.0, 1.0]),
            extras: mw.map(|mw| {
                Box::new(HmmCfgExtras {
                    means_weight: Some(mw),
                    ..Default::default()
                })
            }),
            ..cfg(1)
        };
        let e = Hmm::new(with(Some(0.0))).unwrap_err();
        assert!(e.contains("means_weight must be finite and above 0"), "{e}");
        let mut m = Hmm::new(with(None)).unwrap();
        m.step(&[0.3], &[], 1.0, 1.0);
        let (a, b) = (m.state_means(0)[0], m.state_means(1)[0]);
        assert!((a - b).abs() > 0.5, "{covariance:?}: {a} {b}");
    }
}

/// A new model's configuration, with the refusal a load is spared.
fn checked(cfg: HmmCfg) -> Result<Hmm, String> {
    let m = Hmm::new(cfg.clone())?;
    cfg.refuse_warm_rows()?;
    Ok(m)
}

/// M2-5: `warm_rows` sized a buffer nothing held, where `kmeans` holds
/// its own to [`crate::KMeans::WARM_BUDGET_MIB`] when the spec is built. A
/// `warm_rows` past it is refused in `kmeans`' words; the largest that fits
/// is taken.
#[test]
fn warm_rows_past_the_warm_up_budget_is_refused() {
    let d = 50;
    let row = crate::KMeans::warm_mib(1, d);
    let most = (crate::KMeans::WARM_BUDGET_MIB / row).floor() as usize;
    let e = checked(HmmCfg {
        warm_rows: 1_000_000_000,
        ..cfg(d)
    })
    .unwrap_err();
    assert!(e.contains("which seed the states, would take"), "{e}");
    assert!(
        e.contains(&format!("Set warm_rows to {most} or below")),
        "{e}"
    );
    assert!(
        checked(HmmCfg {
            warm_rows: most + 1,
            ..cfg(d)
        })
        .is_err()
    );
    assert!(
        checked(HmmCfg {
            warm_rows: most,
            ..cfg(d)
        })
        .is_ok()
    );
    // A written max_state_bytes past the budget is the budget (PLAN 700):
    // twice it takes twice the rows, and one row more is refused naming it.
    let cap = (2 * (crate::KMeans::WARM_BUDGET_MIB as u64)) << 20;
    let twice = ((2.0 * crate::KMeans::WARM_BUDGET_MIB) / row).floor() as usize;
    let capped = |warm_rows| HmmCfg {
        warm_rows,
        extras: Some(Box::new(HmmCfgExtras {
            max_state_bytes: Some(cap),
            ..Default::default()
        })),
        ..cfg(d)
    };
    assert!(checked(capped(most + 1)).is_ok());
    assert!(checked(capped(twice)).is_ok());
    let e = checked(capped(twice + 1)).unwrap_err();
    assert!(e.contains("or raise max_state_bytes"), "{e}");
    assert!(
        e.contains(&format!("Set warm_rows to {twice} or below")),
        "{e}"
    );
    // A warm-up over a span is held as the rows come, not here.
    assert!(
        checked(HmmCfg {
            warm_rows: 1_000_000_000,
            warm_clock: Some(5.0),
            ..cfg(d)
        })
        .is_ok()
    );
}

/// Batch forward-backward over `f` (each row's state densities) with each
/// row's own matrix `pis[s]`, from a uniform start, as the filter starts:
/// `γ_{s|t}` for every `s <= t`. The definition, written out.
fn forward_backward(f: &[Vec<f64>], pis: &[Vec<f64>], k: usize) -> Vec<Vec<f64>> {
    let n = f.len();
    let norm = |v: &mut Vec<f64>| {
        let s: f64 = v.iter().sum();
        v.iter_mut().for_each(|x| *x /= s);
    };
    let mut alpha: Vec<Vec<f64>> = Vec::with_capacity(n);
    let mut prev = vec![1.0 / k as f64; k];
    for s in 0..n {
        let mut a: Vec<f64> = (0..k)
            .map(|l| (0..k).map(|i| prev[i] * pis[s][i * k + l]).sum::<f64>() * f[s][l])
            .collect();
        norm(&mut a);
        prev = a.clone();
        alpha.push(a);
    }
    let mut beta = vec![vec![1.0; k]; n];
    for s in (1..n).rev() {
        let mut b: Vec<f64> = (0..k)
            .map(|i| {
                (0..k)
                    .map(|j| pis[s][i * k + j] * f[s][j] * beta[s][j])
                    .sum()
            })
            .collect();
        norm(&mut b);
        beta[s - 1] = b;
    }
    (0..n)
        .map(|s| {
            let mut g: Vec<f64> = (0..k).map(|i| alpha[s][i] * beta[s][i]).collect();
            norm(&mut g);
            g
        })
        .collect()
}

/// M2-1: under `tvtp` each row's matrix is `softmax(A + B·z_t)`, so the
/// smoothed posterior of row `t − L` reads `Π(z_{t−L+1}) .. Π(z_t)` in its
/// backward pass; the smoother read row `t`'s for every step. Held to
/// batch forward-backward with each row's own matrix, at fixed parameters
/// (the review's stream: two states, `B = [[3, −3], [−3, 3]]`, `z = ±1`, lag
/// 3, 40 rows; the build before was off by up to 0.9997).
#[test]
fn the_smoother_reads_each_lagged_row_through_its_own_tvtp_matrix() {
    let (k, lag) = (2usize, 3usize);
    let (a, b) = (vec![0.0; 4], vec![3.0, -3.0, -3.0, 3.0]);
    let ridge = 1e-3;
    let mut m = Hmm::new(HmmCfg {
        learn: false,
        means: Some(vec![-1.0, 1.0]),
        covs: Some(vec![1.0, 1.0]),
        tvtp: Some((a.clone(), b.clone())),
        extras: Some(Box::new(HmmCfgExtras {
            smooth_lag: Some(lag),
            ..Default::default()
        })),
        ..cfg(1)
    })
    .unwrap();
    let mut rng = 11u64;
    let (mut f, mut pis) = (Vec::new(), Vec::new());
    let mut worst: f64 = 0.0;
    for t in 0..40 {
        let z = if lcg(&mut rng) < 0.5 { -1.0 } else { 1.0 };
        let x = 2.0 * lcg(&mut rng) - 1.0;
        pis.push(
            (0..k * k)
                .map(|rc| {
                    let r = rc / k;
                    let den: f64 = (0..k)
                        .map(|c| (a[r * k + c] + b[r * k + c] * z).exp())
                        .sum();
                    (a[rc] + b[rc] * z).exp() / den
                })
                .collect::<Vec<f64>>(),
        );
        f.push(
            [-1.0, 1.0]
                .iter()
                .map(|mu: &f64| (-0.5 * (x - mu).powi(2) / (1.0 + ridge)).exp())
                .collect::<Vec<f64>>(),
        );
        let out = m.step(&[x], &[Some(z)], 1.0, 1.0).pred;
        let sm = &out[out.len() - k..];
        if t < lag {
            assert!(sm.iter().all(|v| v.is_nan()), "row {t}");
            continue;
        }
        let want = &forward_backward(&f, &pis, k)[t - lag];
        for c in 0..k {
            worst = worst.max((sm[c] - want[c]).abs());
        }
    }
    assert!(worst < 1e-12, "worst {worst}");
}

/// M2-8: the ring kept likelihoods scaled about the row's largest density,
/// so a row 1,250 nats nearer a state the chain cannot reach left every
/// reachable state's 0: the anchor's step failed, kept a stale anchor, and
/// the smoother reported a label beside a null posterior. Three states,
/// left to right with no way back, the chain in the last: the row near the
/// first is still read, in the last state, and every label reported has a
/// posterior.
#[test]
fn a_row_near_a_state_the_chain_cannot_reach_is_smoothed() {
    let lag = 2;
    let mut m = Hmm::new(HmmCfg {
        k: 3,
        learn: false,
        transition_prior: 0.0,
        transition: Some(vec![0.5, 0.5, 0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 1.0]),
        means: Some(vec![0.0, 25.0, 50.0]),
        covs: Some(vec![1.0, 1.0, 1.0]),
        extras: Some(Box::new(HmmCfgExtras {
            smooth_lag: Some(lag),
            ..Default::default()
        })),
        ..cfg(1)
    })
    .unwrap();
    let mut smoothed = crate::Smoothed::default();
    let mut emitted = 0;
    for (t, x) in [50.0, 50.0, 50.0, 0.0, 50.0, 50.0, 50.0]
        .into_iter()
        .enumerate()
    {
        let out = m.step(&[x], &[], 1.0, 1.0).pred;
        let sm = &out[out.len() - 3..];
        assert!(m.smoothed_into(&mut smoothed));
        assert_eq!(
            smoothed.emitted[0],
            sm.iter().all(|v| v.is_finite()),
            "row {t}"
        );
        if t >= lag {
            assert!(
                sm[0] == 0.0 && sm[1] < 1e-100 && sm[2] == 1.0,
                "row {t}: {sm:?}"
            );
            emitted += 1;
        }
    }
    assert_eq!(emitted, 5);
}

/// M2-9: one `max_state_bytes` capped both the smoother (256 KB by default)
/// and a warm-up over a span (256 MiB by default, above the 64 MiB the option
/// was then held to), so a cap sized for a smoother cut the warm-up a
/// thousandfold. It caps the smoother alone; the warm-up is held to
/// `kmeans`' budget, as `kmeans` holds its own, and a cap without a
/// smoother is refused, saying so.
#[test]
fn max_state_bytes_caps_the_smoother_and_the_warm_up() {
    // One key, the group's cap, for every part of the state the data or the
    // settings size (review 584, X3 rule 2): a warm_span's rows are held to
    // it as the smoother is, and it applies with no smoother.
    let with = |lag: Option<usize>| HmmCfg {
        warm_clock: Some(86_400.0),
        extras: Some(Box::new(HmmCfgExtras {
            smooth_lag: lag,
            max_state_bytes: Some(1_000_000),
            ..Default::default()
        })),
        ..cfg(20)
    };
    let m = Hmm::new(with(Some(5000))).unwrap();
    assert_eq!(m.warm_cap(), 1_000_000);
    let m = Hmm::new(with(None)).unwrap();
    assert_eq!(m.warm_cap(), 1_000_000);
    // Left out, the warm-up is held to every model's default.
    let m = Hmm::new(HmmCfg {
        warm_clock: Some(86_400.0),
        ..cfg(20)
    })
    .unwrap();
    assert_eq!(m.warm_cap(), crate::clock_span::DEFAULT_STATE_BYTES);
    // The smoother is still held to it.
    let e = Hmm::new(with(Some(100_000))).unwrap_err();
    assert!(e.contains("past max_state_bytes of 1000000"), "{e}");
}

/// A standard normal draw (Box–Muller over [`lcg`]).
fn normal(rng: &mut u64) -> f64 {
    let u = lcg(rng).max(1e-300);
    let v = lcg(rng);
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

/// The review's study stream (M2-2): two regimes switching with chance
/// `switch` a row, `d` features equicorrelated at `rho` within each (one
/// common factor), the means `±sep` along the contrast `(1, −1, 1, ..)`.
/// `absent`: regime 0 alone over `[lo, hi)` and regime 1 alone after it.
pub(super) fn study_stream(
    seed: u64,
    n: usize,
    d: usize,
    rho: f64,
    sep: f64,
    absent: Option<(usize, usize)>,
) -> (Vec<Vec<f64>>, Vec<usize>) {
    let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xD1B5_4A32_D192_ED03;
    let mut st = vec![0usize; n];
    for i in 1..n {
        st[i] = if lcg(&mut rng) < 0.02 {
            1 - st[i - 1]
        } else {
            st[i - 1]
        };
    }
    if let Some((lo, hi)) = absent {
        st[lo..hi].iter_mut().for_each(|s| *s = 0);
        st[hi..].iter_mut().for_each(|s| *s = 1);
    }
    let x = st
        .iter()
        .map(|&s| {
            let g = normal(&mut rng);
            (0..d)
                .map(|i| {
                    let v = if i % 2 == 0 { 1.0 } else { -1.0 };
                    let m = if s == 1 { sep } else { -sep };
                    rho.sqrt() * g + (1.0 - rho).sqrt() * normal(&mut rng) + m * v
                })
                .collect()
        })
        .collect();
    (x, st)
}

/// The prior a study runs under: `diag(ψ)` with every row at full weight
/// (the build before review 584), or the pooled target with each row
/// winsorized.
#[derive(Clone, Copy, Debug)]
pub(super) enum Variant {
    Diagonal,
    Pooled,
}

/// `f` run with the update the variant names: unbounded but for `Pooled`.
pub(super) fn under<T>(variant: Variant, f: impl FnOnce() -> T) -> T {
    let unbounded = !matches!(variant, Variant::Pooled);
    stabilized::UNBOUNDED.with(|c| c.set(unbounded));
    let out = f();
    stabilized::UNBOUNDED.with(|c| c.set(false));
    out
}

/// A model of `d` features and half-life `h` seeded from the first `warm`
/// rows' true labels, as the seeding seeds from its own assignment, so the
/// seeding is not what is measured.
pub(super) fn seeded_from_labels(
    d: usize,
    h: f64,
    x: &[Vec<f64>],
    st: &[usize],
    warm: usize,
    variant: Variant,
) -> Hmm {
    let c = HmmCfg {
        decay: Decay::Halflife(h),
        warm_rows: warm,
        ..cfg(d)
    };
    let mut m = match variant {
        Variant::Diagonal => diagonal_target(|| Hmm::new(c)).unwrap(),
        Variant::Pooled => Hmm::new(c).unwrap(),
    };
    for (xi, &s) in x[..warm].iter().zip(st) {
        m.states[s].update(xi, 1.0, 1.0);
        m.n_eff += 1.0;
    }
    m.seeded = true;
    if m.stabilized.is_some() {
        m.seed_stabilized();
    }
    m.factors.clear();
    m.take_up_factors();
    m
}

/// The share of rows from `lo` whose predicted state is the true one.
pub(super) fn study_share(
    m: &mut Hmm,
    x: &[Vec<f64>],
    st: &[usize],
    from: usize,
    lo: usize,
) -> f64 {
    let k = m.cfg.k;
    let mut hit = 0usize;
    for (t, xi) in x.iter().enumerate().skip(from) {
        let out = m.step(xi, &[], 1.0, 1.0).pred;
        if t >= lo && out[2 * k] as usize == st[t] {
            hit += 1;
        }
    }
    hit as f64 / (x.len() - lo) as f64
}

/// The review's extreme-row streams (M2-3): the how-to's two regimes at
/// `±0.75` in two features, switching with chance 0.005 a row, one row at
/// `(1000, 1000)` (`k = 2`); or three regimes at `(−1.5, −1.5)`, `(1.5, 1.5)`
/// and `(1.5, −1.5)`, switching with chance 0.02 to any, one row at
/// `(big, big)` (`k = 3`). Row `at` is the extreme one.
pub(super) fn extreme_stream(
    seed: u64,
    k: usize,
    n: usize,
    at: usize,
    big: f64,
) -> (Vec<Vec<f64>>, Vec<usize>) {
    let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x2545_F491_4F6C_DD1D;
    let (switch, c): (f64, &[[f64; 2]]) = if k == 2 {
        (0.005, &[[-0.75, -0.75], [0.75, 0.75]])
    } else {
        (0.02, &[[-1.5, -1.5], [1.5, 1.5], [1.5, -1.5]])
    };
    let mut st = vec![0usize; n];
    for i in 1..n {
        st[i] = if lcg(&mut rng) < switch {
            if k == 2 {
                1 - st[i - 1]
            } else {
                (lcg(&mut rng) * 3.0) as usize % 3
            }
        } else {
            st[i - 1]
        };
    }
    let mut x: Vec<Vec<f64>> = st
        .iter()
        .map(|&s| c[s].iter().map(|m| m + normal(&mut rng)).collect())
        .collect();
    x[at] = vec![big, big];
    (x, st)
}

/// The share of rows in `[lo, hi)` in their true state, under the best
/// relabelling of the states.
pub(super) fn relabelled_share(
    states: &[usize],
    st: &[usize],
    k: usize,
    lo: usize,
    hi: usize,
) -> f64 {
    let perms: Vec<Vec<usize>> = if k == 2 {
        vec![vec![0, 1], vec![1, 0]]
    } else {
        vec![
            vec![0, 1, 2],
            vec![0, 2, 1],
            vec![1, 0, 2],
            vec![1, 2, 0],
            vec![2, 0, 1],
            vec![2, 1, 0],
        ]
    };
    perms
        .iter()
        .map(|p| (lo..hi).filter(|&t| p[states[t]] == st[t]).count() as f64 / (hi - lo) as f64)
        .fold(0.0, f64::max)
}

/// A seeded run over `x`: the predicted state of every row, and `ψ` after
/// each row.
pub(super) fn run_seeded(cfg_: HmmCfg, x: &[Vec<f64>], v: Variant) -> (Vec<usize>, Vec<Vec<f64>>) {
    under(v, || run_seeded_in(cfg_, x, v))
}

fn run_seeded_in(cfg_: HmmCfg, x: &[Vec<f64>], v: Variant) -> (Vec<usize>, Vec<Vec<f64>>) {
    let k = cfg_.k;
    let mut m = match v {
        Variant::Diagonal => diagonal_target(|| Hmm::new(cfg_)).unwrap(),
        Variant::Pooled => Hmm::new(cfg_).unwrap(),
    };
    let mut states = Vec::with_capacity(x.len());
    let mut psi = Vec::with_capacity(x.len());
    for xi in x {
        let out = m.step(xi, &[], 1.0, 1.0).pred;
        states.push(if out[2 * k].is_nan() {
            0
        } else {
            out[2 * k] as usize
        });
        psi.push(m.stabilized().map_or_else(Vec::new, |s| s.psi().to_vec()));
    }
    (states, psi)
}

thread_local! {
    /// Set by a test: the stabilized prior's target is `diag(ψ)` under
    /// `full` too, as a build before the pooled target read it.
    pub(super) static DIAGONAL_TARGET: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// `f` run as a build before the pooled target ran it ([`DIAGONAL_TARGET`]).
pub(super) fn diagonal_target<T>(f: impl FnOnce() -> T) -> T {
    DIAGONAL_TARGET.with(|c| c.set(true));
    let out = f();
    DIAGONAL_TARGET.with(|c| c.set(false));
    out
}

/// The worst gap, over `n` rows of blobs at `d` features, between the
/// pooled target's factor form and its exact recursion in co-moments: in
/// each row's `loglik`, relative, and in its filtered posterior.
fn pooled_factor_gap(d: usize, decay: Decay, n: usize, eager: bool, pooled: bool) -> (f64, f64) {
    use super::tests_factor::{blobs, wide};
    stabilized::EAGER.with(|c| c.set(eager));
    DIAGONAL_TARGET.with(|c| c.set(!pooled));
    let mut m = Hmm::new(wide(d, decay)).unwrap();
    let mut e = Hmm::new_comoments(wide(d, decay)).unwrap();
    DIAGONAL_TARGET.with(|c| c.set(false));
    let (mut score, mut post) = (0f64, 0f64);
    for (i, (x, dt)) in blobs(d, n, 3).iter().enumerate() {
        let w = if i % 23 == 11 { 0.0 } else { 1.0 };
        let dt = match i {
            _ if i == n / 3 => 1060.0 * 20.0,
            _ if i % 97 == 50 => 200.0,
            _ => *dt,
        };
        let (a, b) = (m.step(x, &[], dt, w), e.step(x, &[], dt, w));
        if m.seeded && a.pred[5].is_finite() {
            assert!(m.factored() && !e.factored());
            score = score.max((a.pred[5] - b.pred[5]).abs() / (1.0 + b.pred[5].abs()));
            post = post.max((a.pred[0] - b.pred[0]).abs());
        }
    }
    stabilized::EAGER.with(|c| c.set(false));
    assert_eq!(m.stabilized().is_some_and(Stabilized::pooled), pooled);
    (score, post)
}

/// M2-2: under the pooled target the factor form holds `W·M +
/// diag(√f)·R_f·diag(√f)` and moves both `f` and `R_f` to their targets.
/// Topped up before every read it is the exact recursion in co-moments to
/// rounding; lazily, the form as built, within what the diagonal target's
/// form keeps on the same rows.
#[test]
fn the_pooled_factor_form_holds_the_exact_recursion() {
    // 13 features, the first the factor form takes.
    for d in [13] {
        for decay in [Decay::Halflife(20.0), Decay::Halflife(500.0)] {
            let eager = pooled_factor_gap(d, decay, 600, true, true);
            let lazy = pooled_factor_gap(d, decay, 600, false, true);
            let diagonal = pooled_factor_gap(d, decay, 600, false, false);
            println!(
                "{d} {decay:?}: eager {eager:?}, lazy {lazy:?}, the diagonal target's {diagonal:?}"
            );
            assert!(
                eager.0 < 1e-11 && eager.1 < 1e-9,
                "{d} {decay:?}: {eager:?}"
            );
            // Measured 2026-12-01 (arm64, 600 rows of blobs, a gap of 1,060
            // half-lives): lazily within 0.052 of `loglik` (relative) and
            // 0.090 of a posterior, where the diagonal target's form is
            // within 0.066 and 0.23 on the same rows.
            assert!(lazy.0 < 0.06 && lazy.1 < 0.1, "{d} {decay:?}: {lazy:?}");
        }
    }
}

/// The share of rows in their true state, the mean over `seeds` of the
/// review's study stream ([`study_stream`]), seeded at the true labels.
fn study_mean(v: Variant, d: usize, rho: f64, sep: f64, h: f64, seeds: u64, absent: bool) -> f64 {
    (0..seeds)
        .map(|seed| {
            let (n, window) = if absent {
                let hi = 1500 + (20.0 * h) as usize;
                (hi + 300, Some((1500, hi)))
            } else {
                (4000, None)
            };
            let (x, st) = study_stream(seed, n, d, rho, sep, window);
            under(v, || {
                let mut m = seeded_from_labels(d, h, &x, &st, 500, v);
                let lo = window.map_or(500, |(_, hi)| hi + 5);
                study_share(&mut m, &x, &st, 500, lo)
            })
        })
        .sum::<f64>()
        / seeds as f64
}

/// M2-2: regimes whose features share a strong correlation (0.8, one
/// common factor), apart along the contrast. The diagonal target shrank
/// that correlation by the prior's share in every state and the states ran
/// together; the pooled target keeps it. Below the factor form's width and
/// at it, a short memory; with the features independent the two targets
/// read alike. Measured 2026-12-01 (10 seeds): 8 features at a half-life of
/// 30, 0.93 against 0.51; 16 at 60, 0.93 against 0.52; independent, 0.899
/// against 0.899.
#[test]
fn regimes_that_share_a_correlation_stay_apart_under_the_pooled_target() {
    let pooled = study_mean(Variant::Pooled, 8, 0.8, 0.2, 30.0, 3, false);
    let diagonal = study_mean(Variant::Diagonal, 8, 0.8, 0.2, 30.0, 3, false);
    assert!(
        pooled > 0.88 && diagonal < 0.65,
        "8 features: {pooled} {diagonal}"
    );
    let pooled = study_mean(Variant::Pooled, 4, 0.0, 0.5, 30.0, 3, false);
    let diagonal = study_mean(Variant::Diagonal, 4, 0.0, 0.5, 30.0, 3, false);
    assert!(
        (pooled - diagonal).abs() < 0.01,
        "independent: {pooled} {diagonal}"
    );
}

/// [`regimes_that_share_a_correlation_stay_apart_under_the_pooled_target`]
/// in the factor form (16 features), and a regime absent for 20 half-lives
/// and back for 300 rows, which the diagonal target lost.
#[test]
#[ignore = "extended: correlated regimes in the factor form, and a returning one"]
fn correlated_regimes_in_the_factor_form_and_a_returning_one() {
    let pooled = study_mean(Variant::Pooled, 16, 0.8, 0.15, 60.0, 2, false);
    let diagonal = study_mean(Variant::Diagonal, 16, 0.8, 0.15, 60.0, 2, false);
    assert!(
        pooled > 0.88 && diagonal < 0.65,
        "16 features: {pooled} {diagonal}"
    );
    let pooled = study_mean(Variant::Pooled, 8, 0.8, 0.2, 100.0, 4, true);
    let diagonal = study_mean(Variant::Diagonal, 8, 0.8, 0.2, 100.0, 4, true);
    assert!(
        pooled > 0.5 && diagonal < 0.3,
        "returning: {pooled} {diagonal}"
    );
}

/// M2-3: one row at `(1000, 1000)` on the how-to's stream. Every row moved
/// the prior's scale at full weight, so that row took `ψ` from about 0.9
/// to 500 and every state's prior with it for ten half-lives; winsorized,
/// it moves `ψ` by at most `(c/κ − 1)·w/V` of itself, and a row of the
/// stream's own scale moves it as before.
#[test]
fn one_extreme_row_moves_the_prior_scale_by_a_bounded_step() {
    let c = HmmCfg {
        decay: Decay::Halflife(f64::INFINITY),
        warm_rows: 500,
        seed_rule: SeedRule::Lloyd,
        ..cfg(2)
    };
    let (x, _) = extreme_stream(0, 2, 2400, 2000, 1000.0);
    for v in [Variant::Diagonal, Variant::Pooled] {
        let (_, psi) = run_seeded(c.clone(), &x, v);
        let (before, after) = (psi[1999][0], psi[2000][0]);
        match v {
            Variant::Pooled => {
                // At no decay `V` is the rows learned, 2,000 by then, so
                // `w/V` is at most 1/1,500.
                let most = before * (1.0 + (stabilized::CAP / stabilized::KAPPA - 1.0) / 1500.0);
                assert!(after <= most && after < 1.5, "{v:?}: {before} to {after}");
            }
            _ => assert!(after > 300.0, "{v:?}: {before} to {after}"),
        }
    }
}

/// M2-3: three regimes and one row at `(300, 300)`. The state that takes it
/// is lost either way; the other two read a prior the row inflated, and
/// split the rows they held. Over the three half-lives after the row, the
/// share of rows in their true state, 12 seeds: measured 2026-12-01 at a
/// half-life of 100, 0.82 winsorized against 0.73 unbounded (0.94 before
/// the row).
#[test]
#[ignore = "extended: three regimes and one extreme row, 12 seeds"]
fn one_extreme_row_leaves_the_other_two_states_their_regimes() {
    let c = HmmCfg {
        k: 3,
        decay: Decay::Halflife(100.0),
        warm_rows: 500,
        seed_rule: SeedRule::Lloyd,
        ..cfg(2)
    };
    let share = |v: Variant| {
        (0..12)
            .map(|seed| {
                let (x, st) = extreme_stream(seed, 3, 2400, 2000, 300.0);
                let (s, _) = run_seeded(c.clone(), &x, v);
                relabelled_share(&s, &st, 3, 2001, 2301)
            })
            .sum::<f64>()
            / 12.0
    };
    let (bounded, unbounded) = (share(Variant::Pooled), share(Variant::Diagonal));
    assert!(bounded > unbounded + 0.05, "{bounded} {unbounded}");
}

/// M2-13: the fault streams the stabilized prior ended (review fable2's C2a
/// to C3b) under `tied`, the one learning shape left on the decaying ridge:
/// its pooled matrix and the factorization's jitter carry it, every row a
/// number and no row a failure.
#[test]
fn the_fault_streams_read_under_tied() {
    use super::tests_stabilized::{cfg as fault_cfg, run};
    let tied = |d: usize, hl: f64| HmmCfg {
        covariance: Covariance::Shared,
        ..fault_cfg(d, hl, Covariance::Full)
    };
    let constant = |_: usize, x: &mut Vec<f64>| {
        x[2] = 0.0;
        1.0
    };
    let gaps = |i: usize, _: &mut Vec<f64>| if (100..106).contains(&i) { 6000.0 } else { 1.0 };
    let stuck = |i: usize, x: &mut Vec<f64>| {
        if i >= 100 {
            let d = x.len();
            x[d - 1] = 0.25;
        }
        1.0
    };
    assert_eq!(run(tied(3, 2.0), false, 3000, constant), (0, 0), "C2a");
    assert_eq!(run(tied(13, 20.0), false, 1000, gaps), (0, 0), "C3a");
    assert_eq!(run(tied(13, 2.0), false, 6000, stuck), (0, 0), "C3b");
}
