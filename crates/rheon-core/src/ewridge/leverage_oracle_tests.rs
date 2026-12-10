//! The Gram leverage Cook's distance and DFBETAS read, without a prior
//! (PLAN 546, the mutants of 919dd7486): each slot's `x' Gd⁻¹ x`, `Gd⁻¹ x`
//! and `diag(Gd⁻¹)` against the decayed weighted Gram of the target's own
//! rows, written out from the definition and inverted by faer's partial-pivot
//! LU, over the forms a solve takes (centred or through the origin,
//! standardized or not, an equality constraint), several targets with gaps,
//! several feature sets and ridges, and a read some half-lives after the
//! last row.

use super::*;
use crate::lincon::LinearConstraints;
use crate::oracle;

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

const HALF_LIFE: f64 = 12.0;

fn cfg(k: usize, m: usize) -> EwRidgeCfg {
    EwRidgeCfg {
        n_features: k,
        n_targets: m,
        fit_intercept: true,
        decay: Decay::Halflife(HALF_LIFE),
        ridge: vec![0.0],
        feature_sets: vec![],
        standardize: false,
        ridge_scale: false,
        coef_prior: None,
        session_shrink: None,
        long_half_life: None,
        min_weight: 0.0,
        solve_every: 0.0,
        max_rows_between_solves: 1,
        solve_share: None,
        gram_block_rows: 0,
        target_gaps: TargetGaps::OwnRows,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        constraints: None,
        evidence: None,
        constraint: None,
        prior_weight: None,
        prior_include_intercept: true,
    }
}

struct Row {
    x: Vec<f64>,
    y: Vec<Option<f64>>,
    w: f64,
}

/// `n` rows of `k` features at different locations and scales, `m` targets
/// of which every later one misses some rows (a gap of its own).
fn stream(k: usize, m: usize, n: usize, seed: u64) -> Vec<Row> {
    let mut s = seed;
    let loc = [3.0, -2.0, 0.5, 1.5];
    let sd = [2.0, 0.5, 4.0, 1.0];
    (0..n)
        .map(|i| {
            let x: Vec<f64> = (0..k)
                .map(|f| loc[f % 4] + sd[f % 4] * (2.0 * lcg(&mut s) - 1.0))
                .collect();
            let y = (0..m)
                .map(|t| {
                    let gap = t > 0 && (i % 3 == t % 3 || (n / 3..n / 2).contains(&i));
                    (!gap)
                        .then(|| 1.0 + t as f64 + x[0] - 0.5 * x[1 % k] + 0.3 * (lcg(&mut s) - 0.5))
                })
                .collect();
            Row {
                x,
                y,
                w: 0.5 + lcg(&mut s),
            }
        })
        .collect()
}

/// `(Gd)⁻¹` over the `z` slots `zset` for target `j`: `Gd = λ Σ w_i
/// 2^{-(n-1-i)/h} z_i z_iᵀ` over the rows target `j` has, `λ` the read's
/// decay, with the constraint's projection `G⁻¹ − G⁻¹Cᵀ(C G⁻¹ Cᵀ)⁻¹C G⁻¹`
/// where there is one.
fn gram_inverse(
    rows: &[Row],
    j: usize,
    fit_intercept: bool,
    zset: &[usize],
    lam_read: f64,
    constraints: Option<&LinearConstraints>,
) -> Vec<f64> {
    let kk = zset.len();
    let n = rows.len();
    let step = 0.5f64.powf(1.0 / HALF_LIFE);
    let z_of = |r: &Row| -> Vec<f64> {
        zset.iter()
            .map(|&zi| {
                if fit_intercept {
                    if zi == 0 { 1.0 } else { r.x[zi - 1] }
                } else {
                    r.x[zi]
                }
            })
            .collect()
    };
    let mut g = vec![0.0; kk * kk];
    for (i, r) in rows.iter().enumerate() {
        if r.y[j].is_none() {
            continue;
        }
        let wt = r.w * step.powi((n - 1 - i) as i32) * lam_read;
        let z = z_of(r);
        for a in 0..kk {
            for b in 0..kk {
                g[a * kk + b] += wt * z[a] * z[b];
            }
        }
    }
    let mut inv = oracle::inverse(&g);
    if let Some(lc) = constraints {
        let off = usize::from(fit_intercept);
        for (crow, _) in lc.matrix.iter().zip(&lc.rhs) {
            // One row of `C`, over the slopes; the intercept's entry is 0.
            let c: Vec<f64> = zset
                .iter()
                .map(|&zi| if zi < off { 0.0 } else { crow[zi - off] })
                .collect();
            let gc: Vec<f64> = (0..kk)
                .map(|a| (0..kk).map(|b| inv[a * kk + b] * c[b]).sum())
                .collect();
            let cgc: f64 = gc.iter().zip(&c).map(|(a, b)| a * b).sum();
            for a in 0..kk {
                for b in 0..kk {
                    inv[a * kk + b] -= gc[a] * gc[b] / cgc;
                }
            }
        }
    }
    inv
}

fn feed(c: &EwRidgeCfg, rows: &[Row]) -> EwRidge {
    let mut m = EwRidge::new(c.clone()).unwrap();
    m.set_keep_factor(true);
    for r in rows {
        m.step(&r.x, &r.y, 1.0, r.w);
    }
    m
}

/// Every slot of a read against the definition, with and without the vectors.
fn check(c: &EwRidgeCfg, rows: &[Row], m: &EwRidge, x: &[f64], d_read: f64, what: &str) {
    let (nm, nc, k) = (c.n_targets, c.n_combos(), c.k_total());
    let (nr, off) = (c.ridge.len(), usize::from(c.fit_intercept));
    let lam = 0.5f64.powf(d_read / HALF_LIFE);
    let close = |a: f64, b: f64| (a - b).abs() <= 1e-8 * b.abs().max(1e-3);
    for need_vec in [false, true] {
        let (mut h, mut g, mut dg) = (Vec::new(), Vec::new(), Vec::new());
        assert!(m.row_gram_leverage_into(x, d_read, need_vec, &mut h, &mut g, &mut dg));
        assert_eq!(h.len(), nm * nc, "{what}");
        if need_vec {
            assert_eq!((g.len(), dg.len()), (nm * nc * k, nm * nc * k), "{what}");
        }
        for j in 0..nm {
            for ci in 0..nc {
                let slot = j * nc + ci;
                let fs = ci / nr;
                let mut zset = Vec::new();
                if c.fit_intercept {
                    zset.push(0);
                }
                if c.feature_sets.is_empty() {
                    zset.extend((0..c.n_features).map(|i| i + off));
                } else {
                    zset.extend(c.feature_sets[fs].1.iter().map(|&i| i + off));
                }
                let inv =
                    gram_inverse(rows, j, c.fit_intercept, &zset, lam, c.constraints.as_ref());
                let kk = zset.len();
                let z: Vec<f64> = zset
                    .iter()
                    .map(|&zi| {
                        if !c.fit_intercept {
                            x[zi]
                        } else if zi == 0 {
                            1.0
                        } else {
                            x[zi - 1]
                        }
                    })
                    .collect();
                let gx: Vec<f64> = (0..kk)
                    .map(|a| (0..kk).map(|b| inv[a * kk + b] * z[b]).sum())
                    .collect();
                let h_want: f64 = gx.iter().zip(&z).map(|(a, b)| a * b).sum();
                let tag = format!("{what} slot {slot} (target {j}, combo {ci})");
                assert!(close(h[slot], h_want), "{tag}: h {} vs {h_want}", h[slot]);
                if !need_vec {
                    continue;
                }
                for zi in 0..k {
                    let at = slot * k + zi;
                    match zset.iter().position(|&q| q == zi) {
                        Some(p) => {
                            assert!(
                                close(g[at], gx[p]),
                                "{tag}: G⁻¹x[{zi}] {} vs {}",
                                g[at],
                                gx[p]
                            );
                            let d_want = inv[p * kk + p];
                            assert!(
                                close(dg[at], d_want),
                                "{tag}: diag[{zi}] {} vs {d_want}",
                                dg[at]
                            );
                        }
                        None => {
                            assert!(
                                g[at].is_nan() && dg[at].is_nan(),
                                "{tag}: slot {zi} is no column"
                            );
                        }
                    }
                }
            }
        }
    }
}

/// **The leverage, `G⁻¹ x` and `diag(G⁻¹)` of every slot are the
/// definition's**, for each form a solve takes: centred and through the
/// origin, standardized or not; three features and three targets, two of
/// them missing rows of their own, read on the next row's clock and ten
/// half-lives on; two feature sets and two ridges, so a slot's place, `j ·
/// n_combos + c`, tells every pair apart (`c` over the sets, then the
/// ridges).
#[test]
fn the_slots_read_the_definition_over_every_form() {
    let (k, m_t) = (3, 3);
    let rows = stream(k, m_t, 90, 5);
    for fit_intercept in [true, false] {
        for standardize in [false, true] {
            let mut c = cfg(k, m_t);
            c.fit_intercept = fit_intercept;
            c.standardize = standardize;
            c.ridge = vec![0.0, 0.0];
            c.feature_sets = vec![("all".into(), vec![0, 1, 2]), ("two".into(), vec![2, 0])];
            let m = feed(&c, &rows);
            for d_read in [1.0, 10.0 * HALF_LIFE] {
                let what = format!("intercept {fit_intercept} std {standardize} d {d_read}");
                check(&c, &rows, &m, &[3.5, -1.2, 2.0], d_read, &what);
            }
        }
    }
}

/// The same under an equality constraint on the slopes (they sum to 1),
/// whose projected system is the one the row moves: three targets, two
/// ridges, centred or through the origin, standardized or not.
#[test]
fn the_slots_read_the_projected_system_under_a_constraint() {
    let (k, m_t) = (3, 3);
    let rows = stream(k, m_t, 90, 11);
    for fit_intercept in [true, false] {
        for standardize in [false, true] {
            let mut c = cfg(k, m_t);
            c.fit_intercept = fit_intercept;
            c.standardize = standardize;
            c.ridge = vec![0.0, 0.0];
            c.constraints = Some(LinearConstraints {
                matrix: vec![vec![1.0, 1.0, 1.0]],
                rhs: vec![1.0],
            });
            let m = feed(&c, &rows);
            for d_read in [1.0, 10.0 * HALF_LIFE] {
                let what =
                    format!("constrained, intercept {fit_intercept} std {standardize} d {d_read}");
                check(&c, &rows, &m, &[3.5, -1.2, 2.0], d_read, &what);
            }
        }
    }
}

/// A system through the origin on the sum scale (`ridge_scale`, which takes
/// one ridge and one feature set) keeps the Gram's weight as its `scale`, which
/// the leverage and both vectors carry; a centred one is built at 1.
#[test]
fn a_raw_system_on_the_sum_scale_reads_the_definition() {
    let (k, m_t) = (3, 3);
    let rows = stream(k, m_t, 90, 17);
    for fit_intercept in [true, false] {
        let mut c = cfg(k, m_t);
        c.fit_intercept = fit_intercept;
        c.ridge_scale = true;
        let m = feed(&c, &rows);
        for d_read in [1.0, 10.0 * HALF_LIFE] {
            let what = format!("sum scale, intercept {fit_intercept} d {d_read}");
            check(&c, &rows, &m, &[3.5, -1.2, 2.0], d_read, &what);
        }
    }
}

fn all_nan(v: &[f64]) -> bool {
    v.iter().all(|x| x.is_nan())
}

fn read(m: &EwRidge, x: &[f64], d: f64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let (mut h, mut g, mut dg) = (Vec::new(), Vec::new(), Vec::new());
    assert!(m.row_gram_leverage_into(x, d, true, &mut h, &mut g, &mut dg));
    (h, g, dg)
}

/// A prior-weighted model of two features whose second target has had no
/// row: it is read from its prior alone. Its two targets have two ridges
/// each, so a slot is `j * 2 + c`, four of them.
fn cold_second_target(priors: Vec<Vec<f64>>) -> (EwRidge, f64) {
    let tau = 10.0;
    let mut c = cfg(2, 2);
    c.ridge = vec![0.0, 0.0];
    c.prior_weight = Some(tau);
    let mut m = EwRidge::new(c).unwrap();
    m.set_keep_factor(true);
    m.set_dynamic_prior(Some(priors)).unwrap();
    let mut s = 23u64;
    for _ in 0..40 {
        let x = [3.0 + lcg(&mut s), lcg(&mut s) - 0.5];
        let y = 0.3 + 0.5 * x[0] + 0.1 * lcg(&mut s);
        m.step(&x, &[Some(y), None], 1.0, 1.0);
    }
    (m, tau)
}

/// A target with no weight is read from its prior alone, `[1, x] / τ` at its
/// own slots `j · n_combos + c`, every vector at the slot's own `k` entries.
#[test]
fn a_target_with_no_weight_reads_the_prior_at_its_own_slots() {
    let (m, tau) = cold_second_target(vec![vec![0.2; 3]; 2]);
    let x = [4.5, 0.8];
    let (h, g, dg) = read(&m, &x, 1.0);
    let zz = 1.0 + x[0] * x[0] + x[1] * x[1];
    for slot in [2, 3] {
        assert_eq!(h[slot], zz / tau, "h of slot {slot}: {h:?}");
        assert_eq!(
            g[slot * 3..(slot + 1) * 3],
            [1.0 / tau, x[0] / tau, x[1] / tau],
            "G⁻¹x of slot {slot}: {g:?}"
        );
        assert_eq!(
            dg[slot * 3..(slot + 1) * 3],
            [1.0 / tau; 3],
            "diag of slot {slot}"
        );
    }
    // The target with rows reads its own, fitted system.
    assert!(h[0].is_finite() && h[1].is_finite());
    assert!(g[..6].iter().all(|v| v.is_finite()));
}

/// Before the row's step there is nothing left to read: a clock so far on
/// that the decay is 0 reads nothing, from a prior's cold slots too.
#[test]
fn a_read_at_a_decay_of_zero_reads_nothing() {
    let (m, _) = cold_second_target(vec![vec![0.2; 3]; 2]);
    let x = [4.5, 0.8];
    let lam = 0.5f64.powf(1.0e5 / HALF_LIFE);
    assert_eq!(lam, 0.0);
    let (h, g, dg) = read(&m, &x, 1.0e5);
    assert_eq!(h.len(), 4);
    assert!(
        all_nan(&h) && all_nan(&g) && all_nan(&dg),
        "{h:?} {g:?} {dg:?}"
    );
}

/// A prior that is not a number for the second target is no prior: its cold
/// slots read nothing, where the first target's prior reads on.
#[test]
fn a_target_with_no_weight_and_no_valid_prior_reads_nothing() {
    let (m, _) = cold_second_target(vec![vec![0.2; 3], vec![f64::NAN; 3]]);
    let (h, g, dg) = read(&m, &[4.5, 0.8], 1.0);
    assert!(h[2].is_nan() && h[3].is_nan(), "{h:?}");
    assert!(all_nan(&g[6..]) && all_nan(&dg[6..]));
    assert!(h[0].is_finite() && h[1].is_finite());
}

/// Below `min_weight` the model predicts from no fit, so no row's influence
/// is read either; at the `min_weight` it is.
#[test]
fn below_min_weight_nothing_is_read() {
    let rows = stream(2, 2, 60, 3);
    let mut c = cfg(2, 2);
    c.min_weight = 1.0e6;
    let m = feed(&c, &rows);
    assert!(m.n_eff() < c.min_weight);
    let (h, g, dg) = read(&m, &[1.0, 2.0], 1.0);
    assert!(all_nan(&h) && all_nan(&g) && all_nan(&dg));
    c.min_weight = 5.0;
    let m = feed(&c, &rows);
    assert!(m.n_eff() >= c.min_weight);
    let (h, g, dg) = read(&m, &[1.0, 2.0], 1.0);
    assert!(h.iter().chain(&g).chain(&dg).all(|v| v.is_finite()));
}

/// A model whose fit and kept systems disagree reads nothing, whichever
/// is missing: a state is checked on load for the pair, and the row reader
/// holds to it where it is reached by a path that does not check.
#[test]
fn a_model_without_a_fit_or_without_its_systems_reads_nothing() {
    let rows = stream(2, 2, 60, 3);
    let c = cfg(2, 2);
    let mut m = feed(&c, &rows);
    assert!(read(&m, &[1.0, 2.0], 1.0).0.iter().any(|v| v.is_finite()));
    m.beta = None;
    let (h, g, dg) = read(&m, &[1.0, 2.0], 1.0);
    assert!(all_nan(&h) && all_nan(&g) && all_nan(&dg));
    let mut m = feed(&c, &rows);
    m.ready.system_of.pop();
    let (h, g, dg) = read(&m, &[1.0, 2.0], 1.0);
    assert!(all_nan(&h) && all_nan(&g) && all_nan(&dg));
}

/// A weight so small that the row's decayed weight underflows to 0 has no
/// leverage to read, not an infinite one: weights of 1e-140, a read 9,000
/// time units on (`λ = 2^-750`).
#[test]
fn a_decayed_weight_that_underflows_reads_nothing() {
    let mut rows = stream(2, 2, 60, 3);
    for r in rows.iter_mut() {
        r.w *= 1.0e-140;
    }
    let c = cfg(2, 2);
    let m = feed(&c, &rows);
    let (h, g, dg) = read(&m, &[1.0, 2.0], 1.0);
    assert!(
        h.iter().all(|v| v.is_finite()),
        "the model reads at its own clock: {h:?}"
    );
    let lam = 0.5f64.powf(9000.0 / HALF_LIFE);
    assert!(lam > 0.0 && lam.is_finite());
    let w: Vec<f64> = {
        let mut w = Vec::new();
        m.target_n_eff_into(&mut w);
        w
    };
    assert!(w.iter().all(|&wj| wj > 0.0 && lam * wj == 0.0), "{w:?}");
    let (h, g2, dg2) = read(&m, &[1.0, 2.0], 9000.0);
    assert!(
        all_nan(&h) && all_nan(&g2) && all_nan(&dg2),
        "{h:?} {g2:?} {dg2:?}"
    );
    assert!(g.iter().chain(&dg).all(|v| v.is_finite()));
}

/// What the intercept's vectors read under `pairwise`, from the kept system
/// alone: the row's slope coordinates and the centre `u` are read about the
/// target's *own* means, except where a pooled intercept under a prior fixes
/// the centre of an unstandardized system (the kept system's mean). `A⁻¹` is
/// the oracle's.
fn pairwise_expected(m: &EwRidge, x: &[f64], d_read: f64, slot: usize) -> (f64, f64, f64) {
    let c = &m.cfg;
    let (nc, j) = (c.n_combos(), slot / c.n_combos());
    assert_eq!(nc, 1);
    let mut sizes = Vec::new();
    let own = m
        .error_sizes_into(&mut sizes)
        .expect("pairwise reads own means");
    let (sys, _, _) = m.kept_system(slot).expect("a kept system");
    let kk = sys.z.len();
    let inv = oracle::inverse(&sys.a.to_full());
    let mut wj = Vec::new();
    m.target_n_eff_into(&mut wj);
    let w_dec = c.decay.factor(d_read) * wj[j];
    let use_own = !(sys.intercept_weight.is_some() && !c.standardize);
    let mu: Vec<f64> = (0..kk)
        .map(|i| {
            if use_own {
                own[j][sys.z[i]]
            } else {
                sys.mean[i]
            }
        })
        .collect();
    let v: Vec<f64> = (0..kk)
        .map(|i| (m.z_at(x, sys.z[i]) - mu[i]) / sys.s[i])
        .collect();
    let u: Vec<f64> = (0..kk).map(|i| mu[i] / sys.s[i]).collect();
    let apply = |w: &[f64]| -> Vec<f64> {
        (0..kk)
            .map(|a| (0..kk).map(|b| inv[a * kk + b] * w[b]).sum())
            .collect()
    };
    let (av, au) = (apply(&v), apply(&u));
    let int_term = sys.intercept_weight.unwrap_or(1.0);
    let h = (int_term + sys.scale * v.iter().zip(&av).map(|(a, b)| a * b).sum::<f64>()) / w_dec;
    let sum_mu: f64 = u.iter().zip(&av).map(|(a, b)| a * sys.scale * b).sum();
    let g0 = (int_term - sum_mu) / w_dec;
    let d0 = (int_term + sys.scale * u.iter().zip(&au).map(|(a, b)| a * b).sum::<f64>()) / w_dec;
    (h, g0, d0)
}

fn pairwise_model(standardize: bool, prior: bool) -> (EwRidge, Vec<Row>) {
    let rows = stream(3, 2, 90, 41);
    let mut c = cfg(3, 2);
    c.target_gaps = TargetGaps::Pairwise;
    c.standardize = standardize;
    if prior {
        c.prior_weight = Some(8.0);
    }
    let mut m = EwRidge::new(c).unwrap();
    m.set_keep_factor(true);
    if prior {
        m.set_dynamic_prior(Some(vec![vec![0.2; 4]; 2])).unwrap();
    }
    for r in &rows {
        m.step(&r.x, &r.y, 1.0, r.w);
    }
    (m, rows)
}

/// The intercept of a centred system is read about each target's own means
/// under `pairwise`, standardized or not: the row's leverage, the intercept
/// of `G⁻¹ x` and of `diag(G⁻¹)`.
#[test]
fn under_pairwise_the_intercept_is_read_about_the_targets_own_means() {
    for standardize in [false, true] {
        let (m, _) = pairwise_model(standardize, false);
        let mut sizes = Vec::new();
        let own = m.error_sizes_into(&mut sizes).unwrap();
        let x = [3.4, -1.9, 2.2];
        let mut apart = 0.0f64;
        for (slot, own_j) in own.iter().enumerate() {
            let (sys, _, _) = m.kept_system(slot).unwrap();
            for (i, &zi) in sys.z.iter().enumerate() {
                apart = apart.max((own_j[zi] - sys.mean[i]).abs() / sys.s[i]);
            }
        }
        assert!(
            apart > 1e-2,
            "the own means part from the system's: {apart}"
        );
        for d_read in [1.0, 20.0] {
            let (h, g, dg) = read(&m, &x, d_read);
            for slot in 0..2 {
                let (h0, g0, d0) = pairwise_expected(&m, &x, d_read, slot);
                let close = |a: f64, b: f64| (a - b).abs() <= 1e-9 * b.abs();
                let tag = format!("std {standardize} d {d_read} slot {slot}");
                assert!(close(h[slot], h0), "{tag}: h {} vs {h0}", h[slot]);
                assert!(
                    close(g[slot * 4], g0),
                    "{tag}: G⁻¹x[0] {} vs {g0}",
                    g[slot * 4]
                );
                assert!(
                    close(dg[slot * 4], d0),
                    "{tag}: diag[0] {} vs {d0}",
                    dg[slot * 4]
                );
            }
        }
    }
}

/// A system a prior pooled the intercept into, read after the prior is gone:
/// the row is read as without one, about the target's own means where the
/// features are standardized, and about the system's where they are not.
#[test]
fn a_pooled_intercept_system_read_without_its_prior_keeps_its_centre_rule() {
    for standardize in [false, true] {
        let (mut m, _) = pairwise_model(standardize, true);
        m.set_dynamic_prior(None).unwrap();
        let (sys, _, _) = m.kept_system(0).unwrap();
        assert!(
            sys.intercept_weight.is_some(),
            "the prior pooled the intercept"
        );
        let x = [3.4, -1.9, 2.2];
        let (h, g, dg) = read(&m, &x, 1.0);
        for slot in 0..2 {
            let (h0, g0, d0) = pairwise_expected(&m, &x, 1.0, slot);
            let close = |a: f64, b: f64| (a - b).abs() <= 1e-9 * b.abs();
            let tag = format!("std {standardize} slot {slot}");
            assert!(close(h[slot], h0), "{tag}: h {} vs {h0}", h[slot]);
            assert!(
                close(g[slot * 4], g0),
                "{tag}: G⁻¹x[0] {} vs {g0}",
                g[slot * 4]
            );
            assert!(
                close(dg[slot * 4], d0),
                "{tag}: diag[0] {} vs {d0}",
                dg[slot * 4]
            );
        }
    }
}
