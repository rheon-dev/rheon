//! The shard merge's contract, each clause a test (PLAN 528, Option A;
//! Fable's answer of 2026-12-10, Q1).
//!
//! 1. **Exact laws, to the byte.** Any order of the input list gives the
//!    same bytes, in a thread pool of any size; one state merges to its
//!    own sums; a merged state loads, re-saves to the same bytes, and
//!    continues. The open form ([`OpenEwCov`]) merges associatively, so
//!    any tree of merges finalizes to the bytes of the flat merge.
//! 2. **A bound.** The merged sums lie within `γ_{2n+2}` of the exact sums
//!    of the row multiset, the bound one run over the same rows meets
//!    (`n` the rows of positive weight), held against sums formed in
//!    1,536-bit arithmetic (`dashu`), which shares no arithmetic with the
//!    merge's superaccumulator or expansions.
//! 3. **Not promised.** The same bits across different splits, or across a
//!    merge of finalized merges: both are shown to move, within the bound.

use super::*;
use crate::{
    AuditCfg, Covariance, DdSketchModelCfg, EwClassCfg, EwRidgeCfg, IsotonicCfg, LassoCfg,
    MarginalCfg, OnlineModel, RlsCfg,
};
use serde::Serialize;

/// SplitMix64: integer arithmetic only, so every platform draws the same
/// numbers.
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
    /// Roughly standard normal: four uniforms, centred and scaled.
    fn normal(&mut self) -> f64 {
        (self.f64() + self.f64() + self.f64() + self.f64() - 2.0) * 1.732_050_807_568_877_2
    }
    fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            v.swap(i, j);
        }
    }
}

/// One row of a stream: features, a target, a class, an isotonic pair
/// and a weight.
#[derive(Clone)]
struct Row {
    x: Vec<f64>,
    y: f64,
    cls: f64,
    iso: (f64, f64),
    w: f64,
}

const K: usize = 3;

/// The streams the laws and the bound are held on.
#[derive(Clone, Copy, Debug)]
enum Stream {
    /// Correlated features of unit spread, weights in `[0.5, 1.5]`, one row
    /// in 40 of weight 0.
    Realistic,
    /// Two columns at `±1e8` with unit spread: the raw sums keep no digit
    /// of the spread.
    Offset,
    /// `x1 = x0 + 1e-5 z`: a Gram of condition about `1e10`.
    IllConditioned,
    /// A constant column, weights from `1e-3` to `1e3`, every fifth row of
    /// weight 0.
    Degenerate,
}

const STREAMS: [Stream; 4] = [
    Stream::Realistic,
    Stream::Offset,
    Stream::IllConditioned,
    Stream::Degenerate,
];

fn rows(stream: Stream, n: usize, seed: u64) -> Vec<Row> {
    let mut rng = Rng(seed);
    (0..n)
        .map(|i| {
            let (z0, z1, z2) = (rng.normal(), rng.normal(), rng.normal());
            let x = match stream {
                Stream::Realistic => vec![z0, 0.6 * z0 + 0.8 * z1, -0.3 * z1 + z2],
                Stream::Offset => vec![1e8 + z0, -1e8 + 0.5 * z0 + z1, z2],
                Stream::IllConditioned => vec![z0, z0 + 1e-5 * z1, z2],
                Stream::Degenerate => vec![z0, 2.5, 3.0 * z2],
            };
            let w = match stream {
                Stream::Degenerate if i % 5 == 0 => 0.0,
                Stream::Degenerate => 10f64.powi((i % 7) as i32 - 3),
                _ if i % 40 == 0 => 0.0,
                _ => 0.5 + rng.f64(),
            };
            let y = 1.0 + 1.5 * z0 - 0.8 * z1 + 0.2 * rng.normal();
            let ix = ((i % 25) as f64) * 0.25;
            let iy = 0.5 * ix + 0.1 * rng.normal();
            Row {
                x,
                y,
                cls: (i % 3) as f64,
                iso: (ix, iy),
                w,
            }
        })
        .collect()
}

/// `rows` dealt into `m` shards by `(37 i + 11) mod m`, each fed in its
/// rows' order; one shard more is left empty, a state that learned nothing.
fn shards<T>(rows: &[Row], m: usize, make: impl Fn() -> T, feed: impl Fn(&mut T, &Row)) -> Vec<T> {
    let mut out: Vec<T> = (0..=m).map(|_| make()).collect();
    for (i, r) in rows.iter().enumerate() {
        feed(&mut out[(37 * i + 11) % m], r);
    }
    out
}

/// The forward order, the reverse, and four shuffles.
fn orders(n: usize, seed: u64) -> Vec<Vec<usize>> {
    let mut rng = Rng(seed);
    let fwd: Vec<usize> = (0..n).collect();
    let mut out = vec![fwd.clone(), fwd.iter().rev().copied().collect()];
    for _ in 0..4 {
        let mut p = fwd.clone();
        rng.shuffle(&mut p);
        out.push(p);
    }
    out
}

fn named<T: Serialize>(t: &T) -> Vec<u8> {
    rmp_serde::to_vec_named(t).expect("a state encodes")
}

fn state_bytes<M: OnlineModel>(m: &M) -> Vec<u8> {
    named(&m.state())
}

/// Every field of a Gram, bit for bit.
fn gram_bytes(g: &OwnedGram) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend(g.k.to_le_bytes());
    for v in [
        &[g.weight_sum][..],
        &g.means,
        &g.comoments,
        &g.cross_moments,
        &g.means_by_target,
        &g.cross_centred,
        &g.target_weights,
        &g.target_means,
        &g.target_vars,
        &g.target_n_kish,
    ] {
        out.extend((v.len() as u64).to_le_bytes());
        for x in v {
            out.extend(x.to_bits().to_le_bytes());
        }
    }
    out
}

/// Every order of `shards` merges to the same bytes.
fn same_bytes_in_every_order<T, O>(
    what: &str,
    shards: &[T],
    merge: impl Fn(&[&T]) -> Result<O, String>,
    enc: impl Fn(&O) -> Vec<u8>,
) {
    same_answer_in_every_order(what, shards, merge, enc, false);
}

/// Every order of `shards` merges to the same bytes, or, where `refusable`,
/// to the same refusal: `rls`'s merge factors the pooled information
/// matrix, which on the `Offset` stream has a condition near `1e20`
/// (smallest eigenvalue the prior `δ m`, largest `6e19`), past what a
/// double's Cholesky resolves; whether its last pivot rounds above 0 is
/// the rounding's, so the merge may refuse it, and does so in every order
/// alike (PLAN 788, whose re-sized priors moved that rounding).
fn same_answer_in_every_order<T, O>(
    what: &str,
    shards: &[T],
    merge: impl Fn(&[&T]) -> Result<O, String>,
    enc: impl Fn(&O) -> Vec<u8>,
    refusable: bool,
) {
    let mut first: Option<Vec<u8>> = None;
    for (o, order) in orders(shards.len(), 0x528).into_iter().enumerate() {
        let refs: Vec<&T> = order.iter().map(|&i| &shards[i]).collect();
        let got = match merge(&refs) {
            Ok(out) => enc(&out),
            Err(e) if refusable && e.contains("not positive definite") => e.into_bytes(),
            Err(e) => panic!("{what}: {e}"),
        };
        match &first {
            None => first = Some(got),
            Some(want) => assert!(
                *want == got,
                "{what}: order {o} of {} shards merged to other bytes",
                shards.len()
            ),
        }
    }
}

fn ridge_cfg(gaps: TargetGaps) -> EwRidgeCfg {
    EwRidgeCfg {
        n_features: K,
        n_targets: 2,
        fit_intercept: true,
        decay: Decay::Halflife(f64::INFINITY),
        ridge: vec![1e-3, 1.0],
        feature_sets: Vec::new(),
        standardize: false,
        ridge_scale: false,
        coef_prior: None,
        long_half_life: None,
        session_shrink: None,
        solve_every: 1.0,
        max_rows_between_solves: 1,
        min_weight: 0.0,
        target_gaps: gaps,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        gram_block_rows: 0,
        solve_share: None,
        constraints: None,
        evidence: None,
        constraint: None,
        prior_weight: None,
        prior_include_intercept: true,
    }
}

fn lasso_cfg() -> LassoCfg {
    LassoCfg {
        n_features: K,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(f64::INFINITY),
        lasso_path: vec![0.2, 0.05, 0.01],
        l1_ratio: 1.0,
        select_half_life: None,
        max_iter: 1000,
        tol: 1e-8,
        solve_every: 1.0,
        max_rows_between_solves: 1,
        min_weight: 0.0,
        target_gaps: TargetGaps::OwnRows,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        solve_share: None,
        positive: false,
        target_min_weight: Vec::new(),
        min_weight_holds_learning: false,
    }
}

fn rls_cfg() -> RlsCfg {
    RlsCfg {
        n_features: K,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(f64::INFINITY),
        delta: 0.5,
        min_weight: 0.0,
        coef_prior: None,
        constraints: None,
    }
}

fn class_cfg(covariance: Covariance) -> EwClassCfg {
    EwClassCfg {
        n_features: K,
        n_classes: 3,
        covariance,
        decay: Decay::Halflife(f64::INFINITY),
        precision_prior: 1e-2,
        min_weight: 0.0,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        shrinkage: None,
    }
}

fn dds_cfg() -> DdSketchModelCfg {
    DdSketchModelCfg {
        n_targets: 1,
        relative_accuracy: crate::DDSKETCH_RELATIVE_ACCURACY,
        levels: vec![0.1, 0.9],
        window_rows: None,
        window_clock: None,
        closed: crate::WindowClosed::Right,
        decay: Decay::Halflife(f64::INFINITY),
        max_state_bytes: None,
    }
}

fn marg_cfg() -> MarginalCfg {
    MarginalCfg {
        n_features: K,
        n_targets: 1,
        decay: Decay::Halflife(f64::INFINITY),
        min_weight: vec![0.0],
        lags: Vec::new(),
        serial_rule: None,
        cross_lags: None,
        bins: Some(Box::new(crate::BinCfg {
            edges: Some(vec![vec![-0.5, 0.5]; K]),
            n_bins: 3,
            rule: crate::BinRule::Fixed,
            warm_rows: 0,
            stat: crate::BinStat::Mean,
            refit_rows: 0,
            mad_anchor: false,
            budget_mib: None,
            warm_clock: None,
            refit_clock: None,
        })),
        feature_moments: crate::FeatureMomentLayout::PerTarget,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
    }
}

fn audit_cfg() -> AuditCfg {
    AuditCfg {
        n_columns: K,
        pairs: true,
        distinct_cap: 64,
        has_clock: false,
        gap_cap: None,
        distinct: None,
    }
}

fn iso_cfg() -> IsotonicCfg {
    IsotonicCfg {
        n_targets: 1,
        increasing: true,
        y_min: None,
        y_max: None,
        out_of_bounds: crate::IsotonicOutOfBounds::Clip,
        min_weight: 0.0,
        window_rows: None,
        window_clock: None,
        closed: crate::WindowClosed::Right,
        decay: Decay::Halflife(f64::INFINITY),
        max_state_bytes: None,
    }
}

fn two_targets(r: &Row) -> [Option<f64>; 2] {
    // The second target is missing on every third row: the merge pools each
    // target over its own rows.
    let y1 = (r.cls != 0.0).then_some(-0.5 + r.x[2] + 0.1 * r.y);
    [Some(r.y), y1]
}

fn ewcov_shards(rows: &[Row], m: usize) -> Vec<EwCov> {
    shards(
        rows,
        m,
        || EwCov::new(K).without_runs(),
        |c, r| c.update(&r.x, 1.0, r.w),
    )
}

fn diag_shards(rows: &[Row], m: usize) -> Vec<EwCovDiag> {
    shards(
        rows,
        m,
        || {
            EwCovDiag::with_precision_prior(K, 1e-2)
                .unwrap()
                .without_runs()
        },
        |c, r| c.update(&r.x, 1.0, r.w),
    )
}

/// The Gram of each shard's rows, from an [`EwCov`] over the features and
/// the target together.
fn gram_parts(rows: &[Row], m: usize) -> Vec<OwnedGram> {
    shards(
        rows,
        m,
        || EwCov::new(K + 1).without_runs(),
        |c, r| {
            let mut xy = r.x.clone();
            xy.push(r.y);
            c.update(&xy, 1.0, r.w);
        },
    )
    .iter()
    .map(|c| {
        let w = c.n_eff();
        let means: Vec<f64> = (0..K).map(|i| c.mean(i)).collect();
        let mut comoments = vec![0.0; K * K];
        for i in 0..K {
            for j in 0..K {
                comoments[i * K + j] = c.cov(i, j);
            }
        }
        let ym = c.mean(K);
        let cross_centred: Vec<f64> = (0..K).map(|i| c.cov(K, i)).collect();
        let cross_moments: Vec<f64> = (0..K).map(|i| cross_centred[i] + means[i] * ym).collect();
        let kish = c
            .q_sum()
            .map_or(f64::NAN, |q| if q > 0.0 { w * w / q } else { f64::NAN });
        OwnedGram {
            k: K,
            weight_sum: w,
            means: means.clone(),
            comoments,
            cross_moments,
            means_by_target: means,
            cross_centred,
            target_weights: vec![w],
            target_means: vec![ym],
            target_vars: vec![c.cov(K, K)],
            target_n_kish: vec![kish],
            within: None,
        }
    })
    .collect()
}

/// Every family's merge, every stream, 7 and 1,000 shards: the same bytes in
/// every order of the input list.
#[test]
fn every_order_of_the_shards_merges_to_the_same_bytes() {
    for stream in STREAMS {
        let rows = rows(stream, 3000, 0x5281);
        for m in [7usize, 1000] {
            let tag = |f: &str| format!("{f} {stream:?} {m}");
            same_bytes_in_every_order(&tag("ew_cov"), &ewcov_shards(&rows, m), merge_ewcovs, named);
            same_bytes_in_every_order(
                &tag("ew_cov_diag"),
                &diag_shards(&rows, m),
                merge_ewcov_diags,
                named,
            );
            for gaps in [TargetGaps::OwnRows, TargetGaps::Pairwise] {
                let s = shards(
                    &rows,
                    m,
                    || EwRidge::new(ridge_cfg(gaps)).unwrap(),
                    |e, r| {
                        e.step(&r.x, &two_targets(r), 1.0, r.w);
                    },
                );
                same_bytes_in_every_order(&tag("ewridge"), &s, merge_ewridges, state_bytes);
            }
            let s = shards(
                &rows,
                m,
                || Lasso::new(lasso_cfg()).unwrap(),
                |e, r| {
                    e.step(&r.x, &[Some(r.y)], 1.0, r.w);
                },
            );
            same_bytes_in_every_order(&tag("lasso"), &s, merge_lassos, state_bytes);
            let s = shards(
                &rows,
                m,
                || Rls::new(rls_cfg()).unwrap(),
                |e, r| {
                    e.step(&r.x, &[Some(r.y)], 1.0, r.w);
                },
            );
            let refusable = matches!(stream, Stream::Offset);
            same_answer_in_every_order(&tag("rls"), &s, merge_rls, state_bytes, refusable);
            for cov in [Covariance::Full, Covariance::Diagonal] {
                let s = shards(
                    &rows,
                    m,
                    || EwClass::new(class_cfg(cov)).unwrap(),
                    |e, r| {
                        e.step(&r.x, &[Some(r.cls)], 1.0, r.w);
                    },
                );
                same_bytes_in_every_order(&tag("ew_class"), &s, merge_ewclasses, state_bytes);
            }
            let s = shards(
                &rows,
                m,
                || Marginal::new(marg_cfg()).unwrap(),
                |e, r| {
                    e.step(&r.x, &[Some(r.y)], 1.0, r.w);
                },
            );
            same_bytes_in_every_order(&tag("marginal"), &s, merge_marginals, state_bytes);
            let s = shards(
                &rows,
                m,
                || Audit::new(audit_cfg()).unwrap(),
                |e, r| {
                    e.step(&r.x, &[], 1.0, r.w);
                },
            );
            same_bytes_in_every_order(&tag("audit"), &s, merge_audits, state_bytes);
            let s = shards(&rows, m, Calibration::new, |e, r| {
                e.update(0.9 * r.y + 0.1 * r.x[0], r.y, 1.0, r.w);
            });
            same_bytes_in_every_order(&tag("calibration"), &s, merge_calibrations, named);
            let s = shards(
                &rows,
                m,
                || Isotonic::new(iso_cfg()).unwrap(),
                |e, r| {
                    e.step(&[r.iso.0], &[Some(r.iso.1)], 1.0, r.w);
                },
            );
            same_bytes_in_every_order(&tag("isotonic"), &s, merge_isotonic, state_bytes);
            let s = shards(
                &rows,
                m,
                || DdSketchModel::new(dds_cfg()).unwrap(),
                |e, r| {
                    e.step(&[], &[Some(r.y)], 1.0, r.w);
                },
            );
            same_bytes_in_every_order(&tag("ddsketch"), &s, merge_ddsketch_models, state_bytes);
            let parts = gram_parts(&rows, m);
            same_bytes_in_every_order(
                &tag("gram"),
                &parts,
                |p: &[&OwnedGram]| {
                    let arrays: Vec<GramArrays<'_>> = p.iter().map(|g| g.arrays()).collect();
                    merge_grams(&arrays, &[0, 1, 2], None)
                },
                gram_bytes,
            );
        }
    }
}

/// The fits re-solved at the merge read the same bytes in a pool of one
/// thread and of four.
#[test]
fn any_pool_size_merges_to_the_same_bytes() {
    let rows = rows(Stream::Realistic, 2000, 0x5282);
    let ridges = shards(
        &rows,
        7,
        || EwRidge::new(ridge_cfg(TargetGaps::OwnRows)).unwrap(),
        |e, r| {
            e.step(&r.x, &two_targets(r), 1.0, r.w);
        },
    );
    let lassos = shards(
        &rows,
        7,
        || Lasso::new(lasso_cfg()).unwrap(),
        |e, r| {
            e.step(&r.x, &[Some(r.y)], 1.0, r.w);
        },
    );
    let run = || {
        let r: Vec<&EwRidge> = ridges.iter().collect();
        let l: Vec<&Lasso> = lassos.iter().collect();
        (
            state_bytes(&merge_ewridges(&r).unwrap()),
            state_bytes(&merge_lassos(&l).unwrap()),
        )
    };
    let one = crate::test_pool::pool(1).install(run);
    let four = crate::test_pool::pool(4).install(run);
    assert!(
        one == four,
        "a pool of 4 threads merged to other bytes than a pool of 1"
    );
}

/// `(hi, lo)` as one exact value, normalized, for comparing two pairs that
/// may split it differently.
fn pair_value(hi: f64, lo: f64) -> (u64, u64) {
    let s = hi + lo;
    let e = lo - (s - hi);
    (s.to_bits(), e.to_bits())
}

/// One state merged alone is its own sums: the weight, the squared-weight
/// sum, each mean (its two parts read as one value) and each co-moment, to
/// the bit, on every stream.
#[test]
fn one_state_merges_to_its_own_sums() {
    for stream in STREAMS {
        let rows = rows(stream, 1500, 0x5283);
        let mut cov = EwCov::new(K).without_runs();
        let mut diag = EwCovDiag::with_precision_prior(K, 1e-2)
            .unwrap()
            .without_runs();
        for r in &rows {
            cov.update(&r.x, 1.0, r.w);
            diag.update(&r.x, 1.0, r.w);
        }
        let m = merge_ewcovs(&[&cov]).unwrap();
        assert_eq!(m.n_eff().to_bits(), cov.n_eff().to_bits(), "{stream:?} W");
        assert_eq!(
            m.q_sum().map(f64::to_bits),
            cov.q_sum().map(f64::to_bits),
            "{stream:?} Q"
        );
        assert_eq!(m.rows_learned(), cov.rows_learned());
        for i in 0..K {
            assert_eq!(
                pair_value(m.mean(i), m.means_lo()[i]),
                pair_value(cov.mean(i), cov.means_lo()[i]),
                "{stream:?} mean {i}"
            );
            for j in 0..=i {
                assert_eq!(
                    m.cov(i, j).to_bits(),
                    cov.cov(i, j).to_bits(),
                    "{stream:?} c({i}, {j})"
                );
            }
        }
        let d = merge_ewcov_diags(&[&diag]).unwrap();
        assert_eq!(
            d.n_eff().to_bits(),
            diag.n_eff().to_bits(),
            "{stream:?} diag W"
        );
        for i in 0..K {
            let lo = |s: &EwCovDiag| -s.deviation(i, 0.0) - s.mean(i);
            assert_eq!(
                pair_value(d.mean(i), lo(&d)),
                pair_value(diag.mean(i), lo(&diag)),
                "{stream:?} diag mean {i}"
            );
            assert_eq!(
                d.comoment(i).to_bits(),
                diag.comoment(i).to_bits(),
                "{stream:?} diag c({i}, {i})"
            );
        }
    }
}

/// A merged state loads, re-saves to the same bytes, and continues: the
/// merges of two orders, each fed the same further rows, stay the same
/// bytes, and every state they pass through loads and re-saves.
#[test]
fn a_merged_state_loads_resaves_and_continues() {
    fn check<M: OnlineModel + Clone>(
        what: &str,
        shards: &[M],
        merge: impl Fn(&[&M]) -> Result<M, String>,
        more: &[Row],
        feed: impl Fn(&mut M, &Row),
    ) {
        let fwd: Vec<&M> = shards.iter().collect();
        let rev: Vec<&M> = shards.iter().rev().collect();
        let mut a = merge(&fwd).unwrap();
        let mut b = merge(&rev).unwrap();
        for (i, r) in more.iter().enumerate() {
            for m in [&mut a, &mut b] {
                let bytes = state_bytes(m);
                let back = M::restore(&rmp_serde::from_slice(&bytes).unwrap())
                    .unwrap_or_else(|e| panic!("{what}: a merged state does not load: {e}"));
                assert!(
                    state_bytes(&back) == bytes,
                    "{what}: re-saved to other bytes"
                );
                *m = back;
                feed(m, r);
            }
            assert!(
                state_bytes(&a) == state_bytes(&b),
                "{what}: two orders' merges parted after {} more rows",
                i + 1
            );
        }
    }
    let rows = rows(Stream::Realistic, 1200, 0x5284);
    let more = &rows[1000..];
    let rows = &rows[..1000];
    let ridge = |e: &mut EwRidge, r: &Row| {
        e.step(&r.x, &two_targets(r), 1.0, r.w);
    };
    let s = shards(
        rows,
        7,
        || EwRidge::new(ridge_cfg(TargetGaps::OwnRows)).unwrap(),
        ridge,
    );
    check("ewridge", &s, merge_ewridges, more, ridge);
    let lasso = |e: &mut Lasso, r: &Row| {
        e.step(&r.x, &[Some(r.y)], 1.0, r.w);
    };
    let s = shards(rows, 7, || Lasso::new(lasso_cfg()).unwrap(), lasso);
    check("lasso", &s, merge_lassos, more, lasso);
    let rls = |e: &mut Rls, r: &Row| {
        e.step(&r.x, &[Some(r.y)], 1.0, r.w);
    };
    let s = shards(rows, 7, || Rls::new(rls_cfg()).unwrap(), rls);
    check("rls", &s, merge_rls, more, rls);
    let class = |e: &mut EwClass, r: &Row| {
        e.step(&r.x, &[Some(r.cls)], 1.0, r.w);
    };
    let s = shards(
        rows,
        7,
        || EwClass::new(class_cfg(Covariance::Full)).unwrap(),
        class,
    );
    check("ew_class", &s, merge_ewclasses, more, class);
    let marg = |e: &mut Marginal, r: &Row| {
        e.step(&r.x, &[Some(r.y)], 1.0, r.w);
    };
    let s = shards(rows, 7, || Marginal::new(marg_cfg()).unwrap(), marg);
    check("marginal", &s, merge_marginals, more, marg);
    let audit = |e: &mut Audit, r: &Row| {
        e.step(&r.x, &[], 1.0, r.w);
    };
    let s = shards(rows, 7, || Audit::new(audit_cfg()).unwrap(), audit);
    check("audit", &s, merge_audits, more, audit);
    let iso = |e: &mut Isotonic, r: &Row| {
        e.step(&[r.iso.0], &[Some(r.iso.1)], 1.0, r.w);
    };
    let s = shards(rows, 7, || Isotonic::new(iso_cfg()).unwrap(), iso);
    check("isotonic", &s, merge_isotonic, more, iso);
    let dds = |e: &mut DdSketchModel, r: &Row| {
        e.step(&[], &[Some(r.y)], 1.0, r.w);
    };
    let s = shards(rows, 7, || DdSketchModel::new(dds_cfg()).unwrap(), dds);
    check("ddsketch", &s, merge_ddsketch_models, more, dds);
}

// ---------------------------------------------------------------------------
// The open form: associative merges, rounded once
// ---------------------------------------------------------------------------

fn open_all(shards: &[EwCov]) -> Vec<OpenEwCov> {
    shards
        .iter()
        .map(|s| OpenEwCov::of_ewcov(s).unwrap())
        .collect()
}

fn merge_open(parts: &[OpenEwCov]) -> OpenEwCov {
    let refs: Vec<&OpenEwCov> = parts.iter().collect();
    OpenEwCov::merge_all(&refs).unwrap()
}

/// An open state saved and read back is the same state.
fn through_a_file(o: OpenEwCov) -> OpenEwCov {
    let back: OpenEwCov = rmp_serde::from_slice(&named(&o)).expect("an open state loads");
    assert_eq!(back, o);
    back
}

/// A tree of merges reduced bottom-up, each node saved and read back.
fn tree(parts: &[OpenEwCov], seed: u64) -> OpenEwCov {
    let mut rng = Rng(seed);
    let mut level: Vec<OpenEwCov> = parts.to_vec();
    rng.shuffle(&mut level);
    while level.len() > 1 {
        let mut next = Vec::new();
        let mut i = 0;
        while i < level.len() {
            // Groups of one to three, so the tree is unbalanced.
            let g = 1 + (rng.next_u64() % 3) as usize;
            let end = (i + g).min(level.len());
            next.push(through_a_file(merge_open(&level[i..end])));
            i = end;
        }
        level = next;
    }
    level.pop().unwrap()
}

/// Any tree of open merges, its nodes saved and read back between, finalizes
/// to the bytes of the flat merge of every shard in one call: the left
/// fold, the right fold, and unbalanced random trees, on every stream, of
/// full and diagonal states.
#[test]
fn any_tree_of_open_merges_finalizes_to_the_flat_merge() {
    for stream in STREAMS {
        let rows = rows(stream, 2000, 0x5285);
        let s = ewcov_shards(&rows, 13);
        let refs: Vec<&EwCov> = s.iter().collect();
        let flat = named(&merge_ewcovs(&refs).unwrap());
        let opens = open_all(&s);
        let left = opens[1..]
            .iter()
            .fold(opens[0].clone(), |acc, o| merge_open(&[acc, o.clone()]));
        let right = opens[..opens.len() - 1]
            .iter()
            .rev()
            .fold(opens[opens.len() - 1].clone(), |acc, o| {
                merge_open(&[o.clone(), acc])
            });
        let mut trees = vec![left, right];
        trees.extend((0..4).map(|t| tree(&opens, 0x5286 + t)));
        for (i, t) in trees.iter().enumerate() {
            assert!(
                named(&t.to_ewcov().unwrap()) == flat,
                "{stream:?}: tree {i} finalized to other bytes than the flat merge"
            );
        }

        let d = diag_shards(&rows, 13);
        let refs: Vec<&EwCovDiag> = d.iter().collect();
        let flat = named(&merge_ewcov_diags(&refs).unwrap());
        let opens: Vec<OpenEwCov> = d
            .iter()
            .map(|x| OpenEwCov::of_ewcov_diag(x).unwrap())
            .collect();
        for t in 0..3 {
            let got = tree(&opens, 0x5290 + t).to_ewcov_diag().unwrap();
            assert!(named(&got) == flat, "{stream:?}: diagonal tree {t}");
        }
    }
}

/// What is not promised, shown: a merge of finalized merges rounds twice,
/// so it can part from the flat merge in the last bits, and a different
/// split of the same rows can too. Both stay inside the bound
/// ([`merged_sums_meet_the_bound_one_run_meets`]); only the open form, or
/// one flat merge of the same states, gives the same bits.
#[test]
fn a_merge_of_finalized_merges_and_another_split_are_not_promised_the_same_bits() {
    let mut twice_moved = 0;
    let mut split_moved = 0;
    for stream in STREAMS {
        let rows = rows(stream, 2000, 0x5287);
        let s = ewcov_shards(&rows, 8);
        let refs: Vec<&EwCov> = s.iter().collect();
        let flat = merge_ewcovs(&refs).unwrap();
        let halves = [
            merge_ewcovs(&refs[..4]).unwrap(),
            merge_ewcovs(&refs[4..]).unwrap(),
        ];
        let twice = merge_ewcovs(&[&halves[0], &halves[1]]).unwrap();
        twice_moved += usize::from(named(&twice) != named(&flat));
        let other = ewcov_shards(&rows, 5);
        let refs: Vec<&EwCov> = other.iter().collect();
        split_moved += usize::from(named(&merge_ewcovs(&refs).unwrap()) != named(&flat));
    }
    assert!(
        twice_moved > 0,
        "no stream showed a merge of merges rounding twice"
    );
    assert!(
        split_moved > 0,
        "no stream showed a split moving the last bits"
    );
}

/// An open state is refused by another schema, and a damaged accumulator
/// (more words than it has) does not load.
#[test]
fn an_open_state_of_another_schema_or_damaged_is_refused() {
    let rows = rows(Stream::Realistic, 50, 0x5288);
    let s = ewcov_shards(&rows, 2);
    let mut o = OpenEwCov::of_ewcov(&s[0]).unwrap();
    o.schema -= 1;
    let err = OpenEwCov::merge_all(&[&o]).unwrap_err();
    assert!(err.contains("schema"), "{err}");

    #[derive(serde::Serialize)]
    struct Words {
        neg: bool,
        start: u32,
        words: Vec<u64>,
    }
    let bad = named(&Words {
        neg: false,
        start: 33,
        words: vec![1, 2],
    });
    assert!(rmp_serde::from_slice::<SuperAcc>(&bad).is_err());
    // A top word whose sign bit says negative, under a flag that says not.
    let bad = named(&Words {
        neg: false,
        start: 33,
        words: vec![u64::MAX],
    });
    assert!(rmp_serde::from_slice::<SuperAcc>(&bad).is_err());
    // A saved accumulator round-trips at both signs and every magnitude.
    for x in [
        0.0,
        1.0,
        -1.0,
        1e-300,
        -1e300,
        f64::MIN_POSITIVE / 8.0,
        -2.5,
    ] {
        let mut a = SuperAcc::new();
        a.add_f64(x);
        a.add_f64(x * 0.375);
        let back: SuperAcc = rmp_serde::from_slice(&named(&a)).unwrap();
        assert_eq!(back, a, "{x}");
    }
}

/// [`div_rn`] returns the double nearest the exact quotient: neither
/// neighbour is nearer, judged in 2,048-bit floats, on quotients whose
/// numerators and denominators are expansions of several parts; and an
/// exact half-way case goes to the even neighbour.
#[test]
fn the_finalize_divides_to_the_nearest_double() {
    use dashu_float::FBig;
    let big = |x: f64| -> FBig { FBig::try_from(x).unwrap().with_precision(2048).value() };
    let total = |p: &[f64]| p.iter().fold(big(0.0), |acc, &x| &acc + &big(x));
    let mut rng = Rng(0x5289);
    for _ in 0..400 {
        let mut num = Expansion::new();
        let mut den = Expansion::new();
        for e in [0, -40, -90] {
            num.add((rng.normal()) * 2f64.powi(e + (rng.next_u64() % 20) as i32));
            den.add((1.0 + rng.f64()) * 2f64.powi(e - 3 + (rng.next_u64() % 5) as i32));
        }
        let q = super::open::div_rn(&num, den.parts(), den.value());
        let (n, d) = (total(num.parts()), total(den.parts()));
        let gap = |q: f64| {
            let r = &n - &(&big(q) * &d);
            if r < big(0.0) { &big(0.0) - &r } else { r }
        };
        let here = gap(q);
        assert!(
            here <= gap(q.next_up()) && here <= gap(q.next_down()),
            "{num:?} / {den:?}"
        );
    }
    let half = f64::EPSILON / 2.0;
    for (x, want) in [
        (1.0 + half, 1.0),
        (1.0 + 3.0 * half, 1.0 + 2.0 * f64::EPSILON),
    ] {
        // `3·x` exactly, as two parts, over 3.
        let (h, l) = two_prod(3.0, 1.0);
        let mut num = Expansion::new();
        num.add(h);
        num.add(l);
        num.add(3.0 * (x - 1.0));
        assert_eq!(super::open::div_rn(&num, &[3.0], 3.0), want, "{x}");
    }
}

// ---------------------------------------------------------------------------
// The bound
// ---------------------------------------------------------------------------

/// `|ĉ_ij − c_ij| ≤ γ_{2n+2} √(c_ii c_jj)`, `|m̂_i − m_i| ≤ γ_{2n+2} √c_ii`
/// (the mean as its two parts) and `|Ŵ − W| ≤ γ_n W`, with `n` the rows
/// of positive weight and the exact moments of the rows from
/// [`crate::oracle::exact::weighted_moments`]. Returns the largest share of
/// its bound a co-moment used.
#[allow(clippy::needless_range_loop)]
fn within_bound(what: &str, got: &EwCov, rows: &[Row]) -> f64 {
    use crate::oracle::{exact::weighted_moments, gamma};
    let pairs: Vec<(Vec<f64>, f64)> = rows.iter().map(|r| (r.x.clone(), r.w)).collect();
    let (w, m, c) = weighted_moments(&pairs);
    let n = rows.iter().filter(|r| r.w > 0.0).count();
    let g = gamma(2 * n + 2);
    assert!(
        (got.n_eff() - w).abs() <= gamma(n) * w,
        "{what}: W {} against {w}",
        got.n_eff()
    );
    let diag = |i: usize| c[i * (i + 1) / 2 + i];
    let mut worst = 0.0f64;
    let mut slot = 0;
    for i in 0..K {
        let err = ((got.mean(i) - m[i].0) + (got.means_lo()[i] - m[i].1)).abs();
        let bound = g * diag(i).sqrt();
        assert!(
            err <= bound,
            "{what}: mean {i} off by {err:e}, bound {bound:e}"
        );
        for j in 0..=i {
            let err = (got.cov(i, j) - c[slot]).abs();
            let bound = g * (diag(i) * diag(j)).sqrt();
            assert!(
                err <= bound,
                "{what}: c({i}, {j}) = {} against {}, off by {err:e}, bound {bound:e}",
                got.cov(i, j),
                c[slot]
            );
            if bound > 0.0 {
                worst = worst.max(err / bound);
            }
            slot += 1;
        }
    }
    worst
}

/// The merged sums lie within the bound one run over the same rows meets,
/// and the one run meets it: on the realistic stream and the degenerate
/// ones (an offset of 1e8, a Gram of condition 1e10, a constant column with
/// weights over six decades and rows of weight 0), from 1, 7 and 1,000
/// shards.
#[test]
fn merged_sums_meet_the_bound_one_run_meets() {
    for stream in STREAMS {
        let rows = rows(stream, 4000, 0x528a);
        let mut one = EwCov::new(K).without_runs();
        for r in &rows {
            one.update(&r.x, 1.0, r.w);
        }
        let mut worst = vec![within_bound(&format!("{stream:?} one run"), &one, &rows)];
        for m in [1usize, 7, 1000] {
            let s = ewcov_shards(&rows, m);
            let refs: Vec<&EwCov> = s.iter().collect();
            let merged = merge_ewcovs(&refs).unwrap();
            worst.push(within_bound(
                &format!("{stream:?} {m} shards"),
                &merged,
                &rows,
            ));
        }
        eprintln!("bound used, one run then 1/7/1000 shards, {stream:?}: {worst:?}");
    }
}

/// A fit's error is the bound times the Gram's condition number: the slopes
/// solved from the merged moments are within Higham's normwise forward bound
/// (Theorem 7.2) of the slopes solved from the exact moments, with `η` the
/// moments' bound relative to their norms and the two solves' own backward
/// errors added, on the realistic stream and at a condition of 1e10.
#[test]
fn a_merged_fit_is_within_the_bound_times_the_condition() {
    use crate::oracle::{condition, exact::weighted_moments, forward_bound, gamma, solve};
    for stream in [Stream::Realistic, Stream::IllConditioned, Stream::Offset] {
        let rows = rows(stream, 4000, 0x528b);
        // The Gram of the features with the target as one more column.
        let with_y = |r: &Row| {
            let mut v = r.x.clone();
            v.push(r.y);
            v
        };
        let pairs: Vec<(Vec<f64>, f64)> = rows.iter().map(|r| (with_y(r), r.w)).collect();
        let (_, _, c) = weighted_moments(&pairs);
        let at = |c: &dyn Fn(usize, usize) -> f64| {
            let a: Vec<f64> = (0..K * K).map(|n| c(n / K, n % K)).collect();
            let b: Vec<f64> = (0..K).map(|i| c(K, i)).collect();
            (a, b)
        };
        let lower = |i: usize, j: usize| {
            let (i, j) = if i >= j { (i, j) } else { (j, i) };
            c[i * (i + 1) / 2 + j]
        };
        let (a, b) = at(&lower);
        let kappa = condition(&a);
        let n = rows.iter().filter(|r| r.w > 0.0).count();
        let trace: f64 = (0..K).map(|i| a[i * K + i]).sum();
        let a_norm = a.iter().map(|x| x * x).sum::<f64>().sqrt();
        let b_norm = b.iter().map(|x| x * x).sum::<f64>().sqrt();
        let g = gamma(2 * n + 2);
        let eta = (g * trace / a_norm).max(g * (trace * lower(K, K)).sqrt() / b_norm)
            + 2.0 * K as f64 * gamma(3 * K);
        let exact = solve(&a, &b);
        let x_norm = exact.iter().map(|x| x * x).sum::<f64>().sqrt();
        for m in [7usize, 1000] {
            let s = shards(
                &rows,
                m,
                || EwCov::new(K + 1).without_runs(),
                |e, r| e.update(&with_y(r), 1.0, r.w),
            );
            let refs: Vec<&EwCov> = s.iter().collect();
            let merged = merge_ewcovs(&refs).unwrap();
            let (am, bm) = at(&|i, j| merged.cov(i, j));
            let got = solve(&am, &bm);
            let err = got
                .iter()
                .zip(&exact)
                .map(|(p, q)| (p - q) * (p - q))
                .sum::<f64>()
                .sqrt();
            let bound = 2.0 * forward_bound(kappa, eta);
            eprintln!(
                "{stream:?} {m} shards: κ {kappa:.1e}, slopes off by {:.1e} relative, bound {bound:.1e}",
                err / x_norm
            );
            assert!(err <= bound * x_norm, "{stream:?} {m}: {err:e} > {bound:e}");
        }
    }
}

/// The control: one run over the same rows in other orders spreads as far
/// as 1, 7 and 1,000 shards do. Split invariance would promise more than
/// the unsharded model keeps.
#[test]
fn a_shuffled_single_run_spreads_as_far_as_a_split() {
    for stream in [Stream::Realistic, Stream::Offset, Stream::IllConditioned] {
        let rows = rows(stream, 3000, 0x528c);
        let spread = |covs: &[EwCov]| {
            let mut worst = 0.0f64;
            for i in 0..K {
                for j in 0..=i {
                    let v: Vec<f64> = covs.iter().map(|c| c.cov(i, j)).collect();
                    let lo = v.iter().copied().fold(f64::INFINITY, f64::min);
                    let hi = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let scale = (covs[0].cov(i, i) * covs[0].cov(j, j)).sqrt();
                    worst = worst.max((hi - lo) / scale);
                }
            }
            worst
        };
        let mut rng = Rng(0x528d);
        let shuffled: Vec<EwCov> = (0..20)
            .map(|_| {
                let mut r = rows.clone();
                rng.shuffle(&mut r);
                let mut c = EwCov::new(K).without_runs();
                for row in &r {
                    c.update(&row.x, 1.0, row.w);
                }
                c
            })
            .collect();
        let split: Vec<EwCov> = [1usize, 7, 1000]
            .iter()
            .map(|&m| {
                let s = ewcov_shards(&rows, m);
                let refs: Vec<&EwCov> = s.iter().collect();
                merge_ewcovs(&refs).unwrap()
            })
            .collect();
        let (a, b) = (spread(&shuffled), spread(&split));
        eprintln!("{stream:?}: shuffles spread {a:.2e}, splits {b:.2e} (relative to √(c_ii c_jj))");
        assert!(
            a > 0.0,
            "{stream:?}: twenty orders of one run gave the same bits"
        );
        assert!(
            b <= 10.0 * a,
            "{stream:?}: splits {b:e} spread far past shuffles {a:e}"
        );
    }
}

/// Fabricated shards, built from integer draws alone, merge to pinned
/// bytes: the merge's arithmetic is the same on every platform (it calls no
/// math library and rounds every operation as IEEE-754 says).
#[test]
fn the_merged_sums_are_the_same_bytes_on_every_platform() {
    let mut rng = Rng(0x528e);
    let shards: Vec<EwCov> = (0..9)
        .map(|s| {
            let w = 1.0 + 10.0 * rng.f64();
            let means: Vec<f64> = (0..K)
                .map(|i| 1e3 * rng.normal() + 1e8 * f64::from(u8::from(i == 1)))
                .collect();
            let lower: Vec<f64> = (0..K * (K + 1) / 2).map(|_| rng.normal()).collect();
            let mut c = EwCov::new(K).without_runs();
            c.set_moments_packed(
                &means,
                &lower,
                if s == 4 { 0.0 } else { w },
                Some(w * w * 0.7),
            );
            c
        })
        .collect();
    let refs: Vec<&EwCov> = shards.iter().collect();
    let bytes = named(&merge_ewcovs(&refs).unwrap());
    let fnv = bytes.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    });
    assert_eq!(
        fnv, 0xfd3e_6107_f896_9ddb,
        "the merged bytes' FNV-1a hash moved: {fnv:#018x}"
    );
}

/// The open form's cost, measured: in memory `272·(2 + k + k(k+1))` bytes;
/// saved, each accumulator keeps the words its value reaches.
#[test]
fn the_open_form_costs_what_its_docs_say() {
    for k in [3usize, 20] {
        let mut rng = Rng(0x528f);
        let mut c = EwCov::new(k).without_runs();
        for _ in 0..2000 {
            let x: Vec<f64> = (0..k).map(|i| rng.normal() + 1e3 * i as f64).collect();
            c.update(&x, 1.0, 0.5 + rng.f64());
        }
        let o = OpenEwCov::of_ewcov(&c).unwrap();
        assert_eq!(o.state_bytes(), SUPER_ACC_BYTES * (2 + k + k * (k + 1)));
        eprintln!(
            "k = {k}: ew_cov saved {} B; open in memory {} B, saved {} B",
            named(&c).len(),
            o.state_bytes(),
            named(&o).len()
        );
    }
}
