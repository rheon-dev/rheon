//! The state checks, the small reads, the fast paths that give the same
//! bits (held by counts), and the window hooks `ew_cov` answers through the
//! model trait.

use super::*;
use crate::{Decay, OnlineModel, Stamp};

/// A state's weights are sound where every one is finite and not negative,
/// those of a held block among them; a held block's decays lie in `[0, 1]`.
#[test]
fn a_held_blocks_weights_are_checked_where_rows_are_held() {
    let mut base = EwCov::new(1);
    base.update(&[1.0], 1.0, 1.0);
    assert!(base.has_valid_weights());
    // With no row held, what the block last opened at is not read.
    let mut idle = base.clone();
    idle.pending.w_open = -1.0;
    assert!(idle.has_valid_weights());
    let mut held = base.clone();
    held.pending.x.push(1.0);
    held.pending.lam.push(0.5);
    held.pending.w.push(1.0);
    held.pending.w_open = 1.0;
    assert!(held.has_valid_weights());
    let breaks: [fn(&mut EwCov); 3] = [
        |c| c.pending.w_open = -1.0,
        |c| c.pending.w[0] = -1.0,
        |c| c.pending.lam[0] = 2.0,
    ];
    for (i, change) in breaks.iter().enumerate() {
        let mut bad = held.clone();
        change(&mut bad);
        assert!(!bad.has_valid_weights(), "{i}");
    }
}

/// The unbiasing factor `W² / (W² − Q)` is withheld where one row holds all
/// the weight to rounding, at any scale of the weights, and is 2 for two
/// rows of equal weight.
#[test]
fn one_row_holding_the_weight_has_no_unbiasing() {
    for w in [1.0, 1000.0] {
        let mut c = EwCov::new(1);
        c.update(&[1.0], 1.0, w);
        c.update(&[2.0], 1.0, w * (-48.0f64).exp2());
        assert!(c.unbiased_factor().is_nan(), "{w}: {}", c.unbiased_factor());
        let mut two = EwCov::new(1);
        two.update(&[1.0], 1.0, w);
        two.update(&[2.0], 1.0, w);
        assert_eq!(two.unbiased_factor(), 2.0);
    }
}

/// The mixing factors are those of the row's step, and none where there is
/// no step: no weight in the history and none on the row. A weight that has
/// decayed but not gone still steps.
#[test]
fn the_mixing_factors_are_the_steps() {
    let empty = EwCov::new(1);
    assert_eq!(empty.mixing(1.0, 0.0), None);
    assert_eq!(empty.mixing(1.0, 2.0), Some((0.0, 1.0)));
    let mut c = EwCov::new(1);
    c.update(&[1.0], 1.0, 3.0);
    assert_eq!(c.mixing(1.0, 0.0), Some((1.0, 0.0)));
    assert_eq!(c.mixing(1.0, 1.0), Some((0.75, 0.25)));
    assert_eq!(c.mixing(0.0, 0.0), None);
    // `1e100 · 1e-300 = 1e-200` of weight is left, though `1e-300 / 1e100`
    // is no number a double holds.
    let mut heavy = EwCov::new(1);
    heavy.update(&[1.0], 1.0, 1e100);
    assert_eq!(heavy.mixing(1e-300, 0.0), Some((1.0, 0.0)));
}

/// The total weight is rescaled by a finite positive factor and by nothing
/// else.
#[test]
fn only_a_finite_positive_factor_rescales_the_weight() {
    let mut c = EwCov::new(1);
    c.update(&[1.0], 1.0, 2.0);
    c.update(&[3.0], 1.0, 2.0);
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let mut d = c.clone();
        d.scale_weight(bad);
        assert_eq!(d, c, "{bad}");
    }
    c.scale_weight(0.5);
    assert_eq!(c.n_eff(), 2.0);
}

/// Kish's size of one target's weights is `W² / Q`.
#[test]
fn a_targets_kish_size_is_read_from_its_weight() {
    let mut t = TargetMoments::new(1);
    t.learn(0, 1.0, 0.0, 1.0, 1.0, 3.0);
    t.learn(0, 2.0, 0.75, 0.25, 1.0, 1.0);
    assert_eq!(t.n_kish_of(0, 4.0), Some(16.0 / 10.0));
}

/// The rank-one step splits its rows across threads only for a matrix of
/// `2^19` entries or more, and with more than one thread to give.
#[test]
fn a_rank_one_step_is_split_for_a_large_matrix_alone() {
    for (k, threads, large) in [
        (8, 4, false),
        (724, 4, false),
        (725, 1, false),
        (725, 4, true),
    ] {
        let mut c = EwCov::new(k);
        c.set_threads(threads);
        let x: Vec<f64> = (0..k).map(|i| i as f64).collect();
        let before = PAR_ROWS_TAKEN.with(std::cell::Cell::get);
        c.update(&x, 1.0, 1.0);
        let taken = PAR_ROWS_TAKEN.with(std::cell::Cell::get) - before;
        let split = large && crate::pieces::degree() > 1;
        assert_eq!(taken, u64::from(split), "k {k}, {threads} threads");
    }
}

/// A shrunk copy is written over the buffers of the last one where they are
/// of the accumulator's shape.
#[test]
fn a_shrunk_copy_reuses_the_last_ones_buffers() {
    let mut c = EwCov::new(3);
    for t in 0..5 {
        let x = [f64::from(t), 1.0, f64::from(t * t)];
        c.update(&x, 1.0, 1.0);
    }
    let mut dst = None;
    c.shrunk_into(&mut dst, 0.5, crate::shrink::TargetKind::Diagonal);
    let first = dst.as_ref().unwrap().c.packed().to_vec();
    let at = dst.as_ref().unwrap().m.as_ptr();
    c.shrunk_into(&mut dst, 0.5, crate::shrink::TargetKind::Diagonal);
    assert_eq!(dst.as_ref().unwrap().m.as_ptr(), at);
    assert_eq!(dst.as_ref().unwrap().c.packed(), first);
}

/// The window's hooks: a read far past the window finds it empty, and says
/// which window it reads; a read at the model's own place reads the model.
#[test]
fn a_read_past_the_window_is_keyed_and_empty() {
    let mut cfg = model_cfg(1);
    cfg.window = Some(3.0);
    let mut m = EwCovModel::new(cfg).unwrap();
    for t in 0..5 {
        m.stamp_next(Stamp::from(f64::from(t)));
        m.step(&[1.0], &[], if t == 0 { 0.0 } else { 1.0 }, 1.0);
    }
    let (near, far) = (Stamp::from(4.0), Stamp::from(100.0));
    assert!(!m.window_emptied());
    assert!(m.read_key_at(near).is_none());
    let key = m.read_key_at(far).expect("the window moves");
    assert!(m.read_key_holds(far, &key));
    assert!(!m.read_key_holds(near, &key));
    let copy = m.read_copy_at(far).expect("a read that differs");
    assert!(copy.window_emptied());
}

/// The settled read writes the model's read.
#[test]
fn the_settled_read_is_the_models_read() {
    let mut m = EwCovModel::new(model_cfg(1)).unwrap();
    for x in [1.0, 2.0, 6.0] {
        m.step(&[x], &[], 1.0, 1.0);
    }
    let mut out = crate::Step::default();
    m.predict_settled_into(&[0.0], &[], 1.0, &mut out);
    assert_eq!(out.pred, [3.0]);
}

/// The thread count reaches the co-moments.
#[test]
fn the_thread_count_reaches_the_co_moments() {
    let mut m = EwCovModel::new(model_cfg(2)).unwrap();
    assert_eq!(m.cov.threads(), 1);
    m.set_gram_threads(3);
    assert_eq!(m.cov.threads(), 3);
}

/// A row that comes late is in the window while its own stamp is, at the
/// weight it was given when it came, and leaves whole when its stamp does.
#[test]
fn a_late_row_leaves_the_window_whole() {
    let mut cfg = model_cfg(1);
    cfg.window = Some(3.0);
    cfg.decay = Decay::Halflife(1.0);
    let mut m = EwCovModel::new(cfg).unwrap();
    let feed = |m: &mut EwCovModel, stamp: f64, x: f64, d: f64| {
        m.stamp_next(Stamp::from(stamp));
        m.step(&[x], &[], d, 1.0).pred[0]
    };
    for t in 1..=6 {
        feed(
            &mut m,
            f64::from(t),
            f64::from(t),
            if t == 1 { 0.0 } else { 1.0 },
        );
    }
    // Stamped 4.5, learned at clock 6, so weighted as a row of clock 6.
    feed(&mut m, 4.5, 100.0, 0.0);
    // Read at 7: the rows stamped after 4, the late one among them.
    let got = feed(&mut m, 7.0, 7.0, 1.0);
    let want = (0.5 * 5.0 + 6.0 + 100.0) / 2.5;
    assert!((got - want).abs() < 1e-12, "{got} {want}");
    // Read at 8: the rows stamped after 5, the late one gone from the
    // snapshot it was taken into.
    let got = feed(&mut m, 8.0, 8.0, 1.0);
    let want = (0.5 * 6.0 + 7.0) / 1.5;
    assert!((got - want).abs() < 1e-12, "{got} {want}");
    // Read at 9: the rows stamped after 6.
    let got = feed(&mut m, 9.0, 9.0, 1.0);
    let want = (0.5 * 7.0 + 8.0) / 1.5;
    assert!((got - want).abs() < 1e-12, "{got} {want}");
}

/// A packed triangle with no entry is one of no feature, and a kept matrix
/// is sized once, its upper triangle then left as it is.
#[test]
fn the_ridged_lower_triangle_sizes_a_kept_matrix_once() {
    assert!(LowerTriangle::zeros(0).is_empty());
    assert!(!LowerTriangle::zeros(2).is_empty());
    let mut c = EwCov::new(3);
    c.update(&[1.0, 2.0, 3.0], 1.0, 1.0);
    let mut m = Vec::new();
    c.c.ridged_lower_into(&mut m, 1.0);
    m[1] = 7.0;
    c.c.ridged_lower_into(&mut m, 1.0);
    assert_eq!(m[1], 7.0);
}

/// Switched off, a diagonal accumulator keeps no runs.
#[test]
fn a_diagonal_accumulator_can_be_told_to_keep_no_runs() {
    let mut d = EwCovDiag::with_precision_prior(2, 1.0).unwrap();
    assert!(d.keeps_runs());
    d.set_runs_off();
    assert!(!d.keeps_runs());
}

fn model_cfg(k: usize) -> EwCovCfg {
    EwCovCfg {
        bias: true,
        n_features: k,
        decay: Decay::Halflife(f64::INFINITY),
        stats: vec![EwCovStat::Mean],
        min_weight: 0.0,
        precision_prior: None,
        mahal_quantiles: Vec::new(),
        pca: 0,
        pca_every: 0.0,
        max_rows_between_pca: u32::MAX,
        lags: Vec::new(),
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        shrinkage: None,
    }
}

/// A window's prior scale is the decay carried since its start over the
/// window's weight, `f / W_R`; an empty window, an unknown decay, a decay of
/// zero or less, or a ratio past the doubles keeps the stream's own.
#[test]
fn a_windows_prior_scale_is_the_decay_over_the_windows_weight() {
    assert_eq!(window_precision_scale(5.0, Some(0.5), 2.0), 0.25);
    assert_eq!(window_precision_scale(5.0, Some(3.0), 2.0), 1.5);
    assert_eq!(window_precision_scale(5.0, None, 2.0), 5.0);
    assert_eq!(window_precision_scale(5.0, Some(0.5), 0.0), 5.0);
    assert_eq!(window_precision_scale(5.0, Some(0.5), -2.0), 5.0);
    assert_eq!(window_precision_scale(5.0, Some(0.0), 2.0), 5.0);
    assert_eq!(window_precision_scale(5.0, Some(-1.0), 2.0), 5.0);
    assert_eq!(window_precision_scale(5.0, Some(1e308), 1e-308), 5.0);
}

/// The co-moments' step over a side of 13 features or more runs on the lanes,
/// and over a side below 4 one entry at a time.
#[test]
fn a_wide_rank_one_step_runs_on_the_lanes() {
    for (k, lanes) in [(3, false), (13, true), (20, true)] {
        let mut c = EwCov::new(k);
        let x: Vec<f64> = (0..k).map(|i| i as f64).collect();
        let before = LANE_STEPS.with(std::cell::Cell::get);
        c.update(&x, 1.0, 1.0);
        let taken = LANE_STEPS.with(std::cell::Cell::get) - before;
        assert_eq!(taken, u64::from(lanes), "k {k}");
    }
}

/// A precision whose inverse is past the doubles is withheld, though its log
/// determinant is finite.
#[test]
fn a_precision_past_the_doubles_is_withheld() {
    let c = EwCov::with_precision_prior(1, 1e-310).unwrap();
    assert_eq!(c.precision(), None);
}

/// The sum of squared weights is read in the doubles: where it is below them
/// it is 0, not the value at its own power of two, and so is what its adds
/// left out; with no low part kept there is none.
#[test]
fn a_sum_of_squares_below_the_doubles_reads_as_zero() {
    let mut c = EwCov::new(1);
    c.keep_square_lo();
    for t in 0..20 {
        c.update(&[f64::from(t)], 1.0, 1e-200 * (1.0 + f64::from(t) / 7.0));
    }
    assert_eq!(c.q_sum(), Some(0.0));
    assert!(c.n_kish().unwrap() > 1.0);
    assert_eq!(c.q_lo(), Some(0.0));
    assert!(c.q_lo.is_some_and(|lo| lo != 0.0), "{:?}", c.q_lo);
    c.drop_square_lo();
    assert_eq!(c.q_lo(), None);
}

/// Blocked rows of weight 0 leave the moments as they were.
#[test]
fn a_block_with_no_weight_leaves_the_moments() {
    let mut c = EwCov::new(2);
    c.set_block_rows(4);
    for t in 0..3 {
        c.update(&[f64::from(t), f64::from(t * t)], 1.0, 1.0);
    }
    c.flush();
    let (m, packed) = (c.m.clone(), c.c.packed().to_vec());
    for t in 0..3 {
        c.update(&[f64::from(10 + t), f64::from(t)], 1.0, 0.0);
    }
    c.flush();
    assert_eq!(c.m, m);
    assert_eq!(c.c.packed(), packed);
}

/// A block's row of weight 0 takes no part, whatever it holds, where the
/// block's mean is 0.
#[test]
fn a_blocks_zero_weight_row_takes_no_part() {
    let rows = [(-1.0, 1.0), (1.0, 1.0), (5.0, 0.0), (-3.0, 1.0), (3.0, 1.0)];
    let mut c = EwCov::new(1);
    c.set_block_rows(rows.len());
    for (x, w) in rows {
        c.update(&[x], 1.0, w);
    }
    c.flush();
    assert_eq!(c.m[0], 0.0);
    assert!((c.c.packed()[0] - 5.0).abs() < 1e-12, "{}", c.c.packed()[0]);
}

/// The weighted variance of `v` about its weighted mean.
fn variance(v: &[f64], w: &[f64]) -> f64 {
    let total: f64 = w.iter().sum();
    let mean = v.iter().zip(w).map(|(v, w)| v * w).sum::<f64>() / total;
    v.iter()
        .zip(w)
        .map(|(v, w)| w * (v - mean) * (v - mean))
        .sum::<f64>()
        / total
}

/// `2^52`: an integer level whose doubles step by 1, so a deviation of 8 or
/// less is within a rounding.
const LEVEL: f64 = 4_503_599_627_370_496.0;

/// Two blocks, each row carrying weight `w`, over two features: the first
/// with an ordinary spread of its own, the second `LEVEL` plus the given
/// offsets. Returns the accumulator after both.
fn blocked(history: &[f64], block: &[f64], w: f64) -> EwCov {
    let mut c = EwCov::new(2);
    c.set_block_rows(history.len().max(block.len()));
    for rows in [history, block] {
        for (t, &o) in rows.iter().enumerate() {
            c.update(&[t as f64, LEVEL + o], 1.0, w);
        }
        c.flush();
    }
    c
}

/// A variance of a block holding a value within a rounding of its mean reads
/// that value as the mean: with no history, and merged into one, at any
/// scale of the weights, a subnormal total among them.
#[test]
fn a_blocks_resolved_value_reads_as_its_mean_in_the_variance() {
    // The block's mean rounds to 53, and 58 is within 8 of it.
    let (history, block) = ([1000.0, 1200.0], [0.0, 100.0, 58.0]);
    let resolved = [0.0, 100.0, 53.0];
    for w in [2.0, (-1060f64).exp2()] {
        for history in [&history[..], &[]] {
            let c = blocked(history, &block, w);
            let v: Vec<f64> = history.iter().chain(&resolved).copied().collect();
            let weights = vec![1.0; v.len()];
            let want = variance(&v, &weights);
            let got = c.c.packed()[row_at(1) + 1];
            assert!(
                (got - want).abs() <= 1e-9 * want,
                "w {w}, {history:?}: {got} {want}"
            );
            // The means and the covariance between the features take the
            // whole values; the mean's pair holds it past the level's step.
            let all: Vec<f64> = history.iter().chain(&block).copied().collect();
            let mean = all.iter().sum::<f64>() / all.len() as f64;
            let off = (c.m[1] - LEVEL) + c.m_lo[1] - mean;
            assert!(off.abs() < 1e-9, "w {w}, {history:?}: {off}");
            let index: Vec<f64> = [history.len(), block.len()]
                .iter()
                .flat_map(|&n| (0..n).map(|t| t as f64))
                .collect();
            let mean0 = index.iter().sum::<f64>() / index.len() as f64;
            let want = index
                .iter()
                .zip(&all)
                .map(|(t, o)| (t - mean0) * (o - mean))
                .sum::<f64>()
                / all.len() as f64;
            let got = c.c.packed()[row_at(1)];
            assert!(
                (got - want).abs() <= 1e-9 * want.abs().max(1.0),
                "w {w}, {history:?}: {got} {want}"
            );
        }
    }
}

/// A history's mean within a rounding of a block's mean reads as the block's
/// in the variance: the history keeps its own spread, placed at the block's.
#[test]
fn a_history_mean_within_a_rounding_reads_as_the_blocks() {
    // The history's mean is `LEVEL + 47`, the block's rounds to `LEVEL + 50`,
    // and no value of the block is within 8 of it.
    let (history, block) = ([17.0, 77.0], [0.0, 101.0]);
    for w in [1.0, (-1060f64).exp2()] {
        let c = blocked(&history, &block, w);
        let v = [20.0, 80.0, 0.0, 101.0];
        let want = variance(&v, &[1.0; 4]);
        let got = c.c.packed()[row_at(1) + 1];
        assert!((got - want).abs() <= 1e-9 * want, "w {w}: {got} {want}");
    }
}

/// Rows of two features: value, decay factor and weight.
fn partial_rows() -> Vec<([f64; 2], f64, f64)> {
    vec![
        ([1.0, -2.0], 1.0, 2.0),
        ([3.0, 0.5], 0.9, 1.0),
        ([-4.0, 7.0], 0.8, 0.0),
        ([0.25, 1.0], 0.5, 3.0),
    ]
}

/// The mean-only step moves the means, the weights and the prior's scale as
/// a full step does, leaving the co-moments, and counts a row of weight
/// above 0 alone for the runs.
#[test]
fn a_mean_only_step_moves_all_but_the_co_moments() {
    let mut full = EwCov::new(2);
    let mut only = EwCov::new(2);
    let fixed = only.c.packed().to_vec();
    for (x, lam, w) in partial_rows() {
        full.update(&x, lam, w);
        only.update_mean_only(&x, lam, w);
        assert_eq!(only.m, full.m);
        assert_eq!(
            (only.w_sum, only.prior_scale, only.q_sum),
            (full.w_sum, full.prior_scale, full.q_sum)
        );
    }
    assert_eq!(only.c.packed(), fixed);
    assert_eq!(only.rows_learned, 3);
    assert_eq!(full.rows_learned, 3);
}

/// The co-moment step is `C' = a·C + b·δδᵀ` about frozen means.
#[test]
fn a_co_moment_only_step_keeps_the_means() {
    let mut c = EwCov::new(2);
    c.update(&[1.0, -2.0], 1.0, 2.0);
    c.update(&[3.0, 0.5], 1.0, 1.0);
    for (x, lam, w) in partial_rows() {
        let (before, m, w_sum) = (c.c.to_full(), c.m.clone(), c.w_sum);
        let learned = c.rows_learned;
        c.update_cov_only(&x, lam, w);
        assert_eq!(c.m, m);
        let w_new = lam * w_sum + w;
        let (a, b) = (lam * w_sum / w_new, w / w_new);
        assert_eq!(c.w_sum, w_new);
        assert_eq!(c.rows_learned, learned + u64::from(w > 0.0));
        let d = [x[0] - m[0], x[1] - m[1]];
        let after = c.c.to_full();
        for i in 0..2 {
            for j in 0..2 {
                let want = a * before[i * 2 + j] + b * d[i] * d[j];
                let got = after[i * 2 + j];
                assert!((got - want).abs() < 1e-12, "{i}{j}: {got} {want}");
            }
        }
    }
}

/// A row of weight 0 with no weight left to age is the decay alone: the
/// weight stays 0 and the prior's scale ages.
#[test]
fn a_partial_step_with_no_weight_to_age_is_the_decay() {
    type Step = fn(&mut EwCov, &[f64], f64, f64);
    let steps: [Step; 2] = [EwCov::update_mean_only, EwCov::update_cov_only];
    for step in steps {
        // No history: the decay is all there is.
        let mut empty = EwCov::new(1);
        step(&mut empty, &[1.0], 0.5, 0.0);
        assert_eq!((empty.w_sum, empty.prior_scale), (0.0, 0.5));
        // A decay that takes the whole history.
        let mut full = EwCov::new(1);
        full.update(&[1.0], 1.0, 3.0);
        step(&mut full, &[2.0], 0.0, 0.0);
        assert_eq!((full.w_sum, full.prior_scale), (0.0, 0.0));
    }
}

/// A row of weight 0 takes no step of the means, not even one of 0, which
/// would round the pair afresh.
#[test]
fn a_zero_weight_row_leaves_the_means_pair() {
    let step: [fn(&mut EwCov); 2] = [
        |c| c.update_mean_only(&[5.0], 1.0, 0.0),
        |c| c.update(&[5.0], 1.0, 0.0),
    ];
    for f in step {
        let mut c = EwCov::new(1);
        c.update(&[1.0], 1.0, 1.0);
        // A low part past half a rounding step, as a step larger than the
        // mean leaves one.
        c.m_lo[0] = 0.9 * f64::EPSILON;
        let pair = (c.m.clone(), c.m_lo.clone());
        f(&mut c);
        assert_eq!((c.m.clone(), c.m_lo.clone()), pair);
    }
}

/// A history all but forgotten by the row's decay leaves the mean at the row
/// with its small share of the history's mean, `x − a·(x − m)`.
#[test]
fn a_forgotten_historys_mean_is_taken_from_the_row() {
    let step: [fn(&mut EwCov, f64); 2] = [
        |c, lam| c.update_mean_only(&[1.0], lam, 1.0),
        |c, lam| c.update(&[1.0], lam, 1.0),
    ];
    for f in step {
        let mut c = EwCov::new(1);
        c.update(&[1e16], 1.0, 1.0);
        f(&mut c, 1e-20);
        // `a = 1e-20` of 1e16 is 1e-4.
        assert!((c.m[0] - 1.0001).abs() < 1e-12, "{}", c.m[0]);
    }
}

/// The targets' squares keep their low parts once asked to, one a target,
/// and read them at the sums' own scale.
#[test]
fn a_targets_low_parts_are_kept_once_asked() {
    let mut t = TargetMoments::new(2);
    assert!(!t.keeps_lo());
    assert_eq!(t.q_lo_value(0), None);
    assert!(t.lo_fits());
    t.keep_square_lo();
    assert!(t.keeps_lo());
    assert_eq!(t.q_lo_value(0), Some(0.0));
    for i in 0..20 {
        t.learn(0, f64::from(i), 0.5, 0.5, 1.0, 1.0 + f64::from(i) / 7.0);
    }
    let lo = t.q_lo_value(0).unwrap();
    assert_eq!(lo, t.q_lo[0]);
    assert_ne!(lo, 0.0);
    let q_lo = t.q_lo.clone();
    t.keep_square_lo();
    assert_eq!(t.q_lo, q_lo, "kept low parts are not started again");
    assert!(t.lo_fits());
    for bad in [vec![0.0], vec![0.0; 3], vec![f64::NAN, 0.0]] {
        let mut b = t.clone();
        b.q_lo = bad;
        assert!(!b.lo_fits());
    }
    // Below the doubles the low part reads as the sum does.
    let mut tiny = TargetMoments::new(1);
    tiny.keep_square_lo();
    for i in 0..20 {
        tiny.learn(
            0,
            f64::from(i),
            0.5,
            0.5,
            1.0,
            1e-200 * (1.0 + f64::from(i) / 7.0),
        );
    }
    assert_ne!(tiny.q_lo[0], 0.0);
    assert_eq!(tiny.q_lo_value(0), Some(0.0));
}

/// The powers of 4 of the targets' squares are none, or one a target and
/// each one a weight in the doubles can make.
#[test]
fn the_targets_scales_are_checked() {
    let mut t = TargetMoments::new(2);
    assert!(t.scales_fit());
    t.q_scale = vec![0, -5];
    assert!(t.scales_fit());
    for bad in [vec![0], vec![0; 3], vec![0, 2000]] {
        t.q_scale = bad;
        assert!(!t.scales_fit(), "{:?}", t.q_scale);
    }
}

/// Targets hold one sum of squares where every sum and power of 4 agrees.
#[test]
fn all_targets_square_sums_are_equal_or_not() {
    let mut t = TargetMoments::new(0);
    assert!(!t.all_q_equal());
    t = TargetMoments::new(3);
    assert!(t.all_q_equal());
    t.q = vec![2.0, 2.0, 2.0];
    assert!(t.all_q_equal());
    t.q[2] = 3.0;
    assert!(!t.all_q_equal());
    t.q[2] = 2.0;
    t.q_scale = vec![-4, -4, -4];
    assert!(t.all_q_equal());
    t.q_scale[2] = -3;
    assert!(!t.all_q_equal());
}

/// Each row's variance step is the pooled one, a resolved feature keeping
/// the history's share alone, a row of weight 0 leaving it, and the other
/// feature as ever.
#[test]
fn a_resolved_row_keeps_its_variances_share() {
    for w in [1.0, 0.0] {
        let mut c = EwCov::new(2);
        c.update(&[1.0, 100.0], 1.0, 1.0);
        c.update(&[5.0, 108.0], 1.0, 1.0);
        let before = c.c.to_full();
        let m = c.m.clone();
        // Feature 1 at its mean, which is within a rounding of it.
        let x = [2.0, m[1] * (1.0 + 2.0 * f64::EPSILON)];
        assert_ne!(x[1], m[1]);
        c.update(&x, 1.0, w);
        let (a, b) = (2.0 / (2.0 + w), w / (2.0 + w));
        let after = c.c.to_full();
        assert_eq!(after[3], a * before[3], "w {w}");
        let d = x[0] - m[0];
        let want = a * before[0] + a * b * d * d;
        assert!(
            (after[0] - want).abs() < 1e-12,
            "w {w}: {} {want}",
            after[0]
        );
    }
}

/// A shrunk copy is the accumulator's own copy shrunk, whatever it is
/// written over: a fresh one or one of another shape. While rows are held it
/// takes the merged copy's means and weights, not the unmerged ones.
#[test]
fn a_shrunk_copy_is_the_accumulator_shrunk() {
    let mut c = EwCov::new(2);
    for t in 0..5 {
        c.update(&[f64::from(t), f64::from(t * t)], 1.0, 1.0);
    }
    let want = |c: &EwCov| {
        let mut out = None;
        c.shrunk_into(&mut out, 0.5, crate::shrink::TargetKind::Diagonal);
        out.unwrap()
    };
    // Over a destination of another shape.
    let mut dst = Some(c.clone());
    dst.as_mut().unwrap().m.push(0.0);
    c.shrunk_into(&mut dst, 0.5, crate::shrink::TargetKind::Diagonal);
    assert_eq!(dst.unwrap(), want(&c));
    // Over a kept one, while rows are held: the held rows are merged.
    let mut held = c.clone();
    held.set_block_rows(8);
    held.update(&[7.0, -1.0], 1.0, 1.0);
    held.update(&[2.0, 3.0], 1.0, 1.0);
    let merged = held.flushed().into_owned();
    let mut dst = Some(merged.clone());
    held.shrunk_into(&mut dst, 0.5, crate::shrink::TargetKind::Diagonal);
    let got = dst.unwrap();
    assert_eq!(
        (got.m, got.w_sum, got.q_sum),
        (merged.m, merged.w_sum, merged.q_sum)
    );
}

/// The window's prior is read as the first row's weight over the window's
/// total; anything else leaves the scale.
#[test]
fn a_windows_prior_is_the_first_rows_share() {
    let mut c = EwCov::with_precision_prior(1, 1.0).unwrap();
    c.update(&[1.0], 1.0, 4.0);
    c.precision_scale = 7.0;
    let set = |sum: f64, w_sum: f64| {
        let mut d = c.clone();
        d.w_sum = w_sum;
        d.set_window_prior(sum);
        d.precision_scale
    };
    assert_eq!(set(2.0, 4.0), 0.5);
    for (sum, w_sum) in [(0.0, 4.0), (-2.0, 4.0), (1.0, 0.0), (1e308, 1e-308)] {
        assert_eq!(set(sum, w_sum), 7.0, "{sum} {w_sum}");
    }
    // A share below the doubles is none.
    assert_eq!(set(1e-320, 1e10), 7.0);
}

/// A snapshot's squares are the live ones decayed by the square of the decay,
/// the low parts coming only where none was taken, and counted as they are
/// written.
#[test]
fn a_snapshots_squares_decay_by_the_square() {
    let mut t = TargetMoments::new(2);
    t.keep_square_lo();
    for i in 0..5 {
        for j in 0..2 {
            t.learn(j, f64::from(i), 0.5, 0.5, 1.0, 3.0 + f64::from(i));
        }
    }
    for lam in [1.0, 0.5] {
        let snap = t.decayed(lam);
        for (j, q) in snap.q.iter().enumerate() {
            assert_eq!(*q, lam * lam * t.q_value(j), "{lam}");
        }
        assert_eq!(snap.keeps_lo(), lam == 1.0);
        assert_eq!(t.lo_bytes(lam), if lam == 1.0 { 16 } else { 0 });
    }
}

/// A target's sum of squares that keeps its low part is kept at the same
/// power of 4 as one that does not, so both give the same Kish size at
/// weights whose squares leave the doubles.
#[test]
fn a_targets_low_parts_leave_its_scale() {
    let mut plain = TargetMoments::new(1);
    let mut lows = TargetMoments::new(1);
    lows.keep_square_lo();
    let mut total = 0.0;
    for i in 0..20 {
        let w = 1e-200 * (1.0 + f64::from(i) / 7.0);
        total += w;
        for t in [&mut plain, &mut lows] {
            t.learn(0, f64::from(i), 0.5, 0.5, 1.0, w);
        }
    }
    let kish = |t: &TargetMoments| t.n_kish_of(0, total).unwrap();
    assert!((kish(&lows) - kish(&plain)).abs() <= 1e-12 * kish(&plain));
    assert!(
        kish(&plain) > 10.0 && kish(&plain) <= 20.0,
        "{}",
        kish(&plain)
    );
}

/// Rows that reach every branch of a partial step: a first row of weight 0,
/// ordinary rows, a row of weight 0, a decay that takes the history with and
/// without a weight, a history all but forgotten, and a value within a
/// rounding of its mean.
fn edge_rows(mean1: f64) -> Vec<([f64; 2], f64, f64)> {
    vec![
        ([9.0, 9.0], 0.5, 0.0),
        ([1.0, mean1], 1.0, 2.0),
        ([3.0, mean1], 0.9, 1.0),
        ([-4.0, mean1 * (1.0 + 2.0 * f64::EPSILON)], 0.8, 0.5),
        ([2.0, 3.0], 0.7, 0.0),
        ([0.25, 1.0], 0.5, 3.0),
        ([1e16, 1.0], 1.0, 1.0),
        ([1.0, 2.0], 1e-20, 1.0),
        ([5.0, -1.0], 0.0, 0.0),
        ([2.0, -3.0], 1.0, 4.0),
        ([7.0, 7.0], 0.0, 2.0),
        ([0.5, 6.0], 0.9, 1.0),
    ]
}

/// The diagonal accumulator's partial steps are the full accumulator's, on
/// its diagonal, to the bit, with the sum of squares' low part kept.
#[test]
fn the_diagonal_partial_steps_are_the_full_ones() {
    type Full = fn(&mut EwCov, &[f64], f64, f64);
    type Diag = fn(&mut EwCovDiag, &[f64], f64, f64);
    let steps: [(Full, Diag); 3] = [
        (EwCov::update_mean_only, EwCovDiag::update_mean_only),
        (EwCov::update_cov_only, EwCovDiag::update_cov_only),
        (EwCov::update, EwCovDiag::update),
    ];
    for (full_step, diag_step) in steps {
        // A first fit, then the edge rows; `mean1` is the second feature's.
        let mut cov = EwCov::with_precision_prior(2, 0.3).unwrap();
        let mut diag = EwCovDiag::with_precision_prior(2, 0.3).unwrap();
        cov.keep_square_lo();
        diag.keep_square_lo();
        cov.update(&[1.0, 100.0], 1.0, 1.0);
        diag.update(&[1.0, 100.0], 1.0, 1.0);
        let mean1 = cov.m[1];
        for (i, (x, lam, w)) in edge_rows(mean1).into_iter().enumerate() {
            full_step(&mut cov, &x, lam, w);
            diag_step(&mut diag, &x, lam, w);
            assert_eq!(diag, EwCovDiag::of(&cov), "row {i}");
        }
        assert!(diag.rows_learned() > 5);
    }
}

/// The diagonal's low part of the sum of squares is read and dropped as the
/// full accumulator's.
#[test]
fn the_diagonals_low_part_is_kept_and_read() {
    let mut diag = EwCovDiag::with_precision_prior(1, 1.0).unwrap();
    assert_eq!(diag.q_lo(), None);
    diag.keep_square_lo();
    assert_eq!(diag.q_lo(), Some(0.0));
    for i in 0..20 {
        diag.update(&[f64::from(i)], 1.0, 1.0 + f64::from(i) / 7.0);
    }
    let lo = diag.q_lo().unwrap();
    assert_ne!(lo, 0.0);
    diag.keep_square_lo();
    assert_eq!(diag.q_lo(), Some(lo));
    let q = diag.q_sum().unwrap();
    diag.decay(0.5);
    assert_eq!(diag.q_sum(), Some(0.25 * q));
    assert_eq!(diag.q_lo(), Some(0.25 * lo));
    diag.drop_square_lo();
    assert_eq!(diag.q_lo(), None);
}

/// An update held with no step held leaves the blocked accumulator's merge
/// bound as the plain one's.
#[test]
fn an_empty_held_update_keeps_the_merge_bound() {
    let feed = |c: &mut EwCov, held: Option<&mut HeldSteps>, t: u64| {
        let x = [t as f64, (t * t % 7) as f64];
        match held {
            Some(h) => c.update_held(&x, 0.9, 1.0, h),
            None => c.update(&x, 0.9, 1.0),
        }
    };
    let (mut plain, mut via) = (EwCov::new(2), EwCov::new(2));
    plain.set_block_rows(4);
    via.set_block_rows(4);
    let mut held = HeldSteps::default();
    for t in 0..12 {
        feed(&mut plain, None, t);
        feed(&mut via, Some(&mut held), t);
    }
    plain.flush();
    via.flush();
    let bound = plain.merge_rounding().expect("a bound after a merge");
    assert!(bound.iter().all(|e| *e > 0.0));
    assert_eq!(via.merge_rounding(), Some(bound));
    // A copy of the accumulator keeps the bound.
    assert_eq!(plain.clone().merge_rounding(), Some(bound));
    let mut over = EwCov::new(2);
    over.clone_from(&plain);
    assert_eq!(over.merge_rounding(), Some(bound));
}

/// No bound is read for no feature.
#[test]
fn no_merge_bound_for_no_feature() {
    assert_eq!(merge_bound::MergeBound::default().get(0), None);
    let mut b = merge_bound::MergeBound::default();
    let mut c = LowerTriangle::zeros(1);
    c.packed_mut()[0] = f64::NAN;
    b.open(&c, 1);
    assert_eq!(b.get(1), Some(&[f64::INFINITY][..]));
}

/// The statistics a spec asks for decide whether a read needs a precision
/// matrix and whether a diagonal shrinkage can be read without a copy.
#[test]
fn the_statistics_asked_decide_what_a_read_needs() {
    use EwCovStat::{Loglik, Mahal, Mean, PartialCorr};
    for (stats, needs, inline) in [
        (&[Mean][..], false, true),
        (&[PartialCorr], true, false),
        (&[Loglik], true, false),
        (&[Mahal], false, false),
        (&[Mean, Mahal], false, false),
        (&[PartialCorr, Loglik, Mahal], true, false),
    ] {
        let m = StatsMask::of(stats);
        assert_eq!(m.needs_precision(), needs, "{stats:?}");
        assert_eq!(m.diag_inline_ok(), inline, "{stats:?}");
    }
    // A mask never made reads as needing everything.
    assert!(StatsMask::default().needs_precision());
}

/// The Gaussian log-density is `−½ (k ln 2π + ln det(s·Σ) + d²)`, and none
/// where a part is not finite or the scale is not positive.
#[test]
fn the_log_density_from_its_parts() {
    let want = -0.5 * (2.0 * std::f64::consts::TAU.ln() + 3f64.ln() + 2.0 * 2f64.ln() + 5.0);
    let got = EwCovModel::loglik_from_quad(2, 2.0, 3f64.ln(), 5.0);
    assert!((got - want).abs() < 1e-12, "{got} {want}");
    // A distance a rounding below 0 is 0.
    assert_eq!(
        EwCovModel::loglik_from_quad(2, 2.0, 0.0, -1e-12),
        EwCovModel::loglik_from_quad(2, 2.0, 0.0, 0.0)
    );
    for (scale, ld, d2) in [
        (0.0, 0.0, 1.0),
        (-1.0, 0.0, 1.0),
        (f64::INFINITY, 0.0, 1.0),
        (1.0, f64::NAN, 1.0),
        (1.0, f64::INFINITY, 1.0),
        (1.0, 0.0, f64::INFINITY),
        (1.0, 0.0, f64::NAN),
    ] {
        assert!(
            EwCovModel::loglik_from_quad(2, scale, ld, d2).is_nan(),
            "{scale} {ld} {d2}"
        );
    }
}

/// A target whose window keeps no digit of its sum of squares reads the sum
/// whose Kish size is the window's count of its rows, or 0 with no count.
#[test]
fn a_window_without_digits_reads_the_counted_sum() {
    let mut t = TargetMoments::new(1);
    t.q = vec![1.0];
    let old = t.clone();
    let per = [Some((0.5, 1.5))];
    for (counts, q) in [
        (Some((4.0, 2.0)), 8.0),
        (Some((6.0, 3.0)), 12.0),
        (Some((4.0, 0.0)), 0.0),
        (None, 0.0),
    ] {
        let mut out = TargetMoments::new(1);
        t.truncated_into(&old, 1.0, &per, |_| counts, &mut out);
        assert_eq!(out.q[0], q, "{counts:?}");
    }
}

/// A block that leaves its history all but forgotten takes the mean from the
/// block's own, with the history's small share of the difference.
#[test]
fn a_block_after_a_forgotten_history_takes_the_mean_from_itself() {
    let mut c = EwCov::new(1);
    c.set_block_rows(2);
    c.update(&[1e16], 1.0, 1.0);
    c.flush();
    c.update(&[1.0], 1e-20, 1.0);
    c.update(&[1.0], 1.0, 1.0);
    c.flush();
    // `1 − a·(1 − 1e16)` with `a = 1e-20 / 2`.
    assert!((c.m[0] - 1.00005).abs() < 1e-12, "{}", c.m[0]);
}

/// The co-moment step on three features from an accumulator that has stepped
/// no other way: every pair and variance, `C' = a·C + b·δδᵀ` about the means.
#[test]
fn a_first_co_moment_only_step_moves_every_pair() {
    let mut c = EwCov::from_moments(
        3,
        2.0,
        &[1.0, -2.0, 0.5],
        &[4.0, 1.0, 0.5, 1.0, 3.0, -0.25, 0.5, -0.25, 2.0],
        0.1,
    )
    .unwrap();
    let before = c.c.to_full();
    let m = c.m.clone();
    let x = [3.0, 1.0, -1.5];
    c.update_cov_only(&x, 1.0, 2.0);
    let after = c.c.to_full();
    for i in 0..3 {
        for j in 0..3 {
            let want = 0.5 * before[i * 3 + j] + 0.5 * (x[i] - m[i]) * (x[j] - m[j]);
            let got = after[i * 3 + j];
            assert!((got - want).abs() < 1e-12, "{i}{j}: {got} {want}");
        }
    }
}

/// A row whose values are exactly at the means takes the ordinary step, and
/// one a rounding from them the resolved one.
#[test]
fn a_value_at_its_mean_takes_the_ordinary_step() {
    let mut c = EwCov::new(2);
    c.update(&[2.0, 8.0], 1.0, 1.0);
    c.update(&[2.0, 8.0], 1.0, 1.0);
    let taken = |c: &mut EwCov, x: [f64; 2]| {
        let before = RESOLVED_STEPS.with(std::cell::Cell::get);
        c.update(&x, 1.0, 1.0);
        RESOLVED_STEPS.with(std::cell::Cell::get) - before
    };
    assert_eq!(taken(&mut c, [2.0, 8.0]), 0);
    assert_eq!(taken(&mut c, [2.0, 9.0]), 0);
    let mean = c.m[0];
    assert_eq!(taken(&mut c, [mean * (1.0 + f64::EPSILON), 9.0]), 1);
}

/// Forgetting the runs leaves no held value until a new one starts.
#[test]
fn forgetting_the_runs_leaves_none_held() {
    let mut c = EwCov::new(1);
    c.update(&[3.0], 1.0, 1.0);
    c.update(&[3.0], 1.0, 1.0);
    assert_eq!(c.held_from(0, 1), Some(3.0));
    c.forget_runs();
    assert_eq!(c.held_from(0, 1), None);
}

/// A mask made from a spec is marked as made, and holds a bit for each of
/// the statistics that need more than the moments.
#[test]
fn a_statistics_mask_holds_each_statistic_s_bit() {
    use EwCovStat::{Loglik, Mahal, Mean, PartialCorr};
    for (stats, bits) in [
        (&[Mean][..], STATS_INIT),
        (&[PartialCorr], STATS_INIT | STATS_PARTIAL),
        (&[Loglik], STATS_INIT | STATS_LOGLIK),
        (&[Mahal], STATS_INIT | STATS_MAHAL),
        (
            &[PartialCorr, Loglik, Mahal],
            STATS_INIT | STATS_PARTIAL | STATS_LOGLIK | STATS_MAHAL,
        ),
    ] {
        assert_eq!(StatsMask::of(stats).0, bits, "{stats:?}");
    }
}

/// The diagonal partial steps are the full ones' from empty, with a row of
/// weight 0 first, and at weights far below 1.
#[test]
fn the_diagonal_partial_steps_from_empty_and_at_tiny_weights() {
    type Full = fn(&mut EwCov, &[f64], f64, f64);
    type Diag = fn(&mut EwCovDiag, &[f64], f64, f64);
    let steps: [(Full, Diag); 2] = [
        (EwCov::update_mean_only, EwCovDiag::update_mean_only),
        (EwCov::update_cov_only, EwCovDiag::update_cov_only),
    ];
    for (full_step, diag_step) in steps {
        for scale in [1.0, 1e-20] {
            let mut cov = EwCov::with_precision_prior(2, 0.3).unwrap();
            let mut diag = EwCovDiag::with_precision_prior(2, 0.3).unwrap();
            let rows = [
                ([9.0, 9.0], 0.5, 0.0),
                ([1.0, 100.0], 1.0, 2.0),
                ([3.0, 50.0], 0.5, 1.0),
                ([-4.0, 70.0], 0.5, 3.0),
            ];
            for (i, (x, lam, w)) in rows.into_iter().enumerate() {
                full_step(&mut cov, &x, lam, w * scale);
                diag_step(&mut diag, &x, lam, w * scale);
                assert_eq!(diag, EwCovDiag::of(&cov), "{scale} row {i}");
            }
        }
    }
}

/// Held steps with a row a rounding from a mean among them end where the rows
/// taken one by one do: the held ones are merged before that row.
#[test]
fn held_steps_are_merged_before_a_resolved_row() {
    let (mut plain, mut via) = (EwCov::new(2), EwCov::new(2));
    let mut held = HeldSteps::default();
    for t in 0..9 {
        let t64 = f64::from(t);
        let x = if t == 4 {
            // A rounding from the first mean.
            [plain.m[0] * (1.0 + f64::EPSILON), 7.0]
        } else {
            [1.0 + 0.5 * t64, t64 * t64 % 5.0]
        };
        plain.update(&x, 0.95, 1.0);
        via.update_held(&x, 0.95, 1.0, &mut held);
    }
    via.merge_held(&mut held);
    assert_eq!(via.c.packed(), plain.c.packed());
    assert_eq!(via.m, plain.m);
}
