use super::*;
use crate::ns_of_seconds;

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let u = ((*s >> 11) as f64) / ((1u64 << 53) as f64);
    2.0 * u - 1.0
}

fn plain_mi_and_mm(xs: &[f64], ys: &[f64], ws: &[f64], xe: &[f64], ye: &[f64]) -> (f64, f64) {
    let bx = xe.len() + 1;
    let by = ye.len() + 1;
    let mut c = vec![0.0; bx * by];
    // Kish's size of the weights, the count Miller-Madow's term reads
    // (PLAN 584 M14-8): the row count at unit weights.
    let mut w2 = 0.0;
    for ((&x, &y), &w) in xs.iter().zip(ys).zip(ws) {
        if !(w > 0.0 && x.is_finite() && y.is_finite()) {
            continue;
        }
        w2 += w * w;
        let a = xe.partition_point(|e| *e <= x);
        let b = ye.partition_point(|e| *e <= y);
        c[a * by + b] += w;
    }
    let n: f64 = c.iter().sum();
    if !n.is_finite() || n <= 0.0 {
        return (f64::NAN, f64::NAN);
    }
    let mut na = vec![0.0; bx];
    let mut nb = vec![0.0; by];
    for a in 0..bx {
        for b in 0..by {
            let v = c[a * by + b];
            na[a] += v;
            nb[b] += v;
        }
    }
    // A margin in one occupied bin: no reading (PLAN 584 M14-9).
    if na.iter().filter(|v| **v > 0.0).count() < 2 || nb.iter().filter(|v| **v > 0.0).count() < 2 {
        return (f64::NAN, f64::NAN);
    }
    let hx: f64 = na
        .iter()
        .filter(|&&v| v > 0.0)
        .map(|&v| -(v / n) * libm::log(v / n))
        .sum();
    let hy: f64 = nb
        .iter()
        .filter(|&&v| v > 0.0)
        .map(|&v| -(v / n) * libm::log(v / n))
        .sum();
    let hxy: f64 = c
        .iter()
        .filter(|&&v| v > 0.0)
        .map(|&v| -(v / n) * libm::log(v / n))
        .sum();
    let mi = (hx + hy - hxy).max(0.0);
    let b_xy = c.iter().filter(|&&v| v > 0.0).count() as i64;
    let b_x = na.iter().filter(|&&v| v > 0.0).count() as i64;
    let b_y = nb.iter().filter(|&&v| v > 0.0).count() as i64;
    let n_e = n * n / w2;
    let mm = mi - (b_xy - b_x - b_y + 1) as f64 / (2.0 * n_e);
    (mi, mm)
}

fn brute_kendall(xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len();
    if n < 2 {
        return f64::NAN;
    }
    let (mut s, mut n0, mut n1, mut n2) = (0i64, 0i64, 0i64, 0i64);
    for i in 0..n {
        for j in (i + 1)..n {
            let sx = if xs[i] > xs[j] {
                1
            } else if xs[i] < xs[j] {
                -1
            } else {
                0
            };
            let sy = if ys[i] > ys[j] {
                1
            } else if ys[i] < ys[j] {
                -1
            } else {
                0
            };
            s += sx * sy;
            n0 += 1;
            n1 += i64::from(sx == 0);
            n2 += i64::from(sy == 0);
        }
    }
    let den = ((n0 - n1) as f64 * (n0 - n2) as f64).sqrt();
    if den > 0.0 { s as f64 / den } else { f64::NAN }
}

fn brute_xi(xs: &[f64], ys: &[f64]) -> f64 {
    // Chatterjee's xi averaged over uniformly random tie breaks in `x`
    // (PLAN 584 M14-1), from the definition by pairs: inside a tie group of
    // `m`, `m − 1` adjacent pairs each of mean `|r_a − r_b|` over the
    // group's `m(m − 1)` ordered pairs; between consecutive groups, the
    // mean over their cross pairs. Double loops, no prefix sums.
    let n = xs.len();
    if n < 2 {
        return f64::NAN;
    }
    let r = |y: f64| ys.iter().filter(|&&v| v <= y).count() as f64;
    let l: Vec<f64> = ys
        .iter()
        .map(|&y| ys.iter().filter(|&&v| v >= y).count() as f64)
        .collect();
    let mut levels: Vec<f64> = xs.to_vec();
    levels.sort_by(|a, b| a.partial_cmp(b).unwrap());
    levels.dedup();
    let groups: Vec<Vec<f64>> = levels
        .iter()
        .map(|v| (0..n).filter(|&i| xs[i] == *v).map(|i| r(ys[i])).collect())
        .collect();
    let mut num = 0.0;
    for (gi, g) in groups.iter().enumerate() {
        let m = g.len() as f64;
        if g.len() > 1 {
            let mut s = 0.0;
            for a in g {
                for b in g {
                    s += (a - b).abs();
                }
            }
            num += (m - 1.0) * s / (m * (m - 1.0));
        }
        if gi > 0 {
            let h = &groups[gi - 1];
            let mut s = 0.0;
            for a in h {
                for b in g {
                    s += (a - b).abs();
                }
            }
            num += s / (h.len() as f64 * m);
        }
    }
    let den: f64 = 2.0 * l.iter().map(|li| li * (n as f64 - li)).sum::<f64>();
    if den > 0.0 {
        1.0 - (n as f64 * num) / den
    } else {
        f64::NAN
    }
}

#[test]
fn cfg_validation_refuses_every_invalid_combination() {
    let base = DependenceCfg::default();
    assert!(base.validate().is_ok());

    // Dims and measures
    assert!(
        DependenceCfg {
            n_features: 0,
            ..base.clone()
        }
        .validate()
        .is_err()
    );
    assert!(
        DependenceCfg {
            n_targets: 0,
            ..base.clone()
        }
        .validate()
        .is_err()
    );
    assert!(
        DependenceCfg {
            measures: vec![],
            ..base.clone()
        }
        .validate()
        .is_err()
    );
    assert!(
        DependenceCfg {
            measures: vec![DependenceMeasure::Mi, DependenceMeasure::Mi],
            ..base.clone()
        }
        .validate()
        .is_err()
    );

    // Decay incompatibilities (Miller-Madow reads Kish's size under a
    // decay, PLAN 584 M14-8: accepted).
    assert!(
        DependenceCfg {
            measures: vec![DependenceMeasure::MiMm],
            decay: Decay::Halflife(50.0),
            ..base.clone()
        }
        .validate()
        .is_ok()
    );
    assert!(
        DependenceCfg {
            measures: vec![DependenceMeasure::Spearman],
            window_rows: Some(20),
            decay: Decay::Halflife(50.0),
            ..base.clone()
        }
        .validate()
        .is_err()
    );
    assert!(
        DependenceCfg {
            measures: vec![DependenceMeasure::Mi],
            window_rows: Some(20),
            decay: Decay::Lam(0.95),
            ..base.clone()
        }
        .validate()
        .is_err()
    );

    // Ranks without window
    for m in [
        DependenceMeasure::Spearman,
        DependenceMeasure::Kendall,
        DependenceMeasure::Xi,
    ] {
        assert!(
            DependenceCfg {
                measures: vec![m],
                ..base.clone()
            }
            .validate()
            .is_err()
        );
    }

    // Windows and closed
    assert!(
        DependenceCfg {
            window_rows: Some(0),
            ..base.clone()
        }
        .validate()
        .is_err()
    );
    assert!(
        DependenceCfg {
            window_clock: Some(0.0),
            ..base.clone()
        }
        .validate()
        .is_err()
    );
    assert!(
        DependenceCfg {
            window_clock: Some(f64::INFINITY),
            ..base.clone()
        }
        .validate()
        .is_err()
    );
    assert!(
        DependenceCfg {
            window_rows: Some(10),
            window_clock: Some(10.0),
            ..base.clone()
        }
        .validate()
        .is_err()
    );
    assert!(
        DependenceCfg {
            closed: WindowClosed::Both,
            ..base.clone()
        }
        .validate()
        .is_err()
    );

    // Bins & edges
    assert!(
        DependenceCfg {
            bins: 1,
            ..base.clone()
        }
        .validate()
        .is_err()
    );
    assert!(
        DependenceCfg {
            target_bins: 1,
            ..base.clone()
        }
        .validate()
        .is_err()
    );
    assert!(
        DependenceCfg {
            bin_warm_rows: Some(1),
            ..base.clone()
        }
        .validate()
        .is_err()
    );
    assert!(
        DependenceCfg {
            bin_warm_span: Some(0.0),
            ..base.clone()
        }
        .validate()
        .is_err()
    );
    assert!(
        DependenceCfg {
            bin_warm_rows: Some(10),
            bin_warm_span: Some(10.0),
            ..base.clone()
        }
        .validate()
        .is_err()
    );
    assert!(
        DependenceCfg {
            bin_edges: Some(vec![vec![1.0, 0.5]]),
            ..base.clone()
        }
        .validate()
        .is_err()
    );
    assert!(
        DependenceCfg {
            bin_edges: Some(vec![vec![0.0]]),
            target_bin_edges: Some(vec![vec![0.0]]),
            bin_warm_rows: Some(10),
            ..base.clone()
        }
        .validate()
        .is_err()
    );
    assert!(
        DependenceCfg {
            measures: vec![DependenceMeasure::Kendall],
            window_rows: Some(20),
            bin_warm_rows: Some(10),
            ..base.clone()
        }
        .validate()
        .is_err()
    );

    // Rank cadence
    assert!(
        DependenceCfg {
            measures: vec![DependenceMeasure::Kendall],
            window_rows: Some(20),
            rank_every_rows: Some(5),
            ..base.clone()
        }
        .validate()
        .is_err()
    );
    assert!(
        DependenceCfg {
            measures: vec![DependenceMeasure::Spearman],
            window_rows: Some(20),
            rank_every_rows: Some(0),
            ..base.clone()
        }
        .validate()
        .is_err()
    );
    assert!(
        DependenceCfg {
            measures: vec![DependenceMeasure::Spearman],
            window_rows: Some(20),
            rank_every_clock: Some(0.0),
            ..base.clone()
        }
        .validate()
        .is_err()
    );
    assert!(
        DependenceCfg {
            measures: vec![DependenceMeasure::Spearman],
            window_rows: Some(20),
            rank_every_rows: Some(5),
            rank_every_clock: Some(5.0),
            ..base.clone()
        }
        .validate()
        .is_err()
    );

    // Cap checks
    assert!(
        DependenceCfg {
            max_state_bytes: Some(0),
            ..base.clone()
        }
        .validate()
        .is_err()
    );
    assert!(
        DependenceCfg {
            max_state_bytes: Some(crate::clock_span::STATE_BYTES_CEILING + 1),
            ..base.clone()
        }
        .validate()
        .is_err()
    );
    assert!(
        DependenceCfg {
            measures: vec![DependenceMeasure::Spearman],
            window_rows: Some(10_000),
            n_features: 10,
            n_targets: 1,
            max_state_bytes: Some(256 * 1024),
            ..base.clone()
        }
        .validate()
        .is_err()
    );
}

#[test]
fn mi_and_miller_madow_match_definition_and_warmup_replays_to_the_bit() {
    let mut seed = 101u64;
    let n = 400;
    let mut xs = Vec::with_capacity(n);
    let mut ys = Vec::with_capacity(n);
    for _ in 0..n {
        let x = lcg(&mut seed);
        let y = x * x + 0.15 * lcg(&mut seed);
        xs.push(x);
        ys.push(y);
    }
    let warm = 80;
    let mut x_vals: Vec<(f64, f64)> = xs[..warm].iter().map(|&v| (v, 1.0)).collect();
    let mut y_vals: Vec<(f64, f64)> = ys[..warm].iter().map(|&v| (v, 1.0)).collect();
    let xe = crate::edges_from(BinRule::Quantile, 8, &mut x_vals);
    let ye = crate::edges_from(BinRule::Quantile, 8, &mut y_vals);

    let mut m_warm = Dependence::new(DependenceCfg {
        measures: vec![DependenceMeasure::Mi, DependenceMeasure::MiMm],
        bins: 8,
        target_bins: 8,
        bin_warm_rows: Some(warm),
        ..Default::default()
    })
    .unwrap();
    let mut m_fixed = Dependence::new(DependenceCfg {
        measures: vec![DependenceMeasure::Mi, DependenceMeasure::MiMm],
        bin_edges: Some(vec![xe.clone()]),
        target_bin_edges: Some(vec![ye.clone()]),
        ..Default::default()
    })
    .unwrap();

    let ws = vec![1.0; n];
    for i in 0..n {
        let sw = m_warm.step(&[xs[i]], &[Some(ys[i])], 1.0, 1.0);
        let sf = m_fixed.step(&[xs[i]], &[Some(ys[i])], 1.0, 1.0);
        if i < warm {
            assert!(sw.pred[0].is_nan() && sw.pred[1].is_nan());
        } else {
            // Replay matches pre-known edges to the bit!
            assert_eq!(sw.pred[0].to_bits(), sf.pred[0].to_bits(), "row {i} mi");
            assert_eq!(sw.pred[1].to_bits(), sf.pred[1].to_bits(), "row {i} mm");
            let (ref_mi, ref_mm) = plain_mi_and_mm(&xs[..i], &ys[..i], &ws[..i], &xe, &ye);
            assert!(
                (sw.pred[0] - ref_mi).abs() < 1e-13,
                "row {i}: {} vs {ref_mi}",
                sw.pred[0]
            );
            assert!(
                (sw.pred[1] - ref_mm).abs() < 1e-13,
                "row {i}: {} vs {ref_mm}",
                sw.pred[1]
            );
            // Miller-Madow is subtracted, so it must be strictly below plug-in when B_xy > B_x + B_y - 1.
            assert!(sw.pred[1] <= sw.pred[0] + 1e-15);
        }
    }
}

#[test]
fn decayed_mi_matches_longhand_across_scale_folds() {
    let mut seed = 202u64;
    let xe = vec![-0.5, 0.0, 0.5];
    let ye = vec![-0.3, 0.3];
    let half_life = 3.0;
    let lam = Decay::Halflife(half_life).factor(1.0);
    let mut m = Dependence::new(DependenceCfg {
        measures: vec![DependenceMeasure::Mi],
        decay: Decay::Halflife(half_life),
        bin_edges: Some(vec![xe.clone()]),
        target_bin_edges: Some(vec![ye.clone()]),
        ..Default::default()
    })
    .unwrap();

    let (bx, by) = (xe.len() + 1, ye.len() + 1);
    let mut longhand = vec![0.0; bx * by];
    let mut max_gap = 0.0_f64;

    for i in 0..1_200 {
        let x = lcg(&mut seed);
        let y = 0.7 * x + 0.3 * lcg(&mut seed);
        let w = 0.2 + 1.8 * (0.5 * (lcg(&mut seed) + 1.0));
        let step = m.step(&[x], &[Some(y)], if i == 0 { 0.0 } else { 1.0 }, w);
        if i > 0 {
            // The definition over the decayed table, `H(X) + H(Y) − H(X, Y)`
            // (PLAN 584 M14-16), not the read's own `mi_from_slice`.
            let ref_mi = entropy_mi(&longhand, bx, by);
            assert_eq!(ref_mi.is_nan(), step.pred[0].is_nan(), "row {i}");
            if ref_mi.is_finite() {
                max_gap = max_gap.max((step.pred[0] - ref_mi).abs());
            }
            for v in &mut longhand {
                *v *= lam;
            }
        }
        let a = xe.partition_point(|e| *e <= x);
        let b = ye.partition_point(|e| *e <= y);
        longhand[a * by + b] += w;
    }
    assert!(max_gap < 1e-12, "max decayed MI gap {max_gap}");
}

#[test]
fn windowed_mi_recovers_from_1e100_weight_and_reads_mm_at_kish_size() {
    let xe = vec![-0.3, 0.3];
    let ye = vec![-0.3, 0.3];
    let mut m = Dependence::new(DependenceCfg {
        measures: vec![DependenceMeasure::Mi, DependenceMeasure::MiMm],
        bin_edges: Some(vec![xe.clone()]),
        target_bin_edges: Some(vec![ye.clone()]),
        window_rows: Some(10),
        ..Default::default()
    })
    .unwrap();
    let mut seed = 303u64;
    let mut xs = Vec::new();
    let mut ys = Vec::new();
    let mut ws = Vec::new();

    for i in 0usize..40 {
        let x = lcg(&mut seed);
        let y = x + 0.1 * lcg(&mut seed);
        let w = if i == 5 {
            1e100
        } else if i == 18 {
            0.5
        } else {
            1.0
        };
        let step = m.step(&[x], &[Some(y)], 1.0, w);
        if i > 0 {
            let start = i.saturating_sub(10);
            let (ref_mi, ref_mm) =
                plain_mi_and_mm(&xs[start..i], &ys[start..i], &ws[start..i], &xe, &ye);
            assert_eq!(step.pred[0].is_nan(), ref_mi.is_nan(), "row {i}");
            assert_eq!(step.pred[1].is_nan(), ref_mm.is_nan(), "row {i}");
            if ref_mi.is_nan() {
                xs.push(x);
                ys.push(y);
                ws.push(w);
                continue;
            }
            assert!(
                (step.pred[0] - ref_mi).abs() < 1e-12,
                "row {i}: mi {} vs {ref_mi}",
                step.pred[0]
            );
            assert!(
                (step.pred[1] - ref_mm).abs() < 1e-12 * (1.0 + ref_mm.abs()),
                "row {i}: mm {} vs {ref_mm}",
                step.pred[1]
            );
        }
        xs.push(x);
        ys.push(y);
        ws.push(w);
    }
    // After row 18 leaves at row 28, unit weights are back so mi_mm must be finite again!
    let final_step = m.predict(&[0.0], 1.0);
    assert!(final_step.pred[1].is_finite());
}

#[test]
fn incremental_kendall_spearman_and_xi_match_brute_force_with_ties_and_missing_targets() {
    let mut seed = 404u64;
    let k = 3;
    let nt = 2;
    let w_rows = 25;
    let mut m = Dependence::new(DependenceCfg {
        n_features: k,
        n_targets: nt,
        measures: vec![
            DependenceMeasure::Kendall,
            DependenceMeasure::Spearman,
            DependenceMeasure::Xi,
        ],
        window_rows: Some(w_rows),
        ..Default::default()
    })
    .unwrap();

    let mut hist_x: Vec<Vec<f64>> = Vec::new();
    let mut hist_y: Vec<Vec<Option<f64>>> = Vec::new();

    for i in 0usize..120 {
        // Feature 0: continuous; feature 1: quantized (ties); feature 2: parabola of y0.
        let x0 = lcg(&mut seed);
        let x1 = (lcg(&mut seed) * 3.0).round();
        let x2 = lcg(&mut seed);
        let y0 = if i % 11 == 0 {
            None
        } else {
            Some((x2 * x2 + 0.1 * x0 + 0.05 * lcg(&mut seed)).clamp(-2.0, 2.0))
        };
        let y1 = if i % 13 == 0 {
            None
        } else {
            Some(((x1 + lcg(&mut seed)).round()).clamp(-3.0, 3.0))
        };
        let x = vec![x0, x1, x2];
        let y = vec![y0, y1];
        let step = m.step(&x, &y, 1.0, 1.0);

        let start = i.saturating_sub(w_rows);
        for t in 0..nt {
            for j in 0..k {
                let mut sx = Vec::new();
                let mut sy = Vec::new();
                for (hx, hy) in hist_x[start..i].iter().zip(&hist_y[start..i]) {
                    if let Some(yv) = hy[t] {
                        sx.push(hx[j]);
                        sy.push(yv);
                    }
                }
                let base_t = t * 3 * k;
                let got_kd = step.pred[base_t + j];
                let got_sp = step.pred[base_t + k + j];
                let got_xi = step.pred[base_t + 2 * k + j];
                let ref_kd = brute_kendall(&sx, &sy);
                let ref_xi = brute_xi(&sx, &sy);
                if ref_kd.is_nan() {
                    assert!(got_kd.is_nan(), "row {i} ({j},{t}) kd");
                } else {
                    assert!(
                        (got_kd - ref_kd).abs() < 1e-14,
                        "row {i} ({j},{t}): {got_kd} vs {ref_kd}"
                    );
                }
                if ref_xi.is_nan() {
                    assert!(got_xi.is_nan(), "row {i} ({j},{t}) xi");
                } else {
                    assert!(
                        (got_xi - ref_xi).abs() < 1e-14,
                        "row {i} ({j},{t}): {got_xi} vs {ref_xi}"
                    );
                }
                // Spearman by its definition: Pearson's correlation of the
                // midranks, written out (PLAN 584 M14-16), not the read's
                // sort-and-sum.
                let ref_sp = midrank_pearson(&sx, &sy);
                if ref_sp.is_nan() {
                    assert!(got_sp.is_nan(), "row {i} ({j},{t}) sp {got_sp}");
                } else {
                    assert!(
                        (got_sp - ref_sp).abs() < 1e-12,
                        "row {i} ({j},{t}): {got_sp} vs {ref_sp}"
                    );
                }
            }
        }
        hist_x.push(x);
        hist_y.push(y);
    }

    // Nonlinear parabola x2 -> y0 should have small |spearman| and clearly positive xi!
    let pairs = m.read_pairs_now();
    let p_20 = pairs[2]; // t=0, j=2
    assert!(
        p_20.xi > 0.35,
        "parabola should yield strong Chatterjee xi, got {}",
        p_20.xi
    );
    assert!(
        p_20.spearman.abs() < 0.35,
        "parabola should have low Spearman, got {}",
        p_20.spearman
    );
}

#[test]
fn rank_every_rows_and_rank_every_clock_match_on_row_clock_and_read_pairs_now_is_fresh() {
    let mut m_rows = Dependence::new(DependenceCfg {
        measures: vec![DependenceMeasure::Spearman, DependenceMeasure::Xi],
        window_rows: Some(30),
        rank_every_rows: Some(7),
        ..Default::default()
    })
    .unwrap();
    let mut m_clock = Dependence::new(DependenceCfg {
        measures: vec![DependenceMeasure::Spearman, DependenceMeasure::Xi],
        window_rows: Some(30),
        rank_every_clock: Some(7.0),
        ..Default::default()
    })
    .unwrap();
    let mut m_every1 = Dependence::new(DependenceCfg {
        measures: vec![DependenceMeasure::Spearman, DependenceMeasure::Xi],
        window_rows: Some(30),
        rank_every_rows: Some(1),
        ..Default::default()
    })
    .unwrap();

    let mut seed = 505u64;
    for i in 0..50 {
        let x = lcg(&mut seed);
        let y = 2.0 * x + 0.1 * lcg(&mut seed);
        m_clock.stamp_next_on_rows(Stamp::Raw(i as f64, 0.0));
        let d = if i == 0 { 0.0 } else { 1.0 };
        let sr = m_rows.step(&[x], &[Some(y)], d, 1.0);
        let sc = m_clock.step(&[x], &[Some(y)], d, 1.0);
        let _s1 = m_every1.step(&[x], &[Some(y)], d, 1.0);
        assert_eq!(
            sr.pred[0].to_bits(),
            sc.pred[0].to_bits(),
            "row {i} spearman"
        );
        assert_eq!(sr.pred[1].to_bits(), sc.pred[1].to_bits(), "row {i} xi");
    }
    // After 50 rows (50 % 7 == 1, not a refresh row), `read_pairs_now` on m_rows
    // must match `m_every1.predict` to the bit!
    let now_pair = m_rows.read_pairs_now()[0];
    let exact = m_every1.predict(&[0.0], 1.0);
    assert_eq!(now_pair.spearman.to_bits(), exact.pred[0].to_bits());
    assert_eq!(now_pair.xi.to_bits(), exact.pred[1].to_bits());
}

#[test]
fn clock_window_closed_edges_predict_at_and_bin_warm_span() {
    let sec = ns_of_seconds(1.0).unwrap();
    let cfg_of = |closed| DependenceCfg {
        measures: vec![
            DependenceMeasure::Mi,
            DependenceMeasure::Kendall,
            DependenceMeasure::Spearman,
            DependenceMeasure::Xi,
        ],
        bins: 4,
        target_bins: 4,
        bin_warm_span: Some(4.0),
        window_clock: Some(5.0),
        closed,
        ..Default::default()
    };
    let mut m_right = Dependence::new(cfg_of(WindowClosed::Right)).unwrap();
    let mut m_both = Dependence::new(cfg_of(WindowClosed::Both)).unwrap();

    // Feed 6 rows at t = 0, 1, 2, 3, 4, 5 seconds.
    let xs = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
    let ys = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
    for i in 0..6 {
        let st = Stamp::Ns(i as i128 * sec);
        let d = if i == 0 { 0.0 } else { 1.0 };
        m_right.stamp_next(st);
        m_both.stamp_next(st);
        let sr = m_right.step(&[xs[i]], &[Some(ys[i])], d, 1.0);
        let sb = m_both.step(&[xs[i]], &[Some(ys[i])], d, 1.0);
        // At t = 5s (i = 5), row at t = 0s is exactly 5s old:
        // Right drops it (4 rows in window), Both keeps it (5 rows in window)!
        if i == 5 {
            assert_eq!(sr.n_eff, 4.0);
            assert_eq!(sb.n_eff, 5.0);
            // Warm-up closed at t = 4s (i = 4), so MI is active by t = 5s!
            assert!(sr.pred[0].is_finite() && sb.pred[0].is_finite());
        }
    }
    // `predict_at` at t = 100s (far past window_clock = 5s) must see an empty window!
    let far = m_right.predict_at(&[0.0], 95.0, Stamp::Ns(100 * sec));
    assert_eq!(far.n_eff, 0.0);
    assert!(far.pred.iter().all(|v| v.is_nan()));
    // And `predict_at` must not have mutated state!
    assert_eq!(m_right.n_eff(), 5.0);
}

#[test]
fn held_cap_warns_once_at_half_and_refuses_atomically() {
    let sec = ns_of_seconds(1.0).unwrap();
    let cap = 4_096u64;
    let mut m = Dependence::new(DependenceCfg {
        measures: vec![DependenceMeasure::Kendall],
        window_clock: Some(100.0),
        max_state_bytes: Some(cap),
        ..Default::default()
    })
    .unwrap();

    let mut warnings = Vec::new();
    let mut hit_cap_at = None;
    let mut state_before_refusal = None;
    for i in 0..500 {
        let snap = m.state();
        m.stamp_next(Stamp::Ns(i as i128 * sec / 100));
        let _ = m.step(&[i as f64], &[Some(i as f64)], 0.01, 1.0);
        if let Some(w) = m.take_state_warning() {
            warnings.push(w);
        }
        if m.state_over_cap().is_some() {
            hit_cap_at = Some(i);
            state_before_refusal = Some(snap);
            break;
        }
    }
    assert_eq!(warnings.len(), 1, "expected exactly one half-cap warning");
    assert!(warnings[0].0 * 2 > cap && warnings[0].1 == cap);
    let hit = hit_cap_at.expect("expected cap to trigger");
    assert!(hit > 0);
    assert!(m.state_bytes() <= cap);

    // Atomicity: every state field EXCEPT `cap_over` must match `state_before_refusal`!
    let before = Dependence::restore(&state_before_refusal.unwrap()).unwrap();
    assert_eq!(m.rows_learned, before.rows_learned);
    assert_eq!(m.w_sum.to_bits(), before.w_sum.to_bits());
    assert_eq!(m.val_ring, before.val_ring);
    assert_eq!(m.kendall, before.kendall);
    assert_eq!(m.place, before.place);

    // Subsequent rows must also learn nothing.
    let over = m.state_over_cap();
    m.stamp_next(Stamp::Ns(999 * sec));
    let _ = m.step(&[1.0], &[Some(1.0)], 1.0, 1.0);
    assert_eq!(m.rows_learned, before.rows_learned);
    assert_eq!(m.state_over_cap(), over);
}

#[test]
fn state_roundtrip_at_every_stage_and_wrong_shape_is_refused() {
    let mut seed = 606u64;
    let mut m = Dependence::new(DependenceCfg {
        n_features: 2,
        n_targets: 2,
        measures: vec![
            DependenceMeasure::Mi,
            DependenceMeasure::MiMm,
            DependenceMeasure::Spearman,
            DependenceMeasure::Kendall,
            DependenceMeasure::Xi,
        ],
        bins: 6,
        target_bins: 6,
        bin_warm_rows: Some(15),
        window_rows: Some(20),
        ..Default::default()
    })
    .unwrap();

    // Test save/restore at empty (0), mid-warmup (8), post-warmup partial (17), full (30).
    for i in 0..35 {
        if matches!(i, 0 | 8 | 17 | 30) {
            let st = m.state();
            let bytes = rmp_serde::to_vec_named(&st).unwrap();
            let back_st: State = rmp_serde::from_slice(&bytes).unwrap();
            let back = Dependence::restore(&back_st).unwrap();
            assert_eq!(back, m);
            let x = [lcg(&mut seed), lcg(&mut seed)];
            let a = back.predict(&x, 1.0);
            let b = m.predict(&x, 1.0);
            assert!(a.n_eff.same_bits(&b.n_eff));
            assert!(a.pred.same_bits(&b.pred));
        }
        let x = [lcg(&mut seed), lcg(&mut seed)];
        let y = [Some(lcg(&mut seed)), Some(lcg(&mut seed))];
        m.step(&x, &y, 1.0, 1.0);
    }

    // STATE-3 corruption sweeps
    let corrupt_and_check = |mutate: &dyn Fn(&mut Dependence)| {
        let mut bad = m.clone();
        mutate(&mut bad);
        assert!(
            Dependence::restore(&bad.state()).is_err(),
            "corrupt state should have been refused"
        );
    };
    corrupt_and_check(&|d| d.w_sum = -1.0);
    corrupt_and_check(&|d| d.w_sum = f64::NAN);
    corrupt_and_check(&|d| {
        d.target_w.pop();
    });
    corrupt_and_check(&|d| d.target_rows.push(0));
    corrupt_and_check(&|d| d.mi_tables.as_mut().unwrap().scale = 2.0);
    corrupt_and_check(&|d| {
        d.mi_tables.as_mut().unwrap().weights.pop();
    });
    corrupt_and_check(&|d| d.mi_tables.as_mut().unwrap().weights[0] = -1.0);
    corrupt_and_check(&|d| {
        let mt = d.mi_tables.as_mut().unwrap();
        mt.counts[0] = 0;
        mt.weights[0] = 1.0;
    });
    corrupt_and_check(&|d| d.mi_tables.as_mut().unwrap().x_edges[0] = vec![2.0, 1.0]);
    corrupt_and_check(&|d| d.val_ring.as_mut().unwrap().ws.push_back(1.0));
    corrupt_and_check(&|d| d.val_ring.as_mut().unwrap().ws[0] = 0.0);
    corrupt_and_check(&|d| {
        d.kendall.as_mut().unwrap().n1[0] = d.kendall.as_ref().unwrap().n0[0] + 1
    });
    corrupt_and_check(&|d| {
        d.kendall.as_mut().unwrap().s[0] = d.kendall.as_ref().unwrap().n0[0] + 1
    });
    corrupt_and_check(&|d| {
        d.held_spearman.0.pop();
    });
    corrupt_and_check(&|d| d.held_xi.0.push(0.0));
    corrupt_and_check(&|d| d.cfg.max_state_bytes = Some(100));

    // Wrong model variant
    let other = crate::Audit::new(crate::AuditCfg {
        n_columns: 1,
        distinct_cap: 10,
        pairs: false,
        gap_cap: Some(100.0),
        has_clock: false,
        distinct: None,
    })
    .unwrap()
    .state();
    assert!(matches!(
        Dependence::restore(&other),
        Err(StateError::WrongModel {
            expected: "dependence",
            found: "audit"
        })
    ));
}

#[test]
fn reference_state_sizes_fit_under_256kb_default_cap() {
    let mi_decay = Dependence::new(DependenceCfg {
        n_features: 10,
        n_targets: 1,
        measures: vec![DependenceMeasure::Mi],
        decay: Decay::Halflife(50.0),
        bins: 16,
        target_bins: 16,
        bin_edges: Some(vec![(1..16).map(|i| i as f64).collect(); 10]),
        target_bin_edges: Some(vec![(1..16).map(|i| i as f64).collect()]),
        ..Default::default()
    })
    .unwrap();
    let mi_win = Dependence::new(DependenceCfg {
        n_features: 10,
        n_targets: 1,
        measures: vec![DependenceMeasure::Mi, DependenceMeasure::MiMm],
        bins: 16,
        target_bins: 16,
        bin_edges: Some(vec![(1..16).map(|i| i as f64).collect(); 10]),
        target_bin_edges: Some(vec![(1..16).map(|i| i as f64).collect()]),
        window_rows: Some(1_000),
        ..Default::default()
    })
    .unwrap();
    let ranks = Dependence::new(DependenceCfg {
        n_features: 10,
        n_targets: 1,
        measures: vec![
            DependenceMeasure::Spearman,
            DependenceMeasure::Kendall,
            DependenceMeasure::Xi,
        ],
        window_rows: Some(1_000),
        ..Default::default()
    })
    .unwrap();
    let combined = Dependence::new(DependenceCfg {
        n_features: 10,
        n_targets: 1,
        measures: vec![
            DependenceMeasure::Mi,
            DependenceMeasure::MiMm,
            DependenceMeasure::Spearman,
            DependenceMeasure::Kendall,
            DependenceMeasure::Xi,
        ],
        bins: 16,
        target_bins: 16,
        bin_warm_rows: Some(1_000),
        window_rows: Some(1_000),
        ..Default::default()
    })
    .unwrap();

    for (name, cfg) in [
        ("mi_decay", mi_decay.cfg()),
        ("mi_win", mi_win.cfg()),
        ("ranks", ranks.cfg()),
        ("combined", combined.cfg()),
    ] {
        let fb = cfg.fixed_bytes();
        assert!(fb < DEFAULT_STATE_BYTES, "{name}: {fb} bytes >= 256 KB");
    }
    assert!(mi_decay.cfg().fixed_bytes() < 25_000);
    assert!(mi_win.cfg().fixed_bytes() < 65_000);
    assert!(ranks.cfg().fixed_bytes() < 100_000);
    assert!(combined.cfg().fixed_bytes() < 135_000);
}

#[test]
fn default_bin_warm_rows_scales_with_bins_and_respects_state_cap() {
    // 1D edge precision ceil(125 * max(Bx, By)^2 / 32) vs 2D cell count 5 * Bx * By.
    assert_eq!(default_bin_warm_rows(4, 4), 80);
    assert_eq!(default_bin_warm_rows(8, 8), 320);
    assert_eq!(default_bin_warm_rows(32, 4), 4_000);
    assert_eq!(default_bin_warm_rows(16, 16), 1_280);
    assert_eq!(default_bin_warm_rows(4, 16), 1_000);
    assert_eq!(default_bin_warm_rows(32, 32), 5_120);

    let cfg_default = DependenceCfg {
        n_features: 1,
        n_targets: 1,
        bins: 16,
        target_bins: 16,
        ..Default::default()
    };
    assert_eq!(cfg_default.resolved_bin_warm_rows(), Some(1_280));

    let cfg_small = DependenceCfg {
        n_features: 1,
        n_targets: 1,
        bins: 4,
        target_bins: 4,
        ..Default::default()
    };
    assert_eq!(cfg_small.resolved_bin_warm_rows(), Some(80));

    // Explicit override stays untouched.
    let cfg_explicit = DependenceCfg {
        bins: 4,
        target_bins: 4,
        bin_warm_rows: Some(77),
        ..Default::default()
    };
    assert_eq!(cfg_explicit.resolved_bin_warm_rows(), Some(77));

    // Clamping by max_state_bytes prevents spurious warmup-hold refusal.
    let cfg_capped = DependenceCfg {
        n_features: 10,
        n_targets: 2,
        bins: 32,
        target_bins: 32,
        max_state_bytes: Some(256 * 1024),
        ..Default::default()
    };
    let w = cfg_capped.resolved_bin_warm_rows().unwrap();
    assert!(
        (2..5_120).contains(&w),
        "expected clamped warm rows, got {w}"
    );
    assert!(cfg_capped.validate().is_ok());
}

/// xi with every tie in `x` broken in the order given: Chatterjee's eq. 1.2
/// on a sequence already in `x`'s order, `r` and `l` its counts.
fn xi_of_order(ys: &[f64]) -> f64 {
    let n = ys.len();
    let r: Vec<f64> = ys
        .iter()
        .map(|y| ys.iter().filter(|v| *v <= y).count() as f64)
        .collect();
    let l: Vec<f64> = ys
        .iter()
        .map(|y| ys.iter().filter(|v| *v >= y).count() as f64)
        .collect();
    let num: f64 = r.windows(2).map(|w| (w[1] - w[0]).abs()).sum();
    let den: f64 = 2.0 * l.iter().map(|l| l * (n as f64 - l)).sum::<f64>();
    1.0 - n as f64 * num / den
}

/// PLAN 584 M14-1. Ties in `x` take xi's expectation over uniformly random
/// tie breaks, exactly: against the mean over every order of the tied rows,
/// enumerated, on a small sample with ties in both columns; 0 exactly for a
/// constant `x` with distinct `y`; and a random walk against five levels of
/// an independent `x` reads near 0 (arrival order read 0.77).
#[test]
fn xi_averages_over_ties_in_x() {
    use super::ranks::{RankScratch, spearman_and_xi_from_sample};
    let xs = [1.0, 2.0, 1.0, 3.0, 2.0, 1.0, 3.0];
    let ys = [0.5, 0.1, 0.9, 0.3, 0.9, 0.2, 0.7];
    // Every order within the groups of x = 1 (3 rows), 2 and 3 (2 each).
    let groups: Vec<Vec<usize>> = [1.0, 2.0, 3.0]
        .iter()
        .map(|v| (0..7).filter(|&i| xs[i] == *v).collect())
        .collect();
    fn perms(v: &[usize]) -> Vec<Vec<usize>> {
        if v.len() <= 1 {
            return vec![v.to_vec()];
        }
        let mut out = Vec::new();
        for i in 0..v.len() {
            let mut rest = v.to_vec();
            let head = rest.remove(i);
            for mut p in perms(&rest) {
                p.insert(0, head);
                out.push(p);
            }
        }
        out
    }
    let (mut sum, mut count) = (0.0, 0.0);
    for a in perms(&groups[0]) {
        for b in perms(&groups[1]) {
            for c in perms(&groups[2]) {
                let order: Vec<f64> = a.iter().chain(&b).chain(&c).map(|&i| ys[i]).collect();
                sum += xi_of_order(&order);
                count += 1.0;
            }
        }
    }
    let mut rs = RankScratch::default();
    rs.xs.extend_from_slice(&xs);
    rs.ys.extend_from_slice(&ys);
    let (_, xi) = spearman_and_xi_from_sample(false, true, &mut rs);
    assert!((xi - sum / count).abs() < 1e-12, "{xi} vs {}", sum / count);

    // A constant x: exactly 0.
    let mut rs = RankScratch::default();
    let mut s = 3u64;
    let mut walk = 0.0;
    for _ in 0..500 {
        walk += lcg(&mut s) - 0.5;
        rs.xs.push(4.0);
        rs.ys.push(walk);
    }
    assert_eq!(spearman_and_xi_from_sample(false, true, &mut rs).1, 0.0);
    // Five levels against a random walk: near 0.
    for (i, x) in rs.xs.iter_mut().enumerate() {
        *x = ((i * 7919) % 5) as f64;
    }
    let (_, xi) = spearman_and_xi_from_sample(false, true, &mut rs);
    assert!(xi.abs() < 0.1, "{xi}");
}

/// PLAN 584 M14-4. A throttled rank rests on a sample its gate bears out:
/// with `rank_every_rows = 100` and `min_weight = 30`, no row past the
/// gate reports the two-row Spearman (`±1`) of the first refresh; the held
/// value is read again once the rows double and once the gate is met, so a
/// row past the gate reads a value of at least half the rows in hand.
#[test]
fn a_throttled_rank_is_read_again_as_its_sample_grows() {
    let mut m = Dependence::new(DependenceCfg {
        n_features: 1,
        n_targets: 1,
        measures: vec![DependenceMeasure::Spearman],
        window_rows: Some(500),
        rank_every_rows: Some(100),
        min_weight: 30.0,
        ..Default::default()
    })
    .unwrap();
    let mut s = 17u64;
    for i in 0..150 {
        let x = lcg(&mut s);
        let y = 0.3 * x + lcg(&mut s);
        let st = m.step(&[x], &[Some(y)], 1.0, 1.0);
        if i >= 31 {
            assert!(st.pred[0].abs() < 0.9, "row {i}: {}", st.pred[0]);
            assert!(
                2 * m.ranked_rows as usize >= i.min(500),
                "row {i}: {}",
                m.ranked_rows
            );
        }
    }
}

/// PLAN 584 M14-12. The bytes a model counts for its own struct are a
/// constant of the source, not the running build's `size_of`: a derived
/// warm-up clamped to the cap, and a state's check against it, then do not
/// move when a later build adds a field. The constant holds the struct.
#[test]
fn the_struct_is_counted_by_a_constant_that_holds_it() {
    assert!(std::mem::size_of::<Dependence>() as u64 <= STRUCT_BYTES);
}

/// PLAN 584 M14-8. Miller-Madow under a decay reads Kish's size of the
/// decayed weights: on independent columns at a half-life of 200 and 8 x 8
/// bins the plug-in reads well above 0 and the corrected value near it,
/// against the definition written out over the decayed table.
#[test]
fn miller_madow_under_a_decay_reads_kish_size() {
    let xe: Vec<f64> = (1..8).map(|i| -1.0 + 0.25 * i as f64).collect();
    let mut m = Dependence::new(DependenceCfg {
        measures: vec![DependenceMeasure::Mi, DependenceMeasure::MiMm],
        bin_edges: Some(vec![xe.clone()]),
        target_bin_edges: Some(vec![xe.clone()]),
        decay: Decay::Halflife(200.0),
        ..Default::default()
    })
    .unwrap();
    let lam = 0.5f64.powf(1.0 / 200.0);
    let mut s = 21u64;
    let (mut xs, mut ys, mut ws) = (Vec::new(), Vec::new(), Vec::new());
    let mut last = Step::default();
    for _ in 0..3000 {
        let (x, y) = (lcg(&mut s), lcg(&mut s));
        last = m.step(&[x], &[Some(y)], 1.0, 1.0);
        for w in &mut ws {
            *w *= lam;
        }
        xs.push(x);
        ys.push(y);
        ws.push(1.0);
    }
    // The row read last is before the last row's update: the table of every
    // row but the last, decayed to it.
    let n = ws.len() - 1;
    let wts: Vec<f64> = ws[..n].iter().map(|w| w / lam).collect();
    let (mi, mm) = plain_mi_and_mm(&xs[..n], &ys[..n], &wts, &xe, &xe);
    assert!((last.pred[0] - mi).abs() < 1e-9, "{} {mi}", last.pred[0]);
    assert!((last.pred[1] - mm).abs() < 1e-9, "{} {mm}", last.pred[1]);
    assert!(mi > 0.05 && mm.abs() < 0.03, "plug-in {mi}, corrected {mm}");
}

/// PLAN 584 M14-7. The default bins fit the sample: five rows a joint cell,
/// the largest `B <= 16` with `5 B² <= N_e`, both sides of the edges.
#[test]
fn the_default_bins_fit_the_sample() {
    assert_eq!(default_bins(None), DEFAULT_BINS);
    assert_eq!(default_bins(Some(f64::INFINITY)), DEFAULT_BINS);
    assert_eq!(default_bins(Some(300.0)), 7);
    assert_eq!(default_bins(Some(245.0)), 7);
    assert_eq!(default_bins(Some(244.9)), 6);
    assert_eq!(default_bins(Some(1280.0)), 16);
    assert_eq!(default_bins(Some(1279.0)), 15);
    assert_eq!(default_bins(Some(3.0)), 2);
    let lam = 0.5f64.powf(1.0 / 50.0);
    assert_eq!(default_bins(Some((1.0 + lam) / (1.0 - lam))), 5);
}

/// Midranks of `v`, ties at their mean rank, by counting: `1 + #below +
/// (#equal - 1)/2`.
fn midranks(v: &[f64]) -> Vec<f64> {
    v.iter()
        .map(|a| {
            let below = v.iter().filter(|b| *b < a).count() as f64;
            let equal = v.iter().filter(|b| *b == a).count() as f64;
            1.0 + below + (equal - 1.0) / 2.0
        })
        .collect()
}

/// Spearman's rho as Pearson's correlation of the midranks; NaN where
/// either has no spread.
fn midrank_pearson(x: &[f64], y: &[f64]) -> f64 {
    if x.len() < 2 {
        return f64::NAN;
    }
    let (rx, ry) = (midranks(x), midranks(y));
    let n = rx.len() as f64;
    let (mx, my) = (rx.iter().sum::<f64>() / n, ry.iter().sum::<f64>() / n);
    let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
    for (a, b) in rx.iter().zip(&ry) {
        sxy += (a - mx) * (b - my);
        sxx += (a - mx) * (a - mx);
        syy += (b - my) * (b - my);
    }
    if sxx <= 0.0 || syy <= 0.0 {
        return f64::NAN;
    }
    sxy / (sxx * syy).sqrt()
}

/// MI of a weighted `bx x by` table by its entropies, `H(X) + H(Y) −
/// H(X, Y)`, each `−Σ p ln p`.
fn entropy_mi(cells: &[f64], bx: usize, by: usize) -> f64 {
    let n: f64 = cells.iter().sum();
    let h = |v: &mut dyn Iterator<Item = f64>| -> f64 {
        v.filter(|w| *w > 0.0)
            .map(|w| -(w / n) * (w / n).ln())
            .sum()
    };
    let hx = h(&mut (0..bx).map(|a| cells[a * by..(a + 1) * by].iter().sum::<f64>()));
    let hy = h(&mut (0..by).map(|b| (0..bx).map(|a| cells[a * by + b]).sum::<f64>()));
    let hxy = h(&mut cells.iter().copied());
    let occupied = |v: Vec<f64>| v.iter().filter(|w| **w > 0.0).count();
    if occupied(
        (0..bx)
            .map(|a| cells[a * by..(a + 1) * by].iter().sum())
            .collect(),
    ) < 2
        || occupied(
            (0..by)
                .map(|b| (0..bx).map(|a| cells[a * by + b]).sum())
                .collect(),
        ) < 2
    {
        return f64::NAN;
    }
    (hx + hy - hxy).max(0.0)
}

/// PLAN 584 M14-9: under a window whose values the model holds (a rank
/// measure beside MI), the bin edges are learned again from the window when
/// a margin has drifted from them by half a bin's share at an edge, so a
/// drifting column keeps near equal-mass bins of the sample read. A feature
/// whose level drifts by 40 of its spreads over the stream, its target a
/// noisy copy: every row's MI is the plug-in MI of the window's rows at the
/// edges the model holds, written out; those edges leave every margin's
/// share below each edge within half a bin of the share it was learned at;
/// the MI is near the one at the window's own edges (learned every row),
/// and stays well above 0, where edges learned once from the first rows
/// left the window's mass in one bin and MI read null or 0. The edges are
/// learned on a minority of rows.
#[test]
fn a_drifting_column_keeps_its_bins_where_the_window_holds_its_values() {
    let w_rows = 60;
    let mut m = Dependence::new(DependenceCfg {
        n_features: 1,
        n_targets: 1,
        measures: vec![DependenceMeasure::Mi, DependenceMeasure::Spearman],
        window_rows: Some(w_rows),
        bins: 4,
        target_bins: 4,
        ..Default::default()
    })
    .unwrap();
    let mut seed = 77u64;
    let (mut xs, mut ys) = (Vec::new(), Vec::new());
    let (mut checked, mut learned, mut worst) = (0, 0, 0.0f64);
    let mut last_edges: Option<(Vec<f64>, Vec<f64>)> = None;
    for i in 0..600usize {
        let x = 0.1 * i as f64 + 0.5 * lcg(&mut seed);
        let y = x + 0.3 * lcg(&mut seed);
        let held = m
            .mi_tables
            .as_ref()
            .map(|t| (t.x_edges[0].clone(), t.y_edges[0].clone()));
        let out = m.step(&[x], &[Some(y)], 1.0, 1.0);
        let mi = out.pred[0];
        if i > 200 {
            let (xe, ye) = held.clone().unwrap();
            let (wx, wy) = (&xs[i - w_rows..i], &ys[i - w_rows..i]);
            let ws = vec![1.0; w_rows];
            let (want, _) = plain_mi_and_mm(wx, wy, &ws, &xe, &ye);
            assert!((mi - want).abs() < 1e-12, "row {i}: {mi} vs {want}");
            // Within half a bin of equal mass at every held edge (the rule
            // learns again past it; 4 bins, so 1/8 of the weight).
            for (v, e) in [(wx, &xe), (wy, &ye)] {
                for (q, edge) in e.iter().enumerate() {
                    let below = v.iter().filter(|a| **a < *edge).count() as f64 / w_rows as f64;
                    assert!(
                        (below - (q + 1) as f64 / 4.0).abs() <= 0.125 + 1e-12,
                        "row {i}: {below} below edge {q}"
                    );
                }
            }
            let edges = |v: &[f64], b| {
                let mut vals: Vec<(f64, f64)> = v.iter().map(|&a| (a, 1.0)).collect();
                crate::edges_from(m.cfg().bin_rule, b, &mut vals)
            };
            let (exact, _) = plain_mi_and_mm(wx, wy, &ws, &edges(wx, 4), &edges(wy, 4));
            worst = worst.max((mi - exact).abs());
            assert!(mi > 0.3, "row {i}: {mi}");
            checked += 1;
            learned += usize::from(last_edges.as_ref() != Some(&(xe, ye)));
        }
        last_edges = held;
        xs.push(x);
        ys.push(y);
    }
    assert!(checked > 300);
    // Measured: the edges moved on 129 of the 399 rows checked, and the MI
    // read within 0.19 nats of the MI at the window's own edges (it reads
    // 1.0 to 1.3 nats).
    // Measured: the edges moved on 50 of the 399 rows checked, and the MI
    // read within 0.55 nats of the one at the window's own edges: a trend
    // whose window holds 6 units of a column of spread 0.3, its target a
    // near copy, so every misaligned edge moves the four-bin MI (1.0 to 1.3
    // nats); learned on every row it moves no more than another sample
    // would on a stationary stream (`relearn_against_every_row`).
    assert!(learned < checked / 4, "{learned} of {checked}");
    assert!(worst < 0.6, "{worst}");
}

/// PLAN 584 M14-3: each margin is frozen on its own warm-up, by its own
/// values' count, not the rows'. A second target null past twice the warm-up's
/// rows waits, its pairs null, while the first target's pairs read from the
/// warm-up on; once its own values meet the count, its edges are learned
/// from them and its pairs read MI over every row held since the start,
/// the plug-in MI at those edges, written out. Before, it ended the
/// warm-up with no edge, and its MI was 0 for the rest of the stream.
#[test]
fn a_late_target_is_frozen_on_its_own_values() {
    let mut m = Dependence::new(DependenceCfg {
        n_features: 1,
        n_targets: 2,
        measures: vec![DependenceMeasure::Mi],
        bins: 4,
        target_bins: 4,
        ..Default::default()
    })
    .unwrap();
    let need = m.cfg().resolved_bin_warm_rows().unwrap();
    let late = 2 * need + 10;
    let mut seed = 5u64;
    let (mut xs, mut y0s, mut y1s) = (Vec::new(), Vec::new(), Vec::new());
    let rule = m.cfg().bin_rule;
    let edges = |v: &[f64]| {
        let mut vals: Vec<(f64, f64)> = v
            .iter()
            .filter(|a| a.is_finite())
            .map(|&a| (a, 1.0))
            .collect();
        crate::edges_from(rule, 4, &mut vals)
    };
    for i in 0..late + 3 * need {
        let x = lcg(&mut seed);
        let y0 = x + 0.5 * lcg(&mut seed);
        let y1 = (i >= late).then(|| -x + 0.5 * lcg(&mut seed));
        let out = m.step(&[x], &[Some(y0), y1], 1.0, 1.0);
        // Slots target-outer: (target 0, MI), (target 1, MI).
        let (mi0, mi1) = (out.pred[0], out.pred[1]);
        if i > need {
            assert!(
                mi0.is_finite(),
                "row {i}: the first target reads from its warm-up"
            );
        }
        let held1 = y1s.iter().filter(|v: &&f64| v.is_finite()).count();
        if held1 < need {
            assert!(mi1.is_nan(), "row {i}: the late target is pending: {mi1}");
        } else {
            // Edges: the feature's from the warm-up's rows, the late
            // target's from its first `need` values; MI over every row.
            let xe = edges(&xs[..need]);
            let ye = edges(&y1s[..late + need]);
            let ws = vec![1.0; xs.len()];
            let (want, _) = plain_mi_and_mm(&xs, &y1s, &ws, &xe, &ye);
            assert!((mi1 - want).abs() < 1e-12, "row {i}: {mi1} vs {want}");
            assert!(mi1 > 0.1, "row {i}: {mi1}");
        }
        xs.push(x);
        y0s.push(y0);
        y1s.push(y1.unwrap_or(f64::NAN));
    }
}

/// PLAN 584: the edges learned again where a margin has drifted by half a
/// bin's share at an edge, held to a twin that learns them on every row.
/// A stationary pair at correlation 0.6 (MI 0.22 nats), a window of 200
/// rows, MI and Spearman: measured over 19,000 rows the MI moved by 0.025
/// nats on average and 0.13 at worst, a third of the plug-in MI's own
/// sampling error there on average (about 0.08 at 200 rows), and the edges
/// moved on 3.4% of rows; the same pair drifting by 0.02 a row, 0.025 and
/// 0.16, on 12% of rows. Learning on every row cost 13.4k ns a row against
/// 5.4k without.
#[test]
#[ignore = "extended: 40,000 rows of two windowed models"]
fn relearn_against_every_row() {
    for (drift, most_moved) in [(0.0, 0.06), (0.02, 0.2)] {
        let mk = || {
            Dependence::new(DependenceCfg {
                n_features: 1,
                n_targets: 1,
                measures: vec![DependenceMeasure::Mi, DependenceMeasure::Spearman],
                window_rows: Some(200),
                ..Default::default()
            })
            .unwrap()
        };
        let (mut m, mut exact) = (mk(), mk());
        let mut seed = 5u64;
        let (mut n, mut sum, mut worst, mut moved) = (0, 0.0, 0.0f64, 0);
        let mut last = None;
        for i in 0..20_000usize {
            let z1 = (lcg(&mut seed) + lcg(&mut seed) + lcg(&mut seed) - 1.5) * 2.0;
            let z2 = (lcg(&mut seed) + lcg(&mut seed) + lcg(&mut seed) - 1.5) * 2.0;
            let x = drift * i as f64 + z1;
            let y = drift * i as f64 + 0.6 * z1 + 0.8 * z2;
            let a = m.step(&[x], &[Some(y)], 1.0, 1.0).pred[0];
            let b = exact.step(&[x], &[Some(y)], 1.0, 1.0).pred[0];
            // The twin learns again after every row: its drift reads as
            // nothing learned.
            if let Some(t) = exact.mi_tables.as_mut() {
                t.at_learn.clear();
            }
            exact.relearn_edges();
            let e = m.mi_tables.as_ref().map(|t| t.x_edges.clone());
            if i > 1000 && a.is_finite() && b.is_finite() {
                n += 1;
                sum += (a - b).abs();
                worst = worst.max((a - b).abs());
                moved += usize::from(e != last);
            }
            last = e;
        }
        let mean = sum / n as f64;
        assert!(n > 18_000);
        assert!(mean < 0.03 && worst < 0.2, "drift {drift}: {mean} {worst}");
        assert!(
            (moved as f64) < most_moved * n as f64,
            "drift {drift}: moved on {moved} of {n}"
        );
    }
}

/// The bytes the model's state holds now, as its own accountant counts them
/// ([`OnlineModel::grown_bytes`]): the whole of it, not none, and not a byte.
#[test]
fn grown_bytes_is_the_tables_ranks_and_window() {
    use crate::OnlineModel;
    let m = Dependence::new(DependenceCfg::default()).unwrap();
    let b = m.grown_bytes().expect("held");
    assert!(b > 1);
    assert_eq!(b, m.state_bytes());
}
