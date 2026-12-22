//! The exact step's pooled pull and the adaptive commit under the inverse
//! and power links (review 584, B1f): the deviance's form only where the
//! fit knows the row's mean, and no commit while one row owns the fit.

use super::prox_tests::{batch_with_se, canonical_cfg, canonical_stream, full, lcg};
use super::*;
use crate::oracle;

fn gamma_adaptive() -> GlmCfg {
    GlmCfg {
        adaptive_refit: true,
        ..canonical_cfg(GlmFamily::Gamma, GlmLink::Inverse, 0.0, 2, 0)
    }
}

fn run(m: &mut Glm, rows: &[(Vec<f64>, f64)]) {
    for (x, y) in rows {
        m.step(x, &[Some(*y)], 1.0, 1.0);
    }
}

/// The stream through `m`, returning the model.
fn after(c: &GlmCfg, rows: &[(Vec<f64>, f64)]) -> Glm {
    let mut m = Glm::new(c.clone()).unwrap();
    run(&mut m, rows);
    m
}

/// `m` after one more row, its switches set: the gate off, the pull
/// quadratic.
fn stepped(m: &Glm, x: &[f64], y: f64, w: f64, ungated: bool, quadratic: bool) -> Glm {
    let mut m = m.clone();
    m.work.ungated_pull = ungated;
    m.work.quadratic_pull = quadratic;
    m.step(x, &[Some(y)], 1.0, w);
    m
}

fn same_bits(a: &Glm, b: &Glm) -> bool {
    let bits = |v: &[f64]| v.iter().map(|t| t.to_bits()).collect::<Vec<_>>();
    bits(&a.beta[0]) == bits(&b.beta[0]) && bits(&a.gram[0]) == bits(&b.gram[0])
}

/// **The deviance's form holds only under the leverage line.** After a
/// committed refit, the pooled pull stands for `n` rows at the fit's mean;
/// the row's leverage in the pooled mean is `w/(w + n)`. A row's weight is
/// bisected to the line `ADAPTIVE_H_CUT` (the row's own weight moves its
/// penalty, so `n` too, a little): just under it the step is the deviance
/// form's (the gate switched off) to the bit, and not the quadratic's; just
/// over it, the quadratic's to the bit, and not the deviance form's.
#[test]
fn the_pooled_pull_holds_only_under_the_leverage_line() {
    let m = after(
        &gamma_adaptive(),
        &canonical_stream(GlmFamily::Gamma, 2.0, 2, 600, 0.5, 0),
    );
    assert!(m.refit[0].done);
    let (x, y) = (vec![0.3, -0.2], 2.0);
    let under = |w: f64| {
        let n = stepped(&m, &x, y, w, false, false).work.pooled_n;
        assert!(n.is_finite() && n > 0.0, "{n}");
        w <= ADAPTIVE_H_CUT * (w + n)
    };
    let (mut lo, mut hi) = (1e-3, 1e6);
    assert!(under(lo) && !under(hi));
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        if under(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    assert!(hi / lo - 1.0 < 1e-12, "{lo} {hi}");
    let gated = stepped(&m, &x, y, lo, false, false);
    assert!(same_bits(&gated, &stepped(&m, &x, y, lo, true, false)));
    assert!(!same_bits(&gated, &stepped(&m, &x, y, lo, false, true)));
    let over = stepped(&m, &x, y, hi, false, false);
    assert!(same_bits(&over, &stepped(&m, &x, y, hi, false, true)));
    assert!(!same_bits(&over, &stepped(&m, &x, y, hi, true, false)));
}

/// **Rows the pull cannot count take the quadratic's call.** `n = ρ η (p −
/// 1)²/(q μ₀)` infinite (a mean of 0 beside `η > 0`) or NaN (both 0): the
/// step is the quadratic's to the bit, where the deviance's form, its
/// pooled target NaN, would teach nothing.
#[test]
fn a_pull_of_no_finite_rows_is_the_quadratics() {
    let m = after(
        &gamma_adaptive(),
        &canonical_stream(GlmFamily::Gamma, 2.0, 2, 600, 0.5, 0),
    );
    for (eta, what) in [(0.4, "infinite"), (0.0, "NaN")] {
        let call = |ungated: bool, quadratic: bool| {
            let mut m = m.clone();
            m.work.ungated_pull = ungated;
            m.work.quadratic_pull = quadratic;
            m.work.x = vec![1.0, 0.3, -0.2];
            let mut pen = Vec::new();
            penalties_into(&m.cfg, m.ridge_now(0), &m.x_square, &mut pen);
            m.work.pen = pen;
            let learned = m.prox_learn(0, 1.0, 2.0, eta, Some(0.0), true, 0.0);
            (learned, m)
        };
        let (learned, gated) = call(false, false);
        let n = gated.work.pooled_n;
        assert_eq!(n.is_nan(), what == "NaN", "{what}: {n}");
        assert!(n.is_nan() || n == f64::INFINITY, "{what}: {n}");
        let (quad_learned, quad) = call(false, true);
        assert!(learned && quad_learned, "{what}");
        assert!(same_bits(&gated, &quad), "{what}");
        assert!(!call(true, false).0, "{what}: the ungated pull learned");
    }
}

/// A Gamma stream under the inverse link with a rare category: `η = 0.5 +
/// 0.1 x1 − 0.35 x2`, `x1` uniform on `[−1, 1]`, `x2` 1 on 2% of rows,
/// shape 2.
fn rare_stream(n: usize, seed: u64) -> Vec<(Vec<f64>, f64)> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 584;
    (0..n)
        .map(|_| {
            let x1 = 2.0 * lcg(&mut s) - 1.0;
            let x2 = if lcg(&mut s) < 0.02 { 1.0 } else { 0.0 };
            let mu = 1.0 / (0.5 + 0.1 * x1 - 0.35 * x2);
            (
                vec![x1, x2],
                -0.5 * mu * (lcg(&mut s).ln() + lcg(&mut s).ln()),
            )
        })
        .collect()
}

/// **Where the fit does not know the row's mean the pull is the
/// quadratic.** A rare category's row (12 to 25 rows of it in 800) at the
/// `x1` where the fit's `η` is a tenth of its own standard error (Pearson's
/// at shape 2, `√(x̃'(G + P)⁻¹x̃/2)`), past the category's rows, its target
/// 3.2 against a truth's mean there near 10. The pull stands for `n ≈
/// 0.005` rows: the fit's `η` there is an extrapolation, Gaussian in `η`,
/// which the quadratic summarises and `n` rows at the mean do not. Gated,
/// the row's mean lands within 1.3 of the batch fit's with the row (12
/// seeds, 2026-12-02: 0.78 to 1.26); ungated it read the row as replacing
/// the past, 2.9 to 6.5 times under it. In the review's grid stream (seed
/// 31, row 347, the category's eleventh row) the batch fit's mean went
/// 1,091 → 31.7 with the row, the quadratic's 1,651 → 45.6, the ungated
/// deviance form's 1,518 → 4.6, and its slope then held: 4.58 standard
/// errors at the stream's end, where the quadratic ended at 1.40.
#[test]
fn a_rare_categorys_row_where_the_fit_does_not_know_its_mean() {
    let c = gamma_adaptive();
    let mut ungated_worst: f64 = f64::INFINITY;
    for seed in 0..12u64 {
        let rows = rare_stream(800, seed);
        let m = after(&c, &rows);
        let b = m.beta[0].clone();
        let mut pen = Vec::new();
        penalties_into(&c, c.ridge, &m.x_square, &mut pen);
        let inv = oracle::inverse(&full(&m.gram[0], 3, &pen));
        let eta = |x1: f64| b[0] + b[1] * x1 + b[2];
        let se = |x1: f64| {
            let x = [1.0, x1, 1.0];
            let v: f64 = (0..9).map(|e| x[e / 3] * inv[e] * x[e % 3]).sum();
            (0.5 * v).sqrt()
        };
        let (mut lo, mut hi) = (-1.0, -1.0);
        while eta(hi) > 0.0 {
            hi -= 0.5;
            assert!(hi > -100.0, "seed {seed}: the category's η has no root");
        }
        for _ in 0..200 {
            let mid = 0.5 * (lo + hi);
            if eta(mid) > 0.1 * se(mid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let (x, y) = (vec![lo, 1.0], 3.2);
        let mut all = rows.clone();
        all.push((x.clone(), y));
        let batch = 1.0 / dot_aug(&batch_with_se(&c, &all).0, &x, true);
        let mean = |ungated: bool| {
            let m = stepped(&m, &x, y, 1.0, ungated, false);
            1.0 / dot_aug(&m.beta[0], &x, true)
        };
        let (gated, ungated) = (mean(false), mean(true));
        assert!(
            (gated / batch).max(batch / gated) < 1.3,
            "seed {seed}: gated {gated}, batch {batch}"
        );
        ungated_worst = ungated_worst.min(ungated / batch);
        assert!(
            ungated / batch < 0.4,
            "seed {seed}: ungated {ungated}, batch {batch}"
        );
    }
    assert!(ungated_worst < 0.2, "{ungated_worst}");
}

/// Seed 0's first 256 rows, row 5's target times `scale`: the last row is
/// the check at 256 rows.
fn check_at_256(c: &GlmCfg, scale: f64, unowned: bool) -> (Check, bool) {
    let mut rows = canonical_stream(GlmFamily::Gamma, 2.0, 2, 256, 0.5, 0);
    rows[5].1 *= scale;
    let mut m = Glm::new(c.clone()).unwrap();
    m.work.unowned_commit = unowned;
    run(&mut m, &rows);
    let last = *m.work.checks.last().unwrap();
    assert_eq!(last.rows, 256);
    (last, m.refit[0].done)
}

/// **No commit while one row owns the fit.** Row 5's target scaled until
/// the one-step deletion of the most influential row moves some row's `ln
/// μ` by 1/4 at the check of 256 rows (bisected; the rules would commit on
/// either side): just under it the check commits, just over it it does not,
/// and the condition switched off it does.
#[test]
fn a_rows_deletion_past_a_quarter_holds_the_commit() {
    let c = gamma_adaptive();
    let (mut lo, mut hi) = (1.0, 100.0);
    let cut = ADAPTIVE_H_CUT.sqrt();
    assert!(
        check_at_256(&c, lo, false).0.moved <= cut && check_at_256(&c, hi, false).0.moved > cut
    );
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        if check_at_256(&c, mid, false).0.moved <= cut {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let (under, done) = check_at_256(&c, lo, false);
    assert!(under.commit && under.moved <= cut && done, "{under:?}");
    let (over, done) = check_at_256(&c, hi, false);
    assert!(over.commit && over.moved > cut && !done, "{over:?}");
    assert!(over.moved - under.moved < 1e-6, "{under:?} {over:?}");
    assert!(check_at_256(&c, hi, true).1, "the condition switched off");
}

/// A buffer of 60 Gamma rows, row 7's target `scale` times its draw: its
/// rows, the refit's fit `b`, `G + P` at it (full) and its factor.
fn hand_buffer(c: &GlmCfg, scale: f64) -> Hand {
    let (nf, k) = (2, 3);
    let fam = c.family();
    let mut src = canonical_stream(GlmFamily::Gamma, 2.0, 2, 60, 0.5, 4);
    src[7].1 *= scale;
    let buf = flat(&src);
    let (b, _, converged) = refit_fit(c, &buf, nf).unwrap();
    assert!(converged);
    let pen = buffer_penalties(c, &buf, nf);
    let mut g = vec![0.0; k * (k + 1) / 2];
    for (x, y) in &src {
        let xt = [1.0, x[0], x[1]];
        let w = fam.working(dot_aug(&b, x, true), *y).unwrap().w;
        for i in 0..k {
            for m in 0..=i {
                g[at(i, m)] += w * xt[i] * xt[m];
            }
        }
    }
    let mut l = Vec::new();
    assert!(factor_ridged(&g, &pen, k, &mut l));
    Hand {
        src,
        buf,
        b,
        gp: full(&g, k, &pen),
        l,
    }
}

/// [`hand_buffer`]'s parts.
struct Hand {
    src: Vec<(Vec<f64>, f64)>,
    buf: Vec<f64>,
    b: Vec<f64>,
    gp: Vec<f64>,
    l: Vec<f64>,
}

/// A buffer's rows, each of weight 1.
fn flat(rows: &[(Vec<f64>, f64)]) -> Vec<f64> {
    let mut buf = Vec::new();
    for (x, y) in rows {
        buf.extend_from_slice(x);
        buf.push(*y);
        buf.push(1.0);
    }
    buf
}

/// **The deletion is Pregibon's one step.** On a buffer of 60 Gamma rows:
/// `d` is `(G + P)⁻¹x̃ᵢ · v s/(1 − h)` by the oracle's LU (no arithmetic of
/// the model's Cholesky) to 1e-12, and the move is `max_j |x̃_j'd|/η_j` by
/// hand. With row 7 as drawn `b − d` is the refit without it to a one
/// step's accuracy (measured 2026-12-02: `|b − d − b₍₋ᵢ₎|` 0.9% of `|d|`,
/// the move 0.0196 against the refit's 0.0196, held at 2% and 1%);
/// with its target 30 times its draw the one step understates the move
/// (the refit without it moves a row's `ln μ` by 1.38, the step by 1.32):
/// the condition errs toward the commit. A leverage of 1 (a pull not finite) is an infinite move.
#[test]
fn the_deletion_is_pregibons_one_step() {
    let c = gamma_adaptive();
    let fam = c.family();
    let i = 7;
    for scale in [1.0, 30.0] {
        let Hand { src, buf, b, gp, l } = hand_buffer(&c, scale);
        let (x, y) = &src[i];
        let xt = [1.0, x[0], x[1]];
        let wk = fam.working(dot_aug(&b, x, true), *y).unwrap();
        let a = oracle::solve(&gp, &xt);
        let h = wk.w * xt.iter().zip(&a).map(|(t, u)| t * u).sum::<f64>();
        let pull = wk.score / (1.0 - h);
        let mut d = Vec::new();
        let moved = deletion_move(&c, &b, &buf, &l, &mut d, i, pull);
        for (got, want) in d.iter().zip(a.iter().map(|u| u * pull)) {
            assert!((got - want).abs() <= 1e-12 * want.abs(), "{got} {want}");
        }
        let by_hand = src
            .iter()
            .map(|(x, _)| dot_aug(&d, x, true).abs() / dot_aug(&b, x, true))
            .fold(0.0, f64::max);
        assert!(
            (moved - by_hand).abs() <= 1e-12 * by_hand,
            "{moved} {by_hand}"
        );
        let mut without = src.clone();
        without.remove(i);
        let (b_out, _, _) = refit_fit(&c, &flat(&without), 2).unwrap();
        let d_norm = d.iter().map(|t| t * t).sum::<f64>().sqrt();
        let err = b
            .iter()
            .zip(&d)
            .zip(&b_out)
            .map(|((b, d), o)| (b - d - o).powi(2))
            .sum::<f64>()
            .sqrt();
        let refit_move = src
            .iter()
            .map(|(x, _)| (dot_aug(&b_out, x, true) / dot_aug(&b, x, true)).ln().abs())
            .fold(0.0, f64::max);
        if scale == 1.0 {
            assert!(err <= 0.02 * d_norm, "{err} of {d_norm}");
            assert!(
                (moved - refit_move).abs() <= 0.01 * refit_move,
                "{moved} {refit_move}"
            );
        } else {
            assert!(refit_move > moved && moved > 0.25, "{refit_move} {moved}");
        }
        assert_eq!(
            deletion_move(&c, &b, &buf, &l, &mut d, i, f64::INFINITY),
            f64::INFINITY
        );
        assert_eq!(
            deletion_move(&c, &b, &buf, &l, &mut d, i, f64::NAN),
            f64::INFINITY
        );
    }
}

/// **The log link commits as before, to the bit.** A Gamma stream under
/// its log link: no check reads a deletion, and the condition switched off
/// changes nothing.
#[test]
fn the_log_link_commits_as_before() {
    let c = GlmCfg {
        adaptive_refit: true,
        ..canonical_cfg(GlmFamily::Gamma, GlmLink::Log, 0.0, 2, 0)
    };
    let rows = canonical_stream(GlmFamily::Gamma, 2.0, 2, 1000, 0.5, 0);
    let m = after(&c, &rows);
    let mut off = Glm::new(c).unwrap();
    off.work.unowned_commit = true;
    run(&mut off, &rows);
    assert!(m.work.checks.iter().all(|k| k.moved == 0.0));
    assert!(
        m.work.checks.iter().any(|k| k.commit),
        "{:?}",
        m.work.checks
    );
    assert!(same_bits(&m, &off));
}

/// **Under decay the plateau's commit waits too, and ends.** A half-life of
/// 20 rows, the first target 1e6: at the check of 256 rows the plateau
/// would commit, the first row's deletion moving a row's `ln μ` by 28
/// (2026-12-02), and it does not; it commits at the first check where no
/// row owns the fit (1,024 rows, 0.14), and the condition switched off
/// commits at 256.
#[test]
fn under_a_short_half_life_the_plateau_waits_for_the_far_row_to_fade() {
    let c = GlmCfg {
        decay: Decay::Halflife(20.0),
        ..gamma_adaptive()
    };
    let mut rows = canonical_stream(GlmFamily::Gamma, 2.0, 2, 3000, 0.5, 0);
    rows[0].1 = 1e6;
    let cut = ADAPTIVE_H_CUT.sqrt();
    let mut m = Glm::new(c.clone()).unwrap();
    let mut held = 0;
    for (x, y) in &rows {
        let before = m.work.checks.len();
        m.step(x, &[Some(*y)], 1.0, 1.0);
        if let Some(k) = m.work.checks.get(before) {
            if k.commit && k.plateau && k.moved > cut {
                assert!(!m.refit[0].done, "{k:?}");
                held += 1;
            } else if k.commit {
                assert!(m.refit[0].done, "{k:?}");
            }
        }
    }
    assert!(held >= 1 && m.refit[0].done, "{:?}", m.work.checks);
    let mut off = Glm::new(c).unwrap();
    off.work.unowned_commit = true;
    run(&mut off, &rows);
    let first = off.work.checks.last().unwrap();
    assert!(
        off.refit[0].done && first.plateau && first.moved > cut,
        "{first:?}"
    );
    assert!(off.work.checks.len() < m.work.checks.len());
}

/// **A plateau try held back latches no replay.** The stream above, its
/// replay held refusing: the plateau's try that a far row's deletion holds
/// back leaves the room's later try to read its own replay, so the room,
/// placed between that try and the next doubling, is reached and counted
/// (`at_room`) as the same try on the room's own row would be, and commits
/// there (the inverse link does not slide). Before, the held try latched its
/// plateau as a passed replay, and the room committed uncounted
/// (`expectile-cost-815`, Fable's review F3).
#[test]
fn a_held_plateau_try_latches_no_replay_for_the_room() {
    let c = GlmCfg {
        decay: Decay::Halflife(20.0),
        ..gamma_adaptive()
    };
    let mut rows = canonical_stream(GlmFamily::Gamma, 2.0, 2, 3000, 0.5, 0);
    rows[0].1 = 1e6;
    let cut = ADAPTIVE_H_CUT.sqrt();
    let held_at = |c: &GlmCfg| {
        let mut m = Glm::new(c.clone()).unwrap();
        m.work.replay_refused = true;
        for (x, y) in &rows {
            let before = m.work.checks.len();
            m.step(x, &[Some(*y)], 1.0, 1.0);
            if let Some(k) = m.work.checks.get(before)
                && k.commit
                && k.plateau
                && k.moved > cut
            {
                assert!(!m.refit[0].done && !m.refit[0].replayed, "{k:?}");
                return (k.rows, m);
            }
        }
        panic!("no held plateau try: {:?}", m.work.checks);
    };
    let (h, _) = held_at(&c);
    // The smallest cap whose room is past the held try, under its doubling.
    let mut capped = c.clone();
    let mut bytes = 1_000u64;
    loop {
        capped.max_state_bytes = Some(bytes);
        if capped.adaptive_cap_rows() as usize > h {
            break;
        }
        bytes += 100;
    }
    let room = capped.adaptive_cap_rows() as usize;
    assert!(room < 2 * h, "room {room}, held at {h}");
    let (h_capped, mut m) = held_at(&capped);
    assert_eq!(h_capped, h);
    let tries = m.work.checks.len();
    for (x, y) in &rows[m.refit[0].learned as usize..] {
        m.step(x, &[Some(*y)], 1.0, 1.0);
        if m.refit[0].done {
            break;
        }
    }
    let r = m.refit_status()[0];
    assert!(r.done && r.at_room, "room {room}, held at {h}: {r:?}");
    assert_eq!(m.work.checks.len(), tries, "a doubling's try came first");
}
