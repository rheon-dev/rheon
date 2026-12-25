//! The path `quantile`'s refit takes to its fit, read pass by pass from the
//! trace: when the band freezes and why, which passes are blended and at what
//! weight, and where a damped step ends the refit (the constants' docs and
//! the module docs).

use super::*;
use crate::huber_refit::RefitBuf;
use crate::{Decay, HuberScale, OnlineModel, RobustCfg, RobustLoss};

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*state >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
}

/// A standard normal draw, by Box and Muller, on `libm`'s functions: the seeds
/// below were found by a search, and a platform's last bit would move them.
fn normal(s: &mut u64) -> f64 {
    let u = (0.5 * (lcg(s) + 1.0)).max(1e-300);
    let v = 0.5 * (lcg(s) + 1.0);
    (-2.0 * libm::log(u)).sqrt() * libm::cos(std::f64::consts::TAU * v)
}

/// A Laplace draw: half the log of the ratio of two uniforms.
fn laplace(s: &mut u64) -> f64 {
    let u = 0.5 * (lcg(s) + 1.0);
    let v = 0.5 * (lcg(s) + 1.0);
    0.5 * (libm::log(u.max(1e-300)) - libm::log(v.max(1e-300)))
}

fn base(tau: f64, n_features: usize, rows: u32) -> RobustCfg {
    RobustCfg {
        n_features,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Lam(1.0),
        loss: RobustLoss::Quantile { tau },
        ridge: 1e-6,
        standardize: false,
        min_weight: 0.0,
        solve_every: 0.0,
        max_rows_between_solves: u32::MAX,
        solve_share: None,
        quantile_eps: 0.2,
        huber_scale: HuberScale::Mad,
        huber_scale_decay: None,
        feature_sets: Vec::new(),
        ridge_scale: false,
        emit_scale: false,
        refit_rows: rows,
        mad_anchor: true,
        min_weight_holds_learning: false,
        refit_clock: None,
        max_state_bytes: None,
        norm: crate::HuberNorm::Huber,
    }
}

type Data = Vec<(Vec<f64>, f64)>;

/// A short stream drawn from its seed: the shape, the band's width, the
/// level `tau` and the noise, picked among a few of each, found by a search
/// for streams whose refits take the rarer paths.
fn drawn(seed: u64) -> (RobustCfg, Data) {
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(99);
    let mut pick = |k: usize| ((lcg(&mut s) + 1.0) * 0.5 * k as f64) as usize % k;
    let p = [1usize, 2, 3, 5, 8][pick(5)];
    let n = [12usize, 20, 30, 60, 120][pick(5)].max(3 * (p + 1) + 1);
    let eps = [1e-3, 0.02, 0.05, 0.2][pick(4)];
    let tau = [0.5, 0.75, 0.9, 0.25, 0.05][pick(5)];
    let kind = pick(4);
    let mut r = seed.wrapping_add(12345);
    let rows = (0..n)
        .map(|_| {
            let x: Vec<f64> = (0..p).map(|_| lcg(&mut r)).collect();
            let y = match kind {
                0 => 1.0 + x[0] + normal(&mut r),
                1 => 1.0 + x[0] + 2.0 * laplace(&mut r),
                2 => (1.0 + x[0] + normal(&mut r)).round(),
                _ => x[0] + if lcg(&mut r) > 0.5 { 30.0 } else { 0.0 } + 0.1 * normal(&mut r),
            };
            (x, y)
        })
        .collect();
    let mut c = base(tau, p, n as u32);
    c.quantile_eps = eps;
    (c, rows)
}

/// A stream of 65% or 80% exact zeros, the others positive: its refit's
/// scale collapses toward 0 as the fit reaches the zero mass.
fn zero_inflated(tau: f64, zeros: usize) -> (RobustCfg, Data) {
    let mut s = 17u64;
    let rows = (0..120)
        .map(|i| {
            let x = vec![lcg(&mut s), lcg(&mut s)];
            let pos = 2.0 + x[0] - 0.5 * x[1] + 0.5 * laplace(&mut s).abs();
            (x, if i % 20 < zeros { 0.0 } else { pos })
        })
        .collect();
    (base(tau, 2, 120), rows)
}

/// The hard short streams of `huber`'s refit tests, moved to `level`.
fn hard(trial: u64, level: f64, tau: f64) -> (RobustCfg, Data) {
    let rows: Data = crate::huber_refit::slow_refit_stream(trial)
        .into_iter()
        .map(|(x, y)| (vec![x], y + level))
        .collect();
    (base(tau, 1, rows.len() as u32), rows)
}

/// The passes of the refit that fires on the last row.
fn traced((c, rows): (RobustCfg, Data)) -> (Vec<PassTrace>, Robust) {
    let mut m = Robust::new(c).unwrap();
    TRACE.set(Some(Vec::new()));
    for (x, y) in &rows {
        m.step(x, &[Some(*y)], 1.0, 1.0);
    }
    (TRACE.take().unwrap(), m)
}

/// Each stream the freeze rules are read on, with targets scaled by `scale`
/// (a power of two, so that the scale of the residuals moves with it).
fn freeze_streams() -> Vec<(String, (RobustCfg, Data))> {
    let mut all = Vec::new();
    // In the last three the band's half-width reverses from its first change,
    // a decrease, on.
    for seed in [
        0, 8, 28, 48, 58, 60, 269, 2835, 8792, 13309, 36596, 105, 449, 2349,
    ] {
        all.push((format!("drawn {seed}"), drawn(seed)));
    }
    for (tau, zeros) in [(0.25, 16), (0.25, 13), (0.5, 16), (0.5, 13)] {
        for scale in [1.0, (2.0f64).powi(20), (2.0f64).powi(-20)] {
            let (c, mut rows) = zero_inflated(tau, zeros);
            for r in &mut rows {
                r.1 *= scale;
            }
            all.push((
                format!("zeros {zeros} tau {tau} times {scale:e}"),
                (c, rows),
            ));
        }
    }
    all
}

/// The pass the band is first frozen at by the rules of the constants' docs,
/// read from each pass's residual scale `s` and half-width `h`, and the rule.
///
/// The band freezes at the first pass where: the scale has collapsed, `s ≤
/// REFIT_TOL·s₀` though not in one drop to under 1% of the pass before; or
/// the last [`H_FREEZE_CYCLE_REVERSALS`] changes of `h` in a row each
/// reversed the one before without shrinking by more than 1% (a change of
/// exactly 0 is no change); or the pass is [`H_FREEZE_PASS`] or later; or
/// the rows draw no scale, and the last band stands.
fn first_freeze(t: &[PassTrace]) -> Option<(usize, &'static str)> {
    let mut drawn: Vec<(usize, f64, f64)> = Vec::new();
    for (i, p) in t.iter().enumerate() {
        match (p.s, p.h) {
            (Some(s), Some(h)) => {
                drawn.push((i, s, h));
                let s0 = drawn[0].1;
                let collapsed = drawn.len() > 1
                    && s <= REFIT_TOL * s0
                    && s > SCALE_COLLAPSE_RATIO * drawn[drawn.len() - 2].1;
                let changes: Vec<f64> = drawn
                    .windows(2)
                    .map(|w| w[1].2 - w[0].2)
                    .filter(|&d| d != 0.0)
                    .collect();
                let run = changes
                    .windows(2)
                    .rev()
                    .take_while(|w| w[0] * w[1] < 0.0 && w[1].abs() >= 0.99 * w[0].abs())
                    .count();
                if collapsed {
                    return Some((i, "collapse"));
                }
                if run >= H_FREEZE_CYCLE_REVERSALS as usize {
                    return Some((i, "cycle"));
                }
                if i >= H_FREEZE_PASS {
                    return Some((i, "budget"));
                }
            }
            // No scale once one was drawn: the last band stands.
            (None, Some(_)) if !p.frozen || i == 0 || !t[i - 1].frozen => {
                return Some((i, "no scale"));
            }
            _ => {}
        }
    }
    None
}

/// A refit's band is frozen from the first pass the rules say, and not
/// before, and stays at that pass's width; each of the rules is what froze
/// it on one of these streams at least.
#[test]
fn the_band_freezes_at_the_first_pass_a_rule_says() {
    let mut froze = std::collections::BTreeSet::new();
    for (name, data) in freeze_streams() {
        let (t, _) = traced(data);
        let want = first_freeze(&t);
        let got = t.iter().position(|p| p.frozen);
        assert_eq!(got, want.map(|w| w.0), "{name}: {want:?}");
        if let Some((i, rule)) = want {
            froze.insert(rule);
            for p in &t[i..] {
                assert!(p.frozen && p.h == t[i].h, "{name}: {p:?} from {:?}", t[i]);
            }
        }
    }
    let rules: Vec<_> = froze.into_iter().collect();
    assert_eq!(rules, ["budget", "collapse", "cycle", "no scale"]);
}

/// A sparse band's majorizer passes are blended from the
/// [`MAJORIZE_ACCEL_RUN`]th in a row, and not before, and a blended pass
/// builds the blended rows.
#[test]
fn a_pass_is_blended_from_the_sixteenth_sparse_pass_in_a_row() {
    let mut short_run = false;
    let mut blended = false;
    for seed in [45, 109, 269, 6752, 12175] {
        let (t, _) = traced(drawn(seed));
        let mut run = 0;
        for (i, p) in t.iter().enumerate() {
            run = if p.kind == 2 { run + 1 } else { 0 };
            let want = run >= MAJORIZE_ACCEL_RUN;
            assert_eq!(p.accel, want, "seed {seed} pass {i}: run {run}");
            assert_eq!(p.blended, want, "seed {seed} pass {i}");
            short_run |= run > 0 && !want;
            blended |= want;
        }
    }
    assert!(short_run && blended);
}

/// The blended rows' weight on the rows outside the band starts at `k / n`
/// of the refit's rows and follows each damped step: doubled, to at most 1,
/// where the step was halved, and quartered, to at least
/// [`BLEND_ALPHA_MIN`], where the full step stood. Targets near the smallest
/// normal doubles, where the band is tiny, keep the rule: the pass falls back
/// to a weight of 1 only where `2h / alpha` overflows.
#[test]
fn the_blends_weight_follows_its_damped_steps() {
    let (mut halved, mut full) = (0, 0);
    for (seed, scale) in [(6752, 1.0), (12175, 1.0), (6752, (2.0f64).powi(-1018))] {
        let (c, mut rows) = drawn(seed);
        rows.iter_mut().for_each(|r| r.1 *= scale);
        let k = c.k_total() as f64;
        let n = rows.len() as f64;
        let (t, _) = traced((c, rows));
        let mut alpha = (k / n).min(1.0);
        for (i, p) in t.iter().enumerate() {
            if p.accel {
                assert_eq!(p.alpha, alpha, "seed {seed} pass {i}");
            }
            if let (true, Some(was_halved), false) = (p.accel, p.damped, p.rejected) {
                if was_halved {
                    halved += 1;
                    alpha = (alpha * 2.0).min(1.0);
                } else {
                    full += 1;
                    alpha = (alpha * 0.25).max(BLEND_ALPHA_MIN);
                }
            }
        }
    }
    assert!(halved > 0 && full > 0, "{halved} {full}");
}

/// A refit ends on the pass whose halved steps have stalled and on a pass no
/// step along which lowers `F`: there is no pass after either.
#[test]
fn a_stalled_or_rejected_step_ends_the_refit() {
    let mut stalled = 0;
    let mut rejected = 0;
    let moved = |seed, level: f64| {
        let (c, mut rows) = drawn(seed);
        rows.iter_mut().for_each(|r| r.1 += level);
        (c, rows)
    };
    let streams = [
        ("268 at 1e9", hard(268, 1e9, 0.5)),
        ("5 at 1e9", hard(5, 1e9, 0.5)),
        ("15 at 1e12", hard(15, 1e12, 0.9)),
        ("drawn 269 at 1e6", moved(269, 1e6)),
        ("drawn 3716 at 1e6", moved(3716, 1e6)),
        ("drawn 7 at 1e6", moved(7, 1e6)),
        ("drawn 151 at 1e9", moved(151, 1e9)),
    ];
    for (name, data) in streams {
        let (t, m) = traced(data);
        for (i, p) in t.iter().enumerate() {
            if p.stalled || p.rejected {
                assert_eq!(i + 1, t.len(), "{name}: pass {i} of {}", t.len());
            }
        }
        stalled += usize::from(t.iter().any(|p| p.stalled));
        rejected += usize::from(t.iter().any(|p| p.rejected));
        assert_eq!(m.refit_status()[0].passes, t.len() as u32, "{name}");
    }
    assert!(stalled > 0 && rejected > 0, "{stalled} {rejected}");
}

/// A converged band holding exactly one row a coefficient is rebuilt as the
/// stream takes each row, not as the majorizer's: the target's weight is
/// those rows' alone, each `w / 2·width` (the unit-score rebuild). The band is
/// drawn to hold more, by normal errors, and holds so few on streams whose
/// errors are not. Its width is written out as defined where it needs no
/// more to hold them: `(3k / (z² φ(z) n))^(1/3)`, at most 1, `z² φ(z)` read at
/// `√2` for a level this near the median.
#[test]
fn a_converged_band_of_exactly_a_row_a_coefficient_is_rebuilt_as_the_stream() {
    for seed in [1192, 2812, 4305, 34272] {
        let (c, rows) = drawn(seed);
        let (k, n) = (c.k_total(), rows.len());
        let (t, m) = traced((c, rows.clone()));
        assert!(t.len() < REFIT_PASSES, "seed {seed}: not converged");
        let h = t.last().unwrap().h.unwrap();
        let fit = m.coefficients().unwrap()[0].clone();
        let inside = rows
            .iter()
            .filter(|(x, y)| (y - crate::huber_refit::fitted(&fit, x, true)).abs() < h)
            .count();
        assert_eq!(inside, k, "seed {seed}: the premise");
        let flattest = 2.0 * (-1.0f64).exp() / std::f64::consts::TAU.sqrt();
        let width = (3.0 * k as f64 / (flattest * n as f64)).cbrt().min(1.0);
        let want = k as f64 / (2.0 * width);
        assert!(
            (m.wj[0] - want).abs() <= 1e-9 * want,
            "seed {seed}: {} against {want}",
            m.wj[0]
        );
    }
}

/// An adaptive try whose fit its rows do not settle hands them back, the
/// buffer open for the next try: a tail quantile is not settled by its first
/// sixteen rows, of which under two lie above it, so the refit commits at a
/// later doubling, on a try whose passes converged.
#[test]
fn an_unsettled_adaptive_try_keeps_its_rows_for_the_next() {
    for seed in 1..6u64 {
        let mut s = seed;
        let mut m = Robust::new(base(0.9, 1, 1000)).unwrap();
        m.adapt_refit();
        let mut at = None;
        for i in 1..=1000usize {
            let x = lcg(&mut s);
            let y = 1.0 + 2.0 * x + normal(&mut s);
            m.step(&[x], &[Some(y)], 1.0, 1.0);
            let st = m.refit_status()[0];
            if i == 16 {
                assert!(!st.done && m.refit[0].held() > 0, "seed {seed}: {st:?}");
            }
            if st.done {
                assert!(!st.ran_to_cap(), "seed {seed}: {st:?}");
                at = Some(i);
                break;
            }
        }
        let at = at.unwrap_or_else(|| panic!("seed {seed}: no commit"));
        assert!(at > 16 && at.is_power_of_two(), "seed {seed}: at {at}");
    }
}

/// The band is `|r| < h`, as `ρ_h` reads it: a residual exactly `h` from the
/// fit is outside it, and a blended pass takes its row at `alpha` of its
/// weight.
#[test]
fn a_residual_at_the_bands_edge_is_outside_it_in_a_blended_pass() {
    let (h, tau, alpha) = (3.0, 0.75, 0.125);
    let mut b = RefitBuf::new();
    b.learn(&[0.1, 0.2], 10.0, 2.5, 1.0, 1.0, 9);
    let t = b.take();
    let rows = Rows::new(&t.rows, &t.ages, 2);
    for (r, want) in [(h, alpha * 2.5), (-h, alpha * 2.5), (2.5, 2.5)] {
        let RowUpdate::Fit { w, .. } = blended_row(&rows, &[r], 0, h, tau, alpha) else {
            panic!("a least-squares row");
        };
        assert_eq!(w, want, "{r}");
    }
}
