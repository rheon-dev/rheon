//! The two variant steps (mutation testing of `step_direct_variant`,
//! `step_mapped_variant` and `tsuruoka_clip`), held over a grid of values,
//! edges included, to the update rules written out here:
//!
//! - shared rate: `b' = b·(1 - l2·lr)₊ - lr·g`, `g = clip(d·z)·w`;
//! - AdaGrad: `G' = G + (g + clip(l2·b))²`, `η = lr0/(√G' + eps)` (0 where
//!   the root is 0), `b' = b·(1 - l2·η)₊ - η·g`;
//! - invariant: `b' = b·(1 - l2·lr)₊ - s·clip(d·z)`, `s` the invariant
//!   factor;
//! - L1 (Tsuruoka et al. 2009): `u` grows by the step's rate times `l1`, and
//!   each slope is clipped toward 0 by what of `u` it has not had;
//! - the intercept: unpenalised, the same rule without the shrink, unless the
//!   level's step is given.
//!
//! Any value that is not finite refuses the row.

use super::variants::{invariant_scale, step_direct_variant, step_mapped_variant, tsuruoka_clip};

/// Tsuruoka et al.: a weight moves toward 0 by the penalty it is owed and
/// never past it, and 0 stays 0; `q` is what it has been given.
#[test]
fn the_l1_clip_is_tsuruokas() {
    let z = [-3.0, -0.5, 0.0, 0.5, 3.0];
    let u = [0.0, 1.0, 2.5];
    let q = [-5.0, -1.0, 0.0, 1.0, 5.0];
    for z in z {
        for u in u {
            for q in q {
                let want = if z > 0.0 {
                    f64::max(0.0, z - (u + q))
                } else if z < 0.0 {
                    f64::min(0.0, z + (u - q))
                } else {
                    0.0
                };
                assert_eq!(
                    tsuruoka_clip(z, u, q),
                    (want, q + (want - z)),
                    "{z} {u} {q}"
                );
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Case {
    off: usize,
    invariant: bool,
    lr: Option<f64>,
    l1: f64,
    l2: f64,
    clip: f64,
    eps: f64,
    level: Option<f64>,
    d: f64,
    w: f64,
    z: [f64; 2],
    beta: [f64; 3],
    sums: [f64; 3],
}

const LR0: f64 = 0.3;
const ZZ: f64 = 2.5;
const Q: [f64; 2] = [0.05, -0.02];
const U: [f64; 2] = [0.1, 0.07];

fn cases() -> Vec<Case> {
    let mut out = Vec::new();
    for off in [0, 1] {
        for invariant in [false, true] {
            for lr in [Some(0.1), Some(1e300), None] {
                for l1 in [0.0, 0.2] {
                    for l2 in [0.0, 0.5, 30.0] {
                        for clip in [f64::INFINITY, 1.0, 0.5] {
                            for eps in [1e-8, 0.0] {
                                for level in [None, Some(0.7), Some(1.7e308)] {
                                    for d in [0.0, 0.5, -3.0, 1e154, -1e300] {
                                        for w in [1.0, 4.0] {
                                            for z in [[0.0, 2.0], [1e154, -1.5]] {
                                                for beta in
                                                    [[0.2, -0.3, 0.0], [1.7e308, 1e308, -1e308]]
                                                {
                                                    for sums in
                                                        [[0.0, 0.0, 0.0], [1.7e308, 4.0, 1.7e308]]
                                                    {
                                                        out.push(Case {
                                                            off,
                                                            invariant,
                                                            lr,
                                                            l1,
                                                            l2,
                                                            clip,
                                                            eps,
                                                            level,
                                                            d,
                                                            w,
                                                            z,
                                                            beta,
                                                            sums,
                                                        });
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

fn finite(v: f64) -> Option<f64> {
    v.is_finite().then_some(v)
}

/// What a step leaves: the intercept's step, the slopes, the AdaGrad sums,
/// `u` and `q`.
struct Want {
    b0: f64,
    slopes: [f64; 2],
    sums: [f64; 3],
    u: [f64; 2],
    q: [f64; 2],
}

/// The rules of the module docs, for slopes `b` in the step's own
/// coordinates.
fn rules(c: &Case, b: [f64; 2], checks_candidate: bool) -> Option<Want> {
    let clip = |v: f64| v.clamp(-c.clip, c.clip);
    let shrink = |b: f64, rate: f64| b * f64::max(0.0, 1.0 - c.l2 * rate);
    let inv = match (c.invariant, c.lr) {
        (true, Some(lr)) => Some(invariant_scale(lr, c.w, ZZ)),
        (true, None) => return None,
        _ => None,
    };
    let mut want = Want {
        b0: 0.0,
        slopes: [-7.0; 2],
        sums: [-7.0; 3],
        u: [-7.0; 2],
        q: [-7.0; 2],
    };
    if c.off == 1 {
        let step = if let Some(s) = inv {
            -(s * finite(clip(c.d))?)
        } else {
            let g = clip(c.d) * c.w;
            match c.lr {
                Some(lr) => -(lr * finite(g)?),
                None => {
                    let sum = finite(c.sums[0] + g * g)?;
                    want.sums[0] = sum;
                    let den = sum.sqrt() + c.eps;
                    if den > 0.0 { -(LR0 / den * g) } else { 0.0 }
                }
            }
        };
        want.b0 = c.level.unwrap_or(step);
    }
    let shared_u = match c.lr {
        Some(lr) if c.l1 > 0.0 => {
            let u = finite(U[0] + lr * c.l1)?;
            want.u[0] = u;
            Some(u)
        }
        _ => None,
    };
    for i in 0..2 {
        let zi = c.z[i];
        let cand = if let Some(s) = inv {
            shrink(b[i], c.lr?) - s * clip(c.d * zi)
        } else if let Some(lr) = c.lr {
            let g = finite(clip(c.d * zi) * c.w)?;
            shrink(b[i], lr) - lr * g
        } else {
            let g = clip(c.d * zi) * c.w;
            let total = g + clip(c.l2 * b[i]);
            let sum = finite(c.sums[c.off + i] + total * total)?;
            want.sums[c.off + i] = sum;
            let den = sum.sqrt() + c.eps;
            let eta = if den > 0.0 { LR0 / den } else { 0.0 };
            let cand = shrink(b[i], eta) - eta * g;
            if checks_candidate {
                finite(cand)?;
            }
            if c.l1 > 0.0 {
                want.u[i] = finite(U[i] + eta * c.l1)?;
            }
            cand
        };
        if checks_candidate {
            finite(cand)?;
        }
        want.slopes[i] = if c.l1 > 0.0 {
            let u = shared_u.unwrap_or(want.u[i]);
            let (w, q) = tsuruoka_clip(cand, u, Q[i]);
            want.q[i] = finite(q)?;
            finite(w)?
        } else {
            cand
        };
    }
    Some(want)
}

fn close(a: f64, b: f64) -> bool {
    a == b || (a - b).abs() <= 1e-12 * a.abs().max(b.abs())
}

fn all_close(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(a, b)| close(*a, *b))
}

#[test]
fn the_direct_step_is_the_rules_on_every_case() {
    let (mut taken, mut refused) = (0, 0);
    for c in cases() {
        let b = [c.beta[1], c.beta[2]];
        let beta: Vec<f64> = c.beta[1 - c.off..].to_vec();
        let mut want = rules(&c, b, true);
        // The intercept's own sum, `beta[0] + step`, must be a double.
        if c.off == 1 && want.as_ref().is_some_and(|w| !(beta[0] + w.b0).is_finite()) {
            want = None;
        }
        let mut slopes = [-7.0; 2];
        let mut sums = vec![-7.0; 2 + c.off];
        let (mut u, mut q) = (vec![-7.0; 2], vec![-7.0; 2]);
        let got = step_direct_variant(
            &beta,
            c.off,
            &c.z,
            c.d,
            c.w,
            (c.l1, c.l2, c.clip, c.eps),
            c.lr,
            LR0,
            c.invariant,
            ZZ,
            c.level,
            Some(&c.sums[..2 + c.off]),
            Some(&U),
            Some(&Q),
            &mut slopes,
            &mut sums,
            &mut u,
            &mut q,
        );
        assert_eq!(got.is_some(), want.is_some(), "{c:?}");
        let (Some(got), Some(want)) = (got, want) else {
            refused += 1;
            continue;
        };
        taken += 1;
        assert!(close(got, want.b0), "{c:?}: intercept {got} {}", want.b0);
        assert!(
            all_close(&slopes, &want.slopes),
            "{c:?}: {slopes:?} {:?}",
            want.slopes
        );
        assert!(all_close(&sums, &want.sums[..2 + c.off]), "{c:?}: {sums:?}");
        assert!(all_close(&u, &want.u), "{c:?}: {u:?} {:?}", want.u);
        assert!(all_close(&q, &want.q), "{c:?}: {q:?} {:?}", want.q);
    }
    assert!(taken > 1000 && refused > 1000, "{taken} {refused}");
}

/// The mapped step takes the rules on the standardized slopes `s·b`, maps
/// them back over `s`, and moves the intercept by what the slopes' move
/// shifts at the means.
#[test]
fn the_mapped_step_is_the_rules_mapped_back() {
    let scales = [1.0, 2.0, 0.5];
    let means = [0.0, 3.0, -1.5];
    let (mut taken, mut refused) = (0, 0);
    for c in cases() {
        let k = 2 + c.off;
        let beta: Vec<f64> = c.beta[1 - c.off..].to_vec();
        let s: Vec<f64> = scales[1 - c.off..].to_vec();
        let m: Vec<f64> = means[1 - c.off..].to_vec();
        let zs: Vec<f64> = [1.0, c.z[0], c.z[1]][1 - c.off..].to_vec();
        let std = [s[c.off] * beta[c.off], s[c.off + 1] * beta[c.off + 1]];
        let want = rules(&c, std, false).and_then(|w| {
            let mut out = vec![-7.0; k];
            let mut shift = 0.0;
            for (i, slope) in w.slopes.iter().enumerate().take(2) {
                let j = c.off + i;
                out[j] = finite(slope / s[j])?;
                shift += m[j] * (out[j] - beta[j]);
            }
            if c.off == 1 {
                out[0] = finite(beta[0] + w.b0 - shift)?;
            }
            Some((out, w))
        });
        let mut next = vec![-7.0; k];
        let mut sums = vec![-7.0; k];
        let (mut u, mut q) = (vec![-7.0; 2], vec![-7.0; 2]);
        let got = step_mapped_variant(
            &beta,
            c.off,
            &zs,
            &s,
            &m,
            c.d,
            c.w,
            (c.l1, c.l2, c.clip, c.eps),
            c.lr,
            LR0,
            c.invariant,
            ZZ,
            c.level,
            Some(&c.sums[..k]),
            Some(&U),
            Some(&Q),
            &mut next,
            &mut sums,
            &mut u,
            &mut q,
        );
        assert_eq!(got, want.is_some(), "{c:?}");
        let Some((out, want)) = want else {
            refused += 1;
            continue;
        };
        taken += 1;
        assert!(all_close(&next, &out), "{c:?}: {next:?} {out:?}");
        assert!(all_close(&sums, &want.sums[..k]), "{c:?}: {sums:?}");
        assert!(all_close(&u, &want.u), "{c:?}: {u:?} {:?}", want.u);
        assert!(all_close(&q, &want.q), "{c:?}: {q:?} {:?}", want.q);
    }
    assert!(taken > 1000 && refused > 1000, "{taken} {refused}");
}
