//! The check a step makes before it takes a row (mutation testing of
//! `slopes_usable` and `slopes_stepped`): over a grid of extreme values, in
//! each branch, the verdict is the gradient's, and the step the update's.

use super::*;

/// The slope's gradient (the module docs): the loss's part `d·z` and the
/// penalty's `l2·β`, each clipped before the row's weight where the clip is
/// in the target's units, and clipped together after it where not.
fn gradient(b: f64, z: f64, d: f64, w: f64, l2: f64, clip: f64, unweighted: bool) -> f64 {
    let c = |v: f64| v.clamp(-clip, clip);
    if unweighted {
        let loss = c(d * z) * w;
        if l2 == 0.0 { loss } else { loss + c(l2 * b) }
    } else {
        c(d * z * w + l2 * b)
    }
}

const D: [f64; 6] = [0.0, 1.0, -3.0, 1e154, -1e154, 1e300];
const Z: [f64; 6] = [0.0, 1.0, -2.0, 1e10, 1e154, -1e300];
const W: [f64; 5] = [0.25, 1.0, 4.0, 1e10, 1e200];
const L2: [f64; 4] = [0.0, 1.0, 1e10, 1e300];
const B: [f64; 5] = [0.0, 1.0, -1e154, 1e308, -1e77];
const CLIP: [f64; 4] = [f64::INFINITY, 1e300, 1e150, 2.0];

#[test]
fn the_step_check_reads_the_gradient_in_every_branch() {
    let mut verdicts = [0usize; 2];
    for unweighted in [false, true] {
        for &d in &D {
            for &z in &Z {
                for &w in &W {
                    for &l2 in &L2 {
                        for &b in &B {
                            for &clip in &CLIP {
                                // One slot at the value, one unremarkable.
                                let (beta, zs) = ([0.5, b], [0.25, z]);
                                let other = gradient(0.5, 0.25, d, w, l2, clip, unweighted);
                                let g = gradient(b, z, d, w, l2, clip, unweighted);
                                let want = other.is_finite() && g.is_finite();
                                let got =
                                    slopes_usable(&beta, &zs, d, w, l2, clip, unweighted, None);
                                assert_eq!(
                                    got, want,
                                    "{unweighted} d {d:e} z {z:e} w {w:e} l2 {l2:e} b {b:e} \
                                     clip {clip:e}"
                                );
                                let lr = 0.5;
                                let mut next = [0.0; 2];
                                let ok = slopes_stepped(
                                    &beta,
                                    &zs,
                                    d,
                                    w,
                                    (l2, clip, lr),
                                    unweighted,
                                    &mut next,
                                );
                                assert_eq!(ok, want, "stepped {unweighted} {d:e} {z:e} {w:e}");
                                if ok {
                                    let step = [0.5 - lr * other, b - lr * g];
                                    assert_eq!(
                                        next.map(f64::to_bits),
                                        step.map(f64::to_bits),
                                        "{unweighted} d {d:e} z {z:e} w {w:e} l2 {l2:e} b {b:e}"
                                    );
                                }
                                for sum in [0.0, 1.7e308] {
                                    let want = (sum + other * other).is_finite()
                                        && (sum + g * g).is_finite();
                                    let got = slopes_usable(
                                        &beta,
                                        &zs,
                                        d,
                                        w,
                                        l2,
                                        clip,
                                        unweighted,
                                        Some(&[sum, sum]),
                                    );
                                    assert_eq!(
                                        got, want,
                                        "sums {sum:e} {unweighted} d {d:e} z {z:e} w {w:e} \
                                         l2 {l2:e} b {b:e} clip {clip:e}"
                                    );
                                    verdicts[usize::from(got)] += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(verdicts[0] > 1000 && verdicts[1] > 1000, "{verdicts:?}");
}
