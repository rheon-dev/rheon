//! The observed information and the lattice path, against their
//! definitions.

use super::super::ppf;
use super::*;
use crate::EwDiag;

/// The observed information is the negated derivative of the score, entry by
/// entry, by central differences, away from `z = 0`.
#[test]
fn the_observed_information_is_the_negated_derivative_of_the_score() {
    let pairs = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)];
    for theta in [[0.3, 0.4, 1.3], [-1.0, -0.5, 2.6], [0.0, 0.8, 0.9]] {
        for y in [1.9, -2.3, 7.0] {
            let o = obs_at(y, &theta).unwrap();
            for (slot, (i, j)) in pairs.into_iter().enumerate() {
                let h = 1e-6;
                let (mut up, mut down) = (theta, theta);
                up[j] += h;
                down[j] -= h;
                let d = (eval(y, &up).unwrap().1[i] - eval(y, &down).unwrap().1[i]) / (2.0 * h);
                assert!(
                    (o[slot] + d).abs() <= 1e-6 * d.abs().max(1.0),
                    "{theta:?} {y} ({i}, {j}): {} {}",
                    o[slot],
                    -d
                );
            }
        }
    }
}

const H: f64 = 0.1;

/// A grid sample of the GED on a lattice of step [`H`].
fn lattice_sample(n: usize, nu: f64) -> Vec<f64> {
    (0..n)
        .map(|i| {
            let k = (i * 7919) % n;
            let y = 2.0 * ppf((k as f64 + 0.5) / n as f64, nu);
            (y / H).round() * H
        })
        .collect()
}

/// The fit and its weight after learning each row on the lattice, as
/// `dist_fit` does, with no decay and unit weights.
fn fit_lattice(rows: &[f64]) -> (GedFit, EwDiag) {
    let mut f = EwDiag::new(1);
    let mut g = GedFit::new();
    for &v in rows {
        let w_before = f.n_eff();
        g.count(w_before, 1.0);
        f.update_one(v, 1.0, 1.0);
        if g.started() {
            g.learn_lattice(v, 1.0, w_before, false, H);
        } else {
            g.try_start_lattice(v, 1.0, usize::MAX, None, H);
        }
    }
    (g, f)
}

/// `f`'s result, failing where it has not come in 30 s: the first Newton
/// steps of a row often overshoot and are halved, so a solve that never ends
/// fails here rather than hanging the run.
fn ends<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        tx.send(f()).ok();
    });
    rx.recv_timeout(std::time::Duration::from_secs(30))
        .expect("a row's solve did not end")
}

/// A heavy sample on the lattice is told from the normal; a normal one is
/// not.
#[test]
fn the_lattice_fit_tells_a_heavy_sample_from_a_normal_one() {
    let (g, f) = ends(|| fit_lattice(&lattice_sample(4_000, 1.2)));
    assert_eq!(g.status_lattice(f.n_eff(), false, H), GedStatus::Identified);
    let (g, f) = ends(|| fit_lattice(&lattice_sample(4_000, 2.0)));
    assert_eq!(
        g.status_lattice(f.n_eff(), false, H),
        GedStatus::ShapeUnidentified
    );
}

/// The gradient of the row's objective, `w log P(y; θ) − ½ λW (θ − θ₀)ᵀ
/// I(θ₀) (θ − θ₀)`, at `θ`.
fn objective_gradient(y: f64, theta: &[f64; 3], prev: &[f64; 3], lw: f64) -> [f64; 3] {
    let score = eval_lattice(y, theta, H).unwrap().1;
    let info = full(&info_lattice(prev, H).unwrap());
    std::array::from_fn(|i| {
        let pull: f64 = (0..3).map(|j| info[i][j] * (theta[j] - prev[j])).sum();
        score[i] - lw * pull
    })
}

/// A row moves the lattice fit to the maximum of its objective: after a row
/// far in the tail, which no single step reaches, the gradient is at the
/// solve's tolerance.
#[test]
fn a_far_row_moves_the_lattice_fit_to_its_objectives_maximum() {
    for (y, lw) in [(14.0, 3.0), (-9.0, 1.0), (40.0, 30.0)] {
        let (mut g, _) = ends(|| fit_lattice(&lattice_sample(400, 1.2)));
        let prev = g.fit.as_ref().unwrap().theta;
        let got = ends(move || {
            g.learn_lattice(y, 1.0, lw, false, H);
            g.fit.as_ref().unwrap().theta
        });
        let at_start = objective_gradient(y, &prev, &prev, lw);
        let at_end = objective_gradient(y, &got, &prev, lw);
        for k in 0..3 {
            // At a bound of the shape the maximum's gradient points out.
            let held = k == 2
                && ((got[2] <= NU_MIN && at_end[2] <= 0.0)
                    || (got[2] >= NU_MAX && at_end[2] >= 0.0));
            if held {
                continue;
            }
            assert!(
                at_end[k].abs() < 1e-5 * at_start.iter().fold(1.0f64, |m, v| m.max(v.abs())),
                "{y} {lw} slot {k}: {at_end:?} from {at_start:?} at {got:?}"
            );
        }
    }
}

/// A fit held at `theta` with nothing left to converge, at a Kish ratio
/// `kappa`.
fn held(theta: [f64; 3], kappa: f64) -> GedFit {
    let mut g = GedFit::new();
    g.kappa = kappa;
    g.fit = Some(GedState {
        theta,
        anchor: theta,
        g_t: [0.0; 3],
        c_t: [0.0; 6],
        w_t: 1.0,
    });
    g
}

/// The shape is identified where `(ν − 2)² > χ²₁(0.95) var ν`, with `var ν =
/// κ [I⁻¹]_νν`: a location that is fitted adds its uncertainty to the
/// shape's, a fixed one does not. A coarse lattice far from the normal has
/// cross terms in its information, so the two variances differ, and a `κ`
/// whose threshold lies between them tells the two apart. The inverse is
/// `crate::oracle`'s.
#[test]
fn a_fitted_locations_uncertainty_counts_in_the_shapes_variance() {
    let theta = [0.33, 1.0, 10.0];
    let h = 5.0;
    let m = full(&info_lattice(&theta, h).unwrap());
    let all: Vec<f64> = m.iter().flatten().copied().collect();
    let free = crate::oracle::inverse(&all)[8];
    let block = [m[1][1], m[1][2], m[2][1], m[2][2]];
    let fixed = crate::oracle::inverse(&block)[3];
    assert!(free > fixed * (1.0 + 1e-7), "{free} {fixed}");
    let nu: f64 = theta[2];
    let kappa = (nu - 2.0) * (nu - 2.0) / (3.841_458_820_694_124 * 0.5 * (free + fixed));
    let g = held(theta, kappa);
    assert_eq!(
        g.status_lattice(1.0, false, h),
        GedStatus::ShapeUnidentified
    );
    assert_eq!(g.status_lattice(1.0, true, h), GedStatus::Identified);
}

/// A shape with no variance to speak of (`κ = 0`, which a loaded state may
/// hold) is not thereby identified.
#[test]
fn a_shape_without_a_variance_is_not_identified() {
    let g = held([0.0, 0.0, 1.2], 0.0);
    assert_eq!(
        g.status_lattice(1.0, false, H),
        GedStatus::ShapeUnidentified
    );
}
