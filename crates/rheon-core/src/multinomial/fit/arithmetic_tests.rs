//! A row's arithmetic against its definitions.

use super::*;

/// One row's Fisher information in the first class's frame is
/// `w p_a (1[a = b] − p_b) x̃x̃'` for the classes after the first, down to one
/// coefficient a class (an intercept alone, or one feature through the
/// origin).
#[test]
fn a_rows_information_in_the_first_classs_frame_is_its_definition() {
    for kt in 1..=3_usize {
        for nc in 2..=4_usize {
            let xt: Vec<f64> = (0..kt).map(|i| 1.0 + 0.5 * i as f64).collect();
            let raw: Vec<f64> = (0..nc).map(|c| 1.0 + c as f64).collect();
            let total: f64 = raw.iter().sum();
            let p: Vec<f64> = raw.iter().map(|v| v / total).collect();
            let m = (nc - 1) * kt;
            let mut info = vec![0.0; packed(m)];
            add_full_info(&p, &xt, 2.0, &mut info);
            for i in 0..m {
                for j in 0..=i {
                    let (a, b) = (i / kt + 1, j / kt + 1);
                    let d = f64::from(u8::from(a == b));
                    let want = 2.0 * p[a] * (d - p[b]) * xt[i % kt] * xt[j % kt];
                    assert!(
                        (info[at(i, j)] - want).abs() < 1e-15,
                        "kt {kt} nc {nc} ({i}, {j}): {} {want}",
                        info[at(i, j)]
                    );
                }
            }
        }
    }
}

/// The factor refuses a pivot that is not above the floor share (`1e-12`) of
/// its own diagonal: a matrix with no factor, one too near singular for its
/// digits, and a coordinate of no curvature at all.
#[test]
fn a_pivot_under_the_floor_of_its_diagonal_is_refused() {
    let mut l = Vec::new();
    // `[[1, b], [b, 1]]`, packed: the second pivot is `1 − b²`.
    let near = |share: f64| [1.0, (1.0 - share).sqrt(), 1.0];
    assert!(factor(&near(1e-11), 2, &mut l));
    assert!(!factor(&near(1e-13), 2, &mut l), "under the floor");
    assert!(!factor(&[1.0, 2.0, 1.0], 2, &mut l), "indefinite");
    assert!(!factor(&[1.0, 0.0, 0.0], 2, &mut l), "a zero diagonal");
}

/// The prior's blocks for the batch fit's preconditioner: each class's
/// `weight q_c (1 − q_c) x̄̃x̄̃' / s_cut` and the ridge on each slope's
/// diagonal, `q` the mean row's probabilities.
#[test]
fn the_priors_blocks_are_their_definition() {
    let kt = 3;
    let params = [0.4, -0.3, 0.2, -0.1, 0.5, 0.6, 0.0, 0.2, -0.7];
    let (mean, off, ridge) = ([0.8, -1.5], [0.2, -0.4, 0.1], [0.3, 0.7]);
    let prior = Prior {
        weight: 5.0,
        kappa: &[0.0, 0.0, 0.0],
        age: 1.0,
        mean: &mean,
        off: &off,
        ridge: &ridge,
    };
    let xt = [1.0, mean[0], mean[1]];
    let e: Vec<f64> = (0..3)
        .map(|c| {
            let z: f64 = (0..kt).map(|i| params[c * kt + i] * xt[i]).sum();
            (z + off[c]).exp()
        })
        .collect();
    let total: f64 = e.iter().sum();
    let mut blocks = vec![0.5; 3 * packed(kt)];
    prior.info_into(
        true,
        &params,
        kt,
        0.75,
        &mut Scratch::default(),
        &mut blocks,
    );
    for c in 0..3 {
        let q = e[c] / total;
        for i in 0..kt {
            for j in 0..=i {
                let mut want = 0.5 + 5.0 * q * (1.0 - q) * xt[i] * xt[j] / 0.75;
                if i == j && i > 0 {
                    want += ridge[i - 1];
                }
                let got = blocks[c * packed(kt) + at(i, j)];
                assert!(
                    (got - want).abs() < 1e-14,
                    "class {c} ({i}, {j}): {got} {want}"
                );
            }
        }
    }
}

/// `Σ_c e^{z_c}` shares, plainly.
fn shares(z: &[f64]) -> Vec<f64> {
    let e: Vec<f64> = z.iter().map(|v| v.exp()).collect();
    let total: f64 = e.iter().sum();
    e.iter().map(|v| v / total).collect()
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// A row's Fisher information times a direction, `w ((diag p − pp') ⊗ x̃x̃')
/// d`, added into what is there: block `(a, b)` is `p_a (1[a = b] − p_b)
/// x̃x̃'`.
#[test]
fn a_rows_information_times_a_direction_is_its_definition() {
    let (kt, nc) = (2, 3);
    let p = [0.2, 0.5, 0.3];
    let xt = [1.0, -1.7];
    let d = [0.4, -0.3, 1.1, 0.2, -0.6, 0.9];
    let mut out = vec![0.25; kt * nc];
    fisher_hv(&p, &xt, 3.0, &d, kt, &mut Vec::new(), &mut out);
    for a in 0..nc {
        for i in 0..kt {
            let mut want = 0.25;
            for b in 0..nc {
                let share = p[a] * (f64::from(u8::from(a == b)) - p[b]);
                want += 3.0 * share * xt[i] * dot(&xt, &d[b * kt..(b + 1) * kt]);
            }
            let got = out[a * kt + i];
            assert!((got - want).abs() < 1e-14, "class {a} {i}: {got} {want}");
        }
    }
}

/// The prior's log density is `Σ_c κ_c ln q_c − ½ a Σ ridge β²` over the
/// slopes, and its gradient `(κ_c − K q_c) x̄̃ − a ridge β_c`, added at
/// `scale`.
#[test]
fn the_priors_density_and_gradient_are_their_definitions() {
    let kt = 3;
    let params = [0.4, -0.3, 0.2, -0.1, 0.5, 0.6, 0.0, 0.2, -0.7];
    let (mean, off, ridge) = ([0.8, -1.5], [0.2, -0.4, 0.1], [0.3, 0.7]);
    let kappa = [0.5, 2.0, 1.25];
    let prior = Prior {
        weight: 5.0,
        kappa: &kappa,
        age: 0.4,
        mean: &mean,
        off: &off,
        ridge: &ridge,
    };
    let xt = [1.0, mean[0], mean[1]];
    let z: Vec<f64> = (0..3)
        .map(|c| dot(&params[c * kt..(c + 1) * kt], &xt) + off[c])
        .collect();
    let q = shares(&z);
    let mut want_log = dot(&kappa, &q.iter().map(|v| v.ln()).collect::<Vec<_>>());
    for c in 0..3 {
        for (i, &r) in ridge.iter().enumerate() {
            want_log -= 0.5 * 0.4 * r * params[c * kt + 1 + i].powi(2);
        }
    }
    let mut s = Scratch::default();
    let got = prior.log(true, &params, kt, &mut s);
    assert!((got - want_log).abs() < 1e-13, "{got} {want_log}");
    let mut g = vec![0.5; 3 * kt];
    prior.grad_into(true, &params, kt, 2.0, &mut s, &mut g);
    let total: f64 = kappa.iter().sum();
    for c in 0..3 {
        for i in 0..kt {
            let mut want = 0.5 + 2.0 * (kappa[c] - total * q[c]) * xt[i];
            if i > 0 {
                want -= 2.0 * 0.4 * ridge[i - 1] * params[c * kt + i];
            }
            let got = g[c * kt + i];
            assert!((got - want).abs() < 1e-13, "class {c} {i}: {got} {want}");
        }
    }
}

/// One row's step: its scores and their move, the mean row's and theirs, the
/// top-up, the class, weight, `g'Δ` and the rest of the curvature.
struct Step {
    z: [f64; 3],
    dz: [f64; 3],
    zb: [f64; 3],
    dzb: [f64; 3],
    kappa: [f64; 3],
    y: usize,
    w: f64,
    gd: f64,
    h0: f64,
}

impl Step {
    fn scale(&self) -> f64 {
        exact_scale(
            &self.z,
            &self.dz,
            self.y,
            self.w,
            &self.zb,
            &self.dzb,
            &self.kappa,
            self.gd,
            self.h0,
            &mut Scratch::default(),
        )
    }

    /// `ψ'(t) = g'Δ − w (p(t) − p(0))·dz − K (q(t) − q(0))·dzb − t h0`: the
    /// terms that do not move with `t` cancel on paper, so none is formed.
    fn slope(&self, t: f64) -> f64 {
        let moved = |z: &[f64; 3], d: &[f64; 3]| -> f64 {
            let at: Vec<f64> = z.iter().zip(d).map(|(a, b)| a + t * b).collect();
            dot(&shares(&at), d) - dot(&shares(z), d)
        };
        let total: f64 = self.kappa.iter().sum();
        self.gd
            - self.w * moved(&self.z, &self.dz)
            - total * moved(&self.zb, &self.dzb)
            - t * self.h0.max(0.0)
    }

    /// 1 where `ψ'(1) ≥ 0`, and otherwise its root by bisection.
    fn root(&self) -> f64 {
        if self.slope(1.0) >= 0.0 {
            return 1.0;
        }
        let (mut lo, mut hi) = (0.0, 1.0);
        for _ in 0..100 {
            let mid = 0.5 * (lo + hi);
            if self.slope(mid) >= 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    }
}

/// Seeded steps of the given lengths, row weights and `g'Δ` over the length
/// squared.
fn steps(n: usize, len: (f64, f64), w: (f64, f64), gd: (f64, f64)) -> impl Iterator<Item = Step> {
    let mut s = 7_u64;
    let mut u = move |(lo, hi): (f64, f64)| {
        s = s.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        lo + (hi - lo) * (s >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..n).map(move |case| {
        let scale = u(len);
        let held = case % 2 == 1;
        Step {
            z: std::array::from_fn(|_| u((-1.5, 1.5))),
            dz: std::array::from_fn(|_| scale * u((-1.0, 1.0))),
            zb: std::array::from_fn(|_| u((-1.0, 1.0))),
            dzb: std::array::from_fn(|_| scale * u((-1.0, 1.0))),
            kappa: std::array::from_fn(|_| if held { u((0.0, 0.6)) } else { 0.0 }),
            y: (u((0.0, 3.0)) as usize).min(2),
            w: u(w),
            gd: u(gd) * scale * scale,
            h0: scale * scale * u((-0.2, 1.0)),
        }
    })
}

/// The exact step is the root of `ψ'` in `(0, 1)`, and the whole step, to the
/// bit, where `ψ'` is still up at 1: with and without a top-up.
#[test]
fn the_exact_step_is_where_the_rows_and_top_ups_slope_ends() {
    let mut seen = [[0_usize; 2]; 2];
    for (case, step) in steps(3000, (0.1, 3.0), (0.3, 4.0), (0.01, 2.0)).enumerate() {
        let (got, want) = (step.scale(), step.root());
        if want == 1.0 {
            assert_eq!(got, 1.0, "case {case}");
        } else {
            assert!((got - want).abs() < 1e-8, "case {case}: {got} {want}");
        }
        seen[usize::from(want < 1.0)][case % 2] += 1;
    }
    assert!(seen.iter().flatten().all(|&n| n > 300), "{seen:?}");
}

/// A top-up far heavier than the row keeps its digits, also where one
/// class's mean row does not move along the step: the term `κ·dzb`, which
/// cancels from `ψ'`, is 0 here and costs none.
#[test]
fn a_heavy_top_up_keeps_the_steps_digits() {
    let step = Step {
        z: [0.0; 3],
        dz: [0.01, -0.01, 0.0],
        zb: [0.0; 3],
        dzb: [1e-5, 0.0, -1e-5],
        kappa: [1e10; 3],
        y: 0,
        w: 1.0,
        gd: 1.0,
        h0: 0.0,
    };
    let (got, want) = (step.scale(), step.root());
    assert!(want > 0.4 && want < 0.6, "{want}");
    assert!((got - want).abs() < 1e-8, "{got} {want}");
}

/// A root of about `2e-12` is found by the bracket's width, in a few
/// reads: `ψ'` there is all rounding, so its value alone would not stop the
/// search.
#[test]
fn a_root_at_the_brackets_width_stops_the_search() {
    let step = Step {
        z: [16.921837353223026, 18.835303067969818, -12.05433103526515],
        dz: [
            0.034197600831555444,
            0.04599689020740194,
            0.015512584236506958,
        ],
        zb: [0.0; 3],
        dzb: [0.0; 3],
        kappa: [0.0; 3],
        y: 1,
        w: 192_404.235_234_574_9,
        gd: 5.401759535279747e-12,
        h0: 2.522_004_597_861_641e-10,
    };
    EXACT_PASSES_TAKEN.set(0);
    let got = step.scale();
    let reads = EXACT_PASSES_TAKEN.get();
    assert!(got < 1e-11 && reads < 10, "{got:e} in {reads} reads");
}

/// Without a top-up the mean row is not read at all.
#[test]
fn a_step_without_a_top_up_reads_no_mean_row() {
    let mut s = Scratch::default();
    let t = exact_scale(
        &[0.1, -0.2, 0.4],
        &[1.0, -0.5, 0.2],
        1,
        1.0,
        &[0.3, 0.1, -0.2],
        &[0.5, -0.1, 0.2],
        &[0.0; 3],
        0.5,
        1.0,
        &mut s,
    );
    assert!(t > 0.0 && s.fo.is_empty(), "{t} {:?}", s.fo);
}

/// A direction that does not rise (`g'Δ` not a positive number) is taken
/// whole, also where the rest of the matrix has curvature along it
/// (`cost_tests.rs` holds it where there is none).
#[test]
fn a_direction_that_does_not_rise_is_taken_whole() {
    for gd in [-1.0, 0.0, f64::INFINITY, f64::NAN] {
        let step = Step {
            z: [0.1, -0.2, 0.4],
            dz: [1.0, -0.5, 0.2],
            zb: [0.0; 3],
            dzb: [0.0; 3],
            kappa: [0.0; 3],
            y: 1,
            w: 1.0,
            gd,
            h0: 2.0,
        };
        assert_eq!(step.scale(), 1.0, "{gd}");
    }
}

/// The root is found by regula falsi, which reads `ψ'` a few times where a
/// bisection to the same width reads it 40 times: over the steps here whose
/// root is inside (0, 1) it takes 5.9 reads a root, 9 the most.
#[test]
fn the_exact_steps_root_is_found_in_few_reads() {
    let (mut roots, mut all, mut most) = (0, 0, 0);
    for step in steps(3000, (0.1, 3.0), (0.3, 4.0), (0.01, 2.0)) {
        EXACT_PASSES_TAKEN.set(0);
        if step.scale() < 1.0 {
            let n = EXACT_PASSES_TAKEN.get();
            roots += 1;
            all += n;
            most = most.max(n);
        }
    }
    let mean = all as f64 / roots as f64;
    assert!(roots > 1000, "{roots}");
    assert!(
        mean < 7.0 && most < 15,
        "{mean} reads a root, {most} the most"
    );
}

/// A secant that underflows onto the bracket's low end is not read: the
/// bracket is halved instead. Here `ψ'(t) = g'Δ − t h0` has its root at
/// `1e-330`, under every double, and 40 halvings bring the bracket under
/// `1e-12`.
#[test]
fn a_root_under_every_double_is_halved_down_to_the_brackets_width() {
    let step = Step {
        z: [0.0; 3],
        dz: [0.0; 3],
        zb: [0.0; 3],
        dzb: [0.0; 3],
        kappa: [0.0; 3],
        y: 0,
        w: 1.0,
        gd: 1e-300,
        h0: 1e30,
    };
    EXACT_PASSES_TAKEN.set(0);
    let got = step.scale();
    assert_eq!(got, 2f64.powi(-40), "{got:e}");
    assert_eq!(EXACT_PASSES_TAKEN.get(), 40);
}
