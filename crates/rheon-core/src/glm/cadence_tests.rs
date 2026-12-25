//! `glm`'s solve cadence (docs/PLAN.md task 607): against its definition,
//! a longhand that scores each block at the held fit and solves by
//! `crate::oracle`'s LU, with and without decay and with the penalty fixed
//! and moving; the cadence's start, on both sides; rows of weight 0; saves
//! mid-period; the first period; and the refusals.

use super::tests::{cfg_of, stream_of};
use super::*;
use crate::oracle;

fn cadence(every: Option<f64>, lam: f64, standardize: Option<bool>) -> GlmCfg {
    GlmCfg {
        decay: Decay::Lam(lam),
        ridge: 1.5,
        standardize,
        solve_every: every,
        ..cfg_of(GlmFamily::Poisson, 2, 0)
    }
}

/// The definition, written longhand: per row `G ← λG + c x̃x̃'` and `e ← λe +
/// s x̃` at the held fit's `η`; on a due row the fit re-solved at the moved
/// penalty, `(G + P + H) β' = (G + P_last + H) β` (the intercept free of the
/// moved penalty, `H = R²/(R + G₀₀)` holding it), then `β'' = β' + (G +
/// P)⁻¹ e`, both by the LU on the full matrices.
struct Longhand {
    lam: f64,
    ridge: f64,
    raw: bool,
    g: Vec<f64>,
    e: Vec<f64>,
    w: f64,
    share: f64,
    sq: Vec<f64>,
    pen_last: Vec<f64>,
    beta: Vec<f64>,
}

impl Longhand {
    fn new(lam: f64, ridge: f64, raw: bool) -> Self {
        Self {
            lam,
            ridge,
            raw,
            g: vec![0.0; 9],
            e: vec![0.0; 3],
            w: 0.0,
            share: 1.0,
            sq: vec![0.0; 2],
            pen_last: vec![0.0; 3],
            beta: vec![0.0; 3],
        }
    }

    fn pen(&self) -> Vec<f64> {
        let mut p = vec![0.0; 3];
        for i in 0..2 {
            let s = self.sq[i];
            p[i + 1] = if self.raw || s.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
                self.ridge
            } else {
                self.ridge * s
            };
        }
        p
    }

    fn step(&mut self, fam: &Family, x: &[f64], y: f64, due: bool) {
        let z = [1.0, x[0], x[1]];
        let eta: f64 = z.iter().zip(&self.beta).map(|(a, b)| a * b).sum();
        let wk = fam.working(eta, y).unwrap();
        let lam = self.lam;
        for v in self.g.iter_mut().chain(self.e.iter_mut()) {
            *v *= lam;
        }
        if self.w > 0.0 || self.share < 1.0 {
            self.share *= lam;
        }
        self.w = lam * self.w + 1.0;
        for (q, xi) in self.sq.iter_mut().zip(x) {
            *q += (xi * xi - *q) / self.w;
        }
        for i in 0..3 {
            for j in 0..3 {
                self.g[i * 3 + j] += wk.w * z[i] * z[j];
            }
            self.e[i] += wk.score * z[i];
        }
        if !due {
            return;
        }
        let pen = self.pen();
        let hold = self.ridge * self.ridge / (self.ridge + self.g[0]);
        let moved: Vec<f64> = (0..3)
            .map(|i| {
                if i == 0 {
                    0.0
                } else {
                    (pen[i] - self.pen_last[i]) * self.beta[i] * self.share
                }
            })
            .collect();
        if moved.iter().any(|&v| v != 0.0) {
            let mut a = self.g.clone();
            a[0] += hold;
            for i in 1..3 {
                a[i * 4] += pen[i];
            }
            let d = oracle::solve(&a, &moved);
            for (b, v) in self.beta.iter_mut().zip(&d) {
                *b -= v;
            }
        }
        let mut a = self.g.clone();
        for i in 1..3 {
            a[i * 4] += pen[i];
        }
        let d = oracle::solve(&a, &self.e);
        for (b, v) in self.beta.iter_mut().zip(&d) {
            *b += v;
        }
        self.e = vec![0.0; 3];
        self.pen_last = pen;
    }
}

fn bare(c: GlmCfg) -> Glm {
    let mut m = Glm::new(c).unwrap().unlevelled();
    m.work.unguarded = true;
    m.work.first_order = true;
    m.work.no_share_solve = true;
    m.work.no_floor = true;
    // The longhand keeps each row's curvature where it put it.
    m.work.frozen_curvature = true;
    m
}

/// The model against the longhand after every row, to 1e-9 of the largest
/// coefficient: cadences of 3, 7 and 20 rows, with and without decay, the
/// penalty fixed (raw units) and moving (the mean square). Between solves
/// the coefficients do not move; on the row of one they do.
#[test]
fn the_cadence_is_its_definition() {
    let data = stream_of(GlmFamily::Poisson, 3, 400, 41);
    for every in [3u32, 7, 20] {
        for lam in [1.0, 0.995] {
            for standardize in [Some(false), None] {
                let c = cadence(Some(f64::from(every)), lam, standardize);
                let fam = c.family();
                let mut m = bare(c);
                let mut lh = Longhand::new(lam, 1.5, standardize == Some(false));
                for (t, (x, y)) in data.iter().enumerate() {
                    let row = t as u32 + 1;
                    let before = m.beta[0].clone();
                    m.step(x, &[Some(*y)], 1.0, 1.0);
                    let due = row.is_multiple_of(every);
                    lh.step(&fam, x, *y, due);
                    let size = lh.beta.iter().fold(1.0f64, |a, b| a.max(b.abs()));
                    for (g, w) in m.beta[0].iter().zip(&lh.beta) {
                        assert!(
                            (g - w).abs() <= 1e-9 * size,
                            "every {every}, lam {lam}, {standardize:?}, row {row}: {:?} against {:?}",
                            m.beta[0],
                            lh.beta
                        );
                    }
                    assert_eq!(m.beta[0] != before, due, "every {every}, row {row}");
                }
            }
        }
    }
}

/// Before a target's refit has run, its rows take the per-row path, the
/// coefficients moving on every row; from the row after it, the cadence
/// holds them. The refit's row is the switch: the row before it moves, the
/// rows after it do not until a solve.
#[test]
fn the_cadence_starts_once_the_refit_has_run() {
    let data = stream_of(GlmFamily::Poisson, 3, 120, 42);
    let c = GlmCfg {
        refit_rows: 40,
        solve_every: Some(25.0),
        ..cadence(None, 1.0, Some(true))
    };
    let mut m = Glm::new(c).unwrap();
    m.work.no_share_solve = true;
    let mut moved = Vec::new();
    let mut id_row = None;
    for (t, (x, y)) in data.iter().enumerate() {
        let before = m.beta[0].clone();
        m.step(x, &[Some(*y)], 1.0, 1.0);
        if id_row.is_none() && !m.waits(0) {
            id_row = Some(t);
        }
        moved.push(m.beta[0] != before);
        assert_eq!(m.on_cadence(0), t + 1 >= 40, "row {}", t + 1);
    }
    let start = id_row.expect("level identifies before the refit");
    assert!(
        moved[start + 1..39].iter().all(|&v| v),
        "the per-row path before the refit"
    );
    assert!(moved[39], "the refit's row");
    for (t, &v) in moved.iter().enumerate().skip(40) {
        assert_eq!(v, (t + 1).is_multiple_of(25), "row {}", t + 1);
    }
}

/// A row of weight 0 is no row of the cap and never solves: with rows of
/// weight 0 among them, the other rows' coefficients are those of the
/// stream without them, to the bit.
#[test]
fn rows_of_weight_zero_are_no_rows_of_the_cap() {
    let data = stream_of(GlmFamily::Poisson, 3, 200, 43);
    let c = GlmCfg {
        max_rows_between_solves: Some(6),
        ..cadence(Some(f64::INFINITY), 1.0, Some(true))
    };
    let (mut plain, mut gappy) = (bare(c.clone()), bare(c));
    for (t, (x, y)) in data.iter().enumerate() {
        plain.step(x, &[Some(*y)], 0.0, 1.0);
        if t % 4 == 1 {
            let before = gappy.beta.clone();
            gappy.step(x, &[Some(*y + 3.0)], 0.0, 0.0);
            assert_eq!(gappy.beta, before);
        }
        gappy.step(x, &[Some(*y)], 0.0, 1.0);
        assert_eq!(plain.beta, gappy.beta, "row {t}");
    }
}

/// A state saved anywhere in a period continues to the bit, the default
/// adaptive refit and the second-order term and guards on: the block's
/// steps, the last factor and penalty, the clock and the first period are
/// state. And each part of the schedule is checked on load.
#[test]
fn a_state_saved_mid_period_continues_to_the_bit() {
    let data = stream_of(GlmFamily::Poisson, 3, 300, 44);
    let c = GlmCfg {
        adaptive_refit: true,
        solve_every: Some(9.0),
        max_rows_between_solves: Some(7),
        ..cadence(None, 0.997, Some(true))
    };
    for at in [5usize, 70, 151] {
        let mut a = Glm::new(c.clone()).unwrap();
        a.set_first_period_by_share(true);
        for (x, y) in &data[..at] {
            a.step(x, &[Some(*y)], 1.0, 1.0);
        }
        let saved = rmp_serde::to_vec_named(&a.state()).unwrap();
        let mut b = Glm::restore(&rmp_serde::from_slice(&saved).unwrap()).unwrap();
        for (x, y) in &data[at..] {
            let (p, q) = (
                a.step(x, &[Some(*y)], 1.0, 1.0),
                b.step(x, &[Some(*y)], 1.0, 1.0),
            );
            assert_eq!(p.pred[0].to_bits(), q.pred[0].to_bits(), "saved at {at}");
        }
        assert_eq!(a.beta, b.beta);
        assert!(a.on_cadence(0));
        let mut bad = a.clone();
        bad.schedule = None;
        assert!(Glm::restore(&bad.state()).is_err());
        let mut bad = a.clone();
        if let Some(h) = bad.schedule.as_mut().unwrap().held[0].as_mut() {
            h.score.pop();
        }
        assert!(Glm::restore(&bad.state()).is_err());
    }
}

/// The first period solves by the weight's share as well (every row here,
/// rows of weight 1 and no decay), until the cadence's clock first reaches
/// `solve_every`; from there the cadence alone. Unmarked, the cadence alone.
#[test]
fn the_first_period_solves_by_the_weights_share() {
    let data = stream_of(GlmFamily::Poisson, 3, 130, 45);
    for marked in [true, false] {
        let mut m = bare(cadence(Some(40.0), 1.0, Some(false)));
        m.set_first_period_by_share(marked);
        let mut moved = Vec::new();
        for (t, (x, y)) in data.iter().enumerate() {
            let before = m.beta[0].clone();
            m.step(x, &[Some(*y)], 1.0, 1.0);
            if m.beta[0] != before {
                moved.push(t + 1);
            }
        }
        let want: Vec<usize> = if marked {
            (1..=40).chain([80, 120]).collect()
        } else {
            vec![40, 80, 120]
        };
        assert_eq!(moved, want, "marked {marked}");
    }
}

/// The inverse and power links, a row cap of 0 and a cadence that is not a
/// number are refused, naming the setting.
#[test]
fn the_cadence_is_checked() {
    let mut c = cadence(Some(5.0), 1.0, None);
    c.family = GlmFamily::Gamma;
    c.link = GlmLink::Inverse;
    c.refit_rows = 40;
    let e = Glm::new(c).unwrap_err();
    assert!(e.contains("solve_every") && e.contains("inverse"), "{e}");
    let mut c = cadence(Some(5.0), 1.0, None);
    c.max_rows_between_solves = Some(0);
    assert!(Glm::new(c).unwrap_err().contains("max_rows_between_solves"));
    let e = Glm::new(cadence(Some(f64::NAN), 1.0, None)).unwrap_err();
    assert!(e.contains("solve_every"), "{e}");
}

/// The block's information share brings a solve whatever the clock: with
/// `solve_every = inf`, a solve falls on the first row whose block's
/// leverages at the last solve's system, `Σ c x̃'(G + P)⁻¹x̃` by the LU, reach
/// 1/16, and on no row before it. Both sides of the line, over every solve
/// of the stream.
#[test]
fn the_blocks_information_share_brings_a_solve() {
    let data = stream_of(GlmFamily::Poisson, 3, 400, 46);
    let c = cadence(Some(f64::INFINITY), 1.0, Some(false));
    let fam = c.family();
    let mut m = Glm::new(c).unwrap().unlevelled();
    // The share read against the frozen sums' own (the curvature's re-read
    // moves `G` between solves).
    m.work.frozen_curvature = true;
    let (mut system, mut info, mut solves) = (None::<Vec<f64>>, 0.0, 0);
    for (t, (x, y)) in data.iter().enumerate() {
        let before = m.beta[0].clone();
        let z = [1.0, x[0], x[1]];
        let eta: f64 = z.iter().zip(&before).map(|(a, b)| a * b).sum();
        let w = fam.working(eta, *y).unwrap().w;
        m.step(x, &[Some(*y)], 1.0, 1.0);
        let moved = m.beta[0] != before;
        if let Some(a) = &system {
            let q: f64 = z
                .iter()
                .zip(&oracle::solve(a, &z))
                .map(|(u, v)| u * v)
                .sum();
            info += w * q;
            assert_eq!(
                moved,
                info >= 3.0 * cadence::SHARE_LINE,
                "row {}: {info}",
                t + 1
            );
        }
        if moved || system.is_none() {
            // The system the next block's leverages read: `G + P` as the
            // solve (or the join) left it, the intercept held where it was.
            let h = m.schedule.as_ref().unwrap().held[0].as_ref().unwrap();
            let mut a = vec![0.0; 9];
            for i in 0..3 {
                for j in 0..=i {
                    a[i * 3 + j] = m.gram[0][at(i, j)];
                    a[j * 3 + i] = m.gram[0][at(i, j)];
                }
                a[i * 4] += h.pen[i];
            }
            system = Some(a);
            info = 0.0;
            solves += usize::from(moved);
        }
    }
    assert!(solves >= 5, "{solves} solves");
}

/// The block's share of the information only brings a solve due, so one past
/// the largest double is due and no more: it is held at the largest, and a
/// state saved with it infinite loads. One below 0, or not a number,
/// is damage.
#[test]
fn an_information_share_past_the_doubles_is_held_and_loads() {
    let mut m = Glm::new(cadence(Some(1e9), 0.99, Some(true))).unwrap();
    m.work.no_share_solve = true;
    for (x, y) in &stream_of(GlmFamily::Poisson, 3, 120, 42) {
        m.step(x, &[Some(*y)], 1.0, 1.0);
    }
    let share = |m: &mut Glm, v: f64| {
        m.schedule.as_mut().unwrap().held[0].as_mut().unwrap().info = v;
    };
    for v in [f64::INFINITY, f64::MAX, 0.0] {
        share(&mut m, v);
        assert_eq!(Glm::restore(&m.state()).unwrap(), m, "{v}");
        m.step(&[0.1, 0.2], &[Some(1.0)], 0.0, 1.0);
        let held = m.schedule.as_ref().unwrap().held[0].as_ref().unwrap().info;
        assert!(held.is_finite() && held > 0.0, "{v}: {held}");
    }
    for v in [f64::NAN, -1.0] {
        share(&mut m, v);
        assert!(Glm::restore(&m.state()).is_err(), "{v}");
    }
}
