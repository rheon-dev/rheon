//! `solve_every` and `max_rows_between_solves` on the expectile model
//! (docs/PLAN.md task 607): left out, or at 0, every row solves, to the bit;
//! a cadence solves on the rows it comes due on, and the fit between them is
//! the last solve's. Held against a longhand recursion solved by
//! `crate::oracle`'s LU on the sums form, which shares no arithmetic with
//! the model's centred Cholesky; the window's solves against the exact
//! expectile fit of its rows by the same LU.

use super::tests::{cfg_of, stream_of};
use super::*;
use crate::oracle;

fn scheduled(k: usize, tau: f64, every: Option<f64>, cap: Option<u32>) -> ExpectileCfg {
    ExpectileCfg {
        solve_every: every,
        max_rows_between_solves: cap,
        ..cfg_of(k, tau)
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(u, v)| u * v).sum()
}

/// The one pass by its definition, solved only on the rows `due` names
/// and, before a target's first fit, on every row: `S = Σ v a`, the sums
/// `Σ v a z z'` and `Σ v a z y` decayed by `lam`, the side `a` judged at the
/// fit as last solved (1/2 before the first), and the solve `(Σ v a z z' +
/// r W D) β = Σ v a z y`, `W = Σ v` and `D` the slopes' diagonal of each
/// feature's spread about its mean at the raw weights. Returns each row's
/// prediction (NaN before the first fit).
struct Longhand {
    tau: f64,
    ridge: f64,
    lam: f64,
    g: Vec<f64>,
    b: Vec<f64>,
    w: f64,
    m1: Vec<f64>,
    m2: Vec<f64>,
    n: usize,
    /// The ridge in raw units (`standardize = false`).
    raw: bool,
    beta: Option<Vec<f64>>,
}

impl Longhand {
    fn new(k: usize, tau: f64, ridge: f64, lam: f64) -> Self {
        let p = k + 1;
        Self {
            tau,
            ridge,
            lam,
            g: vec![0.0; p * p],
            b: vec![0.0; p],
            w: 0.0,
            m1: vec![0.0; k],
            m2: vec![0.0; k],
            n: 0,
            raw: false,
            beta: None,
        }
    }

    fn step(&mut self, x: &[f64], y: f64, weight: f64, due: bool) -> f64 {
        let z: Vec<f64> = std::iter::once(1.0).chain(x.iter().copied()).collect();
        let p = z.len();
        let pred = self.beta.as_ref().map_or(f64::NAN, |b| dot(b, &z));
        let a = match &self.beta {
            Some(b) => side_weight(y - dot(b, &z), self.tau),
            None => 0.5,
        };
        let lam = self.lam;
        for v in self.g.iter_mut().chain(self.b.iter_mut()) {
            *v *= lam;
        }
        for v in self.m1.iter_mut().chain(self.m2.iter_mut()) {
            *v *= lam;
        }
        self.w = lam * self.w + weight;
        let c = weight * a;
        for i in 0..p {
            for j in 0..p {
                self.g[i * p + j] += c * z[i] * z[j];
            }
            self.b[i] += c * z[i] * y;
        }
        for (i, xi) in x.iter().enumerate() {
            self.m1[i] += weight * xi;
            self.m2[i] += weight * xi * xi;
        }
        self.n += 1;
        // At a ridge of 0 the model waits for a row per coefficient.
        let determined = self.ridge > 0.0 || self.n >= p;
        if determined && (due || self.beta.is_none()) {
            let mut a = self.g.clone();
            for i in 0..x.len() {
                let mean = self.m1[i] / self.w;
                let spread = self.m2[i] / self.w - mean * mean;
                let s = if spread > 0.0 && !self.raw {
                    spread
                } else {
                    1.0
                };
                a[(i + 1) * p + i + 1] += self.ridge * self.w * s;
            }
            self.beta = Some(oracle::solve(&a, &self.b));
        }
        pred
    }
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a.is_nan() && b.is_nan()) || (a - b).abs() <= tol * (1.0 + b.abs())
}

/// Left out, at 0 and below, the model solves on every row: the same
/// predictions and coefficients to the bit, a row cap beside 0 changing
/// nothing, and the state of a spec without a cadence writes no schedule.
#[test]
fn no_cadence_and_zero_solve_on_every_row_to_the_bit() {
    let data = stream_of(3, 300, 71);
    for (ridge, lam) in [(1e-6, 1.0), (0.3, 0.99), (0.0, 0.995)] {
        let base = ExpectileCfg {
            ridge,
            decay: Decay::Lam(lam),
            ..cfg_of(3, 0.8)
        };
        let mut reference = Expectile::new(base.clone()).unwrap();
        let mut others: Vec<Expectile> =
            [(Some(0.0), None), (Some(-3.0), None), (Some(0.0), Some(7))]
                .into_iter()
                .map(|(e, c)| {
                    Expectile::new(ExpectileCfg {
                        solve_every: e,
                        max_rows_between_solves: c,
                        ..base.clone()
                    })
                    .unwrap()
                })
                .collect();
        assert!(reference.schedule.is_none());
        assert!(others.iter().all(|m| m.schedule.is_none()));
        for (x, y) in &data {
            let want = reference.step(x, &[Some(*y)], 1.0, 1.0);
            for m in &mut others {
                let got = m.step(x, &[Some(*y)], 1.0, 1.0);
                assert_eq!(got.pred[0].to_bits(), want.pred[0].to_bits());
                assert_eq!(m.beta, reference.beta);
            }
        }
        let bytes = rmp_serde::to_vec_named(&reference.state()).unwrap();
        let text = String::from_utf8_lossy(&bytes);
        assert!(!text.contains("schedule") && !text.contains("solve_every"));
    }
}

/// `solve_every = k` on a clock of one unit a row is the one pass solved
/// every `k` rows (and on each row before the first fit), its sides
/// judged at the last solve's fit: the longhand recursion's predictions to
/// 1e-9, at `k` from 2 to 9, with and without decay and a ridge. Each
/// row's coefficients move only on the rows the cadence names: on the
/// `k`-th row since the last solve and not on the row before it.
#[test]
fn a_cadence_of_k_rows_is_the_solve_every_k_rows() {
    let data = stream_of(2, 400, 72);
    for every in [2u32, 5, 9] {
        for (ridge, lam) in [(0.3, 1.0), (1e-6, 0.99), (0.05, 0.995)] {
            let c = ExpectileCfg {
                ridge,
                decay: Decay::Lam(lam),
                ..scheduled(2, 0.85, Some(f64::from(every)), None)
            };
            let mut m = Expectile::new(c).unwrap();
            let mut oracle = Longhand::new(2, 0.85, ridge, lam);
            for (t, (x, y)) in data.iter().enumerate() {
                let row = t as u32 + 1;
                let before = m.beta[0].clone();
                let due = row.is_multiple_of(every);
                let got = m.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
                let want = oracle.step(x, *y, 1.0, due);
                assert!(
                    close(got, want, 1e-9),
                    "every {every}, ridge {ridge}, lam {lam}, row {row}: {got} against {want}"
                );
                if row > 1 {
                    assert_eq!(m.beta[0] != before, due, "every {every}, row {row}");
                }
            }
        }
    }
}

/// `max_rows_between_solves = n` beside `solve_every = inf` solves every
/// `n` rows with weight, and a row of weight 0 is no row of it: a stream
/// with rows of weight 0 among its rows predicts its other rows as the
/// stream without them does, to the bit, and a solve that would have come
/// due on one waits for the next row with weight.
#[test]
fn the_row_cap_counts_rows_with_weight() {
    let data = stream_of(2, 240, 73);
    for cap in [1u32, 3, 8] {
        let c = scheduled(2, 0.7, Some(f64::INFINITY), Some(cap));
        let mut plain = Expectile::new(c.clone()).unwrap();
        let mut gappy = Expectile::new(c).unwrap();
        let mut oracle = Longhand::new(2, 0.7, 0.0, 1.0);
        for (t, (x, y)) in data.iter().enumerate() {
            let row = t as u32 + 1;
            let want = plain.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
            let longhand = oracle.step(x, *y, 1.0, row.is_multiple_of(cap));
            assert!(close(want, longhand, 1e-9), "cap {cap}, row {row}");
            if t % 3 == 1 {
                let before = gappy.beta.clone();
                gappy.step(x, &[Some(*y + 5.0)], 1.0, 0.0);
                assert_eq!(gappy.beta, before, "a row of weight 0 solved");
            }
            let got = gappy.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
            assert_eq!(got.to_bits(), want.to_bits(), "cap {cap}, row {row}");
        }
    }
}

/// A cadence in its first period also solves once the weight learned since
/// the last solve reaches `ln 2 / 50` of the fit's weight
/// ([`crate::since::FirstPeriod`]): with rows of weight 1 and no decay
/// that is every row until the period ends, on the row the cadence's clock
/// first reaches `solve_every` since the model's start; from there the
/// cadence alone solves, on the rows the same cadence from the start
/// reaches. Without the mark, the cadence alone from the first row.
#[test]
fn the_first_period_solves_by_the_weights_share() {
    let data = stream_of(2, 260, 74);
    for marked in [true, false] {
        let mut m = Expectile::new(ExpectileCfg {
            ridge: 0.1,
            ..scheduled(2, 0.8, Some(50.0), None)
        })
        .unwrap();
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
            (1..=50).chain([100, 150, 200, 250]).collect()
        } else {
            [1, 50, 100, 150, 200, 250].to_vec()
        };
        assert_eq!(moved, want, "first period marked: {marked}");
        assert!(!m.schedule.as_ref().unwrap().first_period);
    }
    // A cadence of `inf` or of 0 has no first period to wait out.
    for every in [0.0, f64::INFINITY] {
        let mut m = Expectile::new(scheduled(2, 0.8, Some(every), None)).unwrap();
        m.set_first_period_by_share(true);
        assert!(m.schedule.as_ref().is_none_or(|s| !s.first_period));
    }
}

/// A window under a cadence is refit on the rows it comes due on alone,
/// and its fit there is the exact expectile regression of the rows it
/// holds (the LU's fixed point): the coefficients do not move on the row
/// before a solve, and are the window's fit on the row of one.
#[test]
fn a_window_refits_on_the_cadence() {
    let k = 2;
    let data = stream_of(k, 160, 75);
    let mut c = scheduled(k, 0.75, Some(10.0), None);
    c.window_rows = Some(40);
    let mut m = Expectile::new(c).unwrap();
    for (t, (x, y)) in data.iter().enumerate() {
        let row = t + 1;
        let before = m.beta[0].clone();
        m.step(x, &[Some(*y)], 1.0, 1.0);
        let due = row.is_multiple_of(10);
        if row > k + 1 {
            assert_eq!(m.beta[0] != before, due, "row {row}");
        }
        if due {
            let lo = row.saturating_sub(40);
            let rows: Vec<_> = data[lo..row]
                .iter()
                .map(|(x, y)| {
                    (
                        std::iter::once(1.0).chain(x.iter().copied()).collect(),
                        *y,
                        1.0,
                    )
                })
                .collect();
            let want = super::tests::lu_expectile_of(&rows, 0.75);
            for (g, w) in m.beta[0].iter().zip(&want) {
                assert!(close(*g, *w, 1e-9), "row {row}: {g} against {w}");
            }
        }
    }
}

/// A state saved anywhere in a cadence's period continues to the bit: the
/// clock since the last solve, the rows and weight since it, the first
/// period's mark and which targets wait for the next solve are state.
/// Two targets, one of them null on a share of the rows.
#[test]
fn a_state_saved_mid_period_continues_to_the_bit() {
    let data = stream_of(2, 200, 76);
    for (every, cap, window) in [
        (Some(7.0), None, None),
        (Some(40.0), Some(6), None),
        (Some(5.0), None, Some(30)),
    ] {
        let mut c = ExpectileCfg {
            n_targets: 2,
            ..scheduled(2, 0.6, every, cap)
        };
        if window.is_some() {
            c.window_rows = window;
        } else {
            c.decay = Decay::Lam(0.99);
            c.ridge = 0.1;
        }
        for at in [3usize, 23, 61] {
            let mut a = Expectile::new(c.clone()).unwrap();
            a.set_first_period_by_share(true);
            let ys = |t: usize, y: f64| [Some(y), (!t.is_multiple_of(4)).then_some(-y)];
            for (t, (x, y)) in data[..at].iter().enumerate() {
                a.step(x, &ys(t, *y), 1.0, 1.0);
            }
            let saved = rmp_serde::to_vec_named(&a.state()).unwrap();
            let mut b = Expectile::restore(&rmp_serde::from_slice(&saved).unwrap()).unwrap();
            assert!(b.schedule.is_some());
            for (t, (x, y)) in data[at..].iter().enumerate() {
                let t = t + at;
                let (p, q) = (
                    a.step(x, &ys(t, *y), 1.0, 1.0),
                    b.step(x, &ys(t, *y), 1.0, 1.0),
                );
                for (u, v) in p.pred.iter().zip(&q.pred) {
                    assert_eq!(u.to_bits(), v.to_bits(), "saved at {at}, row {t}");
                }
            }
            assert_eq!(a.beta, b.beta);
        }
    }
}

/// The cadence is checked as the settings are: a row cap of 0 and a
/// cadence that is not a number are refused, naming the setting; a state
/// whose schedule does not match its settings is refused, never read.
#[test]
fn the_cadence_is_checked() {
    let e = Expectile::new(scheduled(2, 0.8, Some(5.0), Some(0))).unwrap_err();
    assert!(e.contains("max_rows_between_solves"), "{e}");
    let e = Expectile::new(scheduled(2, 0.8, Some(f64::NAN), None)).unwrap_err();
    assert!(e.contains("solve_every"), "{e}");
    let mut m = Expectile::new(scheduled(2, 0.8, Some(5.0), None)).unwrap();
    for (x, y) in stream_of(2, 12, 77) {
        m.step(&x, &[Some(y)], 1.0, 1.0);
    }
    let mut bad = m.clone();
    bad.schedule = None;
    assert!(Expectile::restore(&bad.state()).is_err());
    let mut bad = m.clone();
    bad.schedule.as_mut().unwrap().stale.push(true);
    assert!(Expectile::restore(&bad.state()).is_err());
    let mut bad = m.clone();
    bad.schedule.as_mut().unwrap().weight = -1.0;
    assert!(Expectile::restore(&bad.state()).is_err());
    let mut bad = Expectile::new(cfg_of(2, 0.8)).unwrap();
    bad.schedule = Some(Schedule::new(1));
    assert!(Expectile::restore(&bad.state()).is_err());
}

/// The first rows' refit runs on the row it comes due on whatever the
/// cadence, and lands on the exact fit of its rows: the same fit to 1e-12
/// as the refit of a model that solves every row, its one pass before it
/// notwithstanding; the cadence's next solve then reads the sums it rebuilt.
#[test]
fn the_refit_runs_under_a_cadence() {
    let data = stream_of(2, 120, 78);
    let mut every_row = cfg_of(2, 0.9);
    every_row.refit_rows = 60;
    let mut cadence = every_row.clone();
    cadence.solve_every = Some(25.0);
    let (mut a, mut b) = (
        Expectile::new(every_row).unwrap(),
        Expectile::new(cadence).unwrap(),
    );
    for (t, (x, y)) in data.iter().enumerate() {
        a.step(x, &[Some(*y)], 1.0, 1.0);
        b.step(x, &[Some(*y)], 1.0, 1.0);
        if t + 1 == 60 {
            assert!(a.refit[0].done && b.refit[0].done);
            for (u, v) in a.beta[0].iter().zip(&b.beta[0]) {
                assert!(close(*u, *v, 1e-12), "{u} against {v}");
            }
            assert!(!b.schedule.as_ref().unwrap().stale[0]);
        }
    }
}

/// Under `standardize = false` each slope's penalty is `r W` in its
/// feature's raw squared units: the longhand recursion with that penalty,
/// solved on every row and on a cadence, to 1e-9; and no feature moments
/// are kept, since nothing reads them.
#[test]
fn unstandardized_the_ridge_is_in_raw_units() {
    let data: Vec<(Vec<f64>, f64)> = stream_of(2, 300, 79)
        .into_iter()
        .map(|(x, y)| (vec![x[0] * 30.0, x[1] * 0.02 + 5.0], y))
        .collect();
    for every in [None, Some(4.0)] {
        let c = ExpectileCfg {
            ridge: 0.2,
            decay: Decay::Lam(0.995),
            standardize: false,
            ..scheduled(2, 0.7, every, None)
        };
        let mut m = Expectile::new(c).unwrap();
        assert!(m.raw_moments.is_empty());
        let mut oracle = Longhand::new(2, 0.7, 0.2, 0.995);
        oracle.raw = true;
        let mut scaled = Longhand::new(2, 0.7, 0.2, 0.995);
        let mut apart = 0usize;
        for (t, (x, y)) in data.iter().enumerate() {
            let row = t as u32 + 1;
            let due = every.is_none_or(|e| row.is_multiple_of(e as u32));
            let got = m.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
            let want = oracle.step(x, *y, 1.0, due);
            let other = scaled.step(x, *y, 1.0, due);
            assert!(
                close(got, want, 1e-9),
                "every {every:?}, row {row}: {got} against {want}"
            );
            apart += usize::from(!close(got, other, 1e-6));
        }
        assert!(
            apart > 200,
            "the raw ridge is the scaled one on {apart} rows apart of 300"
        );
    }
}
