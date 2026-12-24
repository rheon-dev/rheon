//! What `quantile` serves while its rows are least-squares rows
//! ([`Robust::serving`]): the fit plus the level of its own out-of-sample
//! residuals, from the row its least-squares fit is known to within its
//! noise.

use super::*;
use crate::OnlineModel;

const TAU: f64 = 0.8;

fn cfg(half_life: f64, refit_rows: u32) -> RobustCfg {
    RobustCfg {
        n_features: 2,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(half_life),
        loss: RobustLoss::Quantile { tau: TAU },
        ridge: 1e-3,
        standardize: false,
        min_weight: 0.0,
        solve_every: 0.0,
        max_rows_between_solves: 1,
        solve_share: None,
        quantile_eps: 0.2,
        huber_scale: HuberScale::Mad,
        huber_scale_decay: None,
        feature_sets: Vec::new(),
        ridge_scale: false,
        emit_scale: false,
        refit_rows,
        mad_anchor: true,
        min_weight_holds_learning: false,
        refit_clock: None,
        max_state_bytes: None,
        norm: crate::HuberNorm::Huber,
    }
}

struct Row {
    x: [f64; 2],
    y: Vec<Option<f64>>,
    d: f64,
    w: f64,
}

/// `y = 1 + 2x₀ − x₁` plus a skewed noise, an exponential's, and where two
/// targets are asked the second `−3 + x₁` plus a normal-like one, null on a
/// third of the rows. `uneven`: weights over a factor of nine, one row in
/// eleven of weight 0, and clock steps of 0.5 to 1.5 with a gap of 6 now and
/// then.
fn stream(n: usize, seed: u64, targets: usize, uneven: bool) -> Vec<Row> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut u = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    (0..n)
        .map(|i| {
            let x = [2.0 * u() - 1.0, 3.0 * u()];
            let mut y = vec![Some(1.0 + 2.0 * x[0] - x[1] - u().ln())];
            let sum: f64 = (0..6).map(|_| u()).sum();
            if targets == 2 {
                y.push((i % 3 != 1).then_some(-3.0 + x[1] + sum - 3.0));
            }
            let (w, d) = if uneven {
                let w = if i % 11 == 5 { 0.0 } else { 0.25 + 2.0 * u() };
                (w, if i % 23 == 9 { 6.0 } else { 0.5 + u() })
            } else {
                (1.0, 1.0)
            };
            Row { x, y, d, w }
        })
        .collect()
}

/// One target's stream by the definitions, sharing nothing with the model:
/// its rows kept whole, every fit solved afresh by `crate::oracle`'s LU.
struct Oracle {
    cfg: RobustCfg,
    j: usize,
    /// Features with the intercept's column, target, weight decayed to now,
    /// and the out-of-sample residual.
    rows: Vec<(Vec<f64>, f64, f64, f64)>,
}

/// A sketch bucket's relative width.
const BUCKET: f64 = 0.021_897_148_654_116_7;

/// What a row of the oracle's reads: the least-squares prediction, the
/// residuals' quantile, the values between which a sketch of them reads it,
/// and Kish's size of the rows. A sketch reads the values of one bucket as one
/// value at their joint midpoint, so it may read as far as the next value
/// more than a bucket past either neighbour of the quantile's place.
struct Read {
    fit: f64,
    level: f64,
    around: (f64, f64),
    kish: f64,
}

impl Oracle {
    fn z(&self, x: &[f64; 2]) -> Vec<f64> {
        let one = self.cfg.fit_intercept.then_some(1.0);
        one.into_iter().chain(x.iter().copied()).collect()
    }

    /// Weighted least squares at `W · ridge` on the slopes, under
    /// `standardize` times each feature's weighted variance, through the
    /// origin its second moment.
    fn fit(&self, x: &[f64; 2]) -> f64 {
        let k = self.z(x).len();
        let (mut a, mut b) = (vec![0.0; k * k], vec![0.0; k]);
        let total: f64 = self.rows.iter().map(|r| r.2).sum();
        for (z, y, w, _) in &self.rows {
            for p in 0..k {
                for q in 0..k {
                    a[p * k + q] += w * z[p] * z[q];
                }
                b[p] += w * z[p] * y;
            }
        }
        for p in usize::from(self.cfg.fit_intercept)..k {
            let var = if self.cfg.standardize {
                let mean = if self.cfg.fit_intercept {
                    self.rows.iter().map(|r| r.2 * r.0[p]).sum::<f64>() / total
                } else {
                    0.0
                };
                let sq = |r: &(Vec<f64>, f64, f64, f64)| r.2 * (r.0[p] - mean).powi(2);
                self.rows.iter().map(sq).sum::<f64>() / total
            } else {
                1.0
            };
            a[p * k + p] += total * self.cfg.ridge * var;
        }
        let beta = crate::oracle::solve(&a, &b);
        self.z(x).iter().zip(&beta).map(|(z, b)| z * b).sum()
    }

    fn read(&self, x: &[f64; 2]) -> Option<Read> {
        let mut e: Vec<(f64, f64)> = self.rows.iter().map(|r| (r.3, r.2)).collect();
        e.retain(|r| r.0.is_finite() && r.1 > 0.0);
        if e.is_empty() {
            return None;
        }
        e.sort_by(|a, b| a.0.total_cmp(&b.0));
        let RobustLoss::Quantile { tau } = self.cfg.loss else {
            unreachable!()
        };
        let target = tau * e.iter().map(|r| r.1).sum::<f64>();
        let mut cum = 0.0;
        let mids: Vec<f64> = e
            .iter()
            .map(|r| {
                cum += r.1;
                cum - r.1 / 2.0
            })
            .collect();
        let over = mids.iter().filter(|&&m| m < target).count();
        let last = e.len() - 1;
        let level = if over == 0 {
            e[0].0
        } else if over > last {
            e[last].0
        } else {
            let share = (target - mids[over - 1]) / (mids[over] - mids[over - 1]);
            e[over - 1].0 * (1.0 - share) + e[over].0 * share
        };
        let (s1, s2) = self
            .rows
            .iter()
            .fold((0.0, 0.0), |(a, b), r| (a + r.2, b + r.2 * r.2));
        Some(Read {
            fit: self.fit(x),
            level,
            around: {
                let (a, b) = (e[over.saturating_sub(1)].0, e[over.min(last)].0);
                let past = |r: &&(f64, f64)| r.0 > b + BUCKET * b.abs();
                let short = |r: &&(f64, f64)| r.0 < a - BUCKET * a.abs();
                (
                    e.iter().rev().find(short).map_or(e[0].0, |r| r.0),
                    e.iter().find(past).map_or(e[last].0, |r| r.0),
                )
            },
            kish: s1 * s1 / s2,
        })
    }

    /// Age by the row's clock and learn it, its prediction `fit`.
    fn learn(&mut self, row: &Row, fit: f64) {
        let Decay::Halflife(h) = self.cfg.decay else {
            unreachable!()
        };
        let lam = 0.5f64.powf(row.d / h);
        self.rows.iter_mut().for_each(|r| r.2 *= lam);
        if let (Some(y), true) = (row.y[self.j], row.w > 0.0) {
            self.rows.push((self.z(&row.x), y, row.w, y - fit));
        }
    }
}

/// `leans`' edge solved for the rows: `own + s n/(n − k − 1) = n`.
fn edge(k: usize, intercept: bool) -> f64 {
    let (own, s) = if intercept {
        (1.0, k as f64 - 1.0)
    } else {
        (0.0, k as f64)
    };
    // n² − (k + 1 + own + s) n + own (k + 1) = 0
    let b = k as f64 + 1.0 + own + s;
    (b + (b * b - 4.0 * own * (k as f64 + 1.0)).sqrt()) / 2.0
}

/// Under a half-life whose decayed count never reaches two rows a
/// coefficient every row is a least-squares row, and the prediction served is
/// decayed least squares plus the midpoint quantile of its own out-of-sample
/// residuals, by the definitions: exactly while the refit's buffer holds
/// them, and within a bucket of the sketch after. It is served where Kish's
/// size of the target's rows passes the edge, and withheld with a reason
/// before.
#[test]
fn a_least_squares_row_is_served_at_the_quantile_of_its_residuals() {
    // (intercept, standardize, uneven weights and clock, refit rows)
    let mut cases = Vec::new();
    for intercept in [true, false] {
        for standardize in [true, false] {
            for uneven in [true, false] {
                for refit in [0, 100_000] {
                    cases.push((intercept, standardize, uneven, refit));
                }
            }
        }
    }
    assert!((BUCKET - (2f64.powf(1.0 / 32.0) - 1.0)).abs() < 1e-15);
    for (intercept, standardize, uneven, refit) in cases {
        let what = format!("{intercept} {standardize} {uneven} {refit}");
        let mut c = cfg(4.0, refit);
        c.n_targets = 2;
        c.fit_intercept = intercept;
        c.standardize = standardize;
        let k = 2 + usize::from(intercept);
        // Short enough that no run of close rows takes the count past the
        // edge: every row is a least-squares row, as the loop checks.
        let half_life = match (intercept, uneven) {
            (true, false) => 4.0,
            (true, true) => 3.0,
            (false, _) => 2.0,
        };
        c.decay = Decay::Halflife(half_life);
        let mut m = Robust::new(c.clone()).unwrap();
        let mut oracles = [0, 1].map(|j| Oracle {
            cfg: c.clone(),
            j,
            rows: Vec::new(),
        });
        let (mut served, mut withheld, mut near) = (0, 0, 0);
        for (i, row) in stream(300, 17, 2, uneven).iter().enumerate() {
            let lam = 0.5f64.powf(row.d / half_life);
            assert!(
                (0..2).all(|j| !m.row_read(j, lam).newton),
                "{what}: row {i}"
            );
            let out = m.step(&row.x, &row.y, row.d, row.w);
            let mut short = false;
            for (j, o) in oracles.iter_mut().enumerate() {
                let what = format!("{what}: row {i} target {j}");
                let read = o.read(&row.x);
                let fit = read.as_ref().map_or(f64::NAN, |r| r.fit);
                // A target predicts, and has a residual, from the row after
                // its first row a coefficient.
                let own = if o.rows.len() < k {
                    f64::NAN
                } else {
                    o.fit(&row.x)
                };
                let kept = read.filter(|r| {
                    let past = r.kish - edge(k, intercept);
                    assert!(past.abs() > 1e-9, "{what}: on the edge");
                    past > 0.0
                });
                match kept {
                    None => {
                        assert!(out.pred[j].is_nan(), "{what}: {}", out.pred[j]);
                        short |= !own.is_nan();
                        withheld += 1;
                    }
                    Some(r) if refit > 0 => {
                        let want = fit + r.level;
                        assert!(
                            (out.pred[j] - want).abs() <= 1e-8 * (1.0 + want.abs()),
                            "{what}: {} for {want}",
                            out.pred[j]
                        );
                        served += 1;
                    }
                    Some(r) => {
                        let level = out.pred[j] - fit;
                        let wide = BUCKET * r.around.0.abs().max(r.around.1.abs());
                        assert!(
                            r.around.0 - wide <= level && level <= r.around.1 + wide,
                            "{what}: {level} outside {:?}",
                            r.around
                        );
                        near += usize::from((level - r.level).abs() <= 2.0 * wide);
                        served += 1;
                    }
                }
                o.learn(row, own);
            }
            let reason = if short {
                crate::Reason::NotIdentified
            } else {
                crate::Reason::None
            };
            assert_eq!(out.withheld, reason, "{what}: row {i}");
        }
        assert!(served > 60 && withheld > 5, "{what}: {served} {withheld}");
        assert!(
            refit > 0 || near * 10 > served * 9,
            "{what}: {near} of {served}"
        );
    }
}

/// `predict` reads what `step` serves, to the bit: on every row of a stream
/// that passes from withheld through the level to the quantile steps, with
/// nulls, zero weights and clock gaps, before and after a save and a load,
/// and on a model past its memory cap, whose rows teach nothing.
#[test]
fn predict_and_a_loaded_state_serve_what_the_step_does() {
    for (half_life, refit) in [
        (4.0, 0),
        (4.0, 60),
        (25.0, 0),
        (25.0, 40),
        (f64::INFINITY, 0),
    ] {
        let mut c = cfg(half_life, refit);
        c.n_targets = 2;
        let mut m = Robust::new(c).unwrap();
        for (i, row) in stream(160, 5, 2, true).iter().enumerate() {
            let what = format!("half-life {half_life} refit {refit} row {i}");
            let loaded = Robust::restore(&m.state()).unwrap();
            let read = m.predict(&row.x, row.d);
            let back = loaded.predict(&row.x, row.d);
            let mut capped = m.clone();
            capped.over = Some(1);
            let over = capped.step(&row.x, &row.y, row.d, row.w);
            let out = m.step(&row.x, &row.y, row.d, row.w);
            for other in [&read, &back, &over] {
                for (a, b) in out.pred.iter().zip(&other.pred) {
                    assert_eq!(a.to_bits(), b.to_bits(), "{what}");
                }
                assert_eq!(out.withheld, other.withheld, "{what}");
            }
        }
    }
}

/// The two edges, at three coefficients: the level is served from the first
/// row whose Kish size reaches the edge, and the fit as it is from the row
/// after the first quantile step, which is the first row whose decayed count
/// reaches it with a row a coefficient in the band. Neither comes a row
/// sooner. Under a half-life of 12 the level starts on row 7 and the steps on
/// row 9; with no decay the two sizes are one, the count of rows, and the
/// row of the first step alone is served at the level.
#[test]
fn each_edge_is_crossed_on_its_row() {
    let e = edge(3, true);
    assert!((e - (7.0 + 33f64.sqrt()) / 2.0).abs() < 1e-12);
    for half_life in [6.0, 12.0, f64::INFINITY] {
        let lam = 0.5f64.powf(1.0 / half_life);
        let mut m = Robust::new(cfg(half_life, 0)).unwrap();
        let mut skipped = 0;
        let (mut levels, mut fits, mut stepped, mut near) = (0, 0, false, false);
        for (i, row) in stream(120, 23, 1, false).iter().enumerate() {
            let what = format!("half-life {half_life} row {i}");
            let own = m.coefficients().map(|b| {
                let b = &b[0];
                b[0] + b[1] * row.x[0] + b[2] * row.x[1]
            });
            let band = m.wband[0] * lam;
            let out = m.step(&row.x, &row.y, 1.0, 1.0);
            let v: Vec<f64> = (1..=i).map(|a| lam.powi(a as i32)).collect();
            let (s1, s2): (f64, f64) = (v.iter().sum(), v.iter().map(|v| v * v).sum());
            let kish = s1 * s1 / s2;
            let newton = s1 >= e && band * kish / s1 >= 3.0;
            // The sums say what the last row's band held to within that row.
            let close = std::mem::replace(
                &mut near,
                s1 >= e && (band * kish / s1 - 3.0).abs() <= kish / s1,
            );
            let own = own.unwrap_or(f64::NAN);
            // The row before this one: what the fit in hand is of.
            let newton = std::mem::replace(&mut stepped, newton);
            if close {
                skipped += 1;
            } else if i == 0 || (!newton && kish < e) {
                assert!(out.pred[0].is_nan(), "{what}");
            } else if newton {
                assert!(
                    (out.pred[0] - own).abs() <= 1e-12 * (1.0 + own.abs()),
                    "{what}"
                );
                fits += 1;
            } else {
                assert!((out.pred[0] - own).abs() > 1e-6, "{what}");
                levels += 1;
            }
        }
        let (want_levels, want_fits) = match half_life {
            6.0 => (levels >= 5, fits > 40),
            12.0 => (levels >= 2, fits > 80),
            _ => (levels == 1, fits > 80),
        };
        assert!(want_levels && want_fits, "{half_life}: {levels} {fits}");
        assert!(
            skipped < if half_life.is_finite() { 40 } else { 1 },
            "{half_life}: {skipped}"
        );
    }
}

/// The coefficients reported are those the next row is served with, the level
/// in the intercept, on every row of a stream that settles on either side of
/// the edge. Through the origin they are the fit's own.
#[test]
fn the_coefficients_reported_give_the_next_rows_prediction() {
    for (half_life, refit) in [(4.0, 0), (4.0, 1000), (12.0, 0)] {
        let mut m = Robust::new(cfg(half_life, refit)).unwrap();
        let mut moved = 0;
        for (i, row) in stream(200, 31, 1, false).iter().enumerate() {
            let mut b = [f64::NAN; 3];
            let have = m.served_row_into(0, &mut b);
            assert_eq!(have, m.coefficients().is_some());
            assert!(
                !m.served_row_into(0, &mut [0.0; 2]),
                "a row of another length"
            );
            assert!(
                !m.served_row_into(1, &mut b.clone()),
                "a slot past the last"
            );
            if have {
                let own = &m.coefficients().unwrap()[0];
                assert_eq!(b[1..], own[1..], "the slopes are the fit's");
                moved += usize::from(b[0] != own[0]);
            }
            let p = m.step(&row.x, &row.y, 1.0, 1.0).pred[0];
            if p.is_finite() {
                let want = b[0] + b[1] * row.x[0] + b[2] * row.x[1];
                assert!(
                    (p - want).abs() <= 1e-12 * (1.0 + want.abs()),
                    "half-life {half_life} row {i}: {p} against {want}"
                );
            }
        }
        assert!(moved > 4, "{half_life}: {moved}");
    }
    let mut c = cfg(2.5, 0);
    c.fit_intercept = false;
    let mut m = Robust::new(c).unwrap();
    for row in stream(60, 31, 1, false) {
        m.step(&row.x, &row.y, 1.0, 1.0);
    }
    let mut b = [0.0; 2];
    assert!(m.served_row_into(0, &mut b));
    assert_eq!(b[..], m.coefficients().unwrap()[0][..]);
}

/// A decay moves no fit, so no clock step moves what a prediction is served
/// with: a row a second, a gap or a year after the last is predicted as one
/// at its stamp, on least-squares rows and on quantile steps, and next to
/// either edge.
#[test]
fn no_clock_step_moves_how_a_row_is_served() {
    for half_life in [4.0, 7.0, 8.0, 9.0, 30.0] {
        let mut m = Robust::new(cfg(half_life, 0)).unwrap();
        let mut some = 0;
        for (i, row) in stream(150, 41, 1, false).iter().enumerate() {
            let at = m.predict(&row.x, 0.0);
            for d in [1.0, 5.0, 100.0] {
                let p = m.predict(&row.x, d);
                assert_eq!(
                    p.pred[0].to_bits(),
                    at.pred[0].to_bits(),
                    "{half_life} {i} {d}"
                );
                assert_eq!(p.withheld, at.withheld, "{half_life} {i} {d}");
            }
            some += usize::from(at.pred[0].is_finite());
            m.step(&row.x, &row.y, 1.0, 1.0);
        }
        assert!(some > 100, "{half_life}: {some}");
    }
}

/// `−y` at `1 − τ` is the mirror image on every row, withheld ones included.
#[test]
fn the_other_side_is_the_mirror_image() {
    for (half_life, refit) in [(4.0, 0), (4.0, 50), (20.0, 0), (20.0, 50)] {
        let mut m = Robust::new(cfg(half_life, refit)).unwrap();
        let mut c = cfg(half_life, refit);
        c.loss = RobustLoss::Quantile { tau: 1.0 - TAU };
        let mut mirror = Robust::new(c).unwrap();
        let mut both = 0;
        for (i, row) in stream(200, 41, 1, true).iter().enumerate() {
            let y: Vec<_> = row.y.iter().map(|y| y.map(|y| -y)).collect();
            let a = m.step(&row.x, &row.y, row.d, row.w);
            let b = mirror.step(&row.x, &y, row.d, row.w);
            assert_eq!(a.withheld, b.withheld, "row {i}");
            let (a, b) = (a.pred[0], b.pred[0]);
            assert_eq!(a.is_nan(), b.is_nan(), "row {i}");
            if a.is_finite() {
                both += 1;
                assert!((a + b).abs() <= 1e-7 * (1.0 + a.abs()), "row {i}: {a} {b}");
            }
        }
        assert!(both > 120, "{both}");
    }
}

/// A state saved before the residuals kept their sign is served as it was,
/// the fit with no level and no wait, and `predict` alone never changes that;
/// learned from, it takes the level once its new sketch holds more than half
/// of its rows' weight. One whose scale is the RMS keeps no sketch, and is
/// served as it was for good.
#[test]
fn a_state_with_no_signed_residuals_is_served_as_it_was() {
    let data = stream(80, 53, 1, false);
    let mut m = Robust::new(cfg(4.0, 0)).unwrap();
    for row in &data[..40] {
        m.step(&row.x, &row.y, 1.0, 1.0);
    }
    // As `restore` makes one of schema 75: the unsigned sketch kept, the
    // signed one empty.
    m.iqr[0] = m.iqr[0].cleared();
    m.mad = vec![EwQuantile::anchored(&[0.5], MAD_BAND_OCTAVES).unwrap()];
    let own = |m: &Robust, x: &[f64; 2]| {
        let b = &m.coefficients().unwrap()[0];
        b[0] + b[1] * x[0] + b[2] * x[1]
    };
    let (mut as_it_was, mut level) = (0, 0);
    let lam = 0.5f64.powf(0.25);
    for (i, row) in data[40..].iter().enumerate() {
        let want = own(&m, &row.x);
        let mut b = [0.0; 3];
        assert!(m.served_row_into(0, &mut b));
        let read = m.predict(&row.x, 1.0).pred[0];
        // The weight learned since the load, of the 40 rows and these.
        let since: f64 = (0..i).map(|a| lam.powi(a as i32)).sum();
        let all: f64 = (0..40 + i).map(|a| lam.powi(a as i32)).sum();
        if since > 0.5 * all {
            assert!((read - want).abs() > 1e-3, "row {i}: {read}");
            assert!((b[0] - m.coefficients().unwrap()[0][0]).abs() > 1e-3);
            level += 1;
        } else {
            assert!((read - want).abs() <= 1e-12 * (1.0 + want.abs()), "row {i}");
            assert_eq!(b[..], m.coefficients().unwrap()[0][..]);
            as_it_was += 1;
        }
        m.step(&row.x, &row.y, 1.0, 1.0);
    }
    // A half-life of 4 rows: the last four hold a little over half.
    assert_eq!((as_it_was, level), (4, 36));

    let mut c = cfg(4.0, 0);
    c.huber_scale = HuberScale::Rms;
    let mut m = Robust::new(c).unwrap();
    let mut n = 0;
    for (i, row) in data.iter().enumerate() {
        // From the row after its first row a coefficient.
        if i >= 3 {
            let want = own(&m, &row.x);
            let got = m.predict(&row.x, 1.0);
            assert!((got.pred[0] - want).abs() <= 1e-12 * (1.0 + want.abs()));
            assert_eq!(got.withheld, crate::Reason::None);
            n += 1;
        }
        m.step(&row.x, &row.y, 1.0, 1.0);
    }
    assert!(n > 70, "{n}");
}

/// More than half the residuals exactly 0: the centred MAD is 0, there is no
/// band to take a quantile step in, and the rows go on as least-squares rows
/// however many there are. They are served at the level too.
#[test]
fn rows_with_no_scale_to_draw_a_band_in_are_served_at_the_level() {
    let mut c = cfg(30.0, 100_000);
    c.fit_intercept = false;
    c.loss = RobustLoss::Quantile { tau: 0.95 };
    let mut m = Robust::new(c.clone()).unwrap();
    let mut o = Oracle {
        cfg: c,
        j: 0,
        rows: Vec::new(),
    };
    let (mut past, mut levels) = (0, 0);
    for (i, mut row) in stream(300, 61, 1, false).into_iter().enumerate() {
        // Two rows in three hold no features and a target of 0.
        if i % 3 != 0 {
            row.x = [0.0; 2];
            row.y = vec![Some(0.0)];
        }
        let own = if o.rows.len() < 2 {
            f64::NAN
        } else {
            o.fit(&row.x)
        };
        let read = o.read(&row.x);
        let p = m.step(&row.x, &row.y, 1.0, 1.0).pred[0];
        if i > 60 {
            assert!(m.residual_scale(0).is_none(), "row {i}");
            let want = own + read.unwrap().level;
            assert!(
                (p - want).abs() <= 1e-8 * (1.0 + want.abs()),
                "row {i}: {p} {want}"
            );
            past += 1;
            levels += usize::from((want - own).abs() > 0.1);
        }
        o.learn(&row, own);
    }
    assert!(past > 200 && levels > 200, "{past} {levels}");
}

/// The short answer is the full one wherever it is given: over streams that
/// settle on either side of the edge and next to it, at weights and clock
/// steps that part Kish's size from the count, with ties that leave no scale.
/// It is given on most rows of a settled stream and on none of a warm-up.
#[test]
fn the_short_answer_is_the_full_one() {
    for (half_life, uneven) in [
        (4.0, true),
        (9.0, false),
        (12.0, true),
        (200.0, true),
        (f64::INFINITY, false),
    ] {
        for intercept in [true, false] {
            let mut c = cfg(half_life, 0);
            c.n_targets = 2;
            c.fit_intercept = intercept;
            let mut m = Robust::new(c).unwrap();
            let (mut short, mut full) = (0, 0);
            for (i, row) in stream(600, 77, 2, uneven).iter().enumerate() {
                // Runs of one value: the residuals tie and the scale goes.
                let mut y = row.y.clone();
                if (300..340).contains(&i) {
                    y.fill(Some(0.0));
                }
                m.step(&row.x, &y, row.d, row.w);
                for j in 0..2 {
                    let n = m.nobs[j];
                    let read = n > 0.0 && m.row_read(j, ((n - 1.0) / n).max(0.0)).newton;
                    let quick = m.well_past_the_warm_up(j);
                    assert!(read || !quick, "{half_life} {intercept} row {i} target {j}");
                    short += usize::from(quick);
                    full += usize::from(read);
                }
            }
            let what = format!("{half_life} {uneven} {intercept}: {short} of {full}");
            assert!(short <= full, "{what}");
            if half_life >= 200.0 {
                assert!(short > 900 && short * 10 > full * 9, "{what}");
            } else if half_life == 4.0 && intercept {
                assert_eq!(short, 0, "{what}");
            }
        }
    }
}
