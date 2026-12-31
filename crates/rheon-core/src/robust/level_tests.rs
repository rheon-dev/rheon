//! What `quantile` serves ([`Robust::serving`]): the fit plus the constant
//! its residuals say its intercept is off by, shrunk by how surely they say
//! it, from the row the fit is known to within its noise.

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
/// its rows kept whole, every fit solved afresh by `crate::oracle`'s LU, and
/// each residual held exactly beside what the fit had moved by at its row.
struct Oracle {
    cfg: RobustCfg,
    j: usize,
    rows: Vec<Kept>,
    /// The features' mean over the rows at the weights they are taken at.
    centre: Vec<f64>,
    /// What the fit has moved by there since the first row.
    moved: f64,
}

struct Kept {
    /// Features with the intercept's column.
    z: Vec<f64>,
    y: f64,
    /// Weight, decayed to now.
    w: f64,
    /// The part of it the level takes the row at.
    taken: f64,
    /// The out-of-sample residual plus `moved` at the row, NaN for a row
    /// predicted by no fit.
    v: f64,
}

/// What a row of the oracle's reads: the least-squares prediction, the level
/// of the rows' residuals at that fit, the level of the out-of-sample ones
/// re-centred, the centred MAD of these, and Kish's size of the rows.
struct Read {
    fit: f64,
    held: f64,
    store: f64,
    mad: f64,
    kish: f64,
}

fn kish(w: impl Iterator<Item = f64>) -> f64 {
    let (s1, s2) = w.fold((0.0, 0.0), |(a, b), w| (a + w, b + w * w));
    s1 * s1 / s2
}

/// The weighted quantile of `(value, weight)` rows, averaged over the ranks
/// within half of one row's of `n`, and of what fits in `[0, 1]`, about `p`.
fn quantile_of(e: &[(f64, f64)], p: f64, n: f64) -> f64 {
    let mut e = e.to_vec();
    e.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total: f64 = e.iter().map(|r| r.1).sum();
    let h = (0.5 / n).min(p).min(1.0 - p);
    let (mut cum, mut seen, mut sum) = (0.0, 0.0, 0.0);
    for (value, w) in e {
        let part = (cum + w).min((p + h) * total) - cum.max((p - h) * total);
        seen += part.max(0.0);
        sum += part.max(0.0) * value;
        cum += w;
    }
    sum / seen
}

/// The share of the weight under `c`, a row there half in.
fn share_under(e: &[(f64, f64)], c: f64) -> f64 {
    let total: f64 = e.iter().map(|r| r.1).sum();
    let part = |r: &(f64, f64)| r.1 * (f64::from(r.0 < c) + f64::from(r.0 <= c)) / 2.0;
    e.iter().map(part).sum::<f64>() / total
}

/// The share under 0, each value's weight spread half the mean distance of the
/// nearest `1/n` of the weight at the others to either side of it.
fn share_under_0(e: &[(f64, f64)], n: f64) -> f64 {
    let total: f64 = e.iter().map(|r| r.1).sum();
    let under = |&(at, w): &(f64, f64)| {
        let mut others: Vec<(f64, f64)> = (e.iter())
            .filter(|r| r.0 != at && r.1 > 0.0)
            .map(|r| ((r.0 - at).abs(), r.1))
            .collect();
        others.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (mut seen, mut sum) = (0.0, 0.0);
        for (far, w) in others {
            let took = w.min(total / n - seen);
            seen += took;
            sum += took * far;
        }
        w * (0.5 - at * seen / sum).clamp(0.0, 1.0)
    };
    e.iter().map(under).sum::<f64>() / total
}

fn shrunk(d: f64, tau: f64, n: f64) -> f64 {
    (1.0 - tau * (1.0 - tau) / (n * d * d)).max(0.0)
}

impl Oracle {
    fn new(cfg: &RobustCfg, j: usize) -> Self {
        Self {
            cfg: cfg.clone(),
            j,
            rows: Vec::new(),
            centre: Vec::new(),
            moved: 0.0,
        }
    }

    fn z(&self, x: &[f64; 2]) -> Vec<f64> {
        let one = self.cfg.fit_intercept.then_some(1.0);
        one.into_iter().chain(x.iter().copied()).collect()
    }

    /// Weighted least squares at `W · ridge` on the slopes, under
    /// `standardize` times each feature's weighted variance, through the
    /// origin its second moment.
    fn beta(&self) -> Vec<f64> {
        let k = self.rows[0].z.len();
        let (mut a, mut b) = (vec![0.0; k * k], vec![0.0; k]);
        let total: f64 = self.rows.iter().map(|r| r.w).sum();
        for r in &self.rows {
            for p in 0..k {
                for q in 0..k {
                    a[p * k + q] += r.w * r.z[p] * r.z[q];
                }
                b[p] += r.w * r.z[p] * r.y;
            }
        }
        for p in usize::from(self.cfg.fit_intercept)..k {
            let var = if self.cfg.standardize {
                let mean = if self.cfg.fit_intercept {
                    self.mean()[p]
                } else {
                    0.0
                };
                let sq = |r: &Kept| r.w * (r.z[p] - mean).powi(2);
                self.rows.iter().map(sq).sum::<f64>() / total
            } else {
                1.0
            };
            a[p * k + p] += total * self.cfg.ridge * var;
        }
        crate::oracle::solve(&a, &b)
    }

    fn mean(&self) -> Vec<f64> {
        let total: f64 = self.rows.iter().map(|r| r.w).sum();
        (0..self.rows[0].z.len())
            .map(|p| self.rows.iter().map(|r| r.w * r.z[p]).sum::<f64>() / total)
            .collect()
    }

    fn fit(&self, x: &[f64; 2]) -> f64 {
        dot(&self.z(x), &self.beta())
    }

    fn read(&self, x: &[f64; 2]) -> Option<Read> {
        let RobustLoss::Quantile { tau } = self.cfg.loss else {
            unreachable!()
        };
        if self.rows.is_empty() {
            return None;
        }
        let beta = self.beta();
        let n = kish(self.rows.iter().map(|r| r.w));
        // The held rows at the fit as it stands.
        let r: Vec<(f64, f64)> = (self.rows.iter())
            .map(|r| (r.y - dot(&r.z, &beta), r.w))
            .collect();
        let below = share_under_0(&r, n);
        let k = beta.len() as f64;
        let held = if n > k + 1.0 {
            {
                let (d, q) = (below - tau, quantile_of(&r, tau, n));
                let q = if d > 0.0 { q.min(0.0) } else { q.max(0.0) };
                shrunk(d, tau, n) * q / (1.0 - k / n)
            }
        } else {
            0.0
        };
        let v: Vec<(f64, f64)> = (self.rows.iter())
            .filter(|r| r.v.is_finite())
            .map(|r| (r.v, r.taken))
            .collect();
        let (mut store, mut mad) = (0.0, 0.0);
        if !v.is_empty() {
            let d = share_under(&v, self.moved) - tau;
            let m = kish(v.iter().map(|r| r.1));
            if d.abs() > (0.5 / m).min(tau).min(1.0 - tau) {
                store = quantile_of(&v, tau, m) - self.moved;
            }
            let n = m;
            let mid = quantile_of(&v, 0.5, n);
            let off: Vec<_> = v.iter().map(|r| ((r.0 - mid).abs(), r.1)).collect();
            mad = quantile_of(&off, 0.5, n);
        }
        Some(Read {
            fit: dot(&self.z(x), &beta),
            held,
            store,
            mad,
            kish: n,
        })
    }

    /// The mean and the variance over the rows of `of` each.
    fn across(&self, of: impl Fn(&Kept) -> f64) -> (f64, f64) {
        let total: f64 = self.rows.iter().map(|r| r.w).sum();
        let mean = self.rows.iter().map(|r| r.w * of(r)).sum::<f64>() / total;
        let sq = |r: &Kept| r.w * (of(r) - mean).powi(2);
        (mean, self.rows.iter().map(sq).sum::<f64>() / total)
    }

    /// Age by the row's clock and learn it, its prediction `fit`, NaN where no
    /// fit stood to score it.
    fn learn(&mut self, row: &Row, fit: f64) {
        let Decay::Halflife(h) = self.cfg.decay else {
            unreachable!()
        };
        let lam = 0.5f64.powf(row.d / h);
        for r in &mut self.rows {
            r.w *= lam;
            r.taken *= lam;
        }
        let (Some(y), true) = (row.y[self.j], row.w > 0.0) else {
            return;
        };
        // `moved` is read only as a difference from what it was at a scored
        // row, so it starts at the first. A fit before that may have none: one
        // row under `standardize` has no variance to penalize, and whether the
        // LU of its singular system gives numbers is the rounding's.
        let scored = fit.is_finite() || self.rows.iter().any(|r| r.v.is_finite());
        let before = scored.then(|| self.beta());
        let z = self.z(&row.x);
        // The row whole up to a leverage of 1, and past that at its inverse.
        let mut phi = 1.0;
        if self.rows.is_empty() {
            self.centre = z.clone();
        } else {
            let share = row.w / (row.w + self.rows.iter().map(|r| r.w).sum::<f64>());
            let off: Vec<f64> = z.iter().zip(&self.centre).map(|(z, c)| z - c).collect();
            let far = |p: usize| match self.across(|r| r.z[p]).1 {
                _ if off[p] == 0.0 => 0.0,
                0.0 => f64::INFINITY,
                var => off[p] * off[p] / var,
            };
            let leverage = share * (0..z.len()).map(far).sum::<f64>();
            if leverage > 1.0 {
                phi = 1.0 / leverage;
            }
            for (c, off) in self.centre.iter_mut().zip(&off) {
                *c += share * phi * off;
            }
        }
        self.rows.push(Kept {
            z,
            y,
            w: row.w,
            taken: phi * row.w,
            v: y - fit + self.moved,
        });
        let Some(b) = before else { return };
        let by: Vec<f64> = self.beta().iter().zip(&b).map(|(a, b)| a - b).collect();
        self.moved += dot(&self.centre, &by);
    }

    /// The weight its store holds.
    fn stored(&self) -> f64 {
        let scored = self.rows.iter().filter(|r| r.v.is_finite());
        scored.map(|r| r.taken).sum()
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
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
/// decayed least squares plus the level by the definitions: of the rows'
/// residuals at the fit as it stands, exactly, while the refit's buffer holds
/// them, and with no refit of the out-of-sample ones re-centred, within a
/// share of their spread, the sketch's. It is served where Kish's size of the
/// target's rows passes the edge, and withheld with a reason before.
#[test]
fn a_least_squares_row_is_served_at_the_quantile_of_its_residuals() {
    // (intercept, standardize, uneven weights and clock, refit rows), each
    // from a first row as drawn and from one whose products are exact, whose
    // system alone is singular to the bit on every processor.
    let mut cases = Vec::new();
    for intercept in [true, false] {
        for standardize in [true, false] {
            for uneven in [true, false] {
                for refit in [0, 100_000] {
                    for exact in [false, true] {
                        cases.push((intercept, standardize, uneven, refit, exact));
                    }
                }
            }
        }
    }
    let mut all = Vec::new();
    for (intercept, standardize, uneven, refit, exact) in cases {
        let what = format!("{intercept} {standardize} {uneven} {refit} {exact}");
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
        let mut oracles = [0, 1].map(|j| Oracle::new(&c, j));
        let (mut served, mut withheld) = (0, 0);
        let mut rows = stream(300, 17, 2, uneven);
        if exact {
            (rows[0].x, rows[0].w) = ([0.5, 1.5], 1.0);
        }
        for (i, row) in rows.iter().enumerate() {
            let lam = 0.5f64.powf(row.d / half_life);
            assert!(
                (0..2).all(|j| m.row_band(j, lam).is_none()),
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
                let scored = if kept.is_some() { own } else { f64::NAN };
                match kept {
                    None => {
                        assert!(out.pred[j].is_nan(), "{what}: {}", out.pred[j]);
                        short |= !own.is_nan();
                        withheld += 1;
                    }
                    Some(r) if refit > 0 => {
                        let want = fit + r.held;
                        assert!(
                            (out.pred[j] - want).abs() <= 1e-8 * (1.0 + want.abs()),
                            "{what}: {} for {want}",
                            out.pred[j]
                        );
                        served += 1;
                    }
                    Some(r) => {
                        let level = out.pred[j] - fit;
                        all.push((level - r.store).abs() / r.mad);
                        let slack = 1e-9 * (1.0 + fit.abs());
                        assert!(
                            level.abs() <= slack || level * r.store >= 0.0,
                            "{what}: {level} for {}",
                            r.store
                        );
                        served += 1;
                    }
                }
                o.learn(row, scored);
                if refit == 0 {
                    // No bet has come due, and the weights are the rows'.
                    let (got, want) = (m.level[j].held(), o.stored());
                    assert!((got - want).abs() <= 1e-6 * want, "{what}: {got} {want}");
                }
            }
            let reason = if short {
                crate::Reason::NotIdentified
            } else {
                crate::Reason::None
            };
            assert_eq!(out.withheld, reason, "{what}: row {i}");
        }
        assert!(served > 60 && withheld > 5, "{what}: {served} {withheld}");
    }
    // A sketch takes the values of a bucket as one, and at a memory of six
    // rows one row beside the fit is a fifth of the weight, on either side of
    // it: so a few rows are far off, and the most of them near.
    all.sort_by(f64::total_cmp);
    let at = |q: f64| all[(q * all.len() as f64) as usize];
    assert!(all.len() > 2_000, "{}", all.len());
    assert!(at(0.5) < 0.012 && at(0.8) < 0.05, "{} {}", at(0.5), at(0.8));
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

/// The two edges, at three coefficients and the 0.8 level: predictions are
/// served from the first row Kish's size of the rows before it reaches one,
/// and rows are Newton steps from the first it reaches the other, as many as
/// `scipy` says ([`super::quantile_band`]'s tests hold it). Neither comes a
/// row sooner, and nothing served jumps where the second is crossed: the row
/// after the first Newton step is served as far from the last as the rows
/// about it are.
#[test]
fn each_edge_is_crossed_on_its_row() {
    let e = edge(3, true);
    assert!((e - (7.0 + 33f64.sqrt()) / 2.0).abs() < 1e-12);
    // Where a band with no floor of its own is drawn from; the test's own
    // `quantile_eps` never holds the rows on its own.
    let enter = QuantileBand::of(TAU, 3, true, 0.2);
    for half_life in [2.0, 3.0, 12.0, f64::INFINITY] {
        let lam = 0.5f64.powf(1.0 / half_life);
        let mut m = Robust::new(cfg(half_life, 0)).unwrap();
        let (mut served, mut newton, mut least) = (0, 0, 0);
        for (i, row) in stream(120, 23, 1, false).iter().enumerate() {
            let what = format!("half-life {half_life} row {i}");
            let v: Vec<f64> = (1..=i).map(|a| lam.powi(a as i32)).collect();
            let (s1, s2): (f64, f64) = (v.iter().sum(), v.iter().map(|v| v * v).sum());
            let kish = if i == 0 { 0.0 } else { s1 * s1 / s2 };
            let band = m.row_band(0, lam);
            let held = m.wband[0] * lam * if s1 > 0.0 { kish / s1 } else { 0.0 };
            // The sums say what the band holds to within their rounding.
            if (held - 3.0).abs() > 1e-9 && (s1 - e).abs() > 1e-9 {
                let want = s1 >= e && held >= 3.0 && enter.drawn(kish);
                assert_eq!(band.is_some(), want, "{what}");
            }
            let out = m.step(&row.x, &row.y, 1.0, 1.0);
            assert_eq!(out.pred[0].is_finite(), i > 0 && kish >= e, "{what}");
            served += usize::from(out.pred[0].is_finite());
            if band.is_some() {
                newton += 1;
            } else {
                least += 1;
            }
        }
        let (want_served, want_newton) = match half_life {
            2.0 => (served == 0, newton == 0),
            3.0 => (served > 100, newton == 0),
            _ => (served > 100, newton > 80 && least > 6),
        };
        assert!(
            want_served && want_newton,
            "{half_life}: {served} {newton} {least}"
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

/// A quantile fit whose scale is the RMS, as a state saved before schema 64
/// is, keeps no residual, and is served as it was for good.
#[test]
fn a_fit_on_the_rms_is_served_as_it_was() {
    let data = stream(80, 53, 1, false);
    let own = |m: &Robust, x: &[f64; 2]| {
        let b = &m.coefficients().unwrap()[0];
        b[0] + b[1] * x[0] + b[2] * x[1]
    };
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
        assert_eq!(m.coef_level(0), 0.0);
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
    let mut o = Oracle::new(&c, 0);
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
            let r = read.unwrap();
            let want = own + r.held;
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

/// A state of 2.2.0 saved while its refit waits: the sizes of its residuals
/// and no sign, a sketch of them, no store and no signed sketch.
fn as_2_2_0(m: &Robust) -> crate::State {
    let mut st = m.state();
    let crate::ModelState::Robust(r) = &mut st.model else {
        unreachable!()
    };
    r.refit
        .iter_mut()
        .for_each(|b| b.as_sizes(r.cfg.n_features));
    r.mad = mad_sketches(HuberScale::Mad, r.cfg.mad_anchor, r.cfg.n_targets);
    r.iqr.clear();
    r.level.clear();
    r.vsq.clear();
    r.wband.clear();
    st.schema_version = 75;
    st
}

/// A state saved before the signed residuals, its refit still to come, goes on
/// beside the stream that was not stopped. Read as sizes, the scale is the
/// residuals' median distance from 0 and not from their centre: at a level far
/// from a half the band then widens with the fit's own distance from the
/// middle of the rows, which widens with the band, and the fit ran off by a
/// thousand noise units in 300 rows.
#[test]
fn an_older_state_whose_refit_waits_does_not_run_off() {
    for tau in [0.05, 0.5, 0.95] {
        for half_life in [12.0, 60.0] {
            for saved in [20, 60, 200] {
                let mut c = cfg(half_life, 500);
                c.loss = RobustLoss::Quantile { tau };
                let rows = stream(499, 9, 1, false);
                let mut whole = Robust::new(c).unwrap();
                let mut old = None;
                let mut worst = 0.0f64;
                for (i, Row { x, y, d, w }) in rows.iter().enumerate() {
                    if i == saved {
                        old = Some(Robust::restore(&as_2_2_0(&whole)).unwrap());
                    }
                    let a = whole.step(x, y, *d, *w).pred[0];
                    if let Some(old) = &mut old {
                        let b = old.step(x, y, *d, *w).pred[0];
                        worst = worst.max((a - b).abs());
                    }
                }
                // 3.4 at most, a row of 17 rows' weight at 0.95; 40 before.
                assert!(worst < 4.0, "{tau} {half_life} {saved}: {worst}");
            }
        }
    }
}

/// A state saved before `Σ v²` was kept reads Kish's size of its rows as the
/// stream that was not stopped does, and withholds nothing that stream serves:
/// from the rows held, from the Gram once they are let go, and by the ratio
/// rows of one weight have where a band has left rows out of it. Its squares
/// aged once gave half of that size, 17.3 for 32.5 at a half-life of 12.
#[test]
fn an_older_state_knows_its_rows_size() {
    let mut nulls = 0;
    for (half_life, refit, uneven, by) in [
        (12.0, 500, false, 1e-9),
        (12.0, 500, true, 1e-9),
        (300.0, 500, true, 1e-9),
        // Few enough rows that every one is a least-squares row.
        (2.0, 40, true, 1e-9),
        (60.0, 0, false, 1e-9),
        (f64::INFINITY, 40, true, 1e-9),
    ] {
        let rows = stream(420, 9, 1, uneven);
        let mut whole = Robust::new(cfg(half_life, refit)).unwrap();
        for (i, Row { x, y, d, w }) in rows.iter().enumerate() {
            if [6, 20, 39, 41, 90, 250, 400].contains(&i) {
                let mut old = Robust::restore(&as_2_2_0(&whole)).unwrap();
                let (_, got) = old.counts(0, 1.0);
                let (_, want) = whole.counts(0, 1.0);
                assert!(
                    (got / want - 1.0).abs() <= by,
                    "{half_life} {refit} {uneven} row {i}: {got} {want}"
                );
                let mut on = whole.clone();
                for Row { x, y, d, w } in &rows[i..i + 20] {
                    let a = on.step(x, y, *d, *w).pred[0];
                    let b = old.step(x, y, *d, *w).pred[0];
                    assert_eq!(a.is_nan(), b.is_nan(), "{half_life} {refit} row {i}");
                    nulls += usize::from(a.is_nan());
                }
            }
            whole.step(x, y, *d, *w);
        }
    }
    assert!(nulls > 0, "the gate is crossed");
}

/// Where the refit waits for more rows than its own default holds, the level
/// goes from the held rows' own to the store's at the default's count, 500
/// for these three coefficients: read of the rows after 499 learned, of the
/// store after 500. The store is made of the same residuals at the same fit,
/// and is read whole where the rows' level is shrunk: the two reads of one
/// state are within the rows' own standard error of the level, which at the
/// exponential noise's 0.8-quantile, of density 0.2, is `2/√m`, and a row's
/// move there is no larger than that beyond those about it.
#[test]
fn the_level_goes_over_to_the_store_at_the_refits_default_count() {
    let at = crate::released_refit_rows(2) as usize;
    let mut apart = Vec::new();
    for (seed, half_life) in [(1, 1e6), (2, 1e6), (3, 60.0), (4, 60.0), (5, 12.0)] {
        let c = cfg(half_life, 700);
        let mut m = Robust::new(c.clone()).unwrap();
        let mut moves = Vec::new();
        let (mut last, mut error) = (f64::NAN, f64::NAN);
        for (i, Row { x, y, d, w }) in stream(640, seed, 1, false).iter().enumerate() {
            assert_eq!(m.level_reads_rows(0), i < at, "{seed} row {i}");
            let level = m.level(0);
            if i == at {
                // The rows are still held: the level by them, beside the
                // store's.
                let b = &m.beta.as_ref().unwrap()[0];
                let rows = held_level(&m.refit[0].rows(2), b, None, true, TAU);
                error = 2.0 / m.counts(0, 1.0).1.sqrt();
                apart.push((level - rows).abs() / error);
            }
            moves.push((level - last).abs());
            last = level;
            m.step(x, y, *d, *w);
        }
        assert!(!m.refit_status()[0].done, "{seed}: the refit still waits");
        let about = &moves[at - 100..at + 100];
        let most = about.iter().enumerate().filter(|(i, _)| *i != 100);
        let most = most.map(|(_, v)| *v).fold(0.0, f64::max);
        assert!(moves[at] <= most + error, "{seed}: {} {most}", moves[at]);
    }
    assert!(apart.iter().all(|a| *a < 1.0), "{apart:?}");
}

/// What the band leaves of a level in the indicators, on both of its sides:
/// least-squares rows are all in the band, 1/3 at the median, and in a tail
/// twice the shorter side; Newton rows are the band's own share of the weight,
/// and never past 1 however wide the band. And nothing once no row is held,
/// where the level is served whole.
#[test]
fn the_band_leaves_its_share_of_a_level() {
    for (tau, warm) in [(0.5, 1.0 / 3.0), (0.9, 0.2 / 1.08), (0.1, 0.2 / 1.08)] {
        let mut last = Vec::new();
        for eps in [0.01, 1.0, 50.0] {
            let c = RobustCfg {
                loss: RobustLoss::Quantile { tau },
                quantile_eps: eps,
                ..cfg(200.0, 500)
            };
            let mut m = Robust::new(c).unwrap();
            assert_eq!(m.band_smoothing(0), 0.0);
            let (mut least, mut newton, mut whole) = (0, 0, 0);
            last.push(0.0);
            for Row { x, y, d, w } in stream(600, 3, 1, false) {
                m.step(&x, &y, d, w);
                let got = m.band_smoothing(0);
                let share = m.wband[0] / m.wobs[0];
                if !m.level_reads_rows(0) {
                    assert_eq!(got, 0.0, "{tau} {eps}");
                    whole += 1;
                    continue;
                }
                *last.last_mut().unwrap() = got;
                if m.row_band(0, 1.0).is_none() {
                    assert!((got - warm).abs() < 1e-12, "{tau} {eps}: {got}");
                    least += 1;
                } else {
                    let want = (share / (12.0 * tau * (1.0 - tau))).min(1.0);
                    assert!((got - want).abs() < 1e-12, "{tau} {eps}: {got} {want}");
                    newton += 1;
                }
            }
            assert!(least > 3 && newton > 400, "{tau} {eps}: {least} {newton}");
            assert!((100..=101).contains(&whole), "{whole}");
        }
        // Wider, more; and a band of 50 scales holds every row.
        assert!(last[0] < last[1] && last[1] < last[2], "{tau}: {last:?}");
        let whole = (1.0 / (12.0 * tau * (1.0 - tau))).min(1.0);
        assert!((last[2] - whole).abs() < 1e-9, "{tau}: {last:?}");
    }
}

/// `y = 1 + x₀ − x₂` plus a noise of the standard deviation 1, and from the
/// row `at` on 20 less.
fn drops(n: usize, at: usize, seed: u64) -> Vec<([f64; 3], f64)> {
    falls(n, at, seed, [1.0, 0.0, -1.0])
}

/// [`drops`] at the coefficients `b`.
fn falls(n: usize, at: usize, seed: u64, b: [f64; 3]) -> Vec<([f64; 3], f64)> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut u = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let mut normal = || (-2.0 * u().ln()).sqrt() * (std::f64::consts::TAU * u()).cos();
    (0..n)
        .map(|i| {
            let x = [normal(), normal(), normal()];
            let level = if i < at { 1.0 } else { -19.0 };
            (x, level + dot(&b, &x) + normal())
        })
        .collect()
}

fn of_level(tau: f64, half_life: f64) -> RobustCfg {
    RobustCfg {
        n_features: 3,
        standardize: true,
        loss: RobustLoss::Quantile { tau },
        ..cfg(half_life, 500)
    }
}

/// A fit whose target drops by 20 of its noise's scales is served at its
/// level again once the fit is there. The check loss over the true quantile's,
/// geometric mean over the median and 0.9 and two streams each: from two
/// half-lives after the drop on within a tenth, and with no half-life within
/// a quarter. Read of every row since it was let go, the level held the rows
/// scored on the way, all of them on one side, and lost 1.75 and 4.3 times it.
#[test]
fn a_level_comes_back_after_a_drop() {
    for (half_life, rows, most) in [
        (1_000.0, 2_500..4_000, 1.6),
        (1_000.0, 4_000..8_000, 1.1),
        (f64::INFINITY, 4_000..8_000, 1.25),
    ] {
        let mut over = Vec::new();
        for (tau, z) in [(0.5, 0.0), (0.9, 1.281_551_565_544_600_4)] {
            for seed in [1, 2] {
                let (mut lost, mut least) = (0.0, 0.0);
                let mut m = Robust::new(of_level(tau, half_life)).unwrap();
                for (i, (x, y)) in drops(rows.end, 2_000, seed).iter().enumerate() {
                    let p = m.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
                    let truth = if i < 2_000 { 1.0 } else { -19.0 } + x[0] - x[2] + z;
                    let loss = |p: f64| (y - p) * (tau - f64::from(*y < p));
                    if rows.contains(&i) {
                        lost += loss(p);
                        least += loss(truth);
                    }
                }
                over.push(lost / least);
            }
        }
        let mean = (over.iter().map(|o| o.ln()).sum::<f64>() / over.len() as f64).exp();
        assert!(mean < most, "{half_life} {rows:?}: {mean} of {over:?}");
    }
}

/// On a stream that does not change the rows the level is read from stay: in
/// each cell of 12 streams the bet comes due no oftener than once in 20 times
/// over the rows the fit holds, as far as so many can tell, and the store holds
/// nine tenths of the rows' weight on average, over an even noise, a skewed one
/// and Student's t at two degrees of freedom, at the median and at either tail.
#[test]
fn a_settled_fit_keeps_its_rows() {
    let (mut dues, mut spans) = (0, 0.0);
    for noise in ["even", "skewed", "heavy"] {
        for (tau, half_life) in [
            (0.5, f64::INFINITY),
            (0.9, 200.0),
            (0.1, 200.0),
            (0.98, 60.0),
            (0.02, 60.0),
        ] {
            let what = format!("{noise} {tau} {half_life}");
            let (mut held, mut all, mut due, mut span) = (0.0, 0.0, 0, 0.0);
            for seed in 1..=12 {
                let mut m = Robust::new(of_level(tau, half_life)).unwrap();
                let rows = drops(2_000, 2_000, seed);
                let other = stream(2_000, seed, 1, false);
                let tails = drops(2_000, 2_000, seed + 100);
                let mut last = 0.0;
                for (i, (x, y)) in rows.iter().enumerate() {
                    let (e, t) = (&other[i], &tails[i].0);
                    let y = match noise {
                        "even" => *y,
                        // An exponential's.
                        "skewed" => x[0] + e.y[0].unwrap() - 2.0 * e.x[0] + e.x[1],
                        // `χ²₂/2`, from two normals.
                        _ => {
                            let fit = 1.0 + x[0] - x[2];
                            fit + (y - fit) / (0.5 * (t[0] * t[0] + t[1] * t[1])).sqrt()
                        }
                    };
                    m.step(x, &[Some(y)], 1.0, 1.0);
                    let now = m.level[0].held();
                    if i >= 520 {
                        span += 1.0 / m.counts(0, 1.0).1;
                        due += i32::from(now < 0.5 * last);
                        held += now;
                        all += m.wobs[0];
                    }
                    last = now;
                }
            }
            // The chance of as many at `0.05 span` in expectation (Poisson's).
            let mean = 0.05 * span;
            let (mut p, mut under) = ((-mean).exp(), 0.0);
            for k in 0..due {
                under += p;
                p *= mean / f64::from(k + 1);
            }
            assert!(under < 0.999, "{what}: {due} in {span}");
            assert!(held > 0.9 * all, "{what}: {}", held / all);
            (dues, spans) = (dues + due, spans + span);
        }
    }
    assert!(spans > 750.0, "{spans}");
    assert!(f64::from(dues) <= 0.05 * spans, "{dues} in {spans}");
}

/// While the rows of a level the target has left are let go, a state saved
/// goes on to the bit at every row, and a row of weight 0 moves nothing.
#[test]
fn a_store_let_go_goes_on_through_a_save_and_a_row_of_no_weight() {
    for half_life in [100.0, f64::INFINITY] {
        let mut gone = 0;
        let c = RobustCfg {
            refit_rows: 60,
            ..of_level(0.8, half_life)
        };
        let mut m = Robust::new(c.clone()).unwrap();
        let mut saved = Robust::new(c.clone()).unwrap();
        let mut beside = Robust::new(c).unwrap();
        for (i, (x, y)) in drops(900, 500, 3).iter().enumerate() {
            let before = m.level[0].held();
            let p = m.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
            gone += usize::from(i > 60 && m.level[0].held() < 0.5 * before);
            saved = Robust::restore(&saved.state()).unwrap();
            let q = saved.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
            assert_eq!(p.to_bits(), q.to_bits(), "{half_life} row {i}");
            let none = beside.level.clone();
            beside.step(&[9.0, 9.0, 9.0], &[Some(1e3)], 0.0, 0.0);
            assert_eq!(beside.level, none, "{half_life} row {i}");
            let q = beside.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
            assert_eq!(p.to_bits(), q.to_bits(), "{half_life} row {i}");
        }
        assert_eq!(m.state(), saved.state());
        assert!(gone > 0, "{half_life}");
    }
}

/// A feature constant so far, and what it does next, `y = 1 + x₀` plus a
/// noise of 1 and nothing of the second feature: one value of 1e6, after which
/// it is constant again; a lasting switch from 0 to 10; and twenty values of
/// 1e6 in a run in a feature that varies. The rows after are predicted within
/// 0.6 of the noise at the median, where a mean pulled whole was 17 to 218 off
/// after the one and 306 after the switch at 0.9, and one bounded by its own
/// variance 7.6 after the run.
#[test]
fn a_wild_feature_moves_no_level() {
    for (name, most) in [("one", 0.6), ("switch", 0.6), ("run", 0.6)] {
        let mut off = Vec::new();
        for seed in 1..=4 {
            let mut m = Robust::new(of_level(0.5, f64::INFINITY)).unwrap();
            for (i, (x, y)) in drops(3_000, 3_000, seed).iter().enumerate() {
                let late = match name {
                    "one" => f64::from(i == 1_500) * 1e6,
                    "switch" => f64::from(i >= 1_500) * 10.0,
                    _ if (1_500..1_520).contains(&i) => 1e6,
                    _ => x[1],
                };
                let at = [x[0], late, x[2]];
                let p = m.step(&at, &[Some(*y)], 1.0, 1.0).pred[0];
                if i > 1_520 {
                    off.push((p - (1.0 + x[0] - x[2])).abs());
                }
            }
        }
        let mean = off.iter().sum::<f64>() / off.len() as f64;
        assert!(mean < most, "{name}: {mean}");
    }
}

/// The coefficients of the streams below, whose intercept is 1.
const BETA: [f64; 3] = [1.0, -0.5, 0.25];

/// The share of its weight a row at `x` is taken at, by its definition, after
/// `lam` has aged the rows before it: the inverse of its leverage past 1.
fn taken_at(m: &Robust, x: &[f64], lam: f64) -> f64 {
    let centre = m.level[0].centre();
    let of = |(i, x): (usize, &f64)| (x - centre.mean(i)).powi(2) / m.cov[0].var(i + 1);
    let far: f64 = x.iter().enumerate().map(of).sum();
    (1.0 / (far / (lam * m.wobs[0] + 1.0))).min(1.0)
}

/// What a run of `m` wild rows does, the first feature at `size` in them and
/// the target as if it were not, after 2,500 rows and before `after` more: how
/// far those are served from the true quantile on average. At every row of the
/// run and after it the store holds what it did, aged, and the row at the
/// weight it is taken at; or, where the bet is won, the bet's rows alone. What
/// also comes back are the shares the run's rows are taken at, and the rows the
/// bet was won at, from the run's first.
struct AfterRun {
    off: f64,
    taken: Vec<f64>,
    won: Vec<usize>,
}

fn after_a_run(
    tau: f64,
    half_life: f64,
    size: f64,
    (m, after): (usize, usize),
    seed: u64,
) -> AfterRun {
    let z = [0.0, 1.281_551_565_544_600_4][usize::from(tau > 0.5)];
    let mut fit = Robust::new(of_level(tau, half_life)).unwrap();
    let lam = 0.5_f64.powf(1.0 / half_life);
    let mut to = AfterRun {
        off: 0.0,
        taken: Vec::new(),
        won: Vec::new(),
    };
    let rows = falls(2_500 + m + after, usize::MAX, seed, BETA);
    for (i, (x, y)) in rows.iter().enumerate() {
        let truth = 1.0 + dot(&BETA, x) + z;
        let wild = (2_500..2_500 + m).contains(&i);
        let at = [if wild { size } else { x[0] }, x[1], x[2]];
        let phi = if i >= 2_500 {
            taken_at(&fit, &at, lam)
        } else {
            1.0
        };
        let (held, bets) = (fit.level[0].held(), fit.level[0].bets_held());
        let p = fit.step(&at, &[Some(*y)], 1.0, 1.0).pred[0];
        if i >= 2_500 {
            let (now, all) = (fit.level[0].held(), lam * held + phi);
            if (now / all - 1.0).abs() > 1e-9 {
                // One of the bets' rows, this one with them, and then the row.
                let own = bets.map(|bet| lam * bet + 2.0 * phi);
                let is = |own: f64| (now / own - 1.0).abs() < 1e-9;
                assert!(own.into_iter().any(is), "row {i}: {now} {own:?}");
                to.won.push(i - 2_500);
            }
        }
        if wild {
            to.taken.push(phi);
        } else if i >= 2_500 {
            to.off += (p - truth).abs() / after as f64;
        }
    }
    to
}

/// Rows at 30 deviations, of 2,500 of a fit that forgets nothing, are within
/// its reach: each is a third of a row's leverage and taken whole. A run of
/// them is to the bet what any other rows are, and one that lies to one side
/// may win it; the rows after it are served within one deviation of the noise.
#[test]
fn a_run_within_the_fits_reach_is_taken_whole() {
    for tau in [0.5, 0.9] {
        for seed in [1, 2] {
            let run = after_a_run(tau, f64::INFINITY, 30.0, (30, 10), seed);
            let what = format!("{tau} {seed}: {} {:?} {:?}", run.off, run.taken, run.won);
            assert!(run.taken.iter().all(|t| *t == 1.0), "{what}");
            assert!(run.off < 1.0, "{what}");
        }
    }
}

/// Rows at 1e6 are past it, and next to nothing of each is taken, until one of
/// them falls in the fit's band: its variance then has the feature's new
/// spread, and the rest of the run are rows like the others. The run wins no
/// bet, and the rows after it are served within one deviation of the noise, and
/// at the median with no half-life within a quarter of what 2.2.0 did on the
/// same rows.
#[test]
fn a_run_past_the_fits_reach_is_not_in_the_level() {
    for (tau, half_life, m) in [
        (0.5, f64::INFINITY, 20),
        (0.9, f64::INFINITY, 20),
        (0.5, 500.0, 20),
        (0.9, 100.0, 30),
        (0.5, 100.0, 30),
    ] {
        for seed in [1, 2] {
            let run = after_a_run(tau, half_life, 1e6, (m, 20), seed);
            let what = format!(
                "{tau} {half_life} {seed}: {} {:?} {:?}",
                run.off, run.taken, run.won
            );
            let past = run.taken.iter().take_while(|t| **t < 1e-8).count();
            assert!(past >= 2, "{what}");
            assert!(run.taken[past..].iter().all(|t| *t == 1.0), "{what}");
            assert!(run.won.iter().all(|at| *at >= m), "{what}");
            assert!(run.off < 1.0, "{what}");
            if tau == 0.5 && half_life == f64::INFINITY {
                let then = if seed == 1 { 0.5611 } else { 0.8172 };
                assert!(run.off < 1.25 * then, "{what}");
            }
        }
    }
}

/// A feature that stood at 0 for 3,000 rows and is at 1e6 in the next 20, the
/// target with it. At the first of them the fit knows nothing of the place, and
/// the level's rows, its bet and the heaviest weight are to the bit what they
/// were, aged. That row enters the Gram (task 1129) at a weight of `s / |r|`, a
/// millionth, which the ridge of 1e-3 here outweighs: the rest find the fit on
/// its way to the place and the level takes next to nothing of them.
#[test]
fn a_place_never_seen_is_not_in_the_level() {
    for (half_life, tau) in [(f64::INFINITY, 0.5), (500.0, 0.9)] {
        let mut fit = Robust::new(of_level(tau, half_life)).unwrap();
        let lam = Decay::Halflife(half_life).factor(1.0);
        let b = [1.0, 0.0, 0.25];
        let mut slope = 0.0;
        for (i, (x, y)) in falls(3_020, usize::MAX, 6, b).iter().enumerate() {
            let run = i >= 3_000;
            let at = [x[0], if run { 1e6 } else { 0.0 }, x[2]];
            let mut want = fit.level[0].clone();
            fit.step(&at, &[Some(y + 0.5 * at[1])], 1.0, 1.0);
            if run {
                want.age(lam);
                let now = &fit.level[0];
                if i == 3_000 {
                    assert_eq!(
                        now.but_where_it_is_read(),
                        want.but_where_it_is_read(),
                        "{i}"
                    );
                    assert_eq!(now.centre().mean(1), 0.0, "{i}");
                }
                assert!((now.held() / want.held() - 1.0).abs() < 1e-7, "{i}");
                let next = fit.beta.as_ref().unwrap()[0][2];
                assert!(next > slope && next < 0.5, "{i}: {slope} to {next}");
                slope = next;
            }
        }
        assert!(fit.level[0].held() > 500.0);
    }
}

/// The least share of the weight its fit has learned that the store holds, from
/// the row 1,000 on, over `rows` of `(x, y, w)`.
fn least_held(c: RobustCfg, rows: impl Iterator<Item = ([f64; 3], f64, f64)>) -> f64 {
    let mut fit = Robust::new(c).unwrap();
    let mut least = 1.0_f64;
    for (i, (x, y, w)) in rows.enumerate() {
        fit.step(&x, &[Some(y)], 1.0, w);
        if i >= 1_000 {
            least = least.min(fit.level[0].held() / fit.wobs[0]);
        }
    }
    least
}

/// A level that is right on average is kept where the features tell a row's
/// side, as a fit too stiff to have the slopes, and one without the square a
/// feature enters by, are off by a constant in none of them: of 10 streams of
/// 20,000 rows at least 9 hold nine tenths of the weight throughout. Rows far
/// out that staked less than the store took them at let it go in 10 and in 9.
#[test]
#[ignore = "extended: a statistical test, 20 streams of 20,000 rows"]
fn a_level_is_kept_where_the_features_tell_the_side() {
    for (name, tau) in [("stiff", 0.9), ("square", 0.5)] {
        let kept = (1..=10).filter(|seed| {
            let mut c = of_level(tau, f64::INFINITY);
            let square = if name == "stiff" {
                c.ridge = 1e9;
                0.0
            } else {
                0.5
            };
            let rows = falls(20_000, usize::MAX, *seed, [1.0, 2.0, -1.0]);
            let rows = rows.into_iter();
            least_held(c, rows.map(|(x, y)| (x, y + square * x[0] * x[0], 1.0))) >= 0.9
        });
        let kept = kept.count();
        assert!(kept >= 9, "{name}: {kept}");
    }
}

/// And where the rows' own weights tell it: 30% of the rows weigh 3 and miss
/// by N(1.5, 2), the others by N(0, 1). With the stake's share of a row held at
/// that of a typical one 9 of the 10 fell under nine tenths.
#[test]
#[ignore = "extended: a statistical test, 10 streams of 20,000 rows"]
fn a_level_is_kept_where_the_weights_tell_the_side() {
    let kept = (1..=10).filter(|seed| {
        let rows = falls(20_000, usize::MAX, *seed, [1.0, 2.0, -1.0]);
        let coins = falls(20_000, usize::MAX, seed + 500, [0.0; 3]);
        let rows = rows.into_iter().zip(coins).map(|((x, y), (coin, _))| {
            let fit = 1.0 + dot(&[1.0, 2.0, -1.0], &x);
            // A normal is under this in three of ten.
            if coin[0] < -0.524_400_512_708_041 {
                (x, fit + 1.5 + 2.0 * (y - fit), 3.0)
            } else {
                (x, y, 1.0)
            }
        });
        least_held(of_level(0.5, f64::INFINITY), rows) >= 0.9
    });
    let kept = kept.count();
    assert!(kept >= 9, "{kept}");
}

/// A row learned late is its age of a row in the count the warm-up reads, and
/// its own weight squared at its age in their squares: after ten rows of weight
/// 1 one more of an age of a quarter makes 10.25 rows, as it does in its place.
#[test]
fn a_late_row_counts_by_its_age() {
    let mut late = Robust::new(cfg(2.5, 0)).unwrap();
    let mut placed = late.clone();
    let row = |i: usize| ([(i as f64).sin(), (i as f64).cos()], [Some(i as f64 % 3.0)]);
    let (x, y) = row(99);
    placed.step(&x, &y, 0.0, 1.0);
    for i in 0..10 {
        let (x, y) = row(i);
        placed.step(&x, &y, if i == 0 { 5.0 } else { 0.0 }, 1.0);
        late.step(&x, &y, 0.0, 1.0);
    }
    late.hold_row_age(0.25, 5.0);
    late.step(&x, &y, 0.0, 0.25);
    for m in [&late, &placed] {
        assert_eq!((m.wobs[0], m.nobs[0], m.wsq[0]), (10.25, 10.25, 10.25));
        assert_eq!(m.target_kish_obs(0), 10.25);
        assert_eq!(m.vsq[0], 10.0625);
    }
}

/// A solve ages no row: over errors of Student's t at two degrees of freedom,
/// whose slopes move at every one, the store holds each row at its decayed
/// weight until a bet is won.
#[test]
fn a_solve_ages_no_row() {
    let mut fit = Robust::new(of_level(0.99, 500.0)).unwrap();
    let lam = 0.5_f64.powf(1.0 / 500.0);
    let tails = falls(3_000, usize::MAX, 9, [0.0; 3]);
    let (mut solves, mut last) = (0, Vec::new());
    for (i, ((x, y), (u, _))) in falls(3_000, usize::MAX, 4, BETA)
        .iter()
        .zip(&tails)
        .enumerate()
    {
        // `χ²₂/2`, from two normals.
        let t = (y - 1.0 - dot(&BETA, x)) / (0.5 * (u[0] * u[0] + u[1] * u[1])).sqrt();
        let held = fit.level[0].held();
        fit.step(x, &[Some(1.0 + dot(&BETA, x) + t)], 1.0, 1.0);
        let now = fit.level[0].held();
        if i > 500 {
            let want = lam * held + 1.0;
            assert!((now / want - 1.0).abs() < 1e-9, "row {i}: {now} {want}");
            let b = &fit.beta.as_ref().unwrap()[0];
            solves += usize::from(last != *b);
            last.clone_from(b);
        }
    }
    assert!(solves > 100, "{solves}");
}

/// A level the target has left for good is followed with no half-life too,
/// where a store that let nothing go would be 20 off at the median to the end:
/// within one deviation of the noise from 100 rows after the drop on, and
/// within two at 0.9 from 500 on.
#[test]
fn a_real_break_is_followed_with_no_half_life() {
    for (tau, z, rows, most) in [
        (0.5, 0.0, 2_100..2_500, 1.0),
        (0.9, 1.281_551_565_544_600_4, 2_500..6_000, 2.0),
    ] {
        for seed in [1, 2] {
            let mut fit = Robust::new(of_level(tau, f64::INFINITY)).unwrap();
            let (mut off, n) = (0.0, rows.len() as f64);
            for (i, (x, y)) in falls(rows.end, 2_000, seed, BETA).iter().enumerate() {
                let p = fit.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
                if rows.contains(&i) {
                    off += (p - (z - 19.0 + dot(&BETA, x))).abs() / n;
                }
            }
            assert!(off < most, "{tau} {seed}: {off}");
        }
    }
}

/// Rows let go by a false alarm leave a level of the rows the bet was won
/// with, and not the next row's own: rows a deviation over a median win it,
/// and the three after them are served within half a deviation of the truth.
#[test]
fn after_a_false_alarm_the_level_is_no_one_rows() {
    for seed in 1..=4 {
        let mut fit = Robust::new(of_level(0.5, f64::INFINITY)).unwrap();
        let (mut won, mut after) = (None, Vec::new());
        for (i, (x, y)) in falls(3_100, usize::MAX, seed, BETA).iter().enumerate() {
            let truth = 1.0 + dot(&BETA, x);
            let high = i >= 3_000 && won.is_none();
            let (y, held) = (if high { truth + 1.0 } else { *y }, fit.level[0].held());
            let p = fit.step(x, &[Some(y)], 1.0, 1.0).pred[0];
            if won.is_some_and(|at| i <= at + 3) {
                after.push(p - truth);
            } else if high && fit.level[0].held() < 0.5 * held {
                won = Some(i);
            }
        }
        assert_eq!(after.len(), 3, "{seed}: {won:?}");
        assert!(after.iter().all(|e| e.abs() < 0.5), "{seed}: {after:?}");
    }
}

/// A row that `min_weight` withholds is scored as it would have been served:
/// the store, and its bet, are those of the fit that serves every row.
#[test]
fn a_row_withheld_by_its_weight_is_scored_as_served() {
    let c = cfg(f64::INFINITY, 0);
    let mut m = Robust::new(c.clone()).unwrap();
    let mut held = Robust::new(RobustCfg {
        min_weight: 1e9,
        ..c
    })
    .unwrap();
    for (i, row) in stream(600, 5, 1, false).iter().enumerate() {
        m.step(&row.x, &row.y, 1.0, 1.0);
        let out = held.step(&row.x, &row.y, 1.0, 1.0);
        assert!(out.pred[0].is_nan());
        assert_eq!(m.level, held.level, "row {i}");
    }
    assert!(m.level[0].held() > 500.0);
}
