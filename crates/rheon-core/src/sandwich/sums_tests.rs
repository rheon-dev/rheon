//! What the sums hold, from the definitions over the rows folded: each row's
//! score at its present weight (its weight times the product of the decays
//! since), the lag sums over the rows before it in its run, the clusters'
//! score sums, the cover's squared weights, and a quantile fit's density.
//! Rows of weight 0, unread inflations, residuals that are not numbers,
//! rows before readiness, plain ageing, session and gap breaks are all
//! among them.

use super::*;

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 11) as f64 / (1u64 << 53) as f64 - 0.5
}

/// A row some sum took, at the weight it has now.
struct Entry {
    z: Vec<f64>,
    /// `w e` at its present weight, `None` for a row the bread alone took.
    we: Option<f64>,
    /// `w` and `w bw` at their present weights.
    w: f64,
    wbw: f64,
    inflation: Option<f64>,
    run: usize,
    cluster: usize,
}

struct Replay {
    d: usize,
    lags: usize,
    rows: Vec<Entry>,
    closed_clusters: Vec<usize>,
    cluster: usize,
    run: usize,
    origin: Option<Vec<f64>>,
}

impl Replay {
    fn new(d: usize, lags: usize) -> Self {
        Self {
            d,
            lags,
            rows: Vec::new(),
            closed_clusters: Vec::new(),
            cluster: 0,
            run: 0,
            origin: None,
        }
    }

    fn decay(&mut self, lam: f64) {
        for r in &mut self.rows {
            r.we = r.we.map(|v| v * lam);
            r.w *= lam;
            r.wbw *= lam;
        }
    }

    fn close_cluster(&mut self) {
        let open = self.cluster;
        if self
            .rows
            .iter()
            .any(|r| r.we.is_some() && r.cluster == open)
        {
            self.closed_clusters.push(open);
            self.cluster += 1;
        }
    }

    fn outer(&self, a: &[f64], b: &[f64], into: &mut [f64], c: f64) {
        for i in 0..self.d {
            for j in 0..self.d {
                into[i * self.d + j] += c * a[i] * b[j];
            }
        }
    }

    fn u(&self, r: &Entry) -> Vec<f64> {
        r.z.iter().map(|z| z * r.we.unwrap()).collect()
    }

    fn check(&self, s: &Sandwich, what: &str) {
        let d = self.d;
        let zero = || vec![0.0; d * d];
        let (mut bread, mut meat, mut hc2) = (zero(), zero(), zero());
        let mut gammas = vec![zero(); self.lags];
        let (mut all, mut ready, mut ready_hc2, mut sum_w) = (0.0, 0.0, 0.0, 0.0);
        let mut folded_hc2 = 0u64;
        let meats: Vec<&Entry> = self.rows.iter().filter(|r| r.we.is_some()).collect();
        for r in &self.rows {
            self.outer(&r.z, &r.z, &mut bread, r.wbw);
            all += r.w * r.w;
            sum_w += r.w;
        }
        for (t, r) in meats.iter().enumerate() {
            let u = self.u(r);
            self.outer(&u, &u, &mut meat, 1.0);
            ready += r.w * r.w;
            if let Some(eps) = r.inflation {
                self.outer(&u, &u, &mut hc2, 1.0 / (eps * eps));
                ready_hc2 += r.w * r.w;
                folded_hc2 += 1;
            }
            for l in 1..=self.lags.min(t) {
                let back = meats[t - l];
                if back.run == r.run {
                    self.outer(&u, &self.u(back), &mut gammas[l - 1], 1.0);
                }
            }
        }
        // Meat rows of the last run, newest first.
        let ring: Vec<Vec<f64>> = meats
            .iter()
            .rev()
            .take_while(|r| r.run == self.run)
            .take(self.lags)
            .map(|r| self.u(r))
            .collect();
        let sum_u = |cluster: usize| {
            let mut s = vec![0.0; d];
            for r in meats.iter().filter(|r| r.cluster == cluster) {
                for (a, b) in s.iter_mut().zip(self.u(r)) {
                    *a += b;
                }
            }
            s
        };
        let mut closed = zero();
        for &c in &self.closed_clusters {
            let v = sum_u(c);
            self.outer(&v, &v, &mut closed, 1.0);
        }
        let open = sum_u(self.cluster);
        let open_rows = meats.iter().filter(|r| r.cluster == self.cluster).count() as u64;

        let size = 1.0
            + meat
                .iter()
                .chain(&bread)
                .fold(0.0f64, |m, v| m.max(v.abs()));
        let same = |got: &[f64], want: &[f64], name: &str| {
            assert_eq!(got.len(), want.len(), "{what}: {name}");
            for (i, (g, w)) in got.iter().zip(want).enumerate() {
                assert!(
                    (g - w).abs() <= 1e-9 * size,
                    "{what}: {name}[{i}] {g} against {w}"
                );
            }
        };
        assert_eq!(
            s.origin,
            self.origin.clone().unwrap_or_default(),
            "{what}: origin"
        );
        same(&s.bread, &bread, "bread");
        same(&s.meat, &meat, "meat");
        assert_eq!(s.gammas.len(), self.lags, "{what}: lags");
        for (l, g) in s.gammas.iter().enumerate() {
            same(g, &gammas[l], &format!("gamma {}", l + 1));
        }
        assert_eq!(s.ring.len(), ring.len(), "{what}: ring");
        for (l, u) in s.ring.iter().enumerate() {
            same(u, &ring[l], &format!("ring {l}"));
        }
        if let Some(v) = &s.variants {
            if !v.meat_hc2.is_empty() {
                same(&v.meat_hc2, &hc2, "hc2");
                assert_eq!(v.meat_folded, folded_hc2, "{what}: hc2 rows");
            }
            if let Some(c) = v.more.as_ref().and_then(|m| m.cluster.as_ref()) {
                same(&c.closed, &closed, "closed");
                same(&c.open, &open, "open");
                assert_eq!(c.open_rows, open_rows, "{what}: open rows");
                assert_eq!(
                    c.clusters,
                    self.closed_clusters.len() as u64,
                    "{what}: clusters"
                );
            }
        }
        if let Some(c) = &s.cover {
            same(&[c.all, c.ready, c.hc2], &[all, ready, ready_hc2], "cover");
            if let Some(w) = c.w {
                same(&[w], &[sum_w], "cover w");
            }
        }
    }
}

/// The sums after every operation are their definitions, with or without the
/// cover (whose bread folds rows the meat does not).
#[test]
fn every_sum_is_its_definition_after_each_operation() {
    let types = [RobustSeType::Hc0, RobustSeType::Hc2, RobustSeType::Cluster];
    for (seed, cover, intercept, lags, weight_sum) in [
        (1u64, false, true, 0usize, false),
        (2, false, true, 3, false),
        (3, true, true, 3, false),
        (4, true, false, 2, true),
        (5, true, true, 1, false),
        (6, false, false, 2, false),
    ] {
        let k = 2;
        let d = k + usize::from(intercept);
        let mut s = Sandwich::with_types(k, intercept, lags, &types);
        if cover {
            s = s.with_cover();
            if weight_sum {
                s = s.with_weight_sum();
            }
        }
        let mut r = Replay::new(d, lags);
        let mut st = seed;
        for t in 0..90 {
            let what = format!("cover {cover} lags {lags} intercept {intercept} step {t}");
            let pick = |st: &mut u64, n: f64| ((lcg(st) + 0.5) * n) as usize;
            let lam = [1.0, 0.9, 0.97][pick(&mut st, 3.0)];
            match pick(&mut st, 12.0) {
                0 => {
                    s.age(lam);
                    r.decay(lam);
                }
                1 => {
                    s.close_cluster();
                    r.close_cluster();
                }
                2 => {
                    s.clear_lags();
                    r.run += 1;
                }
                _ => {}
            }
            let x = vec![4.0 + lcg(&mut st), -2.0 + lcg(&mut st)];
            let e = if pick(&mut st, 7.0) == 0 {
                f64::NAN
            } else {
                1.0 + lcg(&mut st)
            };
            let w = if pick(&mut st, 9.0) == 0 {
                0.0
            } else {
                1.0 + lcg(&mut st)
            };
            let bw = [1.0, 0.0, 0.6][pick(&mut st, 3.0)];
            let inflation = [f64::NAN, 0.5, 1.0, 1.7, f64::INFINITY][pick(&mut st, 5.0)];
            let ready = pick(&mut st, 4.0) != 0;
            if cover {
                s.update_scored_ready(&x, e, bw, lam, w, inflation, ready);
            } else {
                s.update_scored(&x, e, bw, lam, w, inflation);
            }
            let meat = (ready || !cover) && e.is_finite();
            r.decay(lam);
            if (meat || cover) && w > 0.0 {
                let c = r
                    .origin
                    .get_or_insert_with(|| if intercept { x.clone() } else { Vec::new() });
                let z = if intercept {
                    std::iter::once(1.0)
                        .chain(x.iter().zip(c.iter()).map(|(v, c)| v - c))
                        .collect()
                } else {
                    x.clone()
                };
                let (run, cluster) = (r.run, r.cluster);
                r.rows.push(Entry {
                    z,
                    we: meat.then_some(w * e),
                    w,
                    wbw: w * bw,
                    inflation: (inflation.is_finite() && inflation >= 1.0).then_some(inflation),
                    run,
                    cluster,
                });
            }
            r.check(&s, &what);
        }
    }
}

/// The residuals' quantile at level `l` over `(value, weight)`: the first
/// value in order whose cumulated weight reaches `l` of the total.
fn weighted_quantile(rows: &mut [(f64, f64)], l: f64) -> f64 {
    rows.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total: f64 = rows.iter().map(|r| r.1).sum();
    let mut sum = 0.0;
    for &(v, w) in rows.iter() {
        sum += w;
        if sum >= l * total {
            return v;
        }
    }
    rows.last().unwrap().0
}

/// A quantile fit's density, from its definition: each row's kernel term at
/// the bandwidth of the rows up to it, the Kish count, the weighted standard
/// deviation of `y`, and the quartiles of the residuals on their sides of 0.
#[test]
fn a_quantile_fits_density_is_its_definition() {
    use crate::special::ndtri;
    for (seed, tau, cover) in [
        (11u64, 0.5, false),
        (12, 0.25, false),
        (13, 0.75, true),
        (14, 0.1, true),
        (15, 0.9, false),
        (16, 0.3, true),
    ] {
        let mut s = Sandwich::new(1, true, 0).with_quantile(tau);
        if cover {
            s = s.with_cover();
        }
        // The two sketches the quartiles are read from, at the levels their
        // shares of 0 put them: the sketches themselves are tested on their
        // own, the quartiles against the exact ones below.
        let mut st = seed;
        let (up, down) = quartile_levels(tau);
        let sketch = |l: &[f64]| {
            crate::EwQuantile::bounded(if l.is_empty() { &[0.5] } else { l }, 4).unwrap()
        };
        let (mut pos, mut neg) = (sketch(&up), sketch(&down));
        let (mut w1, mut w2) = (0.0f64, 0.0f64);
        let mut ysum: f64;
        let mut ys: Vec<(f64, f64)> = Vec::new();
        let mut es: Vec<(f64, f64)> = Vec::new();
        let (mut kde, mut kde_w) = (0.0f64, 0.0f64);
        let mut terms = 0;
        for t in 0..400 {
            let x = [lcg(&mut st)];
            let e = if t % 17 == 3 {
                0.0
            } else if t % 29 == 5 {
                f64::NAN
            } else {
                (lcg(&mut st) - (tau - 0.5)) * (1.0 + x[0].abs())
            };
            let y = if t % 31 == 7 {
                f64::NAN
            } else {
                2.0 * x[0] + 3.0 * lcg(&mut st)
            };
            let w = 1.0 + 0.6 * lcg(&mut st);
            let lam = 0.99;
            let ready = t % 5 != 2;
            s.update_quantile_ready(&x, e, y, lam, w, ready);
            // Every sum ages; a row whose residual and target are numbers
            // is folded where the sandwich takes the row at all.
            for v in ys.iter_mut().chain(es.iter_mut()) {
                v.1 *= lam;
            }
            w1 *= lam;
            w2 *= lam * lam;
            kde *= lam;
            kde_w *= lam;
            pos.age(lam);
            neg.age(lam);
            let taken = cover || (ready && e.is_finite());
            if taken && e.is_finite() && y.is_finite() {
                w1 += w;
                w2 += w * w;
                ys.push((y, w));
                es.push((e, w));
                if e > 0.0 {
                    pos.add(e, w);
                } else {
                    neg.add(-e, w);
                }
                ysum = ys.iter().map(|v| v.0 * v.1).sum();
                let n = w1 * w1 / w2;
                let hn = hall_sheather(n, tau);
                let mean = ysum / w1;
                let ss: f64 = ys.iter().map(|v| v.1 * (v.0 - mean).powi(2)).sum();
                let q = |l: f64| -> Option<f64> {
                    if l > tau {
                        pos.get(up.iter().position(|&u| u == (l - tau) / (1.0 - tau))?)
                    } else if l < tau {
                        neg.get(down.iter().position(|&u| u == (tau - l) / tau)?)
                            .map(|v| -v)
                    } else {
                        Some(0.0)
                    }
                };
                if tau - hn > 0.0 && tau + hn < 1.0 {
                    if let (Some(q3), Some(q1)) = (q(0.75), q(0.25)) {
                        let scale = (ss / w1).sqrt().min((q3 - q1) / 1.34);
                        let h = scale * (ndtri(tau + hn) - ndtri(tau - hn));
                        if h > 0.0 {
                            let u: f64 = e / h;
                            let k = if u.abs() <= 1.0 {
                                0.75 * (1.0 - u) * (1.0 + u)
                            } else {
                                0.0
                            };
                            kde += w * k / h;
                            kde_w += w;
                            terms += 1;
                        }
                    }
                }
            }
            if ys.is_empty() {
                continue;
            }
            ysum = ys.iter().map(|v| v.0 * v.1).sum();
            let dens = s.more().unwrap().density.as_ref().unwrap();
            let mean = ysum / w1;
            let ss: f64 = ys.iter().map(|v| v.1 * (v.0 - mean).powi(2)).sum();
            for (got, want, name) in [
                (dens.w, w1, "w"),
                (dens.w2, w2, "w2"),
                (dens.y_mean, mean, "mean"),
                (dens.y_ss, ss, "ss"),
                (dens.kde, kde, "kde"),
                (dens.kde_w, kde_w, "kde_w"),
            ] {
                assert!(
                    (got - want).abs() <= 1e-9 * want.abs().max(1.0),
                    "tau {tau} row {t}: {name} {got} against {want}"
                );
            }
            match dens.density() {
                Some(f) => assert!((f - kde / kde_w).abs() <= 1e-9 * f, "{f}"),
                None => assert!(kde == 0.0, "no density with terms: {kde}"),
            }
        }
        assert!(terms > 200, "{terms}");
        // Each quartile is the quantile of the residuals on its own side of
        // 0, at the level its share `tau` below 0 puts it: `Q+((l - tau) /
        // (1 - tau))` above, `-Q-((tau - l) / tau)` below, 0 at `tau`;
        // within the sketch's error.
        let dens = s.more().unwrap().density.as_ref().unwrap();
        for l in [0.25, 0.75] {
            let got = dens.quartile(l).unwrap();
            let side = |positive: bool| -> Vec<(f64, f64)> {
                es.iter()
                    .filter(|v| (v.0 > 0.0) == positive)
                    .map(|v| (v.0.abs(), v.1))
                    .collect()
            };
            let want = if l > tau {
                weighted_quantile(&mut side(true), (l - tau) / (1.0 - tau))
            } else if l < tau {
                -weighted_quantile(&mut side(false), (tau - l) / tau)
            } else {
                0.0
            };
            assert!(
                (got - want).abs() <= 0.03 * want.abs() + 0.01,
                "tau {tau} level {l}: {got} against {want}"
            );
        }
    }
}
