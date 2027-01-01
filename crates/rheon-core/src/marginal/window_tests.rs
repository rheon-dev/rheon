//! A window's pairs against their definition over its rows, and a state
//! saved before its sums were its own against the model that ran on.

use super::window::{MarginalMoments, Windowed};
use super::*;
use crate::window::{Aggregate, Live};
use crate::{ModelState, SplitMix64, Stamp};

const P: usize = 3;
const T: usize = 2;

fn cfg(window: f64, every: Option<f64>, half_life: f64) -> MarginalCfg {
    MarginalCfg {
        n_features: P,
        n_targets: T,
        decay: Decay::Halflife(half_life),
        min_weight: vec![0.0; T],
        lags: vec![1, 3],
        serial_rule: None,
        cross_lags: Some(vec![3]),
        bins: None,
        feature_moments: FeatureMomentLayout::PerTarget,
        window: Some(window),
        window_every: every,
        max_rows_between_snapshots: None,
    }
}

#[derive(Clone)]
struct Row {
    x: [f64; P],
    y: [Option<f64>; T],
    d: f64,
    w: f64,
}

/// A stream with a feature that holds one value for stretches longer than
/// the window, a target often absent, uneven steps, a gap past the window
/// now and then, and a value `far` off on some rows.
fn stream(n: usize, far: f64) -> Vec<Row> {
    let mut g = SplitMix64::new(1205);
    (0..n)
        .map(|i| {
            let spike = if i % 71 == 40 { far } else { 0.0 };
            let x = [
                5.0 + g.uniform() + spike,
                if i % 90 < 50 { 0.3 } else { g.uniform() },
                g.uniform() - 0.5,
            ];
            let y = [
                Some(2.0 * x[0] - x[2] + 0.2 * g.uniform()),
                (i % 3 != 1).then(|| x[1] + g.uniform()),
            ];
            let d = match i {
                0 => 0.0,
                i if i % 97 == 96 => 60.0,
                _ => 0.5 + g.uniform(),
            };
            Row {
                x,
                y,
                d,
                w: 0.5 + g.uniform(),
            }
        })
        .collect()
}

/// What a pair reads, `NaN` as its own bits.
fn numbers(p: &Pair) -> Vec<(&'static str, f64)> {
    let mut out = vec![
        ("n_eff", p.n_eff),
        ("n_kish", p.n_kish),
        ("mean_x", p.mean_x),
        ("mean_y", p.mean_y),
        ("var_x", p.var_x),
        ("var_y", p.var_y),
        ("cov", p.cov),
    ];
    for (name, v) in [
        ("lag_xx", &p.lag_corr_xx),
        ("lag_yy", &p.lag_corr_yy),
        ("lag_xy", &p.lag_corr_xy),
        ("lag_yx", &p.lag_corr_yx),
    ] {
        out.extend(v.iter().map(|&v| (name, v)));
    }
    out
}

fn assert_near(a: &Pair, b: &Pair, tol: f64, what: &str) {
    for ((name, got), (_, want)) in numbers(a).into_iter().zip(numbers(b)) {
        let near = (got - want).abs() <= tol * want.abs().max(1.0);
        assert!(
            near || got.is_nan() && want.is_nan(),
            "{what}: {name} {got} against {want}"
        );
    }
}

/// Each statistic of a pair, summed over the window's rows from their
/// definition: the weights decayed to the newest row, and each lagged product
/// about the window's means over the rows whose partner was learned.
fn definition(rows: &[Row], from: usize, half_life: f64, (t, j): (usize, usize)) -> Pair {
    let mut age = 0.0;
    let mut ws = vec![0.0; rows.len()];
    for i in (from..rows.len()).rev() {
        ws[i] = rows[i].w * 0.5f64.powf(age / half_life);
        age += rows[i].d;
    }
    let own: Vec<usize> = (from..rows.len())
        .filter(|&i| rows[i].y[t].is_some())
        .collect();
    let (x, y) = (|i: usize| rows[i].x[j], |i: usize| rows[i].y[t].unwrap());
    let w: f64 = own.iter().map(|&i| ws[i]).sum();
    let mean = |f: &dyn Fn(usize) -> f64| own.iter().map(|&i| ws[i] * f(i)).sum::<f64>() / w;
    let (mx, my) = (mean(&x), mean(&y));
    let (var_x, var_y) = (
        mean(&|i| (x(i) - mx).powi(2)),
        mean(&|i| (y(i) - my).powi(2)),
    );
    let corr = |v: f64, d: f64| if d > 0.0 { v / d } else { f64::NAN };
    let back = |i: usize, l: usize| i.checked_sub(l);
    let xb = |i, l| back(i, l).map_or(0.0, |b| rows[b].x[j] - mx);
    let yb = |i, l| {
        back(i, l)
            .and_then(|b| rows[b].y[t])
            .map_or(0.0, |v| v - my)
    };
    let sd = var_x.sqrt() * var_y.sqrt();
    Pair {
        n_eff: w,
        n_kish: w * w / own.iter().map(|&i| ws[i] * ws[i]).sum::<f64>(),
        mean_x: mx,
        mean_y: my,
        var_x,
        var_y,
        cov: mean(&|i| (x(i) - mx) * (y(i) - my)),
        lag_corr_xx: [1, 3]
            .map(|l| corr(mean(&|i| (x(i) - mx) * xb(i, l)), var_x))
            .to_vec(),
        lag_corr_yy: [1, 3]
            .map(|l| corr(mean(&|i| (y(i) - my) * yb(i, l)), var_y))
            .to_vec(),
        lag_corr_xy: vec![corr(mean(&|i| (x(i) - mx) * yb(i, 3)), sd)],
        lag_corr_yx: vec![corr(mean(&|i| (y(i) - my) * xb(i, 3)), sd)],
        ..Marginal::new(cfg(1.0, None, 1.0)).unwrap().pair(t, j)
    }
}

/// Every pair of a window is its definition over the window's rows, at a
/// block a row and at a coarse cadence, with a half-life and without, past
/// values far off that have left; a feature held over the window has a
/// variance and a covariance of exactly 0.
#[test]
fn a_windows_pairs_are_their_definition_over_its_rows() {
    for (every, half_life, far) in [
        (None, f64::INFINITY, 1e3),
        (None, 9.0, 0.0),
        (Some(4.0), 9.0, 1e3),
        (Some(4.0), f64::INFINITY, 0.0),
    ] {
        let rows = stream(420, far);
        let mut m = Marginal::new(cfg(20.0, every, half_life)).unwrap();
        let (mut held, mut parts) = (0, [0; 3]);
        for i in 0..rows.len() {
            let r = &rows[i];
            m.step(&r.x, &r.y, r.d, r.w);
            // The rows a read holds: every block whose first row is inside.
            let from = i + 1 - rows_held(&m, &rows[..=i]);
            parts[m.older().0.iter().flatten().count()] += 1;
            if i < 5 || (from..=i).filter(|&i| rows[i].y[1].is_some()).count() < 2 {
                continue;
            }
            for t in 0..T {
                for j in 0..P {
                    let (got, want) = (
                        m.pair(t, j),
                        definition(&rows[..=i], from, half_life, (t, j)),
                    );
                    let what = format!("{every:?} {half_life} row {i} pair {t} {j}");
                    let moved = |f: fn(&Row) -> f64| {
                        let mut v = (from..=i)
                            .filter(|&i| rows[i].y[t].is_some())
                            .map(|i| f(&rows[i]));
                        let first = v.next();
                        v.any(|v| Some(v) != first)
                    };
                    if j == 1 && !moved(|r| r.x[1]) {
                        held += 1;
                        assert_eq!((got.var_x, got.cov), (0.0, 0.0), "{what}");
                        assert_eq!(got.mean_x, 0.3, "{what}");
                        continue;
                    }
                    // The lag moments are about the stream's first values, so
                    // a far one in the window costs them its square's digits.
                    let spike = (from.saturating_sub(3)..=i).any(|i| rows[i].x[0] > 100.0);
                    let tol = if spike { 1e-7 } else { 1e-11 };
                    assert_near(&got, &want, tol, &what);
                }
            }
        }
        assert!(held > 50, "{held} reads of a held feature");
        assert!(
            parts[1] > 0 && (every.is_none() || parts[2] > 0),
            "{parts:?}"
        );
    }
}

/// How many of `rows` the window holds, by the count of learned rows of the
/// target on every row.
fn rows_held(m: &Marginal, rows: &[Row]) -> usize {
    assert!(rows.iter().all(|r| r.y[0].is_some()));
    m.target_sums(0).2 as usize
}

/// What a state saved before the window's sums were its own kept of its lag
/// moments.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Lags {
    /// About the origin, with the sides over the matched rows.
    Whole,
    /// About the origin, those sides started at a load partway.
    Joining,
    /// About the origin, without them.
    Bare,
    /// About the running means.
    Running,
}

/// The model such a build ran: its sums over every row, a snapshot of them
/// before each row, and the runs of held values.
struct Before {
    m: Marginal,
    cfg: MarginalCfg,
    snaps: crate::Snapshots<MarginalMoments>,
    clock: f64,
    lags: Lags,
    rows: usize,
}

impl Before {
    fn new(cfg: MarginalCfg, lags: Lags) -> Self {
        let mut m = Marginal::new(MarginalCfg {
            window: None,
            window_every: None,
            ..cfg.clone()
        })
        .unwrap();
        m.lag = Some(Box::new(
            crate::MarginalLags::with_origin(
                P,
                T,
                cfg.lags.clone(),
                cfg.cross_lags.clone(),
                false,
                lags != Lags::Running,
            )
            .unwrap(),
        ));
        (m.x_runs, m.y_runs) = (crate::Runs::new(P * T), crate::Runs::new(T));
        if !cfg.decay.decays() {
            m.qt_lo = vec![0.0; T];
        }
        let snaps = crate::Snapshots::with_cadence(cfg.window.unwrap(), cfg.cadence()).unwrap();
        Self {
            m,
            cfg,
            snaps,
            clock: 0.0,
            lags,
            rows: 0,
        }
    }

    fn sums(&mut self, lam: f64) -> MarginalMoments {
        let kept = self.lags == Lags::Whole || self.lags == Lags::Joining && self.rows >= 100;
        let mut s = self.m.beside(&[], &[], lam, 0.0).1.sums();
        if let Some(lag) = s.lag.as_mut().filter(|_| !kept) {
            lag.forget_sides();
        }
        if lam == 1.0 {
            s.qt_lo.clone_from(&self.m.qt_lo);
        }
        s
    }

    fn step(&mut self, r: &Row) {
        let now = self.snaps.next_at(self.clock, r.d).stamp;
        let whole = self.sums(1.0);
        self.snaps.settle(now, self.clock, || whole);
        let lam = self.m.cfg.decay.factor(r.d);
        if self.lags == Lags::Joining && self.rows == 100 {
            self.m.lag.as_mut().unwrap().start_sides();
        }
        let sums = self.sums(lam);
        self.snaps
            .learn_decayed(&mut self.clock, r.d, &[lam], || sums);
        self.rows += 1;
        let m = &mut self.m;
        if r.w > 0.0 {
            m.lag.as_mut().unwrap().fix_origin(&r.x, &r.y);
        }
        m.learn_lags(&r.x, &r.y, lam, r.w);
        for t in (0..T).filter(|&t| r.y[t].is_some()) {
            let n = m.rows_t[t] + 1;
            m.y_runs.track_one(T, t, r.y[t].unwrap(), n);
            for (j, &x) in r.x.iter().enumerate() {
                m.x_runs.track_one(P * T, t * P + j, x, n);
            }
            if let Some(lo) = m.qt_lo.get_mut(t) {
                let mut q = m.qt[t];
                crate::sqsum::add_pair_plain(&mut q, lo, lam, r.w);
            }
        }
        m.learn(&r.x, &r.y, lam, r.w);
        m.lag.as_mut().unwrap().push(&r.x, &r.y);
    }

    /// Its state, as a file of it reads.
    fn state(&self) -> crate::State {
        let mut m = self.m.clone();
        m.cfg = self.cfg.clone();
        if self.lags == Lags::Bare {
            m.lag.as_mut().unwrap().forget_sides();
        }
        let bytes = rmp_serde::to_vec_named(&self.snaps).unwrap();
        m.win = Some(Windowed {
            clock: self.clock,
            snaps: rmp_serde::from_slice(&bytes).unwrap(),
        });
        crate::State::new(ModelState::Marginal(Box::new(m)))
    }

    /// Its lag correlation of feature `j`, or of the target, at the `li`-th
    /// lag, by the rule it was read by: the moments since the window's edge,
    /// about the window's means where they were about the origin, and as they
    /// stood where they were about the running means.
    fn lag_corr(&self, (t, j): (usize, usize), li: usize, p: &Pair) -> (f64, f64) {
        let (f, then) = self.snaps.cut(self.clock, self.m.cfg.decay, 0).unwrap();
        let (w, wo) = (self.m.wt[t], f * then.wt[t]);
        let cut = |now: f64, then: f64| (w * now - wo * then) / (w - wo);
        let (now, old) = (self.m.lag.as_ref().unwrap(), then.lag.as_ref().unwrap());
        let (mut xx, mut yy) = (
            cut(now.cxx(li, t, j), old.cxx(li, t, j)),
            cut(now.cyy(li, t), old.cyy(li, t)),
        );
        if let Some(o) = now.origin() {
            xx -= (p.mean_x - o.x(j)) * cut(now.side_x(li, t, j), old.bx(li, t, j));
            yy -= (p.mean_y - o.y(t)) * cut(now.side_y(li, t), old.by(li, t));
        }
        (xx / p.var_x, yy / p.var_y)
    }
}

/// A state saved before the window's sums were its own loads as the window
/// it held: every pair as the model that ran on reads it, and the lag moments
/// as they read, or, where they were about the running means, nearer to the
/// window's; and once its last row has left, everything is the running
/// model's.
#[test]
fn a_state_of_prefixes_loads_as_the_window_it_was() {
    let rows = stream(320, 0.0);
    let mut off = (0.0, 0.0, 0);
    for every in [None, Some(4.0)] {
        for half_life in [f64::INFINITY, 9.0] {
            for lags in [Lags::Whole, Lags::Joining, Lags::Bare, Lags::Running] {
                for at in [6, 57, 110, 140, 193] {
                    let c = cfg(20.0, every, half_life);
                    let (mut old, mut runs) =
                        (Before::new(c.clone(), lags), Marginal::new(c).unwrap());
                    for r in &rows[..at] {
                        old.step(r);
                        runs.step(&r.x, &r.y, r.d, r.w);
                    }
                    let what = format!("{every:?} {half_life} {lags:?} at {at}");
                    let mut m = Marginal::restore(&old.state()).unwrap();
                    let kept = lags == Lags::Whole || lags == Lags::Joining && at >= 140;
                    let bare = |p: &Pair| Pair {
                        lag_corr_xx: Vec::new(),
                        lag_corr_yy: Vec::new(),
                        lag_corr_xy: Vec::new(),
                        lag_corr_yx: Vec::new(),
                        ..p.clone()
                    };
                    for (t, j) in (0..T).flat_map(|t| (0..P).map(move |j| (t, j))) {
                        let (a, b) = (m.pair(t, j), runs.pair(t, j));
                        assert_near(&bare(&a), &bare(&b), 1e-11, &what);
                        if kept {
                            assert_near(&a, &b, 1e-10, &what);
                        } else if at > 20 && a.var_x > 0.0 {
                            for li in 0..2 {
                                let (xx, yy) = old.lag_corr((t, j), li, &a);
                                for (got, was, want) in [
                                    (a.lag_corr_xx[li], xx, b.lag_corr_xx[li]),
                                    (a.lag_corr_yy[li], yy, b.lag_corr_yy[li]),
                                ] {
                                    if lags == Lags::Running {
                                        assert!(got.abs() <= 1.0, "{what}: {got}");
                                        off.0 += (got - want).abs();
                                        off.1 += (was - want).abs();
                                        off.2 += 1;
                                    } else {
                                        assert!((got - was).abs() <= 1e-10, "{what}: {got} {was}");
                                    }
                                }
                            }
                        }
                    }
                    let again = Marginal::restore(&m.state()).unwrap();
                    assert_eq!(again, m, "{what}: saved again");
                    for r in &rows[at..at + 60] {
                        let (a, b) = (
                            m.step(&r.x, &r.y, r.d, r.w),
                            runs.step(&r.x, &r.y, r.d, r.w),
                        );
                        assert!((a.n_eff - b.n_eff).abs() <= 1e-11 * b.n_eff, "{what}");
                    }
                    for (t, j) in (0..T).flat_map(|t| (0..P).map(move |j| (t, j))) {
                        assert_near(&m.pair(t, j), &runs.pair(t, j), 1e-10, &what);
                    }
                }
            }
        }
    }
    assert!(
        off.0 < 0.8 * off.1 && off.0 < 0.1 * f64::from(off.2),
        "{off:?}"
    );
}

/// A far value among the rows before the window leaves any number in lag
/// moments kept about the running means: what is filled in for them past what
/// a correlation can be is withheld, saved and loaded again as well, until
/// the window holds its own rows alone.
#[test]
fn a_filled_in_lag_correlation_is_never_past_one() {
    let mut rows = stream(200, 0.0);
    rows[70].x[0] = 3e4;
    rows[70].y[0] = Some(-2e4);
    let c = cfg(20.0, None, f64::INFINITY);
    let (mut old, mut runs) = (
        Before::new(c.clone(), Lags::Running),
        Marginal::new(c).unwrap(),
    );
    for r in &rows[..110] {
        old.step(r);
        runs.step(&r.x, &r.y, r.d, r.w);
    }
    let mut m = Marginal::restore(&old.state()).unwrap();
    let (mut withheld, mut after) = (0, 0);
    for r in &rows[110..] {
        m = Marginal::restore(&m.state()).unwrap();
        let filled = m.lags_filled();
        for (t, j) in (0..T).flat_map(|t| (0..P).map(move |j| (t, j))) {
            let (a, b) = (m.pair(t, j), runs.pair(t, j));
            if !filled {
                assert_near(&a, &b, 1e-8, "after the window");
                after += 1;
                continue;
            }
            let all = [
                &a.lag_corr_xx,
                &a.lag_corr_yy,
                &a.lag_corr_xy,
                &a.lag_corr_yx,
            ];
            for v in all.into_iter().flatten() {
                assert!(v.is_nan() || v.abs() <= 1.0, "{t} {j}: {v}");
                withheld += usize::from(v.is_nan() && a.var_x > 0.0);
            }
        }
        m.step(&r.x, &r.y, r.d, r.w);
        runs.step(&r.x, &r.y, r.d, r.w);
    }
    assert!(withheld > 20 && after > 100, "{withheld} {after}");
}

/// Past a value so far off that the subtraction kept no digit of its
/// column's variance, such a state loads with that variance as it read: lost
/// on the target, 0 on a feature, and the covariance kept; and a target the
/// window holds no row of loads with none.
#[test]
fn a_loaded_window_reads_a_lost_variance_as_it_did() {
    for on_target in [true, false] {
        let mut rows = stream(150, 0.0);
        for r in &mut rows[120..] {
            r.y[1] = None;
        }
        let spiked = &mut rows[90];
        if on_target {
            spiked.y[0] = Some(1e8);
        } else {
            spiked.x[0] = 1e8;
        }
        let c = cfg(20.0, None, f64::INFINITY);
        let (mut old, mut runs) = (
            Before::new(c.clone(), Lags::Whole),
            Marginal::new(c).unwrap(),
        );
        for r in &rows {
            old.step(r);
            runs.step(&r.x, &r.y, r.d, r.w);
        }
        let m = Marginal::restore(&old.state()).unwrap();
        let (a, b) = (m.pair(0, 0), runs.pair(0, 0));
        assert!((a.cov - b.cov).abs() < 1e-5, "{} against {}", a.cov, b.cov);
        if on_target {
            assert!(a.var_y.is_nan(), "{}", a.var_y);
            assert!((a.var_x - b.var_x).abs() < 1e-11);
        } else {
            assert_eq!(a.var_x, 0.0);
            assert!((a.var_y - b.var_y).abs() < 1e-11);
        }
        assert!(b.var_x > 0.0 && b.var_y > 0.0);
        assert_eq!((m.pair(1, 0).n_eff, m.target_kish(1)), (0.0, 0.0));
        assert!(m.pair(1, 0).mean_x.is_nan());
    }
}

/// Sums pooled in the blocks' own words are those pooled as structs, to the
/// bit, with lag moments and without: rows alone, sums, a target with no
/// weight on either side, and means a rounding apart.
#[test]
fn sums_pooled_in_place_are_those_pooled_as_structs() {
    use crate::window::words_of as words;
    let mut taken = 0;
    for with_lags in [true, false] {
        let mut c = cfg(1e9, None, 7.0);
        if !with_lags {
            (c.lags, c.cross_lags) = (Vec::new(), None);
        }
        let mut m = Marginal::new(c).unwrap();
        let mut entries: Vec<MarginalMoments> = Vec::new();
        for (i, r) in stream(40, 1e6).iter().enumerate() {
            let mut r = r.clone();
            if i % 9 < 3 {
                r.y[1] = None;
            }
            r.x[2] = 1e9 * (1.0 + f64::EPSILON * (i % 3) as f64);
            m.step(&r.x, &r.y, r.d, r.w);
            entries.push(m.beside(&r.x, &r.y, 1.0, r.w).1.sums());
            entries.extend(m.win.as_ref().unwrap().snaps.iter().last().map(|(s, _)| s));
        }
        entries.push(entries[0].emptied());
        for newer in entries.iter().filter(|s| s.rows.is_some()).step_by(3) {
            for block in &entries {
                let mut want = newer.clone();
                want.pool_in(block, &[0.7], true);
                let ((a, of), (b, its)) = (words(newer), words(block));
                let mut out = vec![f64::NAN; a.len()];
                let took = MarginalMoments::pool_words(&mut out, (&a, &of), (&b, &its), &[0.7]);
                assert!(took, "{of:?} {its:?}");
                taken += 1;
                let bits = |v: &[f64]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&out), bits(&words(&want).0));
            }
        }
    }
    assert!(taken > 1000, "{taken}");
}

/// A late row goes into the window at its own place: the pairs are those of
/// the same rows learned in order.
#[test]
fn a_late_row_joins_the_block_of_its_time() {
    for every in [None, Some(4.0)] {
        let mut c = cfg(20.0, every, f64::INFINITY);
        (c.lags, c.cross_lags) = (Vec::new(), None);
        let (mut late, mut whole) = (Marginal::new(c.clone()).unwrap(), Marginal::new(c).unwrap());
        let rows = stream(200, 0.0);
        let mut at = 0.0;
        for (i, r) in rows.iter().enumerate() {
            at += 0.5;
            for (m, first) in [(&mut late, false), (&mut whole, true)] {
                let mut step = |r: &Row, at: f64, d: f64| {
                    m.stamp_next(Stamp::from(at));
                    m.step(&r.x, &r.y, d, r.w);
                };
                let own = &rows[(i + 7) % rows.len()];
                let extra = i % 5 == 4;
                if first && extra {
                    step(own, at - 0.25, 0.25);
                    step(r, at, 0.25);
                } else {
                    step(r, at, if i == 0 { 0.0 } else { 0.5 });
                    if extra {
                        step(own, at - 0.25, 0.0);
                    }
                }
            }
            if every.is_none() {
                for (t, j) in (0..T).flat_map(|t| (0..P).map(move |j| (t, j))) {
                    assert_near(
                        &late.pair(t, j),
                        &whole.pair(t, j),
                        1e-12,
                        &format!("row {i}"),
                    );
                }
            }
        }
        assert!((late.n_eff() - whole.n_eff()).abs() < 3.0);
    }
}
