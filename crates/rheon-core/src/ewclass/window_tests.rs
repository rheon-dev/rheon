//! `ew_class`'s window against its definition over the rows inside it, and a
//! state saved before its sums were its own against the model that ran on.

use super::window::{ClassMoments, Windowed};
use super::*;
use crate::window::{Aggregate, FirstRows, Live, Product};
use crate::{ModelState, OnlineModel, SplitMix64, Stamp};

const K: usize = 3;
const C: usize = 3;

fn cfg(covariance: Covariance, window: f64, every: Option<f64>, half_life: f64) -> EwClassCfg {
    EwClassCfg {
        n_features: K,
        n_classes: C,
        decay: Decay::Halflife(half_life),
        min_weight: 0.0,
        covariance,
        precision_prior: 0.2,
        window: Some(window),
        window_every: every,
        max_rows_between_snapshots: None,
        shrinkage: None,
    }
}

#[derive(Clone, Debug)]
pub(super) struct Row {
    x: Vec<f64>,
    label: Option<usize>,
    d: f64,
    w: f64,
}

impl Row {
    fn y(&self) -> [Option<f64>; 1] {
        [self.label.map(|c| c as f64)]
    }
}

/// Rows of `C` classes a little apart, a third class rare, some unlabelled,
/// a feature that holds one value for stretches longer than the window,
/// uneven steps with a gap past the window now and then, and a value `far`
/// off on some rows.
fn stream(n: usize, far: f64, seed: u64) -> Vec<Row> {
    let mut g = SplitMix64::new(seed);
    (0..n)
        .map(|i| {
            let c = if i % 41 < 3 { 2 } else { i % 2 };
            let spike = if i % 71 == 40 { far } else { 0.0 };
            let mut x: Vec<f64> = (0..K).map(|_| 2.0 * g.uniform() - 1.0).collect();
            x[0] += 0.8 * c as f64 + spike;
            if i % 90 < 50 {
                x[1] = 0.3;
            }
            Row {
                x,
                label: (i % 7 != 5).then_some(c),
                d: match i {
                    0 => 0.0,
                    i if i % 97 == 96 => 60.0,
                    _ => 0.5 + g.uniform(),
                },
                w: 0.5 + g.uniform(),
            }
        })
        .collect()
}

/// A class over some rows from its definition: its weight, the sum of its
/// squares, its means and its covariance, and the weight of its first row
/// over its weight, all about the last row's clock.
struct Direct {
    w: f64,
    q: f64,
    m: Vec<f64>,
    c: Vec<f64>,
    first: f64,
}

fn direct(rows: &[Row], from: usize, half_life: f64, class: usize) -> Option<Direct> {
    let mut age = 0.0;
    let mut held: Vec<(&Row, f64)> = Vec::new();
    for r in rows[from..].iter().rev() {
        if r.label == Some(class) && r.w > 0.0 {
            held.push((r, r.w * 0.5f64.powf(age / half_life)));
        }
        age += r.d;
    }
    let w: f64 = held.iter().map(|(_, w)| w).sum();
    let mean = |f: &dyn Fn(&Row) -> f64| held.iter().map(|(r, v)| v * f(r)).sum::<f64>() / w;
    let m: Vec<f64> = (0..K).map(|j| mean(&|r| r.x[j])).collect();
    let c = (0..K * K)
        .map(|ij| mean(&|r| (r.x[ij / K] - m[ij / K]) * (r.x[ij % K] - m[ij % K])))
        .collect();
    let first = held.last()?.1 / w;
    let q = held.iter().map(|(_, w)| w * w).sum();
    Some(Direct { w, q, m, c, first })
}

/// How many of `rows` the window holds, by where its oldest block begins.
fn rows_held(m: &EwClass, rows: &[Row]) -> usize {
    let Some(first) = m.win.as_ref().unwrap().snaps.boundary_stamp() else {
        return 0;
    };
    let first = first.since(Stamp::from(0.0));
    let mut at: f64 = rows.iter().map(|r| r.d).sum();
    let mut held = 0;
    for r in rows.iter().rev() {
        if at < first - 1e-9 {
            break;
        }
        held += 1;
        at -= r.d;
    }
    held
}

/// Every class of a window is its definition over the window's rows, at a
/// block a row and at a coarse cadence, with a half-life and without, past
/// values far off that have left; a feature held over a class's rows has no
/// variance there at all.
#[test]
fn a_windows_classes_are_their_definition_over_its_rows() {
    for (every, half_life, far) in [
        (None, f64::INFINITY, 1e6),
        (None, 9.0, 0.0),
        (Some(4.0), 9.0, 1e6),
        (Some(4.0), f64::INFINITY, 0.0),
    ] {
        for covariance in [Covariance::Full, Covariance::Diagonal] {
            let rows = stream(420, far, 1205);
            let mut m = EwClass::new(cfg(covariance, 20.0, every, half_life)).unwrap();
            let (mut held, mut pooled, mut none) = (0, 0, 0);
            for i in 0..rows.len() {
                let r = &rows[i];
                m.step(&r.x, &r.y(), r.d, r.w);
                let from = i + 1 - rows_held(&m, &rows[..=i]);
                let view = m.view();
                pooled += usize::from(view.is_some());
                let (mut kw, mut kq) = (0.0, 0.0);
                for c in 0..C {
                    let what = format!("{covariance:?} {every:?} {half_life} row {i} class {c}");
                    let (full, diag) = match &view {
                        Some(v) => (v.classes.get(c), v.diag.get(c)),
                        None => (m.classes.get(c), m.diag_classes.get(c)),
                    };
                    let (w, means) = match (full, diag) {
                        (Some(m), _) => (m.n_eff(), m.means()),
                        (_, Some(m)) => (m.n_eff(), m.means()),
                        _ => unreachable!(),
                    };
                    let Some(want) = direct(&rows[..=i], from, half_life, c) else {
                        assert_eq!(w, 0.0, "{what}");
                        none += 1;
                        continue;
                    };
                    (kw, kq) = (kw + want.w, kq + want.q);
                    let spike = rows[from..=i].iter().any(|r| r.x[0].abs() > 100.0);
                    let size = |a: usize, b: usize| {
                        let s = |j| if j == 0 && spike { far.max(1.0) } else { 1.0 };
                        s(a) * s(b)
                    };
                    let near = |got: f64, want: f64, size: f64, name: &str| {
                        let by = (got - want).abs();
                        assert!(by <= 1e-12 * size, "{what} {name}: {got} against {want}");
                    };
                    near(w, want.w, want.w, "weight");
                    for j in 0..K {
                        near(means[j], want.m[j], size(j, j).sqrt(), "mean");
                    }
                    let at = |a: usize, b: usize| match (full, diag) {
                        (Some(m), _) => m.cov(a, b),
                        (_, Some(m)) => m.var(a),
                        _ => unreachable!(),
                    };
                    for a in 0..K {
                        for b in 0..=a {
                            if a == b || full.is_some() {
                                near(at(a, b), want.c[a * K + b], size(a, b), "covariance");
                            }
                        }
                    }
                    let own = rows[from..=i].iter().filter(|r| r.label == Some(c));
                    if own.clone().all(|r| r.x[1] == 0.3) {
                        held += 1;
                        assert_eq!((at(1, 1), means[1]), (0.0, 0.3), "{what}");
                    }
                    let scale = match (full, diag) {
                        (Some(m), _) => m.precision_scale(),
                        (_, Some(m)) => m.precision_scale(),
                        _ => unreachable!(),
                    };
                    near(scale, want.first, 1.0, "the prior's share");
                }
                let kish = m.label_kish();
                assert!((kish - kw * kw / kq).abs() <= 1e-11 * kish || kw == 0.0);
            }
            assert!(held > 100, "{held} classes that held a feature");
            assert!(pooled > 200, "{pooled} pooled reads");
            assert!(none > 100, "{none} classes without a row");
        }
    }
}

/// The model a build ran whose window was read by subtraction: its sums over
/// every row, a snapshot of them before each row, each class's first row
/// after each, and the runs of held values.
pub(super) struct Before {
    m: EwClass,
    cfg: EwClassCfg,
    snaps: crate::Snapshots<ClassMoments>,
    firsts: Vec<FirstRows>,
    clock: f64,
}

impl Before {
    fn new(cfg: EwClassCfg) -> Self {
        let mut m = EwClass::new(EwClassCfg {
            window: None,
            window_every: None,
            max_rows_between_snapshots: None,
            ..cfg.clone()
        })
        .unwrap();
        let (k, prior) = (cfg.n_features, cfg.precision_prior);
        for c in &mut m.classes {
            *c = EwCov::with_precision_prior(k, prior).unwrap();
            assert!(c.keeps_runs());
        }
        for c in &mut m.diag_classes {
            *c = EwCovDiag::with_precision_prior(k, prior).unwrap();
            assert!(c.keeps_runs());
        }
        let cadence = crate::Cadence::of(cfg.window_every, cfg.max_rows_between_snapshots);
        Self {
            m,
            snaps: crate::Snapshots::with_cadence(cfg.window.unwrap(), cadence).unwrap(),
            firsts: vec![FirstRows::default(); cfg.n_classes],
            clock: 0.0,
            cfg,
        }
    }

    /// One of the shape of `m`, after rows over `span` clock units.
    pub(super) fn of(m: &EwClass, span: f64) -> Self {
        let mut old = Self::new(m.cfg.clone());
        let mut g = SplitMix64::new(3);
        for i in 0..span as usize {
            old.step(&Row {
                x: (0..m.cfg.n_features).map(|_| g.uniform()).collect(),
                label: Some(i % m.cfg.n_classes),
                d: f64::from(u8::from(i > 0)),
                w: 1.0,
            });
        }
        old
    }

    fn sums(m: &EwClass, lam: f64) -> ClassMoments {
        ClassMoments {
            n_eff: m.n_eff * lam,
            classes: (m.classes.iter())
                .map(|c| crate::Moments::of(c, lam))
                .collect(),
            diag_classes: (m.diag_classes.iter())
                .map(|c| crate::DiagMoments::of(c, lam))
                .collect(),
            of: None,
        }
    }

    fn rows(m: &EwClass, c: usize) -> u64 {
        match m.classes.get(c) {
            Some(cov) => cov.rows_learned(),
            None => m.diag_classes[c].rows_learned(),
        }
    }

    fn step(&mut self, r: &Row) {
        let m = &mut self.m;
        let now = self.snaps.next_at(self.clock, r.d).stamp;
        self.snaps.settle(now, self.clock, || Self::sums(m, 1.0));
        if !m.cfg.decay.decays() {
            m.classes.iter_mut().for_each(EwCov::keep_square_lo);
            (m.diag_classes.iter_mut()).for_each(EwCovDiag::keep_square_lo);
        }
        let lam = m.cfg.decay.factor(r.d);
        self.snaps
            .learn_decayed(&mut self.clock, r.d, &[lam], || Self::sums(m, lam));
        let took = self.snaps.took_last();
        for (c, first) in self.firsts.iter_mut().enumerate() {
            if took {
                first.snapshot(Self::rows(m, c));
            }
            let front = self.snaps.boundary().map(|(_, old)| old);
            let edge = front.and_then(|old| match old.classes.get(c) {
                Some(m) => m.rows,
                None => old.diag_classes[c].rows,
            });
            if let Some(edge) = edge {
                first.trim(edge);
            }
        }
        m.step(&r.x, &r.y(), r.d, r.w);
        if let Some(c) = r.label.filter(|_| r.w > 0.0) {
            let at = self.snaps.product(0).unwrap_or(Product::ONE);
            self.firsts[c].learned(Self::rows(m, c), r.w, at);
        }
    }

    /// Its state, as a file of it reads.
    pub(super) fn state(&self) -> State {
        let mut m = self.m.clone();
        m.cfg = self.cfg.clone();
        let bytes = rmp_serde::to_vec_named(&self.snaps).unwrap();
        m.win = Some(Windowed {
            clock: self.clock,
            snaps: rmp_serde::from_slice(&bytes).unwrap(),
            firsts: Some(self.firsts.clone()),
        });
        State::new(ModelState::EwClass(Box::new(m)))
    }
}

fn assert_near(a: &Step, b: &Step, tol: f64, what: &str) {
    assert!(
        (a.n_eff - b.n_eff).abs() <= tol * b.n_eff.max(1.0),
        "{what}"
    );
    for (p, q) in a.pred.iter().zip(&b.pred) {
        assert!(
            (p - q).abs() <= tol || p.is_nan() && q.is_nan(),
            "{what}: {:?} against {:?}",
            a.pred,
            b.pred
        );
    }
}

/// A state saved before the window's sums were its own loads as the window
/// it held: it scores as the model that ran on does, at the load and after
/// it, saves what it loads, and once its last row has left holds the running
/// model's sums.
#[test]
fn a_state_of_prefixes_loads_as_the_window_it_was() {
    let rows = stream(320, 0.0, 77);
    let mut scored = 0;
    for every in [None, Some(4.0)] {
        for half_life in [f64::INFINITY, 9.0] {
            for covariance in [Covariance::Full, Covariance::Shared, Covariance::Diagonal] {
                for at in [6, 57, 110, 140, 193] {
                    let c = cfg(covariance, 20.0, every, half_life);
                    let mut old = Before::new(c.clone());
                    let mut runs = EwClass::new(c).unwrap();
                    for r in &rows[..at] {
                        old.step(r);
                        runs.step(&r.x, &r.y(), r.d, r.w);
                    }
                    let what = format!("{covariance:?} {every:?} {half_life} at {at}");
                    let mut m = EwClass::restore(&old.state()).unwrap();
                    let again = EwClass::restore(&m.state()).unwrap();
                    assert_eq!(again, m, "{what}: saved again");
                    let kish = (m.label_kish(), runs.label_kish());
                    assert!(
                        (kish.0 - kish.1).abs() <= 1e-10 * kish.1,
                        "{what}: {kish:?}"
                    );
                    for r in &rows[at..at + 60] {
                        let a = m.step(&r.x, &r.y(), r.d, r.w);
                        let b = runs.step(&r.x, &r.y(), r.d, r.w);
                        assert_near(&a, &b, 1e-10, &what);
                        scored += usize::from(a.pred[0].is_finite());
                    }
                }
            }
        }
    }
    assert!(scored > 3000, "{scored}");
}

/// Sums pooled in the blocks' own words are those pooled as structs, to the
/// bit, for whole classes and diagonal ones: rows alone, of a class and of
/// none, sums, classes with no row on either side, and means a rounding
/// apart.
#[test]
fn sums_pooled_in_place_are_those_pooled_as_structs() {
    use crate::window::words_of as words;
    let mut taken = 0;
    for covariance in [Covariance::Full, Covariance::Diagonal] {
        let mut m = EwClass::new(cfg(covariance, 1e9, None, 7.0)).unwrap();
        let mut entries: Vec<ClassMoments> = Vec::new();
        for (i, r) in stream(40, 1e6, 5).iter().enumerate() {
            let mut r = r.clone();
            r.x[2] = 1e9 * (1.0 + f64::EPSILON * (i % 3) as f64);
            m.step(&r.x, &r.y(), r.d, r.w);
            entries.push(m.beside(&r.x, r.label, (1.0, r.w)).1.sums());
            entries.extend(m.win.as_ref().unwrap().snaps.iter().last().map(|(s, _)| s));
        }
        entries.push(entries[0].emptied());
        assert!(entries.iter().any(|s| s.of.is_some_and(|o| o.class == 3)));
        for newer in entries.iter().filter(|s| s.of.is_none()).step_by(3) {
            for block in &entries {
                let mut want = newer.clone();
                want.pool_in(block, &[0.7], true);
                let ((a, of), (b, its)) = (words(newer), words(block));
                let mut out = vec![f64::NAN; a.len()];
                let took = ClassMoments::pool_words(&mut out, (&a, &of), (&b, &its), &[0.7]);
                assert!(took, "{of:?} {its:?}");
                taken += 1;
                let bits = |v: &[f64]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&out), bits(&words(&want).0), "{covariance:?}");
            }
        }
    }
    assert!(taken > 1000, "{taken}");
}

/// A row is written into the ring as the struct it stands for, and counted
/// at the bytes of the sums it becomes.
#[test]
fn a_row_is_written_as_the_struct_it_is() {
    use crate::Footprint;
    use crate::window::{Offer, Pack, Packer, words_of};
    for covariance in [Covariance::Full, Covariance::Diagonal] {
        let mut m = EwClass::new(cfg(covariance, 9.0, None, 7.0)).unwrap();
        m.step(&[0.5; K], &[Some(1.0)], 0.0, 1.0);
        let bytes = m.next_bytes();
        for label in [Some(0), Some(2), None] {
            let live = m.beside(&[1.0, -2.0, 3.0], label, (1.0, 0.7)).1;
            let mut by = Packer::default();
            live.row().write(&mut by);
            assert_eq!(live.row().bytes(), bytes);
            let row = live.row().into_snapshot();
            assert_eq!((row.footprint(), row.n_eff), (bytes, 0.7));
            let mut whole = Packer::default();
            row.pack(&mut whole);
            assert_eq!(by.dims, whole.dims, "{covariance:?} {label:?}");
            assert_eq!(by.words, whole.words, "{covariance:?} {label:?}");
            // As sums it holds the row in its class alone.
            let mut sums = row.emptied();
            assert_eq!(sums.footprint(), bytes);
            sums.pool_in(&row, &[1.0], true);
            let weights: Vec<f64> = (sums.classes.iter().map(|c| c.w))
                .chain(sums.diag_classes.iter().map(|c| c.w))
                .collect();
            let want: Vec<f64> = (0..C)
                .map(|c| if label == Some(c) { 0.7 } else { 0.0 })
                .collect();
            assert_eq!((sums.n_eff, weights), (0.7, want));
            assert_eq!(words_of(&sums).1, words_of(&live.sums()).1);
        }
    }
}

/// The words of a row alone are taken only for its own shape: `false` for
/// sums of another width or another number of classes, and nothing written.
#[test]
fn sums_of_another_shape_are_not_pooled_in_place() {
    use crate::window::words_of as words;
    let sums = |k: usize, n: usize| {
        let mut c = cfg(Covariance::Full, 1e9, None, 7.0);
        (c.n_features, c.n_classes) = (k, n);
        let mut m = EwClass::new(c).unwrap();
        m.step(&vec![1.0; k], &[Some(0.0)], 0.0, 1.0);
        m.beside(&[], None, (1.0, 0.0)).1.sums()
    };
    let (a, of) = words(&sums(2, 2));
    for (k, n) in [(3, 2), (2, 3)] {
        let (b, its) = words(&sums(k, n));
        let mut out = vec![7.0; a.len()];
        assert!(!ClassMoments::pool_words(
            &mut out,
            (&a, &of),
            (&b, &its),
            &[1.0]
        ));
        assert!(out.iter().all(|&v| v == 7.0));
    }
}

/// A late row goes into the window at its own place: the scores are those of
/// the same rows learned in order.
#[test]
fn a_late_row_joins_the_block_of_its_time() {
    for covariance in [Covariance::Full, Covariance::Shared, Covariance::Diagonal] {
        for half_life in [f64::INFINITY, 9.0] {
            let c = cfg(covariance, 20.0, None, half_life);
            let (mut late, mut whole) =
                (EwClass::new(c.clone()).unwrap(), EwClass::new(c).unwrap());
            let rows = stream(200, 0.0, 9);
            let mut at = 0.0;
            let mut scored = 0;
            for (i, r) in rows.iter().enumerate() {
                at += 0.5;
                let own = &rows[(i + 7) % rows.len()];
                let extra = i % 5 == 4;
                let step = |m: &mut EwClass, r: &Row, at: f64, d: f64| {
                    m.stamp_next(Stamp::from(at));
                    m.step(&r.x, &r.y(), d, r.w);
                };
                if extra {
                    step(&mut whole, own, at - 0.25, 0.25);
                    step(&mut whole, r, at, 0.25);
                } else {
                    step(&mut whole, r, at, if i == 0 { 0.0 } else { 0.5 });
                }
                step(&mut late, r, at, if i == 0 { 0.0 } else { 0.5 });
                if extra {
                    // At its own age: its weight as of the newest row.
                    let mut own = own.clone();
                    own.w *= 0.5f64.powf(0.25 / half_life);
                    step(&mut late, &own, at - 0.25, 0.0);
                }
                let probe = [0.4, 0.1, -0.2];
                let read = |m: &EwClass| m.predict(&probe, 0.5);
                let (a, b) = (read(&late), read(&whole));
                assert_near(
                    &a,
                    &b,
                    1e-11,
                    &format!("{covariance:?} {half_life} row {i}"),
                );
                scored += usize::from(a.pred[0].is_finite());
            }
            assert!(scored > 190, "{scored}");
        }
    }
}

/// Rows learned in an order of their own, up to eight rows after their time:
/// the scores are those of a model that learned the rows inside the window in
/// the order of their times. A class whose first row there is learned after
/// its others reads its precision prior at that row's weight all the same.
#[test]
fn late_rows_are_first_of_their_class_by_their_own_time() {
    for covariance in [Covariance::Full, Covariance::Shared, Covariance::Diagonal] {
        for half_life in [f64::INFINITY, 9.0] {
            let c = cfg(covariance, 20.0, None, half_life);
            let mut fresh = c.clone();
            (fresh.window, fresh.window_every) = (None, None);
            let decay = c.decay;
            let mut m = EwClass::new(c).unwrap();
            let rows = stream(240, 0.0, 9);
            let mut at = 0.0;
            let times: Vec<f64> = (rows.iter())
                .map(|r| {
                    at += r.d.min(3.0);
                    at
                })
                .collect();
            let mut order: Vec<usize> = (0..rows.len()).collect();
            order.sort_by_key(|&i| i + [0, 3, 0, 8, 1][i % 5]);
            let (mut newest, mut learned, mut firsts) = (f64::NAN, Vec::new(), 0);
            for (n, &i) in order.iter().enumerate() {
                let (r, t) = (&rows[i], times[i]);
                m.stamp_next(Stamp::from(t));
                if t < newest {
                    m.step(&r.x, &r.y(), 0.0, r.w * decay.factor(newest - t));
                } else {
                    let d = if n == 0 { 0.0 } else { t - newest };
                    m.step(&r.x, &r.y(), d, r.w);
                    newest = t;
                }
                let mut inside: Vec<usize> = learned.clone();
                inside.retain(|&s: &usize| newest - times[s] < 20.0);
                firsts += usize::from(
                    inside.iter().any(|&s| rows[s].label == r.label)
                        && inside.iter().all(|&s| rows[s].label != r.label || s > i),
                );
                inside.push(i);
                learned.clone_from(&inside);
                inside.sort_unstable();
                let mut want = EwClass::new(fresh.clone()).unwrap();
                let mut last = times[inside[0]];
                for &s in &inside {
                    want.step(&rows[s].x, &rows[s].y(), times[s] - last, rows[s].w);
                    last = times[s];
                }
                let probe = [0.4, 0.1, -0.2];
                assert_near(
                    &m.predict(&probe, 0.0),
                    &want.predict(&probe, 0.0),
                    1e-10,
                    &format!("{covariance:?} {half_life} row {n}, {i} of the stream"),
                );
            }
            assert!(firsts > 2, "{firsts}");
        }
    }
}

/// A discrete likelihood's classes under a window are those of a model fed
/// the window's rows alone.
#[test]
fn a_windowed_naive_bayes_is_a_fresh_one_of_its_rows() {
    for likelihood in [Likelihood::Multinomial, Likelihood::Bernoulli] {
        let mut c = cfg(Covariance::Diagonal, 12.0, None, f64::INFINITY);
        c.precision_prior = 0.0;
        let opts = EwClassOpts {
            naive_bayes: Some(NaiveBayes {
                likelihood,
                alpha: 1.0,
                binarize: (likelihood == Likelihood::Bernoulli).then_some(1.5),
                norm: false,
                n_categories: Vec::new(),
                max_state_bytes: None,
            }),
            ..Default::default()
        };
        let mut m = EwClass::with_opts(c.clone(), opts.clone()).unwrap();
        (c.window, c.window_every) = (None, None);
        let mut g = SplitMix64::new(8);
        let rows: Vec<Row> = (0..80)
            .map(|i| Row {
                x: (0..K).map(|_| (4.0 * g.uniform()).floor()).collect(),
                label: Some(i % C),
                d: 1.0,
                w: 1.0,
            })
            .collect();
        for (i, r) in rows.iter().enumerate() {
            let got = m.step(&r.x, &r.y(), r.d, r.w).pred;
            let mut fresh = EwClass::with_opts(c.clone(), opts.clone()).unwrap();
            for r in &rows[i.saturating_sub(11)..i] {
                fresh.step(&r.x, &r.y(), r.d, r.w);
            }
            let want = fresh.predict(&r.x, 1.0).pred;
            for (a, b) in got.iter().zip(&want) {
                assert!(
                    (a - b).abs() < 1e-12 || a.is_nan() && b.is_nan(),
                    "{likelihood:?} row {i}: {got:?} against {want:?}"
                );
            }
        }
    }
}
