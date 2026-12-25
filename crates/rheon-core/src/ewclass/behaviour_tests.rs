//! `ew_class` against the densities of its classes (`crate::oracle`), its
//! settings' refusals, the windowed count its `min_weight` floor reads, the
//! reads of its window's cut, and what a late row changes.

use super::*;
use crate::oracle;
use crate::{Shrinkage, Stamp};

fn cfg(k: usize, nc: usize, covariance: Covariance) -> EwClassCfg {
    EwClassCfg {
        n_features: k,
        n_classes: nc,
        decay: Decay::Halflife(f64::INFINITY),
        min_weight: 0.0,
        covariance,
        precision_prior: 0.5,
        window: None,
        window_every: None,
        max_rows_between_snapshots: None,
        shrinkage: None,
    }
}

fn opts(change: impl FnOnce(&mut EwClassOpts)) -> EwClassOpts {
    let mut o = EwClassOpts::default();
    change(&mut o);
    o
}

/// Values in `[-1, 1)`, a fixed stream.
struct Draws(u64);

impl Draws {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }
}

/// `n` labelled rows of `k` features, `nc` classes apart from one another,
/// each feature correlated with its neighbour.
fn rows(n: usize, k: usize, nc: usize, seed: u64) -> Vec<(Vec<f64>, usize)> {
    let mut d = Draws(seed);
    (0..n)
        .map(|t| {
            let c = t % nc;
            let z: Vec<f64> = (0..k).map(|_| d.next()).collect();
            let x = (0..k)
                .map(|i| c as f64 * (1.0 + i as f64) * 0.8 + z[i] + 0.6 * z[(i + 1) % k])
                .collect();
            (x, c)
        })
        .collect()
}

fn train(m: &mut EwClass, rows: &[(Vec<f64>, usize)]) {
    for (x, c) in rows {
        m.step(x, &[Some(*c as f64)], 1.0, 1.0);
    }
}

fn close(a: f64, b: f64, tol: f64) {
    assert!(
        (a - b).abs() <= tol * (1.0 + b.abs()),
        "{a} is not {b}, off by {}",
        a - b
    );
}

/// The configuration comes back whole with a shrinkage and no cap on the
/// rows between snapshots, and with the cap and no shrinkage.
#[test]
fn a_configuration_round_trips_with_either_of_its_last_settings() {
    let mut sh = cfg(2, 2, Covariance::Full);
    sh.shrinkage = Some(Shrinkage::Oas);
    let mut cap = cfg(2, 2, Covariance::Full);
    cap.window = Some(10.0);
    cap.max_rows_between_snapshots = Some(3);
    let mut both = cap.clone();
    both.shrinkage = Some(Shrinkage::Oas);
    for c in [sh, cap, both, cfg(2, 2, Covariance::Full)] {
        let bytes = rmp_serde::to_vec_named(&c).unwrap();
        let back: EwClassCfg = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!(back, c);
    }
}

/// The plain check and the check with options refuse what is out of range,
/// each limit from both sides.
#[test]
fn a_setting_out_of_range_is_refused() {
    let mut one_class = cfg(2, 2, Covariance::Full);
    one_class.n_classes = 1;
    assert!(one_class.validate().is_err());
    assert!(cfg(2, 2, Covariance::Full).validate().is_ok());

    let full = |prior: f64, o: EwClassOpts| {
        let mut c = cfg(2, 2, Covariance::Full);
        c.precision_prior = prior;
        c.validate_with_opts(Some(&o))
    };
    let diag = |o: EwClassOpts| cfg(2, 2, Covariance::Diagonal).validate_with_opts(Some(&o));
    let reg = |r: f64| opts(|o| o.reg_param = Some(r));
    for r in [0.0, 0.5, 1.0] {
        assert!(full(0.5, reg(r)).is_ok(), "{r}");
    }
    for r in [-0.1, 1.5, f64::NAN, f64::INFINITY] {
        assert!(full(0.5, reg(r)).is_err(), "{r}");
    }
    // Under a regularizer the ridge may be 0 and no less.
    assert!(full(0.0, reg(0.2)).is_ok());
    for prior in [-1.0, f64::INFINITY, f64::NAN] {
        assert!(full(prior, reg(0.2)).is_err(), "{prior}");
    }
    let smooth = |v: f64| opts(|o| o.var_smoothing = Some(v));
    for v in [0.0, 1e-9, 2.0] {
        assert!(diag(smooth(v)).is_ok(), "{v}");
    }
    for v in [-1.0, f64::INFINITY, f64::NAN] {
        assert!(diag(smooth(v)).is_err(), "{v}");
    }
    assert!(full(0.5, smooth(1e-9)).is_err());

    let prior = |p: Vec<f64>| {
        let c = cfg(2, 2, Covariance::Full);
        c.validate_with_opts(Some(&opts(|o| o.priors = Some(p))))
    };
    assert!(prior(vec![0.25, 0.75]).is_ok());
    assert!(prior(vec![0.5, 0.5 + 5e-7]).is_ok());
    for p in [
        vec![1.0],
        vec![0.3, 0.3, 0.4],
        vec![1.0, 0.0],
        vec![1.5, -0.5],
        vec![f64::NAN, 1.0],
        vec![0.6, 0.6],
        vec![0.3, 0.3],
        vec![0.5, 0.5 + 3e-6],
    ] {
        assert!(prior(p.clone()).is_err(), "{p:?}");
    }
}

/// The class posteriors by definition: each class's biased covariance of its
/// rows, blended with `I` by `reg`, the fading ridge `prior / n_c` beside
/// it; `tied` pools the classes' covariances by their counts before the
/// blend.
fn definition(
    seen: &[(Vec<f64>, usize)],
    x: &[f64],
    k: usize,
    nc: usize,
    tied: bool,
    reg: Option<f64>,
    prior: f64,
) -> Vec<f64> {
    let mut mats = Vec::new();
    let mut means = Vec::new();
    let mut counts = Vec::new();
    for c in 0..nc {
        let xs: Vec<&Vec<f64>> = seen.iter().filter(|r| r.1 == c).map(|r| &r.0).collect();
        let n = xs.len() as f64;
        let m: Vec<f64> = (0..k)
            .map(|i| xs.iter().map(|x| x[i]).sum::<f64>() / n)
            .collect();
        let mut s = vec![0.0; k * k];
        for x in &xs {
            for i in 0..k {
                for j in 0..k {
                    s[i * k + j] += (x[i] - m[i]) * (x[j] - m[j]) / n;
                }
            }
        }
        mats.push(s);
        means.push(m);
        counts.push(n);
    }
    let total: f64 = counts.iter().sum();
    let cov = |c: usize| -> Vec<f64> {
        let mut s: Vec<f64> = if tied {
            (0..k * k)
                .map(|ij| (0..nc).map(|d| counts[d] / total * mats[d][ij]).sum())
                .collect()
        } else {
            mats[c].clone()
        };
        let ridge: f64 = if tied {
            (0..nc).map(|d| counts[d] / total * prior / counts[d]).sum()
        } else {
            prior / counts[c]
        };
        let r = reg.unwrap_or(0.0);
        for v in &mut s {
            *v *= 1.0 - r;
        }
        for i in 0..k {
            s[i * k + i] += r + ridge;
        }
        s
    };
    let ell: Vec<f64> = (0..nc)
        .map(|c| {
            let d: Vec<f64> = x.iter().zip(&means[c]).map(|(a, b)| a - b).collect();
            (counts[c] / total).ln() + oracle::gaussian_log_density(&cov(c), &d)
        })
        .collect();
    let top = ell.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let w: Vec<f64> = ell.iter().map(|l| (l - top).exp()).collect();
    let z: f64 = w.iter().sum();
    w.iter().map(|w| w / z).collect()
}

/// Full and tied classes, with and without `reg_param`, read the posteriors
/// their definitions give, as each row arrives and from `predict` alike.
#[test]
fn the_posteriors_are_the_classes_definitions() {
    for (k, nc) in [(2, 2), (3, 3)] {
        let data = rows(30, k, nc, 7 + k as u64);
        for covariance in [Covariance::Full, Covariance::Shared] {
            for reg in [None, Some(0.0), Some(0.3), Some(1.0)] {
                let mut c = cfg(k, nc, covariance);
                c.precision_prior = 0.4;
                let o = opts(|o| o.reg_param = reg);
                let mut m = EwClass::with_opts(c, o).unwrap();
                let tied = covariance == Covariance::Shared;
                for t in 0..data.len() {
                    let (x, class) = &data[t];
                    let held = (0..nc).all(|c| data[..t].iter().any(|r| r.1 == c));
                    let want = held.then(|| definition(&data[..t], x, k, nc, tied, reg, 0.4));
                    let read = m.predict(x, 1.0).pred;
                    let step = m.step(x, &[Some(*class as f64)], 1.0, 1.0).pred;
                    if let Some(want) = want {
                        for c in 0..nc {
                            close(step[1 + c], want[c], 1e-9);
                            close(read[1 + c], want[c], 1e-9);
                        }
                    }
                }
            }
        }
    }
}

/// `var_smoothing` adds that fraction of the largest feature variance of all
/// the rows to every class variance, the ridge `prior / n_c` beside it.
#[test]
fn var_smoothing_adds_a_share_of_the_total_variance() {
    let (k, nc) = (3, 3);
    let data = rows(24, k, nc, 11);
    let total_var = |i: usize| {
        let n = data.len() as f64;
        let m = data.iter().map(|r| r.0[i]).sum::<f64>() / n;
        data.iter().map(|r| (r.0[i] - m).powi(2)).sum::<f64>() / n
    };
    let max_var = (0..k).map(total_var).fold(0.0, f64::max);
    for vs in [0.0, 0.25, 3.0] {
        let mut c = cfg(k, nc, Covariance::Diagonal);
        c.precision_prior = 0.4;
        let mut m = EwClass::with_opts(c, opts(|o| o.var_smoothing = Some(vs))).unwrap();
        train(&mut m, &data);
        let x = [1.0, 2.0, 1.5];
        let ell: Vec<f64> = (0..nc)
            .map(|c| {
                let xs: Vec<&Vec<f64>> = data.iter().filter(|r| r.1 == c).map(|r| &r.0).collect();
                let n = xs.len() as f64;
                let mut ell = (n / data.len() as f64).ln();
                for (i, &xi) in x.iter().enumerate() {
                    let mean = xs.iter().map(|x| x[i]).sum::<f64>() / n;
                    let var = xs.iter().map(|x| (x[i] - mean).powi(2)).sum::<f64>() / n;
                    let v = var + 0.4 / n + vs * max_var;
                    ell -= 0.5 * v.ln() + 0.5 * (xi - mean).powi(2) / v;
                }
                ell
            })
            .collect();
        let z: f64 = ell.iter().map(|l| l.exp()).sum();
        let got = m.predict(&x, 1.0).pred;
        for c in 0..nc {
            close(got[1 + c], ell[c].exp() / z, 1e-10);
        }
    }
}

/// A class with no row yet has no share: the others read as they would
/// without it.
#[test]
fn a_class_never_seen_takes_no_probability() {
    for covariance in [Covariance::Full, Covariance::Shared, Covariance::Diagonal] {
        let data: Vec<_> = rows(20, 2, 2, 3);
        let mut three = EwClass::new(cfg(2, 3, covariance)).unwrap();
        let mut two = EwClass::new(cfg(2, 2, covariance)).unwrap();
        train(&mut three, &data);
        train(&mut two, &data);
        let x = [0.7, 1.1];
        let (a, b) = (three.predict(&x, 1.0).pred, two.predict(&x, 1.0).pred);
        assert_eq!(a[3], 0.0, "{covariance:?}");
        for c in 0..2 {
            close(a[1 + c], b[1 + c], 1e-12);
        }
    }
}

/// A feature that does not vary within a class takes the jitter the
/// factorization takes, and no more: with no ridge the classes read as
/// normals of those jittered variances.
#[test]
fn a_constant_feature_reads_the_jittered_normals() {
    let mut c = cfg(2, 2, Covariance::Diagonal);
    c.precision_prior = 0.0;
    for o in [
        opts(|o| o.var_smoothing = Some(0.0)),
        opts(|o| o.reg_param = Some(0.0)),
    ] {
        let mut m = EwClass::with_opts(c.clone(), o).unwrap();
        // Feature 0 is 1 in both classes, so it leaves their odds to the
        // jitters' sizes, which follow each class's trace.
        let data = [
            ([1.0, 0.0], 0.0),
            ([1.0, 5.0], 1.0),
            ([1.0, 2.0], 0.0),
            ([1.0, 9.0], 1.0),
        ];
        for (x, class) in data {
            m.step(&x, &[Some(class)], 1.0, 1.0);
        }
        let x = [1.0, 3.0];
        let ell: Vec<f64> = [(1.0f64, [0.0f64, 2.0]), (1.0, [5.0, 9.0])]
            .iter()
            .map(|(c0, ys)| {
                let mean1 = 0.5 * (ys[0] + ys[1]);
                let var1 = 0.25 * (ys[0] - ys[1]).powi(2);
                let vars = [0.0, var1];
                let j = crate::solve::diagonal_jitter(2, |i| vars[i]).expect("a jitter");
                let (v0, v1) = (vars[0] + j, vars[1] + j);
                -0.5 * (v0.ln() + v1.ln())
                    - 0.5 * ((x[0] - c0).powi(2) / v0 + (x[1] - mean1).powi(2) / v1)
            })
            .collect();
        let top = ell[0].max(ell[1]);
        let z: f64 = ell.iter().map(|l| (l - top).exp()).sum();
        let got = m.predict(&x, 1.0).pred;
        for c in 0..2 {
            close(got[1 + c], (ell[c] - top).exp() / z, 1e-9);
        }
    }
}

/// A ridge above 0 leaves no variance at 0: a class of one constant feature
/// takes no jitter, under `var_smoothing` or without.
#[test]
fn a_positive_ridge_takes_no_jitter() {
    for o in [
        opts(|o| o.var_smoothing = Some(0.0)),
        opts(|o| o.reg_param = Some(0.0)),
        opts(|_| {}),
    ] {
        let mut m = EwClass::with_opts(cfg(2, 2, Covariance::Diagonal), o).unwrap();
        for (x, class) in [([1.0, 0.0], 0.0), ([2.0, 5.0], 1.0), ([1.0, 2.0], 0.0)] {
            m.step(&x, &[Some(class)], 1.0, 1.0);
        }
        let before = JITTERED.with(|t| t.get());
        assert!(m.predict(&[1.0, 3.0], 1.0).pred[1].is_finite());
        assert_eq!(JITTERED.with(|t| t.get()), before);
    }
}

/// A class's shrunk matrix is formed only when its factor is to be made: a
/// row one class learns shrinks that class's alone.
#[test]
fn a_kept_factor_forms_no_shrunk_matrix() {
    let mut c = cfg(2, 2, Covariance::Full);
    c.shrinkage = Some(Shrinkage::Oas);
    let mut m = EwClass::new(c).unwrap();
    train(&mut m, &rows(10, 2, 2, 5));
    let count = || SHRUNK.with(|t| t.get());
    let shrunk = |m: &mut EwClass, label: Option<f64>| {
        let before = count();
        m.step(&[0.5, 0.5], &[label], 1.0, 1.0);
        count() - before
    };
    // The first step after training, then one that no class learned, and one
    // that class 0 learned.
    shrunk(&mut m, None);
    assert_eq!(shrunk(&mut m, None), 0);
    assert_eq!(shrunk(&mut m, Some(0.0)), 0);
    assert_eq!(shrunk(&mut m, None), 1);
    assert_eq!(shrunk(&mut m, None), 0);
}

/// Only an undecayed model with no window and no shrinkage merges.
#[test]
fn a_model_with_decay_window_or_shrinkage_does_not_merge() {
    let plain = EwClass::new(cfg(2, 2, Covariance::Full)).unwrap();
    assert!(plain.check_mergeable().is_ok());
    let mut c = cfg(2, 2, Covariance::Full);
    c.decay = Decay::Halflife(10.0);
    assert!(EwClass::new(c).unwrap().check_mergeable().is_err());
    let mut c = cfg(2, 2, Covariance::Full);
    c.window = Some(10.0);
    let windowed = EwClass::new(c).unwrap();
    assert!(windowed.check_mergeable().is_err());
    // A state with a window the settings no longer name.
    let mut left = windowed.clone();
    left.cfg.window = None;
    assert!(left.check_mergeable().is_err());
    let mut c = cfg(2, 2, Covariance::Full);
    c.shrinkage = Some(Shrinkage::Oas);
    assert!(EwClass::new(c).unwrap().check_mergeable().is_err());
}

/// The options a model was made with are what it reports, none for none.
#[test]
fn the_options_are_reported_as_given() {
    let none = EwClass::with_opts(cfg(2, 2, Covariance::Full), EwClassOpts::default()).unwrap();
    assert!(none.opts().is_none());
    let o = opts(|o| o.reg_param = Some(0.25));
    let some = EwClass::with_opts(cfg(2, 2, Covariance::Full), o.clone()).unwrap();
    assert_eq!(some.opts(), Some(&o));
}

fn windowed(covariance: Covariance, halflife: f64, window: f64) -> EwClass {
    let mut c = cfg(2, 2, covariance);
    c.decay = Decay::Halflife(halflife);
    c.window = Some(window);
    c.max_rows_between_snapshots = Some(1);
    let mut m = EwClass::new(c).unwrap();
    m.set_min_weight_kish(true);
    m
}

/// The labelled rows of the last `m` of `history` at its end, each weight
/// decayed by its age in rows: `(Σw, Σw²)`.
fn held(history: &[(bool, f64)], m: usize, lam: f64) -> (f64, f64) {
    let n = history.len();
    history[n - m..]
        .iter()
        .enumerate()
        .filter(|(_, (labelled, _))| *labelled)
        .map(|(i, (_, w))| w * lam.powi((m - 1 - i) as i32))
        .fold((0.0, 0.0), |(a, b), w| (a + w, b + w * w))
}

/// Under a window, the labelled weight and its Kish size are those of the
/// labelled rows the window holds, under decay and without.
#[test]
fn the_labelled_count_of_a_window_is_the_rows_it_holds() {
    for covariance in [Covariance::Full, Covariance::Diagonal] {
        for halflife in [f64::INFINITY, 5.0] {
            let mut m = windowed(covariance, halflife, 6.0);
            // A twin of unit rows says how many the window holds.
            let mut count = windowed(covariance, f64::INFINITY, 6.0);
            let lam = if halflife.is_finite() {
                0.5f64.powf(1.0 / halflife)
            } else {
                1.0
            };
            let mut d = Draws(17);
            let mut history = Vec::new();
            for t in 0..40usize {
                let w = 1.5 + d.next();
                let labelled = t % 3 != 2;
                let label = labelled.then_some((t % 2) as f64);
                let x = [d.next() + (t % 2) as f64, d.next()];
                m.step(&x, &[label], 1.0, w);
                count.step(&x, &[Some(0.0)], 1.0, 1.0);
                history.push((labelled, w));
                let rows = count.n_eff().round() as usize;
                let (sum, sq) = held(&history, rows.min(history.len()), lam);
                let mut eff = Vec::new();
                assert!(m.target_n_eff_into(&mut eff));
                close(eff[0], sum, 1e-9);
                let mut kish = Vec::new();
                assert!(m.target_kish_into(&mut kish));
                close(kish[0], if sq > 0.0 { sum * sum / sq } else { 0.0 }, 1e-9);
            }
        }
    }
}

/// A window the labelled rows have left holds none: no weight and a size of
/// 0, not `0/0`; so does a model that has read no row.
#[test]
fn a_window_without_labels_counts_nothing() {
    for covariance in [Covariance::Full, Covariance::Diagonal] {
        let mut m = windowed(covariance, f64::INFINITY, 4.0);
        let (mut eff, mut kish) = (Vec::new(), Vec::new());
        m.target_n_eff_into(&mut eff);
        m.target_kish_into(&mut kish);
        assert_eq!((eff[0], kish[0]), (0.0, 0.0), "{covariance:?}");
        for t in 0..6 {
            m.step(
                &[0.1, 0.2],
                &[Some(f64::from(t % 2))],
                1.0,
                1.0 + f64::from(t),
            );
        }
        for _ in 0..8 {
            m.step(&[0.3, 0.1], &[None], 1.0, 0.7);
        }
        m.target_n_eff_into(&mut eff);
        m.target_kish_into(&mut kish);
        assert_eq!((eff[0], kish[0]), (0.0, 0.0), "{covariance:?}");
    }
}

/// After rows of far larger weight leave the window, the labelled size is
/// read from the pairs without decay, and from the count of rows under decay,
/// where the subtraction of the squares keeps no digit.
#[test]
fn a_size_the_subtraction_cannot_read_is_the_rows_count() {
    for covariance in [Covariance::Full, Covariance::Diagonal] {
        for halflife in [f64::INFINITY, 1e12] {
            let mut m = windowed(covariance, halflife, 3.0);
            for t in 0..8 {
                m.step(&[0.1, 0.2], &[Some(f64::from(t % 2))], 1.0, 1e8);
            }
            // Three rows of weights 1, 3, 5: the last window holds them.
            for (t, w) in [1.0, 3.0, 5.0, 1.0, 3.0, 5.0].into_iter().enumerate() {
                m.step(&[0.3, 0.1], &[Some((t % 2) as f64)], 1.0, w);
            }
            let mut eff = Vec::new();
            m.target_n_eff_into(&mut eff);
            close(eff[0], 9.0, 1e-6);
            let mut kish = Vec::new();
            m.target_kish_into(&mut kish);
            let want = if halflife.is_finite() {
                3.0
            } else {
                81.0 / 35.0
            };
            close(kish[0], want, 1e-9);
        }
    }
}

/// The pairs give the window's sum of squares and a bound no smaller than it.
#[test]
fn the_window_pairs_give_the_squares_and_a_bound() {
    for covariance in [Covariance::Full, Covariance::Diagonal] {
        let mut m = windowed(covariance, f64::INFINITY, 5.0);
        let mut weights = Vec::new();
        for t in 0..20 {
            let w = 1.0 + f64::from(t % 4);
            m.step(&[0.1, f64::from(t)], &[Some(f64::from(t % 2))], 1.0, w);
            weights.push(w);
        }
        let win = m.win.as_ref().unwrap();
        let (f, old) = win.snaps.cut(win.clock, m.cfg.decay, 0).expect("a cut");
        let (q, bound) = m.label_pair(old, f).expect("pairs");
        let mut eff = Vec::new();
        m.target_n_eff_into(&mut eff);
        let mut left = eff[0];
        let mut want = 0.0;
        for w in weights.iter().rev() {
            if left <= 0.0 {
                break;
            }
            left -= w;
            want += w * w;
        }
        close(q, want, 1e-12);
        assert!(bound >= q, "{bound} {q}");
    }
}

/// The window's bytes are 0 without a window and grow with its snapshots.
#[test]
fn the_window_bytes_are_those_it_holds() {
    let mut m = EwClass::new(cfg(2, 2, Covariance::Full)).unwrap();
    m.step(&[1.0, 1.0], &[Some(0.0)], 1.0, 1.0);
    assert_eq!(m.window_bytes(), 0);
    let mut w = windowed(Covariance::Full, f64::INFINITY, 10.0);
    for t in 0..5 {
        w.step(&[1.0, f64::from(t)], &[Some(0.0)], 1.0, 1.0);
    }
    assert!(w.window_bytes() > 100, "{}", w.window_bytes());
}

/// The label's weight counts the rows with a class, whichever shape keeps
/// them.
#[test]
fn the_label_weight_is_the_classes_weights() {
    for covariance in [Covariance::Full, Covariance::Diagonal] {
        let mut m = EwClass::new(cfg(2, 2, covariance)).unwrap();
        m.step(&[1.0, 1.0], &[Some(0.0)], 1.0, 2.0);
        m.step(&[2.0, 1.0], &[None], 1.0, 4.0);
        m.step(&[0.0, 3.0], &[Some(1.0)], 1.0, 3.0);
        let mut eff = Vec::new();
        assert!(m.target_n_eff_into(&mut eff));
        assert_eq!(eff, [5.0], "{covariance:?}");
        let mut kish = Vec::new();
        assert!(!m.target_kish_into(&mut kish));
        assert!(kish.is_empty());
        assert!(!m.min_weight_kish());
        m.set_min_weight_kish(true);
        assert!(m.min_weight_kish());
        assert!(m.target_kish_into(&mut kish));
        close(kish[0], 25.0 / 13.0, 1e-12);
    }
}

/// A state whose diagonal class is of another width is refused.
#[test]
fn a_state_of_a_diagonal_class_of_another_width_is_refused() {
    let mut m = EwClass::new(cfg(2, 2, Covariance::Diagonal)).unwrap();
    m.step(&[1.0, 1.0], &[Some(0.0)], 1.0, 1.0);
    assert!(EwClass::restore(&m.state()).is_ok());
    m.diag_classes[1] = EwCovDiag::with_precision_prior(3, 1.0)
        .unwrap()
        .without_runs();
    assert!(EwClass::restore(&m.state()).is_err());
}

/// A read past the window leaves the model and reads a copy with nothing in
/// it; settling empties the model; a held step reads the window as it stood.
#[test]
fn a_read_past_the_window_cuts_a_copy_and_settling_cuts_the_model() {
    let mut m = windowed(Covariance::Full, f64::INFINITY, 10.0);
    for t in 0..8 {
        m.step(&[f64::from(t), 1.0], &[Some(f64::from(t % 2))], 1.0, 1.0);
    }
    assert!(!m.window_emptied());
    let near = Stamp::from(9.0);
    let far = Stamp::from(1000.0);
    assert!(m.read_copy_at(near).is_none());
    assert!(m.read_key_at(near).is_none());
    let copy = m.read_copy_at(far).expect("a cut");
    assert!(copy.window_emptied() && copy.n_eff() == 0.0);
    assert_eq!(m.n_eff(), 8.0);

    let key = m.read_key_at(far).expect("moves");
    assert!(m.read_key_holds(far, &key));
    assert!(!m.read_key_holds(near, &key));
    let mut partly = m.clone();
    partly.settle(Stamp::from(14.0));
    assert!(partly.n_eff() < 8.0 && partly.n_eff() > 0.0);
    let early = m.read_key_at(Stamp::from(14.0)).expect("moves");
    assert!(!m.read_key_holds(far, &early));

    let mut settled = m.clone();
    settled.settle(far);
    assert!(settled.window_emptied() && settled.n_eff() == 0.0);
    let mut stepped = m.clone();
    stepped.settle_step(1000.0);
    assert!(stepped.window_emptied() && stepped.n_eff() == 0.0);

    let x = [3.0, 1.0];
    let now = m.clone().step(&x, &[None], 1000.0, 1.0);
    let mut kept = m.clone();
    kept.hold_settle();
    let held = kept.step(&x, &[None], 1000.0, 1.0);
    assert!(now.pred[1].is_nan(), "{now:?}");
    assert!(held.pred[1].is_finite(), "{held:?}");

    let mut out = Step {
        pred: Vec::new(),
        n_eff: -1.0,
        extra: None,
        withheld: crate::Reason::None,
        target_n_eff: Vec::new(),
        target_kish: Vec::new(),
    };
    m.predict_settled_into(&x, &[], 1.0, &mut out);
    assert_eq!(out.n_eff, 8.0);
    assert_eq!(out.pred.len(), 3);
    assert_eq!(out.pred, m.predict_settled(&x, 1.0).pred);
}

/// A row older than the window, learned late, leaves what the window holds as
/// it was: its class takes it in every snapshot, at the weight that the
/// decay then takes out again.
#[test]
fn a_row_older_than_the_window_changes_nothing_in_it() {
    for covariance in [Covariance::Full, Covariance::Diagonal] {
        for halflife in [f64::INFINITY, 4.0] {
            let mut base = windowed(covariance, halflife, 6.0);
            for t in 1..=15 {
                base.stamp_next(Stamp::from(f64::from(t)));
                base.step(
                    &[f64::from(t % 5), 1.0 + f64::from(t % 3)],
                    &[Some(f64::from(t % 2))],
                    1.0,
                    2.0,
                );
            }
            let mut late = base.clone();
            late.stamp_next(Stamp::from(2.0));
            late.step(&[3.0, 2.0], &[Some(1.0)], 0.0, 7.0);
            // The ring keeps a snapshot at the late row's stamp until a read
            // trims it.
            base.settle(Stamp::from(15.0));
            late.settle(Stamp::from(15.0));
            let x = [2.0, 2.0];
            let (a, b) = (base.predict(&x, 1.0), late.predict(&x, 1.0));
            close(a.n_eff, b.n_eff, 1e-9);
            for (p, q) in a.pred.iter().zip(&b.pred) {
                close(*p, *q, 1e-9);
            }
            let (mut e, mut f) = (Vec::new(), Vec::new());
            base.target_n_eff_into(&mut e);
            late.target_n_eff_into(&mut f);
            close(e[0], f[0], 1e-9);
        }
    }
}

/// A late row of weight 0 leaves the model as the same row without a label.
#[test]
fn a_late_row_of_weight_0_is_learned_by_no_class() {
    for covariance in [Covariance::Full, Covariance::Diagonal] {
        let mut base = windowed(covariance, f64::INFINITY, 6.0);
        for t in 1..=15 {
            base.stamp_next(Stamp::from(f64::from(t)));
            base.step(
                &[f64::from(t % 5), 1.0],
                &[Some(f64::from(t % 2))],
                1.0,
                1.0,
            );
        }
        let (mut labelled, mut bare) = (base.clone(), base.clone());
        labelled.stamp_next(Stamp::from(12.0));
        labelled.step(&[9.0, 9.0], &[Some(1.0)], 0.0, 0.0);
        bare.stamp_next(Stamp::from(12.0));
        bare.step(&[9.0, 9.0], &[None], 0.0, 0.0);
        assert_eq!(labelled, bare, "{covariance:?}");
    }
}

/// The pooled shrinkage toward the diagonal is of the data's own size: a
/// feature `2^300` or `2^-300` as large leaves the posteriors as they are,
/// though its fourth moments are past any double.
#[test]
fn the_pooled_diagonal_shrinkage_is_the_same_at_any_size() {
    for (k, sh) in [
        (2, Shrinkage::LedoitWolfDiag),
        (2, Shrinkage::OasDiag),
        (2, Shrinkage::LedoitWolf),
        (23, Shrinkage::LedoitWolfDiag),
        (23, Shrinkage::LedoitWolf),
    ] {
        let mut d = Draws(29);
        // Two classes a little apart, so no posterior is 0 or 1.
        let data: Vec<(Vec<f64>, usize)> = (0..if k == 2 { 24 } else { 60 })
            .map(|t| {
                let c = t % 2;
                let z: Vec<f64> = (0..k).map(|_| d.next()).collect();
                let x = (0..k)
                    .map(|i| z[i] + 0.6 * z[(i + 1) % k] + 0.1 * c as f64)
                    .collect();
                (x, c)
            })
            .collect();
        let read = |scale: f64| {
            let mut c = cfg(k, 2, Covariance::Shared);
            c.precision_prior = 1e-300;
            c.shrinkage = Some(sh.clone());
            let mut m = EwClass::new(c).unwrap();
            // One feature's size, and the classes' spread of it, far apart.
            for (x, class) in &data {
                let mut x = x.clone();
                let s = if *class == 0 { scale } else { scale * 0.25 };
                x[1] *= s;
                m.step(&x, &[Some(*class as f64)], 1.0, 1.0);
            }
            let mut q = vec![0.1; k];
            q[1] *= scale;
            m.predict(&q, 1.0).pred
        };
        let base = read(1.0);
        assert!(
            base[1].is_finite() && base[1] > 0.0 && base[1] < 1.0,
            "{base:?}"
        );
        // Under the identity target only a whole rescaling keeps the answer.
        if sh == Shrinkage::LedoitWolf {
            continue;
        }
        for scale in [2f64.powi(300), 2f64.powi(-300)] {
            let got = read(scale);
            for c in 0..3 {
                close(got[c], base[c], 1e-7);
            }
        }
    }
}

/// After a gap that empties the window, a model reads the new rows as one fed
/// them alone does: the classes' first-row records start over.
#[test]
fn a_window_emptied_by_a_read_starts_its_classes_over() {
    for covariance in [Covariance::Full, Covariance::Diagonal] {
        let mut m = windowed(covariance, f64::INFINITY, 5.0);
        for t in 1..=20 {
            m.stamp_next(Stamp::from(f64::from(t)));
            m.step(
                &[f64::from(t % 3), 1.0],
                &[Some(f64::from(t % 2))],
                1.0,
                9.0,
            );
        }
        m.settle(Stamp::from(1000.0));
        let mut fresh = windowed(covariance, f64::INFINITY, 5.0);
        let new = [
            ([0.0, 1.0], 0.0),
            ([3.0, 2.0], 1.0),
            ([1.0, 2.0], 0.0),
            ([4.0, 1.0], 1.0),
        ];
        for (i, (x, c)) in new.iter().enumerate() {
            let t = 1001.0 + i as f64;
            for model in [&mut m, &mut fresh] {
                model.stamp_next(Stamp::from(t));
                model.step(x, &[Some(*c)], 1.0, 1.0);
            }
        }
        let x = [1.5, 1.5];
        let (a, b) = (m.predict(&x, 1.0).pred, fresh.predict(&x, 1.0).pred);
        for (p, q) in a.iter().zip(&b) {
            close(*p, *q, 1e-9);
        }
    }
}

/// A discrete likelihood reads no Gaussian ridge.
fn counts_cfg(k: usize, nc: usize) -> EwClassCfg {
    let mut c = cfg(k, nc, Covariance::Diagonal);
    c.precision_prior = 0.0;
    c
}

fn discrete(likelihood: Likelihood, o: impl FnOnce(&mut NaiveBayes)) -> EwClassOpts {
    let mut nb = NaiveBayes {
        likelihood,
        alpha: 1.0,
        binarize: (likelihood == Likelihood::Bernoulli).then_some(0.0),
        norm: false,
        n_categories: Vec::new(),
        max_state_bytes: None,
    };
    o(&mut nb);
    opts(|x| x.naive_bayes = Some(nb))
}

/// Each likelihood is named by the word it parses from, and `"gaussian"` is
/// none of them.
#[test]
fn each_likelihood_is_named_by_the_word_it_parses_from() {
    use Likelihood::{Bernoulli, Categorical, Complement, Multinomial};
    for (l, word) in [
        (Multinomial, "multinomial"),
        (Bernoulli, "bernoulli"),
        (Complement, "complement"),
        (Categorical, "categorical"),
    ] {
        assert_eq!(l.name(), word);
        assert_eq!(Likelihood::parse(word), Ok(Some(l)));
    }
    assert_eq!(Likelihood::parse("gaussian"), Ok(None));
    assert!(Likelihood::parse("poisson").is_err());
    let c = || counts_cfg(2, 2);
    let m = EwClass::with_opts(c(), discrete(Multinomial, |_| {})).unwrap();
    assert_eq!(m.likelihood(), "multinomial");
    let gaussian = cfg(2, 2, Covariance::Diagonal);
    assert_eq!(EwClass::new(gaussian).unwrap().likelihood(), "gaussian");
}

/// A Bernoulli threshold that is not finite is refused, and the classes' bytes
/// may reach their cap and no further.
#[test]
fn a_threshold_and_a_cap_are_held_to_their_bounds() {
    let c = counts_cfg(2, 2);
    for b in [f64::NAN, f64::INFINITY] {
        let o = discrete(Likelihood::Bernoulli, |nb| nb.binarize = Some(b));
        assert!(c.validate_with_opts(Some(&o)).is_err(), "{b}");
    }
    let bytes = NaiveBayes::state_bytes(2, 2, false);
    let capped = |cap| {
        discrete(Likelihood::Multinomial, move |nb| {
            nb.max_state_bytes = Some(cap)
        })
    };
    assert!(c.validate_with_opts(Some(&capped(bytes))).is_ok());
    assert!(c.validate_with_opts(Some(&capped(bytes - 1))).is_err());
}

/// A feature at the threshold is a 0 to learn and to score.
#[test]
fn a_feature_at_the_threshold_is_not_above_it() {
    let nb = |x: &[f64]| {
        let n = NaiveBayes {
            likelihood: Likelihood::Bernoulli,
            alpha: 1.0,
            binarize: Some(2.0),
            norm: false,
            n_categories: Vec::new(),
            max_state_bytes: None,
        };
        let mut out = Vec::new();
        n.transform_into(x, &mut out);
        out
    };
    assert_eq!(nb(&[1.0, 2.0, 3.0]), [0.0, 0.0, 1.0]);

    let o = discrete(Likelihood::Bernoulli, |nb| nb.binarize = Some(2.0));
    let mut m = EwClass::with_opts(counts_cfg(1, 2), o).unwrap();
    for (x, c) in [([5.0], 0.0), ([5.0], 0.0), ([0.0], 1.0), ([0.0], 1.0)] {
        m.step(&x, &[Some(c)], 1.0, 1.0);
    }
    // Under the threshold the row is a 0, as class 1's rows are.
    let at = m.predict(&[2.0], 1.0).pred;
    let below = m.predict(&[0.0], 1.0).pred;
    assert_eq!(at, below);
    assert!(at[2] > 0.5, "{at:?}");
}

/// A class never seen takes no probability, though its prior is given.
#[test]
fn a_class_never_seen_takes_no_probability_under_fixed_priors() {
    let o = discrete(Likelihood::Multinomial, |_| {});
    let o = opts(|x| {
        x.naive_bayes = o.naive_bayes.clone();
        x.priors = Some(vec![0.25, 0.25, 0.5]);
    });
    let mut m = EwClass::with_opts(counts_cfg(2, 3), o).unwrap();
    for (x, c) in [([3.0, 1.0], 0.0), ([1.0, 4.0], 1.0)] {
        m.step(&x, &[Some(c)], 1.0, 1.0);
    }
    assert_eq!(m.predict(&[2.0, 2.0], 1.0).pred[3], 0.0);
}

/// Each class's accumulator starts with the model's ridge: its precision is
/// `(C + prior/n I)⁻¹` for the class's own covariance.
#[test]
fn each_class_accumulator_holds_the_models_ridge() {
    let mut m = EwClass::new(cfg(2, 2, Covariance::Full)).unwrap();
    for (x, c) in [([1.0, 2.0], 0.0), ([3.0, 1.0], 0.0), ([0.0, 0.0], 1.0)] {
        m.step(&x, &[Some(c)], 1.0, 1.0);
    }
    // Class 0: mean (2, 1.5), covariance [[1, -0.5], [-0.5, 0.25]], n = 2.
    let want = oracle::inverse(&[1.25, -0.5, -0.5, 0.5]);
    let got = m.class_cov(0).unwrap().precision().expect("a prior");
    for (a, b) in got.iter().zip(&want) {
        close(*a, *b, 1e-12);
    }
}

/// A window whose labelled weight is under `1e-12` of the history's reads as
/// empty; one above it is counted.
#[test]
fn a_window_under_the_empty_fraction_counts_nothing() {
    for covariance in [Covariance::Full, Covariance::Diagonal] {
        // Three rows in the window against eight of weight 100: shares of
        // about 4e-15 and 4e-11 of the whole.
        for (small, want) in [(1e-12, 0.0), (1e-8, 3.0)] {
            let mut m = windowed(covariance, 1e12, 3.0);
            for t in 0..8 {
                m.step(&[0.1, 0.2], &[Some(f64::from(t % 2))], 1.0, 100.0);
            }
            for t in 0..6 {
                m.step(&[0.3, 0.1], &[Some(f64::from(t % 2))], 1.0, small);
            }
            let mut kish = Vec::new();
            m.target_kish_into(&mut kish);
            assert_eq!(kish[0], want, "{covariance:?} {small}");
            // The labelled weight reads empty by the same rule.
            let mut eff = Vec::new();
            m.target_n_eff_into(&mut eff);
            assert!(
                (eff[0] - want * small).abs() <= 1e-4 * want * small,
                "{covariance:?} {small}: {}",
                eff[0]
            );
        }
    }
}

/// The pooled shrinkage toward the diagonal is the same at any size of the
/// data, also with a feature constant in every class and two constant in one
/// class alone, whose fourth moments are 0 there.
#[test]
fn constant_features_leave_the_pooled_diagonal_shrinkage_free_of_size() {
    let mut d = Draws(41);
    // Feature 0 is 3 throughout; features 1 and 2 are constant in class 0
    // and vary together in class 1; feature 3 varies in both.
    let data: Vec<([f64; 4], usize)> = (0..30)
        .map(|t| {
            let c = t % 2;
            let (a, b) = (d.next(), d.next());
            let (f1, f2) = if c == 0 {
                (1.0, 2.0)
            } else {
                (1.0 + a, 2.0 + a + 0.5 * b)
            };
            ([3.0, f1, f2, b + 0.3 * c as f64 + 0.5 * a], c)
        })
        .collect();
    let read = |scale: f64| {
        let mut c = cfg(4, 2, Covariance::Shared);
        c.precision_prior = 1e-300;
        c.shrinkage = Some(Shrinkage::LedoitWolfDiag);
        let mut m = EwClass::new(c).unwrap();
        for (x, class) in &data {
            let x: Vec<f64> = x.iter().map(|v| v * scale).collect();
            m.step(&x, &[Some(*class as f64)], 1.0, 1.0);
        }
        let q = [3.0, 1.2, 2.1, 0.1].map(|v| v * scale);
        m.predict(&q, 1.0).pred
    };
    let base = read(1.0);
    assert!(base[1] > 0.01 && base[1] < 0.99, "{base:?}");
    for scale in [2f64.powi(300), 2f64.powi(-300)] {
        let got = read(scale);
        for c in 0..3 {
            close(got[c], base[c], 1e-7);
        }
    }
}

/// Settling a model at a stamp drops the same first-row records a read's copy
/// at that stamp drops, whether the window moves in part or empties.
#[test]
fn settling_leaves_the_model_a_read_would_take() {
    for covariance in [Covariance::Full, Covariance::Diagonal] {
        let mut m = windowed(covariance, f64::INFINITY, 6.0);
        for t in 1..=12 {
            m.stamp_next(Stamp::from(f64::from(t)));
            m.step(
                &[f64::from(t % 3), 1.0],
                &[Some(f64::from(t % 2))],
                1.0,
                1.0 + f64::from(t),
            );
        }
        for at in [15.0, 1000.0] {
            let copy = m.read_copy_at(Stamp::from(at)).expect("a cut");
            let mut settled = m.clone();
            settled.settle(Stamp::from(at));
            let records = |m: &EwClass| m.win.as_ref().unwrap().firsts.clone();
            assert_eq!(records(&settled), records(&copy), "{covariance:?} {at}");
            assert_ne!(records(&settled), records(&m), "{covariance:?} {at}");
            assert_eq!(settled.n_eff(), copy.n_eff());
        }
    }
}

/// A multinomial class reads `π_c Π_j ((N_cj + α)/(N_c + αp))^x_j`, a
/// Bernoulli class the product of its smoothed feature shares, at classes of
/// unequal sizes and a smoothing count other than 1.
#[test]
fn the_counts_likelihoods_are_their_definitions_at_unequal_classes() {
    let train: [([f64; 3], usize); 5] = [
        ([4.0, 0.0, 1.0], 0),
        ([6.0, 1.0, 0.0], 0),
        ([5.0, 0.0, 2.0], 0),
        ([0.0, 1.0, 1.0], 1),
        ([1.0, 2.0, 0.0], 0),
    ];
    let alpha = 0.5;
    let x = [1.0, 2.0, 1.0];
    for likelihood in [Likelihood::Multinomial, Likelihood::Bernoulli] {
        let o = discrete(likelihood, |nb| nb.alpha = alpha);
        let mut m = EwClass::with_opts(counts_cfg(3, 2), o).unwrap();
        for (row, c) in train {
            m.step(&row, &[Some(c as f64)], 1.0, 1.0);
        }
        let ell: Vec<f64> = (0..2)
            .map(|c| {
                let rows: Vec<[f64; 3]> = train.iter().filter(|r| r.1 == c).map(|r| r.0).collect();
                let n = rows.len() as f64;
                let mut ell = (n / train.len() as f64).ln();
                let total: f64 = rows.iter().flatten().sum();
                for j in 0..3 {
                    if likelihood == Likelihood::Multinomial {
                        let count: f64 = rows.iter().map(|r| r[j]).sum();
                        ell += x[j] * ((count + alpha) / (total + alpha * 3.0)).ln();
                    } else {
                        let ones = rows.iter().filter(|r| r[j] > 0.0).count() as f64;
                        let share = (ones + alpha) / (n + 2.0 * alpha);
                        ell += if x[j] > 0.0 { share } else { 1.0 - share }.ln();
                    }
                }
                ell
            })
            .collect();
        let z: f64 = ell.iter().map(|l| l.exp()).sum();
        let got = m.predict(&x, 1.0).pred;
        for c in 0..2 {
            close(got[1 + c], ell[c].exp() / z, 1e-12);
        }
    }
}

/// Classes whose fourth moments need no scale are pooled by the plain sum;
/// only data past the doubles' range takes the scaled one.
#[test]
fn ordinary_classes_are_pooled_without_scales() {
    for (size, scaled) in [(1.0, false), (2f64.powi(300), true)] {
        let mut c = cfg(2, 2, Covariance::Shared);
        c.precision_prior = 1e-300;
        c.shrinkage = Some(Shrinkage::LedoitWolfDiag);
        let mut m = EwClass::new(c).unwrap();
        for (x, class) in rows(12, 2, 2, 19) {
            let x = [x[0] * size, x[1] * size];
            m.step(&x, &[Some(class as f64)], 1.0, 1.0);
        }
        let before = SCALED_POOLS.with(|t| t.get());
        assert!(m.predict(&[size, size], 1.0).pred[1].is_finite());
        assert_eq!(SCALED_POOLS.with(|t| t.get()) > before, scaled, "{size}");
    }
}
