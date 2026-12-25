//! A late row's weight in each memory: the fast one forgets first.

use super::*;

/// The slow memory's weight, and each feature's mean and variance in it.
fn slow(f: &FeatureHealth) -> (f64, Vec<(f64, f64)>) {
    let k = f.slow.k();
    let of = |i| {
        let (hi, lo) = f.slow.mean_pair(i);
        (hi + lo, f.slow.var(i))
    };
    (f.slow.n_eff(), (0..k).map(of).collect())
}

/// A row so late that its fast weight is 0 teaches the slow memory itself,
/// at its slow weight, and the fast one nothing.
#[test]
fn a_row_the_fast_memory_has_forgotten_teaches_the_slow_one_itself() {
    let rows = [[3.0, -1.0], [5.0, 1.0], [4.0, 0.5]];
    let late = [7.0, 2.0];
    let mut f = FeatureHealth::new(2);
    for x in &rows {
        f.update(x, 1.0, 1.0);
    }
    let before = f.clone();
    f.update_aged(&late, 1.0, (0.0, 0.25));
    assert_eq!(f.fast, before.fast, "the fast memory");
    let (w, got) = slow(&f);
    assert_eq!(w, 3.25);
    for (i, (mean, var)) in got.into_iter().enumerate() {
        let all = || rows.iter().map(|r| (r[i], 1.0)).chain([(late[i], 0.25)]);
        let m = all().map(|(x, w)| w * x).sum::<f64>() / w;
        let v = all().map(|(x, w)| w * (x - m).powi(2)).sum::<f64>() / w;
        assert!((mean - m).abs() < 1e-14, "{i}: {mean} against {m}");
        assert!((var - v).abs() < 1e-14, "{i}: {var} against {v}");
    }
}

/// A row of no weight in either memory only ages them, whatever it holds.
#[test]
fn a_row_of_no_weight_in_either_memory_teaches_neither() {
    let mut f = FeatureHealth::new(1);
    f.update(&[3.0], 1.0, 1.0);
    f.update(&[5.0], 1.0, 1.0);
    for x in [1e300, f64::NAN] {
        let mut g = f.clone();
        g.update_aged(&[x], 1.0, (0.0, 0.0));
        assert_eq!(g, f, "{x}");
    }
    let mut g = f.clone();
    g.update_aged(&[f64::NAN], 1.0, (0.0, 0.25));
    assert_eq!(g, f, "a feature that is not finite");
}
