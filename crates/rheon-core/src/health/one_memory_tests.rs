//! A row with a weight in one memory only.

use super::*;

/// A memory the row has no weight in only ages, and the other learns the row
/// at its own weight: here the fast memory learns and the slow one only ages
/// (the mirror of the late row, whose fast weight is 0).
#[test]
fn a_row_the_slow_memory_has_no_weight_for_teaches_the_fast_one_alone() {
    let rows = [[3.0, -1.0], [5.0, 1.0], [4.0, 0.5]];
    let late = [7.0, 2.0];
    let mut f = FeatureHealth::new(2);
    for x in &rows {
        f.update(x, 1.0, 1.0);
    }
    let before = f.clone();
    f.update_aged(&late, 1.0, (0.25, 0.0));
    assert_eq!(f.slow, before.slow, "the slow memory");
    assert_eq!(f.fast.n_eff(), 3.25);
    for i in 0..2 {
        let all = || rows.iter().map(|r| (r[i], 1.0)).chain([(late[i], 0.25)]);
        let m = all().map(|(x, w)| w * x).sum::<f64>() / 3.25;
        let v = all().map(|(x, w)| w * (x - m).powi(2)).sum::<f64>() / 3.25;
        let (hi, lo) = f.fast.mean_pair(i);
        assert!((hi + lo - m).abs() < 1e-14, "{i}: {} against {m}", hi + lo);
        assert!((f.fast.var(i) - v).abs() < 1e-14, "{i} against {v}");
    }
}
