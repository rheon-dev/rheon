//! EDDM's largest `p' + 2s'` held to the distances between errors.

use super::*;

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 11) as f64 / (1u64 << 53) as f64
}

/// Past the warm start, the largest of the distances' mean plus twice their
/// sample deviation.
#[test]
fn the_largest_mean_and_two_deviations_is_kept() {
    let mut e = Eddm::new(10, 0.0);
    let (mut last, mut ds, mut max) = (0u64, Vec::<f64>::new(), -1.0f64);
    let mut s = 19u64;
    for t in 1..=2000u64 {
        let err = lcg(&mut s) < 0.2;
        e.update(err);
        assert_eq!(e.n(), t);
        if !err {
            continue;
        }
        ds.push((t - last) as f64);
        last = t;
        if ds.len() > 10 && t > 10 {
            let k = ds.len() as f64;
            let mean = ds.iter().sum::<f64>() / k;
            let var = ds.iter().map(|d| (d - mean) * (d - mean)).sum::<f64>() / (k - 1.0);
            max = max.max(mean + 2.0 * var.sqrt());
        }
        let got = e.distances().2;
        assert!((got - max).abs() < 1e-9 * max.abs(), "row {t}: {got} {max}");
    }
}
