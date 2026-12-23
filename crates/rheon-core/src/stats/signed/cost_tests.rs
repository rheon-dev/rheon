//! What a row costs, held where an output cannot show it: the tracked
//! median and MAD window moved by a few buckets a row, against a window
//! built again over every bucket, which reads the same.

use super::*;

fn rebuilds() -> usize {
    MAD_REBUILDS.with(std::cell::Cell::get)
}

fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

fn normal(s: &mut u64) -> f64 {
    let (u, v) = (lcg(s), lcg(s));
    (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
}

/// The window is built over again only where it cannot be moved: the first
/// row, a fold of the band, a rescale, or a median that leaves it. Values
/// within one octave of one sign fold nothing and, with no decay, rescale
/// nothing. Once the window holds many rows' weight each side of the median,
/// no row moves the median out of it, so no row builds it again.
#[test]
fn a_steady_stream_stops_building_the_window() {
    let mut q = SignedEwQuantile::anchored(IQR_BAND_OCTAVES).unwrap();
    let mut s = 71u64;
    for _ in 0..200 {
        q.add(2.0 + 1.9 * lcg(&mut s), 1.0);
    }
    let settled = rebuilds();
    for _ in 0..5_000 {
        q.add(2.0 + 1.9 * lcg(&mut s), 1.0);
    }
    assert_eq!(rebuilds(), settled, "built again on a settled stream");
    assert!(q.centered_mad_scale().is_some());
}

/// Residuals about 0, where the median moves on most rows and small values
/// reach past the band: a window is built for few of the rows (a fold, a
/// rescale, which a half-life of 200 rows takes once in 12,800, or a median
/// leaving the window), not for each row.
#[test]
fn a_moving_median_builds_the_window_on_few_rows() {
    for (seed, lam) in [(5u64, 1.0), (6, 0.5f64.powf(1.0 / 200.0))] {
        let mut q = SignedEwQuantile::anchored(IQR_BAND_OCTAVES).unwrap();
        let mut s = seed;
        let n = rebuilds();
        for _ in 0..20_000 {
            q.age(lam);
            q.add(normal(&mut s), 1.0);
        }
        let built = rebuilds() - n;
        assert!(built <= 20_000 / 100, "{seed}: {built} windows built");
    }
}
