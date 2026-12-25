//! The weight of the first window's profile where the window holds more rows
//! than the warm-up buffer, so that the profile is a sample of them scaled up:
//! it is the weight learned, which `min_weight` is held to.

use super::*;

/// The defaults with two learned features, whose buffer holds 7,513 rows.
fn cfg(window_rows: usize, min_weight: f64) -> HalfSpaceTreesCfg {
    HalfSpaceTreesCfg {
        n_features: 2,
        n_trees: 10,
        height: 8,
        window_rows: Some(window_rows),
        limits: vec![None, None],
        min_weight,
        seed: 7,
        group_hash: 0,
        slot: 0,
        max_state_bytes: None,
        window_clock: None,
    }
}

fn row(i: usize) -> [f64; 2] {
    let a = ((i * 37 + 11) % 1009) as f64 / 1008.0;
    let b = ((i * 53 + 7) % 997) as f64 / 996.0;
    [a, b]
}

/// A window of exactly `min_weight` rows is enough, sampled or not: the row
/// after the first window is scored, and so is every one of the second. The
/// sample's scaled weights summed to 9999.999999998701 for 10,000 rows, and
/// the whole second window was withheld. One row more asked for is not met,
/// and there the second window is withheld.
#[test]
fn a_first_window_of_min_weight_rows_is_enough() {
    for rows in [5_000usize, 8_000, 10_000, 12_000, 20_000, 25_000] {
        for (short, min_weight) in [(false, rows as f64), (true, rows as f64 + 1.0)] {
            let mut m = HalfSpaceTrees::new(cfg(rows, min_weight)).unwrap();
            assert_eq!(m.cfg.warm_row_cap(), 7_513);
            for i in 0..rows {
                assert!(m.step(&row(i), &[], 1.0, 1.0).pred[0].is_nan());
            }
            assert!(!m.first_window, "closed on its last row");
            for i in [rows, rows + 1] {
                let at = m.predict(&row(i), 1.0);
                assert_eq!(at.n_eff, rows as f64, "the weight learned, {rows}");
                assert_eq!(at.pred[0].is_nan(), short, "{rows} rows of {min_weight}");
                let step = m.step(&row(i), &[], 1.0, 1.0);
                assert_eq!(step.pred[0].to_bits(), at.pred[0].to_bits());
                assert_eq!(step.n_eff, at.n_eff);
            }
        }
    }
}

/// At unequal weights too, and in both forms of the window: every tree's root
/// is the sum of the weights learned, to the bit, and each node the sum of its
/// two children to rounding.
#[test]
fn a_sampled_profiles_root_is_the_weight_learned() {
    for clock in [false, true] {
        let mut c = cfg(9_000, 0.0);
        if clock {
            (c.window_rows, c.window_clock) = (None, Some(9_000.0));
        }
        let mut m = HalfSpaceTrees::new(c).unwrap();
        let mut sum = 0.0;
        for i in 0..9_000 {
            let w = 0.1 + ((i * 29) % 31) as f64 / 7.0;
            m.step(&row(i), &[], 1.0, w);
            sum += w;
        }
        // The clock's first period closes on the row after it, which is read
        // at the profile it closes and learned into the next.
        let at = m.step(&row(9_000), &[], 1.0, 1.0);
        assert_eq!(at.n_eff.to_bits(), sum.to_bits(), "clock {clock}");
        assert!(!m.first_window && at.pred[0] > 0.0);
        for tree in m.r.chunks_exact(m.cfg.n_nodes()) {
            assert_eq!(tree[0].to_bits(), sum.to_bits(), "clock {clock}");
            for i in 0..m.cfg.n_internal() {
                let both = tree[2 * i + 1] + tree[2 * i + 2];
                assert!((tree[i] - both).abs() < 1e-11 * sum, "node {i}");
            }
        }
    }
}
