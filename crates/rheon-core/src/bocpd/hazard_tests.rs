//! The negative-binomial run-length hazard against its pmf.

use super::*;

fn close(got: f64, want: f64) -> bool {
    (got - want).abs() <= 1e-12 * want.abs()
}

/// Where the ratio's terms pass the range summed in plain doubles, the hazard
/// is still `P(L = t) / P(L ≥ t)`. At `k = 100`, `p = 0.01` and `t` near
/// `k`, `P(L ≥ t)` is 1 to the last bit, so `H = C(t−1, k−1) p^k
/// (1−p)^(t−k)`.
#[test]
fn a_hazard_too_small_for_a_plain_ratio_is_the_pmf() {
    let (k, p) = (100usize, 0.01f64);
    for past in [0usize, 1, 10] {
        let r = k - 1 + past;
        // ln C(k − 1 + past, past).
        let ln_choose: f64 = (1..=past)
            .map(|i| ((k - 1 + i) as f64 / i as f64).ln())
            .sum();
        let ln_h = ln_choose + k as f64 * p.ln() + past as f64 * (-p).ln_1p();
        let b = nb_branches(k, p, r);
        assert!(close(b.ln_break, ln_h), "{past}: {} {ln_h}", b.ln_break);
        // ln(1 − H) = −H for an H this small.
        assert!(close(b.ln_grow, -ln_h.exp()), "{past}: {}", b.ln_grow);
    }
}

/// Only a ratio whose terms pass `1e150` is summed in logs.
#[test]
fn a_hazard_is_summed_in_logs_only_where_it_must_be() {
    let summed = |k, p, r| {
        let before = LOG_SUMS.with(std::cell::Cell::get);
        nb_branches(k, p, r);
        LOG_SUMS.with(std::cell::Cell::get) - before
    };
    for r in [4, 5, 20, 1000] {
        assert_eq!(summed(5, 0.1, r), 0, "{r}");
    }
    // The last term is `99^99`, past `1e150` and within a double.
    assert_eq!(summed(100, 0.01, 99), 1);
}

/// A table holds the branches up to the longest run asked of it, never past
/// `max_run`, and none where no hazard is set.
#[test]
fn a_table_grows_to_the_run_lengths_asked_of_it() {
    let mut table = NbHazardTable::build(3, 0.1, 1000, 0);
    assert_eq!(table.entries.len(), 64);
    for (ask, held) in [(100, 101), (50, 101), (100, 101), (101, 102), (5000, 1000)] {
        table.ensure_len(ask);
        assert_eq!(table.entries.len(), held, "{ask}");
    }
    for (r, &b) in table.entries.iter().enumerate() {
        let want = nb_branches(3, 0.1, r);
        assert_eq!(
            (b.ln_break.to_bits(), b.ln_grow.to_bits()),
            (want.ln_break.to_bits(), want.ln_grow.to_bits()),
            "{r}"
        );
    }
    let mut none = NbHazardTable::default();
    none.ensure_len(10);
    assert!(none.entries.is_empty());
}
