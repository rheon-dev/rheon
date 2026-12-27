//! What a row costs, held where an output cannot show it: a cache that is
//! not used, or a try too many, gives the same numbers, only slower.

use super::tests::{cfg, stream};
use super::*;
use crate::OnlineModel;

fn factors() -> usize {
    fit::FACTORS.with(std::cell::Cell::get)
}

/// Past the start, the recursion's solve factors `G̃` once a learned row, and
/// the gate reads the rows after it from that factor, `O(k²)`: no read factors
/// it again, `O(k³)`. Where no factor is held (after `restore()` or a row that
/// aged the sums and solved nothing), the first read factors once into the
/// lazy cache and subsequent reads reuse it.
#[test]
fn the_gate_reads_the_factor_the_solve_left() {
    let mut m = Tobit::new(cfg(3, Some(0.0), None)).unwrap();
    let mut out = Vec::new();
    let mut read = 0;
    for (x, y) in stream(3, 1500, 17, Some(0.0), None) {
        let done = m.start[0].done;
        m.step(&x, &[Some(y)], 1.0, 1.0);
        // Before the start commits, a try replaces the sums and the fit
        // after the row's solve, and the reads of that row factor them.
        if !done {
            continue;
        }
        let n = factors();
        assert!(m.error_inflation_gate_into(&x, 1.0, &mut out, 2.0));
        assert!(m.error_inflation_into(&mut out));
        assert!(m.row_error_inflation_into(&x, 1.0, &mut out));
        assert_eq!(factors(), n, "a read factored again");
        read += 1;
    }
    assert!(read > 200, "{read}");
    let x = [0.3, -0.2, 0.1];
    m.work.fac_ok[0] = false;
    let n = factors();
    assert!(m.error_inflation_gate_into(&x, 1.0, &mut out, 2.0));
    assert_eq!(factors(), n + 1, "first read populates lazy cache");
    assert!(m.error_inflation_into(&mut out));
    assert_eq!(factors(), n + 1, "second read reuses cached factor");
    assert!(m.row_error_inflation_into(&x, 1.0, &mut out));
    assert_eq!(factors(), n + 1, "third read reuses cached factor");
}

/// A target's start is tried at every learned row up to the first check and
/// then at each doubling, so a start of `n` rows takes about `first +
/// log₂(n / first)` tries, each `O(n)`, not `n` of them, `O(n²)`. Once a fit
/// is taken it is tried at the first check and each doubling alone. At the
/// room every row is a try, and under `n_params` rows held none is.
#[test]
fn a_start_is_tried_at_every_row_to_the_first_check_then_at_each_doubling() {
    let mut m = Tobit::new(TobitCfg {
        max_state_bytes: Some(1 << 16),
        ..cfg(3, Some(0.0), None)
    })
    .unwrap();
    let (width, np) = (m.cfg.design().width(), m.cfg.design().np());
    let (first, room) = (m.cfg.first_check(), m.cfg.room_rows() as usize);
    assert!(first as usize > np && room > 8 * first as usize, "{room}");
    let due = |m: &mut Tobit, retry_from: u32| -> Vec<u32> {
        m.start[0].retry_from = retry_from;
        (1..=8 * first + 1)
            .filter(|&n| {
                m.start[0].learned = n;
                m.due(0)
            })
            .collect()
    };
    let doublings = [2 * first, 4 * first, 8 * first];
    m.start[0].rows = vec![0.0; np * width];
    let waiting: Vec<u32> = (1..=first).chain(doublings).collect();
    assert_eq!(due(&mut m, 0), waiting);
    // After a one-sided limit the count runs from the row that left it.
    let again: Vec<u32> = waiting
        .iter()
        .map(|n| n + 5)
        .filter(|&n| n <= 8 * first + 1)
        .collect();
    assert_eq!(due(&mut m, 5), again);
    m.psi[0] = vec![1.0; np];
    let taken: Vec<u32> = [first].into_iter().chain(doublings).collect();
    assert_eq!(due(&mut m, 0), taken);
    m.start[0].rows = vec![0.0; room * width];
    assert_eq!(due(&mut m, 0).len(), 8 * first as usize + 1, "at the room");
    m.psi[0].clear();
    m.start[0].rows = vec![0.0; (np - 1) * width];
    assert_eq!(due(&mut m, 0), Vec::<u32>::new(), "under n_params held");
}

/// Restored multi-target `Tobit` populates `predict_fac` once per target on
/// the first immutable gate read, reuses it across subsequent reads, matches
/// in-memory outputs to the bit, and clears it cleanly on `step`.
#[test]
fn load_gates_cache_factor_and_clear_on_step() {
    let bits = |v: &[f64]| v.iter().map(|a| a.to_bits()).collect::<Vec<_>>();
    let mut c = cfg(3, Some(0.0), None);
    c.n_targets = 2;
    c.decay = Decay::Halflife(50.0);
    let mut m = Tobit::new(c).unwrap();
    let rows = stream(3, 1500, 23, Some(0.0), None);
    for (x, y) in &rows[..1400] {
        m.step(x, &[Some(*y), Some(*y * 0.7 + 0.3)], 1.0, 1.0);
    }
    assert!(m.start[0].done && m.start[1].done);
    let probe = &rows[1401].0;
    let (mut w_ei, mut w_row, mut w_gate) = (Vec::new(), Vec::new(), Vec::new());
    assert!(m.error_inflation_into(&mut w_ei));
    assert!(m.row_error_inflation_into(probe, 1.0, &mut w_row));
    assert!(m.error_inflation_gate_into(probe, 1.0, &mut w_gate, 2.0));

    let bytes = rmp_serde::to_vec_named(&m.state()).unwrap();
    let mut restored = Tobit::restore(&rmp_serde::from_slice(&bytes).unwrap()).unwrap();
    assert!(restored.work.fac_ok.iter().all(|&ok| !ok));
    assert!(!restored.work.predict_fac.is_populated());

    let n0 = factors();
    let (mut g_ei, mut g_row, mut g_gate) = (Vec::new(), Vec::new(), Vec::new());
    assert!(restored.error_inflation_into(&mut g_ei));
    assert_eq!(factors(), n0 + 2, "populates once per target");
    assert!(restored.work.predict_fac.is_populated());
    assert_eq!(bits(&g_ei), bits(&w_ei));

    for _ in 0..3 {
        assert!(restored.error_inflation_into(&mut g_ei));
        assert!(restored.row_error_inflation_into(probe, 1.0, &mut g_row));
        assert!(restored.error_inflation_gate_into(probe, 1.0, &mut g_gate, 2.0));
        assert_eq!(factors(), n0 + 2, "subsequent reads reuse cached factors");
        assert_eq!(bits(&g_ei), bits(&w_ei));
        assert_eq!(bits(&g_row), bits(&w_row));
        assert_eq!(bits(&g_gate), bits(&w_gate));
    }

    let (xn, yn) = &rows[1405];
    m.step(xn, &[Some(*yn), Some(*yn * 0.7 + 0.3)], 1.0, 1.0);
    restored.step(xn, &[Some(*yn), Some(*yn * 0.7 + 0.3)], 1.0, 1.0);
    assert!(!restored.work.predict_fac.is_populated());
    restored.work.fac_ok.fill(false);
    let n1 = factors();
    assert!(restored.error_inflation_gate_into(probe, 1.0, &mut g_gate, 2.0));
    assert!(m.error_inflation_gate_into(probe, 1.0, &mut w_gate, 2.0));
    assert_eq!(factors(), n1 + 2, "recomputes after step");
    assert_eq!(bits(&g_gate), bits(&w_gate));
}
