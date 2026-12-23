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
/// it again, `O(k³)`. Where no factor is held (a row aged the sums and solved
/// nothing), each read takes one.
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
    assert_eq!(factors(), n + 1, "no factor held");
    assert!(m.error_inflation_into(&mut out));
    assert_eq!(factors(), n + 2, "no factor held");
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
