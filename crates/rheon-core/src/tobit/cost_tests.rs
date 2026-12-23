//! What a row costs, held where an output cannot show it: a cache that is
//! not used gives the same numbers, only slower.

use super::tests::{cfg, stream};
use super::*;
use crate::OnlineModel;

fn factors() -> usize {
    fit::FACTORS.with(std::cell::Cell::get)
}

/// Past the start, the recursion's solve factors `G̃` once a learned row, and
/// the gate reads the rows after it from that factor, `O(k²)`: no read factors it again,
/// `O(k³)`. Where no factor is held (a row aged the sums and solved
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
