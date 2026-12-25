//! The path `quantile`'s refit takes to its fit: the rows its passes build
//! at the band's edge, and the rules that freeze the band and weigh a
//! sparse band's rows (the module docs and the constants' docs).

use super::*;
use crate::huber_refit::RefitBuf;

/// The band is `|r| < h`, as `ρ_h` reads it: a residual exactly `h` from the
/// fit is outside it, and a blended pass takes its row at `alpha` of its
/// weight.
#[test]
fn a_residual_at_the_bands_edge_is_outside_it_in_a_blended_pass() {
    let (h, tau, alpha) = (3.0, 0.75, 0.125);
    let mut b = RefitBuf::new();
    b.learn(&[0.1, 0.2], 10.0, 2.5, 1.0, 1.0, 9);
    let t = b.take();
    let rows = Rows::new(&t.rows, &t.ages, 2);
    for (r, want) in [(h, alpha * 2.5), (-h, alpha * 2.5), (2.5, 2.5)] {
        let RowUpdate::Fit { w, .. } = blended_row(&rows, &[r], 0, h, tau, alpha) else {
            panic!("a least-squares row");
        };
        assert_eq!(w, want, "{r}");
    }
}
