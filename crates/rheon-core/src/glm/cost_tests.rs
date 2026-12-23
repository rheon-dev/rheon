//! What a row costs, held where an output cannot show it: a cache that is
//! not used gives the same numbers, only slower.

use super::tests::{cfg_of, stream_of};
use super::*;
use crate::OnlineModel;

fn factors() -> usize {
    FACTORS_HELD.with(std::cell::Cell::get)
}

/// Under the standard-error gate (`standardize = true`, an intercept, a
/// link defined at 0), the learn of a row factors `G + P` once, and the gate
/// and the error inflation of the rows after it read that factor, `O(k²)`: no
/// row factors it a second time, `O(k³)`.
#[test]
fn a_learned_rows_factor_serves_the_reads_after_it() {
    for (family, decay) in [
        (GlmFamily::Poisson, Decay::Lam(1.0)),
        (GlmFamily::Gamma, Decay::Halflife(50.0)),
    ] {
        let mut m = Glm::new(GlmCfg {
            decay,
            standardize: Some(true),
            ..cfg_of(family, 2, 0)
        })
        .unwrap();
        let data = stream_of(family, 3, 400, 29);
        let mut out = Vec::new();
        let (mut before, mut read) = (0, 0);
        for (i, (x, y)) in data.iter().enumerate() {
            if i == 100 {
                assert!(!m.waits(0), "{family:?}: still waiting");
                before = factors();
            }
            m.step(x, &[Some(*y)], 1.0, 1.0);
            assert!(m.row_error_inflation_into(x, 1.0, &mut out));
            assert!(m.error_inflation_into(&mut out));
            assert!(m.error_inflation_gate_into(x, 1.0, &mut out, 2.0));
            read += usize::from(i >= 100 && out[0].is_finite());
        }
        assert_eq!(factors(), before, "{family:?}: a row factored again");
        assert!(read > 250, "{family:?}: the gate read {read} rows");
        // With no factor held, a read takes one, and an immutable read keeps
        // none for the next.
        m.work.l_valid[0] = false;
        let n = factors();
        assert!(m.row_error_inflation_into(&data[0].0, 1.0, &mut out));
        assert!(m.row_error_inflation_into(&data[0].0, 1.0, &mut out));
        assert_eq!(factors(), n + 2, "{family:?}: no factor held");
    }
}
