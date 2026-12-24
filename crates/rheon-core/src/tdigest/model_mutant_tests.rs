//! `TDigestModel`'s tests for what a changed operator could slip past, read
//! against the module's rules.

use super::*;

fn cfg(compression: f64, levels: &[f64]) -> TDigestModelCfg {
    TDigestModelCfg {
        n_targets: 1,
        compression,
        levels: levels.to_vec(),
        max_state_bytes: None,
        decay: no_decay(),
    }
}

/// A level exactly at the compression's resolved edge is taken, one just
/// nearer the end of the range is refused, naming a compression that resolves
/// it.
#[test]
fn the_resolved_edge_itself_is_taken() {
    let edge = TDigest::resolved_from(100.0);
    assert_eq!(cfg(100.0, &[edge]).validate(), Ok(()));
    let nearer = edge * (1.0 - 1e-9);
    let e = cfg(100.0, &[nearer]).validate().unwrap_err();
    assert!(e.contains("falls in its outer half"), "{e}");
    assert!(e.contains("at least 101"), "{e}");
}
