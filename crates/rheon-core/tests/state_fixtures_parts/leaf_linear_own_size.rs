//! Kept `v75` `hoeffding_tree_regressor` states with linear leaves whose
//! `RidgeLeaf` ridge penalty and `PerceptronLeaf` step, L2 shrinkage, and
//! standardization now normalize by each leaf's running mean row weight
//! (`own_size`, PLAN 788 completion; rule 5's hundred-and-sixteenth exception,
//! the user's, 2026-12-26).
//!
//! A state saved before schema 76 holds no `own_size`; it loads with
//! `own_size = 1.0` for its history and goes on under the normalized rules
//! (tier (c)), so it no longer converts byte-for-byte to the current fixture
//! (whose non-unit-weight history was fitted under `own_size`).
//!
//! What is held: the state loads and re-saves bytes that load back the same
//! (tier (a)); its configuration matches the current fixture to the bit;
//! `n_eff` matches the frozen continuation to the bit on every row; no
//! prediction changes between withheld and served; and every continued
//! prediction and extra output is within [`bound`] of `1 + |frozen|`.
//! Measured on macOS arm64, 2026-12-26: `hoeffding_tree_regressor_linear`
//! `1.50e-5`, `hoeffding_tree_regressor_local_conformal` `5.19e-4`,
//! `hoeffding_tree_regressor_perceptron` `5.39e-4`.

use super::*;
use crate::cases::Run;

const CASES: &[(&str, f64)] = &[
    ("hoeffding_tree_regressor_linear", 2e-5),
    ("hoeffding_tree_regressor_local_conformal", 6e-4),
    ("hoeffding_tree_regressor_perceptron", 6e-4),
];

pub(super) fn kept(schema: u32, name: &str) -> bool {
    schema <= 75 && CASES.iter().any(|&(n, _)| n == name)
}

fn bound(name: &str) -> f64 {
    CASES.iter().find(|&&(n, _)| n == name).unwrap().1
}

pub(super) fn check(case: &Case, m: &mut Box<dyn Run>, f: &Fixture, current: &Fixture, what: &str) {
    let saved = named(&m.state());
    let again = load(case, &saved).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(
        named(&again.state()) == saved,
        "{what}: saved, loaded, saved"
    );
    let decode = |b: &[u8]| rmpv::decode::read_value(&mut &b[..]).unwrap();
    let (ours, theirs) = (decode(&saved), decode(&current.bytes()));
    assert_eq!(
        at(&ours, &["model", "HoeffdingTreeRegressor", "cfg"]),
        at(&theirs, &["model", "HoeffdingTreeRegressor", "cfg"]),
        "{what}: cfg is the current fixture's"
    );
    let limit = bound(f.name);
    let (mut moved, mut largest) = (0usize, 0.0f64);
    for (i, (row, frozen)) in f.rows().iter().zip(f.outs()).enumerate() {
        let got = m.step(row);
        assert_eq!(
            got.n_eff.to_bits(),
            frozen.n_eff.to_bits(),
            "{what}, row {i}: n_eff {} against {}",
            got.n_eff,
            frozen.n_eff
        );
        assert_eq!(got.pred.len(), frozen.pred.len(), "{what}, row {i}");
        assert_eq!(got.extra.len(), frozen.extra.len(), "{what}, row {i}");
        let pairs = got.pred.iter().zip(&frozen.pred);
        for (g, w) in pairs.chain(got.extra.iter().zip(&frozen.extra)) {
            assert_eq!(
                g.is_nan(),
                w.is_nan(),
                "{what}, row {i}: withheld or served anew ({g:e} against {w:e})"
            );
            if g.is_nan() || g.to_bits() == w.to_bits() {
                continue;
            }
            moved += 1;
            let gap = (g - w).abs() / (1.0 + w.abs());
            assert!(
                gap <= limit,
                "{what}, row {i}: {g:e} against the frozen {w:e}, {gap:e} of 1 + |frozen| > {limit:e}"
            );
            largest = largest.max(gap);
        }
    }
    if std::env::var_os("RHEON_PRINT_MOVES").is_some() {
        eprintln!("{what}: {moved} values moved, at most {largest:e} of 1 + |frozen|");
    }
}
