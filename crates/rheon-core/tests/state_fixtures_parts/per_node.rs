//! The `dist_fit` cases whose written state is held to a bound of its frozen
//! file, the file kept as committed: the normal inverse Gaussian's, which read
//! their expected information node by node (rule 5's forty-eighth exception),
//! and the gamma's under a `resolution`, whose start reads the information of
//! laws wider than 81 bins (the hundred-and-eleventh). Moved out of the root
//! file, which the repository caps in size.

use super::*;

/// The `dist_fit` cases of the normal inverse Gaussian whose saved fit now
/// reads its expected information as each quadrature node's scores taken to
/// the fit's coordinates before their outer product (positive semi-definite
/// by construction), where it was `Jᵀ I(θ) J` formed after the quadrature,
/// whose rounding near the normal at a large skew left a direction of
/// negative curvature. The same information, another rounding: the state
/// this build writes after the cases' rows is its fixture's within
/// [`PER_NODE_STATE`], each double relative to its frozen twin, and the
/// frozen state goes on to its frozen continuation to the bit (every
/// fixture's check). The committed files are 2.1.0's, kept. Rule 5's
/// forty-eighth exception, the user's, 2026-12-06.
pub(super) const PER_NODE_INFORMATION: &[&str] = &["dist_fit_nig_heavy", "dist_fit_nig_buffering"];

/// [`PER_NODE_INFORMATION`]'s bound on the written state, relative to each
/// frozen double: measured 2.2e-7 on `dist_fit_nig_heavy` (an entry of the
/// information near 0; the fit's parameters about 1e-9) and 8.1e-14 on
/// `dist_fit_nig_buffering` (macOS arm64, 2026-12-06), rounded up.
pub(super) const PER_NODE_STATE: f64 = 2.5e-7;

/// The `dist_fit` case whose written state moved when the information of a
/// rounded row came to be summed from the law's mode where the first 81 bins
/// above `floc` do not hold the law. The case's own law lies within them, and
/// its frozen state goes on to the bit; but the start's search passes laws that
/// do not, and ends elsewhere to the rounding of its own stop. The committed
/// file is kept: `v75/`'s file of the same case converts to its bytes. Rule 5's
/// hundred-and-eleventh exception, the user's, 2026-12-25.
pub(super) const RESOLUTION_START: &str = "dist_fit_gamma_resolution";

/// [`RESOLUTION_START`]'s bound on the written state, relative to each frozen
/// double: 12 of 46 differ, by at most 5.5e-7, a sum of slopes that nearly
/// cancels; the parameters by 4.5e-8 and 6.5e-9, the information by 1.0e-8
/// (Linux x86-64, 2026-12-25), rounded up. The file was written on macOS arm64,
/// where the figure is still to be read.
pub(super) const RESOLUTION_STATE: f64 = 1e-6;

/// The bound a case's written state is held to beside its frozen file, `None`
/// for every case that must be the file's to the bit.
pub(super) fn bound_of(name: &str) -> Option<f64> {
    if PER_NODE_INFORMATION.contains(&name) {
        Some(PER_NODE_STATE)
    } else {
        (name == RESOLUTION_START).then_some(RESOLUTION_STATE)
    }
}

/// Whether the state this build writes for a case with a bound ([`bound_of`])
/// is its frozen fixture's within it, relative, field for field, and the frozen state goes on to its frozen continuation to the
/// bit; `None` where it is, else the first difference.
pub(super) fn bound_differs(case: &Case, f: &Fixture, bound: f64) -> Option<String> {
    use rmpv::Value as V;
    fn walk(g: &V, w: &V, bound: f64, at: &str) -> Option<String> {
        match (g, w) {
            (V::Map(g), V::Map(w)) if g.len() == w.len() => {
                g.iter().zip(w).find_map(|((gk, gv), (wk, wv))| {
                    if gk == wk {
                        walk(gv, wv, bound, &format!("{at}.{gk}"))
                    } else {
                        Some(format!("{at}: key {gk} against {wk}"))
                    }
                })
            }
            (V::Array(g), V::Array(w)) if g.len() == w.len() => g
                .iter()
                .zip(w)
                .enumerate()
                .find_map(|(i, (gv, wv))| walk(gv, wv, bound, &format!("{at}[{i}]"))),
            (V::F64(g), V::F64(w)) => {
                let same = g.to_bits() == w.to_bits()
                    || (g.is_finite() && (g - w).abs() <= bound * w.abs());
                (!same).then(|| format!("{at}: {g:e} against {w:e} (bound {bound:e})"))
            }
            _ => (g != w).then(|| format!("{at}: {g} against {w}")),
        }
    }
    let (m, _) = saved(case);
    let decode = |b: &[u8]| rmpv::decode::read_value(&mut &b[..]).unwrap();
    if let Some(d) = walk(
        &decode(&named(&m.state())),
        &decode(&f.bytes()),
        bound,
        "state",
    ) {
        return Some(d);
    }
    let mut back = load(case, &f.bytes()).ok()?;
    for (i, (row, want)) in f.rows().iter().zip(f.outs()).enumerate() {
        let got = back.step(row);
        let all = |o: &Out| {
            o.pred
                .iter()
                .copied()
                .chain([o.n_eff])
                .chain(o.extra.iter().copied())
                .collect::<Vec<_>>()
        };
        if all(&got).len() != all(&want).len()
            || all(&got)
                .iter()
                .zip(all(&want))
                .any(|(g, w)| !agree(*g, w, 0.0))
        {
            return Some(format!("row {i} after the save: another report"));
        }
    }
    None
}
