//! The far tail's refusals.

use super::*;

/// A far tail stands on the far side of `τ₀` at a distance from it: at `τ₀`
/// itself the distance to the integrand's singularity is 0 and there is
/// nothing to read, so it is refused before any panel is summed.
#[test]
fn a_far_tail_at_the_centre_is_refused_before_any_panel() {
    let g = Grid::of(&[0.0, 0.0, 0.5, 0.0]);
    for lower in [true, false] {
        FAR_PANELS_TAKEN.with(|c| c.set(0));
        assert!(g.far(g.tau0, lower, true).is_none());
        assert_eq!(FAR_PANELS_TAKEN.with(std::cell::Cell::get), 0, "{lower}");
        let off = if lower { g.tau0 - 1.0 } else { g.tau0 + 1.0 };
        assert!(g.far(off, lower, true).is_some());
        assert!(FAR_PANELS_TAKEN.with(std::cell::Cell::get) > 0, "{lower}");
    }
}

/// A tail whose sum overflows has no logarithm, and is refused whole: its
/// slope alone, `ζ K₁ₑ / ∞ = 0`, is finite and must not carry it. At
/// `ζ = 10⁻³⁰⁰` (far under the fit's floor) `K₁ₑ(a cosh t) ≈ 1/(a cosh t)`
/// is `10³⁰⁰` and the singularity `10⁻¹⁰` away.
#[test]
fn a_far_tail_that_overflows_is_refused() {
    let g = Grid::of(&[0.0, 0.0, 0.0, libm::log(1e-300)]);
    assert_eq!(g.far(1e-10, false, false), None);
}
