//! `krls` with a dictionary of atoms, as a member of an online wrapper.
//!
//! Its state grows with the rows until the dictionary is full, so a member
//! is counted at the most its settings let it hold and not at what it holds:
//!
//! ```text
//! full(m) = 9/8 (fixed bytes of KrlsCfg at m atoms, 8 a number)
//! ```
//!
//! with 9/8 the most the compact encoding writes a number at. The fixed
//! bytes are the larger of the warming scale sketches, held while the
//! dictionary is empty, and the full dictionary ([`KrlsCfg::fixed_bytes`]).
//!
//! **The default dictionary is cut to the share.** Alone, `krls` keeps up to
//! 100 atoms, whose triangles take about 80 KB; ten members under a cap of
//! 256 KB have about 26 KB each. Where the base's table gives no
//! `max_atoms`, a wrapper's builder sets the most atoms, up to 100, with
//! `full(m)` inside a member's share ([`atoms_in`]). The count is then one
//! of the settings every member holds and saves, so a cap that moves later
//! does not resize it. A count the table gives stands, and is refused by its
//! bytes where it does not fit.

use crate::krls::{DEFAULT_MAX_ATOMS, Krls, KrlsCfg};

/// The most a member holds, its dictionary full (the module docs).
pub(crate) fn full_bytes(cfg: &KrlsCfg) -> u64 {
    let fixed = cfg.fixed_bytes();
    fixed.saturating_add(fixed.div_ceil(8))
}

/// What a count set after the share was read adds to the template, whose
/// bytes the share leaves out: a number of 9 bytes at most.
const ATOMS_SETTING_BYTES: u64 = 9;

/// The most atoms, up to `most`, a member of `cfg` holds in `share` bytes;
/// `None` where not one fits, or for a window, which keeps no dictionary.
fn atoms_up_to(cfg: &KrlsCfg, most: usize, share: u64) -> Option<usize> {
    if cfg.windowed() {
        return None;
    }
    let mut at = cfg.clone();
    let mut fits = |m: usize| {
        at.max_atoms = Some(m);
        full_bytes(&at) <= share
    };
    // `full` grows with the atoms: the last count that fits.
    let (mut low, mut high) = (0, most.saturating_add(1));
    while high - low > 1 {
        let mid = low + (high - low) / 2;
        if fits(mid) {
            low = mid;
        } else {
            high = mid;
        }
    }
    (low > 0).then_some(low)
}

/// The dictionary a member keeps where the base's table gives none, from the
/// base built with any count: the most atoms up to the default that a share
/// of `share` bytes holds, or one, which the wrapper refuses by its bytes.
pub(crate) fn atoms_in(m: &Krls, share: u64) -> Option<usize> {
    let cfg = m.cfg();
    let share = share.saturating_sub(ATOMS_SETTING_BYTES);
    (!cfg.windowed()).then(|| atoms_up_to(cfg, DEFAULT_MAX_ATOMS, share).unwrap_or(1))
}

/// How to make a member fit `share` bytes by its settings: a smaller
/// dictionary, or, where what does not fit is the sketches that measure the
/// kernel's width, a width given; `None` where neither would.
pub(crate) fn lower_atoms(m: &Krls, share: u64) -> Option<String> {
    let cfg = m.cfg();
    let most = cfg.max_atoms_or_default();
    if let Some(fits) = atoms_up_to(cfg, most, share) {
        return Some(format!("lower max_atoms in base to at most {fits}"));
    }
    let given = KrlsCfg {
        scale_precision: None,
        ..cfg.clone()
    };
    let fits = atoms_up_to(&given, most, share)?;
    Some(if fits < most {
        format!("set gamma in base with max_atoms at most {fits}")
    } else {
        "set gamma in base".to_string()
    })
}

#[cfg(test)]
mod mutant_tests;
#[cfg(test)]
mod share_tests;
