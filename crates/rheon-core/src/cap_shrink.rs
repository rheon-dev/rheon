//! A cap set on a state that has grown: what the growing models share.
//!
//! A tree, a rule set or an ensemble of them gives up what it can to fit a
//! smaller cap: a leaf's observers, a rule's splitters, a rule, a subtree.
//! What it cannot give up is its structure, the nodes its predictions run
//! through. A cap below that would leave the state past its cap, which its
//! soundness check (and so a load) refuses; such a cap is refused instead,
//! the state and its cap left as they were. Each model applies the cap to a
//! copy and keeps the copy only if it is sound, so the rule is the model's
//! own check, and [`least_cap`] finds the smallest cap it takes by the same
//! test.

/// The smallest cap in `1..=hi` that `takes` accepts, `takes` holding from
/// some cap up (a larger cap leaves more room) and at `hi`; `hi` itself if
/// nothing below it is taken.
pub(crate) fn least_cap(hi: u64, takes: impl Fn(u64) -> bool) -> u64 {
    let (mut lo, mut hi) = (1u64, hi.max(1));
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if takes(mid) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    hi
}

/// The refusal of a cap below what the state's structure needs.
pub(crate) fn cap_refusal(kind: &str, cap: u64, least: u64) -> String {
    format!(
        "{kind}: max_state_bytes of {cap} is below the {least} bytes this state needs once it \
         has given up every part it can (its structure stays), so the state and its cap were \
         left as they were. Give max_state_bytes of at least {least}, or start from a fresh \
         state under the smaller cap."
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn least_cap_is_the_first_cap_taken() {
        for edge in [1u64, 2, 17, 1000, 262_144] {
            assert_eq!(least_cap(262_144, |c| c >= edge), edge);
        }
        assert_eq!(least_cap(500, |_| false), 500);
    }
}

#[cfg(test)]
#[path = "cap_shrink_tests.rs"]
mod refusal_tests;
