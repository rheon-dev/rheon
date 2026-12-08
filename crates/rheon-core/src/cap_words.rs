//! One writer for the cap's words: the phrases a refusal uses to name a
//! group's `max_state_bytes` and the floor it asks a reader to raise it to.
//!
//! A spec that gives one `max_state_bytes` for a group whose state several
//! parts share hands each part a share of it, so a part's refusal names a
//! cap the reader never wrote. Each kind calls a function here for the
//! number it names, with the number itself: [`cap_of`] for the cap it was
//! refused under, [`raise_at_least`] and its two siblings for the floor it
//! asks for. Outside a share the phrase is the plain one. Under a
//! [`share_scope`] the spec layer opens while it validates or builds, the
//! writer is handed the share, the shares and the settings parts, so it
//! words the cap as the part's share and scales the floor to the group's
//! total in one place, from numbers and not from the text a kind wrote.
//!
//! A phrase written under a share carries [`MARK`] before its first word;
//! the spec layer reads the marks to tell which lines it must add the
//! share's account to, and removes them ([`strip_marks`]).

use std::cell::RefCell;

use crate::STATE_BYTES_CEILING;

/// Before the first word of a phrase written under a share. A private-use
/// character no refusal otherwise holds.
pub const MARK: char = '\u{E000}';

/// How the share divides the group's cap: a part whose own cap is `part`
/// takes `part` of it; a floor of `n` bytes for one share is `n * shares +
/// settings` for the group.
#[derive(Clone, Copy)]
struct Share {
    part: u64,
    shares: u64,
    settings: u64,
}

thread_local! {
    static SHARE: RefCell<Option<Share>> = const { RefCell::new(None) };
}

/// Restores the share that was open before it, when dropped.
pub struct ShareScope {
    before: Option<Share>,
}

impl Drop for ShareScope {
    fn drop(&mut self) {
        SHARE.with(|s| *s.borrow_mut() = self.before);
    }
}

/// Open a share on this thread: each part holds `part` bytes of the cap,
/// of `shares` parts beside `settings` bytes the settings take.
#[must_use = "the share is open only while the scope is held"]
pub fn share_scope(part: u64, shares: u64, settings: u64) -> ShareScope {
    let now = Share {
        part,
        shares: shares.max(1),
        settings,
    };
    let before = SHARE.with(|s| s.borrow_mut().replace(now));
    ShareScope { before }
}

fn share() -> Option<Share> {
    SHARE.with(|s| *s.borrow())
}

/// `text` without the marks [`share_scope`]'s phrases carry, and whether it
/// held any.
pub fn strip_marks(text: &str) -> (String, bool) {
    if text.contains(MARK) {
        (text.replace(MARK, ""), true)
    } else {
        (text.to_string(), false)
    }
}

fn cap_phrase(cap: u64, plain: impl FnOnce(u64) -> String) -> String {
    match share() {
        Some(s) if s.part == cap => format!("{MARK}its share of {cap} bytes"),
        _ => plain(cap),
    }
}

/// `max_state_bytes of {cap}`.
pub fn cap_of(cap: u64) -> String {
    cap_phrase(cap, |c| format!("max_state_bytes of {c}"))
}

/// `max_state_bytes ({cap})`.
pub fn cap_paren(cap: u64) -> String {
    cap_phrase(cap, |c| format!("max_state_bytes ({c})"))
}

/// `max_state_bytes {cap}`.
pub fn cap_bare(cap: u64) -> String {
    cap_phrase(cap, |c| format!("max_state_bytes {c}"))
}

/// How a floor is led into.
#[derive(Clone, Copy)]
enum Lead {
    /// `Raise max_state_bytes to at least N`
    Sentence,
    /// `raise max_state_bytes to at least N`
    Clause,
    /// `Raise max_state_bytes to N or more`
    OrMore,
}

fn raise(lead: Lead, need: u64) -> String {
    let plain = |n: u64| match lead {
        Lead::Sentence => format!("Raise max_state_bytes to at least {n}"),
        Lead::Clause => format!("raise max_state_bytes to at least {n}"),
        Lead::OrMore => format!("Raise max_state_bytes to {n} or more"),
    };
    let Some(s) = share() else {
        return plain(need);
    };
    let total = need.saturating_mul(s.shares).saturating_add(s.settings);
    if total <= STATE_BYTES_CEILING {
        return format!("{MARK}{}", plain(total));
    }
    // A raise above the ceiling is no remedy: the part is to shrink.
    match lead {
        Lead::Clause => format!(
            "{MARK}reduce this part's size (raising max_state_bytes would need at least \
             {total} bytes, above the {STATE_BYTES_CEILING} (64 MiB) limit)"
        ),
        Lead::Sentence | Lead::OrMore => format!(
            "{MARK}This layout needs at least {total} bytes of max_state_bytes in all (above \
             the {STATE_BYTES_CEILING} (64 MiB) limit); reduce this part's size"
        ),
    }
}

/// `Raise max_state_bytes to at least {need}`, the group's total under a share.
pub fn raise_at_least(need: u64) -> String {
    raise(Lead::Sentence, need)
}

/// `raise max_state_bytes to at least {need}`, mid-sentence.
pub fn raise_at_least_clause(need: u64) -> String {
    raise(Lead::Clause, need)
}

/// `Raise max_state_bytes to {need} or more`.
pub fn raise_or_more(need: u64) -> String {
    raise(Lead::OrMore, need)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn outside_a_share_the_phrases_are_plain() {
        assert_eq!(cap_of(13), "max_state_bytes of 13");
        assert_eq!(cap_paren(13), "max_state_bytes (13)");
        assert_eq!(cap_bare(13), "max_state_bytes 13");
        assert_eq!(raise_at_least(9), "Raise max_state_bytes to at least 9");
        assert_eq!(
            raise_at_least_clause(9),
            "raise max_state_bytes to at least 9"
        );
        assert_eq!(raise_or_more(9), "Raise max_state_bytes to 9 or more");
    }

    #[test]
    fn under_a_share_a_cap_is_a_share_and_a_floor_the_total() {
        let g = share_scope(13, 2, 100);
        assert_eq!(cap_of(13), format!("{MARK}its share of 13 bytes"));
        // A cap that is not the share's is another cap: left as written.
        assert_eq!(cap_of(131_072), "max_state_bytes of 131072");
        assert_eq!(cap_bare(1300), "max_state_bytes 1300");
        assert_eq!(
            raise_at_least(40),
            format!("{MARK}Raise max_state_bytes to at least 180")
        );
        assert_eq!(
            raise_or_more(40),
            format!("{MARK}Raise max_state_bytes to 180 or more")
        );
        let big = STATE_BYTES_CEILING;
        assert!(raise_at_least_clause(big).starts_with(&format!("{MARK}reduce this part's size")));
        assert!(raise_at_least(big).starts_with(&format!("{MARK}This layout needs at least")));
        drop(g);
        assert_eq!(cap_of(13), "max_state_bytes of 13");
    }

    #[test]
    fn scopes_nest_and_restore() {
        let a = share_scope(5, 1, 0);
        {
            let _b = share_scope(7, 1, 0);
            assert!(cap_of(7).contains("share"));
            assert_eq!(cap_of(5), "max_state_bytes of 5");
        }
        assert!(cap_of(5).contains("share"));
        drop(a);
        assert_eq!(strip_marks("a\u{E000}b"), ("ab".to_string(), true));
    }
}
