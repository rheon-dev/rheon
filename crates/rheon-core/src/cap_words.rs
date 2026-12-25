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

use std::cell::Cell;

use crate::clock_span::total_too;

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
    static SHARE: Cell<Option<Share>> = const { Cell::new(None) };
}

/// Restores the share that was open before it, when dropped.
pub struct ShareScope {
    before: Option<Share>,
}

impl Drop for ShareScope {
    fn drop(&mut self) {
        SHARE.set(self.before);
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
    let before = SHARE.replace(Some(now));
    ShareScope { before }
}

fn share() -> Option<Share> {
    SHARE.get()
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
    // A raise is always a remedy: a group's cap is bounded only by the
    // run's max_total_bytes, which the caller may raise too (named where
    // the floor is past the default total).
    let plain = |n: u64| {
        let too = total_too(n);
        match lead {
            Lead::Sentence => format!("Raise max_state_bytes to at least {n}{too}"),
            Lead::Clause => format!("raise max_state_bytes to at least {n}{too}"),
            Lead::OrMore => format!("Raise max_state_bytes to {n} or more{too}"),
        }
    };
    let Some(s) = share() else {
        return plain(need);
    };
    let total = need.saturating_mul(s.shares).saturating_add(s.settings);
    format!("{MARK}{}", plain(total))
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

static HOST_MEMORY_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Record the host's physical memory size in bytes (`0` = unknown / rely on
/// the allocator alone). Single fallible reservations larger than this bound
/// are refused before calling `try_reserve_exact`, preventing overcommitting
/// allocators (such as jemalloc on macOS) from reserving terabytes of virtual
/// space and triggering an OS OOM-kill when writing into the buffer.
pub fn set_host_memory_bytes(bytes: u64) {
    HOST_MEMORY_BYTES.store(bytes, std::sync::atomic::Ordering::Relaxed);
}

fn host_memory_bytes() -> u64 {
    let given = HOST_MEMORY_BYTES.load(std::sync::atomic::Ordering::Relaxed);
    if given > 0 {
        return given;
    }
    #[cfg(target_os = "linux")]
    {
        static LINUX_MEM: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        *LINUX_MEM.get_or_init(|| {
            std::fs::read_to_string("/proc/meminfo")
                .ok()
                .and_then(|text| {
                    text.lines().find_map(|line| {
                        let rest = line.strip_prefix("MemTotal:")?;
                        let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
                        kb.checked_mul(1024)
                    })
                })
                .unwrap_or(0)
        })
    }
    #[cfg(target_os = "macos")]
    {
        static MACOS_MEM: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
        *MACOS_MEM.get_or_init(|| {
            std::process::Command::new("/usr/sbin/sysctl")
                .args(["-n", "hw.memsize"])
                .output()
                .ok()
                .filter(|o| o.status.success())
                .and_then(|o| String::from_utf8(o.stdout).ok())
                .and_then(|s| s.trim().parse::<u64>().ok())
                .unwrap_or(0)
        })
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        0
    }
}

/// Only query the host physical memory ceiling when a single reservation
/// exceeds 1 GiB, keeping every ordinary allocation free of extra checks.
const HOST_MEM_CHECK_THRESHOLD: u128 = 1 << 30;

fn check_alloc_bound(who: &str, bytes: u128, cap: usize) -> Result<(), String> {
    if bytes > HOST_MEM_CHECK_THRESHOLD {
        let limit = host_memory_bytes();
        if limit > 0 && bytes > limit as u128 {
            return Err(alloc_refusal(who, bytes, cap));
        }
    }
    Ok(())
}

fn alloc_refusal(who: &str, bytes: u128, cap: usize) -> String {
    format!(
        "{who}: cannot allocate {bytes} bytes ({cap} elements): the machine cannot supply that \
         much memory. Lower the counts or dimensions so the state fits in available memory."
    )
}

/// Fallibly allocate a zero-filled `Vec<T>` of length `len`, converting any
/// capacity overflow or out-of-memory error into a refusal naming the bytes.
pub(crate) fn try_vec_zeroed<T: Copy>(who: &str, len: usize, zero: T) -> Result<Vec<T>, String> {
    let mut v = try_vec_with_capacity(who, len)?;
    v.resize(len, zero);
    Ok(v)
}

/// Fallibly reserve exact capacity `cap` in a fresh `Vec<T>`, turning any
/// capacity overflow or out-of-memory failure into a clean refusal instead of
/// aborting the process.
pub(crate) fn try_vec_with_capacity<T>(who: &str, cap: usize) -> Result<Vec<T>, String> {
    let bytes = (cap as u128).saturating_mul(std::mem::size_of::<T>() as u128);
    check_alloc_bound(who, bytes, cap)?;
    let mut v = Vec::new();
    v.try_reserve_exact(cap)
        .map_err(|_| alloc_refusal(who, bytes, cap))?;
    Ok(v)
}

/// Fallibly reserve exact capacity `cap` in a fresh `VecDeque<T>`, turning any
/// capacity overflow or out-of-memory failure into a clean refusal.
pub(crate) fn try_deque_with_capacity<T>(
    who: &str,
    cap: usize,
) -> Result<std::collections::VecDeque<T>, String> {
    let bytes = (cap as u128).saturating_mul(std::mem::size_of::<T>() as u128);
    check_alloc_bound(who, bytes, cap)?;
    let mut d = std::collections::VecDeque::new();
    d.try_reserve_exact(cap)
        .map_err(|_| alloc_refusal(who, bytes, cap))?;
    Ok(d)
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
        // Past the 64 MiB a group was once held to, the raise is still
        // named; past the default total, the total is named with it.
        let big = 64 << 20;
        assert_eq!(
            raise_at_least_clause(big),
            format!("{MARK}raise max_state_bytes to at least 134217828")
        );
        let huge = crate::DEFAULT_TOTAL_BYTES;
        let words = raise_at_least(huge);
        assert!(
            words.starts_with(&format!(
                "{MARK}Raise max_state_bytes to at least 2147483748"
            )),
            "{words}"
        );
        assert!(
            words.contains("with max_total_bytes at least 2147483748"),
            "{words}"
        );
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

#[cfg(test)]
#[path = "cap_words_alloc_tests.rs"]
mod alloc_tests;
