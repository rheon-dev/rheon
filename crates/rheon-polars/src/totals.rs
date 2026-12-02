//! The groups' total of a stream operator's run (review 584, P4b-7, P6-10
//! and P2-9; the bounded-state policy's rule 2): `max_total_bytes`, what one
//! run may hold in all over its groups. A group's own state is fixed by the
//! call, or held to its own cap, but the count of groups is the data's -- a
//! key of order ids makes a group a row, and a key of days a group a day --
//! so the total is the one cap that bounds the run's memory.
//!
//! A new group is admitted against it before the group is made. Set, a
//! group past it is refused, named; left out it is 1 GiB, said in a notice
//! at half of it and at it and never refused, since rheon 2.0.0 held these
//! groups with no bound and a minor release refuses no call the last one
//! ran. A setting of the run: a state does not carry it, and a state loaded
//! past the caller's is refused at the load.

use crate::spec::num_label;

/// The groups' total and the notices it has said.
#[derive(Debug, Clone)]
pub(crate) struct Totals {
    /// Who a message names: `rp.stream.merge`, say.
    who: &'static str,
    /// `max_total_bytes` as the caller set it; `None` for the default,
    /// which only notices.
    pub cap: Option<f64>,
    /// The bytes the groups hold.
    pub bytes: u64,
    notices: Vec<String>,
    half_said: bool,
    default_said: bool,
}

impl Totals {
    /// No groups yet, at the default cap.
    pub fn new(who: &'static str) -> Self {
        Self {
            who,
            cap: None,
            bytes: 0,
            notices: Vec::new(),
            half_said: false,
            default_said: false,
        }
    }

    /// The cap the caller gives, checked: above 0, `inf` for no bound,
    /// `None` for the default. The groups a loaded state holds, `bytes` in
    /// all over `groups`, are held to it at once.
    pub fn set(&mut self, cap: Option<f64>, bytes: u64, groups: usize) -> Result<(), String> {
        let who = self.who;
        if let Some(c) = cap
            && (c.is_nan() || c <= 0.0)
        {
            return Err(format!(
                "{who}: max_total_bytes must be a number of bytes above 0, or inf for no bound, \
                 but it is {c}. Give the bytes the groups may hold in all, or leave it out for 1 \
                 GiB."
            ));
        }
        self.cap = cap;
        self.bytes = bytes;
        if let Some(c) = cap.filter(|c| c.is_finite())
            && bytes as f64 > c
        {
            return Err(format!(
                "{who}: the state's {groups} groups hold {bytes} bytes, past max_total_bytes of \
                 {}. Load it with max_total_bytes of at least {bytes}: it is a setting of the \
                 run, not of the state.",
                num_label(c)
            ));
        }
        Ok(())
    }

    /// The cap in force: the caller's, or the default's.
    fn cap_or_default(&self) -> f64 {
        self.cap.unwrap_or(rheon_core::DEFAULT_TOTAL_BYTES as f64)
    }

    /// Whether `bytes` more would take the groups past a cap the caller set.
    pub fn refuses(&self, bytes: u64) -> bool {
        let cap = self.cap_or_default();
        self.cap.is_some() && cap.is_finite() && self.bytes.saturating_add(bytes) as f64 > cap
    }

    /// New groups of `bytes` in all admitted: refused past a cap the caller
    /// set, with `what` saying which groups and where, and nothing taken;
    /// said past half of the cap, and past the default where none is set.
    pub fn admit(&mut self, bytes: u64, what: impl FnOnce() -> String) -> Result<(), String> {
        let who = self.who;
        let total = self.bytes.saturating_add(bytes);
        let cap = self.cap_or_default();
        if self.refuses(bytes) {
            return Err(format!(
                "{who}: {}, and the groups would hold {total} bytes, past max_total_bytes of {}. \
                 Raise max_total_bytes (inf for no bound), close the groups that end \
                 (group_close=\"monotone\" for a key that only grows, such as a day), or run \
                 each group's rows on its own.",
                what(),
                num_label(cap)
            ));
        }
        self.grow(bytes);
        Ok(())
    }

    /// Groups of `bytes` in all taken that the caller has already held to
    /// the cap ([`Self::refuses`]): said past half of the cap, and past the
    /// default where none is set.
    pub fn grow(&mut self, bytes: u64) {
        let who = self.who;
        let total = self.bytes.saturating_add(bytes);
        let cap = self.cap_or_default();
        let words = match self.cap {
            Some(_) => format!("max_total_bytes ({})", num_label(cap)),
            None => format!(
                "the default max_total_bytes ({}), which a call gets when it sets none; a \
                 future major release refuses past it",
                num_label(cap)
            ),
        };
        if cap.is_finite() && !self.half_said && 2.0 * total as f64 > cap {
            self.half_said = true;
            self.notices.push(format!(
                "{who}: the groups hold {total} bytes, past half of {words}. Raise \
                 max_total_bytes, close the groups that end, or run each group's rows on its \
                 own, to stay clear of it."
            ));
        }
        if self.cap.is_none() && !self.default_said && total as f64 > cap {
            self.default_said = true;
            self.notices.push(format!(
                "{who}: the groups hold {total} bytes, past {words}. Set max_total_bytes (inf \
                 for no bound) to choose."
            ));
        }
        self.bytes = total;
    }

    /// A closed group's `bytes` given back.
    pub fn release(&mut self, bytes: u64) {
        self.bytes = self.bytes.saturating_sub(bytes);
    }

    /// The notices said since the last call, taken.
    pub fn take_notices(&mut self) -> Vec<String> {
        std::mem::take(&mut self.notices)
    }
}

/// The bytes a hash map's entry of a text key takes beside its value: the
/// `String` and its text, and the table's control byte and slack, about
/// what `hashbrown` keeps a slot.
pub(crate) fn key_entry_bytes(key_len: usize) -> u64 {
    (std::mem::size_of::<String>() + key_len + 16) as u64
}
