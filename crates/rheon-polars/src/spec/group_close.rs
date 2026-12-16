//! `group_close`: the rules under which a spec closes a group, one word or
//! a list of them, with `group_idle`, the span the `"idle"` rule reads, and
//! `group_close_on`, the column the `"flag"` rule reads.
//! Split from `spec.rs` to keep it under the repository's file-size cap.
//!
//! A word alone is written as the word, so a spec that names one rule writes
//! the bytes it always did; a list is written in [`WORDS`]' order whatever
//! order it was given in, so two spellings of one set of rules are one spec.

use std::fmt;

use serde::{Deserialize, Serialize};

use super::{Spec, spec_words_refusal};

/// The words `group_close` takes, in the order a list of them is written.
pub const WORDS: [&str; 4] = ["monotone", "session", "idle", "flag"];

/// `group_close`: one rule, or a list of rules a spec closes its groups by.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupClose(Vec<String>);

impl GroupClose {
    /// The rules, as given (in [`WORDS`]' order once the spec is filled).
    pub fn words(&self) -> &[String] {
        &self.0
    }

    /// Whether `word` is one of the rules.
    pub fn has(&self, word: &str) -> bool {
        self.0.iter().any(|w| w == word)
    }

    /// The rules in [`WORDS`]' order, any other word after them as given:
    /// the form a filled spec keeps, so a list's order moves no byte.
    pub(super) fn normalize(&mut self) {
        let rank = |w: &String| WORDS.iter().position(|k| k == w).unwrap_or(WORDS.len());
        self.0.sort_by_key(rank);
    }
}

impl From<&str> for GroupClose {
    fn from(word: &str) -> Self {
        GroupClose(vec![word.to_owned()])
    }
}

impl From<Vec<String>> for GroupClose {
    fn from(words: Vec<String>) -> Self {
        GroupClose(words)
    }
}

impl Serialize for GroupClose {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self.0.as_slice() {
            [one] => s.serialize_str(one),
            many => many.serialize(s),
        }
    }
}

impl<'de> Deserialize<'de> for GroupClose {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;

        impl<'de> serde::de::Visitor<'de> for V {
            type Value = GroupClose;

            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a word or a list of words")
            }

            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<GroupClose, E> {
                Ok(GroupClose::from(v))
            }

            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                seq: A,
            ) -> Result<GroupClose, A::Error> {
                Vec::<String>::deserialize(serde::de::value::SeqAccessDeserializer::new(seq))
                    .map(GroupClose)
            }
        }

        d.deserialize_any(V)
    }
}

impl Spec {
    /// Does this spec close a group when its `session` value changes
    /// (docs/ENHANCEMENTS.md E54)?
    pub fn closes_on_session(&self) -> bool {
        self.group_close.as_ref().is_some_and(|g| g.has("session"))
    }

    /// Does this spec close a group once a larger key has been seen?
    pub fn closes_monotone(&self) -> bool {
        self.group_close.as_ref().is_some_and(|g| g.has("monotone"))
    }

    /// Does this spec close a group its clock has left `group_idle` behind
    /// (PLAN 707)?
    pub fn closes_idle(&self) -> bool {
        self.group_close.as_ref().is_some_and(|g| g.has("idle"))
    }

    /// Does this spec close a group at a row its `group_close_on` column
    /// flags (PLAN 709)?
    pub fn closes_flag(&self) -> bool {
        self.group_close.as_ref().is_some_and(|g| g.has("flag"))
    }

    /// Whether a rule of this spec closes a group at a row of the stream
    /// and frees it there, the group's later rows meeting a fresh stream:
    /// `"idle"` and `"flag"`. The bank reads such a spec's rows in input
    /// order across its groups before any of them learns (`bank/closes.rs`).
    pub fn closes_at_rows(&self) -> bool {
        self.closes_idle() || self.closes_flag()
    }

    /// `group_close`'s own rules, and those of `group_idle` and
    /// `group_close_on`: every problem at once.
    pub(super) fn check_group_close(&self, no: &mut rheon_core::Refusals) {
        let name = &self.name;
        if self.group_close_on.is_some() && !self.closes_flag() {
            no.refuse(format!(
                "spec {name:?}: group_close_on is the column whose true rows close their group \
                 under group_close=[\"flag\"], but group_close does not name \"flag\". Add \
                 \"flag\" to group_close, or leave group_close_on out."
            ));
        }
        if self.closes_flag() && self.group_close_on.is_none() {
            no.refuse(format!(
                "spec {name:?}: group_close=[\"flag\"] closes a group at a row its \
                 group_close_on column holds true at, but group_close_on is not set. Set \
                 group_close_on to a Boolean column, or leave \"flag\" out."
            ));
        }
        if self.group_idle.is_some() && !self.closes_idle() {
            no.refuse(format!(
                "spec {name:?}: group_idle is the span after which group_close=[\"idle\"] closes \
                 a group, but group_close does not name \"idle\". Add \"idle\" to group_close, \
                 or leave group_idle out."
            ));
        }
        let Some(gc) = &self.group_close else {
            return;
        };
        let words = gc.words();
        if words.is_empty() {
            no.refuse(format!(
                "spec {name:?}: group_close is an empty list, which names no rule to close a \
                 group by. Name one or more of \"monotone\", \"session\", \"idle\" and \
                 \"flag\", or leave group_close out."
            ));
        }
        for w in words.iter().filter(|w| !WORDS.contains(&w.as_str())) {
            no.refuse(spec_words_refusal(name, "group_close", &WORDS, w));
        }
        for (i, w) in words.iter().enumerate() {
            if words[..i].contains(w) {
                no.refuse(format!(
                    "spec {name:?}: group_close names {w:?} twice. Name each rule once."
                ));
            }
        }
        if gc.has("monotone") && words.len() > 1 {
            no.refuse(format!(
                "spec {name:?}: group_close=\"monotone\" closes every group but the one with the \
                 largest key as that key arrives, so it is given alone, but group_close also \
                 names {}. Give \"monotone\" alone, or leave it out.",
                words
                    .iter()
                    .filter(|w| *w != "monotone")
                    .map(|w| format!("{w:?}"))
                    .collect::<Vec<_>>()
                    .join(" and ")
            ));
        }
        if self.closes_idle() {
            self.check_idle(no);
        }
    }

    /// The `"idle"` rule's own: its span, a clock column to read it on, and
    /// the clock settings that let a row behind the spec's newest clock in.
    fn check_idle(&self, no: &mut rheon_core::Refusals) {
        let name = &self.name;
        match &self.group_idle {
            None => no.refuse(format!(
                "spec {name:?}: group_close=[\"idle\"] closes a group once the spec's clock is \
                 more than group_idle past the group's last row, but group_idle is not set. Set \
                 group_idle to that span, in clock units or as a duration such as \"30m\"."
            )),
            Some(span) => {
                let v = span.value();
                if !(v > 0.0 && v.is_finite()) {
                    no.refuse(format!(
                        "spec {name:?}: group_idle must be a positive, finite span, but it is \
                         {span}. Set it to the span after which a group with no row is closed."
                    ));
                }
            }
        }
        if self.clock.is_none() {
            no.refuse(format!(
                "spec {name:?}: group_close=[\"idle\"] reads the spec's clock across its groups, \
                 but clock is not set, so each group counts only its own rows. Set clock and \
                 gap_cap, or leave \"idle\" out."
            ));
        }
        if self.restart_after_step_back.is_some() {
            no.refuse(format!(
                "spec {name:?}: group_close=[\"idle\"] and restart_after_step_back cannot both \
                 be set: \"idle\" needs the spec's rows in clock order across its groups, and \
                 refuses a row behind the newest clock it has read, so no step back is left to \
                 reset the model at. Leave out restart_after_step_back, or \"idle\"."
            ));
        }
        if self.on_step_back.as_deref() == Some("skip") {
            no.refuse(format!(
                "spec {name:?}: group_close=[\"idle\"] and on_step_back=\"skip\" cannot both be \
                 set: \"idle\" needs the spec's rows in clock order across its groups, and \
                 refuses a row behind the newest clock it has read rather than skip it. Leave \
                 out on_step_back, or \"idle\"."
            ));
        }
    }
}
