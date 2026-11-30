//! A spec, read from the JSON a Python spec builder's dict is written as.

use std::borrow::Cow;

use crate::error::{Error, ErrorKind};

/// One model's spec: its name, model, targets, features, clock, groups and
/// the rest, as the Python builders in `rheon.spec` make it.
///
/// Read one from JSON ([`Self::from_json`], [`Self::list_from_json`]); a
/// bank loaded from a state file carries its own ([`crate::Bank::specs`]).
#[derive(Debug, Clone, PartialEq)]
pub struct Spec(pub(crate) rheon_polars::Spec);

impl Spec {
    /// One spec from the JSON of one spec dict, as Python's
    /// `json.dumps(spec)` writes a builder's dict.
    ///
    /// A parameter at infinity, such as `half_life=float("inf")`, may be
    /// written either way: as the string `"inf"`, or as the bare `Infinity`
    /// Python's `json` module writes by default and JSON itself has no word
    /// for. `NaN` is refused, as the builders refuse it: no parameter means
    /// anything by it.
    ///
    /// The spec is checked here as a bank would check it, so a parameter
    /// the bank would refuse is refused now, naming the spec and the
    /// parameter.
    ///
    /// # Errors
    ///
    /// [`ErrorKind::Spec`]: the text is not a spec's JSON (the message names
    /// the field), or a parameter is out of range.
    pub fn from_json(json: &str) -> Result<Self, Error> {
        let spec: rheon_polars::Spec = parse(json)?;
        checked(spec)
    }

    /// Every spec of a JSON list of spec dicts, as `json.dumps(specs)`
    /// writes one, or of one spec dict alone.
    ///
    /// # Errors
    ///
    /// As [`Self::from_json`]'s, for the first spec refused.
    pub fn list_from_json(json: &str) -> Result<Vec<Self>, Error> {
        let text = finite_words(json);
        let one_or_many = text.trim_start().starts_with('[');
        if one_or_many {
            let specs: Vec<rheon_polars::Spec> = parse(&text)?;
            specs.into_iter().map(checked).collect()
        } else {
            Self::from_json(&text).map(|s| vec![s])
        }
    }

    /// The spec's name, which names its output.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.0.name
    }

    /// The spec as JSON: the text [`Self::from_json`] reads back to an
    /// equal spec. A spec a bank returns ([`crate::Bank::specs`]) has every
    /// field the bank fills in written out.
    #[must_use]
    pub fn to_json(&self) -> String {
        serde_json::to_string(&self.0).expect("a spec always serializes")
    }

    /// The names of the fields this spec's output holds, in order: what each
    /// [`crate::Output`] of it has, whatever the batch.
    #[must_use]
    pub fn output_fields(&self) -> Vec<String> {
        let mut filled = self.0.clone();
        // A spec read here is checked, so filling it cannot fail; a spec
        // that came from a state file was filled when it was saved.
        let _ = filled.check();
        rheon_polars::output_fields(&filled)
    }
}

/// The spec, refused now if a bank would refuse it. The bank fills and
/// checks its own copy again; what it keeps is the spec as given, so a
/// state saved from Rust holds the spec a Python bank of the same JSON
/// holds.
fn checked(spec: rheon_polars::Spec) -> Result<Spec, Error> {
    spec.clone()
        .check()
        .map_err(|e| Error::new(ErrorKind::Spec, e))?;
    Ok(Spec(spec))
}

/// `json` as `T`, the error naming the field: `invalid spec: <path>:
/// <message>`.
fn parse<T: serde::de::DeserializeOwned>(json: &str) -> Result<T, Error> {
    let text = finite_words(json);
    let mut de = serde_json::Deserializer::from_str(&text);
    serde_path_to_error::deserialize(&mut de).map_err(|e| {
        let path = e.path().to_string();
        let inner = e.into_inner().to_string();
        let message = match path.as_str() {
            "" | "." => format!("invalid spec: {inner}"),
            p => format!("invalid spec: {p}: {inner}"),
        };
        Error::new(ErrorKind::Spec, message)
    })
}

/// `json` with each bare `Infinity` and `-Infinity` outside a string written
/// as the strings `"inf"` and `"-inf"`, which a spec reads as infinity.
/// Python's `json.dumps` writes a float infinity as the bare word, which is
/// not JSON; anywhere else the text is left as it is, so a column named
/// `"Infinity"` stays that name. Borrowed when there is nothing to rewrite.
pub(crate) fn finite_words(json: &str) -> Cow<'_, str> {
    if !json.contains("Infinity") {
        return Cow::Borrowed(json);
    }
    let bytes = json.as_bytes();
    let mut out = String::with_capacity(json.len() + 8);
    let mut in_string = false;
    let mut escaped = false;
    let mut start = 0;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_string = true;
            i += 1;
            continue;
        }
        let rest = &json[i..];
        let word = if rest.starts_with("-Infinity") {
            Some(("-Infinity", "\"-inf\""))
        } else if rest.starts_with("Infinity") {
            Some(("Infinity", "\"inf\""))
        } else {
            None
        };
        if let Some((word, with)) = word {
            out.push_str(&json[start..i]);
            out.push_str(with);
            i += word.len();
            start = i;
            continue;
        }
        i += 1;
    }
    out.push_str(&json[start..]);
    Cow::Owned(out)
}

#[cfg(test)]
mod tests {
    use super::finite_words;

    #[test]
    fn a_bare_infinity_outside_a_string_becomes_the_word_a_spec_reads() {
        assert_eq!(
            finite_words(r#"{"half_life": Infinity, "x": -Infinity}"#),
            r#"{"half_life": "inf", "x": "-inf"}"#
        );
        assert_eq!(
            finite_words(r#"[1.0,Infinity]"#),
            r#"[1.0,"inf"]"#,
            "after a comma with no space"
        );
    }

    #[test]
    fn infinity_inside_a_string_is_left_as_it_is() {
        let names = r#"{"features": ["Infinity", "a\"Infinity", "-Infinity"], "h": 1.0}"#;
        assert_eq!(finite_words(names), names);
        assert!(matches!(finite_words(names), std::borrow::Cow::Owned(_)));
        let none = r#"{"half_life": 10.0}"#;
        assert!(matches!(finite_words(none), std::borrow::Cow::Borrowed(_)));
    }
}
