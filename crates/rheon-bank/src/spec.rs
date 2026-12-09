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
/// <message>`, with a parameter's new name where it was given under an old
/// one. Text after the value, such as a second spec on a line of its own, is
/// refused rather than dropped.
fn parse<T: serde::de::DeserializeOwned>(json: &str) -> Result<T, Error> {
    parse_named(json, "spec", ErrorKind::Spec)
}

/// [`parse`] for the JSON of `what`, refused as `kind`: `invalid <what>:
/// <path>: <message>`.
pub(crate) fn parse_named<T: serde::de::DeserializeOwned>(
    json: &str,
    what: &str,
    kind: ErrorKind,
) -> Result<T, Error> {
    let text = finite_words(json);
    let mut de = serde_json::Deserializer::from_str(&text);
    let value = serde_path_to_error::deserialize(&mut de).map_err(|e| {
        let path = e.path().to_string();
        let inner = rheon_polars::name_renamed(&e.into_inner().to_string());
        let message = match path.as_str() {
            "" | "." => format!("invalid {what}: {inner}"),
            p => format!("invalid {what}: {p}: {inner}"),
        };
        Error::new(kind, message)
    })?;
    de.end()
        .map_err(|e| Error::new(kind, format!("invalid {what}: {e}")))?;
    Ok(value)
}

/// `json` with each bare `Infinity` and `-Infinity` outside a string written
/// as the strings `"inf"` and `"-inf"`, which a spec reads as infinity.
/// Python's `json.dumps` writes a float infinity as the bare word, which is
/// not JSON; anywhere else the text is left as it is, so a column named
/// `"Infinity"` stays that name. Only a whole word is rewritten: one
/// between the bytes that can bound a JSON value (`[`, `,`, `:` or
/// whitespace before it, `]`, `}`, `,` or whitespace after it), so a word
/// run into another, such as `xInfinity`, is left for the reader to refuse.
/// Borrowed when there is nothing to rewrite.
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
        // Bytes, not `&str`: `i` may sit inside a character of more than
        // one byte, which a `&str` cannot be sliced at.
        let rest = &bytes[i..];
        let word = if rest.starts_with(b"-Infinity") {
            Some(("-Infinity", "\"-inf\""))
        } else if rest.starts_with(b"Infinity") {
            Some(("Infinity", "\"inf\""))
        } else {
            None
        };
        let before = |b: u8| matches!(b, b'[' | b',' | b':') || b.is_ascii_whitespace();
        let after = |b: u8| matches!(b, b']' | b'}' | b',') || b.is_ascii_whitespace();
        let whole = |word: &str| {
            i.checked_sub(1).is_none_or(|p| before(bytes[p]))
                && bytes.get(i + word.len()).is_none_or(|&b| after(b))
        };
        if let Some((word, with)) = word.filter(|(w, _)| whole(w)) {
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
    use super::{Spec, finite_words};
    use crate::ErrorKind;

    const ONE: &str = r#"{"name": "m", "model": {"type": "ewridge"}, "targets": ["y"],
        "features": ["x"], "half_life": Infinity}"#;

    /// A character of more than one byte outside a string -- a byte-order
    /// mark, a dash -- where the text also holds `Infinity`: the rewrite
    /// steps over it, where it sliced the text inside it and panicked.
    #[test]
    fn a_wide_character_outside_a_string_does_not_stop_the_rewrite() {
        assert_eq!(
            finite_words("\u{feff}{\"h\": Infinity, \"n\": \"\u{e9}\"} \u{2014}"),
            "\u{feff}{\"h\": \"inf\", \"n\": \"\u{e9}\"} \u{2014}"
        );
        let e = Spec::from_json(&format!("\u{2014}{ONE}")).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::Spec, "{e}");
    }

    /// Only a whole word is rewritten: one that runs into another token is
    /// left for the reader to refuse, not read as infinity.
    #[test]
    fn infinity_is_rewritten_only_as_a_whole_word() {
        for text in [
            "[xInfinity]",
            "[Infinityx]",
            "[1Infinity]",
            "[Infinity1]",
            "[-Infinity_]",
            "[NegInfinity]",
            "[--Infinity]",
        ] {
            assert_eq!(finite_words(text), text);
        }
        assert_eq!(
            finite_words("[Infinity,-Infinity\n,\tInfinity]"),
            "[\"inf\",\"-inf\"\n,\t\"inf\"]"
        );
        assert_eq!(finite_words("{\"a\":Infinity}"), "{\"a\":\"inf\"}");
        assert!(Spec::from_json(&ONE.replace("Infinity", "Infinityx")).is_err());
        assert!(Spec::from_json(ONE).is_ok());
    }

    /// Text after the spec, or after the first of two specs given one per
    /// line, is refused, where it was dropped without a word.
    #[test]
    fn text_after_the_spec_is_refused() {
        let two = format!("{ONE}\n{}", ONE.replace("\"m\"", "\"n\""));
        for text in [two.as_str(), &format!("{ONE} x"), &format!("[{ONE}] []")] {
            let e = Spec::list_from_json(text).unwrap_err();
            assert_eq!(e.kind(), ErrorKind::Spec, "{e}");
            assert!(e.message().contains("trailing characters"), "{e}");
        }
        assert!(Spec::from_json(&format!("{ONE} x")).is_err());
        assert_eq!(
            Spec::list_from_json(&format!(" {ONE} \n")).unwrap().len(),
            1
        );
    }

    /// A parameter under a name it once had is refused naming the new one,
    /// as the command line and the Python package say it.
    #[test]
    fn a_renamed_parameter_is_named() {
        let e = Spec::from_json(&ONE.replace("half_life", "halflife")).unwrap_err();
        assert!(
            e.message().contains("halflife was renamed half_life"),
            "{e}"
        );
    }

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
