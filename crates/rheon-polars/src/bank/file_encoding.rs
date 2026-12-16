//! How a bank file is encoded and checked: the groups' states written lazily,
//! and the JSON export read back.

use super::*;

/// The lines around a parse failure, so the error names the field rather than
/// a line number nobody can look up: the export is thousands of lines and the
/// enclosing keys are what identify the struct.
pub(super) fn near(text: &str, line: usize) -> String {
    if line == 0 {
        return String::new();
    }
    let lines: Vec<&str> = text.lines().collect();
    let lo = line.saturating_sub(4);
    let hi = line.min(lines.len());
    let mut out = String::from(", at:");
    for (i, l) in lines[lo..hi].iter().enumerate() {
        let n = lo + i + 1;
        let mark = if n == line { ">" } else { " " };
        out.push_str(&format!("\n  {mark} {}", l.trim_end()));
    }
    out
}

/// `file` as JSON, every non-finite float tagged wherever it sits
/// ([`rheon_core::tagged`]): `serde_json` alone writes NaN and the
/// infinities as `null`, which no `f64` reads back.
#[expect(
    clippy::extra_unused_type_parameters,
    reason = "`C` says which crate compiles the encoding (src/codec.rs)"
)]
pub(super) fn to_json<C: crate::Codec>(file: &BankFile, pretty: bool) -> Result<String, String> {
    let mut out = Vec::new();
    let done = if pretty {
        file.serialize(rheon_core::tagged::Ser(
            &mut serde_json::Serializer::pretty(&mut out),
        ))
    } else {
        file.serialize(rheon_core::tagged::Ser(&mut serde_json::Serializer::new(
            &mut out,
        )))
    };
    done.map_err(|e| e.to_string())?;
    String::from_utf8(out).map_err(|e| e.to_string())
}

/// A bank file from the text [`to_json`] wrote, every tag read back as the
/// float it was written from.
#[expect(
    clippy::extra_unused_type_parameters,
    reason = "`C` says which crate compiles the encoding (src/codec.rs)"
)]
pub(super) fn from_json<C: crate::Codec>(text: &str) -> Result<BankFile, serde_json::Error> {
    let mut de = serde_json::Deserializer::from_str(text);
    let file = BankFile::deserialize(rheon_core::tagged::De(&mut de))?;
    de.end()?;
    Ok(file)
}

/// Is `text` the whole of `file`? The JSON is read back into a `BankFile`
/// and re-encoded, and the msgpack must match the real state byte for byte.
///
/// This is the enforcement behind [`rheon_core::tagged`], not a
/// belt-and-braces check. JSON has no literal for `NaN` or `±inf`, and
/// `serde_json` writes all three as `null` without a word; the export tags
/// every float on its way through, but a float serde buffers before it
/// knows its type (an untagged enum, a flattened field) reads its tag back
/// as a string unless the field carries a [`rheon_core::humanfloat`]
/// annotation, and the only way to know one was missed is to read the
/// export back. A `null` or a string where an `f64` belongs fails to parse,
/// and the byte comparison catches anything subtler, a NaN's sign among
/// them. `O(state)` twice over, paid once at the end of a run.
///
/// The interception is in a wrapper around `serde_json`'s *serializer*,
/// not in a formatter: `serialize_f64` sends a non-finite value to
/// `write_null` before any `Formatter` sees it.
pub(super) fn json_is_faithful<C: crate::Codec>(file: &BankFile, text: &str) -> Result<(), String> {
    let want = rmp_serde::to_vec_named(file).map_err(|e| e.to_string())?;
    let back = from_json::<C>(text).map_err(|e| {
        format!(
            // A float serde buffered (an untagged enum, a flattened field)
            // read its tag back as a string: annotate it with
            // `#[serde(with = "crate::humanfloat::f64_or_tag")]` in rheon-core.
            "ModelBank.write_json: the export dropped a value the state holds ({e}), which is a \
             defect in rheon. Open an issue at \
             https://github.com/rheon-dev/rheon/issues with this message and the lines it \
             shows{}",
            near(text, e.line())
        )
    })?;
    let got = rmp_serde::to_vec_named(&back).map_err(|e| e.to_string())?;
    if got != want {
        return Err(
            "ModelBank.write_json: the export did not read back as the state it came from, \
             which is a defect in rheon. Open an issue at \
             https://github.com/rheon-dev/rheon/issues with this message."
                .to_string(),
        );
    }
    Ok(())
}

/// A bank file's decoding refused, past its header: the bytes are a bank
/// file of a version this build reads, so the refusal is damage. A model's
/// own refusal (a `try_from` of its saved form, which rmp-serde shows bare)
/// already says what to do; any other is said with the remedy here, so the
/// text has one.
pub(super) fn damaged(e: rmp_serde::decode::Error) -> String {
    use rmp_serde::decode::Error as De;
    // The decoder's own failures in plain words: its text names
    // MessagePack markers, a word of the code.
    // serde's own refusals arrive as `Syntax` too, in its words.
    const KIND: &str = "a value is not of the kind the file holds there";
    const KNOWN: &str = "a value it must hold is missing, or it holds one this build \
                             does not know";
    let plain = match &e {
        De::InvalidMarkerRead(_) | De::InvalidDataRead(_) => Some("it is cut short"),
        De::TypeMismatch(_) | De::OutOfRange | De::LengthMismatch(_) | De::Uncategorized(_) => {
            Some(KIND)
        }
        De::Utf8Error(_) => Some("a text value is not valid text"),
        De::DepthLimitExceeded => Some("its values nest deeper than a state file's values ever do"),
        De::Syntax(m)
            if ["invalid type", "invalid value", "invalid length"]
                .iter()
                .any(|p| m.starts_with(p)) =>
        {
            Some(KIND)
        }
        De::Syntax(m)
            if [
                "missing field",
                "unknown field",
                "unknown variant",
                "duplicate field",
            ]
            .iter()
            .any(|p| m.starts_with(p)) =>
        {
            Some(KNOWN)
        }
        De::Syntax(_) => None,
    };
    if let Some(what) = plain {
        return format!(
            "state file: it is damaged ({what}). Load an undamaged copy of the state \
                 file, or rebuild it from its input."
        );
    }
    let body = e.to_string();
    if body.ends_with("rebuild it from its input.") {
        format!("state file: it is damaged: {body}")
    } else {
        // Its first sentence only: a refusal written for another
        // reader, such as a formula's for the command line's TOML,
        // ends with a remedy that cannot mend a state file.
        let cut = [". ", "; "].iter().filter_map(|sep| body.find(sep)).min();
        let what = cut.map_or_else(|| body.strip_suffix('.').unwrap_or(&body), |at| &body[..at]);
        format!(
            "state file: it is damaged ({what}). Load an undamaged copy of the state \
                 file, or rebuild it from its input."
        )
    }
}

/// The groups' states, snapshotted one group at a time as they are encoded,
/// rather than all at once beforehand: the file's bytes are the same, and a
/// save holds one group's snapshot beside the bank instead of a copy of it.
pub(super) struct LazyStates<'a>(pub(super) &'a Bank);

impl Serialize for LazyStates<'_> {
    fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeSeq;
        struct Spec<'a>(Vec<(&'a GroupKey, &'a Stream)>);
        impl Serialize for Spec<'_> {
            fn serialize<S: serde::Serializer>(&self, ser: S) -> Result<S::Ok, S::Error> {
                use serde::ser::SerializeSeq;
                let mut seq = ser.serialize_seq(Some(self.0.len()))?;
                for (k, st) in &self.0 {
                    // A tuple of a reference and the snapshot writes the
                    // same two-element array `(GroupKey, StreamState)` does.
                    seq.serialize_element(&(*k, st.save()))?;
                }
                seq.end()
            }
        }
        let mut seq = ser.serialize_seq(Some(self.0.states.len()))?;
        for hm in &self.0.states {
            let mut v: Vec<(&GroupKey, &Stream)> = hm.iter().collect();
            v.sort_by(|a, b| a.0.cmp(b.0));
            seq.serialize_element(&Spec(v))?;
        }
        seq.end()
    }
}

/// A writer that keeps the last I/O error its target raised, with its kind
/// and OS code, since the encoder reports a failed write as text. The encoder
/// stops at the first error it is handed, so the last one kept is the one
/// that ended the save; an `Interrupted` is not kept, since `write_all`
/// retries it and the save goes on.
pub(super) struct Stash<'a, W: std::io::Write> {
    inner: &'a mut W,
    error: Option<std::io::Error>,
}

impl<'a, W: std::io::Write> Stash<'a, W> {
    pub(super) fn new(inner: &'a mut W) -> Self {
        Self { inner, error: None }
    }

    pub(super) fn take_error(&mut self) -> Option<std::io::Error> {
        self.error.take()
    }

    fn keep(&mut self, e: &std::io::Error) {
        if e.kind() == std::io::ErrorKind::Interrupted {
            return;
        }
        self.error = Some(match e.raw_os_error() {
            Some(code) => std::io::Error::from_raw_os_error(code),
            None => std::io::Error::new(e.kind(), e.to_string()),
        });
    }
}

impl<W: std::io::Write> std::io::Write for Stash<'_, W> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.inner.write(buf).inspect_err(|e| self.keep(e))
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush().inspect_err(|e| self.keep(e))
    }
}

impl Bank {
    /// Write the state to `path`, atomically: a temporary sibling is written,
    /// synced to disk, and renamed over the destination (`crate::atomic`), so
    /// an interrupted save never leaves a truncated or empty file.
    ///
    /// On Unix, the parent directory is not synced after the rename, so a
    /// sudden power loss right after return can still leave the previous file
    /// in place until the directory entry reaches disk; callers that need the
    /// rename itself to be durable against power loss (such as the CLI runner)
    /// call [`Bank::save_durable`].
    ///
    /// The error is the filesystem's, without the path: the caller names it,
    /// and keeps the kind (the Python side raises `FileNotFoundError` for a
    /// directory that is not there, `PermissionError` for one it cannot
    /// write, ... from it).
    pub fn save_in<C: crate::Codec>(&self, path: &Path) -> std::io::Result<()> {
        self.save_through_mode(path, false, |bank, w| bank.write_msgpack_io::<C, _>(w))
    }

    /// [`Bank::save_in`], and make the rename itself durable
    /// (`AtomicFile::commit_durable`): syncs the parent directory after the
    /// rename on Unix and requests write-through rename on Windows.
    pub(crate) fn save_durable<C: crate::Codec>(&self, path: &Path) -> std::io::Result<()> {
        self.save_through_mode(path, true, |bank, w| bank.write_msgpack_io::<C, _>(w))
    }

    /// [`Bank::save_in`] with the encoding written by `encode`, so a test can
    /// hand it a writer that fails part way.
    #[cfg(test)]
    fn save_through(
        &self,
        path: &Path,
        encode: impl FnOnce(&Self, &mut std::io::BufWriter<std::fs::File>) -> std::io::Result<()>,
    ) -> std::io::Result<()> {
        self.save_through_mode(path, false, encode)
    }

    fn save_through_mode(
        &self,
        path: &Path,
        durable: bool,
        encode: impl FnOnce(&Self, &mut std::io::BufWriter<std::fs::File>) -> std::io::Result<()>,
    ) -> std::io::Result<()> {
        self.refuse_if_broken()
            .map_err(|e| std::io::Error::other(e.to_string()))?;
        let (file, pending) = crate::atomic::AtomicFile::create(path)?;
        let mut w = std::io::BufWriter::with_capacity(1 << 20, file);
        encode(self, &mut w)?;
        // Flushed, then closed, so `commit` syncs through its own handle.
        w.into_inner().map_err(|e| e.into_error())?;
        if durable {
            pending.commit_durable()
        } else {
            pending.commit()
        }
    }

    /// [`Bank::load_bytes_in`] over a file. The error is a message, whichever
    /// step failed; a caller who needs to tell the two apart -- a file that
    /// could not be read from a file that is not a bank -- does the read
    /// itself (`RunConfig::open_bank`, the Python `ModelBank.load`).
    pub fn load_in<C: crate::Codec>(
        path: &Path,
        expected_specs: Option<&[Spec]>,
    ) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::load_bytes_in::<C>(&bytes, expected_specs)
    }
}

/// Deserialize a `schema < 74` [`BankFile`], translating schema-73
/// `specs[*].model.model_selector_decay` keys to `leaf_selector_decay`
/// without exposing the removed name in the public spec schema or buffering
/// floats through JSON.
///
/// The deserializer is the one `rmp_serde::from_slice` builds (a
/// `ReadRefReader` over the slice, default config), not
/// `Deserializer::new(bytes)` (a `ReadReader<&[u8]>`): every other load reads
/// through `from_slice`, and a second reader type monomorphises the whole
/// bank-file and model-state deserialisation tree a second time. Measured on
/// the aarch64-apple-darwin release wheel, that copy alone took the thin-LTO
/// link's peak memory from 8.6 GB to 10.1 GB.
#[expect(
    clippy::extra_unused_type_parameters,
    reason = "`C` says which crate compiles the encoding (src/codec.rs)"
)]
pub(super) fn from_slice_v73<C: crate::Codec>(
    bytes: &[u8],
) -> Result<BankFile, rmp_serde::decode::Error> {
    let mut de = rmp_serde::Deserializer::from_read_ref(bytes);
    BankFile::deserialize(v73_spec_rename::BankDe(&mut de))
}

mod v73_spec_rename {
    use std::fmt;

    use serde::de::{DeserializeSeed, Deserializer, MapAccess, SeqAccess, Visitor};
    use serde::forward_to_deserialize_any;

    pub(super) struct BankDe<D>(pub(super) D);

    impl<'de, D: Deserializer<'de>> Deserializer<'de> for BankDe<D> {
        type Error = D::Error;

        fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
            self.0.deserialize_any(BankMapVisitor(visitor))
        }

        fn deserialize_map<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
            self.0.deserialize_map(BankMapVisitor(visitor))
        }

        fn deserialize_struct<V: Visitor<'de>>(
            self,
            name: &'static str,
            fields: &'static [&'static str],
            visitor: V,
        ) -> Result<V::Value, Self::Error> {
            self.0
                .deserialize_struct(name, fields, BankMapVisitor(visitor))
        }

        forward_to_deserialize_any! {
            bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
            bytes byte_buf option unit unit_struct newtype_struct seq tuple
            tuple_struct enum identifier ignored_any
        }
    }

    struct BankMapVisitor<V>(V);

    impl<'de, V: Visitor<'de>> Visitor<'de> for BankMapVisitor<V> {
        type Value = V::Value;

        fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
            self.0.expecting(f)
        }

        fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
            self.0.visit_map(BankMapAccess {
                inner: map,
                in_specs: false,
            })
        }

        fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
            self.0.visit_seq(seq)
        }
    }

    struct BankMapAccess<A> {
        inner: A,
        in_specs: bool,
    }

    impl<'de, A: MapAccess<'de>> MapAccess<'de> for BankMapAccess<A> {
        type Error = A::Error;

        fn next_key_seed<K: DeserializeSeed<'de>>(
            &mut self,
            seed: K,
        ) -> Result<Option<K::Value>, Self::Error> {
            self.in_specs = false;
            self.inner.next_key_seed(WatchKeySeed {
                seed,
                target: "specs",
                matched: &mut self.in_specs,
            })
        }

        fn next_value_seed<V: DeserializeSeed<'de>>(
            &mut self,
            seed: V,
        ) -> Result<V::Value, Self::Error> {
            if self.in_specs {
                self.inner.next_value_seed(SpecsSeqSeed(seed))
            } else {
                self.inner.next_value_seed(seed)
            }
        }
    }

    struct SpecsSeqSeed<S>(S);

    impl<'de, S: DeserializeSeed<'de>> DeserializeSeed<'de> for SpecsSeqSeed<S> {
        type Value = S::Value;

        fn deserialize<D: Deserializer<'de>>(self, de: D) -> Result<Self::Value, D::Error> {
            self.0.deserialize(SpecsSeqDe(de))
        }
    }

    struct SpecsSeqDe<D>(D);

    impl<'de, D: Deserializer<'de>> Deserializer<'de> for SpecsSeqDe<D> {
        type Error = D::Error;

        fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
            self.0.deserialize_any(SpecsSeqVisitor(visitor))
        }

        fn deserialize_seq<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
            self.0.deserialize_seq(SpecsSeqVisitor(visitor))
        }

        forward_to_deserialize_any! {
            bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
            bytes byte_buf option unit unit_struct newtype_struct tuple
            tuple_struct map struct enum identifier ignored_any
        }
    }

    struct SpecsSeqVisitor<V>(V);

    impl<'de, V: Visitor<'de>> Visitor<'de> for SpecsSeqVisitor<V> {
        type Value = V::Value;

        fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
            self.0.expecting(f)
        }

        fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
            self.0.visit_seq(SpecsSeqAccess(seq))
        }
    }

    struct SpecsSeqAccess<A>(A);

    impl<'de, A: SeqAccess<'de>> SeqAccess<'de> for SpecsSeqAccess<A> {
        type Error = A::Error;

        fn next_element_seed<T: DeserializeSeed<'de>>(
            &mut self,
            seed: T,
        ) -> Result<Option<T::Value>, Self::Error> {
            self.0.next_element_seed(SpecMapSeed(seed))
        }
    }

    struct SpecMapSeed<S>(S);

    impl<'de, S: DeserializeSeed<'de>> DeserializeSeed<'de> for SpecMapSeed<S> {
        type Value = S::Value;

        fn deserialize<D: Deserializer<'de>>(self, de: D) -> Result<Self::Value, D::Error> {
            self.0.deserialize(SpecMapDe(de))
        }
    }

    struct SpecMapDe<D>(D);

    impl<'de, D: Deserializer<'de>> Deserializer<'de> for SpecMapDe<D> {
        type Error = D::Error;

        fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
            self.0.deserialize_any(SpecMapVisitor(visitor))
        }

        fn deserialize_map<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
            self.0.deserialize_map(SpecMapVisitor(visitor))
        }

        fn deserialize_struct<V: Visitor<'de>>(
            self,
            name: &'static str,
            fields: &'static [&'static str],
            visitor: V,
        ) -> Result<V::Value, Self::Error> {
            self.0
                .deserialize_struct(name, fields, SpecMapVisitor(visitor))
        }

        forward_to_deserialize_any! {
            bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
            bytes byte_buf option unit unit_struct newtype_struct seq tuple
            tuple_struct enum identifier ignored_any
        }
    }

    struct SpecMapVisitor<V>(V);

    impl<'de, V: Visitor<'de>> Visitor<'de> for SpecMapVisitor<V> {
        type Value = V::Value;

        fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
            self.0.expecting(f)
        }

        fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
            self.0.visit_map(SpecMapAccess {
                inner: map,
                in_model: false,
            })
        }
    }

    struct SpecMapAccess<A> {
        inner: A,
        in_model: bool,
    }

    impl<'de, A: MapAccess<'de>> MapAccess<'de> for SpecMapAccess<A> {
        type Error = A::Error;

        fn next_key_seed<K: DeserializeSeed<'de>>(
            &mut self,
            seed: K,
        ) -> Result<Option<K::Value>, Self::Error> {
            self.in_model = false;
            self.inner.next_key_seed(WatchKeySeed {
                seed,
                target: "model",
                matched: &mut self.in_model,
            })
        }

        fn next_value_seed<V: DeserializeSeed<'de>>(
            &mut self,
            seed: V,
        ) -> Result<V::Value, Self::Error> {
            if self.in_model {
                self.inner.next_value_seed(ModelMapSeed(seed))
            } else {
                self.inner.next_value_seed(seed)
            }
        }
    }

    struct ModelMapSeed<S>(S);

    impl<'de, S: DeserializeSeed<'de>> DeserializeSeed<'de> for ModelMapSeed<S> {
        type Value = S::Value;

        fn deserialize<D: Deserializer<'de>>(self, de: D) -> Result<Self::Value, D::Error> {
            self.0.deserialize(ModelMapDe(de))
        }
    }

    struct ModelMapDe<D>(D);

    impl<'de, D: Deserializer<'de>> Deserializer<'de> for ModelMapDe<D> {
        type Error = D::Error;

        fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
            self.0.deserialize_any(ModelMapVisitor(visitor))
        }

        fn deserialize_map<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
            self.0.deserialize_map(ModelMapVisitor(visitor))
        }

        forward_to_deserialize_any! {
            bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
            bytes byte_buf option unit unit_struct newtype_struct seq tuple
            tuple_struct struct enum identifier ignored_any
        }
    }

    struct ModelMapVisitor<V>(V);

    impl<'de, V: Visitor<'de>> Visitor<'de> for ModelMapVisitor<V> {
        type Value = V::Value;

        fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
            self.0.expecting(f)
        }

        fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
            self.0.visit_map(ModelMapAccess(map))
        }
    }

    struct ModelMapAccess<A>(A);

    impl<'de, A: MapAccess<'de>> MapAccess<'de> for ModelMapAccess<A> {
        type Error = A::Error;

        fn next_key_seed<K: DeserializeSeed<'de>>(
            &mut self,
            seed: K,
        ) -> Result<Option<K::Value>, Self::Error> {
            self.0.next_key_seed(RenameKeySeed(seed))
        }

        fn next_value_seed<V: DeserializeSeed<'de>>(
            &mut self,
            seed: V,
        ) -> Result<V::Value, Self::Error> {
            self.0.next_value_seed(seed)
        }
    }

    struct WatchKeySeed<'a, S> {
        seed: S,
        target: &'static str,
        matched: &'a mut bool,
    }

    impl<'de, S: DeserializeSeed<'de>> DeserializeSeed<'de> for WatchKeySeed<'_, S> {
        type Value = S::Value;

        fn deserialize<D: Deserializer<'de>>(self, de: D) -> Result<Self::Value, D::Error> {
            self.seed.deserialize(WatchKeyDe {
                inner: de,
                target: self.target,
                matched: self.matched,
            })
        }
    }

    struct WatchKeyDe<'a, D> {
        inner: D,
        target: &'static str,
        matched: &'a mut bool,
    }

    impl<'de, D: Deserializer<'de>> Deserializer<'de> for WatchKeyDe<'_, D> {
        type Error = D::Error;

        fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
            self.inner.deserialize_any(WatchKeyVisitor {
                inner: visitor,
                target: self.target,
                matched: self.matched,
            })
        }

        fn deserialize_identifier<V: Visitor<'de>>(
            self,
            visitor: V,
        ) -> Result<V::Value, Self::Error> {
            self.inner.deserialize_identifier(WatchKeyVisitor {
                inner: visitor,
                target: self.target,
                matched: self.matched,
            })
        }

        fn deserialize_str<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
            self.inner.deserialize_str(WatchKeyVisitor {
                inner: visitor,
                target: self.target,
                matched: self.matched,
            })
        }

        fn deserialize_string<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
            self.inner.deserialize_string(WatchKeyVisitor {
                inner: visitor,
                target: self.target,
                matched: self.matched,
            })
        }

        forward_to_deserialize_any! {
            bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char bytes
            byte_buf option unit unit_struct newtype_struct seq tuple
            tuple_struct map struct enum ignored_any
        }
    }

    struct WatchKeyVisitor<'a, V> {
        inner: V,
        target: &'static str,
        matched: &'a mut bool,
    }

    impl<'de, V: Visitor<'de>> Visitor<'de> for WatchKeyVisitor<'_, V> {
        type Value = V::Value;

        fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
            self.inner.expecting(f)
        }

        fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
            *self.matched = v == self.target;
            self.inner.visit_str(v)
        }

        fn visit_borrowed_str<E: serde::de::Error>(self, v: &'de str) -> Result<Self::Value, E> {
            *self.matched = v == self.target;
            self.inner.visit_borrowed_str(v)
        }

        fn visit_string<E: serde::de::Error>(self, v: String) -> Result<Self::Value, E> {
            *self.matched = v == self.target;
            self.inner.visit_string(v)
        }

        fn visit_bytes<E: serde::de::Error>(self, v: &[u8]) -> Result<Self::Value, E> {
            *self.matched = v == self.target.as_bytes();
            self.inner.visit_bytes(v)
        }

        fn visit_borrowed_bytes<E: serde::de::Error>(self, v: &'de [u8]) -> Result<Self::Value, E> {
            *self.matched = v == self.target.as_bytes();
            self.inner.visit_borrowed_bytes(v)
        }
    }

    struct RenameKeySeed<S>(S);

    impl<'de, S: DeserializeSeed<'de>> DeserializeSeed<'de> for RenameKeySeed<S> {
        type Value = S::Value;

        fn deserialize<D: Deserializer<'de>>(self, de: D) -> Result<Self::Value, D::Error> {
            self.0.deserialize(RenameKeyDe(de))
        }
    }

    struct RenameKeyDe<D>(D);

    impl<'de, D: Deserializer<'de>> Deserializer<'de> for RenameKeyDe<D> {
        type Error = D::Error;

        fn deserialize_any<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
            self.0.deserialize_any(RenameKeyVisitor(visitor))
        }

        fn deserialize_identifier<V: Visitor<'de>>(
            self,
            visitor: V,
        ) -> Result<V::Value, Self::Error> {
            self.0.deserialize_identifier(RenameKeyVisitor(visitor))
        }

        fn deserialize_str<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
            self.0.deserialize_str(RenameKeyVisitor(visitor))
        }

        fn deserialize_string<V: Visitor<'de>>(self, visitor: V) -> Result<V::Value, Self::Error> {
            self.0.deserialize_string(RenameKeyVisitor(visitor))
        }

        forward_to_deserialize_any! {
            bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char bytes
            byte_buf option unit unit_struct newtype_struct seq tuple
            tuple_struct map struct enum ignored_any
        }
    }

    struct RenameKeyVisitor<V>(V);

    impl<'de, V: Visitor<'de>> Visitor<'de> for RenameKeyVisitor<V> {
        type Value = V::Value;

        fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
            self.0.expecting(f)
        }

        fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Self::Value, E> {
            let v = if v == "model_selector_decay" {
                "leaf_selector_decay"
            } else {
                v
            };
            self.0.visit_str(v)
        }

        fn visit_borrowed_str<E: serde::de::Error>(self, v: &'de str) -> Result<Self::Value, E> {
            if v == "model_selector_decay" {
                self.0.visit_str("leaf_selector_decay")
            } else {
                self.0.visit_borrowed_str(v)
            }
        }

        fn visit_string<E: serde::de::Error>(self, v: String) -> Result<Self::Value, E> {
            if v == "model_selector_decay" {
                self.0.visit_str("leaf_selector_decay")
            } else {
                self.0.visit_string(v)
            }
        }

        fn visit_bytes<E: serde::de::Error>(self, v: &[u8]) -> Result<Self::Value, E> {
            if v == b"model_selector_decay" {
                self.0.visit_bytes(b"leaf_selector_decay")
            } else {
                self.0.visit_bytes(v)
            }
        }

        fn visit_borrowed_bytes<E: serde::de::Error>(self, v: &'de [u8]) -> Result<Self::Value, E> {
            if v == b"model_selector_decay" {
                self.0.visit_bytes(b"leaf_selector_decay")
            } else {
                self.0.visit_borrowed_bytes(v)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::Bank;
    use std::io::{self, ErrorKind, Write};

    struct Failing(ErrorKind, Option<i32>);
    impl Write for Failing {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> {
            Err(match self.1 {
                Some(c) => io::Error::from_raw_os_error(c),
                None => io::Error::new(self.0, "no"),
            })
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    /// A write that fails mid-encode reaches the caller as the same kind
    /// (and OS code), not as the encoder's text.
    #[test]
    fn a_failed_write_keeps_its_error_kind() {
        let spec = serde_json::from_str(
            r#"{"name": "m", "model": {"type": "ewridge"}, "targets": ["y"],
                "features": ["x"], "half_life": 10.0}"#,
        )
        .unwrap();
        let bank = Bank::new(vec![spec]).unwrap();
        for kind in [
            ErrorKind::PermissionDenied,
            ErrorKind::StorageFull,
            ErrorKind::NotFound,
        ] {
            let e = bank
                .write_msgpack_io::<crate::codec::TestCodec, _>(&mut Failing(kind, None))
                .unwrap_err();
            assert_eq!(e.kind(), kind);
        }
        let e = bank
            .write_msgpack_io::<crate::codec::TestCodec, _>(&mut Failing(
                ErrorKind::Other,
                Some(libc_enospc()),
            ))
            .unwrap_err();
        assert_eq!(e.raw_os_error(), Some(libc_enospc()));
    }

    /// A write that fails and is retried (`write_all` retries `Interrupted`)
    /// is no error of the save: the one that ends it is. The first error
    /// kept was the retried one, so a save that then met a full disk said
    /// it was interrupted.
    #[test]
    fn a_retried_interruption_is_not_the_error_a_later_failure_is_reported_as() {
        /// Writes three times, interrupted once before the first, then fails.
        struct Interrupted {
            fail_with: ErrorKind,
            interrupts: u32,
            writes: u32,
        }
        impl Write for Interrupted {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                if self.interrupts > 0 {
                    self.interrupts -= 1;
                    return Err(io::Error::new(ErrorKind::Interrupted, "signal"));
                }
                self.writes += 1;
                if self.writes > 3 {
                    return Err(io::Error::new(self.fail_with, "the disk"));
                }
                // A few bytes at a time, as a pipe takes them: the checksum's
                // writer hands a small file on in one block, so `write_all`
                // calls this again for the rest.
                Ok(buf.len().min(16))
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let spec = serde_json::from_str(
            r#"{"name": "m", "model": {"type": "ewridge"}, "targets": ["y"],
                "features": ["x"], "half_life": 10.0}"#,
        )
        .unwrap();
        let bank = Bank::new(vec![spec]).unwrap();
        let mut w = Interrupted {
            fail_with: ErrorKind::StorageFull,
            interrupts: 1,
            writes: 0,
        };
        let e = bank
            .write_msgpack_io::<crate::codec::TestCodec, _>(&mut w)
            .unwrap_err();
        assert!(w.writes > 3, "the write that fails was reached");
        assert_eq!(e.kind(), ErrorKind::StorageFull, "{e}");
        // Interrupted twice in a row, and every other write after: the same.
        let mut w = Interrupted {
            fail_with: ErrorKind::PermissionDenied,
            interrupts: 2,
            writes: 0,
        };
        let e = bank
            .write_msgpack_io::<crate::codec::TestCodec, _>(&mut w)
            .unwrap_err();
        assert_eq!(e.kind(), ErrorKind::PermissionDenied, "{e}");
    }

    /// Review 459, C10: a save whose write fails part way through the
    /// encoding, through `Bank::save`'s own temporary and rename: the error
    /// is the write's, the destination keeps the bytes it had, and no
    /// temporary is left beside it. The writer passes the first `ok` bytes
    /// to the file (past the buffer's 1 MiB for the largest, so the
    /// temporary holds a partial encoding) and then fails.
    #[test]
    fn a_save_that_fails_mid_encode_leaves_the_destination_and_no_temporary() {
        struct FailAfter<'a, W: Write> {
            inner: &'a mut W,
            left: usize,
        }
        impl<W: Write> Write for FailAfter<'_, W> {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                if self.left == 0 {
                    return Err(io::Error::new(ErrorKind::StorageFull, "the disk"));
                }
                let n = buf.len().min(self.left);
                self.left -= n;
                self.inner.write(&buf[..n])
            }
            fn flush(&mut self) -> io::Result<()> {
                self.inner.flush()
            }
        }
        let spec = serde_json::from_str(
            r#"{"name": "m", "model": {"type": "ewridge"}, "targets": ["y"],
                "features": ["x0", "x1", "x2"], "half_life": 10.0, "group": "g"}"#,
        )
        .unwrap();
        let mut bank = Bank::new(vec![spec]).unwrap();
        let n = 40_000usize;
        let df = polars::df!(
            "g" => (0..n as i64).map(|i| i % 5_000).collect::<Vec<_>>(),
            "x0" => (0..n).map(|i| (i % 7) as f64).collect::<Vec<_>>(),
            "x1" => (0..n).map(|i| (i % 11) as f64 * 0.5).collect::<Vec<_>>(),
            "x2" => (0..n).map(|i| (i % 13) as f64 - 6.0).collect::<Vec<_>>(),
            "y" => (0..n).map(|i| (i % 17) as f64).collect::<Vec<_>>()
        )
        .unwrap();
        bank.fit_predict(&df).unwrap();
        let full = bank.save_bytes().unwrap();
        assert!(
            full.len() > (1 << 20) + 1024,
            "the encoding is {} bytes",
            full.len()
        );
        let dir = std::env::temp_dir().join(format!("rheon-save-mid-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let dest = dir.join("bank.msgpack");
        std::fs::write(&dest, b"the good state").unwrap();
        for ok in [0usize, 1, 100, (1 << 20) + 17, full.len() - 1] {
            let e = bank
                .save_through(&dest, |b, w| {
                    b.write_msgpack_io::<crate::codec::TestCodec, _>(&mut FailAfter {
                        inner: w,
                        left: ok,
                    })
                })
                .unwrap_err();
            assert_eq!(e.kind(), ErrorKind::StorageFull, "after {ok} bytes: {e}");
            assert_eq!(
                std::fs::read(&dest).unwrap(),
                b"the good state",
                "after {ok} bytes"
            );
            let names: Vec<_> = std::fs::read_dir(&dir)
                .unwrap()
                .map(|e| e.unwrap().file_name())
                .collect();
            assert_eq!(
                names,
                ["bank.msgpack"],
                "after {ok} bytes: a temporary was left"
            );
        }
        // And the save that does not fail replaces it whole.
        bank.save(&dest).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), full);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn libc_enospc() -> i32 {
        if cfg!(windows) { 112 } else { 28 }
    }
}
