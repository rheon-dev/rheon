//! Holds the line `src/codec.rs` draws: this crate encodes or decodes a
//! file only inside a function generic over `C: Codec`, so that the
//! encoding is compiled in `rheon-codec` and not in this crate's one
//! codegen unit (PLAN 773: serde's instantiations were 75% of this crate's
//! optimized IR, and its compile and the wheel's thin-LTO link took 7.6 and
//! 8.6 GB, more than a 7 GB build machine has).
//!
//! A call of `rmp_serde` or `serde_json` that encodes or decodes, in a
//! function whose signature names no `Codec`, is counted against the
//! allowance below: the small encodings a per-row or per-chunk path needs,
//! and the files of the smaller runners (a bars run's, a window run's), each
//! measured at under 1% of the crate's IR. A new one fails here; put it
//! behind `C: Codec` (`src/codec.rs` says how), or, if it is as small as
//! these and on a hot path, raise its file's allowance with the reason.

use std::collections::BTreeMap;
use std::path::Path;

/// Calls outside a `C: Codec` function allowed per file, and why.
const ALLOWED: &[(&str, usize, &str)] = &[
    (
        "bank/total.rs",
        2,
        "a fresh group's state size and a closed row's, per chunk",
    ),
    ("bars.rs", 2, "a bars run's own state file"),
    (
        "checkpoint.rs",
        3,
        "a checkpoint: an envelope of stages' bytes",
    ),
    ("defaults.rs", 1, "the clock horizon's JSON, a few fields"),
    (
        "formula.rs",
        9,
        "a formula's spans as JSON, parsed and written",
    ),
    ("formula/scalar.rs", 1, "an invert's options as JSON"),
    ("merge/state.rs", 2, "a merge's own state file"),
    (
        "refresh.rs",
        3,
        "a sampler's own state file and its legacy form",
    ),
    ("runner.rs", 1, "a JSON line of the runner's output"),
    ("spec/pinned.rs", 2, "a spec's pins compared as JSON"),
    (
        "stream/shared.rs",
        1,
        "two configurations compared as bytes",
    ),
    (
        "windows_frame.rs",
        3,
        "a window run's own state file, loaded per group",
    ),
];

/// Whether `line` encodes or decodes through `rmp_serde` or `serde_json`.
fn encodes(line: &str) -> bool {
    let code = line.split("//").next().unwrap_or("");
    if code.contains("rmp_serde::") {
        return [
            "to_vec",
            "from_slice",
            "from_read",
            "encode::write",
            "Serializer::new",
            "Deserializer::",
        ]
        .iter()
        .any(|f| code.contains(&format!("rmp_serde::{f}")));
    }
    [
        "to_string",
        "to_vec",
        "to_value",
        "to_writer",
        "from_str",
        "from_value",
        "from_slice",
        "from_reader",
        "Serializer::",
        "Deserializer::",
    ]
    .iter()
    .any(|f| code.contains(&format!("serde_json::{f}")))
}

/// The encoding calls of one file outside a `C: Codec` function, as line
/// numbers: tests (`#[cfg(test)]` items, `*_tests.rs`) are left out.
fn outside_codec(text: &str) -> Vec<usize> {
    let mut found = Vec::new();
    let mut in_codec = false;
    let mut signature: Option<String> = None;
    // A `#[cfg(test)]` item is skipped by its indentation, which rustfmt
    // fixes: it ends at the first `}` at its own indentation, or at its
    // first line if that ends the item. Braces are not counted: a string
    // holds them unmatched.
    let mut skip_to: Option<String> = None;
    let mut test_pending = false;
    for (i, line) in text.lines().enumerate() {
        let t = line.trim_start();
        if let Some(end) = skip_to.as_deref() {
            if line.starts_with(end) {
                skip_to = None;
            }
            continue;
        }
        if t.starts_with("#[cfg(test)]") {
            test_pending = true;
            continue;
        }
        if test_pending {
            if t.starts_with("#[") || t.starts_with("//") {
                continue;
            }
            test_pending = false;
            let end = t.trim_end();
            if !(end.ends_with(';') || end.ends_with('}')) {
                skip_to = Some(format!("{}}}", &line[..line.len() - t.len()]));
            }
            continue;
        }
        let is_fn = !t.starts_with("//")
            && (t.starts_with("fn ")
                || t.starts_with("pub fn ")
                || t.starts_with("pub(crate) fn ")
                || t.starts_with("pub(super) fn ")
                || t.starts_with("const fn ")
                || t.starts_with("pub const fn "));
        if is_fn && t.split("fn ").next().is_some_and(|p| !p.contains('|')) {
            signature = Some(String::new());
        }
        if let Some(sig) = signature.as_mut() {
            sig.push_str(line);
            if line.contains('{') || line.trim_end().ends_with(';') {
                in_codec = sig.contains("Codec");
                signature = None;
            }
        }
        if encodes(line) && !in_codec {
            found.push(i + 1);
        }
    }
    found
}

fn walk(dir: &Path, root: &Path, out: &mut BTreeMap<String, Vec<usize>>) {
    for entry in std::fs::read_dir(dir).expect("src is readable") {
        let path = entry.expect("an entry").path();
        if path.is_dir() {
            walk(&path, root, out);
            continue;
        }
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if !name.ends_with(".rs") || name.ends_with("_tests.rs") || name == "tests.rs" {
            continue;
        }
        let text = std::fs::read_to_string(&path).expect("a source file is UTF-8");
        let lines = outside_codec(&text);
        if !lines.is_empty() {
            let rel = path.strip_prefix(root).expect("under src");
            let rel = rel.to_string_lossy().replace('\\', "/");
            out.insert(rel, lines);
        }
    }
}

#[test]
fn encodings_are_compiled_in_rheon_codec() {
    let src = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let mut found = BTreeMap::new();
    walk(&src, &src, &mut found);
    let allowed: BTreeMap<&str, usize> = ALLOWED.iter().map(|(f, n, _)| (*f, *n)).collect();
    let over: Vec<String> = found
        .iter()
        .filter(|(f, lines)| lines.len() > allowed.get(f.as_str()).copied().unwrap_or(0))
        .map(|(f, lines)| format!("src/{f}: lines {lines:?}"))
        .collect();
    assert!(
        over.is_empty(),
        "an encoding outside a `C: Codec` function, compiled in this crate's one codegen \
         unit: {over:#?}. Make its function generic over `C: crate::Codec` and call it \
         through rheon-codec (src/codec.rs), or raise the file's allowance with the reason."
    );
    // And no allowance outlives its calls: one left over would let a new
    // call in unseen.
    let stale: Vec<&str> = ALLOWED
        .iter()
        .filter(|(f, n, _)| found.get(*f).map_or(0, Vec::len) < *n)
        .map(|(f, _, _)| *f)
        .collect();
    assert!(
        stale.is_empty(),
        "allowances above their files' calls: {stale:?}"
    );
}

#[test]
fn the_scan_sees_a_call_and_its_codec() {
    let plain = "fn save(&self) -> Vec<u8> {\n    rmp_serde::to_vec_named(self).unwrap()\n}\n";
    assert_eq!(outside_codec(plain), vec![2]);
    let generic = "pub fn save_in<C: crate::Codec>(\n    &self,\n) -> Vec<u8> {\n    \
                   rmp_serde::to_vec_named(self).unwrap()\n}\n";
    assert!(outside_codec(generic).is_empty());
    let tested = "#[cfg(test)]\nmod tests {\n    fn t() {\n        \
                  serde_json::to_string(&1).unwrap();\n    }\n}\n";
    assert!(outside_codec(tested).is_empty());
    assert!(!encodes("    // rmp_serde::to_vec(x)"));
    assert!(encodes("    let v = serde_json::from_str(text)?;"));
}
