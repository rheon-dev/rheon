//! A spec's targets, each a column to learn against, under its own name or
//! another, or a formula of the row's future.
//!
//! On every surface a target is a string or a table: in Python a column's
//! name or `rheon.target("p", name="price")`, in the CLI's TOML
//! `targets = ["ret_5m", { column = "p", name = "price" }]`. A table's
//! `name`, which the output fields carry, is its `column` unless given. A
//! spec whose targets are all plain columns writes them as strings, so its
//! bytes do not move.
//!
//! A target may also be a **formula of the row's future** (docs/PLAN.md task
//! 104): a table with a `name` and a `formula`, task 143's compact tree of
//! window operators -- `rp.ops.ewm_mean("mid", half_life="10s",
//! window_size="1m", reverse=True) - pl.col("mid")` in Python, the same tree in TOML --
//! holding at least one forward operator. Its value is not known at its row:
//! the bank's window core resolves it when the window closes, and the row is
//! learned from then, under the spec's `embargo`.
//!
//! A `tobit` target may also be a **bracket** (docs/PLAN.md task 853): a
//! table with a `name`, a `lower_bound` and an `upper_bound`, each the
//! name of a column, for a value known only to lie between the two
//! (Stata's `intreg`, R's `Surv(type = "interval2")`). An open end is a
//! null; equal ends are a value. The pair is the target, read at the row's
//! known time and never in a prediction, as any target's value is.
//!
//! **Relative targets were removed** (docs/PLAN.md task 201). Task 107a let a
//! table name a reference column of its own row, `relative_to`, and a way to
//! take the target against it, `relative` (a difference, a ratio or a log
//! ratio). Polars computes the same target as a column -- `with_columns(
//! ret=pl.col("p") - pl.col("mid"))`, in the columns' own type -- and the bank
//! learned it to the bit, so the table form duplicated an expression. A table
//! naming either key is refused by name, saying to derive the column
//! upstream.

use std::fmt;
use std::ops::Deref;

use serde::{Deserialize, Serialize};

use crate::formula::Node;

/// What a table naming `relative_to` or `relative` is told to do: the two
/// keys were task 107a's relative target, which task 201 removed. The
/// Python side's `_RELATIVE_REMEDY` says the same of the query alone.
pub const RELATIVE_REMEDY: &str = "Compute the target as a column before the bank reads \
     it, in the input file or with Polars' with_columns in the query, and name that column in \
     targets.";

/// One target: the name its output fields carry and the column its values
/// are read from; or, for a formula target, the formula of the row's future
/// (`column` is then empty and never read).
#[derive(Debug, Clone, PartialEq)]
pub struct TargetDef {
    pub name: String,
    pub column: String,
    /// A formula over window operators, at least one looking ahead
    /// (docs/PLAN.md task 104); `None` for a column target.
    pub formula: Option<Node>,
    /// A bracket's lower and upper end columns (docs/PLAN.md task 853);
    /// `column` is then empty and never read.
    pub bounds: Option<[String; 2]>,
}

impl TargetDef {
    /// A plain column, named after itself.
    pub fn plain(column: impl Into<String>) -> Self {
        let column = column.into();
        Self {
            name: column.clone(),
            column,
            formula: None,
            bounds: None,
        }
    }

    /// A bracket under `name`, its ends read from `lower` and `upper`.
    pub fn bracket(
        name: impl Into<String>,
        lower: impl Into<String>,
        upper: impl Into<String>,
    ) -> Self {
        Self {
            name: name.into(),
            column: String::new(),
            formula: None,
            bounds: Some([lower.into(), upper.into()]),
        }
    }

    /// A formula target under `name`.
    pub fn formula(name: impl Into<String>, tree: Node) -> Self {
        Self {
            name: name.into(),
            column: String::new(),
            formula: Some(tree),
            bounds: None,
        }
    }

    /// A column read as it is, under its own name: what a string target is.
    pub fn is_plain(&self) -> bool {
        self.formula.is_none() && self.bounds.is_none() && self.name == self.column
    }

    /// Whether the target is a bracket, its value known only to lie
    /// between two columns' values.
    pub fn is_bracket(&self) -> bool {
        self.bounds.is_some()
    }

    /// Whether the target is a formula of the row's future, resolved by the
    /// bank's window core rather than read from a column.
    pub fn is_formula(&self) -> bool {
        self.formula.is_some()
    }

    /// The column the target's value is read from, at its own row: `None`
    /// for a formula target.
    pub fn value_column(&self) -> Option<&str> {
        if self.formula.is_some() || self.bounds.is_some() {
            None
        } else {
            Some(self.column.as_str())
        }
    }

    /// Every column the target reads: its own, the columns of its formula,
    /// or a bracket's two ends.
    pub fn columns(&self) -> Vec<String> {
        match (&self.formula, &self.bounds) {
            (Some(tree), _) => tree.columns(),
            (None, Some(b)) => b.to_vec(),
            (None, None) => vec![self.column.clone()],
        }
    }

    /// Whether the target reads column `c` at its row: its own column, or
    /// either end of its bracket.
    pub fn reads_at_row(&self, c: &str) -> bool {
        self.value_column() == Some(c)
            || self
                .bounds
                .as_ref()
                .is_some_and(|b| b.iter().any(|e| e == c))
    }
}

/// A spec's targets. Reads as the list of their names, which is what nearly
/// every use wants; [`Targets::defs`] has the rest.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Targets {
    names: Vec<String>,
    defs: Vec<TargetDef>,
}

impl Targets {
    /// Each target in order, with its column or formula.
    pub fn defs(&self) -> &[TargetDef] {
        &self.defs
    }

    /// Whether any target is a formula of the row's future.
    pub fn any_formula(&self) -> bool {
        self.defs.iter().any(TargetDef::is_formula)
    }

    /// Whether any target is a bracket.
    pub fn any_bracket(&self) -> bool {
        self.defs.iter().any(TargetDef::is_bracket)
    }

    /// The values a row hands its model for the targets: one a target, then
    /// a bracket's two ends after them, in target order.
    pub fn values_len(&self) -> usize {
        self.defs.len() + 2 * self.defs.iter().filter(|d| d.is_bracket()).count()
    }

    /// The positions of the formula targets, in `targets` order.
    pub fn formula_slots(&self) -> Vec<usize> {
        self.defs
            .iter()
            .enumerate()
            .filter_map(|(i, d)| d.is_formula().then_some(i))
            .collect()
    }
}

impl Deref for Targets {
    type Target = Vec<String>;

    fn deref(&self) -> &Vec<String> {
        &self.names
    }
}

impl<'a> IntoIterator for &'a Targets {
    type Item = &'a String;
    type IntoIter = std::slice::Iter<'a, String>;

    fn into_iter(self) -> Self::IntoIter {
        self.names.iter()
    }
}

impl From<Vec<TargetDef>> for Targets {
    fn from(defs: Vec<TargetDef>) -> Self {
        Self {
            names: defs.iter().map(|d| d.name.clone()).collect(),
            defs,
        }
    }
}

impl From<Vec<String>> for Targets {
    fn from(columns: Vec<String>) -> Self {
        columns
            .into_iter()
            .map(TargetDef::plain)
            .collect::<Vec<_>>()
            .into()
    }
}

impl<'a> From<Vec<&'a str>> for Targets {
    fn from(columns: Vec<&'a str>) -> Self {
        columns
            .into_iter()
            .map(TargetDef::plain)
            .collect::<Vec<_>>()
            .into()
    }
}

/// A target as it is written: a column's name, or a table (boxed: a formula
/// is a tree of window-operator nodes, which are large).
#[derive(Serialize)]
#[serde(untagged)]
enum Written {
    Name(String),
    Table(Box<Table>),
}

/// A string or a table, each read by its own rules, so a table with a
/// misspelt key says which key -- where an untagged enum says only that
/// nothing matched. A table is a map, never a positional array: its absent
/// fields are skipped, so an array would be ambiguous (a skipped field
/// slides the ones after it, the reason `rheon-core`'s
/// `tests/state_encoding.rs` gives for reading a state by name), and a spec
/// is written named.
impl<'de> Deserialize<'de> for Written {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = Written;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(
                    "a column name, or a table with `column` and optionally `name`, a table \
                     with `name` and `formula`, or a table with `name`, `lower_bound` and \
                     `upper_bound`",
                )
            }

            fn visit_str<E: serde::de::Error>(self, v: &str) -> Result<Written, E> {
                Ok(Written::Name(v.to_owned()))
            }

            fn visit_string<E: serde::de::Error>(self, v: String) -> Result<Written, E> {
                Ok(Written::Name(v))
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(self, map: A) -> Result<Written, A::Error> {
                Table::deserialize(serde::de::value::MapAccessDeserializer::new(map))
                    .map(|t| Written::Table(Box::new(t)))
            }
        }
        d.deserialize_any(V)
    }
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Table {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    column: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    formula: Option<Node>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    lower_bound: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    upper_bound: Option<String>,
    /// Task 107a's two keys, read only to be refused by name
    /// ([`RELATIVE_REMEDY`]) where `deny_unknown_fields` would say only
    /// "unknown field"; never written.
    #[serde(default, skip_serializing)]
    relative_to: Option<serde::de::IgnoredAny>,
    #[serde(default, skip_serializing)]
    relative: Option<serde::de::IgnoredAny>,
}

impl Serialize for Targets {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let written: Vec<Written> = self
            .defs
            .iter()
            .map(|d| {
                if d.is_plain() {
                    Written::Name(d.column.clone())
                } else {
                    Written::Table(Box::new(Table {
                        column: (d.formula.is_none() && d.bounds.is_none())
                            .then(|| d.column.clone()),
                        name: Some(d.name.clone()),
                        formula: d.formula.clone(),
                        lower_bound: d.bounds.as_ref().map(|b| b[0].clone()),
                        upper_bound: d.bounds.as_ref().map(|b| b[1].clone()),
                        relative_to: None,
                        relative: None,
                    }))
                }
            })
            .collect();
        written.serialize(s)
    }
}

impl<'de> Deserialize<'de> for Targets {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let written = Vec::<Written>::deserialize(d)?;
        let mut defs = Vec::with_capacity(written.len());
        for w in written {
            defs.push(match w {
                Written::Name(column) => TargetDef::plain(column),
                Written::Table(t) => {
                    if t.relative_to.is_some() || t.relative.is_some() {
                        let which = t.column.as_ref().or(t.name.as_ref());
                        let target =
                            which.map_or("a target".to_string(), |c| format!("target {c:?}"));
                        let given = if t.relative_to.is_some() {
                            "relative_to"
                        } else {
                            "relative"
                        };
                        return Err(serde::de::Error::custom(format!(
                            "{target} sets {given}, but relative targets were removed. \
                             {RELATIVE_REMEDY}"
                        )));
                    }
                    // A bracket (docs/PLAN.md task 853): a name and its two
                    // ends' columns, nothing else.
                    if t.lower_bound.is_some() || t.upper_bound.is_some() {
                        let Some(name) = t.name.filter(|n| !n.is_empty()) else {
                            return Err(serde::de::Error::custom(
                                "a target with lower_bound and upper_bound needs a name, which \
                                 its output fields carry (pred_<name> and the rest): no one \
                                 column names it",
                            ));
                        };
                        let (Some(lo), Some(hi)) = (t.lower_bound, t.upper_bound) else {
                            return Err(serde::de::Error::custom(format!(
                                "target {name:?}: a bracket names both lower_bound and \
                                 upper_bound, each a column; an open end is a null in its \
                                 column"
                            )));
                        };
                        if t.column.is_some() || t.formula.is_some() {
                            return Err(serde::de::Error::custom(format!(
                                "target {name:?}: a bracket has a name, a lower_bound and an \
                                 upper_bound, and no column or formula"
                            )));
                        }
                        if lo.is_empty() || hi.is_empty() {
                            return Err(serde::de::Error::custom(format!(
                                "target {name:?}: lower_bound and upper_bound must not be empty"
                            )));
                        }
                        defs.push(TargetDef::bracket(name, lo, hi));
                        continue;
                    }
                    // A formula target (docs/PLAN.md task 104): a name and
                    // the tree, nothing of a column target's.
                    if let Some(tree) = t.formula {
                        let Some(name) = t.name else {
                            return Err(serde::de::Error::custom(
                                "a formula target needs a name, which its output fields \
                                 carry (pred_<name> and the rest)",
                            ));
                        };
                        if name.is_empty() {
                            return Err(serde::de::Error::custom(
                                "formula target: name must not be empty",
                            ));
                        }
                        if t.column.is_some() {
                            return Err(serde::de::Error::custom(format!(
                                "target {name:?}: a formula target has a name and a formula and \
                                 no column; to take a window against a column of the row, put \
                                 the subtraction in the formula"
                            )));
                        }
                        if tree.contains_call("invert") {
                            return Err(serde::de::Error::custom(format!(
                                "target {name:?}: a formula target holds an invert, which a \
                                 target does not read yet; solve it as a column with \
                                 rp.stream.with_windows and name that column in the formula"
                            )));
                        }
                        if tree.operators().iter().any(|op| op.kind.cross().is_some()) {
                            return Err(serde::de::Error::custom(format!(
                                "target {name:?}: a formula target holds a cross-group operator \
                                 (cross_mean, cross_std, cross_rank, cross_quantile, cross_min, \
                                 cross_max or cross_ref), which reads every group's row at a \
                                 stamp, and a spec learns each group apart; make the column with \
                                 rp.stream.with_windows and name it as the target"
                            )));
                        }
                        if !tree.has_forward_operator() {
                            // Name the call that makes the column: with_windows
                            // for a formula over operators looking back, Polars'
                            // with_columns for one of the row alone, which
                            // with_windows refuses in turn.
                            let make = if tree.operators().is_empty() {
                                "Polars' with_columns, since it holds no operator at all"
                            } else {
                                "rp.stream.with_windows"
                            };
                            return Err(serde::de::Error::custom(format!(
                                "target {name:?}: a formula target holds at least one operator \
                                 looking ahead ({}); a formula known at its own row is a \
                                 column: make it with {make}",
                                crate::formula::forward_heads()
                            )));
                        }
                        if tree
                            .operators()
                            .iter()
                            .any(|o| o.kind == crate::windows::OpKind::EwmProfile)
                        {
                            return Err(serde::de::Error::custom(format!(
                                "target {name:?}: a formula target holds ewm_profile, which \
                                 reads the rows before each row and is a feature, not a target; \
                                 make it a column with rp.stream.with_windows and subtract it \
                                 there"
                            )));
                        }
                        if let Some(o) = tree.operators().iter().find(|o| {
                            matches!(
                                o.kind,
                                crate::windows::OpKind::Stl | crate::windows::OpKind::Mstl
                            )
                        }) {
                            return Err(serde::de::Error::custom(format!(
                                "target {name:?}: a formula target holds {}, which \
                                 decomposes the rows before each row and is a feature, not a \
                                 target; make it a column with rp.stream.with_windows",
                                o.kind.name()
                            )));
                        }
                        defs.push(TargetDef::formula(name, tree));
                        continue;
                    }
                    let Some(column) = t.column else {
                        return Err(serde::de::Error::custom(
                            "a target table names a `column`, or a `name` and a `formula`",
                        ));
                    };
                    // An empty name would give fields called `pred_`; an
                    // empty column names no column (review 2026-09-26, D
                    // missing 5).
                    for (what, value) in [("column", Some(&column)), ("name", t.name.as_ref())] {
                        if value.is_some_and(String::is_empty) {
                            return Err(serde::de::Error::custom(format!(
                                "target {:?}: {what} must not be empty",
                                column
                            )));
                        }
                    }
                    TargetDef {
                        name: t.name.unwrap_or_else(|| column.clone()),
                        column,
                        formula: None,
                        bounds: None,
                    }
                }
            });
        }
        Ok(defs.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn json(v: &str) -> Result<Targets, String> {
        serde_json::from_str(v).map_err(|e| e.to_string())
    }

    /// A string is a plain column and writes back as the string, so a spec
    /// of plain columns keeps its bytes; a table writes back as a table, with
    /// only what it said, and a table naming its own column is the column.
    #[test]
    fn a_target_is_a_string_or_a_table_and_writes_back_as_it_was() {
        let plain = json(r#"["a", "b"]"#).unwrap();
        assert_eq!(serde_json::to_string(&plain).unwrap(), r#"["a","b"]"#);
        assert_eq!(plain.defs()[0], TargetDef::plain("a"));
        // Named apart from its column: a renamed column.
        let named = json(r#"["y", {"column": "p", "name": "price"}]"#).unwrap();
        assert_eq!(named.as_slice(), ["y", "price"], "it reads as the names");
        assert_eq!(
            named.defs()[1],
            TargetDef {
                name: "price".into(),
                column: "p".into(),
                formula: None,
                bounds: None,
            }
        );
        assert_eq!(named.defs()[1].columns(), ["p"]);
        assert!(!named.defs()[1].is_plain());
        assert_eq!(
            serde_json::to_string(&named).unwrap(),
            r#"["y",{"column":"p","name":"price"}]"#
        );
        let own = json(r#"[{"column": "p"}, {"column": "q", "name": "q"}]"#).unwrap();
        assert_eq!(serde_json::to_string(&own).unwrap(), r#"["p","q"]"#);
    }

    /// The CLI's TOML form.
    #[test]
    fn the_toml_table_form_reads_the_same() {
        #[derive(Deserialize)]
        struct Holder {
            targets: Targets,
        }
        let h: Holder =
            toml::from_str(r#"targets = ["ret_5m", { column = "p", name = "price" }]"#).unwrap();
        let want = json(r#"["ret_5m", {"column": "p", "name": "price"}]"#).unwrap();
        assert_eq!(h.targets, want);
    }

    /// A formula target: a name and task 143's tree, written back as it
    /// was read, in JSON and in TOML (docs/PLAN.md task 104). Its columns
    /// are the tree's; it reads from no column of its own.
    #[test]
    fn a_formula_target_is_a_name_and_a_tree() {
        let tree = r#"["-", ["rewm_mean", ["col", "mid"], {"half_life": "10s", "window_size": "1m"}], ["col", "mid"]]"#;
        let t = json(&format!(r#"["y", {{"name": "fwd", "formula": {tree}}}]"#)).unwrap();
        assert_eq!(t.as_slice(), ["y", "fwd"]);
        assert!(t.any_formula());
        assert_eq!(t.formula_slots(), [1]);
        let f = &t.defs()[1];
        assert!(f.is_formula() && !f.is_plain());
        assert_eq!(f.value_column(), None);
        assert_eq!(f.columns(), ["mid"]);
        assert_eq!(t.defs()[0].columns(), ["y"]);
        let written = serde_json::to_string(&t).unwrap();
        assert!(
            written
                .starts_with(r#"["y",{"name":"fwd","formula":["-",["rewm_mean",["col","mid"],{"#),
            "{written}"
        );
        assert_eq!(json(&written).unwrap(), t);
        #[derive(Deserialize)]
        struct Holder {
            targets: Targets,
        }
        let h: Holder = toml::from_str(
            r#"targets = ["y", { name = "fwd", formula = ["-", ["rewm_mean", ["col", "mid"], { half_life = "10s", window_size = "1m" }], ["col", "mid"]] }]"#,
        )
        .unwrap();
        assert_eq!(h.targets, t);
    }

    /// What a formula target may not be: nameless, a column too, or a
    /// formula known at its own row.
    #[test]
    fn a_formula_target_that_is_not_one_is_refused() {
        let fwd = r#"["rewm_mean", ["col", "mid"], {"half_life": "10s", "window_size": "1m"}]"#;
        let err = json(&format!(r#"[{{"formula": {fwd}}}]"#)).unwrap_err();
        assert!(err.contains("needs a name"), "{err}");
        let err = json(&format!(
            r#"[{{"name": "f", "column": "mid", "formula": {fwd}}}]"#
        ))
        .unwrap_err();
        assert!(err.contains("no column"), "{err}");
        let back = r#"["ewm_mean", ["col", "mid"], {"half_life": "10s"}]"#;
        let err = json(&format!(r#"[{{"name": "f", "formula": {back}}}]"#)).unwrap_err();
        assert!(err.contains("looking ahead"), "{err}");
        // A formula that looks back is a column with_windows makes; one of the
        // row alone is Polars' own with_columns, which with_windows refuses.
        // Each refusal names the call that works.
        assert!(err.contains("rp.stream.with_windows"), "{err}");
        let plain = r#"["-", ["col", "price"], ["col", "mid"]]"#;
        let err = json(&format!(r#"[{{"name": "f", "formula": {plain}}}]"#)).unwrap_err();
        assert!(err.contains("looking ahead"), "{err}");
        assert!(err.contains("with_columns"), "{err}");
        assert!(!err.contains("with_windows"), "{err}");
        let err = json(r#"[{"name": "f"}]"#).unwrap_err();
        assert!(
            err.contains("names a `column`, or a `name` and a `formula`"),
            "{err}"
        );
    }

    #[test]
    fn a_table_that_says_too_little_or_too_much_is_refused() {
        let err = json(r#"[{"column": "p", "against": "m"}]"#).unwrap_err();
        assert!(err.contains("unknown field `against`"), "{err}");
        let err = json(r#"[3]"#).unwrap_err();
        assert!(err.contains("a column name, or a table"), "{err}");
        for (table, what) in [
            (r#"{"column": "", "name": "p"}"#, "column"),
            (r#"{"column": "p", "name": ""}"#, "name"),
        ] {
            let err = json(&format!("[{table}]")).unwrap_err();
            assert!(err.contains(&format!("{what} must not be empty")), "{err}");
        }
    }

    /// Task 201: relative targets were removed. A table naming `relative_to`
    /// or `relative` -- a spec dict, the command line's TOML, a saved state
    /// -- is refused by name, saying what replaces it, where serde would
    /// have said only "unknown field".
    #[test]
    fn a_relative_target_is_refused_by_name() {
        let removed = "but relative targets were removed. Compute the target as a column \
                       before the bank reads it";
        let fwd = r#"["rewm_mean", ["col", "mid"], {"half_life": "10s", "window_size": "1m"}]"#;
        for table in [
            r#"{"column": "p", "relative_to": "mid"}"#.to_string(),
            r#"{"column": "p", "relative_to": "mid", "relative": "log_ratio"}"#.to_string(),
            r#"{"column": "p", "relative": "ratio"}"#.to_string(),
            r#"{"column": "p", "name": "r", "relative_to": "mid"}"#.to_string(),
            format!(r#"{{"name": "f", "formula": {fwd}, "relative_to": "mid"}}"#),
        ] {
            let err = json(&format!(r#"["y", {table}]"#)).unwrap_err();
            assert!(err.contains(removed), "{table}: {err}");
        }
        #[derive(Debug, Deserialize)]
        struct Holder {
            #[allow(dead_code)]
            targets: Targets,
        }
        let err = toml::from_str::<Holder>(
            r#"targets = ["ret_5m", { column = "price_5m", relative_to = "mid", relative = "log_ratio" }]"#,
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains(removed), "{err}");
        assert!(
            err.contains(&format!(
                "target \"price_5m\" sets relative_to, but relative targets were removed. \
                 {RELATIVE_REMEDY}"
            )),
            "{err}"
        );
    }

    /// A bracket is a table of a name and two end columns, and writes back
    /// as it was; one without a name, with one end, or with a column or a
    /// formula beside its ends is refused, saying what a bracket is.
    #[test]
    fn a_bracket_is_a_name_and_two_ends() {
        let t = json(r#"[{"name": "wage", "lower_bound": "lo", "upper_bound": "hi"}]"#).unwrap();
        assert_eq!(t.as_slice(), ["wage"]);
        assert_eq!(t.defs()[0], TargetDef::bracket("wage", "lo", "hi"));
        assert!(t.any_bracket() && !t.defs()[0].is_plain());
        assert_eq!(t.defs()[0].columns(), ["lo", "hi"]);
        assert_eq!(t.defs()[0].value_column(), None);
        assert!(t.defs()[0].reads_at_row("hi") && !t.defs()[0].reads_at_row("wage"));
        assert_eq!(t.values_len(), 3);
        let back = serde_json::to_string(&t).unwrap();
        assert_eq!(
            back,
            r#"[{"name":"wage","lower_bound":"lo","upper_bound":"hi"}]"#
        );
        assert_eq!(json(&back).unwrap(), t);
        // The same table in a TOML spec, beside a plain target.
        let spec: crate::Spec = toml::from_str(
            r#"
name = "m"
targets = ["y", { name = "wage", lower_bound = "lo", upper_bound = "hi" }]
features = ["x"]
half_life = 50.0
[model]
type = "tobit"
left = 0.0
"#,
        )
        .unwrap();
        assert_eq!(
            spec.targets.defs()[1],
            TargetDef::bracket("wage", "lo", "hi")
        );
        assert_eq!(spec.targets.values_len(), 4);
        for (bad, says) in [
            (
                r#"[{"lower_bound": "lo", "upper_bound": "hi"}]"#,
                "needs a name",
            ),
            (
                r#"[{"name": "w", "lower_bound": "lo"}]"#,
                "both lower_bound and upper_bound",
            ),
            (
                r#"[{"name": "w", "column": "c", "lower_bound": "lo", "upper_bound": "hi"}]"#,
                "no column or formula",
            ),
            (
                r#"[{"name": "w", "lower_bound": "", "upper_bound": "hi"}]"#,
                "must not be empty",
            ),
        ] {
            let err = json(bad).unwrap_err();
            assert!(err.contains(says), "{bad}: {err}");
        }
    }
}
