//! The columns a spec reads into each row: its features, then the columns
//! a model takes after them (`glm`'s offset and exposure, docs/PLAN.md task
//! 803, and `ordinal`'s offset, task 809). Kept apart from `spec.rs` to hold that file under the repository's
//! source-size cap.

use super::{ModelKind, Spec};

impl Spec {
    /// The columns a row carries after its features, read as features are
    /// and handed to the model after them: `glm`'s `offset`, then its
    /// `exposure`; `multinomial`'s offsets, one a class; `tobit`'s `offset`,
    /// then its `left_column` and `right_column`; each where the spec names
    /// one; `ordinal`'s `offset`. Empty for every other model.
    pub fn row_extra_columns(&self) -> Vec<&str> {
        match &self.model {
            ModelKind::Glm {
                offset, exposure, ..
            } => offset.iter().chain(exposure).map(String::as_str).collect(),
            ModelKind::Multinomial(m) => m.offset.iter().flatten().map(String::as_str).collect(),
            ModelKind::Tobit(t) => t.row_extra_columns(),
            ModelKind::Ordinal(o) => o.offset.iter().map(String::as_str).collect(),
            _ => Vec::new(),
        }
    }

    /// The values a model is handed a row: its features, then
    /// [`Self::row_extra_columns`].
    pub fn row_width(&self) -> usize {
        self.features.len() + self.row_extra_columns().len()
    }

    /// The columns read into each row, in the order the model is handed
    /// them: the features, then [`Self::row_extra_columns`].
    pub fn row_columns(&self) -> impl Iterator<Item = &str> {
        self.features
            .iter()
            .map(String::as_str)
            .chain(self.row_extra_columns())
    }

    /// A row's features alone, without the columns that follow them
    /// ([`Self::row_extra_columns`]): `glm`'s offset and exposure are no
    /// regressor of the checks a stream runs on its features.
    pub fn features_of<'a>(&self, row: &'a [f64]) -> &'a [f64] {
        &row[..self.k().min(row.len())]
    }
}
