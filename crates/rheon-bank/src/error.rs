//! The crate's one error type.

use polars::prelude::PolarsError;

/// What kind of refusal an [`Error`] is, for a caller that branches on it.
/// The message says the rest: what was wrong, and what to do instead.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ErrorKind {
    /// A column a spec reads is not in the batch. The message lists the
    /// columns the batch has.
    ColumnNotFound,
    /// A column or a value of a type its role cannot read, such as text
    /// where a spec reads a number.
    WrongType,
    /// Columns or masks of different lengths, or list offsets that do not
    /// fit their values.
    Shape,
    /// A name given twice: two columns of a batch, or a spec named like an
    /// input column, whose output would replace it.
    Duplicate,
    /// A spec's JSON that does not parse, or a spec the bank refuses.
    Spec,
    /// State bytes that are not a bank this build loads, or whose specs are
    /// not the ones expected.
    State,
    /// An argument out of range: a spec index, or a thread count.
    Argument,
    /// The bank refused the call, as the Python `ModelBank` raises
    /// `ValueError`: a clock running backwards, a negative weight, a bank a
    /// refused chunk left unable to go on, and the like.
    Refused,
    /// The filesystem's own error, reading or writing a state file or a
    /// checkpoint: a folder that is not there, a file it cannot write. The
    /// message names the path. A failed save leaves the old file as it was.
    Io,
}

/// A refusal, with the message the Python package gives for the same one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    kind: ErrorKind,
    message: String,
}

impl Error {
    pub(crate) fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }

    /// What kind of refusal this is.
    #[must_use]
    pub fn kind(&self) -> ErrorKind {
        self.kind
    }

    /// The message alone, as [`std::fmt::Display`] writes it.
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }

    /// A bank's error as the Python package raises it: the message of a
    /// missing column and of a duplicate name without the `not found: ` and
    /// `duplicate: ` Polars puts in front, every other message whole.
    pub(crate) fn from_polars(e: &PolarsError) -> Self {
        match e {
            PolarsError::ColumnNotFound(msg) => Self::new(ErrorKind::ColumnNotFound, msg.as_ref()),
            PolarsError::Duplicate(msg) => Self::new(ErrorKind::Duplicate, msg.as_ref()),
            PolarsError::ShapeMismatch(msg) => Self::new(ErrorKind::Shape, msg.as_ref()),
            _ if rheon_polars::is_wrong_type(e) => Self::new(ErrorKind::WrongType, e.to_string()),
            _ => Self::new(ErrorKind::Refused, e.to_string()),
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Error {}
