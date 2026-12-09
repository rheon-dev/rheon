//! Arrow IPC files read record batch by record batch, with no query engine
//! between the file and the library: what the research measured fastest and
//! leanest (docs/GBDT-ADAPTER.md §4.1, option D).
//!
//! Polars' streaming engine reads ahead of its consumer by many row groups
//! or files (`POLARS_ROW_GROUP_PREFETCH_SIZE`, `POLARS_MAX_CONCURRENT_SCANS`;
//! on 10 million rows of 50 features `collect_batches` held 2.1 GB at once,
//! and on a 1 GB source all of it, task 242). This reader holds one record
//! batch, and the build's reader thread a few more.
//!
//! Each file's columns are found by name, in the [`Layout`]'s order, and
//! converted where a library needs it, as the Python layer's plan converts a
//! polars frame's: a Boolean feature to `UInt8`, a dictionary column (how
//! polars writes a `pl.Enum`) to its codes in the Enum's categories, the
//! label and weight to `Float64`, a margin of one number a row to `Float64`
//! (a list of them is taken as it is). A dictionary that is the Enum's
//! categories in order, as polars writes one, hands over its keys as they
//! are.

use std::collections::HashMap;
use std::fs::File;
use std::io::BufReader;
use std::path::PathBuf;

use polars_arrow::array::{
    Array, BooleanArray, DictionaryArray, DictionaryKey, PrimitiveArray, Utf8Array, Utf8ViewArray,
};
use polars_arrow::bitmap::Bitmap;
use polars_arrow::datatypes::{ArrowDataType, IntegerType};
use polars_arrow::io::ipc::read::{FileReader, read_file_metadata};

use super::frames::{Frame, Frames, MarginArray, Num, column_name};
use super::{GbdtError, Kind, Layout};

/// Arrow IPC files, read in order, the columns of [`Layout`] taken from each.
pub struct IpcFrames {
    files: Vec<PathBuf>,
    layout: Layout,
    /// Each feature's Enum categories, for a dictionary column.
    categories: Vec<Option<Vec<String>>>,
}

impl IpcFrames {
    /// `categories[j]` is feature `j`'s Enum categories when it is one.
    pub fn new(
        files: Vec<PathBuf>,
        layout: Layout,
        categories: Vec<Option<Vec<String>>>,
    ) -> Result<Self, GbdtError> {
        if files.is_empty() {
            return Err(GbdtError::msg(
                "rheon.polars._gbdt: no Arrow IPC files were given. Pass at least one file.",
            ));
        }
        if categories.len() != layout.names.len() {
            return Err(GbdtError::msg(
                "rheon.polars._gbdt: internal: the native engine was not given a category list per feature, \
                 which is a defect in rheon. Open an issue at https://github.com/rheon-dev/rheon/issues with this message.",
            ));
        }
        Ok(Self {
            files,
            layout,
            categories,
        })
    }

    fn names(&self) -> Vec<&str> {
        (0..self.layout.width())
            .map(|j| column_name(&self.layout, j))
            .collect()
    }
}

impl Frames for IpcFrames {
    fn pass(&mut self, out: &mut dyn FnMut(Frame) -> bool) -> Result<(), GbdtError> {
        let names: Vec<String> = self.names().into_iter().map(String::from).collect();
        for path in &self.files {
            let shown = path.display();
            let file = File::open(path).map_err(|e| unreadable(&shown, &e))?;
            let mut file = BufReader::new(file);
            let meta = read_file_metadata(&mut file).map_err(|e| unreadable(&shown, &e))?;
            let mut at = Vec::with_capacity(names.len());
            for name in &names {
                match meta.schema.index_of(name) {
                    Some(i) => at.push(i),
                    None => {
                        return Err(GbdtError::msg(format!(
                            "rheon.polars._gbdt: {shown} has no column `{name}`, which the call reads. Pass \
                             files that each hold every column the call names."
                        )));
                    }
                }
            }
            let mut projection = at.clone();
            projection.sort_unstable();
            // Where each column of the layout sits among the projected ones.
            let order: Vec<usize> = at
                .iter()
                .map(|i| projection.binary_search(i).expect("projected"))
                .collect();
            let maps = self.dictionary_maps();
            for batch in FileReader::new(file, meta, Some(projection), None) {
                let batch = batch.map_err(|e| unreadable(&shown, &e))?;
                let n = batch.height();
                let arrays = batch.into_arrays();
                let cols = order
                    .iter()
                    .enumerate()
                    .map(|(j, &k)| self.convert(arrays[k].as_ref(), j, &maps))
                    .collect::<Result<Vec<_>, _>>()?;
                if !out(Frame::Cols { n, cols }) {
                    return Ok(());
                }
            }
        }
        Ok(())
    }
}

type Codes = HashMap<String, u32>;

impl IpcFrames {
    fn dictionary_maps(&self) -> Vec<Option<Codes>> {
        self.categories
            .iter()
            .map(|c| {
                c.as_ref().map(|cats| {
                    cats.iter()
                        .enumerate()
                        .map(|(i, s)| (s.clone(), i as u32))
                        .collect()
                })
            })
            .collect()
    }

    /// Column `j` of the layout as the libraries read it.
    fn convert(
        &self,
        a: &dyn Array,
        j: usize,
        maps: &[Option<Codes>],
    ) -> Result<Box<dyn Array>, GbdtError> {
        let p = self.layout.names.len();
        let name = column_name(&self.layout, j);
        if Some(j) == self.layout.margin_at() {
            // The margin: a list of numbers as it is, its values read as
            // float64 where they are taken; a number as `Float64`.
            if Num::of(a).is_none() && MarginArray::of(a).is_some() {
                return Ok(a.to_boxed());
            }
            if let Some(num) = Num::of(a) {
                return Ok(num.to_f64().boxed());
            }
            return Err(not_read(name, a.dtype()));
        }
        if j >= p {
            // The label or the weight, as Float64.
            if matches!(Num::of(a), Some(Num::F64(_))) {
                return Ok(a.to_boxed());
            }
            if let Some(num) = Num::of(a) {
                return Ok(num.to_f64().boxed());
            }
            if let Some(b) = a.as_any().downcast_ref::<BooleanArray>() {
                let v: Vec<f64> = b.values().iter().map(|x| f64::from(u8::from(x))).collect();
                return Ok(PrimitiveArray::from_vec(v)
                    .with_validity(b.validity().cloned())
                    .boxed());
            }
            return Err(not_read(name, a.dtype()));
        }
        if let Some(b) = a.as_any().downcast_ref::<BooleanArray>() {
            let v: Vec<u8> = b.values().iter().map(u8::from).collect();
            return Ok(PrimitiveArray::from_vec(v)
                .with_validity(b.validity().cloned())
                .boxed());
        }
        if let ArrowDataType::Dictionary(key, _, _) = a.dtype() {
            let (Some(codes), Some(cats), Kind::Category { .. }) =
                (&maps[j], &self.categories[j], self.layout.kinds[j])
            else {
                return Err(not_read(name, a.dtype()));
            };
            return match key {
                IntegerType::Int8 => dict::<i8>(a, name, codes, cats),
                IntegerType::Int16 => dict::<i16>(a, name, codes, cats),
                IntegerType::Int32 => dict::<i32>(a, name, codes, cats),
                IntegerType::Int64 => dict::<i64>(a, name, codes, cats),
                IntegerType::UInt8 => dict::<u8>(a, name, codes, cats),
                IntegerType::UInt16 => dict::<u16>(a, name, codes, cats),
                IntegerType::UInt32 => dict::<u32>(a, name, codes, cats),
                IntegerType::UInt64 => dict::<u64>(a, name, codes, cats),
                _ => Err(not_read(name, a.dtype())),
            };
        }
        if Num::of(a).is_some() {
            return Ok(a.to_boxed());
        }
        Err(not_read(name, a.dtype()))
    }
}

fn not_read(name: &str, dtype: &ArrowDataType) -> GbdtError {
    GbdtError::WrongType(format!(
        "rheon.polars._gbdt: column `{name}` is {dtype:?} in the Arrow IPC file, which is not a column the \
         libraries read. Write it as a number, a Boolean or an Enum column."
    ))
}

/// An Arrow IPC file that could not be read, named by its path.
fn unreadable(shown: &impl std::fmt::Display, e: &impl std::fmt::Display) -> GbdtError {
    GbdtError::msg(format!(
        "rheon.polars._gbdt: {shown} could not be read as an Arrow IPC file ({e}). Pass files that \
         rheon.polars._gbdt can read, written as Arrow IPC."
    ))
}

/// A dictionary column's codes in the Enum's categories: its keys as they
/// are when its dictionary is the categories in order, otherwise each
/// dictionary value looked up.
fn dict<K: DictionaryKey>(
    a: &dyn Array,
    name: &str,
    codes: &Codes,
    cats: &[String],
) -> Result<Box<dyn Array>, GbdtError> {
    let d = a
        .as_any()
        .downcast_ref::<DictionaryArray<K>>()
        .expect("a dictionary array of its key type");
    // A null among the dictionary's values is a null wherever a key points
    // at it, as Arrow defines a dictionary's value: read past its validity,
    // it was the text "" (review 2026-12-05, IMP-22). Polars writes none, but
    // another writer may.
    let values: Vec<Option<String>> =
        dictionary_strings(d.values().as_ref()).ok_or_else(|| not_read(name, a.dtype()))?;
    if values.len() <= cats.len()
        && values
            .iter()
            .zip(cats)
            .all(|(v, c)| v.as_deref() == Some(c.as_str()))
    {
        return Ok(d.keys().clone().boxed());
    }
    let mut lookup: Vec<Option<u32>> = Vec::with_capacity(values.len());
    for v in &values {
        let Some(v) = v else {
            lookup.push(None);
            continue;
        };
        match codes.get(v) {
            Some(&c) => lookup.push(Some(c)),
            None => {
                return Err(GbdtError::msg(format!(
                    "rheon.polars._gbdt: column `{name}` holds {v:?}, which is not one of its Enum's \
                     categories. Write the column with the Enum the call was given, or add {v:?} \
                     to its categories."
                )));
            }
        }
    }
    let keys = d.keys();
    let at = |k: K| -> Option<Option<u32>> {
        let at: Option<usize> = k.try_into().ok();
        at.and_then(|at| lookup.get(at)).copied()
    };
    let mapped: Vec<u32> = keys
        .values()
        .iter()
        .zip(0..)
        .map(|(&k, i)| match at(k) {
            Some(Some(c)) if keys.is_valid(i) => c,
            _ => 0,
        })
        .collect();
    let validity = if lookup.iter().any(Option::is_none) {
        let valid = keys
            .values()
            .iter()
            .zip(0..)
            .map(|(&k, i)| keys.is_valid(i) && at(k) != Some(None));
        Some(Bitmap::from_iter(valid))
    } else {
        keys.validity().cloned()
    };
    Ok(PrimitiveArray::from_vec(mapped)
        .with_validity(validity)
        .boxed())
}

/// A dictionary's values as text, a null value as `None`.
fn dictionary_strings(values: &dyn Array) -> Option<Vec<Option<String>>> {
    let any = values.as_any();
    if let Some(v) = any.downcast_ref::<Utf8ViewArray>() {
        return Some(v.iter().map(|s| s.map(String::from)).collect());
    }
    if let Some(v) = any.downcast_ref::<Utf8Array<i32>>() {
        return Some(v.iter().map(|s| s.map(String::from)).collect());
    }
    if let Some(v) = any.downcast_ref::<Utf8Array<i64>>() {
        return Some(v.iter().map(|s| s.map(String::from)).collect());
    }
    None
}

#[cfg(test)]
mod dict_tests {
    use super::*;
    use polars_arrow::bitmap::MutableBitmap;
    use polars_arrow::datatypes::ArrowDataType as Dt;

    fn values(v: &[Option<&str>]) -> Box<dyn Array> {
        Utf8Array::<i32>::from(v).boxed()
    }

    fn dict_of(keys: &[u8], valid: Option<&[bool]>, vals: &[Option<&str>]) -> Box<dyn Array> {
        let mut k = PrimitiveArray::<u8>::from_vec(keys.to_vec());
        if let Some(valid) = valid {
            let mut b = MutableBitmap::new();
            valid.iter().for_each(|&v| b.push(v));
            k = k.with_validity(Some(b.into()));
        }
        DictionaryArray::<u8>::try_from_keys(k, values(vals), false)
            .unwrap()
            .boxed()
    }

    fn cats(c: &[&str]) -> (Codes, Vec<String>) {
        let names: Vec<String> = c.iter().map(|s| (*s).to_string()).collect();
        let codes = names.iter().cloned().zip(0u32..).collect();
        (codes, names)
    }

    /// A dictionary that is the categories' prefix hands its keys over as
    /// they are (their own type, nulls kept); one with a value past the
    /// categories is refused by name, though every value before it is a
    /// category; one in another order is read through its codes.
    #[test]
    fn a_dictionary_is_read_in_the_categories_codes() {
        let (codes, names) = cats(&["a", "b", "c"]);
        // The categories' own prefix: the keys, in their own type.
        let a = dict_of(&[0, 1, 1, 0], None, &[Some("a"), Some("b")]);
        let out = dict::<u8>(a.as_ref(), "f", &codes, &names).unwrap();
        assert_eq!(out.dtype(), &Dt::UInt8);
        let out = out.as_any().downcast_ref::<PrimitiveArray<u8>>().unwrap();
        assert_eq!(out.values().as_slice(), [0, 1, 1, 0]);
        // More values than categories: the extra one is no category.
        let (codes2, names2) = cats(&["a", "b"]);
        let a = dict_of(&[0, 1], None, &[Some("a"), Some("b"), Some("c")]);
        let e = dict::<u8>(a.as_ref(), "f", &codes2, &names2)
            .unwrap_err()
            .to_string();
        assert!(
            e.contains("not one of its Enum's categories") && e.contains("\"c\""),
            "{e}"
        );
        // Another order: through the codes, as `UInt32`.
        let a = dict_of(&[0, 1, 1, 0], None, &[Some("b"), Some("a")]);
        let out = dict::<u8>(a.as_ref(), "f", &codes, &names).unwrap();
        assert_eq!(out.dtype(), &Dt::UInt32);
        let out = out.as_any().downcast_ref::<PrimitiveArray<u32>>().unwrap();
        assert_eq!(out.values().as_slice(), [1, 0, 0, 1]);
    }

    /// A null key reads code 0 whatever its slot holds, and stays null; a
    /// null among the dictionary's values is a null where a key points at it.
    #[test]
    fn a_null_key_reads_code_zero_and_stays_null() {
        let (codes, names) = cats(&["a", "b", "c"]);
        // Values out of the categories' order, a null key over slot 1.
        let a = dict_of(
            &[0, 1, 1, 0],
            Some(&[true, true, false, true]),
            &[Some("c"), Some("b")],
        );
        let out = dict::<u8>(a.as_ref(), "f", &codes, &names).unwrap();
        let out = out.as_any().downcast_ref::<PrimitiveArray<u32>>().unwrap();
        assert_eq!(out.values().as_slice(), [2, 1, 0, 2]);
        assert!(!out.is_valid(2));
        assert!(out.is_valid(0) && out.is_valid(1) && out.is_valid(3));
        // A null value: the key that points at it is null, the rest are not.
        let a = dict_of(&[0, 1, 0], None, &[None, Some("b")]);
        let out = dict::<u8>(a.as_ref(), "f", &codes, &names).unwrap();
        let out = out.as_any().downcast_ref::<PrimitiveArray<u32>>().unwrap();
        assert_eq!(out.values().as_slice(), [0, 1, 0]);
        assert_eq!(
            (out.is_valid(0), out.is_valid(1), out.is_valid(2)),
            (false, true, false)
        );
    }
}
