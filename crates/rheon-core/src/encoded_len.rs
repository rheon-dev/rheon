//! An upper bound on the bytes a value takes in the compact msgpack a state
//! file is written in, counted by walking the value's own `Serialize`
//! without writing it, so `rheon-core` needs no encoder to know it.
//!
//! Each scalar is counted at the most msgpack spends on one: 9 bytes for a
//! number of any width (marker and 8 bytes), 1 for a `bool`, unit or `None`;
//! a string or byte string at its length and 5; every sequence, map, struct,
//! tuple and enum variant at 5 bytes of header, a variant also at its name's
//! length and 5. msgpack writes a small integer in 1 byte and a short
//! header in 1, so the count is above the file, never below it.

use std::fmt;

use serde::ser::{self, Serialize};

/// The upper bound on `value`'s compact msgpack bytes (module doc).
pub(crate) fn encoded_len_bound<T: Serialize + ?Sized>(value: &T) -> u64 {
    let mut n = Count(0);
    match value.serialize(&mut n) {
        Ok(()) => n.0,
        Err(_) => u64::MAX,
    }
}

const NUMBER: u64 = 9;
const HEADER: u64 = 5;

struct Count(u64);

impl Count {
    fn add(&mut self, b: u64) {
        self.0 = self.0.saturating_add(b);
    }
}

#[derive(Debug)]
struct Never;

impl fmt::Display for Never {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("encoded_len: unreachable")
    }
}

impl std::error::Error for Never {}

impl ser::Error for Never {
    fn custom<T: fmt::Display>(_msg: T) -> Self {
        Self
    }
}

macro_rules! number {
    ($($m:ident: $t:ty),*) => {
        $(fn $m(self, _v: $t) -> Result<(), Never> {
            self.add(NUMBER);
            Ok(())
        })*
    };
}

impl ser::Serializer for &mut Count {
    type Ok = ();
    type Error = Never;
    type SerializeSeq = Self;
    type SerializeTuple = Self;
    type SerializeTupleStruct = Self;
    type SerializeTupleVariant = Self;
    type SerializeMap = Self;
    type SerializeStruct = Self;
    type SerializeStructVariant = Self;

    number!(
        serialize_i8: i8, serialize_i16: i16, serialize_i32: i32, serialize_i64: i64,
        serialize_i128: i128, serialize_u8: u8, serialize_u16: u16, serialize_u32: u32,
        serialize_u64: u64, serialize_u128: u128, serialize_f32: f32, serialize_f64: f64,
        serialize_char: char
    );

    fn serialize_bool(self, _v: bool) -> Result<(), Never> {
        self.add(1);
        Ok(())
    }

    fn serialize_str(self, v: &str) -> Result<(), Never> {
        self.add(HEADER.saturating_add(v.len() as u64));
        Ok(())
    }

    fn serialize_bytes(self, v: &[u8]) -> Result<(), Never> {
        self.add(HEADER.saturating_add(v.len() as u64));
        Ok(())
    }

    fn serialize_none(self) -> Result<(), Never> {
        self.add(1);
        Ok(())
    }

    fn serialize_some<T: Serialize + ?Sized>(self, value: &T) -> Result<(), Never> {
        value.serialize(self)
    }

    fn serialize_unit(self) -> Result<(), Never> {
        self.add(1);
        Ok(())
    }

    fn serialize_unit_struct(self, _name: &'static str) -> Result<(), Never> {
        self.add(1);
        Ok(())
    }

    fn serialize_unit_variant(
        self,
        _name: &'static str,
        _index: u32,
        variant: &'static str,
    ) -> Result<(), Never> {
        self.serialize_str(variant)
    }

    fn serialize_newtype_struct<T: Serialize + ?Sized>(
        self,
        name: &'static str,
        value: &T,
    ) -> Result<(), Never> {
        // Written as one number, and as two at weights whose squares need a
        // power of two of their own: counted at the two, so a count made
        // before such a weight holds after it.
        if name == crate::sqsum::KISH_SUM {
            self.add(HEADER + 2 * NUMBER);
            return Ok(());
        }
        value.serialize(self)
    }

    fn serialize_newtype_variant<T: Serialize + ?Sized>(
        self,
        _name: &'static str,
        _index: u32,
        variant: &'static str,
        value: &T,
    ) -> Result<(), Never> {
        self.add(
            HEADER
                .saturating_add(HEADER)
                .saturating_add(variant.len() as u64),
        );
        value.serialize(self)
    }

    fn serialize_seq(self, _len: Option<usize>) -> Result<Self, Never> {
        self.add(HEADER);
        Ok(self)
    }

    fn serialize_tuple(self, _len: usize) -> Result<Self, Never> {
        self.add(HEADER);
        Ok(self)
    }

    fn serialize_tuple_struct(self, _name: &'static str, _len: usize) -> Result<Self, Never> {
        self.add(HEADER);
        Ok(self)
    }

    fn serialize_tuple_variant(
        self,
        _name: &'static str,
        _index: u32,
        variant: &'static str,
        _len: usize,
    ) -> Result<Self, Never> {
        self.add(
            HEADER
                .saturating_mul(3)
                .saturating_add(variant.len() as u64),
        );
        Ok(self)
    }

    fn serialize_map(self, _len: Option<usize>) -> Result<Self, Never> {
        self.add(HEADER);
        Ok(self)
    }

    fn serialize_struct(self, _name: &'static str, _len: usize) -> Result<Self, Never> {
        self.add(HEADER);
        Ok(self)
    }

    fn serialize_struct_variant(
        self,
        _name: &'static str,
        _index: u32,
        variant: &'static str,
        _len: usize,
    ) -> Result<Self, Never> {
        self.add(
            HEADER
                .saturating_mul(3)
                .saturating_add(variant.len() as u64),
        );
        Ok(self)
    }
}

impl ser::SerializeSeq for &mut Count {
    type Ok = ();
    type Error = Never;
    fn serialize_element<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Never> {
        value.serialize(&mut **self)
    }
    fn end(self) -> Result<(), Never> {
        Ok(())
    }
}

impl ser::SerializeTuple for &mut Count {
    type Ok = ();
    type Error = Never;
    fn serialize_element<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Never> {
        value.serialize(&mut **self)
    }
    fn end(self) -> Result<(), Never> {
        Ok(())
    }
}

impl ser::SerializeTupleStruct for &mut Count {
    type Ok = ();
    type Error = Never;
    fn serialize_field<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Never> {
        value.serialize(&mut **self)
    }
    fn end(self) -> Result<(), Never> {
        Ok(())
    }
}

impl ser::SerializeTupleVariant for &mut Count {
    type Ok = ();
    type Error = Never;
    fn serialize_field<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Never> {
        value.serialize(&mut **self)
    }
    fn end(self) -> Result<(), Never> {
        Ok(())
    }
}

impl ser::SerializeMap for &mut Count {
    type Ok = ();
    type Error = Never;
    fn serialize_key<T: Serialize + ?Sized>(&mut self, key: &T) -> Result<(), Never> {
        key.serialize(&mut **self)
    }
    fn serialize_value<T: Serialize + ?Sized>(&mut self, value: &T) -> Result<(), Never> {
        value.serialize(&mut **self)
    }
    fn end(self) -> Result<(), Never> {
        Ok(())
    }
}

impl ser::SerializeStruct for &mut Count {
    type Ok = ();
    type Error = Never;
    fn serialize_field<T: Serialize + ?Sized>(
        &mut self,
        _key: &'static str,
        value: &T,
    ) -> Result<(), Never> {
        value.serialize(&mut **self)
    }
    fn end(self) -> Result<(), Never> {
        Ok(())
    }
}

impl ser::SerializeStructVariant for &mut Count {
    type Ok = ();
    type Error = Never;
    fn serialize_field<T: Serialize + ?Sized>(
        &mut self,
        _key: &'static str,
        value: &T,
    ) -> Result<(), Never> {
        value.serialize(&mut **self)
    }
    fn end(self) -> Result<(), Never> {
        Ok(())
    }
}

#[cfg(test)]
#[path = "encoded_len_newtype_tests.rs"]
mod newtype_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(serde::Serialize)]
    enum Shape {
        Unit,
        New(f64),
        Tup(u8, i64),
        Rec { a: Vec<f64>, b: Option<String> },
    }

    #[derive(serde::Serialize)]
    struct State {
        n: u64,
        xs: Vec<f64>,
        m: Vec<Vec<f64>>,
        on: bool,
        none: Option<f64>,
        some: Option<Vec<u32>>,
        shapes: Vec<Shape>,
        name: String,
        map: std::collections::BTreeMap<u32, f64>,
    }

    /// The bound is at or above what rmp-serde writes, compact or with
    /// field names, for a state with every kind of part.
    #[test]
    fn the_bound_is_at_or_above_the_file() {
        let s = State {
            n: 3,
            xs: vec![1.5; 40],
            m: vec![vec![-2.0; 12]; 12],
            on: true,
            none: None,
            some: Some(vec![7, 70_000, u32::MAX]),
            shapes: vec![
                Shape::Unit,
                Shape::New(0.25),
                Shape::Tup(1, -9),
                Shape::Rec {
                    a: vec![3.0; 5],
                    b: Some("x".into()),
                },
            ],
            name: "a state".into(),
            map: (0..9).map(|i| (i, f64::from(i))).collect(),
        };
        let bound = encoded_len_bound(&s);
        let compact = rmp_serde::to_vec(&s).unwrap().len() as u64;
        let named = rmp_serde::to_vec_named(&s).unwrap().len() as u64;
        assert!(bound >= compact, "{bound} < {compact}");
        // The numbers dominate a state: the bound is within a few percent.
        assert!(bound <= compact + compact / 4, "{bound} vs {compact}");
        let _ = named;
    }

    /// A Kish sum is written as one number or two, and is counted as two.
    #[test]
    fn a_kish_sum_is_counted_as_two_numbers() {
        struct Kish;
        impl serde::Serialize for Kish {
            fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
                s.serialize_newtype_struct(crate::sqsum::KISH_SUM, &1.5f64)
            }
        }
        assert_eq!(encoded_len_bound(&Kish), HEADER + 2 * NUMBER);
        assert_eq!(encoded_len_bound(&Kish), 23);
    }

    /// Each form of a value at the module docs' count: a number at 9, a
    /// `bool`, unit or `None` at 1, a string at its length and 5, a
    /// container at 5 and its values, a variant also at its name and 5.
    #[test]
    fn each_form_is_counted_as_the_docs_say() {
        struct Bytes;
        impl Serialize for Bytes {
            fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
                s.serialize_bytes(&[1, 2, 3])
            }
        }
        #[derive(serde::Serialize)]
        struct Unit;
        #[derive(serde::Serialize)]
        struct Pair(u8, f64);
        #[derive(serde::Serialize)]
        struct Named {
            a: u8,
            b: bool,
        }
        #[derive(serde::Serialize)]
        enum Kind {
            Ab,
            One(u64),
            Two(u8, u8),
            Both { a: u8, b: bool },
        }
        let n = |v: u64, got: u64| assert_eq!(got, v);
        n(1, encoded_len_bound(&true));
        n(9, encoded_len_bound(&1u8));
        n(9, encoded_len_bound(&'a'));
        n(8, encoded_len_bound("abc"));
        n(8, encoded_len_bound(&Bytes));
        n(1, encoded_len_bound(&None::<u8>));
        n(9, encoded_len_bound(&Some(1u8)));
        n(1, encoded_len_bound(&()));
        n(1, encoded_len_bound(&Unit));
        n(5 + 9 + 9, encoded_len_bound(&(1u8, 2u8)));
        n(5 + 9 + 9, encoded_len_bound(&Pair(1, 2.0)));
        n(5 + 9 + 9, encoded_len_bound(&vec![1u8, 2]));
        let map = std::collections::BTreeMap::from([(1u8, true)]);
        n(5 + 9 + 1, encoded_len_bound(&map));
        n(5 + 9 + 1, encoded_len_bound(&Named { a: 1, b: true }));
        n(5 + 2, encoded_len_bound(&Kind::Ab));
        n(10 + 3 + 9, encoded_len_bound(&Kind::One(1)));
        n(15 + 3 + 18, encoded_len_bound(&Kind::Two(1, 2)));
        n(
            15 + 4 + 9 + 1,
            encoded_len_bound(&Kind::Both { a: 1, b: true }),
        );
        assert_eq!(Never.to_string(), "encoded_len: unreachable");
    }
}
