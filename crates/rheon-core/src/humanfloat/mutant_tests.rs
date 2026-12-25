//! Every helper's JSON is the tagged text, its msgpack the bare type's bytes,
//! and each reads back to the bit.

use super::*;
use serde::Deserialize;

const NAN2: u64 = 0x7ff8_0000_0000_0001;

/// Values with no JSON literal, among ordinary ones.
fn odd() -> Vec<f64> {
    vec![
        1.5,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::from_bits(NAN_BITS),
        f64::from_bits(NEG_NAN_BITS),
        f64::from_bits(NAN2),
        -0.0,
    ]
}

const ODD_JSON: &str = r#"[1.5,"inf","-inf","nan","-nan","nan:0x7ff8000000000001",-0.0]"#;

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn a_reservation_is_the_claimed_length_up_to_one_mib_of_floats() {
    assert_eq!(cautious(None), 0);
    assert_eq!(cautious(Some(3)), 3);
    assert_eq!(cautious(Some(131_072)), 131_072);
    assert_eq!(cautious(Some(131_073)), 131_072);
    assert_eq!(cautious(Some(usize::MAX)), 131_072);
}

#[test]
fn each_tag_reads_back_to_the_bit() {
    for v in odd() {
        if !v.is_finite() {
            let t = tag(v);
            assert_eq!(untagged(&t).map(f64::to_bits), Some(v.to_bits()), "{t}");
        }
    }
    assert_eq!(tag(f64::INFINITY), "inf");
    assert_eq!(tag(f64::NEG_INFINITY), "-inf");
    for bad in [
        "Inf",
        "",
        "1.5",
        "nan:0x7ff0000000000000",
        "nan:0x7ff800000000001",
        "nan:7ff8000000000001",
    ] {
        assert_eq!(untagged(bad), None, "{bad}");
    }
}

macro_rules! holder {
    ($name:ident, $module:literal, $ty:ty) => {
        #[derive(Serialize, Deserialize)]
        struct $name {
            #[serde(with = $module)]
            v: $ty,
        }
    };
}

/// A value's msgpack through a helper is the bare type's.
fn same_bytes<A: Serialize, B: Serialize>(helper: &A, bare: &B) -> Vec<u8> {
    let bytes = rmp_serde::to_vec_named(helper).unwrap();
    assert_eq!(bytes, rmp_serde::to_vec_named(bare).unwrap());
    bytes
}

#[derive(Serialize)]
struct Bare<T> {
    v: T,
}

#[test]
fn lists_of_floats_round_trip_at_every_depth() {
    holder!(One, "vec_f64_or_tag", Vec<f64>);
    holder!(Two, "vec_vec_f64_or_tag", Vec<Vec<f64>>);
    holder!(Three, "vec_vec_vec_f64_or_tag", Vec<Vec<Vec<f64>>>);
    holder!(Opt, "opt_vec_f64_or_tag", Option<Vec<f64>>);
    holder!(Opts, "vec_opt_vec_f64_or_tag", Vec<Option<Vec<f64>>>);
    holder!(
        Nested,
        "vec_opt_vec_vec_f64_or_tag",
        Vec<Option<Vec<Vec<f64>>>>
    );
    let o = odd();

    let h = One { v: o.clone() };
    let json = serde_json::to_string(&h).unwrap();
    assert_eq!(json, format!(r#"{{"v":{ODD_JSON}}}"#));
    assert_eq!(
        bits(&serde_json::from_str::<One>(&json).unwrap().v),
        bits(&o)
    );
    let b = same_bytes(&h, &Bare { v: o.clone() });
    assert_eq!(bits(&rmp_serde::from_slice::<One>(&b).unwrap().v), bits(&o));

    let v = vec![o.clone(), vec![], vec![2.0]];
    let h = Two { v: v.clone() };
    let json = serde_json::to_string(&h).unwrap();
    assert_eq!(json, format!(r#"{{"v":[{ODD_JSON},[],[2.0]]}}"#));
    let back = serde_json::from_str::<Two>(&json).unwrap().v;
    assert_eq!(back.len(), 3);
    assert_eq!(
        (bits(&back[0]), &back[1], &back[2]),
        (bits(&o), &vec![], &vec![2.0])
    );
    let b = same_bytes(&h, &Bare { v });
    assert_eq!(rmp_serde::from_slice::<Two>(&b).unwrap().v.len(), 3);

    let v = vec![vec![o.clone()], vec![], vec![vec![3.0], vec![]]];
    let h = Three { v: v.clone() };
    let json = serde_json::to_string(&h).unwrap();
    assert_eq!(json, format!(r#"{{"v":[[{ODD_JSON}],[],[[3.0],[]]]}}"#));
    let back = serde_json::from_str::<Three>(&json).unwrap().v;
    assert_eq!(back.len(), 3);
    assert_eq!(bits(&back[0][0]), bits(&o));
    assert_eq!((back[1].len(), &back[2]), (0, &v[2]));
    let b = same_bytes(&h, &Bare { v });
    assert_eq!(rmp_serde::from_slice::<Three>(&b).unwrap().v.len(), 3);

    for v in [None, Some(o.clone())] {
        let h = Opt { v: v.clone() };
        let json = serde_json::to_string(&h).unwrap();
        let want = v.as_ref().map_or("null", |_| ODD_JSON);
        assert_eq!(json, format!(r#"{{"v":{want}}}"#));
        let back = serde_json::from_str::<Opt>(&json).unwrap().v;
        assert_eq!(back.map(|b| bits(&b)), v.as_ref().map(|v| bits(v)));
        let b = same_bytes(&h, &Bare { v: v.clone() });
        let back = rmp_serde::from_slice::<Opt>(&b).unwrap().v;
        assert_eq!(back.map(|b| bits(&b)), v.as_ref().map(|v| bits(v)));
    }

    let v = vec![None, Some(o.clone()), Some(vec![])];
    let h = Opts { v: v.clone() };
    let json = serde_json::to_string(&h).unwrap();
    assert_eq!(json, format!(r#"{{"v":[null,{ODD_JSON},[]]}}"#));
    let back = serde_json::from_str::<Opts>(&json).unwrap().v;
    assert_eq!(back.len(), 3);
    assert_eq!(back[1].as_deref().map(bits), Some(bits(&o)));
    assert_eq!((&back[0], &back[2]), (&None, &Some(vec![])));
    same_bytes(&h, &Bare { v });

    let v = vec![None, Some(vec![o.clone(), vec![]]), Some(vec![])];
    let h = Nested { v: v.clone() };
    let json = serde_json::to_string(&h).unwrap();
    assert_eq!(json, format!(r#"{{"v":[null,[{ODD_JSON},[]],[]]}}"#));
    let back = serde_json::from_str::<Nested>(&json).unwrap().v;
    assert_eq!(back.len(), 3);
    assert!(back[0].is_none());
    let rows = back[1].as_ref().unwrap();
    assert_eq!(
        (rows.len(), bits(&rows[0]), rows[1].len()),
        (2, bits(&o), 0)
    );
    assert_eq!(back[2], Some(vec![]));
    let b = same_bytes(&h, &Bare { v });
    assert_eq!(rmp_serde::from_slice::<Nested>(&b).unwrap().v.len(), 3);
}

/// The single values: only a value with no literal is tagged, only in a
/// human-readable form, and an absent one is `null`.
#[test]
fn a_single_value_is_tagged_only_where_it_has_no_literal() {
    holder!(Plain, "f64_or_tag", f64);
    holder!(Opt, "opt_f64_or_tag", Option<f64>);
    for (x, want) in [
        (1.5, "1.5"),
        (f64::INFINITY, r#""inf""#),
        (f64::NEG_INFINITY, r#""-inf""#),
        (f64::from_bits(NAN_BITS), r#""nan""#),
    ] {
        let json = format!(r#"{{"v":{want}}}"#);
        assert_eq!(serde_json::to_string(&Plain { v: x }).unwrap(), json);
        assert_eq!(serde_json::to_string(&Opt { v: Some(x) }).unwrap(), json);
        assert_eq!(serde_json::to_string(&F64(x)).unwrap(), want);
        assert_eq!(serde_json::to_string(&OptF64(Some(x))).unwrap(), want);
        let back = serde_json::from_str::<Opt>(&json).unwrap().v.unwrap();
        assert_eq!(back.to_bits(), x.to_bits());
        same_bytes(&Plain { v: x }, &Bare { v: x });
        same_bytes(&Opt { v: Some(x) }, &Bare { v: Some(x) });
        assert_eq!(
            rmp_serde::to_vec(&F64(x)).unwrap(),
            rmp_serde::to_vec(&x).unwrap()
        );
        assert_eq!(
            rmp_serde::to_vec(&OptF64(Some(x))).unwrap(),
            rmp_serde::to_vec(&x).unwrap()
        );
    }
    assert_eq!(serde_json::to_string(&OptF64(None)).unwrap(), "null");
    assert_eq!(
        serde_json::to_string(&Opt { v: None }).unwrap(),
        r#"{"v":null}"#
    );
}

/// The optional nested list names what it expected, at the list and at each
/// of its elements.
#[test]
fn the_optional_nested_list_names_what_it_expected() {
    use serde::de::IntoDeserializer;
    let mut d = serde_json::Deserializer::from_str("5");
    let e = vec_opt_vec_vec_f64_or_tag::deserialize(&mut d)
        .expect_err("refused")
        .to_string();
    assert!(
        e.contains("expected a sequence of nulls or sequences of sequences of numbers or tags"),
        "{e}"
    );
    let seq: serde::de::value::SeqDeserializer<_, serde::de::value::Error> =
        serde::de::value::SeqDeserializer::new(vec![true].into_iter());
    let e = vec_opt_vec_vec_f64_or_tag::deserialize(seq)
        .expect_err("refused")
        .to_string();
    assert!(
        e.contains("expected null or a sequence of sequences of numbers or tags"),
        "{e}"
    );
}
