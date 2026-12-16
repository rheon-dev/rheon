//! Every fixture's envelope: moved from `state_fixtures.rs` to keep that
//! file under the repository's size cap.

use super::*;

/// The forms schemas 71 and 72 added, held in the files (review 5, B1 and
/// D3): every current fixture is written in the envelope -- the head of its
/// kind and version first, the checksum last -- a checkpoint's stages each a
/// whole state of its own kind, and a bank's formula target's core a whole
/// window run's state; every kept file of 71 begins with its kind's old
/// magic, its bank files and window states sealed and its `refresh_time`
/// states not; and no kept file of 70 or earlier is sealed.
#[test]
fn every_current_fixture_is_written_in_the_envelope() {
    const TAIL: &[u8] = b"\xa8checksum\xc4\x08";
    let sealed = |bytes: &[u8]| {
        bytes.len() > TAIL.len() + 8
            && &bytes[bytes.len() - 8 - TAIL.len()..bytes.len() - 8] == TAIL
    };
    let kind_of = |name: &str| {
        if name == "checkpoint" {
            ("checkpoint", 1)
        } else if name.starts_with("bars") {
            ("bars", 1)
        } else if name.starts_with("refresh_time") {
            ("refresh_time", 3)
        } else if name.starts_with("merge") {
            ("merge", 1)
        } else if name.starts_with("with_windows") {
            ("windows", 16)
        } else {
            ("bank", u64::from(SCHEMA_VERSION))
        }
    };
    let mut kinds = std::collections::BTreeMap::new();
    for f in frozen::ALL {
        let bytes = unhex(f.state);
        let (kind, version) = kind_of(f.name);
        assert_eq!(
            envelope_head(&bytes),
            Some(("rheon-state".to_owned(), kind.to_owned(), version)),
            "{}",
            f.name
        );
        assert!(sealed(&bytes), "{}", f.name);
        *kinds.entry(kind).or_insert(0) += 1;
    }
    assert_eq!(
        kinds.into_iter().collect::<Vec<_>>(),
        [
            ("bank", 53),
            ("bars", 4),
            ("checkpoint", 1),
            ("merge", 6),
            ("refresh_time", 6),
            ("windows", 21)
        ]
    );
    // A checkpoint's stages, each a whole state of its kind; and the bank's
    // formula target's cores inside its bank stage, each a window run's.
    let f = frozen::ALL.iter().find(|f| f.name == "checkpoint").unwrap();
    let stages = load_checkpoint(&unhex(f.state)).unwrap();
    for (s, (kind, version)) in stages.iter().zip([
        ("refresh_time", 3),
        ("windows", 16),
        ("bank", u64::from(SCHEMA_VERSION)),
        ("merge", 1),
    ]) {
        assert_eq!(
            envelope_head(&s.state),
            Some(("rheon-state".to_owned(), kind.to_owned(), version)),
            "{}",
            s.name
        );
    }
    let f = frozen::ALL
        .iter()
        .find(|f| f.name == "bank_formula")
        .unwrap();
    let v = rmpv::decode::read_value(&mut &unhex(f.state)[..]).unwrap();
    let resolvers = v
        .as_map()
        .unwrap()
        .iter()
        .find(|(k, _)| k.as_str() == Some("resolvers"))
        .expect("the bank holds its formula target's cores")
        .1
        .clone();
    let mut cores = 0;
    for spec in resolvers.as_array().unwrap() {
        for group in spec.as_array().unwrap()[1].as_array().unwrap() {
            let core = &group.as_array().unwrap()[1];
            let bytes: Vec<u8> = match core {
                rmpv::Value::Binary(b) => b.clone(),
                rmpv::Value::Array(a) => a.iter().map(|x| x.as_u64().unwrap() as u8).collect(),
                other => panic!("a core is bytes, not {other}"),
            };
            assert_eq!(
                envelope_head(&bytes),
                Some(("rheon-state".to_owned(), "windows".to_owned(), 16))
            );
            assert!(sealed(&bytes));
            cores += 1;
        }
    }
    assert!(cores > 0, "a core held across the save");
    // The sets before 72 wrote no envelope, and only 71's were sealed; the
    // sets from 72 are in it and sealed, as the current set is.
    for (schema, set) in previous_sets() {
        for f in set {
            let bytes = unhex(f.state);
            if schema >= 72 {
                // In the envelope, a bank file at its own schema.
                let (kind, version) = kind_of(f.name);
                // A window run's state was 15 to schema 74, 16 from 75.
                let version = if kind == "bank" {
                    u64::from(schema)
                } else if kind == "windows" && schema <= 74 {
                    15
                } else {
                    version
                };
                let head = Some(("rheon-state".to_owned(), kind.to_owned(), version));
                assert_eq!(envelope_head(&bytes), head, "v{schema}/{}", f.name);
                assert!(sealed(&bytes), "v{schema}/{}", f.name);
                continue;
            }
            assert_eq!(envelope_head(&bytes), None, "v{schema}/{}", f.name);
            let want = schema == 71 && !f.name.starts_with("refresh_time");
            assert_eq!(sealed(&bytes), want, "v{schema}/{}", f.name);
        }
    }
}
