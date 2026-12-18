//! A saved delayed conformal spec keeps the fixed step (docs/PLAN.md task
//! 603): `conformal_rate` absent is 0.05, the form a bank saved before the
//! builders wrote `"auto"` holds.
use super::*;
use rheon_codec::BankFiles;

/// A bank saved before the builders wrote `conformal_rate = "auto"` holds
/// its delayed conformal specs with no rate, and loads at the fixed 0.05,
/// as it was saved (docs/PLAN.md task 603): `bank_label_clock` in every set
/// that has it, the current one and each kept schema's, whose
/// continuations the fixture tests then hold to the bit. A spec given
/// `"auto"`, as the builders now write it, reads the rows waiting.
#[test]
fn a_saved_delayed_spec_keeps_the_fixed_conformal_step() {
    let mut seen = 0;
    let sets =
        std::iter::once(frozen::current::ALL).chain(previous_sets().into_iter().map(|(_, s)| s));
    for set in sets {
        for f in set.iter().filter(|f| f.name == "bank_label_clock") {
            let bank = Bank::load_bytes(&unhex(f.state), None).unwrap();
            for s in bank.specs().iter().filter(|s| s.conformal.is_some()) {
                assert!(
                    s.label_clock.is_some(),
                    "schema {}: {} is delayed",
                    f.schema,
                    s.name
                );
                assert!(
                    s.conformal_rate.is_none(),
                    "schema {}: {}",
                    f.schema,
                    s.name
                );
                assert!(!s.conformal_rate_auto(), "schema {}: {}", f.schema, s.name);
                assert_eq!(s.conformal_rate_or_default(), 0.05);
                seen += 1;
            }
        }
    }
    assert!(seen >= 2, "{seen} saved delayed conformal specs read");
    let mut spec = label_specs().remove(0);
    spec.conformal_rate = Some(serde_json::from_str("\"auto\"").unwrap());
    assert!(spec.conformal_rate_auto());
}
