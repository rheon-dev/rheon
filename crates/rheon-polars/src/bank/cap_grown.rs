//! A saved bank whose cap no longer holds its settings. What a group's
//! state holds is counted before a bank is built and refused past
//! `max_state_bytes`, and a later version may count more for the same
//! settings: a field was added, or a part the count left out is in it. A
//! bank saved at a cap its settings just fitted, or at the default with as
//! many targets as the default took, would then be refused before its state
//! was read. The cap is a setting of the run, not of the fit
//! ([`super::Bank::load_bytes`]), so a load raises it to the least that
//! holds the settings, and says so.

use crate::spec::Spec;
use crate::{GroupKey, StreamState};

/// What a spec's saved states ask of its cap.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Need {
    /// The least cap of a model's own that holds each tree counted at fewer
    /// bytes when it was saved, 0 where there is none.
    model: u64,
    /// The least `max_state_bytes` that takes a state an earlier try of the
    /// load found past the spec's, 0 where none was.
    group: u64,
}

/// Each spec's [`Need`], with what earlier tries found in `floors`.
pub(super) fn needs(states: &[Vec<(GroupKey, StreamState)>], floors: &[u64]) -> Vec<Need> {
    states
        .iter()
        .enumerate()
        .map(|(si, groups)| {
            let models = groups.iter().flat_map(|(_, st)| &st.models);
            let model = models.filter_map(rheon_core::State::outgrown_bytes).max();
            Need {
                model: model.unwrap_or(0),
                group: floors.get(si).copied().unwrap_or(0),
            }
        })
        .collect()
}

/// `floors` with spec `si`'s at `need`.
pub(super) fn floor(floors: &mut Vec<u64>, si: usize, need: u64) {
    if floors.len() <= si {
        floors.resize(si + 1, 0);
    }
    floors[si] = need;
}

/// Whether a spec's cap is short of its [`Need`].
pub(super) fn any_short(specs: &[Spec], needs: &[Need]) -> bool {
    specs.iter().zip(needs).any(|(s, n)| !n.met(s))
}

impl Need {
    fn met(&self, spec: &Spec) -> bool {
        self.model <= model_cap(spec) && self.group <= spec.state_cap()
    }
}

/// The cap for a group whose saved rows are past what `spec`'s leaves them:
/// `need`, which takes the state as saved, and at least the spec's own with
/// its settings' bytes on top. However few of them the version that saved it
/// counted, the rows to come keep the room they had.
pub(super) fn with_room(spec: &Spec, need: u64) -> u64 {
    let settings = spec.counter().map_or(0, |c| c.settings);
    need.max(spec.state_cap().saturating_add(settings))
}

/// Whether `spec` runs under the cap its file gave, or the default both
/// left: a cap the caller gave in its place is the caller's to raise.
pub(super) fn own(spec: &Spec, file: &Spec) -> bool {
    spec.state_cap_given() == file.state_cap_given()
}

/// The cap a spec's models run under.
pub(super) fn model_cap(spec: &Spec) -> u64 {
    spec.model_run_cap().unwrap_or_else(|| spec.state_cap())
}

/// The specs of a load with each cap that no longer holds its spec's
/// settings, or its saved states (`needs`), raised to the least that does,
/// and what each is told. `None` where nothing is raised, and where a
/// refusal is of something else, or of a cap the caller gave in place of the
/// file's: that one is the caller's to raise.
pub(super) fn raised(
    specs: &[Spec],
    file: &[Spec],
    needs: &[Need],
) -> Option<(Vec<Spec>, Vec<String>)> {
    #[cfg(test)]
    ASKED.set(ASKED.get() + 1);
    let mut out = specs.to_vec();
    let mut notices = Vec::new();
    for ((spec, saved), &need) in out.iter_mut().zip(file).zip(needs) {
        let own = own(spec, saved);
        let need = if own { need } else { Need::default() };
        if holds(spec, need).is_ok() {
            continue;
        }
        if !own {
            return None;
        }
        let was = spec.state_cap();
        let least = least_cap(spec, was, need)?;
        *spec = under(spec, least);
        notices.push(format!(
            "spec {:?}: this version counts more bytes for this state than the one that saved it \
             did, and max_state_bytes of {was} does not hold it, so the bank goes on under \
             {least}. Give max_state_bytes to set another.",
            spec.name
        ));
    }
    (!notices.is_empty()).then_some((out, notices))
}

/// Whether `spec` passes its checks, and its models' cap holds `need`: the
/// refusal where not, empty where the cap alone is short.
fn holds(spec: &Spec, need: Need) -> Result<(), String> {
    #[cfg(test)]
    TRIED.set(TRIED.get() + 1);
    let mut spec = spec.clone();
    spec.check()?;
    if !need.met(&spec) {
        return Err(String::new());
    }
    Ok(())
}

/// `spec` with a group's cap at `cap`, in the key it was given in.
fn under(spec: &Spec, cap: u64) -> Spec {
    let mut s = spec.clone();
    if s.model.model_max_state_bytes().is_some()
        && let Some(slot) = s.model.model_max_state_bytes_mut()
    {
        *slot = Some(cap);
    } else {
        s.max_state_bytes = Some(cap);
    }
    s
}

/// The least cap above `was` under which `spec` passes its checks and holds
/// `need`: doubled until it does, then halved in between. `None` where a
/// refusal on the way is not of the cap, so no cap is its cure.
fn least_cap(spec: &Spec, was: u64, need: Need) -> Option<u64> {
    let (mut low, mut high) = (was, was);
    loop {
        high = high.checked_mul(2)?;
        match holds(&under(spec, high), need) {
            Ok(()) => break,
            Err(why) if why.is_empty() || why.contains("past max_state_bytes") => low = high,
            Err(_) => return None,
        }
    }
    while high - low > 1 {
        let mid = low + (high - low) / 2;
        if holds(&under(spec, mid), need).is_ok() {
            high = mid;
        } else {
            low = mid;
        }
    }
    Some(high)
}

#[cfg(test)]
thread_local! {
    /// The times this thread asked which caps to raise.
    pub(super) static ASKED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// The caps this thread tried a spec under.
    pub(super) static TRIED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
mod tests {
    use super::super::BankFile;
    use super::*;
    use crate::Bank;
    use polars::prelude::*;

    fn spec(cap: &str, model: &str) -> Spec {
        serde_json::from_str(&format!(
            r#"{{"name": "s", "model": {{"type": "expectile", "expectile": 0.9{model}}},
                "targets": ["y"], "features": ["x"], "half_life": 10.0{cap}}}"#
        ))
        .unwrap()
    }

    fn capped(cap: u64) -> Spec {
        spec(&format!(r#", "max_state_bytes": {cap}"#), "")
    }

    fn least() -> u64 {
        let l = least_cap(&capped(1), 1, Need::default()).unwrap();
        assert!(capped(l).check().is_ok());
        assert!(capped(l - 1).check().is_err());
        l
    }

    /// A cap that holds the settings is left; one a byte short is raised to
    /// the least that does, and said.
    #[test]
    fn a_cap_the_count_outgrew_is_raised_to_the_least_that_holds_the_settings() {
        let l = least();
        assert!(raised(&[capped(l)], &[capped(l)], &[Need::default()]).is_none());
        for was in [l - 1, l / 2, l / 5] {
            let (specs, notices) =
                raised(&[capped(was)], &[capped(was)], &[Need::default()]).unwrap();
            assert_eq!(specs, [capped(l)], "{was}");
            assert_eq!(notices.len(), 1);
            assert!(
                notices[0].contains(&format!("max_state_bytes of {was} does not"))
                    && notices[0].contains(&format!("goes on under {l}.")),
                "{notices:?}"
            );
        }
        // Beside a spec that fits, which stays as it is.
        let both = [capped(l + 7), capped(l - 1)];
        let (specs, notices) = raised(&both, &both, &[Need::default(); 2]).unwrap();
        assert_eq!(specs, [capped(l + 7), capped(l)]);
        assert_eq!(notices.len(), 1);
    }

    /// A cap the caller gave in place of the file's is the caller's, and a
    /// refusal of something else is no cap's to cure.
    #[test]
    fn another_cap_and_another_refusal_are_left_to_the_check() {
        let l = least();
        assert!(raised(&[capped(l - 1)], &[capped(l)], &[Need::default()]).is_none());
        let bad = spec("", r#", "ridge": -1.0"#);
        assert!(
            raised(
                std::slice::from_ref(&bad),
                std::slice::from_ref(&bad),
                &[Need::default()]
            )
            .is_none()
        );
        let both = spec(
            &format!(r#", "max_state_bytes": {}"#, l - 1),
            r#", "ridge": -1.0"#,
        );
        assert!(
            raised(
                std::slice::from_ref(&both),
                std::slice::from_ref(&both),
                &[Need::default()]
            )
            .is_none()
        );
    }

    /// The cap is raised in the key it was given in, and a default one on
    /// the spec.
    #[test]
    fn the_cap_is_raised_in_its_own_key() {
        let inside = spec("", r#", "max_state_bytes": 1"#);
        let s = under(&inside, 9);
        assert_eq!(s.model.model_max_state_bytes(), Some(9));
        assert_eq!(s.max_state_bytes, None);
        let s = under(&spec("", ""), 9);
        assert_eq!((s.max_state_bytes, s.state_cap()), (Some(9), 9));
    }

    /// A file whose cap is under what its settings now count, as a release
    /// that counted less saved it: it loads, goes on as under a wide cap,
    /// and re-saves as a file that loads without a word.
    #[test]
    fn a_saved_bank_at_an_outgrown_cap_loads_and_goes_on() {
        let l = least();
        let df = df!(
            "x" => (0..30).map(|i| f64::from(i % 7)).collect::<Vec<_>>(),
            "y" => (0..30).map(|i| f64::from(i % 5) + 0.5).collect::<Vec<_>>()
        )
        .unwrap();
        let mut bank = Bank::new(vec![capped(l)]).unwrap();
        bank.fit_predict(&df).unwrap();
        let bytes = bank.save_bytes().unwrap();
        let mut file: BankFile = rmp_serde::from_slice(&bytes).unwrap();
        file.specs[0].max_state_bytes = Some(l - 1);
        let old = crate::reseal(&rmp_serde::to_vec_named(&file).unwrap());
        let mut back = Bank::load_bytes(&old, None).unwrap();
        assert!(
            back.take_notices()
                .iter()
                .any(|n| n.contains("goes on under"))
        );
        assert_eq!(back.specs()[0].max_state_bytes, Some(l));
        let mut again = Bank::load_bytes(&back.save_bytes().unwrap(), None).unwrap();
        assert!(
            !again
                .take_notices()
                .iter()
                .any(|n| n.contains("goes on under"))
        );
        assert_eq!(
            back.fit_predict(&df).unwrap(),
            bank.fit_predict(&df).unwrap()
        );
        // With the file's own specs given, alike; with a smaller cap given,
        // the cap's refusal.
        assert!(Bank::load_bytes(&old, Some(&[capped(l - 1)])).is_ok());
        let e = Bank::load_bytes(&old, Some(&[capped(l - 2)]))
            .err()
            .unwrap();
        assert!(e.contains("past max_state_bytes"), "{e}");
    }

    fn rows() -> DataFrame {
        let x = |s: f64| move |i: u32| (f64::from(i) * s).fract() * 2.0 - 1.0;
        let (a, b) = (x(0.618_033_988_75), x(0.754_877_666_25));
        df!(
            "t" => (0..900).map(f64::from).collect::<Vec<_>>(),
            "x" => (0..900).map(a).collect::<Vec<_>>(),
            "z" => (0..900).map(b).collect::<Vec<_>>(),
            "y" => (0..900).map(|i| f64::from(a(i) > 0.0) + 0.1 * b(i)).collect::<Vec<_>>()
        )
        .unwrap()
    }

    /// `bytes` as `schema` wrote it, with `cap` its spec's and, for a model
    /// that keeps one, its state's.
    fn saved_at(bytes: &[u8], schema: u32, cap: u64) -> Vec<u8> {
        crate::checksum::crafted(bytes, |v| {
            fn walk(v: &mut rmpv::Value, schema: u32, cap: u64) {
                match v {
                    rmpv::Value::Map(m) => {
                        for (k, v) in m {
                            match k.as_str() {
                                Some("schema_version" | "version") => *v = schema.into(),
                                Some("max_state_bytes") if v.is_u64() => *v = cap.into(),
                                _ => walk(v, schema, cap),
                            }
                        }
                    }
                    rmpv::Value::Array(a) => a.iter_mut().for_each(|v| walk(v, schema, cap)),
                    _ => {}
                }
            }
            walk(v, schema, cap);
        })
    }

    fn raises(bank: &mut Bank) -> usize {
        let told = bank.take_notices();
        told.iter().filter(|n| n.contains("goes on under")).count()
    }

    /// A tree grown to its cap at a schema that counted a leaf at fewer
    /// bytes: it loads whole under the least cap that holds it, goes on, and
    /// re-saves as a file that loads without a word. At the cap that holds
    /// it, nothing is raised; at this schema, no version saved it.
    #[test]
    fn a_tree_grown_to_a_cap_the_count_outgrew_loads_whole() {
        for kind in ["hoeffding_tree_regressor", "hoeffding_tree_classifier"] {
            let y = if kind.ends_with("classifier") {
                r#", "classes": ["a", "b"]"#
            } else {
                ""
            };
            let spec: Spec = serde_json::from_str(&format!(
                r#"{{"name": "s", "model": {{"type": "{kind}"{y}, "grace_period": 50}},
                    "targets": ["y"], "features": ["x", "z"], "max_state_bytes": 262144}}"#
            ))
            .unwrap();
            let mut df = rows();
            if kind.ends_with("classifier") {
                let y: Vec<&str> = (0..900)
                    .map(|i| (f64::from(i) * 0.618_033_988_75).fract() > 0.5)
                    .map(|up| if up { "a" } else { "b" })
                    .collect();
                df.with_column(Series::new("y".into(), y).into()).unwrap();
            }
            let mut bank = Bank::new(vec![spec]).unwrap();
            bank.fit_predict(&df).unwrap();
            let bytes = bank.save_bytes().unwrap();
            let file: BankFile = rmp_serde::from_slice(&bytes).unwrap();
            let mut st = file.states[0][0].1.models[0].clone();
            st.schema_version = 72;
            let need = st.outgrown_bytes().unwrap();

            let mut whole = Bank::load_bytes(&saved_at(&bytes, 72, need), None).unwrap();
            assert_eq!(raises(&mut whole), 0, "{kind}");
            let mut back = Bank::load_bytes(&saved_at(&bytes, 72, need - 1), None).unwrap();
            assert_eq!(raises(&mut back), 1, "{kind}");
            assert_eq!(back.specs()[0].max_state_bytes, Some(need));
            let again = back.save_bytes().unwrap();
            assert_eq!(raises(&mut Bank::load_bytes(&again, None).unwrap()), 0);
            assert_eq!(
                back.fit_predict(&df).unwrap(),
                whole.fit_predict(&df).unwrap()
            );
            assert!(
                Bank::load_bytes(
                    &saved_at(&bytes, rheon_core::SCHEMA_VERSION, need - 1),
                    None
                )
                .is_err()
            );
        }
    }

    /// Rows a group holds past what its cap leaves them now: the cap is
    /// raised where an earlier version saved them, and the state refused,
    /// naming the least cap that takes it, where this one did, or under a
    /// cap the caller gave.
    #[test]
    fn held_rows_past_what_the_cap_leaves_raise_it() {
        let spec: Spec = serde_json::from_str(
            r#"{"name": "s", "model": {"type": "ewridge"}, "targets": ["y"],
                "features": ["x", "z"], "clock": "t", "gap_cap": 10.0, "half_life": 50.0,
                "embargo": 20.0, "emit_calibration": true, "emit_robust_se": true, "max_state_bytes": 262144}"#,
        )
        .unwrap();
        let mut bank = Bank::new(vec![spec]).unwrap();
        let df = rows();
        bank.fit_predict(&df.slice(0, 600)).unwrap();
        let bytes = bank.save_bytes().unwrap();
        let now = rheon_core::SCHEMA_VERSION;
        let need = crate::Stream::restore(&bank.specs()[0], &{
            let f: BankFile = rmp_serde::from_slice(&bytes).unwrap();
            f.states[0][0].1.clone()
        })
        .unwrap()
        .counter_bytes()
            + bank.specs()[0]
                .counter()
                .map_or(0, |c| c.settings + c.allotments);
        let load = |schema, cap| Bank::load_bytes(&saved_at(&bytes, schema, cap), None);
        for schema in [now - 1, now] {
            assert_eq!(raises(&mut load(schema, need).unwrap()), 0);
        }
        let refusal = |e: Result<Bank, String>| e.err().unwrap();
        let e = refusal(load(now, need - 1));
        assert!(e.contains(&format!("at least {need}")), "{e}");
        let mut back = load(now - 1, need - 1).unwrap();
        assert_eq!(raises(&mut back), 1);
        // What this version counts for the settings is on top of the cap, so
        // the rows to come keep the room they had.
        let settings = bank.specs()[0].counter().unwrap().settings;
        assert!(settings > 0);
        let cap = back.specs()[0].max_state_bytes;
        assert_eq!(cap, Some(need - 1 + settings));
        let mut other = bank.specs()[0].clone();
        other.max_state_bytes = Some(need - 2);
        let e = refusal(Bank::load_bytes(
            &saved_at(&bytes, now - 1, need - 1),
            Some(&[other]),
        ));
        assert!(e.contains(&format!("at least {need}")), "{e}");
        let mut wide = load(now, 262_144).unwrap();
        let next = df.slice(600, 1);
        assert_eq!(
            back.fit_predict(&next).unwrap(),
            wide.fit_predict(&next).unwrap()
        );
    }
}
