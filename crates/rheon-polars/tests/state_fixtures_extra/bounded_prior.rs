//! `bank_bounded_prior`: `ewridge` fits under `coef_min` and `coef_max`
//! beside a prior, over a noise gate that opens on some rows and not on
//! others: a parent's prior plain, in a window, under a rare `solve_every`,
//! unstandardized and on the slopes alone, and a column's prior under the
//! rare schedule.
//!
//! Schema 75's file is rheon 2.2.0's own, written by its released wheel from
//! these specs and this stream (PLAN 886), and schema 72's is 2.1.0's own,
//! written by its harness at the tag. Neither release kept a readiness for
//! such a fit, and each served one under `prior_from` whatever its error
//! inflation; one under a `coef_prior` column they withheld. The files are
//! held to rule 5's ninety-eighth exception ([`held`]), and 2.2.0's to its
//! hundred-and-fourth in two cells ([`no_prior_from_a_shut_parent`]).

use super::*;
use rheon_polars::rheon_core::ClockValue;

const G: usize = 2;
const TICKS: usize = 40;
/// The rows before the save: 24 clocks of the two groups.
const FIRST: usize = 24 * G;

/// The children under `prior_from`, served by 2.1.0 and 2.2.0 whatever their
/// noise gate.
const FROM_PARENT: [&str; 5] = ["plain", "window", "rare", "raw", "slopes"];

/// Each spec's JSON, which the script that ran 2.2.0's wheel read from here.
const SPECS: [&str; 7] = [
    r#"{"name": "parent", "model": {"type": "ewridge", "ridge": 0.05}, "targets": ["y"], "features": ["x0", "x1", "x2", "x3"], "clock": "t", "half_life": 4.0, "gap_cap": 1000.0, "weight": "w"}"#,
    r#"{"name": "plain", "model": {"type": "ewridge", "ridge": 0.05, "prior_from": "parent", "prior_weight": 1.0, "coef_min": -0.3, "coef_max": 0.4}, "targets": ["y"], "features": ["x0", "x1", "x2", "x3"], "clock": "t", "half_life": 4.0, "gap_cap": 1000.0, "weight": "w", "group": "g", "max_error_inflation": 1.2}"#,
    r#"{"name": "window", "model": {"type": "ewridge", "ridge": 0.05, "prior_from": "parent", "prior_weight": 1.0, "coef_min": -0.3, "coef_max": 0.4, "window_size": 12.0}, "targets": ["y"], "features": ["x0", "x1", "x2", "x3"], "clock": "t", "half_life": 4.0, "gap_cap": 1000.0, "weight": "w", "group": "g", "max_error_inflation": 1.2}"#,
    r#"{"name": "rare", "model": {"type": "ewridge", "ridge": 0.05, "prior_from": "parent", "prior_weight": 1.0, "coef_min": -0.3, "coef_max": 0.4, "solve_every": 5.0, "max_rows_between_solves": 1000}, "targets": ["y"], "features": ["x0", "x1", "x2", "x3"], "clock": "t", "half_life": 4.0, "gap_cap": 1000.0, "weight": "w", "group": "g", "max_error_inflation": 1.2}"#,
    r#"{"name": "raw", "model": {"type": "ewridge", "ridge": 0.05, "standardize": false, "prior_from": "parent", "prior_weight": 1.0, "coef_min": -0.3, "coef_max": 0.4}, "targets": ["y"], "features": ["x0", "x1", "x2", "x3"], "clock": "t", "half_life": 4.0, "gap_cap": 1000.0, "weight": "w", "group": "g", "max_error_inflation": 1.2}"#,
    r#"{"name": "slopes", "model": {"type": "ewridge", "ridge": 0.05, "prior_from": "parent", "prior_weight": 1.0, "prior_include_intercept": false, "coef_min": -0.3, "coef_max": 0.4}, "targets": ["y"], "features": ["x0", "x1", "x2", "x3"], "clock": "t", "half_life": 4.0, "gap_cap": 1000.0, "weight": "w", "group": "g", "max_error_inflation": 1.2}"#,
    r#"{"name": "column", "model": {"type": "ewridge", "ridge": 0.05, "coef_prior": "p_col", "prior_weight": 1.0, "coef_min": -0.3, "coef_max": 0.4, "solve_every": 5.0, "max_rows_between_solves": 1000}, "targets": ["y"], "features": ["x0", "x1", "x2", "x3"], "clock": "t", "half_life": 4.0, "gap_cap": 1000.0, "weight": "w", "group": "g", "max_error_inflation": 1.2}"#,
];

fn specs() -> Vec<Spec> {
    SPECS
        .iter()
        .map(|text| serde_json::from_str(text).unwrap_or_else(|e| panic!("{text}: {e}")))
        .collect()
}

/// Two groups, a row of each at every clock, around a pooled truth, with
/// weights over two decades: a group's Kish size crosses the gate's floor
/// back and forth.
fn frame() -> DataFrame {
    const B: [[f64; 4]; G] = [[0.4, 0.7, -0.5, 0.2], [0.1, 0.5, -0.2, 0.6]];
    let mut r = lcg(886);
    let (mut t, mut g, mut y, mut w) = (vec![], vec![], vec![], vec![]);
    let mut x: [Vec<f64>; 4] = Default::default();
    for tick in 0..TICKS {
        for (group, b) in B.iter().enumerate() {
            let row = [r(), r(), r(), r()];
            let mut target = 0.5;
            for (b, v) in b.iter().zip(row) {
                target += b * v;
            }
            target += 0.5 * r();
            let u = (r() + 1.0) * 0.5;
            t.push(tick as f64);
            g.push(group as i64);
            y.push(target);
            w.push(0.05 + 5.0 * u * u * u * u);
            for (col, v) in x.iter_mut().zip(row) {
                col.push(v);
            }
        }
    }
    let prior: Vec<Series> = (0..G * TICKS)
        .map(|_| Series::new("".into(), &[0.5, 0.4, 0.4, -0.4, 0.3]))
        .collect();
    let [x0, x1, x2, x3] = x;
    df!("t" => t, "g" => g, "x0" => x0, "x1" => x1, "x2" => x2, "x3" => x3, "y" => y, "w" => w,
        "p_col" => prior)
    .unwrap()
}

pub(crate) fn first() -> (Vec<u8>, DataFrame) {
    let df = frame();
    let mut bank = kept_bank(specs()).unwrap();
    bank.fit_predict(&df.slice(0, FIRST)).unwrap();
    (
        bank.save_bytes().unwrap(),
        df.slice(FIRST as i64, G * TICKS - FIRST),
    )
}

/// The loaded bank's `predict` of the first clock, then its `fit_predict`.
pub(crate) fn run(bytes: &[u8], input: &DataFrame) -> Ran {
    let bank = Bank::load_bytes(bytes, Some(&specs()))?;
    let head = input.slice(0, G);
    let read = DataFrame::new(G, bank.predict(&head).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let (again, mut frames) = bank_run_of(&specs(), bytes, input)?;
    frames.insert(0, ("predict".into(), read));
    Ok((again, frames))
}

pub(crate) fn kept(schema: u32, name: &str) -> bool {
    matches!(schema, 72 | 75) && name == "bank_bounded_prior"
}

/// Rule 5's hundred-and-fourth exception (PLAN 888), a cell a group: `rare`'s
/// row at clock 26 in 2.2.0's file. Its read runs the slot's next solve while
/// the parent's own gate is shut, so with no prior and no fit, and the row is
/// withheld by name where 2.2.0 served it.
fn no_prior_from_a_shut_parent(schema: u32, child: &str, clock: usize) -> bool {
    (schema, child, clock) == (75, "rare", 26)
}

/// The relaxation is one child's one clock of one file.
#[test]
fn a_shut_parent_moves_one_row_a_group_of_one_kept_file() {
    let mut moved = Vec::new();
    for (schema, set) in previous_sets() {
        for f in set.iter().filter(|f| kept(schema, f.name)) {
            for child in FROM_PARENT.into_iter().chain(["parent", "column"]) {
                // The file's rows and the same number after them.
                for clock in FIRST / G..3 * TICKS {
                    if no_prior_from_a_shut_parent(schema, child, clock) {
                        moved.push((schema, f.name, child, clock));
                    }
                }
            }
        }
    }
    assert_eq!(moved, [(75, "bank_bounded_prior", "rare", 26)]);
}

fn get<'a>(v: &'a rmpv::Value, key: &str) -> Option<&'a rmpv::Value> {
    v.as_map()?
        .iter()
        .find(|(k, _)| k.as_str() == Some(key))
        .map(|(_, v)| v)
}

/// Every `ewridge` state under a prior in the file, in file order.
fn prior_fits<'a>(v: &'a rmpv::Value, out: &mut Vec<&'a rmpv::Value>) {
    if get(v, "beta").is_some()
        && get(v, "ready").is_some()
        && get(v, "cfg")
            .and_then(|c| get(c, "prior_weight"))
            .is_some_and(|w| !w.is_nil())
    {
        out.push(v);
    }
    match v {
        rmpv::Value::Map(m) => m.iter().for_each(|(_, v)| prior_fits(v, out)),
        rmpv::Value::Array(a) => a.iter().for_each(|v| prior_fits(v, out)),
        _ => {}
    }
}

/// For each of `children` specs and each group, whether each slot of the
/// file's fit has no readiness: finite coefficients, no `edf` and no system.
fn unread_slots(bytes: &[u8], children: usize) -> Vec<Vec<Vec<bool>>> {
    let v = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
    let mut fits = Vec::new();
    prior_fits(&v, &mut fits);
    assert_eq!(fits.len(), children * G, "a fit a child and group");
    let of = |m: &rmpv::Value| -> Vec<bool> {
        let ready = get(m, "ready").unwrap();
        let list =
            |v: &rmpv::Value, k: &str| get(v, k).unwrap().as_array().cloned().unwrap_or_default();
        let finite = |v: &rmpv::Value| v.as_f64().is_some_and(f64::is_finite);
        let (edf, system_of) = (list(ready, "edf"), list(ready, "system_of"));
        list(m, "beta")
            .iter()
            .enumerate()
            .map(|(s, b)| {
                b.as_array().unwrap().iter().all(finite)
                    && !finite(&edf[s])
                    && system_of[s].as_u64() == Some(u64::MAX)
            })
            .collect()
    };
    fits.chunks(G)
        .map(|c| c.iter().map(|m| of(m)).collect())
        .collect()
}

/// [`unread_slots`] of [`SPECS`], whose fits have a slot each.
fn unread(bytes: &[u8]) -> Vec<Vec<bool>> {
    unread_slots(bytes, SPECS.len() - 1)
        .into_iter()
        .map(|c| c.into_iter().map(|s| s.contains(&true)).collect())
        .collect()
}

fn field(df: &DataFrame, spec: &str, name: &str) -> Series {
    df.column(spec)
        .unwrap()
        .struct_()
        .unwrap()
        .field_by_name(name)
        .unwrap()
}

fn served(df: &DataFrame, spec: &str) -> Vec<bool> {
    served_in(df, spec, "pred_y")
}

fn served_in(df: &DataFrame, spec: &str, name: &str) -> Vec<bool> {
    let p = field(df, spec, name);
    p.f64()
        .unwrap()
        .iter()
        .map(|v| v.is_some_and(f64::is_finite))
        .collect()
}

/// `groups(at)` of every spec at the clock `tick` after the save.
fn said_ready(bank: &Bank, tick: usize) -> DataFrame {
    let at = ClockValue::F64((FIRST / G + tick) as f64);
    let specs: Vec<usize> = (0..SPECS.len()).collect();
    bank.groups_table_at(&specs, Some(at)).unwrap()
}

/// The `ready` column of `groups`' rows of `spec`, a row a group.
fn of_spec(groups: &DataFrame, spec: &str) -> Vec<bool> {
    let names = groups.column("spec").unwrap().str().unwrap();
    let ready = groups.column("ready").unwrap().bool().unwrap();
    let rows = names.iter().zip(ready.iter());
    rows.filter(|(s, _)| *s == Some(spec))
        .map(|(_, b)| b == Some(true))
        .collect()
}

/// `bytes` with every bound taken out, of the specs and of the fits alike:
/// the same rows' sums and the same prior, read by the unbounded solve, whose
/// gate the bounded one is held to.
fn unbounded(bytes: &[u8]) -> Vec<u8> {
    fn strip(v: &mut rmpv::Value) {
        match v {
            rmpv::Value::Map(m) => {
                for (k, v) in m {
                    if matches!(k.as_str(), Some("coef_min" | "coef_max" | "constraint")) {
                        *v = rmpv::Value::Nil;
                    } else {
                        strip(v);
                    }
                }
            }
            rmpv::Value::Array(a) => a.iter_mut().for_each(strip),
            _ => {}
        }
    }
    let mut v = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
    strip(&mut v);
    let mut out = Vec::new();
    rmpv::encode::write_value(&mut out, &v).unwrap();
    rheon_polars::reseal(&out)
}

/// 2.2.0's file or 2.1.0's, fed one clock at a time through a save and a load at each.
///
/// At every clock and in every child under `prior_from`: a group whose saved
/// fit has no readiness is served, as its release served it, and one whose fit this
/// build has solved is served exactly where the same state without its bounds
/// is. The child under a `coef_prior` column is never served for want of a
/// readiness, and waits for its solve as 2.2.0 had it wait. `predict` and
/// `groups(at)` agree with `fit_predict` throughout, one chunk gives what the
/// clocks one at a time gave, rows of weight 0 leave every slot ungated, and
/// `predict` alone, which keeps no solve, serves for good.
pub(crate) fn held(f: &Fixture, what: &str) {
    let (bytes, input) = (unhex(f.state), from_ipc(f.input));
    let current = frozen::ALL.iter().find(|c| c.name == f.name).unwrap();
    assert!(
        input.equals_missing(&from_ipc(current.input)),
        "{what}: another stream"
    );
    let old = from_ipc(f.output[1].1);
    let old_read = from_ipc(f.output[0].1);
    // What the weight floor alone serves: 2.1.0 held these fits to a weight
    // of a row a coefficient, and a state of its goes on so; 2.2.0's floor,
    // on Kish's size, is met on every row here.
    let floor = |df: &DataFrame, name: &str| -> Vec<bool> {
        let w = field(df, name, "weight_sum");
        let w = w.f64().unwrap().iter();
        w.map(|w| f.schema != 72 || w.unwrap() >= 5.0).collect()
    };
    for (name, n) in FROM_PARENT
        .map(|n| (n, true))
        .into_iter()
        .chain([("column", false)])
    {
        for df in [&old, &old_read] {
            let want: Vec<bool> = floor(df, name).into_iter().map(|w| w && n).collect();
            assert_eq!(served(df, name), want, "{what}: {name}");
        }
    }
    assert!(
        unread(&bytes).iter().flatten().all(|u| *u),
        "{what}: an old fit with a readiness"
    );

    // The file's rows and the same ones again, later and at a weight of 3,
    // on which the gate opens under either release's floor and form.
    let mut later = input.clone();
    let clock = later.column("t").unwrap() + ((TICKS * G - FIRST) / G) as f64;
    later.with_column(clock).unwrap();
    let heavy = Series::new("w".into(), vec![3.0; later.height()]);
    later.with_column(heavy.into()).unwrap();
    let input = input.vstack(&later).unwrap();

    let children: Vec<&str> = FROM_PARENT.into_iter().chain(["column"]).collect();
    let bare: Vec<Spec> = SPECS
        .iter()
        .map(|t| t.replace(r#", "coef_min": -0.3, "coef_max": 0.4"#, ""))
        .map(|t| serde_json::from_str(&t).unwrap())
        .collect();
    let (again, whole) = run(&bytes, &input).unwrap_or_else(|e| panic!("{what}: {e}"));
    let (resaved, _) = run(&again, &input).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert!(resaved == again, "{what}: saved, loaded, saved");
    let whole = &whole[1].1;

    let load = |b: &[u8]| Bank::load_bytes(b, Some(&specs())).unwrap();
    let frame_of = |cols: Vec<Column>| DataFrame::new(G, cols).unwrap();
    let mut state = bytes.clone();
    let mut free = unbounded(&bytes);
    let mut spans = vec![[0usize; G]; children.len()];
    let (mut gated, mut opened) = (0, 0);
    for tick in 0..input.height() / G {
        let rows = input.slice((tick * G) as i64, G);
        let was = unread(&state);
        let mut bank = load(&state);
        let ready = said_ready(&bank, tick);
        let read = frame_of(bank.predict(&rows).unwrap());
        // Reading keeps no solve: the state is the one it was.
        assert!(
            bank.save_bytes().unwrap() == state || tick == 0,
            "{what}: {tick}"
        );
        let got = frame_of(bank.fit_predict(&rows).unwrap());
        state = bank.save_bytes().unwrap();
        let mut twin = Bank::load_bytes(&free, Some(&bare)).unwrap();
        let twin_ready = said_ready(&twin, tick);
        let unbounded = frame_of(twin.fit_predict(&rows).unwrap());
        free = twin.save_bytes().unwrap();

        for (c, name) in children.iter().enumerate() {
            let clock = FIRST / G + tick;
            let taken = no_prior_from_a_shut_parent(f.schema, name, clock);
            let what = format!("{what}: {name} at clock {clock}");
            let rows_got = served(&got, name);
            let own = served(&unbounded, name);
            let weight = floor(&got, name);
            let (said, own_said) = (of_spec(&ready, name), of_spec(&twin_ready, name));
            for g in 0..G {
                let want = if was[c][g] && *name != "column" {
                    spans[c][g] += 1;
                    weight[g]
                } else {
                    gated += usize::from(!own[g]);
                    opened += usize::from(own[g]);
                    own[g]
                };
                if taken {
                    assert!(want, "{what}, group {g}: withheld without the exception");
                    assert!(!served(&got, "parent")[g], "{what}, group {g}: parent");
                    let reason = field(&got, name, "withheld_reason");
                    let reason = reason.cast(&DataType::String).unwrap();
                    assert_eq!(
                        reason.str().unwrap().get(g),
                        Some("above_max_error_inflation"),
                        "{what}, group {g}"
                    );
                }
                assert_eq!(rows_got[g], want && !taken, "{what}, group {g}");
                // 2.1.0's in-sample ratio reads the row's own features, which
                // `groups(at)` has none of: a group it alone would withhold
                // is ready there, with bounds or without.
                let ungated = was[c][g] && *name != "column";
                let ready = if ungated { want } else { own_said[g] };
                assert_eq!(said[g], ready, "{what}, group {g}: groups(at)");
                assert!(f.schema == 72 || said[g] == want, "{what}, group {g}");
            }
            for f in ["pred_y", "withheld_reason"] {
                let at = field(&got, name, f);
                same_series(&what, &field(&read, name, f), &at, 0.0);
                let part = field(whole, name, f).slice((tick * G) as i64, G);
                same_series(&what, &part, &at, 0.0);
            }
        }
    }
    assert!(gated > 50 && opened > 25, "{what}: {gated} and {opened}");
    // The rows served whatever their gate: up to and with the one whose own
    // read runs the slot's next solve, the first after the load but where
    // the schedule is rare.
    assert_eq!(
        spans,
        [[1; G], [1; G], [3; G], [1; G], [1; G], [0; G]],
        "{what}"
    );
    // A column's prior: withheld until that solve, as 2.2.0 withheld it.
    assert_eq!(served(whole, "column")[..2 * G], [false; 2 * G], "{what}");
    assert!(!unread(&state).iter().flatten().any(|u| *u), "{what}");

    // Rows of weight 0 run no solve the model keeps: they are served, they
    // leave every slot as it came, and the rows after them are what they are
    // without them.
    let mut bank = load(&bytes);
    let mut weightless = input.slice(0, G);
    let none = Series::new("w".into(), [0.0; G]);
    weightless.with_column(none.into()).unwrap();
    for _ in 0..3 {
        let got = frame_of(bank.fit_predict(&weightless).unwrap());
        for name in FROM_PARENT {
            assert_eq!(served(&got, name), [true; G], "{what}: {name}, weight 0");
        }
        let kept = bank.save_bytes().unwrap();
        assert!(unread(&kept).iter().flatten().all(|u| *u), "{what}");
    }
    let after = DataFrame::new(input.height(), bank.fit_predict(&input).unwrap()).unwrap();
    for name in &children {
        for f in ["pred_y", "withheld_reason"] {
            same_series(
                &format!("{what}: {name} after weight 0"),
                &field(&after, name, f),
                &field(whole, name, f),
                0.0,
            );
        }
    }

    // `predict` alone, at any later clock the window still holds a row of.
    let bank = load(&bytes);
    for tick in 0..8 {
        let read = frame_of(bank.predict(&input.slice((tick * G) as i64, G)).unwrap());
        for name in FROM_PARENT {
            assert_eq!(
                served(&read, name),
                floor(&read, name),
                "{what}: {name}, {tick} on"
            );
        }
    }
}

/// No fit this build saves is taken for one of 2.2.0's, at any row of the
/// stream.
#[test]
fn no_fit_of_this_build_lacks_its_readiness() {
    let df = frame();
    let mut bank = kept_bank(specs()).unwrap();
    for tick in 0..TICKS {
        bank.fit_predict(&df.slice((tick * G) as i64, G)).unwrap();
        let bytes = bank.save_bytes().unwrap();
        assert!(!unread(&bytes).iter().flatten().any(|u| *u), "clock {tick}");
    }
}

/// `bytes` with the readiness of every fit under a prior as 2.2.0 left it.
fn without_readiness(bytes: &[u8]) -> Vec<u8> {
    fn walk(v: &mut rmpv::Value) {
        let fit = get(v, "beta").is_some()
            && get(v, "cfg")
                .and_then(|c| get(c, "prior_weight"))
                .is_some_and(|w| !w.is_nil());
        match v {
            rmpv::Value::Map(m) => {
                for (k, v) in m {
                    if !(fit && k.as_str() == Some("ready")) {
                        walk(v);
                        continue;
                    }
                    let rmpv::Value::Map(ready) = v else { panic!() };
                    for (k, v) in ready {
                        let list = match v {
                            rmpv::Value::Array(a) => a,
                            _ => continue,
                        };
                        match k.as_str() {
                            Some("edf") => list.fill(f64::NAN.into()),
                            Some("system_of") => list.fill(u64::MAX.into()),
                            Some("support") => list.iter_mut().for_each(|s| {
                                let rmpv::Value::Array(s) = s else { panic!() };
                                s.fill(f64::NAN.into());
                            }),
                            _ => list.clear(),
                        }
                    }
                }
            }
            rmpv::Value::Array(a) => a.iter_mut().for_each(walk),
            _ => {}
        }
    }
    let mut v = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
    walk(&mut v);
    let mut out = Vec::new();
    rmpv::encode::write_value(&mut out, &v).unwrap();
    rheon_polars::reseal(&out)
}

/// The readiness of every fit under a prior, in bytes, in file order.
fn readiness(bytes: &[u8]) -> Vec<Vec<u8>> {
    let v = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
    let mut fits = Vec::new();
    prior_fits(&v, &mut fits);
    fits.iter()
        .map(|m| {
            let mut out = Vec::new();
            rmpv::encode::write_value(&mut out, get(m, "ready").unwrap()).unwrap();
            out
        })
        .collect()
}

/// An old state of several slots, two targets by two ridges, goes on slot by
/// slot: each is served while it lacks a readiness, and from its next solve
/// where the same slot without bounds is. The old state is this build's with
/// its readiness taken out, which leaves the readiness 2.1.0's own file and
/// 2.2.0's hold.
#[test]
fn an_old_state_of_several_slots_is_served_slot_by_slot() {
    if regenerating() {
        return;
    }
    let blank = readiness(&without_readiness(&first().0));
    let sets = previous_sets();
    let olds = sets
        .iter()
        .flat_map(|(n, set)| set.iter().filter(|f| kept(*n, f.name)));
    let olds: Vec<_> = olds.collect();
    assert_eq!(olds.iter().map(|f| f.schema).collect::<Vec<_>>(), [72, 75]);
    for f in olds {
        let form = readiness(&unhex(f.state));
        assert_eq!(blank, form, "not the form schema {} wrote", f.schema);
    }

    let several = |text: &str| {
        // The parent hands down one fit, so it keeps its one ridge.
        text.replace(r#"0.05, "prior_from""#, r#"[0.01, 1.0], "prior_from""#)
            .replace(r#""targets": ["y"]"#, r#""targets": ["y", "z"]"#)
    };
    let texts: Vec<String> = [SPECS[0], SPECS[1], SPECS[3]].map(several).into();
    let read = |t: &String| serde_json::from_str::<Spec>(t).unwrap_or_else(|e| panic!("{t}: {e}"));
    let specs: Vec<Spec> = texts.iter().map(read).collect();
    let bare: Vec<Spec> = texts
        .iter()
        .map(|t| t.replace(r#", "coef_min": -0.3, "coef_max": 0.4"#, ""))
        .map(|t| read(&t))
        .collect();
    let mut df = frame();
    let z = df.column("x0").unwrap() * 0.3;
    let z = (&z - &(df.column("x2").unwrap() * 0.5)).unwrap();
    df.with_column(z.with_name("z".into())).unwrap();
    let mut bank = kept_bank(specs.clone()).unwrap();
    bank.fit_predict(&df.slice(0, FIRST)).unwrap();
    let mut state = without_readiness(&bank.save_bytes().unwrap());
    let mut free = unbounded(&state);
    let slots = ["pred_y__r0.01", "pred_y__r1", "pred_z__r0.01", "pred_z__r1"];
    assert_eq!(unread_slots(&state, 2), vec![vec![vec![true; 4]; G]; 2]);

    let (mut ungated, mut gated, mut opened, mut split) = (0, 0, 0, 0);
    for tick in FIRST / G..TICKS {
        let rows = df.slice((tick * G) as i64, G);
        let was = unread_slots(&state, 2);
        let step = |state: &mut Vec<u8>, specs: &[Spec]| {
            let mut bank = Bank::load_bytes(state, Some(specs)).unwrap();
            let out = DataFrame::new(G, bank.fit_predict(&rows).unwrap()).unwrap();
            *state = bank.save_bytes().unwrap();
            out
        };
        let (got, own) = (step(&mut state, &specs), step(&mut free, &bare));
        for (c, name) in ["plain", "rare"].into_iter().enumerate() {
            for (g, was) in was[c].iter().enumerate() {
                let mut row = Vec::new();
                for (s, slot) in slots.iter().enumerate() {
                    let own = served_in(&own, name, slot)[g];
                    let got = served_in(&got, name, slot)[g];
                    let what = format!("{name}.{slot} at clock {tick}, group {g}");
                    assert_eq!(got, was[s] || own, "{what}");
                    ungated += usize::from(was[s] && !own);
                    gated += usize::from(!got);
                    opened += usize::from(got && !was[s]);
                    row.push(got);
                }
                split += usize::from(row.contains(&true) && row.contains(&false));
            }
        }
    }
    // Rows of every kind, and rows that serve one slot and withhold another.
    let counts = [ungated, gated, opened, split];
    assert!(counts.iter().all(|n| *n > 10), "{counts:?}");
    assert!(
        !unread_slots(&state, 2)
            .iter()
            .flatten()
            .flatten()
            .any(|u| *u)
    );
}

/// A 2.2.0 slot with nothing for the gate to read is served until its next
/// solve. Where that solve is the row's own read, and finds the parent shut
/// and fewer rows than coefficients, it leaves no fit: the row is null, and
/// the gate names it, as it does the same row of a state this build saved.
#[test]
fn a_row_whose_read_solves_with_no_prior_and_no_fit_is_withheld_by_name() {
    let sets = crate::previous_sets();
    let set = sets.iter().find(|(schema, _)| *schema == 75).unwrap().1;
    let f = set.iter().find(|f| f.name == "bank_bounded_prior").unwrap();
    let input = from_ipc(f.input);
    let mut bank = Bank::load_bytes(&unhex(f.state), Some(&specs())).unwrap();
    let mut named = 0;
    for tick in 0..input.height() / G {
        let rows = input.slice((tick * G) as i64, G);
        let read = DataFrame::new(G, bank.predict(&rows).unwrap()).unwrap();
        let got = DataFrame::new(G, bank.fit_predict(&rows).unwrap()).unwrap();
        for name in FROM_PARENT {
            for df in [&read, &got] {
                let reason = field(df, name, "withheld_reason");
                let reason = reason.cast(&DataType::String).unwrap();
                for (g, served) in served(df, name).into_iter().enumerate() {
                    let said = reason.str().unwrap().get(g);
                    let want = (!served).then_some("above_max_error_inflation");
                    assert_eq!(said, want, "{name} at {tick}, group {g}");
                    // The solve of the rare schedule falls on the third row.
                    named += usize::from(name == "rare" && tick == 2 && !served);
                }
            }
        }
    }
    assert_eq!(named, 2 * G);
}
