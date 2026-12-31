//! What a `quantile` state of an older schema goes on with ([`older_level`]).

use rmpv::Value;

use super::*;
use crate::Stamp;

const TAU: f64 = 0.9;
const ROWS: usize = 600;

fn model() -> Robust {
    Robust::new(RobustCfg {
        n_features: 1,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(100.0),
        loss: RobustLoss::Quantile { tau: TAU },
        ridge: 1e-6,
        standardize: false,
        min_weight: 0.0,
        solve_every: 0.0,
        max_rows_between_solves: 1,
        solve_share: None,
        quantile_eps: 0.2,
        huber_scale: HuberScale::Mad,
        huber_scale_decay: None,
        feature_sets: Vec::new(),
        ridge_scale: false,
        emit_scale: false,
        refit_rows: 0,
        mad_anchor: true,
        min_weight_holds_learning: false,
        refit_clock: None,
        max_state_bytes: None,
        norm: HuberNorm::Huber,
    })
    .unwrap()
}

/// Row `i`: off by under 1, but for three in ten past the first hundred, which
/// are off by some 10^4 below. Eight are predicted at one place and learned
/// together a unit on.
fn step(m: &mut Robust, i: usize) -> f64 {
    let u = |k: usize| ((i * k) % 1009) as f64 / 1009.0;
    let x = u(37);
    let e = if i >= 100 && i * 7 % 10 < 3 {
        -1e4 * (1.0 + u(23))
    } else {
        u(59) - 0.5
    };
    let at = (i / 8) as i128;
    m.hold_places(Stamp::Ns(at), Stamp::Ns(at + 1));
    m.step(&[x], &[Some(x + e)], 1.0, 1.0).pred[0]
}

/// The state's file, its map of `model` given to `edit`, read back.
fn rewritten(s: &State, schema: u32, edit: impl FnOnce(&mut Value)) -> State {
    let bytes = rmp_serde::to_vec_named(s).unwrap();
    let mut v = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
    *field(&mut v, "schema_version") = schema.into();
    edit(field(field(&mut v, "model"), "Robust"));
    let mut bytes = Vec::new();
    rmpv::encode::write_value(&mut bytes, &v).unwrap();
    rmp_serde::from_slice(&bytes).unwrap()
}

fn field<'a>(v: &'a mut Value, key: &str) -> &'a mut Value {
    let Value::Map(m) = v else { panic!("{key}") };
    let at = m.iter_mut().find(|(k, _)| k.as_str() == Some(key));
    &mut at.unwrap_or_else(|| panic!("no {key}")).1
}

fn without(v: &mut Value, key: &str) {
    field(v, key);
    let Value::Map(m) = v else { unreachable!() };
    m.retain(|(k, _)| k.as_str() != Some(key));
}

/// `s` as 2.3.0 wrote it, at schema 76: one bet on two cells, and neither where
/// a block of rows stands nor what is past the buckets.
fn at_76(s: &State) -> State {
    rewritten(s, 76, |robust| {
        let Value::Array(stores) = field(robust, "level") else {
            panic!("no stores")
        };
        for store in stores {
            without(field(store, "sketch"), "under");
            without(field(store, "sketch"), "over");
            without(store, "blocks");
            let mut bet = field(field(store, "bets"), "two").clone();
            without(&mut bet, "over");
            without(&mut bet, "alike");
            without(store, "bets");
            let Value::Map(m) = store else { unreachable!() };
            m.push(("bet".into(), bet));
        }
    })
}

/// `s` as 2.2.0 wrote it, at schema 75: the sizes of the residuals for the
/// scale and no store.
fn at_75(s: &State) -> State {
    let mut s = s.clone();
    let crate::ModelState::Robust(r) = &mut s.model else {
        unreachable!()
    };
    r.mad = mad_sketches(HuberScale::Mad, r.cfg.mad_anchor, 1);
    r.iqr.clear();
    r.level.clear();
    r.wband.clear();
    r.vsq.clear();
    rewritten(&s, 75, |_| ())
}

/// The bets and the block of a store no row has been scored in.
fn begun_again(m: &Robust) -> bool {
    let new = LevelStore::new(1).but_where_it_is_read();
    let (_, bets, blocks) = m.level[0].but_where_it_is_read();
    (bets, blocks) == (new.1, new.2)
}

/// Whether the store of `m` says it knows where its lower tenth is, the
/// quantile the bet's third cell is cut at.
fn knows_the_mirrored(m: &Robust) -> bool {
    m.level[0].knows(1.0 - TAU)
}

/// A state of 77 goes on with its bet, and is the model it was saved from to the
/// bit. One of 76 keeps its rows, so it serves the next row as that model does,
/// and its bet begins again; what it holds past its buckets it was not saved
/// with, and it does not take the last of them for a value it knows. One of 75
/// has no rows' residuals to keep, and its bet begins there.
#[test]
fn a_bet_goes_on_from_77_and_begins_again_from_76_and_75() {
    let mut own = model();
    for i in 0..ROWS {
        step(&mut own, i);
    }
    let s = own.state();
    let mut of_77 = Robust::restore(&s).unwrap();
    let mut of_76 = Robust::restore(&at_76(&s)).unwrap();
    let mut of_75 = Robust::restore(&at_75(&s)).unwrap();

    assert!(!begun_again(&own), "the premise: a bet in progress");
    assert!(!begun_again(&of_77));
    assert!(begun_again(&of_76));
    assert!(begun_again(&of_75));

    let held = |m: &Robust| m.level[0].held();
    assert!(held(&own) > 100.0);
    assert_eq!(held(&of_77).to_bits(), held(&own).to_bits());
    assert_eq!(held(&of_76).to_bits(), held(&own).to_bits());
    assert_eq!(held(&of_75), 0.0);

    assert!(!knows_the_mirrored(&own), "the premise: it is past them");
    assert!(!knows_the_mirrored(&of_77));
    assert!(!knows_the_mirrored(&of_76));

    let bet = |m: &Robust| m.level[0].bets_held()[0];
    for i in ROWS..ROWS + 100 {
        let want = step(&mut own, i);
        assert_eq!(step(&mut of_77, i).to_bits(), want.to_bits(), "{i}");
        let got = step(&mut of_76, i);
        if i == ROWS {
            assert_eq!(got.to_bits(), want.to_bits());
        }
        step(&mut of_75, i);
        // Theirs is of the rows since they were loaded.
        if i == ROWS + 7 {
            for m in [&of_76, &of_75] {
                assert!(bet(m) > 0.0 && bet(m) <= 8.0, "{}", bet(m));
            }
        }
    }
    let now = |m: &Robust| rmp_serde::to_vec_named(&m.state()).unwrap();
    assert!(now(&of_77) == now(&own));
}

/// Only a state of 75 or earlier may lack its stores: 2.3.0, which wrote 76,
/// saved them, so one of 76 without is damaged and is refused.
#[test]
fn a_state_of_76_without_its_stores_is_refused() {
    let mut own = model();
    for i in 0..ROWS {
        step(&mut own, i);
    }
    let older = at_75(&own.state());
    assert!(Robust::restore(&older).is_ok());
    let at = |schema| rewritten(&own.state(), schema, |robust| without(robust, "level"));
    for schema in [76, 77] {
        let refused = Robust::restore(&at(schema)).unwrap_err().to_string();
        assert!(
            refused.contains("the residuals it saved for its level"),
            "{schema}: {refused}"
        );
    }
}
