//! `quantile` judges how far the rows it learns say one thing by where each
//! was predicted and where it was learned, so a bank that holds rows for their
//! targets must hand it both, alone and as the base of online bagging.
//!
//! The oracle is the core model fed by hand: the test works out from each row's
//! own times when it is predicted, when it is learned and by which row, and
//! tells the model so through `OnlineModel`. The bank's predictions are held to
//! that, to the bit. The rows are off by what the rows held beside them are off
//! by, so a model told nothing of their places predicts otherwise, which each
//! case checks of the hand-fed model first.

use polars::prelude::*;
use rheon_core::{ClockValue, OnlineModel, Stamp, Step};
use rheon_polars::{AnyModel, Bank, Spec, build_models};

/// How long after a row its target is known under the `embargo`.
const WAIT: i64 = 20;
/// The bank's clock is moved on after each so many rows, half-way to the next.
const DRAIN_EVERY: usize = 9;

struct Rows {
    t: Vec<i64>,
    /// When each target is known.
    known: Vec<i64>,
    x: Vec<f64>,
    y: Vec<f64>,
}

/// 400 rows at whole times that tie and leave gaps, `y = x/2` and a noise most
/// of which is one draw for each `WAIT` of time, its level up by 4 from the
/// 200th on; targets known `WAIT` later, or, where `own`, at times of the rows'
/// own, out of order, a tenth of them at the row itself.
fn rows(own: bool, seed: u64) -> Rows {
    let mut s = seed;
    let mut u = move || {
        s = s
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let shared: Vec<f64> = (0..200).map(|_| 4.0 * (u() - 0.5)).collect();
    let mut r = Rows {
        t: Vec::new(),
        known: Vec::new(),
        x: Vec::new(),
        y: Vec::new(),
    };
    let mut t = 0;
    for i in 0..400 {
        t += [0, 1, 1, 1, 2, 4][(6.0 * u()) as usize];
        let late = if u() < 0.1 {
            0
        } else {
            1 + (30.0 * u()) as i64
        };
        let x = 2.0 * u() - 1.0;
        let level = if i < 200 { 0.0 } else { 4.0 };
        r.t.push(t);
        r.known.push(t + if own { late } else { WAIT });
        r.x.push(x);
        r.y.push(0.5 * x + shared[(t / WAIT) as usize] + u() + level);
    }
    r
}

/// Where the clock is moved to after the row `i`, if it is.
fn drained_to(r: &Rows, i: usize) -> Option<i64> {
    let next = r.t.get(i + 1)?;
    (i % DRAIN_EVERY == DRAIN_EVERY - 1).then_some((r.t[i] + next + 1) / 2)
}

/// Which rows' places the model fed by hand is told.
#[derive(Clone, Copy, PartialEq)]
enum Told {
    All,
    /// All but those of the rows a drain releases.
    NotDrained,
    None,
}

/// The prediction of each row, and the rows each drain released.
type Fed = (Vec<Option<f64>>, Vec<u64>);

/// A core model and the rows held for their targets, oldest first.
struct ByHand<'a, M> {
    model: M,
    r: &'a Rows,
    told: Told,
    held: Vec<usize>,
}

impl<M: OnlineModel> ByHand<'_, M> {
    /// The row `i` is learned at `now`, by a drain or by a row.
    fn learn(&mut self, i: usize, now: i64, drain: bool) {
        if self.told == Told::All || self.told == Told::NotDrained && !drain {
            let place = |t: i64| Stamp::Ns(t.into());
            self.model.hold_places(place(self.r.t[i]), place(now));
        }
        let (x, y) = ([self.r.x[i]], [Some(self.r.y[i])]);
        self.model.step_into(&x, &y, 0.0, 1.0, &mut Step::default());
    }

    /// The rows whose targets are known by `now`, in the order they were known.
    fn release(&mut self, now: i64, drain: bool) {
        let known = |i: &usize| self.r.known[*i];
        let (mut due, held): (Vec<usize>, _) = self.held.iter().partition(|i| known(i) <= now);
        due.sort_by_key(known);
        self.held = held;
        due.into_iter().for_each(|i| self.learn(i, now, drain));
    }

    /// The prediction of each row: made at its time, after what is known by
    /// then is learned. It is learned itself by the first row after it, or the
    /// first drain, at or after the time its target is known. And how many rows
    /// each drain releases.
    fn run(mut self) -> Fed {
        let (mut out, mut drained) = (Vec::new(), Vec::new());
        for i in 0..self.r.t.len() {
            let now = self.r.t[i];
            self.release(now, false);
            let pred = self.model.predict(&[self.r.x[i]], 0.0).pred[0];
            out.push(pred.is_finite().then_some(pred));
            self.held.push(i);
            if let Some(to) = drained_to(self.r, i) {
                let held = self.held.len();
                self.release(to, true);
                drained.push((held - self.held.len()) as u64);
            }
        }
        (out, drained)
    }
}

/// `spec`'s model, fed by hand.
fn by_hand(spec: &Spec, r: &Rows, told: Told) -> Fed {
    fn run<M: OnlineModel>(model: M, r: &Rows, told: Told) -> Fed {
        let held = Vec::new();
        ByHand {
            model,
            r,
            told,
            held,
        }
        .run()
    }
    match build_models(spec).unwrap().pop().unwrap().1 {
        AnyModel::Robust(m) => run(*m, r, told),
        AnyModel::OnlineBaggingRegressor(m) => run(*m, r, told),
        _ => panic!("no model of these tests"),
    }
}

/// The same of a bank of `spec`, fed the rows up to each drain at once.
fn by_bank(spec: &Spec, r: &Rows) -> Fed {
    let df = df!("t" => &r.t, "known" => &r.known, "x" => &r.x, "y" => &r.y).unwrap();
    let mut bank = Bank::new(vec![spec.clone()]).unwrap();
    let (mut out, mut drained, mut from) = (Vec::new(), Vec::new(), 0);
    for to in (1..=r.t.len()).filter(|n| n % DRAIN_EVERY == 0 || *n == r.t.len()) {
        let part = bank.fit_predict(&df.slice(from as i64, to - from)).unwrap();
        let pred = part[0].struct_().unwrap().field_by_name("pred_y").unwrap();
        out.extend(pred.f64().unwrap().iter());
        if let Some(at) = drained_to(r, to - 1) {
            drained.push(bank.drain_to(ClockValue::I64(at)).unwrap());
        }
        from = to;
    }
    (out, drained)
}

/// A spec of `model` on the clock `t`, its rows held as `delay` says. Without a
/// decay a row's age moves nothing, so the hand has none to work out.
fn spec(model: &str, delay: &str) -> Spec {
    let text = format!(
        r#"{{"name": "m", "model": {model}, "targets": ["y"], "features": ["x"],
            "clock": "t", "gap_cap": 1000.0, "half_life": "inf", "min_weight": 3.0, {delay}}}"#
    );
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{text}: {e}"))
}

const QUANTILE: &str = r#"{"type": "quantile", "quantile": 0.8, "quantile_refit_rows": 0}"#;

/// Both ways a row may wait, and three streams of rows that wait so.
fn delays() -> [(String, [Rows; 3]); 2] {
    let of = |own| [1, 2, 3].map(|seed| rows(own, seed));
    [
        (format!(r#""embargo": {WAIT}.0"#), of(false)),
        (r#""label_clock": "known""#.into(), of(true)),
    ]
}

/// How many predictions of `a` are not those of `b`, to the bit. The same rows
/// are released whatever the model is told.
fn apart((a, drained): &Fed, (b, by): &Fed) -> usize {
    assert_eq!((a.len(), drained), (b.len(), by));
    let bits = |v: &Option<f64>| v.map(f64::to_bits);
    a.iter().zip(b).filter(|(a, b)| bits(a) != bits(b)).count()
}

/// `model` predicts in a bank as it does by hand told every row's places, and
/// otherwise told none, or none of those a drain released.
fn reads_places(model: &str) {
    for (delay, streams) in delays() {
        let (spec, mut apart_by) = (spec(model, &delay), [0, 0]);
        for r in &streams {
            let want = by_hand(&spec, r, Told::All);
            for (n, less) in apart_by.iter_mut().zip([Told::None, Told::NotDrained]) {
                *n += apart(&want, &by_hand(&spec, r, less));
            }
            assert_eq!(apart(&by_bank(&spec, r), &want), 0, "{delay}");
        }
        assert!(
            apart_by.iter().all(|&n| n > 100),
            "the premise, {delay}: {apart_by:?} apart"
        );
    }
}

#[test]
fn a_bank_tells_quantile_where_its_rows_were_predicted_and_learned() {
    reads_places(QUANTILE);
}

#[test]
fn a_bank_tells_the_members_of_a_bagged_quantile() {
    let model = r#"{"type": "online_bagging_regressor", "n_models": 3, "seed": 3, "base": BASE}"#;
    reads_places(&model.replace("BASE", QUANTILE));
}

/// `huber`, the same core model under a loss that keeps no level, predicts the
/// same whatever it is told, in a bank as by hand.
#[test]
fn a_model_that_reads_no_places_is_moved_by_none() {
    for (delay, streams) in delays() {
        let spec = spec(r#"{"type": "huber", "huber_refit_rows": 0}"#, &delay);
        for r in &streams {
            let want = by_hand(&spec, r, Told::None);
            assert_eq!(apart(&by_hand(&spec, r, Told::All), &want), 0, "{delay}");
            assert_eq!(apart(&by_bank(&spec, r), &want), 0, "{delay}");
        }
    }
}
