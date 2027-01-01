use super::super::{Hold, TargetSpread, YoungSpreads};
use super::*;

fn lcg(state: &mut u64) -> f64 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*state >> 11) as f64 / (1u64 << 53) as f64
}

/// Near-normal draws: twelve uniforms, less six.
fn normal(state: &mut u64) -> f64 {
    (0..12).map(|_| lcg(state)).sum::<f64>() - 6.0
}

/// One target's spread as a tube learns it, and the plain recursion's.
#[derive(Clone)]
struct Tube {
    spread: TargetSpread,
    young: YoungSpreads,
    repeats: Repeats,
    plain: TargetSpread,
}

impl Tube {
    fn new() -> Self {
        Self {
            spread: TargetSpread::new(1),
            young: YoungSpreads::default(),
            repeats: Repeats::default(),
            plain: TargetSpread::new(1),
        }
    }

    fn row(&mut self, y: Option<f64>, lam: f64, w: f64) {
        self.spread.learn(
            0,
            y,
            lam,
            w,
            Hold::usual(&mut self.young, &mut self.repeats),
        );
        self.plain.update(0, y, lam, w);
    }

    /// The spread over the plain one, as standard deviations.
    fn ratio(&self) -> f64 {
        self.spread.band(0, 1.0) / self.plain.band(0, 1.0)
    }

    /// Whether the next row, far out at weight 1 and no decay, is held.
    fn holds(&self) -> bool {
        let mut far = Self {
            plain: self.spread.clone(),
            ..self.clone()
        };
        far.row(Some(1e6), 1.0, 1.0);
        far.ratio() < 0.5
    }
}

/// The weight is its definition, rebuilt from the whole history at every row:
/// that of each row whose value is the one of the last row that carried the
/// target at a weight above 0, aged by every decay since. Over irregular steps
/// and weights, null targets, rows of weight 0 and runs of one value.
#[test]
fn the_weight_is_that_of_the_rows_that_repeat() {
    let (mut t, mut s) = (Tube::new(), 5u64);
    let (mut seen, mut last): (Vec<f64>, _) = (Vec::new(), None);
    let mut others = 0;
    for i in 0..400 {
        let y = (i % 7 != 3).then(|| (3.0 * lcg(&mut s)).floor());
        let w = if i % 11 == 4 { 0.0 } else { 0.5 + lcg(&mut s) };
        let lam = 0.5f64.powf(2.0 * lcg(&mut s) / 20.0);
        t.row(y, lam, w);
        seen.iter_mut().for_each(|c| *c *= lam);
        if let Some(y) = y.filter(|_| w > 0.0) {
            if last == Some(y) {
                seen.push(w);
            } else {
                others += 1;
            }
            last = Some(y);
        }
        let (got, want) = (t.repeats.0[0], seen.iter().sum::<f64>());
        assert!((got.weight - want).abs() < 1e-9, "row {i}: {got:?} {want}");
        assert_eq!(last, Some(got.last), "row {i}");
    }
    assert!(seen.len() > 50 && others > 100);
}

/// Both steps give the weight as it stood before the row, which is the one of
/// the rows a far target is held to.
#[test]
fn a_step_gives_the_weight_before_it() {
    let mut r = Repeat {
        last: 2.0,
        weight: 3.0,
    };
    assert_eq!((r.learn(2.0, 0.5, 1.0), r.weight), (3.0, 2.5));
    assert_eq!((r.learn(1.0, 0.5, 1.0), r.weight), (2.5, 1.25));
    assert_eq!((r.age(0.5), r.weight, r.last), (1.25, 0.625, 1.0));
}

/// What decayed to under the normal floats is 0, and the state is short again;
/// the least normal one stays.
#[test]
fn a_weight_that_decayed_away_is_none() {
    let least = f64::MIN_POSITIVE;
    for (weight, left) in [(2.0 * least, least), (1.9 * least, 0.0), (0.0, 0.0)] {
        let was = Repeat { last: 1.0, weight };
        let (mut a, mut b) = (was, was);
        a.age(0.5);
        b.learn(2.0, 0.5, 1.0);
        assert_eq!((a.weight, b.weight), (left, left), "{weight}");
        assert_eq!(Vec::from(a).len(), if left > 0.0 { 2 } else { 1 });
    }
}

/// The majority's two sides: at as many rows that repeat as rows that do not
/// a far row is held, and at one more it is believed whole. The same at
/// weights whose sums round, where a tie is one to a part in a billion.
#[test]
fn a_far_row_is_held_until_most_rows_repeat() {
    for w in [1.0, 0.1, 0.3] {
        // Values in pairs: the second of each repeats.
        let mut t = Tube::new();
        let mut s = 9;
        for _ in 0..50 {
            let y = normal(&mut s);
            t.row(Some(y), 1.0, w);
            t.row(Some(y), 1.0, w);
        }
        let half = 0.5 * t.spread.0[0].n_eff();
        assert!((t.repeats.0[0].weight - half).abs() < 1e-12 && t.young.is_empty());
        assert_eq!(t.ratio(), 1.0, "nothing far yet");
        assert!(t.holds(), "{w}: a tie");
        t.row(Some(t.repeats.0[0].last), 1.0, w);
        assert!(!t.holds(), "{w}: one more");
        t.row(Some(normal(&mut s)), 1.0, w);
        assert!(t.holds(), "{w}: and a tie again");
    }
    for (over, mostly) in [(0.9e-9, false), (1.1e-9, true), (-0.01, false)] {
        let repeats = 50.0 * (1.0 + over);
        assert_eq!(mostly_repeat(repeats, 100.0), mostly, "{over}");
    }
}

/// A target that holds one value on most of its rows keeps the plain spread,
/// at random and in runs, where the clamp took it towards 0.
#[test]
fn a_target_that_mostly_repeats_keeps_its_spread() {
    for (half_life, off) in [(1.5f64, 0.1), (5.0, 0.05), (10.0, 0.1), (30.0, 0.02)] {
        let (mut t, mut s, mut ratios) = (Tube::new(), 68, Vec::new());
        for i in 0..6_000 {
            let y = normal(&mut s);
            let y = if lcg(&mut s) < off { y } else { 0.0 };
            t.row(Some(y), 0.5f64.powf(1.0 / half_life), 1.0);
            if i >= 1_000 {
                ratios.push(t.ratio());
            }
        }
        ratios.sort_by(f64::total_cmp);
        let (low, middle) = (ratios[ratios.len() / 20], ratios[ratios.len() / 2]);
        assert!(
            low > 0.9 && (middle - 1.0).abs() < 1e-9,
            "{half_life}: {low} {middle}"
        );
    }
}

/// What the count does not cover: uneven weights. One heavy row off the value
/// outweighs the rows that repeat, the clamp comes back, and the next rows off
/// the value are held: the spread reads narrow on one row in ten at log-normal
/// weights of spread 2, and on none at equal weights, with 70% of rows at 0.
#[test]
fn uneven_weights_bring_the_clamp_back() {
    let narrow = |sigma: f64| {
        let (mut t, mut s, mut n) = (Tube::new(), 70, 0);
        for i in 0..40_000 {
            let (y, w) = (2.0 + normal(&mut s), (sigma * normal(&mut s)).exp());
            let y = if lcg(&mut s) < 0.3 { y } else { 0.0 };
            t.row(Some(y), 0.5f64.powf(0.1), w);
            n += usize::from(i >= 1_000 && t.ratio() < 0.9);
        }
        n as f64 / 39_000.0
    };
    let (even, one, two) = (narrow(0.0), narrow(1.0), narrow(2.0));
    assert_eq!(even, 0.0);
    assert!(one > 0.001 && one < 0.02, "{one}");
    assert!(two > 0.05 && two < 0.2, "{two}");
}

/// Young rows that mostly repeat are not read again from their median, which
/// is the value they repeat: the spread stays as it was learned.
#[test]
fn young_rows_that_mostly_repeat_keep_their_spread() {
    for (repeats, kept) in [(true, true), (false, false)] {
        let (mut t, mut s) = (Tube::new(), 4);
        for i in 0..25 {
            let small = if repeats { 0.0 } else { 1e-3 * normal(&mut s) };
            t.row(Some(if i % 8 == 5 { 1.0 } else { small }), 1.0, 1.0);
        }
        assert!(t.young.is_empty());
        assert_eq!(t.ratio() == 1.0, kept, "{}", t.ratio());
    }
}

/// A row without the target, or of weight 0, is not the row before: the next
/// is compared with the last one learned. At no decay it changes nothing.
#[test]
fn a_row_that_teaches_nothing_is_not_the_row_before() {
    let mut t = Tube::new();
    t.row(Some(2.0), 1.0, 1.0);
    let was = t.repeats.clone();
    for (y, w) in [(None, 1.0), (Some(7.0), 0.0), (Some(f64::NAN), 1.0)] {
        t.row(y, 1.0, w);
        assert_eq!(t.repeats, was);
    }
    t.row(Some(2.0), 1.0, 1.0);
    assert_eq!((t.repeats.0[0].last, t.repeats.0[0].weight), (2.0, 1.0));
    t.row(None, 0.5, 1.0);
    t.row(Some(-3.0), 0.5, 1.0);
    assert_eq!((t.repeats.0[0].last, t.repeats.0[0].weight), (-3.0, 0.25));
}

/// The first row that teaches any target starts the count, for all of them:
/// one without a row yet holds neither number. A row that teaches nothing
/// starts none.
#[test]
fn the_first_row_that_teaches_starts_the_count() {
    let mut spread = TargetSpread::new(3);
    let (mut young, mut repeats) = (YoungSpreads::default(), Repeats::default());
    for (j, y, w) in [
        (0, None, 1.0),
        (1, Some(1.0), 0.0),
        (2, Some(f64::NAN), 1.0),
    ] {
        spread.learn(j, y, 1.0, w, Hold::usual(&mut young, &mut repeats));
        assert!(repeats.is_empty(), "{j}");
    }
    let saved = |r: &Repeats| r.0.iter().map(|r| Vec::from(*r)).collect::<Vec<_>>();
    for want in [vec![Some(4.0)], vec![Some(4.0), Some(1.0)]] {
        spread.learn(
            1,
            Some(4.0),
            1.0,
            1.0,
            Hold::usual(&mut young, &mut repeats),
        );
        assert_eq!(saved(&repeats), [vec![], want, vec![]]);
    }
}

/// Two counts are equal where they would be saved alike: by their last value
/// and the weight of the rows that repeat, and with none yet, equal too.
#[test]
fn two_counts_are_equal_where_they_are_saved_alike() {
    let of = |last, weight| Repeat { last, weight };
    let none = of(f64::NAN, 0.0);
    let all = [none, of(1.0, 0.0), of(2.0, 0.0), of(1.0, 3.0), of(1.0, 4.0)];
    for (i, a) in all.iter().enumerate() {
        for (j, b) in all.iter().enumerate() {
            assert_eq!(a == b, i == j, "{a:?} {b:?}");
        }
    }
}

/// Rows mostly repeat where those that do have more than half the weight by
/// more than a rounding: no row at all is no majority, nor is half of them.
#[test]
fn no_rows_and_half_of_the_rows_are_no_majority() {
    for (repeats, memory, mostly) in [
        (0.0, 0.0, false),
        (1.0, 2.0, false),
        (1.0 + 1e-10, 2.0, false),
        (1.0 + 1e-8, 2.0, true),
        (2.0, 2.0, true),
    ] {
        assert_eq!(mostly_repeat(repeats, memory), mostly, "{repeats} {memory}");
    }
}

/// A saved count loads as it was: nothing for a target with no row yet, the
/// last value alone where none repeats, and the weight of those that do. A
/// count of the wrong width, or that no stream writes, is refused.
#[test]
fn a_count_loads_as_it_was_saved() {
    let of = |last, weight| Repeat { last, weight };
    let all = Repeats(vec![of(f64::NAN, 0.0), of(0.25, 0.0), of(0.25, 2.0)]);
    let bytes = rmp_serde::to_vec_named(&all).unwrap();
    let (last, weight) = ([0xcb, 0x3f, 0xd0], [0xcb, 0x40, 0x00]);
    let want = [
        &[0x93, 0x90, 0x91][..],
        &last,
        &[0; 6],
        &[0x92],
        &last,
        &[0; 6],
        &weight,
        &[0; 6],
    ];
    assert_eq!(bytes, want.concat());
    for r in [&all, &Repeats::default()] {
        let again: Repeats = rmp_serde::from_slice(&rmp_serde::to_vec_named(r).unwrap()).unwrap();
        assert!(again == *r && again.fits(3));
    }
    assert!(!all.fits(2) && !all.fits(4) && Repeats::default().fits(0));
    let (inf, nan) = (f64::INFINITY, f64::NAN);
    for saved in [
        vec![Some(inf)],
        vec![Some(nan)],
        vec![None],
        vec![Some(1.0), None],
        vec![None, Some(1.0)],
        vec![Some(1.0), Some(0.0)],
        vec![Some(1.0), Some(-1.0)],
        vec![Some(1.0), Some(nan)],
        vec![Some(1.0), Some(inf)],
        vec![Some(-inf), Some(1.0)],
        vec![Some(1.0); 3],
    ] {
        let got = Repeats(vec![saved.clone().into()]);
        assert!(!got.fits(1), "{saved:?}");
    }
}

/// What a state has yet to write of the count: both numbers for a target
/// before its first row, the weight of one that has not repeated, and the
/// field's name with them where there is none.
#[test]
fn the_bytes_yet_to_write_are_counted() {
    let len = |r: &Repeats| rmp_serde::to_vec_named(r).unwrap().len() as u64;
    let name = rmp_serde::to_vec("repeats").unwrap().len() as u64;
    let mut r = Repeats::start(2);
    let mut full = r.clone();
    for j in [0, 0, 1, 1] {
        full.of(j).unwrap().learn(1.5, 1.0, 1.0);
    }
    let unheld = |r: &Repeats| r.unheld_bytes(2, "repeats");
    assert!(unheld(&Repeats::default()) >= len(&full) + name);
    assert_eq!(unheld(&r), len(&full) - len(&r));
    assert_eq!(unheld(&r), 36);
    r.of(0).unwrap().learn(1.5, 1.0, 1.0);
    assert_eq!(unheld(&r), 27);
    r.of(0).unwrap().learn(1.5, 1.0, 1.0);
    assert_eq!(unheld(&r), 18);
    assert_eq!(unheld(&full), 0);
}
