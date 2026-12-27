//! The drift flag and the alternate's race against their definitions, and
//! their error rates under the null on simulated streams (PLAN 735).

use super::*;
use crate::cluster::SplitMix64;

/// At least the rows any watch here is given.
const ROWS: u64 = 30_000;

/// The flag's definition written longhand over the row history: the rows
/// kept start where the fall side last forgot; the fall's earlier part is
/// the prefix of them whose lower bound is the running maximum, and once the
/// rows after it are below it by the bound, the rows up to it are forgotten;
/// the rise's earlier part is the prefix whose upper bound is the running
/// minimum, and the flag compares the rows after it with those before.
fn flags_longhand(rows: &[(f64, f64)], delta: f64) -> Vec<bool> {
    let half = 0.5 * -libm::log(delta);
    let sums = |a: usize, b: usize| {
        let (mut w, mut w2, mut s) = (0.0, 0.0, 0.0);
        for &(e, wt) in &rows[a..b] {
            w += wt;
            w2 += wt * wt;
            s += wt * e;
        }
        (w, w2, s)
    };
    let mean_n = |(w, w2, s): (f64, f64, f64)| (s / w, w * w / w2);
    let parted = |early: (f64, f64, f64), late: (f64, f64, f64), up: bool| {
        let ((me, ne), (ml, nl)) = (mean_n(early), mean_n(late));
        let d = if up { ml - me } else { me - ml };
        d > 0.0 && d * d >= half * (1.0 / ne + 1.0 / nl)
    };
    let mut out = Vec::new();
    let (mut start, mut p_cut, mut q_cut) = (0usize, 0usize, 0usize);
    for t in 0..rows.len() {
        let end = t + 1;
        let (m, n) = mean_n(sums(start, end));
        let eps = |n: f64| (half / n).sqrt();
        let mut q_new = q_cut == start;
        if !q_new {
            let (mq, nq) = mean_n(sums(start, q_cut));
            q_new = m - eps(n) >= mq - eps(nq);
        }
        if q_new {
            q_cut = end;
        } else if parted(sums(start, q_cut), sums(q_cut, end), false) {
            if p_cut < q_cut {
                p_cut = q_cut;
            }
            start = q_cut;
        }
        let (m, n) = mean_n(sums(start, end));
        let mut p_new = p_cut == start;
        if !p_new {
            let (mp, np) = mean_n(sums(start, p_cut));
            p_new = m + eps(n) <= mp + eps(np);
        }
        if p_new {
            p_cut = end;
            out.push(false);
            continue;
        }
        out.push(parted(sums(start, p_cut), sums(p_cut, end), true));
    }
    out
}

#[test]
fn the_flag_is_its_definition() {
    for seed in 0..6u64 {
        let mut rng = SplitMix64::new(seed);
        let rows: Vec<(f64, f64)> = (0..4_000)
            .map(|i| {
                // A learning phase (the error falls), a level, then a rise.
                let p = if i < 2_500 {
                    0.1 + 0.4 * libm::exp(-f64::from(i) / 400.0)
                } else {
                    0.35
                };
                let e = if rng.uniform() < p { 1.0 } else { 0.0 };
                let w = if seed % 2 == 0 {
                    1.0
                } else {
                    0.25 + rng.uniform()
                };
                (e, w)
            })
            .collect();
        let want = flags_longhand(&rows, 0.002);
        let mut m = ErrorRise::default();
        let ln = -libm::log(0.002);
        let got: Vec<bool> = rows
            .iter()
            .map(|&(e, w)| m.add(e, w, w * w, ln, ROWS))
            .collect();
        // Sums kept incrementally and longhand differ in their last bits
        // only; the flags they decide are the same rows.
        assert_eq!(got, want, "seed {seed}");
        assert!(
            got.iter().any(|&f| f),
            "seed {seed}: the rise was not flagged"
        );
        assert!(m.is_valid());
    }
}

/// A node's learning phase does not mask a later rise: the fall side
/// forgets the rows of the phase once the error has fallen below them by
/// the bound, so a rise from 0.1 to 0.2 after a phase from 0.5 down to 0.1
/// is flagged against the level reached (here within 2,000 rows, where
/// against the whole history it took more than 10,000).
#[test]
fn a_learning_phase_does_not_mask_a_later_rise() {
    let ln = -libm::log(DEFAULT_DRIFT_DELTA);
    let mut delays = Vec::new();
    for seed in 0..10u64 {
        let mut rng = SplitMix64::new(900 + seed);
        let mut m = ErrorRise::default();
        for i in 0..10_000 {
            let p = 0.1 + 0.4 * libm::exp(-f64::from(i) / 2_000.0);
            m.add(f64::from(u8::from(rng.uniform() < p)), 1.0, 1.0, ln, ROWS);
        }
        let mut delay = 20_000;
        for i in 0..20_000 {
            if m.add(f64::from(u8::from(rng.uniform() < 0.2)), 1.0, 1.0, ln, ROWS) {
                delay = i;
                break;
            }
        }
        delays.push(delay);
    }
    delays.sort_unstable();
    assert!(delays[5] < 2_000, "median delay {}: {delays:?}", delays[5]);
}

/// Under a constant error rate a watch over 2,000 rows flags rarely: each
/// look is a test at `delta`, so the count of flags a stream is small (18
/// over these 200 streams, about one stream in eleven), and a rise from 0.1
/// to 0.3 is flagged within a few hundred rows. A false flag costs only an
/// alternate, which the race, held to its level over its whole life, then
/// prunes or leaves standing.
#[test]
fn the_flag_is_rare_under_the_null_and_quick_on_a_rise() {
    let ln = -libm::log(DEFAULT_DRIFT_DELTA);
    let (mut false_flags, mut delays) = (0usize, Vec::new());
    for seed in 0..200u64 {
        let mut rng = SplitMix64::new(1_000 + seed);
        let mut m = ErrorRise::default();
        let mut up = false;
        for _ in 0..2_000 {
            let e = f64::from(u8::from(rng.uniform() < 0.1));
            let flag = m.add(e, 1.0, 1.0, ln, ROWS);
            false_flags += usize::from(flag && !up);
            up = flag;
        }
        let mut delay = None;
        for i in 0..2_000 {
            let e = f64::from(u8::from(rng.uniform() < 0.3));
            if m.add(e, 1.0, 1.0, ln, ROWS) {
                delay = Some(i);
                break;
            }
        }
        delays.push(delay.expect("a rise from 0.1 to 0.3 is flagged within 2,000 rows"));
    }
    assert!(
        false_flags <= 30,
        "{false_flags} flags over 200 null streams of 2,000 rows"
    );
    delays.sort_unstable();
    assert!(delays[100] < 300, "median delay {}", delays[100]);
}

/// The flag reads weights as importances: every weight times a constant
/// flags the same rows.
#[test]
fn the_flag_does_not_read_the_weights_scale() {
    let ln = -libm::log(0.01);
    let mut rng = SplitMix64::new(7);
    let rows: Vec<(f64, f64)> = (0..2_000)
        .map(|i| {
            let e = f64::from(u8::from(rng.uniform() < if i < 1_000 { 0.2 } else { 0.5 }));
            (e, 0.5 + rng.uniform())
        })
        .collect();
    let run = |scale: f64| {
        let mut m = ErrorRise::default();
        rows.iter()
            .map(|&(e, w)| m.add(e, w * scale, (w * scale) * (w * scale), ln, ROWS))
            .collect::<Vec<_>>()
    };
    assert_eq!(run(1.0), run(1024.0));
    assert_eq!(run(1.0), run(1.0 / 1024.0));
}

/// Where the two subtrees err alike, a race swaps or prunes with probability
/// at most `alpha` over its whole life.
#[test]
fn the_race_errs_at_most_alpha_over_its_life_under_the_null() {
    let mut decided = 0usize;
    let streams = 2_000u64;
    for seed in 0..streams {
        let mut rng = SplitMix64::new(50_000 + seed);
        let mut r = AltRace::default();
        for _ in 0..5_000 {
            let w = if seed % 2 == 0 {
                1.0
            } else {
                0.5 + rng.uniform()
            };
            if r.add(rng.uniform() < 0.5, w, w * w, 0.05) != Verdict::Wait {
                decided += 1;
                break;
            }
        }
    }
    let rate = decided as f64 / streams as f64;
    assert!(rate <= 0.05, "decided on {rate} of null races");
}

/// An alternate right on 70% of the discordant rows is swapped in, one
/// right on 30% pruned, and neither on its first look.
#[test]
fn the_race_swaps_a_better_alternate_and_prunes_a_worse_one() {
    for (p, want) in [(0.7, Verdict::Swap), (0.3, Verdict::Prune)] {
        let mut rng = SplitMix64::new(3);
        let mut r = AltRace::default();
        assert_eq!(r.add(p > 0.5, 1.0, 1.0, 0.05), Verdict::Wait);
        let mut got = Verdict::Wait;
        for _ in 0..2_000 {
            got = r.add(rng.uniform() < p, 1.0, 1.0, 0.05);
            if got != Verdict::Wait {
                break;
            }
        }
        assert_eq!(got, want, "p = {p}");
        assert!(r.is_valid());
    }
}

/// The race's bound longhand: one look at `t` discordant rows of unit
/// weight, `k` of them the alternate's.
#[test]
fn the_race_is_its_definition() {
    for t in 1..200u32 {
        for k in 0..=t {
            let mut r = AltRace {
                w: f64::from(t - 1),
                w2: f64::from(t - 1),
                wins: f64::from(k.min(t - 1)),
                looks: f64::from(t - 1),
            };
            let right = k == t;
            let got = r.add(right, 1.0, 1.0, 0.05);
            let q = r.wins / f64::from(t);
            let tf = f64::from(t);
            let eps = (libm::log(2.0 * tf * (tf + 1.0) / 0.05) / (2.0 * tf)).sqrt();
            let want = if q - 0.5 >= eps {
                Verdict::Swap
            } else if 0.5 - q >= eps {
                Verdict::Prune
            } else {
                Verdict::Wait
            };
            assert_eq!(got, want, "t {t}, wins {}", r.wins);
        }
    }
}

#[test]
fn settings_out_of_range_are_refused() {
    for bad in [0.0, 1.0, -0.1, f64::NAN, f64::INFINITY] {
        for which in 0..3 {
            let mut c = AlternateCfg::with_share(0.25);
            match which {
                0 => c.share = bad,
                1 => c.delta = bad,
                _ => c.switch_significance = bad,
            }
            let mut no = crate::Refusals::new();
            c.check("m", &mut no);
            assert!(no.finish().is_err(), "{which} = {bad}");
        }
    }
    let mut no = crate::Refusals::new();
    AlternateCfg::with_share(0.25).check("m", &mut no);
    assert!(no.finish().is_ok());
    assert_eq!(AlternateCfg::with_share(0.25).budget(1_000), 250);
}

/// The packed bytes a node's drift fields are counted at are the sizes of
/// what they hold: the watch's nine sums and the tag of its alternate, an
/// alternate's root beside its race's four sums, the three counters.
#[test]
fn the_counted_bytes_are_those_of_what_is_held() {
    let size = |n: usize| u64::try_from(n).unwrap();
    assert_eq!(WATCH_BYTES, size(std::mem::size_of::<ErrorRise>()) + 1);
    assert_eq!(
        ALT_BYTES,
        size(std::mem::size_of::<i32>() + std::mem::size_of::<AltRace>())
    );
    assert_eq!(COUNTER_BYTES, size(std::mem::size_of::<DriftCounts>()));
}

/// The settings at a share take the default confidence and level, and the
/// flag reads the confidence as `ln(1 / delta)`.
#[test]
fn the_flag_reads_its_confidence_as_a_log() {
    let cfg = AlternateCfg::with_share(0.25);
    assert_eq!(
        (cfg.share, cfg.delta, cfg.switch_significance),
        (0.25, 0.002, 0.05)
    );
    assert!((cfg.ln_inv_delta() - 500f64.ln()).abs() < 1e-14);
}

/// Sums read from a state are finite and at least 0, and the weight and its
/// square are above 0 together.
#[test]
fn a_run_s_sums_are_valid_only_together() {
    let sums = |w, w2, s| ErrSums { w, w2, s };
    for good in [
        sums(0.0, 0.0, 0.0),
        sums(2.0, 4.0, 1.0),
        sums(2.0, 4.0, 0.0),
    ] {
        assert!(good.is_valid(), "{good:?}");
    }
    for bad in [
        sums(-1.0, 1.0, 0.0),
        sums(1.0, -1.0, 0.0),
        sums(1.0, 1.0, -1.0),
        sums(f64::INFINITY, 1.0, 0.0),
        sums(1.0, f64::NAN, 0.0),
        sums(1.0, 1.0, f64::INFINITY),
        sums(1.0, 0.0, 0.0),
        sums(0.0, 1.0, 0.0),
    ] {
        assert!(!bad.is_valid(), "{bad:?}");
    }
}

/// A part with no weight has no mean, so nothing is past it or past by it:
/// a row's weight lost to rounding against the sum it was added to leaves a
/// later part with errors and no weight.
#[test]
fn a_part_with_no_weight_parts_nothing() {
    let filled = ErrSums {
        w: 100.0,
        w2: 100.0,
        s: 1.0,
    };
    let lost = ErrSums {
        w: 0.0,
        w2: 1.0,
        s: 1.0,
    };
    for up in [true, false] {
        assert!(!parted(filled, lost, 1.0, up), "later, up {up}");
        assert!(!parted(lost, filled, 1.0, up), "earlier, up {up}");
    }
}

/// A fall found while the rise's earlier part reaches past the fall's: the
/// rows the two share are forgotten from it and the rest of it is kept. That
/// needs a weighted row after it, which shrinks the Kish size of the rows
/// kept.
#[test]
fn a_fall_keeps_the_rest_of_the_rise_s_earlier_part() {
    let runs = [
        (0.75, 7, 1.0),
        (0.5, 22, 1.0),
        (0.0, 7, 1.0),
        (0.25, 5, 16.0),
        (0.75, 11, 1.0),
    ];
    let rows: Vec<(f64, f64)> = runs
        .iter()
        .flat_map(|&(e, n, w)| std::iter::repeat_n((e, w), n))
        .collect();
    let delta = 0.2;
    let ln = -libm::log(delta);
    let mut rise = ErrorRise::default();
    let got: Vec<bool> = rows
        .iter()
        .map(|&(e, w)| rise.add(e, w, w * w, ln, ROWS))
        .collect();
    let want = flags_longhand(&rows, delta);
    assert_eq!(got, want);
}

/// Sums that can no longer be kept in a double start again from nothing, and
/// flag nothing.
#[test]
fn sums_past_a_doubles_range_start_again() {
    let mut rise = ErrorRise::default();
    for _ in 0..4 {
        assert!(!rise.add(1.0, 1.0, 1.0, 3.0, ROWS));
    }
    assert!(!rise.add(1.0, 1.0, f64::INFINITY, 3.0, ROWS));
    assert_eq!(rise, ErrorRise::default());
}

/// A watch read from a state is valid where its three runs are and neither
/// prefix outweighs the rows kept; the counters are zero only all together.
#[test]
fn a_restored_watch_and_its_counters_are_read_whole() {
    let sums = |w: f64| ErrSums { w, w2: w, s: 0.0 };
    let watch = |a, p, q| ErrorRise { a, p, q };
    for good in [
        watch(sums(0.0), sums(0.0), sums(0.0)),
        watch(sums(5.0), sums(5.0), sums(2.0)),
    ] {
        assert!(good.is_valid(), "{good:?}");
    }
    let bad = ErrSums {
        w: 1.0,
        w2: 1.0,
        s: -1.0,
    };
    for (what, w) in [
        ("the rows kept", watch(bad, sums(0.0), sums(0.0))),
        ("the rise's part", watch(sums(5.0), bad, sums(2.0))),
        ("the fall's part", watch(sums(5.0), sums(2.0), bad)),
        (
            "a rise's part past the rows",
            watch(sums(2.0), sums(3.0), sums(1.0)),
        ),
        (
            "a fall's part past the rows",
            watch(sums(2.0), sums(1.0), sums(3.0)),
        ),
    ] {
        assert!(!w.is_valid(), "{what}");
    }
    assert!(DriftCounts::default().is_zero());
    for i in 0..3 {
        let mut c = DriftCounts::default();
        *[&mut c.grown, &mut c.swapped, &mut c.pruned][i] += 1;
        assert!(!c.is_zero(), "count {i}");
    }
}

/// The alternate leads while it is right on more than half the discordant
/// weight: not on none, nor on a tie. A row whose sums pass a double's range
/// changes nothing.
#[test]
fn the_alternate_leads_on_more_than_half_the_discordant_weight() {
    let race = |w, wins| AltRace {
        w,
        w2: w,
        wins,
        looks: w,
    };
    for (w, wins, leads) in [
        (0.0, 0.0, false),
        (2.0, 0.0, false),
        (2.0, 1.0, false),
        (2.0, 1.5, true),
        (2.0, 2.0, true),
        (8.0, 4.0, false),
        (8.0, 5.0, true),
    ] {
        assert_eq!(race(w, wins).leads(), leads, "{wins} of {w}");
    }
    let mut r = race(4.0, 3.0);
    assert_eq!(r.add(true, 1.0, f64::INFINITY, 0.05), Verdict::Wait);
    assert_eq!(r, race(4.0, 3.0));
}

/// A race read from a state is valid where its sums are finite and at least
/// 0, the wins within the weight, and the weight above 0 exactly where its
/// square and the count of looks are.
#[test]
fn a_restored_race_is_read_whole() {
    let race = |w, w2, wins, looks| AltRace { w, w2, wins, looks };
    for good in [
        race(0.0, 0.0, 0.0, 0.0),
        race(2.0, 4.0, 2.0, 1.0),
        race(2.0, 4.0, 0.0, 1.0),
    ] {
        assert!(good.is_valid(), "{good:?}");
    }
    for bad in [
        race(f64::INFINITY, 4.0, 1.0, 1.0),
        race(2.0, f64::NAN, 1.0, 1.0),
        race(2.0, 4.0, -1.0, 1.0),
        race(2.0, 4.0, 1.0, f64::INFINITY),
        race(2.0, 4.0, 3.0, 1.0),
        race(2.0, 0.0, 1.0, 1.0),
        race(0.0, 4.0, 0.0, 0.0),
        race(2.0, 4.0, 1.0, 0.0),
        race(0.0, 0.0, 0.0, 1.0),
    ] {
        assert!(!bad.is_valid(), "{bad:?}");
    }
}

/// Factors on every weight that are no power of two, so sums round.
const FACTORS: [f64; 4] = [0.1, 3.0, 1e-3, 123.456];

/// Half the discordant weight is a tie at every factor on the weights, and
/// one row more is a lead: six rows of 0.1, three of them won, sum to 0.6 and
/// 0.30000000000000004, which a bare `wins > W / 2` read as a lead.
#[test]
fn a_tied_race_leads_at_no_factor_on_the_weights() {
    let mut parted = 0usize;
    for c in FACTORS {
        for first in [true, false] {
            let mut r = AltRace::default();
            for pair in 0..2_000 {
                for right in [first, !first] {
                    let _ = r.add(right, c, c * c, 1e-300);
                }
                assert!(!r.leads(), "{} pairs of {c}", pair + 1);
                parted += usize::from(r.wins > 0.5 * r.w);
                let mut won = r;
                let _ = won.add(true, c, c * c, 1e-300);
                assert!(won.leads(), "{} pairs of {c} and a win", pair + 1);
            }
        }
    }
    assert!(parted > 100, "the sums never rounded apart: {parted}");
}

/// The lead's margin is `(looks + 1) u W`: a lead of that is none, and one of
/// the next double is.
#[test]
fn a_lead_is_past_the_rounding_of_its_sums() {
    let u = 0.5 * f64::EPSILON;
    for (w, looks) in [(1.0, 1.0), (1.0, 3.0), (2.0, 1.0), (0.25, 5.0)] {
        let race = |lead: f64| AltRace {
            w,
            w2: w,
            wins: 0.5 * w + lead * u * w,
            looks,
        };
        assert!(!race(looks + 1.0).leads(), "at the margin: {w}, {looks}");
        assert!(race(looks + 2.0).leads(), "past it: {w}, {looks}");
    }
}

/// Whether the row just added moved the fall's cut and the rise's to now.
fn moved(m: &ErrorRise) -> (bool, bool) {
    (m.q == m.a, m.p == m.a)
}

/// Both cuts move on the same rows at every factor on the weights. Prefixes
/// of equal mean and equal Kish size tie, as rows of weights 1 and 1 (`n =
/// 2^2 / 2`) and of 1, 1 and 4 (`n = 6^2 / 18`); without the margin the two
/// sides' last bits decided 468 of 4,000 such streams another way at a
/// factor of 123.456.
#[test]
fn the_cuts_move_on_the_same_rows_at_every_factor() {
    let ln = -libm::log(DEFAULT_DRIFT_DELTA);
    let mut rng = SplitMix64::new(17);
    for stream in 0..200 {
        let p = [0.0, 0.05, 0.3][stream % 3];
        let rows: Vec<(f64, f64)> = (0..200)
            .map(|_| {
                let w = if rng.uniform() < 1.0 / 3.0 { 4.0 } else { 1.0 };
                (f64::from(u8::from(rng.uniform() < p)), w)
            })
            .collect();
        let run = |c: f64| {
            let mut m = ErrorRise::default();
            (1u64..)
                .zip(&rows)
                .map(|(t, &(e, w))| {
                    let flag = m.add(e, w * c, (w * c) * (w * c), ln, t);
                    (flag, moved(&m))
                })
                .collect::<Vec<_>>()
        };
        let base = run(1.0);
        for c in FACTORS {
            assert_eq!(run(c), base, "stream {stream} times {c}");
        }
    }
}

/// An exact tie moves both cuts, down to the first rows of a tree: after rows
/// of 1 and 1, one of 4 leaves the mean and the Kish size where they were.
#[test]
fn a_tied_cut_moves_to_now() {
    for (e, rows) in [(0.0, 0), (1.0, 0), (0.0, 1), (1.0, 3)] {
        let mut m = ErrorRise::default();
        m.add(e, 1.0, 1.0, 3.0, rows);
        m.add(e, 1.0, 1.0, 3.0, rows);
        m.add(e, 4.0, 16.0, 3.0, rows);
        assert_eq!(moved(&m), (true, true), "error {e}, {rows} rows");
        assert_eq!(m.a.n(), 2.0);
    }
}

/// The cuts' margin is `(2 T + 5) 2u (mean + eps)`, held on both sides of it
/// at a `T` large enough to see it: a row of 16 after 16 rows of 1 takes the
/// Kish size from 16 to `32^2 / 272`, so `eps` rises, and the cut moves where
/// the margin covers the rise.
#[test]
fn a_cut_moves_within_its_rounding_and_not_past_it() {
    let ln = 4.0;
    let eps = |n: f64| libm::sqrt(0.5 * ln / n);
    for e in [0.0, 1.0] {
        let filled = ErrSums {
            w: 16.0,
            w2: 16.0,
            s: 16.0 * e,
        };
        let (was, now) = (eps(16.0), eps(32.0 * 32.0 / 272.0));
        // (2 T + 5) 2u (e + now) = now - was
        let t = 0.5 * ((now - was) / (e + now) / f64::EPSILON - 5.0);
        for (share, moves) in [(1.0 - 1e-6, false), (1.0 + 1e-6, true)] {
            let mut m = ErrorRise {
                a: filled,
                p: filled,
                q: filled,
            };
            m.add(e, 16.0, 256.0, ln, (t * share) as u64);
            assert_eq!(moved(&m), (moves, moves), "error {e}, share {share}");
        }
    }
}

/// The cuts' margin to the last bit: at `T = 0` and an `eps` of 1/2 now it is
/// `10 * 2^-54`, ten doubles under 1/2. An earlier `eps` that far under is a
/// tie, and the cut moves; one double further it does not.
#[test]
fn a_cut_s_margin_is_held_to_the_last_bit() {
    // The eps of a prefix `n` rows large at `half = 1`.
    let eps = |x: ErrSums| (1.0 / x.n()).sqrt();
    let ulp = 0.25 * f64::EPSILON;
    for (steps, moves) in [(10.0, true), (11.0, false)] {
        let want = 0.5 - steps * ulp;
        let mut early = ErrSums {
            w: 4.0,
            w2: 4.0,
            s: 0.0,
        };
        while eps(early) > want {
            early.w2 = early.w2.next_down();
        }
        assert_eq!(eps(early), want);
        let mut m = ErrorRise {
            a: ErrSums {
                w: 3.0,
                w2: 3.0,
                s: 0.0,
            },
            p: early,
            q: early,
        };
        m.add(0.0, 1.0, 1.0, 2.0, 0);
        assert_eq!(eps(m.a), 0.5);
        assert_eq!(moved(&m), (moves, moves), "{steps} doubles under");
    }
}

/// A read's margin is `(rows + 4) 2u (|pred| + 3 sd)`, and none where that is
/// past a double.
#[test]
fn a_read_s_margin_is_its_formula() {
    let e = f64::EPSILON;
    assert_eq!(read_slack(0, 1.0, 0.0), 4.0 * e);
    assert_eq!(read_slack(12, -2.0, 1.0), 80.0 * e);
    assert_eq!(read_slack(12, 0.0, 2.0), 96.0 * e);
    assert_eq!(read_slack(12, 0.0, f64::INFINITY), 0.0);
    assert_eq!(read_slack(12, f64::NAN, 1.0), 0.0);
}

/// The first class within `(rows + 2) 2u` of the largest is read, and the
/// one a last bit further is not; none is read of a withheld row.
#[test]
fn the_class_read_is_the_first_within_the_rounding_of_the_top() {
    let u = 0.5 * f64::EPSILON;
    for (rows, top) in [(0u64, 1.0), (2, 1.0), (2, 0.5), (6, 0.25)] {
        let at = top - (rows as f64 + 2.0) * 2.0 * u * top;
        assert_eq!(first_of_top(&[0.0, at, top], rows), Some(1), "{rows} {top}");
        let past = at.next_down();
        assert_eq!(
            first_of_top(&[0.0, past, top], rows),
            Some(2),
            "{rows} {top}"
        );
    }
    assert_eq!(first_of_top(&[0.7, 0.3], 10), Some(0));
    assert_eq!(first_of_top(&[f64::NAN, f64::NAN], 10), None);
    assert_eq!(first_of_top(&[], 10), None);
}
