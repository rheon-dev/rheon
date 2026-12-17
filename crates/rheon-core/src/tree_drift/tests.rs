//! The drift flag and the alternate's race against their definitions, and
//! their error rates under the null on simulated streams (PLAN 735).

use super::*;
use crate::cluster::SplitMix64;

/// The flag's definition written longhand over the whole row history: the
/// cut is the prefix whose mean plus Hoeffding radius is the running
/// minimum, and the flag compares the rows after the cut with those before.
fn flags_longhand(rows: &[(f64, f64)], delta: f64) -> Vec<bool> {
    let half = 0.5 * -libm::log(delta);
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut cut = 0usize; // rows start..cut are the prefix
    let mut best = f64::INFINITY;
    for t in 0..rows.len() {
        let sums = |a: usize, b: usize| {
            let (mut w, mut w2, mut s) = (0.0, 0.0, 0.0);
            for &(e, wt) in &rows[a..b] {
                w += wt;
                w2 += wt * wt;
                s += wt * e;
            }
            (w, w2, s)
        };
        let (aw, aw2, asum) = sums(start, t + 1);
        let ub = asum / aw + (half / (aw * aw / aw2)).sqrt();
        if cut == start || ub <= best {
            cut = t + 1;
            best = ub;
            out.push(false);
            continue;
        }
        let (pw, pw2, ps) = sums(start, cut);
        let (sw, sw2, ss) = sums(cut, t + 1);
        let (np, ns) = (pw * pw / pw2, sw * sw / sw2);
        let rise = ss / sw - ps / pw;
        let flag = rise > 0.0 && rise * rise >= half * (1.0 / np + 1.0 / ns);
        out.push(flag);
        if flag {
            start = t + 1;
            cut = start;
            best = f64::INFINITY;
        }
    }
    out
}

#[test]
fn the_flag_is_its_definition() {
    for seed in 0..6u64 {
        let mut rng = SplitMix64::new(seed);
        let rows: Vec<(f64, f64)> = (0..3_000)
            .map(|i| {
                let p = if i < 1_500 { 0.1 } else { 0.4 };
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
        let got: Vec<bool> = rows.iter().map(|&(e, w)| m.add(e, w, w * w, ln)).collect();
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
        for _ in 0..2_000 {
            let e = f64::from(u8::from(rng.uniform() < 0.1));
            false_flags += usize::from(m.add(e, 1.0, 1.0, ln));
        }
        let mut delay = None;
        for i in 0..2_000 {
            let e = f64::from(u8::from(rng.uniform() < 0.3));
            if m.add(e, 1.0, 1.0, ln) {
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
            .map(|&(e, w)| m.add(e, w * scale, (w * scale) * (w * scale), ln))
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
                1 => c.drift_delta = bad,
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
