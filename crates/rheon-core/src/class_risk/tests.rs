//! The statistic as a function of the row's probabilities, the shares and
//! the pairs' variances. The expected numbers were computed outside this
//! crate, from the definition in the module docs.

use super::*;

/// `(E_row, E_share)` written out from the definition, for the models' gate
/// tests: `ln_p` the row's log probabilities (up to one constant), `class_w`
/// the classes' weights, `floor` the prior's under each, `s2` a pair's
/// variance, `s2_level` the part of it the levels have were the slopes known
/// and `s2_share` the one the shares' sum reads.
pub(crate) fn by_definition(
    ln_p: &[f64],
    class_w: &[f64],
    floor: f64,
    s2: impl Fn(usize, usize) -> f64,
    s2_level: impl Fn(usize, usize) -> f64,
    s2_share: impl Fn(usize, usize) -> f64,
) -> (f64, f64) {
    let norm: f64 = ln_p.iter().map(|v| v.exp()).sum();
    let held: f64 = class_w.iter().map(|w| w.max(floor)).sum();
    let share = |c: usize| class_w[c].max(floor) / held;
    let (mut row, mut by_share) = (0.0, 0.0);
    for b in 0..ln_p.len() {
        for a in 0..b {
            let (pa, pb) = (ln_p[a].exp() / norm, ln_p[b].exp() / norm);
            let v = s2(a, b);
            let near = ((ln_p[a] - ln_p[b]).abs() - v.sqrt()).max(0.0);
            let q = 1.0 / (1.0 + near.exp());
            let robust = (pa + pb).powi(2) * q * (1.0 - q);
            let capped = (pa * pb).max(share(a).min(share(b)) * (pa + pb));
            let level = s2_level(a, b).min(v);
            row += (robust.min(capped) * level + robust * (v - level)) / 2.0;
            by_share += share(a) * share(b) * s2_share(a, b) / 2.0;
        }
    }
    (row, by_share)
}

/// A pair's variance `row`, the same for both sums.
fn whole(row: f64) -> Variance {
    Variance { row, share: row }
}

const EVEN: [f64; 2] = [0.5, 0.5];

/// The two sums over every pair, the log-odds read from the probabilities,
/// `s2` in the order `(0, 1), (0, 2), …, (1, 2), …`.
fn sums(p: &[f64], pi: &[f64], s2: &[f64]) -> ClassRisk {
    let mut risk = ClassRisk::new(1.0, ClassSeGate::LogOdds);
    let mut at = s2.iter();
    for a in 0..p.len() {
        for b in a + 1..p.len() {
            let gap = (p[a].ln() - p[b].ln()).abs();
            let s2 = *at.next().unwrap();
            risk.add(class(p, pi, a), class(p, pi, b), gap, whole(s2), || s2);
        }
    }
    assert!(at.next().is_none(), "one variance a pair");
    risk
}

fn class(p: &[f64], pi: &[f64], c: usize) -> Class {
    Class {
        p: p[c],
        share: pi[c],
    }
}

fn served(risk: ClassRisk, max_se: f64, gate: ClassSeGate) -> bool {
    ClassRisk {
        row: risk.row,
        share: risk.share,
        ..ClassRisk::new(max_se, gate)
    }
    .serves()
}

struct Case {
    name: &'static str,
    p: Vec<f64>,
    pi: Vec<f64>,
    s2: Vec<f64>,
    row: f64,
    share: f64,
    by_probability: bool,
    by_log_odds: bool,
}

#[allow(clippy::too_many_arguments)]
fn case(
    name: &'static str,
    p: &[f64],
    pi: &[f64],
    s2: &[f64],
    row: f64,
    share: f64,
    by_probability: bool,
    by_log_odds: bool,
) -> Case {
    Case {
        name,
        p: p.to_vec(),
        pi: pi.to_vec(),
        s2: s2.to_vec(),
        row,
        share,
        by_probability,
        by_log_odds,
    }
}

fn cases() -> Vec<Case> {
    let rare = [0.99, 0.01];
    let sharp = [0.999, 0.001];
    let eight = [0.125; 8];
    let floor = 1.0 / 360.0;
    vec![
        case(
            "even odds just inside a standard error of 1",
            &EVEN,
            &EVEN,
            &[0.99],
            0.123_750,
            0.123_750,
            true,
            true,
        ),
        case(
            "even odds just outside it",
            &EVEN,
            &EVEN,
            &[1.01],
            0.126_250,
            0.126_250,
            false,
            false,
        ),
        case(
            "a rare class, its log-odds five times as uncertain",
            &rare,
            &rare,
            &[24.0],
            0.120_000,
            0.118_800,
            true,
            true,
        ),
        case(
            "the same past the limit",
            &rare,
            &rare,
            &[26.0],
            0.130_000,
            0.128_700,
            false,
            false,
        ),
        case(
            "a sharp row of common classes, very uncertain: the fitted weight reads 0.008",
            &sharp,
            &EVEN,
            &[16.0],
            0.393_082,
            2.0,
            false,
            false,
        ),
        case(
            "a sharp row whose probability is sound and log-odds are not",
            &sharp,
            &EVEN,
            &[2.25],
            0.005_002,
            0.281_250,
            true,
            false,
        ),
        case(
            "a sharp row whose log-odds are sound too",
            &sharp,
            &EVEN,
            &[0.9],
            0.001_157,
            0.112_500,
            true,
            true,
        ),
        case(
            "a rare class that is likely at the row: its share alone would serve it",
            &[0.6, 0.4],
            &rare,
            &[9.0],
            1.080_000,
            0.044_550,
            false,
            false,
        ),
        case(
            "three classes",
            &[0.7, 0.25, 0.05],
            &[0.5, 0.3, 0.2],
            &[0.5, 4.0, 5.0],
            0.365_596,
            0.387_500,
            false,
            false,
        ),
        case(
            "two classes placed and a third no row has taken",
            &[0.6, 0.399, 0.001],
            &[0.6 - floor, 0.4 - floor, 2.0 * floor],
            &[0.2, 30.0, 30.0],
            0.108_367,
            0.106_593,
            true,
            true,
        ),
        case(
            "eight even classes, every contrast inside 4/7",
            &eight,
            &eight,
            &[0.5; 28],
            0.109_375,
            0.109_375,
            true,
            true,
        ),
        case(
            "eight even classes, every contrast past 4/7",
            &eight,
            &eight,
            &[0.6; 28],
            0.131_250,
            0.131_250,
            false,
            false,
        ),
    ]
}

#[test]
fn the_two_sums_and_both_verdicts_on_worked_rows() {
    for c in cases() {
        let risk = sums(&c.p, &c.pi, &c.s2);
        assert!((risk.row - c.row).abs() < 6e-7, "{}: {}", c.name, risk.row);
        assert!(
            (risk.share - c.share).abs() < 6e-7,
            "{}: {}",
            c.name,
            risk.share
        );
        assert_eq!(
            served(risk, 1.0, ClassSeGate::Probability),
            c.by_probability,
            "{}",
            c.name
        );
        assert_eq!(
            served(risk, 1.0, ClassSeGate::LogOdds),
            c.by_log_odds,
            "{}",
            c.name
        );
    }
}

#[test]
fn a_pairs_weight_is_the_lesser_of_near_even_and_its_share() {
    let near = |p: &[f64], pi: &[f64], s2: f64| {
        let gap = (p[0].ln() - p[1].ln()).abs();
        pair_weights(class(p, pi, 0), class(p, pi, 1), gap, s2.sqrt()).1
    };
    let sharp = [0.999, 0.001];
    // One standard error nearer to even odds binds on a sharp row.
    assert!((near(&sharp, &EVEN, 16.0) - 0.049_135).abs() < 6e-7);
    assert!((near(&sharp, &EVEN, 2.25) - 0.004_446).abs() < 6e-7);
    // The share binds on a rare class, and never under the row's own weight.
    assert_eq!(near(&[0.99, 0.01], &[0.99, 0.01], 24.0), 0.01);
    let own = near(&[0.6, 0.4], &[0.99, 0.01], 9.0);
    assert!((own - 0.24).abs() < 1e-15, "{own}");
}

#[test]
fn the_limit_itself_serves_and_scales_with_the_square_of_max_se() {
    let at = |s2: f64| sums(&EVEN, &EVEN, &[s2]);
    for gate in [ClassSeGate::Probability, ClassSeGate::LogOdds] {
        assert!(served(at(1.0), 1.0, gate));
        assert!(served(at(4.0), 2.0, gate));
        assert!(!served(at(4.0 + 1e-9), 2.0, gate));
        assert!(served(at(0.25), 0.5, gate));
        assert!(!served(at(0.25 + 1e-9), 0.5, gate));
    }
}

#[test]
fn an_error_that_is_not_finite_withholds_whichever_pair_has_it() {
    for bad in [f64::NAN, f64::INFINITY] {
        for i in 0..3 {
            let mut s2 = [0.01; 3];
            s2[i] = bad;
            let risk = sums(&[0.5, 0.3, 0.2], &[0.4, 0.3, 0.3], &s2);
            for gate in [ClassSeGate::Probability, ClassSeGate::LogOdds] {
                assert!(!served(risk, 1.0, gate), "{bad} at pair {i}");
            }
        }
    }
}

#[test]
fn log_odds_that_are_not_finite_withhold() {
    for gap in [f64::NAN, f64::INFINITY] {
        let mut risk = ClassRisk::new(1.0, ClassSeGate::Probability);
        let half = Class { p: 0.5, share: 0.5 };
        assert!(!risk.add(half, half, gap, whole(0.01), || 0.01), "{gap}");
    }
}

#[test]
fn a_gap_whose_probability_underflows_reads_a_finite_sum() {
    let mut risk = ClassRisk::new(1.0, ClassSeGate::Probability);
    let sure = Class { p: 1.0, share: 0.5 };
    let never = Class { p: 0.0, share: 0.5 };
    assert!(risk.add(sure, never, 800.0, whole(4.0), || 4.0));
    assert_eq!(risk.row, 0.0);
    // Its log-odds are still two standard errors past the other limit.
    assert_eq!(risk.share, 0.5);
    assert!(!served(risk, 1.0, ClassSeGate::LogOdds));
}

#[test]
fn adding_a_pair_says_when_the_row_is_past_the_limit() {
    let half = Class { p: 0.5, share: 0.5 };
    let mut risk = ClassRisk::new(1.0, ClassSeGate::Probability);
    assert!(risk.add(half, half, 0.0, whole(0.6), || 0.6));
    assert!(!risk.add(half, half, 0.0, whole(0.6), || 0.6));
    assert!(
        !risk.add(half, half, 0.0, whole(0.0), || 0.0),
        "no later pair undoes it"
    );
}

#[test]
fn the_shares_are_the_weights_with_the_priors_floor_under_each() {
    let mut out = vec![9.0; 5];
    shares_into(&[6.0, 3.0, 0.0], 1.0, &mut out);
    assert_eq!(out, [0.6, 0.3, 0.1]);
    // A floor under every weight moves nothing.
    shares_into(&[6.0, 2.0], 0.5, &mut out);
    assert_eq!(out, [0.75, 0.25]);
}

/// `E[KL(σ(Z) || σ(l))]` over `Z ~ N(l, s²)`, by quadrature: the exact
/// expected loss of serving the log-odds `l` of two classes.
fn exact(l: f64, s: f64) -> f64 {
    let softplus = |v: f64| v.max(0.0) + (-v.abs()).exp().ln_1p();
    let (n, reach) = (4000, 10.0);
    let h = 2.0 * reach / f64::from(n);
    let sum: f64 = (0..=n)
        .map(|i| {
            let t = -reach + f64::from(i) * h;
            let z = l + s * t;
            let p = 1.0 / (1.0 + (-z).exp());
            (-0.5 * t * t).exp() * (softplus(l) - softplus(z) - p * (l - z))
        })
        .sum();
    sum * h / std::f64::consts::TAU.sqrt()
}

/// Two classes of even share at log-odds `l` with standard error `s`.
fn two(l: f64, s: f64) -> ClassRisk {
    let mut risk = ClassRisk::new(1.0, ClassSeGate::LogOdds);
    let class = |l: f64| Class {
        p: 1.0 / (1.0 + (-l).exp()),
        share: 0.5,
    };
    risk.add(class(l), class(-l), l, whole(s * s), || 0.0);
    risk
}

/// For two classes of even share, the sum is at or above the expectation it
/// stands for, and not many times it, unless the log-odds are both extreme
/// and very uncertain.
#[test]
fn two_classes_read_at_or_above_the_exact_expected_loss() {
    for l in [0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0] {
        for s in [0.05, 0.3, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0] {
            if l > 5.0 && s > 1.5 {
                continue;
            }
            let ratio = exact(l, s) / two(l, s).row;
            assert!((0.18..=1.0).contains(&ratio), "l {l} s {s}: {ratio}");
        }
    }
}

/// Where they are, it reads low by the sizes the module docs state, and a
/// row past the limit can be served by it; the default withholds that row
/// between classes of even share.
#[test]
fn extreme_and_uncertain_log_odds_read_low_by_the_sizes_the_docs_state() {
    for (l, s, times) in [
        (7.0, 3.0, 1.3),
        (8.0, 4.0, 1.5),
        (9.0, 4.0, 2.7),
        (10.0, 4.0, 4.6),
        (10.0, 5.0, 3.1),
        (15.0, 4.0, 32.0),
        (15.0, 6.0, 51.0),
    ] {
        let ratio = exact(l, s) / two(l, s).row;
        assert!((ratio / times - 1.0).abs() < 0.04, "l {l} s {s}: {ratio}");
    }
    let past = two(10.0, 5.0);
    assert!(exact(10.0, 5.0) > 0.25);
    assert!(served(past, 1.0, ClassSeGate::Probability));
    assert!(!served(past, 1.0, ClassSeGate::LogOdds));
}

/// Each sum reads its own variance.
#[test]
fn the_two_sums_read_their_own_variances() {
    let half = Class { p: 0.5, share: 0.5 };
    let mut risk = ClassRisk::new(1.0, ClassSeGate::LogOdds);
    let var = Variance {
        row: 0.4,
        share: 0.8,
    };
    risk.add(half, half, 0.0, var, || 0.4);
    assert_eq!((risk.row, risk.share), (0.05, 0.1));
}

/// The share holds the weight of the level's variance alone: at a rare
/// class's row the rest is read one standard error nearer to even odds, so
/// the same whole is served where it is all the level's and withheld where
/// the slopes have it.
#[test]
fn the_share_caps_the_levels_variance_and_not_the_slopes() {
    let rare = [0.99_f64, 0.01];
    let gap = (rare[0] / rare[1]).ln();
    let read = |row: f64, level: f64| {
        let mut risk = ClassRisk::new(1.0, ClassSeGate::Probability);
        risk.add(
            class(&rare, &rare, 0),
            class(&rare, &rare, 1),
            gap,
            whole(row),
            || level,
        );
        risk
    };
    for (row, level, want) in [
        (24.0, 24.0, 0.12),
        (24.0, 4.0, 2.52),
        (24.0, 0.0, 3.0),
        (2.0, 1.0, 0.024_149_7),
        (1.2, 1.0, 0.007_846_17),
    ] {
        let got = read(row, level);
        assert!((got.row - want).abs() < 6e-7, "{row} {level}: {}", got.row);
        assert_eq!(got.serves(), want <= 0.125, "{row} {level}");
    }
    // A level read past the whole is the whole, and one that is no number,
    // or under 0, caps nothing.
    assert_eq!(read(24.0, 30.0).row, read(24.0, 24.0).row);
    for level in [f64::NAN, -1.0] {
        assert_eq!(read(24.0, level).row, read(24.0, 0.0).row);
    }
}

/// The levels are read where the share caps a pair, and not elsewhere: they
/// cost the models a solve.
#[test]
fn the_levels_are_read_only_where_the_share_caps() {
    let read = |p: &[f64], pi: &[f64], s2: f64| {
        let asked = std::cell::Cell::new(false);
        let gap = (p[0].ln() - p[1].ln()).abs();
        ClassRisk::new(1.0, ClassSeGate::LogOdds).add(
            class(p, pi, 0),
            class(p, pi, 1),
            gap,
            whole(s2),
            || {
                asked.set(true);
                0.0
            },
        );
        asked.get()
    };
    let rare = [0.99, 0.01];
    assert!(read(&rare, &rare, 24.0) && may_cap(&rare, &rare));
    assert!(!read(&EVEN, &EVEN, 24.0) && !may_cap(&EVEN, &EVEN));
    // Not at a sharp row of common classes, nor at the edge of the bound.
    assert!(!read(&[0.999, 0.001], &EVEN, 16.0));
    let near = [0.6, 0.4];
    assert!(!read(&near, &[0.75, 0.25], 1.0) && !may_cap(&near, &[0.75, 0.25]));
    assert!(read(&near, &[0.76, 0.24], 1.0) && may_cap(&near, &[0.76, 0.24]));
    // One pair of three is enough.
    assert!(may_cap(&[0.5, 0.45, 0.05], &[0.5, 0.49, 0.01]));
    assert!(!may_cap(&[0.4, 0.3, 0.3], &[0.4, 0.3, 0.3]));
}
