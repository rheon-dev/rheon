//! The values an open merge rounds from its exact sums, against the pooled
//! moments of all the rows written out.

use super::*;

/// `n` rows of three columns with different means and spreads.
fn rows(n: usize, seed: u64) -> Vec<[f64; 3]> {
    let mut g = crate::SplitMix64::new(seed);
    let mut unit = move || ((g.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
    (0..n)
        .map(|_| {
            let f = unit() - 0.5;
            [
                10.0 + f + unit(),
                -3.0 + 2.0 * f + unit() - 0.5,
                unit() * 4.0,
            ]
        })
        .collect()
}

fn state(rows: &[[f64; 3]]) -> EwCov {
    let mut cov = EwCov::new(3);
    for x in rows {
        cov.update(x, 1.0, 1.0);
    }
    cov
}

/// The mean and the co-moments `Σ (x_i − m_i)(x_j − m_j) / n` of `rows`.
fn pooled(rows: &[[f64; 3]]) -> (Vec<f64>, Vec<f64>) {
    let n = rows.len() as f64;
    let mean: Vec<f64> = (0..3)
        .map(|i| rows.iter().map(|r| r[i]).sum::<f64>() / n)
        .collect();
    let mut c = Vec::new();
    for i in 0..3 {
        for j in 0..=i {
            c.push(
                rows.iter()
                    .map(|r| (r[i] - mean[i]) * (r[j] - mean[j]))
                    .sum::<f64>()
                    / n,
            );
        }
    }
    (mean, c)
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-13 * b.abs().max(1.0)
}

/// Merged shards' weight, squared-weight sum, means and co-moments are those
/// of all their rows: the packed lower triangle in the order (0,0), (1,0),
/// (1,1), (2,0), and so on, the mean in two parts.
#[test]
fn a_merges_moments_are_those_of_all_the_rows() {
    let all = rows(31, 7);
    let (a, b) = all.split_at(12);
    let (x, y) = (state(a), state(b));
    let open = OpenEwCov::merge_all(&[
        &OpenEwCov::of_ewcov(&x).unwrap(),
        &OpenEwCov::of_ewcov(&y).unwrap(),
    ])
    .unwrap();
    let (w, q, hi, lo, c) = open.moments();
    let (mean, cross) = pooled(&all);
    assert_eq!(w, 31.0);
    assert_eq!(q, Some(31.0));
    assert_eq!((hi.len(), lo.len(), c.len()), (3, 3, 6));
    for i in 0..3 {
        assert!(close(hi[i] + lo[i], mean[i]), "{i}: {} {}", hi[i], mean[i]);
        assert!(lo[i].abs() <= f64::EPSILON * hi[i].abs(), "{i}: {}", lo[i]);
    }
    for (k, (got, want)) in c.iter().zip(&cross).enumerate() {
        assert!(close(*got, *want), "slot {k}: {got} vs {want}");
    }
    // A diagonal state keeps the variances, one slot a column.
    let diag = |rows: &[[f64; 3]]| {
        let mut d = EwCovDiag::with_precision_prior(3, 1e-2).unwrap();
        for r in rows {
            d.update(r, 1.0, 1.0);
        }
        OpenEwCov::of_ewcov_diag(&d).unwrap()
    };
    let (_, _, hi_d, _, v) = OpenEwCov::merge_all(&[&diag(a), &diag(b)])
        .unwrap()
        .moments();
    assert_eq!(v.len(), 3);
    for i in 0..3 {
        assert!(close(hi_d[i], mean[i]));
        let want = cross[i * (i + 3) / 2];
        assert!(close(v[i], want), "{i}: {} vs {want}", v[i]);
    }
}

/// A merge of states with no rows has no moments: zeros of the state's
/// shape.
#[test]
fn a_merge_without_weight_has_zero_moments() {
    let empty = OpenEwCov::of_ewcov(&EwCov::new(3)).unwrap();
    let (w, q, hi, lo, c) = OpenEwCov::merge_all(&[&empty, &empty]).unwrap().moments();
    assert_eq!((w, q), (0.0, Some(0.0)));
    assert_eq!((hi, lo, c), (vec![0.0; 3], vec![0.0; 3], vec![0.0; 6]));
}

type Big = dashu_float::FBig<dashu_float::round::mode::HalfEven>;

fn big(x: f64) -> Big {
    Big::try_from(x)
        .expect("a finite input")
        .with_precision(2200)
        .value()
}

fn expansion(v: &[f64]) -> Expansion {
    let mut e = Expansion::new();
    for &x in v {
        e.add(x);
    }
    e
}

/// The quotient of two exact sums rounded once, against 2,200-bit
/// arithmetic, ties to even.
#[test]
fn a_quotient_of_exact_sums_is_rounded_once_ties_to_even() {
    let mut g = crate::SplitMix64::new(11);
    let mut part = |span: i64| {
        let e = (g.next_u64() % (2 * span as u64 + 1)) as i64 - span;
        let s = if g.next_u64() & 1 == 0 { 1.0 } else { -1.0 };
        s * (1.0 + g.uniform()) * 2f64.powf(e as f64)
    };
    let exact = |v: &[f64]| v.iter().fold(Big::ZERO, |s, &x| s + big(x));
    for case in 0..400 {
        let num = [
            part(30),
            part(30) * 2f64.powi(-60),
            part(30) * 2f64.powi(-120),
        ];
        let den = [part(10).abs() + 4096.0, part(5) * 2f64.powi(-50)];
        let n = expansion(&num);
        let d = expansion(&den);
        let want = (exact(&num) / exact(&den)).to_f64().value();
        assert_eq!(
            div_rn(&n, d.parts(), d.value()),
            want,
            "case {case}: {num:?} {den:?}"
        );
    }
    // Exact halves round to the even neighbour, either way, and either sign.
    let (half, ulp) = (2f64.powi(-53), 2f64.powi(-52));
    for (num, want) in [
        (vec![3.0, 3.0 * half], 1.0),
        (vec![3.0, 3.0 * ulp, 3.0 * half], 1.0 + 2.0 * ulp),
        (vec![-3.0, -3.0 * half], -1.0),
        (vec![-3.0, -3.0 * ulp, -3.0 * half], -1.0 - 2.0 * ulp),
        // Just off the half goes to the nearer.
        (vec![3.0, 3.0 * half, 2f64.powi(-100)], 1.0 + ulp),
        (vec![3.0, 3.0 * half, -(2f64.powi(-100))], 1.0),
    ] {
        assert_eq!(div_rn(&expansion(&num), &[3.0], 3.0), want, "{num:?}");
    }
    assert_eq!(div_rn(&Expansion::new(), &[3.0], 3.0), 0.0);
    // A quotient past the normal doubles is that of the rounded values.
    assert_eq!(
        div_rn(&expansion(&[1e300]), &[1e-100], 1e-100),
        f64::INFINITY
    );
}

#[test]
fn the_sign_of_an_expansion_is_that_of_its_largest_part() {
    assert_eq!(sign(&Expansion::new()), 0);
    assert_eq!(sign(&expansion(&[1.0, -2f64.powi(-60)])), 1);
    assert_eq!(sign(&expansion(&[-1.0, 2f64.powi(-60)])), -1);
}

/// A weighted, prior-ridged state opened and finalized is itself, to the
/// byte, with a block size and without.
#[test]
fn one_state_opened_and_finalized_is_itself() {
    let named = |c: &EwCov| rmp_serde::to_vec_named(c).unwrap();
    for (prior, block) in [(None, 0usize), (Some(0.5), 0), (Some(2.0), 4)] {
        for runs in [false, true] {
            let mut cov = match prior {
                Some(p) => EwCov::with_precision_prior(3, p).unwrap(),
                None => EwCov::new(3),
            };
            if !runs {
                cov = cov.without_runs();
            }
            if block > 0 {
                cov.set_block_rows(block);
            }
            for (i, x) in rows(9, 21).iter().enumerate() {
                cov.update(x, 1.0, 0.5 + (i % 4) as f64);
            }
            let open = OpenEwCov::of_ewcov(&cov).unwrap();
            let back = open.to_ewcov().unwrap();
            assert_eq!(back.keeps_runs(), runs);
            assert_eq!(back.block_rows(), block);
            // The runs are not mergeable: a finalized state starts them
            // over. The prior's scale is `s·W / W`, within a rounding of `s`.
            let was = cov.flushed();
            let k = 3;
            assert_eq!(back.n_eff().to_bits(), was.n_eff().to_bits());
            assert_eq!(back.q_sum(), was.q_sum());
            assert_eq!(back.rows_learned(), was.rows_learned());
            assert_eq!(back.has_precision_prior(), was.has_precision_prior());
            assert!(close(back.precision_scale(), was.precision_scale()));
            for i in 0..k {
                assert_eq!(back.mean(i).to_bits(), was.mean(i).to_bits(), "{i}");
                assert_eq!(back.means_lo()[i], was.means_lo()[i], "{i}");
                for j in 0..k {
                    assert_eq!(
                        back.comoments().get(k, i, j).to_bits(),
                        was.comoments().get(k, i, j).to_bits()
                    );
                }
            }
            if prior.is_none() && !runs {
                assert_eq!(named(&back), named(&was), "{block}");
            }
            assert!(open.to_ewcov_diag().is_err());
        }
    }
    let mut diag = EwCovDiag::with_precision_prior(3, 0.25).unwrap();
    for x in rows(9, 22) {
        diag.update(&x, 1.0, 2.0);
    }
    let open = OpenEwCov::of_ewcov_diag(&diag).unwrap();
    let back = open.to_ewcov_diag().unwrap();
    assert_eq!(back.n_eff().to_bits(), diag.n_eff().to_bits());
    assert_eq!(back.q_sum(), diag.q_sum());
    assert_eq!(back.rows_learned(), diag.rows_learned());
    assert_eq!(back.keeps_runs(), diag.keeps_runs());
    assert!(close(back.precision_scale(), diag.precision_scale()));
    for i in 0..3 {
        assert_eq!(back.mean(i).to_bits(), diag.mean(i).to_bits(), "{i}");
        assert_eq!(
            back.comoment(i).to_bits(),
            diag.comoment(i).to_bits(),
            "{i}"
        );
    }
    assert!(open.to_ewcov().is_err());
}

/// A merge keeps the least first-row weight and counts every shard's rows.
#[test]
fn a_merge_keeps_the_least_first_weight_and_counts_rows() {
    let shard = |seed, w: f64, n| {
        let mut cov = EwCov::new(3);
        for (i, x) in rows(n, seed).iter().enumerate() {
            cov.update(x, 1.0, if i == 0 { w } else { 1.0 });
        }
        OpenEwCov::of_ewcov(&cov).unwrap()
    };
    let (a, b, c) = (shard(1, 5.0, 4), shard(2, 3.0, 6), shard(3, 7.0, 2));
    let m = OpenEwCov::merge_all(&[&a, &b, &c]).unwrap();
    assert_eq!(m.rows, 12);
    assert_eq!(m.first_weight, b.first_weight);
    let w = m.w.to_f64();
    let first = m.first_weight.unwrap();
    assert!((first - 3.0).abs() < 1e-14, "{first}");
    assert_eq!(m.precision_scale(w), first / w);
    let none = OpenEwCov::of_ewcov(&EwCov::new(3)).unwrap();
    for pair in [[&none, &b], [&b, &none]] {
        let merged = OpenEwCov::merge_all(&pair).unwrap();
        assert_eq!(merged.first_weight, b.first_weight);
    }
    assert_eq!(none.first_weight, None);
    for (w, first, want) in [
        (10.0, Some(2.0), 0.2),
        (0.0, Some(2.0), 1.0),
        (-1.0, Some(2.0), 1.0),
        (10.0, Some(0.0), 1.0),
        (10.0, None, 1.0),
        (10.0, Some(f64::INFINITY), 1.0),
        (1e-300, Some(1e300), 1.0),
    ] {
        let mut s = a.clone();
        s.first_weight = first;
        assert_eq!(s.precision_scale(w), want, "{w} {first:?}");
    }
}

/// Parts of another shape or setting are refused, each by name, as is an
/// empty slice; a part without squared weights leaves the merge without.
#[test]
fn a_merge_refuses_parts_that_do_not_fit() {
    let mut cov = EwCov::new(3);
    cov.update(&[1.0, 2.0, 3.0], 1.0, 1.0);
    let a = OpenEwCov::of_ewcov(&cov).unwrap();
    let refused = |b: &OpenEwCov, why: &str| {
        let e = OpenEwCov::merge_all(&[&a, b]).unwrap_err();
        assert!(e.contains(why), "{why}: {e}");
    };
    assert!(
        OpenEwCov::merge_all(&[])
            .unwrap_err()
            .contains("empty slice")
    );
    let mut b = a.clone();
    b.schema += 1;
    refused(&b, "schema");
    refused(
        &OpenEwCov::of_ewcov(&EwCov::new(2)).unwrap(),
        "column count",
    );
    let mut b = a.clone();
    b.diag = true;
    refused(&b, "column count");
    let mut b = a.clone();
    b.precision_prior = 0.5;
    refused(&b, "precision_prior");
    let mut b = a.clone();
    b.keeps_runs = !a.keeps_runs;
    refused(&b, "keep runs");
    let mut b = a.clone();
    b.block_rows = 3;
    refused(&b, "block size");
    let mut b = a.clone();
    b.q = None;
    assert!(OpenEwCov::merge_all(&[&a, &b]).unwrap().q.is_none());
    assert!(OpenEwCov::merge_all(&[&b, &a]).unwrap().q.is_none());
    assert!(OpenEwCov::merge_all(&[&a, &a]).unwrap().q.is_some());
}

/// 272 bytes an accumulator: the weight, the squared weight, a mean sum a
/// column, and two co-moment sums a slot.
#[test]
fn the_bytes_are_an_accumulator_each() {
    let full = OpenEwCov::of_ewcov(&EwCov::new(4)).unwrap();
    assert_eq!(full.state_bytes(), 272 * (1 + 1 + 4 + 10 + 10));
    let mut without = full.clone();
    without.q = None;
    assert_eq!(without.state_bytes(), 272 * (1 + 4 + 10 + 10));
    let diag = OpenEwCov::of_ewcov_diag(&EwCovDiag::with_precision_prior(4, 1.0).unwrap()).unwrap();
    assert_eq!(diag.state_bytes(), 272 * (1 + 1 + 4 + 4 + 4));
}

/// An accumulator saves as the words its value reaches and reads back to the
/// word, negative or not; words that do not fit are refused.
#[test]
fn an_accumulator_saves_and_reads_back_to_the_word() {
    let acc = |v: &[f64]| {
        let mut a = SuperAcc::new();
        for &x in v {
            a.add_f64(x);
        }
        a
    };
    for v in [
        vec![],
        vec![1.0],
        vec![-1.0],
        vec![1e300, -3.0, 5e-324],
        vec![-1e-300],
        vec![2f64.powi(63), 2f64.powi(64)],
    ] {
        let a = acc(&v);
        let bytes = rmp_serde::to_vec_named(&a).unwrap();
        let back: SuperAcc = rmp_serde::from_slice(&bytes).unwrap();
        assert_eq!(back, a, "{v:?}");
        assert!(bytes.len() < 200, "{v:?}: {} bytes", bytes.len());
    }
    let words = |neg: bool, start: u32, words: Vec<u64>| {
        rmp_serde::from_slice::<SuperAcc>(
            &rmp_serde::to_vec_named(&Words { neg, start, words }).unwrap(),
        )
    };
    assert!(words(false, 33, vec![1]).is_ok());
    assert!(words(false, 33, vec![1, 2]).is_err());
    assert!(words(false, 40, vec![]).is_err());
    assert!(words(true, 34, vec![]).is_err());
    assert!(words(false, 33, vec![u64::MAX]).is_err());
    assert!(words(true, 33, vec![1]).is_err());
    assert_eq!(words(true, 0, vec![]).unwrap(), acc(&[-5e-324]));
}

/// A quotient of the rounded sums can fall two doubles from the answer, on
/// either side: the neighbours are walked until the remainder changes sign.
#[test]
fn a_quotient_two_doubles_from_the_rounded_one_is_found() {
    // (numerator parts, denominator parts, the quotient correctly rounded),
    // from exact rational arithmetic.
    let cases = [
        (
            [1.061_615_963_968_920_4, 8.326_672_684_688_674e-17],
            [1.345_704_275_708_979_9, -1.109_112_801_600_531_4e-16],
            0.788_892_465_552_739_5,
        ),
        (
            [1.146_386_534_308_364, -1.109_112_801_600_531_4e-16],
            [1.250_035_122_400_259, -1.110_223_024_625_156_5e-16],
            0.917_083_459_308_828_1,
        ),
    ];
    for (num, den, want) in cases {
        let num = expansion(&num);
        let den_value = den[0] + den[1];
        let got = div_rn(&num, &[den[1], den[0]], den_value);
        assert_eq!(got, want);
        assert!((got.to_bits() as i64 - (num.value() / den_value).to_bits() as i64).abs() >= 2);
    }
}

/// A sum past the largest double saves and reads back: its top word is
/// neither all zeros nor all ones.
#[test]
fn a_sum_past_the_largest_double_saves_and_reads_back() {
    for doublings in [15, 16, 40] {
        let mut a = SuperAcc::new();
        a.add_f64(f64::MAX);
        for _ in 0..doublings {
            let b = a;
            a.merge_assign(&b);
        }
        let back: SuperAcc = rmp_serde::from_slice(&rmp_serde::to_vec_named(&a).unwrap()).unwrap();
        assert_eq!(back, a, "{doublings}");
    }
}

/// The remainder of a quotient is `num - q * den` exactly, part by part.
#[test]
fn a_remainder_is_the_numerator_less_the_quotient_times_the_denominator() {
    let num = expansion(&[3.0, 2f64.powi(-60)]);
    let den = [2f64.powi(-70), 1.0 + f64::EPSILON];
    for q in [0.1, -3.0, 1.0 + 2f64.powi(-40)] {
        let got = residual(&num, q, &den);
        let want = den
            .iter()
            .fold(big(3.0) + big(2f64.powi(-60)), |s, &d| s - big(q) * big(d));
        let sum = got.parts().iter().fold(big(0.0), |s, &p| s + big(p));
        assert_eq!(sum, want, "q {q}");
    }
}

/// A quotient whose numerator and denominator are both huge, or divide
/// without remainder, is found from the rounded quotient.
#[test]
fn a_quotient_of_huge_or_exactly_dividing_sums_is_exact() {
    for (num, den, want) in [(1e200, 1e200, 1.0), (6.0, 3.0, 2.0), (1e-200, 4e-200, 0.25)] {
        assert_eq!(
            div_rn(&expansion(&[num]), &[den], den),
            want,
            "{num} / {den}"
        );
    }
}

/// The prior's scale is the first shard's weight over the merged weight, and 1
/// where that is not a positive finite number.
#[test]
fn the_priors_scale_is_the_first_weight_over_the_merged_weight() {
    let open = |first: Option<f64>| {
        let mut o = OpenEwCov::of_ewcov(&EwCov::new(2).without_runs()).unwrap();
        o.first_weight = first;
        o
    };
    assert_eq!(open(Some(2.0)).precision_scale(8.0), 0.25);
    assert_eq!(open(Some(8.0)).precision_scale(2.0), 4.0);
    assert_eq!(open(Some(1e-200)).precision_scale(2e-200), 0.5);
    assert_eq!(open(Some(1e-300)).precision_scale(1e300), 1.0);
    assert_eq!(open(Some(2.0)).precision_scale(0.0), 1.0);
    assert_eq!(open(None).precision_scale(2.0), 1.0);
}

/// Where `q * den` is subnormal, the next double down has the same rounded
/// product and so a remainder of 0 too: the exact quotient is kept.
#[test]
fn an_exact_quotient_with_a_subnormal_product_is_kept() {
    // 2^-1064 over 2^-332 is 2^-732.
    let (num, den) = (f64::from_bits(1 << 10), f64::from_bits((1023 - 332) << 52));
    assert_eq!(
        div_rn(&expansion(&[num]), &[den], den),
        f64::from_bits((1023 - 732) << 52)
    );
}
