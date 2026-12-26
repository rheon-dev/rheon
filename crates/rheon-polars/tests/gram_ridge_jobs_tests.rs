//! A ridge job of `gramfit::fit_jobs` is its columns merged alone, its
//! coefficients and statistics laid over all the Grams' columns: with and
//! without an intercept, under a draw of signs and not.

use rheon_polars::Threads;
use rheon_polars::gramfit::{ColumnSet, JobFit, Pooling, SubsetJob, SubsetOut, fit_jobs};
use rheon_polars::rheon_core::gramfit::{
    GramArrays, OwnedGram, merge_within, ridge_fits, within_cross,
};

const K: usize = 5;

/// A Gram over `K` columns, the first a constant, of `rows` rows of numbers
/// that repeat no period, with one target.
fn gram(seed: u64, rows: usize) -> OwnedGram {
    let at = |i: usize, c: usize| ((seed as f64 + (i * K + c) as f64) * 0.618_034).fract();
    let z: Vec<f64> = (0..rows)
        .flat_map(|i| (0..K).map(move |c| if c == 0 { 1.0 } else { at(i, c) + c as f64 }))
        .collect();
    let y: Vec<f64> = (0..rows)
        .map(|i| 2.0 * z[i * K + 1] - z[i * K + 3] + at(i, K))
        .collect();
    let n = rows as f64;
    let mean = |f: &dyn Fn(usize) -> f64| (0..rows).map(f).sum::<f64>() / n;
    let means: Vec<f64> = (0..K).map(|c| mean(&|i| z[i * K + c])).collect();
    let ybar = mean(&|i| y[i]);
    let dz = |i: usize, c: usize| z[i * K + c] - means[c];
    let comoments: Vec<f64> = (0..K * K)
        .map(|e| mean(&|i| dz(i, e / K) * dz(i, e % K)))
        .collect();
    OwnedGram {
        k: K,
        weight_sum: n,
        means_by_target: means.clone(),
        cross_moments: (0..K).map(|c| mean(&|i| z[i * K + c] * y[i])).collect(),
        cross_centred: (0..K)
            .map(|c| mean(&|i| dz(i, c) * (y[i] - ybar)))
            .collect(),
        comoments,
        means,
        target_weights: vec![n],
        target_means: vec![ybar],
        target_vars: vec![mean(&|i| (y[i] - ybar).powi(2))],
        target_n_kish: vec![n],
        within: None,
    }
}

fn check(icept: Option<usize>, sign: &[f64]) {
    let owned = [gram(3, 40), gram(11, 55)];
    let views: Vec<GramArrays<'_>> = owned.iter().map(OwnedGram::arrays).collect();
    // Two sets, neither all the columns: the fit lays each over its own.
    let slots = [vec![3, 1], vec![4, 2]];
    let sets: Vec<ColumnSet> = slots
        .iter()
        .map(|s| ColumnSet {
            slots: s.clone(),
            weights: Vec::new(),
        })
        .collect();
    let jobs: Vec<SubsetJob> = (0..2)
        .map(|set| SubsetJob {
            subset: 0,
            target: 0,
            draw: 0,
            set,
        })
        .collect();
    let signs = if sign.is_empty() {
        Vec::new()
    } else {
        vec![sign.to_vec()]
    };
    let got = fit_jobs(
        &views,
        &[vec![0, 1]],
        &sets,
        &jobs,
        icept,
        &JobFit::Ridge {
            ridge: 0.01,
            standardize: false,
        },
        &Pooling::Within { signs },
        &Threads::new(Some(1)).unwrap(),
    )
    .unwrap();
    for (s, out) in slots.iter().zip(&got) {
        let SubsetOut::Ridge(fit) = out else {
            panic!("a ridge job gave a path")
        };
        let cols: Vec<usize> = icept.into_iter().chain(s.iter().copied()).collect();
        let mut alone = merge_within(&views, &cols, icept);
        if !sign.is_empty() {
            let cc = within_cross(&views, &cols, sign);
            alone.cross_moments.clone_from(&cc);
            alone.cross_centred = cc;
        }
        let want = &ridge_fits(
            &alone.arrays(),
            &[0],
            &(cols.len() - s.len()..cols.len()).collect::<Vec<_>>(),
            icept.map(|_| 0),
            0.01,
            false,
        )[0];
        let widen = |v: &[f64], fill: f64| {
            let mut all = vec![fill; K];
            for (q, &c) in cols.iter().enumerate() {
                all[c] = v[q];
            }
            all.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        };
        let bits = |v: &[f64]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        let what = format!("{icept:?} {sign:?} {s:?}");
        assert_eq!(bits(&fit.coef), widen(&want.coef, 0.0), "coef {what}");
        assert_eq!(bits(&fit.se), widen(&want.se, f64::NAN), "se {what}");
        assert_eq!(bits(&fit.t), widen(&want.t, f64::NAN), "t {what}");
        assert!(fit.coef[s[0]] != 0.0, "{what}");
    }
}

#[test]
fn each_ridge_job_is_its_columns_merged_alone_over_all_the_columns() {
    for icept in [Some(0), None] {
        check(icept, &[]);
        check(icept, &[1.0, -1.0]);
    }
}
