//! Cross-OS bucket and cumulative-mass comparison for a `LevelSketch` half.
//!
//! `LevelSketch` stores unscaled bucket weights (`real_weight / scale`, with
//! `RENORM = 2^-64`) on each sign half (`neg`, `pos`), and `LevelSketch::shift`
//! (`Side32::spread`) redistributes each bucket's weight across destination
//! bucket edges by linear overlap `(b - a) / (x1 - x0)`. When another
//! platform's `exp2` differs by 1 ulp (e.g. glibc vs Apple `exp2(-0.3)`, which
//! sits `0.0015 ulp` from halfway), a fit or origin shift `by` and the half's
//! `anchor` perturb continuously by `O(1e-15)`. Moving a narrow bucket of
//! unscaled weight `W` and width `Δx` across a shared destination edge moves
//! mass with sensitivity `∂w / ∂by = ±W / Δx`: on `online_bagging_quantile`,
//! `pos.buckets[151]` (`k = 9`, `pos.total = 440.1408`) moved by `+1.393e-12`
//! on Linux x86-64 — `1.28×` over `TOL * (1 + |w_151|) = 1.089e-12`, yet only
//! `3.17e-15 * pos.total` (**`24.5 ulps` of `pos.total`**), `316×` under
//! `TOL = 1e-12`.
//!
//! Because mass lost from one bucket enters the adjacent bucket across their
//! shared edge, the `1 / Δx` factor cancels identically in the cumulative
//! distribution (`Σ_{j <= i} w_j`) and in every quantile / `LevelSketch::off()`
//! read (`ΔQ ~ Δx · (δw / total) = (W / total) · δby <= δby ~ 1e-15`). Under
//! 30 harsh random perturbation draws (`±1..±15 ulp` on `exp2`, 5×–15× harsher
//! than Apple/glibc and 3×–5× harsher than Windows `ucrtbase.dll`), the worst
//! single bucket (`pos[154]` on member 0, `pos[117]` on member 1) moved by
//! `1.89e-13 * total` (**`1,264 ulps` of `total`**) and the worst cumulative
//! mass diff was `1.92e-13 * total`, while predictions moved by at most
//! `1.99e-14`.
//!
//! Cross-OS (`bound > 0.0`) comparisons therefore hold a `LevelSketch` half's
//! `"buckets"` (and no other array: `SignedEwQuantile` / `iqr` / `mad` stay
//! untouched) to `bound * total` (`TOL * total = 1e-12 * total`, matching
//! `LevelSketch`'s own `PRUNE = 1e-12 * total` and `total`'s own tolerance,
//! with `316×` headroom over Linux CI and `5.3×` over the harsh 15-ulp Monte
//! Carlo) on **both** each individual bucket and the cumulative prefix sum at
//! every index `i` (blocking constructive error drift across buckets). Same-OS
//! checks (`bound == 0.0`) remain 100% bit-exact. The companion unit test
//! `a_last_bit_of_the_shift_or_decay_moves_buckets_not_reads` in
//! `stats/signed/level/tests.rs` holds the underlying `W / Δx · δby` vs
//! `O(δby)` read cancellation directly on `LevelSketch`.

use rmpv::Value as V;

fn number(map: &[(V, V)], key: &str) -> Option<f64> {
    map.iter()
        .find(|(k, _)| k.as_str() == Some(key))
        .and_then(|(_, v)| match v {
            V::F64(x) => Some(*x),
            _ => None,
        })
}

/// Whether `at` names one sign half of a `LevelSketch` (`."sketch"."neg"` or
/// `."sketch"."pos"`).
fn is_level_sketch_half(at: &str) -> bool {
    at.ends_with(".\"sketch\".\"neg\"") || at.ends_with(".\"sketch\".\"pos\"")
}

/// Compares a `LevelSketch` half's `"buckets"` cross-OS (`bound > 0.0`) by
/// both per-bucket and cumulative-mass bounds scaled by the half's `"total"`.
///
/// Returns `None` when `bound == 0.0`, when the field is not a `LevelSketch`
/// half's `"buckets"`, or when `want_map` has no positive finite `"total"`
/// (leaving `first_difference`'s normal comparison in charge). Otherwise
/// returns `Some(None)` when every bucket and every cumulative prefix sum
/// agrees within `bound * total`, or `Some(Some(reason))` on the first
/// violation.
pub(super) fn difference(
    at: &str,
    key: &V,
    got: &V,
    want: &V,
    want_map: &[(V, V)],
    bound: f64,
) -> Option<Option<String>> {
    if !(bound > 0.0 && key.as_str() == Some("buckets") && is_level_sketch_half(at)) {
        return None;
    }
    let total = number(want_map, "total").filter(|t| t.is_finite() && *t > 0.0)?;
    let field = format!("{at}.{key}");
    let (V::Array(g), V::Array(w)) = (got, want) else {
        return Some(Some(format!("{field}: {got} against {want}")));
    };
    if g.len() != w.len() {
        return Some(Some(format!(
            "{field}: {} entries against {}",
            g.len(),
            w.len()
        )));
    }
    let mass_bound = bound * total;
    let (mut cum_g, mut cum_w) = (0.0_f64, 0.0_f64);
    for (i, (gv, wv)) in g.iter().zip(w).enumerate() {
        let (V::F64(gi), V::F64(wi)) = (gv, wv) else {
            return Some(Some(format!("{field}[{i}]: {gv} against {wv}")));
        };
        if !(gi.is_finite() && wi.is_finite()) {
            return Some(Some(format!("{field}[{i}]: {gi:e} against {wi:e}")));
        }
        let diff = (*gi - *wi).abs();
        if !(super::agree(*gi, *wi, bound) || diff <= mass_bound) {
            return Some(Some(format!(
                "{field}[{i}]: {gi:e} against {wi:e} (diff {diff:e}, bound {mass_bound:e} \
                 of total {total:e})"
            )));
        }
        cum_g += *gi;
        cum_w += *wi;
        let cdf_diff = (cum_g - cum_w).abs();
        if !cdf_diff.is_finite() || cdf_diff > mass_bound {
            return Some(Some(format!(
                "{field}[{i}]: cumulative mass {cum_g:e} against {cum_w:e} \
                 (diff {cdf_diff:e}, bound {mass_bound:e} of total {total:e})"
            )));
        }
    }
    Some(None)
}

#[cfg(test)]
mod tests {
    use rmpv::Value as V;

    fn side(buckets: &[f64], total: f64) -> V {
        V::Map(vec![
            (
                "buckets".into(),
                V::Array(buckets.iter().copied().map(V::F64).collect()),
            ),
            ("lo".into(), V::from(-142)),
            ("total".into(), V::F64(total)),
            ("at".into(), V::from(8)),
            ("below".into(), V::F64(0.0)),
            ("anchor".into(), V::F64(0.060_907_187_220_608_35)),
        ])
    }

    fn level_store(half_key: &str, half: V) -> V {
        V::Map(vec![(
            "sketch".into(),
            V::Map(vec![
                (half_key.into(), half),
                ("zero".into(), V::F64(0.0)),
                ("scale".into(), V::F64(0.017_948_411_796_828_68)),
            ]),
        )])
    }

    /// Observed Linux `online_bagging_quantile` `pos[151]` (`+1.393e-12`,
    /// `24.5 ulps` of `pos.total = 440.14`) and `pos[154]` mass sloshing pass
    /// cross-OS (`bound = TOL`), while the same shift fails on same-OS
    /// (`bound = 0.0`) and on any non-`LevelSketch` path (`mad`, `iqr`).
    #[test]
    fn level_sketch_mass_sloshing_passes_cross_os_and_stays_strict_elsewhere() {
        let total = 440.140_816_622_760_67;
        // Buckets around pos[150..=154] from `online_bagging_quantile` member 0.
        let want_buckets = [
            99.494_817_940_022_4,
            8.863_335_229_645_572e-2,
            3.613_963_131_755_57,
            11.020_158_697_399_38,
            1.081_636_289_110_764,
        ];
        // Mass sloshes across edges: pos[151] moves by +1.393e-12 (observed
        // Linux CI diff, 1.28x over TOL*(1+|w|)) and pos[154] by +2.53e-11
        // (worst-case harsh Monte Carlo diff), offset by neighbors so
        // cumulative mass stays within 1e-13 * total.
        let slosh_151 = 8.863_335_229_784_886e-2 - want_buckets[1];
        let slosh_154 = 2.53e-11;
        let got_buckets = [
            want_buckets[0],
            want_buckets[1] + slosh_151,
            want_buckets[2] - slosh_151,
            want_buckets[3] - slosh_154,
            want_buckets[4] + slosh_154,
        ];
        // Both buckets fail plain elementwise `agree(..., TOL)`.
        assert!(!super::super::agree(
            got_buckets[1],
            want_buckets[1],
            super::super::TOL
        ));
        assert!(!super::super::agree(
            got_buckets[4],
            want_buckets[4],
            super::super::TOL
        ));

        for half_key in ["pos", "neg"] {
            let got = level_store(half_key, side(&got_buckets, total));
            let want = level_store(half_key, side(&want_buckets, total));
            assert_eq!(
                super::super::first_difference(&got, &want, super::super::TOL, "level[0]"),
                None,
                "{half_key}: sloshing within TOL * total should pass cross-OS"
            );

            // Same-OS (`bound == 0.0`) remains bit-exact: even a 1-ulp diff fails.
            let mut one_ulp = want_buckets;
            one_ulp[1] = one_ulp[1].next_up();
            let got_ulp = level_store(half_key, side(&one_ulp, total));
            let why = super::super::first_difference(&got_ulp, &want, 0.0, "level[0]")
                .expect("bound == 0.0 must reject a 1-ulp diff");
            assert!(
                why.starts_with(&format!(
                    "level[0].\"sketch\".\"{half_key}\".\"buckets\"[1]"
                )),
                "{why}"
            );

            // A per-bucket jump past TOL * total fails even if offset next door.
            let mut too_big = want_buckets;
            let over = 1.5 * super::super::TOL * total;
            too_big[1] += over;
            too_big[2] -= over;
            let got_big = level_store(half_key, side(&too_big, total));
            let why =
                super::super::first_difference(&got_big, &want, super::super::TOL, "level[0]")
                    .expect("per-bucket diff past TOL * total must fail");
            assert!(
                why.starts_with(&format!(
                    "level[0].\"sketch\".\"{half_key}\".\"buckets\"[1]"
                )),
                "{why}"
            );
        }

        // Non-LevelSketch paths (`mad`, `iqr`, `sketch_other`) are untouched and
        // still fail under plain `agree`.
        for parent in ["mad", "iqr", "other_sketch"] {
            let wrap = |b: &[f64]| {
                V::Map(vec![(
                    parent.into(),
                    V::Map(vec![("pos".into(), side(b, total))]),
                )])
            };
            let why = super::super::first_difference(
                &wrap(&got_buckets),
                &wrap(&want_buckets),
                super::super::TOL,
                "state",
            )
            .unwrap_or_else(|| panic!("{parent} must not use level_buckets"));
            assert!(
                why.starts_with(&format!("state.\"{parent}\".\"pos\".\"buckets\"[1]")),
                "{why}"
            );
        }

        // `"total"` itself is still held to plain `agree`.
        let far_total = level_store("pos", side(&want_buckets, total * (1.0 + 1e-9)));
        let want = level_store("pos", side(&want_buckets, total));
        let why = super::super::first_difference(&far_total, &want, super::super::TOL, "level[0]")
            .expect("total moved by 1e-9 must fail");
        assert!(
            why.starts_with("level[0].\"sketch\".\"pos\".\"total\""),
            "{why}"
        );
    }

    /// Constructive drift across buckets that each stay well inside the
    /// per-bucket tolerance (and even inside plain `agree`) is caught by the
    /// cumulative CDF bound `|cum_g - cum_w| <= bound * total`.
    #[test]
    fn constructive_cumulative_drift_fails() {
        let total = 100.0;
        let bound = super::super::TOL;
        let n = 200usize;
        let want_buckets = vec![total / n as f64; n];
        // Each bucket moves by 1% of `bound * total` (= 1e-12, inside plain
        // `agree` too since `1e-12 <= 1e-12 * 1.5`), summing to `2.0 * bound * total`.
        let step = 0.01 * bound * total;
        let got_buckets: Vec<f64> = want_buckets.iter().map(|w| w + step).collect();
        assert!(super::super::agree(got_buckets[0], want_buckets[0], bound));

        let got = level_store("pos", side(&got_buckets, total));
        let want = level_store("pos", side(&want_buckets, total));
        let why = super::super::first_difference(&got, &want, bound, "level[0]")
            .expect("constructive cumulative drift past bound * total must fail");
        assert!(
            why.contains("cumulative mass"),
            "expected cumulative-mass failure, got: {why}"
        );
        assert!(
            why.starts_with("level[0].\"sketch\".\"pos\".\"buckets\"["),
            "{why}"
        );
    }

    /// Wrong lengths, NaN, infinities, and non-f64 entries fail strictly.
    #[test]
    fn wrong_length_and_non_finite_buckets_fail() {
        let total = 440.0;
        let bound = super::super::TOL;
        let want = level_store("pos", side(&[100.0, 200.0, 140.0], total));

        // Wrong length.
        let short = level_store("pos", side(&[100.0, 340.0], total));
        let why = super::super::first_difference(&short, &want, bound, "level[0]")
            .expect("mismatched bucket length must fail");
        assert!(why.contains("2 entries against 3"), "{why}");

        // NaN and infinities fail even when both sides hold the same non-finite value.
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let got_bad = level_store("pos", side(&[100.0, bad, 140.0], total));
            let why = super::super::first_difference(&got_bad, &want, bound, "level[0]")
                .unwrap_or_else(|| panic!("{bad} against finite must fail"));
            assert!(
                why.starts_with("level[0].\"sketch\".\"pos\".\"buckets\"[1]"),
                "{why}"
            );
            let same_bad = level_store("pos", side(&[100.0, bad, 140.0], total));
            let why = super::super::first_difference(&got_bad, &same_bad, bound, "level[0]")
                .unwrap_or_else(|| panic!("{bad} against {bad} must fail"));
            assert!(
                why.starts_with("level[0].\"sketch\".\"pos\".\"buckets\"[1]"),
                "{why}"
            );
        }

        // Non-f64 entry fails.
        let non_f64 = level_store(
            "pos",
            V::Map(vec![
                (
                    "buckets".into(),
                    V::Array(vec![V::F64(100.0), V::from(200), V::F64(140.0)]),
                ),
                ("lo".into(), V::from(-142)),
                ("total".into(), V::F64(total)),
                ("at".into(), V::from(8)),
                ("below".into(), V::F64(0.0)),
                ("anchor".into(), V::F64(0.06)),
            ]),
        );
        let why = super::super::first_difference(&non_f64, &want, bound, "level[0]")
            .expect("non-f64 bucket entry must fail");
        assert!(
            why.starts_with("level[0].\"sketch\".\"pos\".\"buckets\"[1]"),
            "{why}"
        );
    }
}
