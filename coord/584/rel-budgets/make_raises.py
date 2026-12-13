"""Scratch (rel-budgets): RAISES.json for write_raises.py from the CI table.

Each reason: the cause, where the arm64 bisect placed it, the CI count
against 3d174eac1 (the last push whose Budgets run passed)."""

import json
from pathlib import Path

HERE = Path(__file__).parent
ci = {}
for line in (HERE / "ci-table.txt").read_text().splitlines():
    c, bud, before, now, vs_bud, vs_before = line.split()
    ci[c] = (int(bud), int(before), int(now), float(vs_before))

Q = {
    "glm": "`glm` under the log and logit links factors its system twice a row",
    "bocpd": "`bocpd`'s default warm-up holds more rows, and the prior it sets keeps more run lengths live",
    "htc": "The Hoeffding tree classifier's leaves go on learning after a split check that finds no split",
    "cc5": "A model's step reports why it withheld and each target's weight",
    "ar": "`ar` checks its fit's Gram for definiteness after every learned row",
    "dep": "`dependence` learns a held window's bin edges again where a margin has drifted from them",
    "hmm": "`hmm`'s prior under `full` targets the pooled within-state covariance",
    "real": "`realized` reads Lee and Mykland's flag against Student's t of the products behind sigma",
    "other": "The review's other fixes cost 2% to 8% a row",
    "kalman": "`kalman`'s EKF takes 125 to 278 ns a row at 5 features",
    "dds": "`ddsketch` collapses its lowest buckets at its cap",
}

CC5 = (
    "review 584 CC5 (f71add18b, merged at 25ae53c52; 4bf437a05 took part back): the step reads "
    "its own withheld reason and each target's weight before the row, a read the bank made on "
    "every row before and the model case, which counts the step alone, now counts"
)
why = {
    "glm_k20": ("glm", "review 584 B1b (5321bb2d7): before each row is scored the fit is re-solved at the penalty the row's features set, a second factorization of the 21-coefficient system every row under the log link; it stops a slope fitted on a feature's small first values being carried onto its first value of usual size (138 standard errors from the batch fit at 300 rows on a no-refit stream without it). arm64 37.1 -> 70.9 million a block, the re-solve's commit alone 37.8 -> 69.6 (expectile, which shares the penalty, unmoved by it)"),
    "bocpd": ("bocpd", "review 584 M16-6 (8d9d78d4c): the warm-up holds the rows that set the prior's scale until its relative standard error is 1/2 (9 rows at equal weight, 6 before at 4 features); on the case's blob stream the wider prior finds fewer breaks and about twice the run lengths stay live. arm64 9.05 -> 20.41 million a block at 8d9d78d4c, +0.3% at its parent; live runs at the block's ends 9 and 5 before it, 12 and 18 after"),
    "bocpd_full": ("bocpd", "review 584 M16-6 (8d9d78d4c), as bocpd's: the prior's scale set to a relative standard error of 1/2 keeps more run lengths live on the case's blob stream, each factoring a 4 x 4 scale a row. arm64 15.28 -> 24.82 million at 8d9d78d4c, -0.1% at its parent; live runs 5 and 2 before it, 5 and 13 after"),
    "hoeffding_tree_classifier": ("htc", "review 584 M20 (d206611b1): a leaf whose split check finds no split keeps its observers and goes on learning (no leaf stops for good), so every leaf keeps scoring naive Bayes and updating its observers; arm64 +57% at the merge fe4b8c5c9. HTCFIXNOTE"),
    "ar": ("ar", "review 584 M12 (3898fb900): the Gram's definiteness is checked by a Cholesky factorization after every learned row, not only until first definite, since decay can take a definite Gram back below the floor; with the noise gate, arm64 +21% at the B2 merges, and the step's report (CC5) +6% more"),
    "dependence": ("dep", "review 584 M14-9 and M14-7 (B2c, B2d): a held window's bin edges learned again where a margin has drifted (checked at the ranks' cadence, which B2d took from 13.4 to 5.2 microseconds a row) and the Miller-Madow term at Kish's size; arm64 +21% at d14470add, flat after"),
    "hmm": ("hmm", "review 584 M2 (cd7af8890, 0208f01b8): the prior under full targets the pooled within-state covariance, a factor form moving its prior on the coordinates' spread, each state's scale on a winsorized deviation; arm64 +13.7% at the B1 merges, +0.5% CC5"),
    "realized": ("real", "review 584 M4-1 (ec5a1fe4c): Lee and Mykland's flag read against Student's t, the products' squared weights kept beside their sums, arm64 +6.9%; and CC1 (25ae53c52), the clock window read at the row's own stamp, +7%"),
    "power_variation": ("real", "review 584 M4-1 (the products' squared-weight sums, as realized's) and CC1/CC2 (25ae53c52, f062b0e10: the window read at the row's own stamp, one span clock); arm64 +3.2%"),
    "expectile_k20": ("other", "review 584 M8 (335703345): expectile shares glm's penalty from the features' mean squares; arm64 +8.0% at the B1 merges"),
    "expectile_window": ("other", "review 584 M8 (335703345): expectile shares glm's penalty from the features' mean squares; arm64 +8.6% at the B1 merges, CC1 (the window at the row's stamp) +2%"),
    "lasso_k20": ("other", "review 584 M7-6 (89756a86f): lasso's floor reads its Gram's Kish size; arm64 +5% at the B merges, CC5 +1%"),
    "pca": ("other", "review 584 M19-6 (B3d): pca's test reads its critical value from the kurtosis (size 13-15% to about 1%); arm64 +4.5% at d14470add, CC5 +2%"),
    "vector_ar": ("other", "review 584 M12-5 (3898fb900): vector_ar reads its fits' noise gate; arm64 +3.6% at the B2 merges, CC5 +1.3%"),
    "hawkes": ("other", "review 584 M16-8, M16-3 (B2, B2c): hawkes' noise gate over its events' count and a node with no event struck from its system; arm64 +3.9%, CC1/CC5 +1.3%"),
    "sgd_huber_refit": ("other", "review 584 M6 (9f05ded98) and M19-8 (B3): sgd's capped step and the Huber span refit's rule; arm64 +1.7% at the M6 merge and +1.1% after"),
    "garch": ("other", "review 584 M3 and M4 (the start's gates on one level, X5-6's power-of-two scale): arm64 +6.5% at the M4 merge b1bdda4a4, +0.2% at the head after CC7 (690045569); CI's Linux count +4.6%, the part of it arm64 does not show unexplained (the allocator's share is the likeliest)"),
    "window_ewm_mean_running": ("other", "review 584 WIN-8 (B4, B4c): a windowed operator keeps its own anchor, so a null in one column no longer drifts another's; arm64 +4.8% at the B4 merges, CC +1.4%"),
    "window_ewm_mean_w10k": ("other", "review 584 WIN-8 (B4, B4c) and CC5: the window's per-operator anchor and the rows' reports; arm64 -1.0% at the head, CI's Linux count +4.4%"),
    "window_ewm_quantile_running": ("other", "review 584 WIN-8 (B4, B4c): a windowed operator keeps its own anchor; arm64 +2.9% at the B4 merges, +3.2% at the head"),
    "window_ewm_quantile_w10k": ("other", "review 584 WIN-8 (B4, B4c): a windowed operator keeps its own anchor; arm64 +2.0% at the head"),
    "window_ewm_sum_groups10k": ("other", "review 584 WIN-8 (B4, B4c): a windowed operator keeps its own anchor; arm64 +4.7% at the B4 merges, +4.0% at the head"),
    "window_ewm_sum_w10k": ("other", "review 584 WIN-8 (B4, B4c): a windowed operator keeps its own anchor; arm64 +0.8% at the head, CI's Linux count +4.6%"),
    "kalman": ("kalman", "review 584 M1 (the noise estimate the model's own, the weight scale in clock instants): the linear filter's share, arm64 +2.1% at the M1 merge, CC5 +1.8%"),
    "kalman_ekf_k5": ("kalman", "review 584 M1-1 (72dcf8a27, 31a65d069): the iterated EKF step takes Newton's step on the row's own curvature until the step reaches the index's rounding, where one Fisher step was taken; arm64 +47% at the M1 merge 6ff458aa7, CC5 +5%"),
    "kalman_ekf_k20": ("kalman", "review 584 M1-1: the iterated EKF step to the index's rounding; arm64 +16.8% at the M1 merge, CC5 +1.7%"),
    "kalman_ukf_merwe_k5": ("kalman", "review 584 M1-1: the unscented filter's iterated step; arm64 +11.1% at the M1 merge, CC5 +2.7%"),
    "kalman_ukf_merwe_k20": ("kalman", "review 584 M1-1: the unscented filter's iterated step; arm64 +5.7% at the M1 merge, CC5 +0.4%"),
    "kalman_ukf_scalar_k5": ("kalman", "review 584 M1-1: the unscented filter's iterated step; arm64 +13.5% at the M1 merge, CC5 +4.9%"),
    "kalman_ukf_scalar_k20": ("kalman", "review 584 M1-1: the unscented filter's iterated step; arm64 +10.8% at the M1 merge, CC5 +1.7%"),
}
for c in ["audit_continuous", "bank_ewridge_k5_groups", "bank_seqtest_groups", "ew_cov_k5", "ew_cov_lw_k5",
          "ewridge_gram_t10", "ewridge_k20", "ewridge_k5", "ftrl", "hoeffding_tree_regressor", "holt",
          "kmeans", "marginal", "poll_arrow_12", "poll_plain_12", "quantile", "seqtest", "spectral"]:
    why[c] = ("cc5", CC5)

# Fixed here, bit for bit, to below their budgets: tightened, not raised.
SKIP = {"hoeffding_tree_classifier", "ddsketch"}
# Fixed here in part: the raise is to CI's count times arm64's ratio.
ESTIMATE = {"holt": 644_234}
out = {}
for c, (b, before, now, vs) in ci.items():
    if now <= b * 1.02:
        continue
    if c in SKIP:
        continue
    q, reason = why[c]
    out[c] = {"reason": f"{reason}; CI's Linux count {before:,} -> {now:,} against 3d174eac1 ({vs:+.1f}%)", "changelog": Q[q]}
    if c in ESTIMATE:
        out[c]["to"] = ESTIMATE[c]
        out[c]["reason"] += (
            f"; less this change's skip of the level's decay where the target was seen on the row "
            f"before (bit for bit, arm64 668,048 -> 614,805): {ESTIMATE[c]:,}, CI's count times "
            "that ratio, an estimate until CI counts it"
        )
missing = [c for c, (b, _, now, _) in ci.items() if now > b * 1.02 and c not in why and c not in SKIP]
assert not missing, missing
(HERE / "raises.json").write_text(json.dumps(out, indent=1))
print(len(out), "raises")
