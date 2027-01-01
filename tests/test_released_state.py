"""A state written by a released wheel meets this build as the release policy
says it will (docs/PLAN.md tasks 109 and 198).

The releases before 1.0 are listed here; every 1.x release is read from
PyPI's JSON when the suite is collected (``data.pypi_releases``), so a
release is held from the moment it is uploaded, with no commit after it
(task 317). Each release is installed from PyPI into the cache
``scripts/compare_release.py`` keeps (``.cache/release-compare/<version>``),
and ``scripts/release_probe.py --states`` runs under it: every spec of the
release comparison's workload -- every kind the release has -- fitted on the first
half of its stream and saved.

**Before 1.0, a released file is refused by its version.** The bank's minimum
schema (``MIN_BANK_SCHEMA_VERSION``, crates/rheon-polars/src/bank.rs) is the
schema this build writes, above every release's: 0.10.0 wrote 14, 0.11.1 17,
0.12.0 19 and 0.13.0 20. Each such file is refused naming the way out, and
``test_a_pre_1_0_state_is_refused_by_its_version`` holds each to that.

**From 1.0, a file a 1.x release wrote loads in every later 1.x and goes on as
this build's own** (review round 4, D1, CI3 and TB3): this build loads it with
its own spec and fits the second half, beside a bank of its own that fitted
both halves, and every float, the closed groups, the coefficients and
``marginal``'s table agree. It runs on the states this build writes itself
too, so the harness ran before the first release that had to honour it.
Every float goes on to the
bit, as the release comparison holds its outputs; a spec a CHANGELOG entry
moved since the release is named in ``DECLARED``, with the entry, and goes
on as the release itself goes on from the same file, run under the
release's own wheel (``test_a_moved_spec_goes_on_as_its_release_did``).

Until 2026-09-28 the loading test held 0.11.1's files (schema 17) bit for
bit and 0.10.0's (schema 14) within 2.2e-13; the pre-1.0 waiver (the user,
"Do not worry about old specs") made them refusals. Downloading needs the
network, so a release is skipped offline (hard rule 1), and so is the list
of 1.x releases; this build's own states are not.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import urllib.error
import urllib.request
import warnings
from importlib import metadata
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from data import Offline, is_transient, pypi_releases
from rheon import polars as rp

TIER = "extended"

REPO = Path(__file__).resolve().parents[1]

#: The releases before 1.0 the test holds, from 0.10.0, the oldest whose
#: files a loader once promised: each wrote a schema of its own and is
#: refused by it. Literal, since no later release is one of them.
PRE_1_0 = ["0.10.0", "0.11.1", "0.12.0", "0.13.0"]


def _published() -> list[str] | None:
    """Every 1.x release on PyPI, not yanked, read when the suite is
    collected: a release is held here from the moment it is uploaded, with
    no edit to this file. ``None`` offline, where the 1.x releases' tests
    are skipped as their downloads would be."""
    try:
        return [v for v in pypi_releases() if _major(v) >= 1]
    except Offline:
        return None


def _major(version: str) -> int:
    return int(version.split(".")[0])


PUBLISHED = _published()

#: Every release the test holds: before 1.0 each is refused by its schema;
#: from 1.0 each loads and goes on.
RELEASES = PRE_1_0 + (PUBLISHED or [])

#: The releases before 1.0, whose files are refused by their version.
REFUSED = [v for v in RELEASES if _major(v) < 1]

#: The workload's kinds newer than a release, by the first version that has
#: each: a release before it has no builder for one, and its probe records
#: the refusal (`audit`, task 223 (b), after 0.13.0). A literal, read by
#: `scripts/release_version.py` as `PARAMETER_INTRODUCED` is.
INTRODUCED = {
    "audit": "1.0.0",
    "glm": "2.1.0",
    "dist_fit": "2.1.0",
    "hawkes": "2.1.0",
    "expectile": "2.1.0",
    "garch": "2.1.0",
    "dcc": "2.1.0",
    "realized": "2.1.0",
    "pca": "2.1.0",
    "power_variation": "2.1.0",
    "tdigest": "2.1.0",
    "ddsketch": "2.1.0",
    "ewm_moments": "2.1.0",
    "ar": "2.1.0",
    "spectral": "2.1.0",
    "isotonic": "2.1.0",
    "krls": "2.1.0",
    "vector_ar": "2.1.0",
    "dependence": "2.1.0",
    "hoeffding_tree_classifier": "2.1.0",
    "hoeffding_tree_regressor": "2.1.0",
    "bandit": "2.1.0",
    "half_space_trees": "2.1.0",
    "random_cut_forest": "2.1.0",
    "sarima": "2.1.0",
    "gmm": "2.1.0",
    "amf_classifier": "2.2.0",
    "amf_regressor": "2.2.0",
    "hat_classifier": "2.3.0",
    "hat_regressor": "2.3.0",
    "sgt_classifier": "2.3.0",
    "sgt_regressor": "2.3.0",
    "amrules": "2.3.0",
    "arf_classifier": "2.3.0",
    "arf_regressor": "2.3.0",
    "online_bagging_classifier": "2.3.0",
    "online_bagging_regressor": "2.3.0",
    "online_boosting_classifier": "2.3.0",
    "knn_regressor": "2.3.0",
    "knn_classifier": "2.3.0",
    "multinomial": "2.3.0",
    "ordinal": "2.3.0",
    "fm": "2.3.0",
    "dynamic_factor": "2.3.0",
    "tobit": "2.3.0",
}

#: The workload's specs that need a parameter newer than a release, by the
#: first release that takes it (task 271's `huber_scale` in 1.3.0, task
#: 277's `huber_refit_rows` in 1.4.0). An older release refuses the keyword
#: itself, a `TypeError`, not the `AttributeError` of a builder it lacks.
#: A spec that needs a new parameter is entered here under the next minor
#: release when the parameter is added, so no release can build it until
#: that release is on PyPI. A literal: `scripts/release_version.py
#: --publish` reads it, and refuses to publish a version older than any
#: version named here, since that release's files would then claim a
#: parameter it does not take.
PARAMETER_INTRODUCED = {
    "huber_mad": "1.3.0",
    "huber_rms": "1.3.0",
    "sgd_huber_mad": "1.3.0",
    "huber_refit": "1.4.0",
    "sgd_huber_refit": "1.4.0",
    # The paths added since 2.0.0 on a builder 2.0.0 has (PLAN 578j, CI-2).
    "ridge_drift_cusum": "2.1.0",
    "ridge_drift_adwin": "2.1.0",
    "ridge_drift_ddm": "2.1.0",
    "ridge_drift_eddm": "2.1.0",
    "ridge_drift_kswin": "2.1.0",
    "kalman_square_root": "2.1.0",
    "hmm_factor": "2.1.0",
    "huber_refit_span": "2.1.0",
    # The diagnostics of a clocked `embargo` (HSP-01) as 1.0 named them.
    "ridge_delay_checks": "1.0.0",
    "ridge_delay_calibrated": "1.0.0",
    # `emit_arch_lm` and `emit_white` came in 2.1.0.
    "ridge_delay_independence": "2.1.0",
    # The covariance at each row came after 2.2.0.
    "rcov_spot": "2.3.0",
    "ridge_label_window": "1.5.0",
    "ridge_label_window_sigma": "1.5.0",
}


def _built(version: str) -> dict[str, dict]:
    """Every spec of the workload in this build's names, as a file of
    ``version`` is loaded with: a ``glm`` of a release that measured its
    penalty in each feature's mean square, 2.1.0's only form, takes
    ``standardize=None``, the form that goes on as it was fitted; the
    builder's default since is the spread about the mean, a fit of its own
    that the load refuses to put in its place (PLAN 607). A
    ``hoeffding_tree_regressor`` of 2.1.0, whose leaves were means only,
    takes ``leaf_prediction="mean"``: the builder's default since is
    ``"adaptive"`` (PLAN 621)."""
    old = version != THIS_BUILD and _version(version) <= _version("2.1.0")
    pinned = {"glm": {"standardize": None}, "hoeffding_tree_regressor": {"leaf_prediction": "mean"}}
    return {
        name: probe.build(b, name, {**kw, **pinned[b]} if old and b in pinned else kw)
        for name, b, kw, _ in probe.WORKLOAD
    }


def _parameter_newer(name: str, version: str) -> bool:
    """Whether the spec `name` needs a parameter `version` does not take."""
    return _version(version) < _version(PARAMETER_INTRODUCED.get(name, "0.0.0"))


def _version(v: str) -> tuple[int, ...]:
    return tuple(int(p) for p in v.split("."))


def _buildable(version: str) -> list[str]:
    """The workload's specs a release can build: every one, for this build."""
    return [
        name
        for name, builder, *_ in probe.WORKLOAD
        if version == THIS_BUILD
        or (
            not _parameter_newer(name, version)
            and _version(version) >= _version(INTRODUCED.get(builder, "0.0.0"))
        )
    ]


#: The probe's `sgd` and `pa` specs, every one under `standardize` (the
#: default) on weighted rows: rule 5's twenty-third exception moves them all.
READ_ANEW = (
    "sgd",
    "full_sgd",
    "sgd_huber",
    "sgd_huber_mad",
    "sgd_huber_refit",
    "sgd_quantile",
    "sgd_epsilon_insensitive",
    "sgd_poisson",
    "sgd_logistic",
    "sgd_adagrad",
    "pa",
    "full_pa",
    "pa_pa1",
    "pa_pa2",
)

#: The specs whose numbers a CHANGELOG entry declares moved since a release,
#: ``(spec, the newest release whose files it moves) -> the entry``. A file
#: of that release or an older one goes on from its own numbers, not this
#: build's: `test_a_moved_spec_goes_on_as_its_release_did` holds it to the
#: release's own continuation instead. Every
#: other spec of every 1.x release goes on to the bit: measured on
#: 2026-10-23, 68 specs of 1.0.0, 1.0.1, 1.1.0 and 1.2.0, every gap 0 but
#: these.
DECLARED: dict[tuple[str, str], str] = {
    ("ridge_blocked", "1.0.1"): "1.1.0, Changed: a blocked `ewridge`'s target cross-moments "
    "move in their last bits (5.2e-16 here)",
    # Task 271 (the next release's Changed): `huber` and `sgd(loss="huber")`
    # scale their cut by the residuals' MAD by default, where every release
    # through 1.2.0 used their plain RMS; a file of one goes on from the old
    # scale's fit (3e-2 to 4e-1 here).
    **{
        (name, "1.2.0"): "the next release, Changed: the Huber scale is the MAD by default"
        for name in ("huber", "full_huber", "sgd_huber")
    },
    # Task 270 (a), B-1 (the next release's Fixed): standardized with no
    # `obs_var`, the rows past `min_weight` before a target's prior is sized
    # predicted 0.0 and seeded the residual variance with the level squared;
    # a file of one goes on from that variance.
    ("kalman_unsized", "1.2.0"): "the next release, Fixed: `kalman` no longer predicts 0.0 "
    "before a target's prior is sized",
    # Task 278, batch 3 (the next release's Fixed): after `drift_action =
    # "reset"` the next row reads a clock step of 0, as a fresh bank's first
    # row does; a file whose reset fell in its first half went on from the
    # step the release read (1.4e-2 here).
    ("ridge_reset", "1.3.0"): "the next release, Fixed: a drift reset is a fresh bank from "
    "the next row",
    # Task 275 (the next release's Fixed, and rule 5's exception the user
    # allowed on 2026-10-24): a window's snapshot decays by the product of
    # the per-row factors its moments took. A windowed file saved by a
    # release recorded no such products, so once a snapshot taken after its
    # load is the window's edge it goes on within the golden tolerance, not
    # to the bit (1.8e-15 at most here).
    **{
        (name, "1.2.0"): "the next release, Fixed: a window's snapshot decays by the "
        "product of the per-row factors"
        for name in (
            "ridge_window",
            "ridge_both",
            "marginal_window",
            "lasso_window",
            "ew_class_window",
        )
    },
    # Task 278, D7 and F3 (the next release's Fixed and Changed): `hmm`'s
    # default seeding runs Lloyd's passes to a fixed point from greedy
    # k-means++ starts. On the probe's rows it finds the same two means and
    # numbers them the other way round (and in their last bits), so this
    # build's own bank reads each state under the other's number (9.9e-1 in
    # `filtered_state*` here). A file seeded by a release goes on exactly as
    # that release did (measured against 1.3.0's own continuation, every
    # value equal), as the entry says a state saved after seeding does.
    ("hmm", "1.3.0"): "the next release, Fixed: `kmeans` and `hmm` seed with Lloyd's "
    "passes to a fixed point, and may number their states differently",
    # Task 278, D3 (the next release's Fixed, and rule 5's third exception,
    # the user's): `lasso`'s `tol` is relative to the target's spread, so a
    # file saved by 1.0-1.3 goes on within 1e-9 of this build's own, not to
    # the bit (2.0e-10 at most here, in `full_lasso`'s diagnostics; 1.0e-11
    # in `lasso_window`'s predictions, which 1.2.0 and older move by the
    # window entry above too).
    **{
        (name, "1.3.0"): "the next release, Fixed: `lasso`'s `tol` is relative to the "
        "target's spread"
        for name in ("full_lasso", "lasso_window")
    },
    # Task 278 (the next release's Fixed): with no `obs_var`, `kalman` holds
    # `P` in units of the noise, its gain reading no noise estimate, and its
    # intercept's prior is diffuse. A file of a release has no such form and
    # goes on as it was fitted, the estimate in the gain, where this build's
    # own bank runs the new form; `seqtest` reads a `kalman`'s predictions.
    **{
        (name, "1.3.0"): "the next release, Fixed: `kalman` holds its covariance in units of "
        "the noise, and its intercept's prior is diffuse"
        for name in ("kalman", "full_kalman", "kalman_standardized", "kalman_unsized", "seqtest")
    },
    # Task 278, D-H (the next release's Fixed; rule 5's fifth exception, the
    # user's): `holt`'s gains are the larger of the exact weighted line
    # fit's and the textbook's. A file of a release goes on with the gains it
    # was fitted with (3.0e-2 in `holt`'s predictions here, 1.0e-1 in
    # `full_holt`'s diagnostics).
    **{
        (name, "1.3.0"): "the next release, Fixed: `holt`'s gains are the larger of the "
        "weighted line fit's and the textbook's"
        for name in ("holt", "full_holt")
    },
    # Task 278, D1, D2 and D-S (the next release's Fixed): `sgd`'s clip and
    # AdaGrad's epsilon are in the target's own spread, and its intercept
    # takes the running mean's step while the fit learns the level. A file
    # of a release loads with the flag off (`target_spread`) and goes on as
    # it was fitted, where this build's own bank runs the new steps (3.5e-1
    # in `sgd`'s predictions, 4.6e-1 in `sgd_quantile`'s, 4.2 in `full_sgd`'s
    # diagnostics here). `sgd_huber` moved at 1.2.0 too, by the MAD entry.
    **{
        (name, "1.3.0"): "the next release, Fixed: `sgd` steps in its target's own spread "
        "and learns its level"
        for name in (
            "sgd",
            "full_sgd",
            "sgd_quantile",
            "sgd_epsilon_insensitive",
            "sgd_adagrad",
            "sgd_huber",
            "sgd_huber_mad",
        )
    },
    # Task 278, batch 17 (the next release's Fixed): a stream a spec builds
    # folds into its residual spread each slot's own prediction on the rows
    # a readiness gate withholds, and weighs its residual autocorrelation by
    # the row's weight. A file of a release has neither flag and goes on
    # folding only the residuals it reported, each autocorrelation residual
    # at 1, where this build's own bank runs the new rules: `sigma` and
    # `zscore` 1e-3 to 6e-3 apart at the split here, the conformal interval
    # that starts from `sigma` 1.4 to 12 (of `1 + |v|`), `autocorr` 0.1 to
    # 0.2; no prediction moves.
    **{
        (name, "1.3.0"): "the next release, Fixed: a readiness gate no longer moves the "
        "residual spread, and the residual autocorrelation weighs each residual by its row"
        for name in (
            "ridge_diag",
            "full_ewridge",
            "full_rls",
            "full_quantile",
            "full_ftrl",
            "full_pa",
        )
    },
    # Task 278, the anchored sketch (the next release's Fixed): the MAD's
    # sketch keeps each residual in units of the first one it takes, where
    # 1.3.0's buckets were fixed. A file of 1.3.0 keeps its fixed buckets and
    # goes on as it was fitted, where this build's own bank anchors its
    # sketch: `huber` (the MAD by default) and `huber_mad` 9.5e-4 to 1.4e-3
    # apart in their predictions here, `huber_rms`, which keeps no sketch,
    # to the bit. `full_huber` moves by the sketch and by batch 17's entry
    # above as well (its `autocorr` 0.12 to 0.19).
    **{
        (name, "1.3.0"): "the next release, Fixed: the robust scale's sketch keeps each "
        "residual in units of the first one it takes, so it rescales with the target"
        for name in ("huber", "huber_mad")
    },
    ("full_huber", "1.3.0"): "the next release, Fixed: the robust scale's sketch keeps each "
    "residual in units of the first one it takes; and a readiness gate no longer moves the "
    "residual spread, and the residual autocorrelation weighs each residual by its row",
    # Task 323 (the next release's Changed): no MAD sketch takes an anchor
    # from the residuals one pass sees. While a refit waits the scale is the
    # exact weighted median of the residuals its buffer holds, and with the
    # refit off the sketch keeps its fixed buckets. A file of 1.4.0 keeps
    # the first-value anchor and its buffers hold no residuals, so it goes on
    # as it was fitted, where this build's own bank reads the exact median:
    # 8.2e-4 to 1.2e-3 apart in their predictions here (4.8e-3 in
    # `full_huber`'s diagnostics); `huber_rms`, which keeps no sketch, to
    # the bit.
    **{
        (name, "1.4.0"): "the next release, Changed: the MAD scale reads the refit's held "
        "residuals exactly, and no sketch is anchored at its first residual"
        for name in (
            "huber",
            "huber_mad",
            "huber_refit",
            "full_huber",
            "sgd_huber",
            "sgd_huber_mad",
            "sgd_huber_refit",
        )
    },
    # Task 368 (the next release's Changed, and rule 5's exception the
    # user allowed on 2026-11-09): the conformal tracker keeps a multiplier
    # of the residual spread, `m`, where it kept the radius. A file of a
    # release holds the radius, which this build shows as saved on the next
    # row and converts to `m = q / sigma` there, so the interval and its
    # coverage go on under the multiplier from that row (`CONVERTED`); every
    # other field goes on as the release did.
    **{
        (name, "1.4.0"): "the next release, Changed: the conformal interval keeps a "
        "multiplier of the residual spread"
        for name in (
            "ridge_diag",
            "full_ewridge",
            "full_rls",
            "full_lasso",
            "full_kalman",
            "full_huber",
            "full_quantile",
            "full_ftrl",
            "full_sgd",
            "full_pa",
            "full_holt",
        )
    },
    # Task 462 (the next release's Changed, and rule 5's sixteenth
    # exception, the user's, 2026-11-17): `bocpd` with `covariance_type =
    # "diag"` and two features or more adds its features' log densities as
    # the logs of products of blocks of 8. A file of a release holds the
    # log joint the old arithmetic made, and goes on within rounding of the
    # release's own continuation (`WITHIN`), not to the bit.
    ("bocpd", "1.5.0"): "the next release, Changed: `bocpd`'s diagonal form of two "
    "features or more takes its log densities as the logs of products of blocks of 8",
    # Review C1 (the next release's Fixed, and rule 5's twenty-third
    # exception, the user's, 2026-11-20): `sgd` and `pa` under `standardize`
    # read each row in the stream's own unit of weight, one row's
    # `Σw²/Σw`, where every release read it at 1. The probe's rows are
    # weighted, so a file of any release goes on by the new read from the
    # old read's moments and fit: neither the release's own continuation
    # nor this build's, and within `WITHIN`'s bound of the release's.
    **{
        (name, "2.0.0"): "the next release, Fixed: `sgd` and `pa` with `standardize` read "
        "each row in the stream's own unit of weight"
        for name in READ_ANEW
    },
    # The next release's Changed (rule 5's twenty-second exception, the
    # user's, 2026-11-20): `hmm` under `"full"` and `"diag"` that learns
    # forgets its covariances toward a stabilized prior. A file of a release
    # keeps no prior, loads with one seeded from its states' moments and goes
    # on under it, neither as the release did nor as this build's own bank
    # (`UNDER_THE_PRIOR`).
    ("hmm", "2.0.0"): 'the next release, Changed: `hmm` under `"full"` and `"diag"` '
    "forgets each state's covariance toward a prior",
    # PLAN 551 (the next release's Changed, and rule 5's twenty-sixth
    # exception, the user's "Switch, restarting the level", 2026-11-22):
    # `deco`'s level is the ratio of the means, which a release's file does
    # not hold, so it loads with its level restarted (`RESTARTED_LEVEL`).
    ("deco", "2.0.0"): "the next release, Changed: `deco`'s `rho` is the ratio of the "
    "weighted means",
    # PLAN 633 (the next release's Fixed): `kalman` reads a row's
    # `error_inflation` at the row's own weight, where 2.1.0 read the weight
    # scale of the clock instants. The probe's rows are weighted, so a
    # diagnosed file of 2.1.0, whose breaks' sums read the old inflation,
    # goes on from them under the new one.
    ("full_kalman", "2.1.0"): "the next release, Fixed: `kalman` reads one row's noise for a "
    "row's readouts",
    # PLAN 622 (the next release's Fixed, and rule 5's forty-seventh
    # exception, the user's, 2026-12-05): a robust sandwich's bread folds
    # every row the fit learns, its meat from readiness, read over its share
    # of the squared weight. A release's file kept a bread of the meat's rows
    # alone and no such sums: it loads with the sums at 0, a scale of 1, and
    # goes on from its own bread, so its robust standard errors are the
    # release's own continuation's, not this build's own.
    # PLAN 651 (the next release's Fixed; rule 5's forty-ninth exception,
    # the user's, 2026-12-06): `quantile`'s warm-up reads Kish's size of its
    # rows' weights, from their squared weights, which a release's file holds
    # none of. The probe's rows are weighted, so this build's own bank leaves
    # the warm-up elsewhere; a file goes on under the count it was saved
    # with, as its release's own continuation does, to the bit.
    **{
        (name, "2.1.0"): "the next release, Fixed: `quantile`'s warm-up counts the rows its "
        "weights carry"
        for name in ("quantile", "full_quantile")
    },
    # PLAN 678 (the next release's Fixed; rule 5's fiftieth exception, the
    # user's, 2026-12-06, on U3, "switch, seeded"): `expectile`'s one pass
    # reads its penalty from its features' spreads at the rows' own weights,
    # which a release's file holds none of. It loads with them seeded from
    # its sums, so its fit at the load is the release's, and goes on under
    # the new penalty: within `WITHIN`'s bound of the release's own
    # continuation, not to the bit.
    **{
        (name, "2.1.0"): "the next release, Fixed: `expectile`'s one pass reads its "
        "penalty at the rows' own weights"
        for name in ("expectile", "expectile_refit_span", "full_expectile")
    },
    ("full_ewridge", "2.1.0"): "the next release, Fixed: the robust standard errors' bread "
    "folds every row the fit learns",
    ("full_rls", "2.1.0"): "the next release, Fixed: the robust standard errors' bread "
    "folds every row the fit learns",
    # PLAN 606 (the next release's Changed; the user's "B", 2026-12-09): under
    # `merit_preprune` a tree reads a weight as an importance, Kish's
    # `W^2 / sum w^2`. A 2.1.0 file loads with each `sum w^2` seeded to its
    # weight and goes on under the new reading, so on the probe's weighted
    # rows its later splits and predictions are its own, not the release's
    # (`KISH_FROM_LOAD`).
    **{
        (name, "2.1.0"): "the next release, Changed: the Hoeffding trees read a row "
        "weight as an importance under `merit_preprune`"
        for name in ("hoeffding_tree_classifier", "hoeffding_tree_regressor")
    },
    # Review 2026-12-11 (TREE-02, CEN-01; zero Rule 5 exception): `bandit`
    # standardizes its context prior, centres its intercept prior on the pooled
    # running mean reward, scales exploration widths by `sigma_hat`, and
    # defaults `linucb` to `alpha="auto"`. A 2.1.0 saved file pins
    # `bandit_scale="absolute"` and `alpha=1.0` on load and continues as 2.1.0
    # did, to the bit.
    **{
        (name, "2.1.0"): "the next release, Changed: contextual bandits standardize their "
        "context prior, centre the intercept prior on the pooled mean reward, scale "
        "exploration widths by sigma_hat, and default linucb to alpha='auto'"
        for name in ("bandit", "bandit_lints", "bandit_eps_greedy")
    },
    # PLAN 982 (rule 5's hundred-and-eighth exception): the perceptron leaf's
    # step is cut at the row's own target.
    ("hoeffding_tree_regressor", "2.2.0"): "the next release, Fixed: a tree's perceptron leaf "
    "never steps past the row's own target",
    # PLAN 828 (the next release's Performance; rule 5's ninety-fourth
    # exception, tier (b), the user's grant of 2026-12-21): `expectile` and
    # `glm` age their refit buffers in O(1) via one running decay factor.
    # A 2.2.0 `expectile` state saved after a decaying refit moves in its
    # last bits against this build's own (`expectile` 1.8e-16, `full_expectile`
    # 3.3e-13 in diagnostics), inside `GOLDEN = 1e-12` (`WITHIN`).
    ("expectile", "2.2.0"): "the next release, Performance: `expectile` and `glm` age "
    "their refit buffers in O(1) via one running decay factor (1.8e-16 here)",
    ("full_expectile", "2.2.0"): "the next release, Performance: `expectile` and `glm` age "
    "their refit buffers in O(1) via one running decay factor (3.3e-13 here)",
    # PLAN 987 (the next release's Fixed): `bocpd` keeps the light runs that
    # could date a break within `max_break_date_error`, 0.5, where a release's
    # file goes on dropping a run by `prune_below` alone (7.9e-5 here). 2.4.0
    # is the last to do so by default.
    ("bocpd", "2.4.0"): "the next release, Fixed: `bocpd` keeps the runs a break needs",
    # PLAN 985 (the next release's Fixed): under the sign-valued losses the
    # intercept starts at a robust centre of its first rows, which a release's
    # file holds none of. It goes on from its own fit, as its release did,
    # where this build's own bank started elsewhere (1.6e-1 here). 2.4.0
    # is the last to start at the mean.
    **{
        (name, "2.4.0"): "the next release, Fixed: `sgd` under a sign-valued loss starts "
        "at a robust centre of its first rows"
        for name in ("sgd_quantile", "sgd_epsilon_insensitive")
    },
}

#: The moved specs a release's file goes on in under a rule of this build's
#: that the release never ran, by the newest release whose files it covers:
#: `hmm`'s stabilized prior (rule 5's twenty-second exception), seeded from
#: the file's states on its load. Such a file is held to the release's own
#: continuation in `weight_sum` to the bit, in `withheld_reason` and in
#: where each float is a number; the posteriors, `state`, `loglik` and
#: `coef` go on under the prior.
UNDER_THE_PRIOR: dict[str, str] = {"hmm": "2.0.0"}

#: The moved specs whose level restarts on load, by the newest release whose
#: files it covers: `deco` (rule 5's twenty-sixth exception). Its standardizer
#: goes on as the release's, so `u`, `weight_sum` and `settled_frac` are held
#: to the release's own continuation to the bit; `rho` and `loglik` are null
#: on the rows before the level relearns and numbers after, the relearning
#: reached in the second half, and `withheld_reason` reads `below_warm_rows`
#: on the null rows and the release's value on the rest; the last `coef` is
#: a number where the release's is.
RESTARTED_LEVEL: dict[str, str] = {"deco": "2.0.0"}

#: The moved specs that go on under Kish's reading of a weight from the load,
#: by the newest release whose files it covers (PLAN 606; the user's "B",
#: 2026-12-09). A file holds no `sum w^2`, so it loads with each seeded to
#: its weight; on weighted rows a later split comes at another row or cut
#: than the release's, so its predictions are held to no bound (measured
#: 2026-12-09 on macOS arm64: the classifier's `class` on 1 row of the
#: second half, its `p_*` by 2.3e-2, the regressor's `pred_y` by 3.1e-1, of
#: `1 + |v|`). What the reading leaves alone is held (`_kish_from_load`).
KISH_FROM_LOAD: dict[str, str] = {
    "hoeffding_tree_classifier": "2.1.0",
    "hoeffding_tree_regressor": "2.1.0",
}

#: The workload's specs whose default `min_weight` floor, a count of rows,
#: reads Kish's size of the rows since this build (PLAN 753, the user's
#: decision of 2026-12-15; rule 5's seventy-sixth exception), by the newest
#: release whose files it covers: those that give no `min_weight` to a kind
#: whose default is one. A gate withholds output only, so a file of such a
#: spec goes on as its release did but on the rows the two floors part on,
#: where one withholds below `min_weight` and the other serves the fit
#: (`_kish_floor_masked`).
KISH_FLOOR_KINDS = frozenset(
    {
        "lasso",
        "kalman",
        "huber",
        "quantile",
        "ftrl",
        "sgd",
        "pa",
        "rls",
        "glm",
        "expectile",
        "ew_cov",
        "kmeans",
        "micro",
        "ew_class",
        "holt",
        "marginal",
        "deco",
        "bocpd",
    }
)

#: The reason a moved spec names a level of its own short of the default
#: floor, beside `below_min_weight`: `deco`'s per-value levels.
LEVEL_FLOOR = {"deco": "below_warm_rows"}

#: The moved specs whose rows' `error_inflation` reads the row's own weight
#: since a release (PLAN 633; rule 5's forty-sixth exception, the user's, on
#: U3, "switch"), by the releases whose files it covers, the first
#: and the last: those that wrote `calibrated_noise`, which read the noise of
#: a row at the weight scale of the clock instants (a file of an earlier
#: release reads it at a weight of 1 and goes on as it was fitted). The
#: filter's state is the release's, so `error_inflation_*` is this build's
#: own continuation's to the bit; the diagnostics that fold a row's
#: recursive residual, its residual over that inflation (`INFLATION_FOLDED`),
#: go on from the sums the release's inflation made in the first half, so
#: they are neither the release's nor this build's own and are held to
#: nothing but being there; every other field goes on as the release's to
#: the bit.
READ_AT_THE_ROW: dict[str, tuple[str, str]] = {"full_kalman": ("2.1.0", "2.1.0")}


def _read_at_the_row(name: str, version: str) -> bool:
    """Whether a file of ``version`` of ``name`` is `READ_AT_THE_ROW`'s."""
    if version == THIS_BUILD or name not in READ_AT_THE_ROW:
        return False
    first, last = READ_AT_THE_ROW[name]
    return _version(first) <= _version(version) <= _version(last)


#: The fields of a diagnosed spec read from a row's recursive residual.
INFLATION_FOLDED = (
    "studentized_",
    "cusum_",
    "cusum_sq_",
    "skew_",
    "kurtosis_",
    "jarque_bera_",
    "influence_",
)

#: The fields of the conformal interval, which a release's file goes on in
#: under this build's multiplier (`DECLARED`'s task 368 entry): each group's
#: first row of the second half is shown the radius the file saved, as the
#: release shows it, and is held to the release's to the bit; from the next
#: row each is the multiplier's, which no release computes.
CONVERTED = ("lo_", "hi_", "coverage_")

#: The releases from 1.0, whose files load and go on; and this build, whose
#: own files ran the harness before 1.0.0 was released and run beside them.
THIS_BUILD = "this build"

#: The first release whose file holds every default its specs resolved
#: (schema 75, `REFIT_PINNED_FROM_SCHEMA` in `crates/rheon-polars/src/spec/
#: pinned.rs`), so it loads with no pin added and goes on under the spec it
#: was saved with, as this build's own does. A file of a release before it
#: holds none, and loads with 2.1.0's defaults pinned (`pin_released`), so
#: this build's own continuation it is held to is under the same pins
#: (`_in_sample`). A later release whose defaults move keeps this: its own
#: file holds its pins, and a default moved since it is a `DECLARED` entry.
PINS_HELD = "2.2.0"


def _holds_its_pins(version: str) -> bool:
    """Whether `version`'s file holds its own pins (`PINS_HELD`)."""
    return version == THIS_BUILD or _version(version) >= _version(PINS_HELD)


#: The first release whose file holds the noise gate's form for `rls` and a
#: linear-Gaussian `kalman` (schema 76, `GATE_FORM_PINNED_FROM_SCHEMA` in
#: `crates/rheon-polars/src/spec/pinned.rs`), so it loads with no pin of it,
#: as this build's own does. A file of an earlier release loads with the
#: released form pinned (`_gate_released`).
GATE_FORM_HELD = "2.3.0"


def _holds_its_gate_form(version: str) -> bool:
    """Whether `version`'s file holds its noise gate's form
    (`GATE_FORM_HELD`)."""
    return version == THIS_BUILD or _version(version) >= _version(GATE_FORM_HELD)


#: Offline, the 1.x releases cannot be listed: one parameter stands for
#: them and is skipped, as their downloads would be (hard rule 1).
OFFLINE = pytest.param(
    "the 1.x releases",
    marks=pytest.mark.skip(reason="offline: PyPI's list of releases cannot be read"),
)


def _from_1_0(versions: list) -> list:
    """``versions``, with the offline stand-in when PyPI could not be read."""
    return versions + ([OFFLINE] if PUBLISHED is None else [])


LOADED = _from_1_0([v for v in RELEASES if _major(v) >= 1]) + [THIS_BUILD]

# The workload's specs are built to reach every path, not to be ready: a
# readiness warning about one of them is expected and says nothing here.
pytestmark = [
    pytest.mark.filterwarnings("ignore::rheon.ReadinessWarning"),
    pytest.mark.extended(reason="the network: each release's wheel, downloaded from PyPI"),
]


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


compare = _load("compare_release")
probe = _load("release_probe")

#: Rule 5's twenty-fifth exception (the user's, 2026-11-21: "539 exception
#: approved"; hard rule 9): a row of weight 0 counts in no clock, so every
#: weighted spec of the workload moved since 2.0.0, and a file of any
#: release goes on under the new rule from the clock its zero-weight rows
#: left. It is held to its release's own continuation on the rows that count
#: (a row of weight 0 carries no `coef` now, and is scored from the state as
#: it stands), within `ZERO_WEIGHT_WITHIN` of ``1 + |v|``.
_WEIGHTED = {name for name, _, kw, _ in probe.WORKLOAD if kw.get("weight")}
ZERO_WEIGHT_MOVED = _WEIGHTED | {
    name for name, _, _, reads in probe.WORKLOAD if set(reads) & _WEIGHTED
}
DECLARED.update(
    {
        (name, "2.0.0"): "the next release, Changed: a row of weight 0 counts in no clock"
        for name in ZERO_WEIGHT_MOVED
    }
)

#: Rule 5's twenty-seventh exception (the user's, 2026-11-22: "Switch to
#: the new statistics"; PLAN 553): `corrchange`'s monitor is the linear
#: CUSUM against the grid-corrected critical value and its sequential
#: detector the Fisher-`z` one, with no layout changed. A file of any
#: release holds no number the old statistic computed (the span's rows), so
#: it goes on under the new statistic, not the release's: its rows are held
#: to this build's own continuation from both halves, every field to the
#: bit but ``since_flag``, which counts from the last flag the release's
#: statistic made in the first half. Keyed as `DECLARED` is.
NEW_STATISTICS = {("corrchange", "2.0.0")}

#: Rule 5's fifty-seventh exception (the user's, 2026-12-09; PLAN 688): a
#: window cut from snapshots of a model's running sums is cut at the row
#: read, not at the newest row learned, and a solve the cadence brings due
#: runs at the next read, from the window cut there. A release's file holds
#: a fit solved at the old cut, served as it stands until the next solve,
#: and goes on under the new cut from there.
#: - A file of 2.1.0 is held to this build's own continuation from both
#:   halves: every field to the bit but the ones that read the fit
#:   (`CUT_AT_READ_FIT`), which part on a leading run of rows, before its
#:   first solve, and none after (measured on macOS arm64, 2026-12-10: rows
#:   1 to 3 of `ridge_window` and `ridge_both`, 1 to 7 of `lasso_window`, of
#:   the 200).
#: - A file of an older release goes on from numbers this build's own does
#:   not reach (the entries above), so it is held to its release's own
#:   continuation within the spec's bound here, relative to ``1 + |v|``,
#:   measured over every 1.x release and 2.0.0 the same day: `ridge_window`
#:   0.47, `ridge_both` 0.51, `lasso_window` 0.60, `ew_class_window` 0.053
#:   (`weight_sum`); `ew_class_window`'s `class` is held to the larger of
#:   the row's own probabilities instead (one row of 200 takes the other
#:   class).
CUT_AT_READ: dict[str, float] = {
    "ridge_window": 0.48,
    "ridge_both": 0.52,
    "lasso_window": 0.61,
    "ew_class_window": 0.06,
}
#: The fields of a `CUT_AT_READ` spec that read its fit, by prefix.
CUT_AT_READ_FIT = ("pred_", "resid_", "penalty_selected_")
DECLARED.update(
    {
        (name, "2.1.0"): "the next release, Changed: a window cut from a model's running "
        "sums is cut at the row predicted"
        for name in ("ridge_window", "ridge_both", "lasso_window")
    }
)


#: Rule 5's fifty-eighth exception (the user's, 2026-12-10; PLAN 670, its
#: transition decided the same day: withhold): under `label_clock` a window
#: holds a row by its own clock, not its label time. A file of 2.1.0 or older
#: keyed its window by label time and cannot be re-keyed (a snapshot holds
#: sums, not its rows' times), so it keeps what it holds, and while the window
#: still holds an inherited entry every field that reads the window
#: (`LABEL_WINDOW_FIT`) is withheld, null or NaN, with the reason
#: `LABEL_WINDOW_REASON`. Once the newest inherited stamp has left the window
#: the state is this build's own: every field within `GOLDEN` of this build's
#: own continuation from both halves. The fields that read no window are within
#: `GOLDEN` throughout (`settled_frac` of 2.0.0 and older within
#: `ZERO_WEIGHT_WITHIN`, that exception's), but `withheld_reason`, which names
#: the transition on its rows. The transition is a leading run of rows, by the
#: window's 40 clock units well short of a quarter of the stream. A release's
#: own continuation keeps its label-time window for good, so it is no
#: reference here (0.88 in `pred_y` at the stream's end).
LABEL_WINDOW: frozenset[str] = frozenset({"ridge_label_window", "ridge_label_window_sigma"})
#: The fields of a `LABEL_WINDOW` spec that read its window, by prefix: the
#: fit's, and the residual spread's (`LABEL_WINDOW_SPREAD`), which is cut
#: where the fit is and, in such a file, keyed by label time too (the
#: exception as the user widened it, 2026-12-11; Fable's answer of
#: 2026-12-10, Q3).
LABEL_WINDOW_FIT = ("pred_", "resid_", "weight_sum", "sigma_", "zscore_")
#: The spread's fields. A residual is the error of the prediction served, so
#: the spread holds the errors of the predictions served off the inherited
#: fit (by the release before the save, and while the fit's window held an
#: inherited entry) for a window after they were served: its fields are
#: withheld on every row withheld as inherited, a run up to a window longer
#: than the fit's, under half the stream. The fit's own fields stand on the
#: rows past their own run, this build's own there.
LABEL_WINDOW_SPREAD = ("sigma_", "zscore_")
#: The reason a transition's rows are withheld with.
LABEL_WINDOW_REASON = "inherited_label_window"
DECLARED.update(
    {
        (name, "2.1.0"): "the next release, Changed: under `label_clock` a window holds "
        "a row by its own clock"
        for name in LABEL_WINDOW
    }
)


#: A tier (c) change of definition, the user's (2026-12-11; PLAN 538 Q6), with
#: rule 5's sixty-first exception for the kept fixtures: under `window_size`
#: `ewridge` withholds a row its fit's rows do not identify, judged by the
#: row's own leverage `h(x)`, and a windowed `ewridge` file of 2.1.0 or older
#: takes the rule on load. Its sums and served fit go on; a row the release
#: served is now withheld (`above_max_error_inflation`) where this build's own
#: continuation from both halves withholds it too, or on the leading run before
#: the first solve after the load, where the release's fit is still the one
#: read (measured on macOS arm64, 2026-12-11: 67 or 68 of the 200 rows of
#: `ridge_window` and `ridge_both` in every release, a window of 40 clock units
#: over four coefficients per group; the run is rows 1 to 7). Every other row
#: is held as before.
IDENTIFIED: frozenset[str] = frozenset({"ridge_window", "ridge_both"})
#: The fields of an `IDENTIFIED` spec the rule withholds, by prefix.
IDENTIFIED_FIT = ("pred_", "resid_", "withheld_reason")
DECLARED.update(
    {
        (name, "2.1.0"): "the next release, Changed: `ewridge` under `window_size` serves a "
        "row only where its rows identify it"
        for name in IDENTIFIED
    }
)

#: PLAN 751 (the next release, Changed): `huber` and `sgd(loss="huber")`
#: refit their first rows when the rows settle the fit, where a spec names
#: no count (`quantile` keeps its fixed count). A file of any release pins the fixed count
#: it resolved (`refit_rule = "fixed"`) and goes on under it, held to its
#: release's own continuation; this build's own run of the spec takes the
#: adaptive rule.
DEFAULT_REFIT: frozenset[str] = frozenset(
    name
    for name, kind, kw, _ in probe.WORKLOAD
    if (kind == "huber" or (kind == "sgd" and kw.get("loss") == "huber"))
    and not any("refit" in key for key in kw)
)
#: Keyed by 2.1.0, the last release before the adaptive refit.
for _name in DEFAULT_REFIT:
    DECLARED.setdefault(
        (_name, "2.1.0"),
        "the next release, Changed: a robust refit of the first rows runs when the rows "
        "settle the fit; a saved bank keeps its fixed count",
    )


#: Rule 5's sixty-second exception (the user's, 2026-12-11; PLAN 596): the
#: studentized residual is read through Student's t at its spread's Kish
#: size, `z = Phi^-1(F_nu(v / s))`, from the first row with a spread, and
#: `cusum_sq` divides by the shrunk scale-free kurtosis less one. A file of
#: any release with `emit_breaks` takes the new definition on load: nothing
#: restarts, its sums keep the old ratio's terms, which fade at the breaks'
#: memory, and the new slow second moment starts at the fourth moment's
#: weight. After the load `studentized_*`, `cusum_*` (and so `cusum_sq_*`)
#: and, under a horizon or a clock ring, `break_wald_*` move with no bound,
#: and their old nulls (the ten-row gate, a fourth moment at or under 1) may
#: read as numbers; they are a number wherever the release's is. Every other
#: field is held as before (measured on macOS arm64, 2026-12-11: up to 0.48
#: of `1 + |v|` in those fields of the `full_*` specs of every release).
PIT_SEEDED: frozenset[str] = frozenset(
    name for name, _, kw, _ in probe.WORKLOAD if kw.get("emit_breaks")
)
#: The fields `PIT_SEEDED` moves, by prefix.
PIT_MOVED = ("studentized_", "cusum_", "break_wald_")
for _name in PIT_SEEDED:
    DECLARED.setdefault(
        (_name, "2.1.0"),
        "the next release, Changed: `emit_breaks` reads the studentized residual through "
        "Student's t",
    )


#: Rule 5's sixty-third exception (the user's, 2026-12-11; PLAN 596, the long-run factor): under a
#: horizon (`horizon_rows`, or an `embargo` on a clock) the breaks' long-run
#: factor is the ratio of a Bartlett kernel over its own lag 0, of the terms
#: less their projection on the CUSUM's weights, kept at four times the
#: breaks' memory and read through its Kish size; a kept factor restarts at
#: the load. A release read the horizon of a clocked `embargo` as 0, and its
#: file goes on under that horizon (`HORIZON_PINNED`), so only a horizon of
#: rows (`horizon_rows`, or an `embargo` with no clock) reaches the factor.
#: No spec of the workload has `emit_breaks` under one, so no released file
#: reaches it (`test_no_released_file_reaches_the_factor`), and the fields
#: it would move are `PIT_SEEDED`'s anyway.
FACTOR_RESTARTED: frozenset[str] = frozenset(
    name
    for name, _, kw, _ in probe.WORKLOAD
    if kw.get("emit_breaks")
    and (kw.get("horizon_rows") or (kw.get("embargo") and not kw.get("clock")))
)

#: A spec with a clock, an `embargo`, no horizon given, and a reader whose
#: form the horizon on the clock moved (`emit_breaks`, `emit_specification`,
#: `emit_robust_se`, `emit_arch_lm`, `emit_white`): every release read its
#: horizon as 0, so its file loads with `horizon_span = 0`, says so, and goes
#: on as it was saved (review 2026-12-11, HSP-01; no exception of rule 5:
#: nothing is read under another meaning). This build's own file holds the
#: horizon on the clock, or `horizon_span` as given, and is not pinned.
HORIZON_PINNED: frozenset[str] = frozenset(
    name
    for name, _, kw, _ in probe.WORKLOAD
    if kw.get("clock")
    and kw.get("embargo")
    and not kw.get("horizon_rows")
    and not kw.get("emit_calibration")
    and any(
        kw.get(k)
        for k in (
            "emit_breaks",
            "emit_specification",
            "emit_robust_se",
            "emit_arch_lm",
            "emit_white",
        )
    )
)
#: What the pin says, once a spec.
PINNED_NOTICE = "the state goes on with horizon_span=0"

#: Rule 5's seventieth exception (the user's grant of 2026-12-12 for the review's
#: fixes; review 2026-12-11, GLM-01): `ftrl` under a half-life ages round 0's
#: `beta / alpha` in `prox` (and `n` by `owed ** 2`) and leaves the intercept
#: outside `l1` and `l2` at every half-life, while new specs default to
#: `standardize=True` and `l2=0`. Every released file loads with 2.1.0's
#: `l2=1.0, standardize=false` pinned (`pin_released`), and continues with
#: `weight_sum` to the bit and predictions/coefficients/derived diagnostics
#: moving under the aged prior and unpenalized intercept (measured on macOS
#: arm64, 2026-12-13, across 1.0.0..2.1.0: `ftrl` pred up to 2.2e-1, coef
#: 6.9e-1; `ftrl_squared` pred 9.3e-1, coef 3.2e-1; `full_ftrl` diagnostics
#: up to 7.1e-1).
FTRL_AGED: dict[str, str] = {
    name: "2.1.0" for name, builder, _, _ in probe.WORKLOAD if builder == "ftrl"
}
for _name in FTRL_AGED:
    DECLARED.setdefault(
        (_name, "2.1.0"),
        "the next release, Changed: `ftrl` ages `beta/alpha` under decay, excludes "
        "the intercept from `l1`/`l2`, and defaults to `standardize=True` and `l2=0`",
    )

#: Rule 5's exception NN (the user's grant of 2026-12-12 for the review's
#: fixes; review 2026-12-11, TS-01 / RUN-10): `kalman` switches `coef_half_life`
#: to multiplicative discounting (`P^- = F P F`, capped at `p0`), explicit `q`
#: to linear variance per unit of clock (`q * D`) with exact OU reversion
#: variance, and clock-only ageing (retiring `elapsed`). Every released file
#: loads cleanly, re-saves without `elapsed`, and continues with `weight_sum`
#: and `withheld_reason` to the bit while `kalman` predictions, coefficients,
#: standard errors, derived diagnostics, and `seqtest` (which reads `kalman`'s
#: predictions) move under the new transition law.
KALMAN_DISCOUNT: dict[str, str] = {
    name: "2.1.0"
    for name, builder, _, reads in probe.WORKLOAD
    if builder == "kalman" or "kalman" in reads
}
for _name in KALMAN_DISCOUNT:
    DECLARED[(_name, "2.1.0")] = (
        "the next release, Changed: `kalman` uses discount-factor ageing for "
        "`coef_half_life`, linear `q * D` with exact OU reversion for explicit `q`, "
        "and clock-only ageing across null targets"
    )

#: The workload's `glm` specs, which read their rows at their weights over
#: their own size `u = Q/d` and their ridge as `R u` since PLAN 782 (the next
#: release's Fixed; rule 5's eighty-first exception, the user's,
#: 2026-12-18), re-read past curvature under power-variance log links since
#: PLAN 871 (ninety-first exception, 2026-12-20), and scale `rescale` by the
#: decayed rows' share `Λ` since PLAN 873 (ninety-second exception,
#: 2026-12-21), by the newest release whose files it covers. A released file
#: keeps no `Q` and no `rows_share`: it loads with `Q` started from `d` (its
#: history read at `u` = 1, as the release read it) and `rows_share` = 1 and
#: goes on under the new reading, so on the probe's weighted rows its fit and
#: every field read from it (including residual-fed `drift_*` alarms) are its
#: own, and its identification gate's verdict with them (measured 2026-12-18
#: on macOS arm64: `full_glm`'s `pred_hit` by 1.6e-2 of `1 + |v|` at the first
#: row the release served; with PLAN 873, `2.1.0`'s `full_glm.drift_hit` also
#: fires at row 195). What the reading leaves alone is held (`_own_size`).
OWN_SIZE: dict[str, str] = {name: "2.2.0" for name, kind, _, _ in probe.WORKLOAD if kind == "glm"}
#: The workload's `pa`, `ftrl` and `sgd` specs, which read a row's weight in
#: their steps over the weights' own size `u = Σλ^a w / Σλ^a` since PLAN
#: 788 (the next release's Changed; rule 5's eighty-seventh exception, the
#: user's, 2026-12-18: "Switch"), by the newest release whose files it
#: covers. A released file keeps no `u`: it loads with `u` at 1 for its
#: history and goes on under the new reading from its fit as saved, so on
#: the probe's weighted rows its fit and every field read from it are its
#: own, held as `glm`'s are (`_own_size`), with no gate between them.
STEPS_OWN_SIZE: dict[str, str] = {
    name: "2.2.0" for name, kind, _, _ in probe.WORKLOAD if kind in ("pa", "ftrl", "sgd")
}
#: The reasons a row of an `OWN_SIZE` spec may be withheld for where the
#: release's served it, or served where the release's withheld it: the gates
#: that read the fit's error at the weights' own size.
OWN_SIZE_GATES = frozenset({"not_identified", "above_max_error_inflation"})
DECLARED.update(
    {
        (name, since): "the next release, Fixed: `glm` reads its rows, and its ridge, "
        "at the weights' own size"
        for name, since in OWN_SIZE.items()
    }
)
DECLARED.update(
    {
        (name, since): "the next release, Changed: `pa`, `ftrl` and `sgd` read a row's "
        "weight in the stream's own unit"
        for name, since in STEPS_OWN_SIZE.items()
    }
)
#: The workload's `rls` and `krls` specs, whose prior and ridge count rows of
#: the learned rows' decayed mean weight `m = Σλ^a w / Σλ^a` since PLAN 788
#: (the same Changed entry and exception), where they were absolute, by the
#: newest release whose files it covers: a fit from the start moves. A
#: released file keeps no `m`: it loads with the prior or ridge its factor
#: holds read as sized at `m = 1`, its history at 1. `rls` re-sizes its
#: prior only once the mean has moved by about 0.001 of a prediction's
#: standard error from the one it holds, which on the probe's second half,
#: after a first half's weight, it never does: it goes on as the release did,
#: to the bit. `krls`'s refits its window or adds the ridge at each solve
#: under a decay, so its continuation is its own, held as `glm`'s is
#: (`_own_size`).
PRIORS_MOVED: dict[str, str] = {
    name: "2.2.0" for name, kind, _, _ in probe.WORKLOAD if kind in ("rls", "krls")
}
DECLARED.update(
    {
        (name, since): "the next release, Changed: `rls`'s prior and `krls`'s ridge "
        "count rows of the stream's own size"
        for name, since in PRIORS_MOVED.items()
    }
)
OWN_SIZE.update(STEPS_OWN_SIZE)
OWN_SIZE.update({name: "2.2.0" for name, kind, _, _ in probe.WORKLOAD if kind == "krls"})
#: The workload's `quantile` specs (`quantile` and `full_quantile`), which since
#: PLAN 821 (the next release's Changed; rule 5's ninety-third exception,
#: granted by the user 2026-12-21) track a centered MAD residual scale via
#: `SignedEwQuantile(32, 6)`, default `quantile_eps=None` to the vanishing
#: *conquer* bandwidth `((k + ln max(n, 1)) / n)^0.4` over true decayed Kish
#: sample size `n = (sum v)^2 / sum v^2`, and apply unit-score Newton weighting
#: (`w / (2 * width)` in-band, `w * s * psi` out-of-band). A released file of
#: `<= 2.2.0` loads under tier (a)/(c) with its pre-76 `mad` sketches retained
#: as fallback until `iqr` accumulates spread, `vsq` seeded from `wsq`, raw
#: `wband` seeded from `wj`, and `wj`/`cov` rescaled to unit-score units at
#: load. Files of `1.0.0..2.0.0` saved `warm_by_variance = false` and stay in
#: the 40*k = 160-row OLS warm-up throughout the 400-row probe (`~133` rows per
#: group), so they never take a quantile Newton step; files of `2.1.0..2.2.0`
#: (`warm_by_variance = true`) leave warm-up in the first half.
#: Since PLAN 889 a fit under the MAD (`1.4.0` on) also serves the level its
#: rows' residuals call for, on least-squares rows too, read from what the file
#: holds of them; this part's exception to rule 5 awaits the user. So
#: `weight_sum`, `withheld_reason` and nullity continue to the bit while
#: predictions, coefficients and residual-fed diagnostics go on under the new
#: rule (`_own_size`). A file of `1.0.0..1.3.0` keeps the RMS and no level, and
#: continues as its release did (`PIT_SEEDED` aside on `full_quantile`).
QUANTILE_CONQUER: dict[str, tuple[str, str]] = {
    name: ("1.4.0", "2.2.0") for name, kind, _, _ in probe.WORKLOAD if kind == "quantile"
}
DECLARED.update(
    {
        (name, since): "the next release, Changed: `quantile` uses a centered MAD residual "
        "scale, the vanishing bandwidth `((k + ln n) / n)^0.4` over true Kish size, and "
        "unit-score Newton weights, and serves the level its rows' residuals call for"
        for name, (_, since) in QUANTILE_CONQUER.items()
    }
)
#: How far a `quantile` file's predictions may part from its release's, each
#: over `1 + |v|`: the worst measured (0.403; 0.464 of 2.1.0's) with half as much
#: again, by release.
QUANTILE_PRED = {
    "1.4.0": 0.61,
    "1.5.0": 0.61,
    "1.6.0": 0.61,
    "2.0.0": 0.61,
    "2.1.0": 0.7,
    "2.2.0": 0.61,
}
#: The workload's `bandit` specs, which read each arm's sums over the learned
#: rows' decayed mean weight since PLAN 802 (the next release's Changed; rule
#: 5's ninety-seventh exception, the user's, 2026-12-22). A 2.2.0 file keeps no
#: mean: it loads with it at 1 for its history and goes on under the new
#: reading, its scores and the arms they choose its own, the rest held as
#: `glm`'s is (`_own_size`). A 2.1.0 file keeps its absolute ridge and goes on
#: to the bit.
BANDIT_SIZED: dict[str, tuple[str, str]] = {
    name: ("2.2.0", "2.2.0") for name, kind, _, _ in probe.WORKLOAD if kind == "bandit"
}
DECLARED.update(
    {
        (name, since): "the next release, Changed: `bandit`'s ridge counts rows of the "
        "stream's own mean weight"
        for name, (_, since) in BANDIT_SIZED.items()
    }
)
#: Rule 5's hundred-and-sixteenth exception (the user's, 2026-12-26): linear
#: leaves (`PerceptronLeaf` and `RidgeLeaf`) normalize step sizes, standardized
#: variance denominators, and ridge penalties by each leaf's running mean
#: single-row weight `own_size`. A 2.2.0 `hoeffding_tree_regressor` file (the
#: first release with default `leaf_prediction="adaptive"`) saved no `own_size`,
#: loads with `own_size = 1.0`, and continues on non-unit weights under the
#: normalized rule (`_own_size`); a 2.1.0 file used `leaf_prediction="mean"`
#: and continues under `KISH_FROM_LOAD` unchanged.
LEAF_LINEAR_SIZED: dict[str, tuple[str, str]] = {
    name: ("2.2.0", "2.2.0")
    for name, kind, _, _ in probe.WORKLOAD
    if kind == "hoeffding_tree_regressor"
}
DECLARED.update(
    {
        (name, since): "the next release, Changed: linear leaves normalize step sizes "
        "and ridge penalties by each leaf's running mean single-row weight"
        for name, (_, since) in LEAF_LINEAR_SIZED.items()
    }
)
#: The specs held as `OWN_SIZE`'s are, from one release to another.
SIZED_BETWEEN = QUANTILE_CONQUER | BANDIT_SIZED | LEAF_LINEAR_SIZED
#: The workload's `expectile` specs under the adaptive refit whose released
#: files hold a refit still trying, which commits since PLAN 815 (the next
#: release's Changed) only where its replay passes. Such a file goes on under
#: the replay from its next try, so its commit, and every field read from the
#: fit after it, are its own (measured 2026-12-19 on macOS arm64:
#: `full_expectile`'s coefficients by 1.2e-2 of `1 + |v|`, its `pred_y` by
#: 4.8e-3 on one row); what the replay leaves alone is held as `glm`'s is
#: (`_own_size`). The `glm` specs' files move by the same entry inside
#: `OWN_SIZE`'s: a 2.1.0 `full_glm` withholds one row by its identification
#: gate where the release served it, so the floor and break checks of an
#: `OWN_SIZE` spec leave a row of `OWN_SIZE_GATES` to `_own_size`. Rule 5's
#: eighty-ninth exception (the user's, 2026-12-19: "Switch").
#: Empty since PLAN 827 at the `kept^0.5` plateau; re-engaged on `2.2.0`
#: alone by PLAN 829 (`kept^0.65`), because `2.2.0` (schema 75) saved
#: `kept_mid` and its try on row 197 no longer passes the stricter plateau
#: (measured against 2.2.0's wheel: `pred_y` 4.8e-3 on row 198, `coef`
#: 2.5e-2; against this build's own: 3.3e-13 under PLAN 828). `2.1.0`
#: (schema 72, no `kept_mid`) stays held to `WITHIN`'s `2e-4`.
REPLAYED: dict[str, tuple[str, str]] = {"full_expectile": ("2.2.0", "2.2.0")}
DECLARED.update(
    {
        (name, last): "the next release, Changed: an adaptive refit commits only where "
        "the one-pass fit would follow it"
        for name, (_, last) in REPLAYED.items()
    }
)

KISH_FLOOR: dict[str, str] = {
    name: "2.1.0"
    for name, kind, kw, _ in probe.WORKLOAD
    if kind in KISH_FLOOR_KINDS and kw.get("min_weight") is None
}
# `ew_cov`'s components refresh once its floor is met, so a spec of it with
# `pca` has its components' cadence from the first half's floor: a released
# file's from the weight's, this build's own from Kish's size.
DECLARED.setdefault(
    ("ew_cov_full", "2.1.0"),
    "the next release, Changed: the default `min_weight` floor reads Kish's effective size",
)

# Review 2026-12-11, VOL-03 (FABLE-B F6): `realized` multiplies bipower
# variation by `NW / PW` in both `bv` and `bns`. A state saved at schema 73
# or earlier (including 2.1.0's schema 72) loads with `unscaled_bv = true`
# and continues to the bit as 2.1.0 did (no rule-5 exception).
DECLARED.setdefault(
    ("realized", "2.1.0"),
    "the next release, Changed: `realized` scales bipower variation by `NW / PW` "
    "in both `bv` and `bns`",
)

#: Rule 5's sixty-fifth exception (the user's grant of 2026-12-12 for the review's
#: fixes): a spec of `HORIZON_PINNED`'s shape but with `emit_calibration`,
#: which read the embargo as a horizon on the clock from 2.1.0 on. 2.1.0's
#: file keeps that horizon, so its calibration goes on as saved;
#: the readers the horizon moved start their forms on the clock empty at the
#: load (`RESTARTED_READERS`), every other sum going on, and it says so.
CALIBRATION_KEPT: frozenset[str] = frozenset(
    name
    for name, _, kw, _ in probe.WORKLOAD
    if kw.get("clock")
    and kw.get("embargo")
    and not kw.get("horizon_rows")
    and kw.get("emit_calibration")
    and any(kw.get(k) for k in ("emit_breaks", "emit_specification", "emit_robust_se"))
)
#: The fields of the readers a `CALIBRATION_KEPT` file restarts, by prefix:
#: the CUSUMs and `break_wald` (the long-run factor), Breusch and Pagan's,
#: RESET's and Ljung and Box's tests, and `se_coef_hac`.
RESTARTED_READERS = (
    "cusum_",
    "break_wald_",
    "breusch_pagan_",
    "ramsey_reset_",
    "ljung_box_",
    "se_coef_hac",
)
#: What the restart says, once a spec.
RESTARTED_NOTICE = "start from the load, empty, on the clock"

#: The first release whose calibration read a clocked embargo as a horizon
#: on the clock; a file from one before read none anywhere, and is pinned.
CALIBRATION_ON_CLOCK = "2.1.0"

#: The first release whose every reader of a `HORIZON_PINNED` spec read a
#: clocked embargo as a horizon on the clock (schema above 73,
#: `crates/rheon-polars/src/bank/old_horizon.rs`): its file holds the
#: horizon, is not pinned at `horizon_span=0`, and says nothing, as this
#: build's own.
HORIZON_ON_CLOCK = "2.2.0"


def _horizon_on_clock(version: str) -> bool:
    """Whether `version`'s file holds the horizon on the clock in every
    reader (`HORIZON_ON_CLOCK`)."""
    return version == THIS_BUILD or _version(version) >= _version(HORIZON_ON_CLOCK)


def _restarts(version: str) -> frozenset[str]:
    """The `CALIBRATION_KEPT` specs whose readers restart in `version`'s file."""
    if version == THIS_BUILD or _version(version) != _version(CALIBRATION_ON_CLOCK):
        return frozenset()
    return CALIBRATION_KEPT


def _pinned(version: str) -> frozenset[str]:
    """The specs `version`'s file is pinned at `horizon_span=0` for."""
    if version != THIS_BUILD and _version(version) < _version(CALIBRATION_ON_CLOCK):
        return HORIZON_PINNED | CALIBRATION_KEPT
    return HORIZON_PINNED


def _pit_seeded(
    mine: pl.DataFrame, want: pl.DataFrame, gates: frozenset[str] = frozenset()
) -> tuple[pl.DataFrame, pl.DataFrame, list[str]]:
    """``mine`` and ``want`` without the fields `PIT_SEEDED` moves, and what
    of those fields does not hold: each a number wherever the release's is,
    but on a row this build withholds by one of `gates` (`OWN_SIZE_GATES`,
    whose verdict `_own_size` holds), and at least one of them parting from
    the release's somewhere."""
    mine, want = _plain(mine), _plain(want)
    gated = np.zeros(mine.height, dtype=bool)
    for c in (c for c in mine.columns if c.endswith(".withheld_reason")):
        gated |= np.array([r in gates for r in mine[c].cast(pl.String).to_list()], dtype=bool)
    moved = [
        c for c in want.columns if c.split(".", 1)[-1].startswith(PIT_MOVED) and c in mine.columns
    ]
    out = []
    if not moved:
        out.append("no field of `emit_breaks` to excuse")
    parted = False
    for c in moved:
        u, v = mine[c].to_numpy(), want[c].to_numpy()
        u = np.asarray(u, dtype=float)
        v = np.asarray(v, dtype=float)
        lost = np.isfinite(v) & ~np.isfinite(u) & ~gated
        if lost.any():
            out.append(f"{c}: row {int(np.flatnonzero(lost)[0])} lost the release's number")
        parted |= bool(np.any(~((u == v) | (np.isnan(u) & np.isnan(v)))))
    if moved and not parted:
        out.append("the fields of `emit_breaks` go on as the release's: no move to excuse")
    return mine.drop(moved), want.drop(moved), out


#: Rule 5's sixty-sixth exception (the user's grant of 2026-12-12 for the review's
#: fixes): a robust sandwich's bread is the matrix its fit inverts, so it
#: carries the fit's penalty, read at the weight its rows carry. A released
#: `ewridge` file with an intercept holds that weight as its bread's first
#: entry, so it takes the penalty at the load and its `se_coef_*` move by
#: the ridge's share of the bread; every other field goes on as before
#: (measured on macOS arm64, 2026-12-12: at most `PENALIZED_WITHIN` of
#: `1 + |v|` on the probe's default ridge).
BREAD_PENALIZED: frozenset[str] = frozenset(
    name
    for name, builder, kw, _ in probe.WORKLOAD
    if builder == "ewridge" and kw.get("emit_robust_se")
)
#: The fields `BREAD_PENALIZED` moves, by prefix: every robust standard error.
PENALIZED_MOVED = "se_coef_"
#: Their bound, relative to ``1 + |v|``.
PENALIZED_WITHIN = 1e-6


def _penalized_bread(
    mine: pl.DataFrame, want: pl.DataFrame
) -> tuple[pl.DataFrame, pl.DataFrame, list[str]]:
    """``mine`` and ``want`` without the fields `BREAD_PENALIZED` moves, and
    what of those fields does not hold: each within `PENALIZED_WITHIN` of
    the release's, and at least one of them parting from it somewhere."""
    mine, want = _plain(mine), _plain(want)
    moved = [
        c
        for c in want.columns
        if c.split(".", 1)[-1].startswith(PENALIZED_MOVED) and c in mine.columns
    ]
    out = []
    parted = False
    for c in moved:
        gap, exact = _gaps(mine[c], want[c])
        parted |= bool((~exact).any())
        if (gap > PENALIZED_WITHIN).any():
            row = int(np.flatnonzero(gap > PENALIZED_WITHIN)[0])
            out.append(f"{c}: row {row} parts by {float(gap.max()):.1e} of 1 + |v|")
    if not parted:
        out.append("the robust standard errors go on as the release's: no move to excuse")
    return mine.drop(moved), want.drop(moved), out


def _identified(
    mine: pl.DataFrame, want: pl.DataFrame, ours: pl.DataFrame, name: str
) -> tuple[pl.DataFrame, list[str]]:
    """``want`` with the rows the identification rule now withholds taken as
    ``mine`` reports them (`IDENTIFIED`), and what of them does not hold:
    each such row withheld as `above_max_error_inflation`, and by this
    build's own continuation ``ours`` too, the leading run aside."""
    mine, want, ours = _plain(mine), _plain(want), _plain(ours)
    pred = f"{name}.pred_y"
    newly = _withheld_float(mine[pred]) & ~_withheld_float(want[pred])
    out = []
    if not newly.any():
        out.append(f"{name}: no row newly withheld, so the rule was not taken on load")
    reasons = mine[f"{name}.withheld_reason"].to_numpy()[newly]
    if not (reasons == "above_max_error_inflation").all():
        out.append(f"{name}: a newly withheld row names {set(reasons)}")
    lead = np.arange(mine.height) < mine.height // 10
    stray = newly & ~_withheld_float(ours[pred]) & ~lead
    if stray.any():
        out.append(
            f"{name}: row {int(np.flatnonzero(stray)[0])} withheld, served by this build's own"
        )
    fit = [c for c in want.columns if c.split(".", 1)[-1].startswith(IDENTIFIED_FIT)]
    taken = pl.Series(newly)
    want = want.with_columns(
        pl.when(taken).then(mine[c]).otherwise(pl.col(c)).alias(c) for c in fit
    )
    return want, out


def _withheld_float(series: pl.Series) -> np.ndarray:
    """Each row of a float column or float list: whether it is null or NaN
    throughout."""
    out = np.zeros(series.len(), dtype=bool)
    for i, v in enumerate(series.to_list()):
        if v is None:
            out[i] = True
            continue
        flat = np.array(_flatten(v if isinstance(v, list) else [v]), dtype=float)
        out[i] = bool(np.isnan(flat).all())
    return out


def _label_window(mine: pl.DataFrame, ours: pl.DataFrame, name: str, version: str) -> list[str]:
    """A released `label_clock` file's rows against this build's own
    continuation (`LABEL_WINDOW`): withheld, with its reason, on a leading
    run of rows, the window's fields null there; every field within `GOLDEN`
    after it, and every field that reads no window within `GOLDEN`
    throughout."""
    mine, ours = _plain(mine), _plain(ours)
    out = []
    reasons = [c for c in mine.columns if c.split(".", 1)[-1] == "withheld_reason"]
    if not reasons:
        return [f"{name}: no withheld_reason column"]
    held = (mine[reasons[0]] == LABEL_WINDOW_REASON).fill_null(False).to_numpy()
    # The transition: each group's rows up to its last withheld one, so the
    # rows through the stream's last withheld row (a group's own may end
    # sooner, and match this build's own from there).
    run = int(np.flatnonzero(held)[-1]) + 1 if held.any() else 0
    spread = any(c.split(".", 1)[-1].startswith(LABEL_WINDOW_SPREAD) for c in ours.columns)
    if run == 0:
        out.append(f"{name}: no row withheld, so nothing was inherited")
    elif run >= mine.height // (2 if spread else 4):
        out.append(f"{name}: the transition runs to row {run}")
    for c in ours.columns:
        field = c.split(".", 1)[-1]
        if field == "withheld_reason":
            same = mine[c].eq_missing(ours[c]).to_numpy() | held
            if not same.all():
                out.append(f"{c} parts from this build's own off the withheld rows")
            continue
        if not (ours[c].dtype.is_float() or isinstance(ours[c].dtype, pl.List)):
            if not mine[c].equals(ours[c]):
                out.append(f"{c} parts from this build's own")
            continue
        gap, _ = _gaps(mine[c], ours[c])
        if field == "settled_frac" and _version(version) <= _version("2.0.0"):
            if gap.max() > ZERO_WEIGHT_WITHIN:
                out.append(f"{c} parts by {gap.max():.1e}")
            continue
        if not field.startswith(LABEL_WINDOW_FIT):
            if gap.max() > GOLDEN:
                out.append(f"{c} parts by {gap.max():.1e}, a field that reads no window")
            continue
        # A row of the transition is withheld, or its group's transition
        # has ended and it is this build's own.
        withheld = _withheld_float(mine[c])
        bad = (~withheld & (gap > GOLDEN))[:run]
        # Under a spread the fit's fields are withheld on a leading run of
        # its own, and every row withheld as inherited withholds the spread.
        if field.startswith(LABEL_WINDOW_SPREAD) or not spread:
            if held.any() and not withheld[held].all():
                out.append(f"{c} is not withheld on a row withheld as inherited")
        elif held.any() and not withheld[np.flatnonzero(held)[0]]:
            out.append(f"{c} is not withheld on the first row withheld as inherited")
        if bad.any():
            out.append(f"{c} parts from this build's own on row {int(np.flatnonzero(bad)[0])}")
        after = gap[run:]
        if after.size and after.max() > GOLDEN:
            out.append(f"{c} parts by {after.max():.1e} after the transition")
    return out


def _cut_at_read(mine: pl.DataFrame, ours: pl.DataFrame, name: str) -> list[str]:
    """A 2.1.0 file's rows against this build's own continuation
    (`CUT_AT_READ`): every field to the bit, but a field that reads the fit,
    which may part on a leading run of rows and on none after it."""
    mine, ours = _plain(mine), _plain(ours)
    out = []
    parted = np.zeros(mine.height, dtype=bool)
    for c in ours.columns:
        if ours[c].dtype == pl.String:
            exact = mine[c].eq_missing(ours[c]).to_numpy()
        else:
            _, exact = _gaps(mine[c], ours[c])
        if exact.all():
            continue
        # Which rows the fit withholds reads the fit too (`IDENTIFIED`).
        fit = CUT_AT_READ_FIT + (("withheld_reason",) if name in IDENTIFIED else ())
        if not c.split(".", 1)[-1].startswith(fit):
            out.append(f"{c} parts from this build's own on {int((~exact).sum())} rows")
        parted |= ~exact
    if parted.any():
        last = int(np.flatnonzero(parted)[-1])
        # The served fit is the saved one until the first solve after the
        # load: a run at the stream's start, well short of the stream.
        if last >= mine.height // 10:
            out.append(f"{name}: the fit parts from this build's own up to row {last}")
    else:
        out.append(f"{name}: the saved fit was never served (no row parts)")
    return out


def _class_from_probabilities(frame: pl.DataFrame, name: str) -> list[str]:
    """``class`` is the class of the larger probability on each row."""
    frame = _plain(frame)
    probs = [c for c in frame.columns if c.startswith(f"{name}.p_")]
    picked = np.array([c.split(".p_", 1)[1] for c in probs])[
        frame.select(probs).to_numpy().argmax(axis=1)
    ]
    held = frame[f"{name}.class"].to_numpy() == picked
    return [] if held.all() else [f"{name}.class is not its row's likeliest class"]


def _online() -> bool:
    """Whether PyPI answers. An HTTP error is an ``OSError``, and a 404 here
    is PyPI saying the package is gone, so only what a retry could fix reads
    as offline (`data.is_transient`, review 2026-10-05, TA3)."""
    try:
        urllib.request.urlopen("https://pypi.org/simple/rheon/", timeout=15).close()
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        if not is_transient(e):
            raise
        return False
    return True


#: Rule 5's hundred-and-seventh exception (PLAN 908): `holt`'s trend is
#: counted by the clock its slopes were measured over and not by its rows'
#: weights. A file of any release holds that count by rows; it is put on the
#: clock at the first row each target learns, and the fit goes on under the
#: new form. Its first forecast is the release's, and the rest are held to
#: the release's own continuation within the spec's bound here, relative to
#: ``1 + |v|``, measured over every release: 0.10 in ``holt``'s residuals, and
#: 2.1 in ``full_holt``'s, a RESET statistic folded from them, whose own
#: predictions and residuals are ``holt``'s.
TREND_ON_THE_CLOCK: dict[str, float] = {"holt": 0.11, "full_holt": 2.2}
DECLARED.update(
    {
        (name, "2.2.0"): "the next release, Fixed: `holt`'s trend no longer runs away on a "
        "clock of uneven steps"
        for name in TREND_ON_THE_CLOCK
    }
)

#: Rule 5's hundred-and-ninth exception (PLAN 908, CLS-02): `ew_class` under a
#: Gaussian likelihood scores each class by what its rows predict, not by a
#: Gaussian at their moments. A prediction is a function of the saved sums
#: alone, and those go on. So a file of 2.1.0 or later still goes on as this
#: build's own to the bit, in every field; and an older file, whose sums part
#: from this build's own by the entries above, is held in every field but
#: ``class`` and ``p_*`` to its release's own continuation, as before, and in
#: those two to this build's own within the spec's bound here, relative to
#: ``1 + |v|``, measured over every release of them: 2.3e-16 in `ew_class`,
#: and 0.013 in `ew_class_window`, whose sums were cut from the window at
#: another row (`CUT_AT_READ`).
PREDICTIVE: dict[str, float] = {"ew_class": 1e-15, "ew_class_window": 0.014}
PREDICTIVE_SINCE = "2.0.0"

#: Each build's states, written once a module run: the loading test and the
#: continuation test read the same files.
_SAVED: dict[str, tuple[dict, Path]] = {}


def _saved(version: str, factory: pytest.TempPathFactory) -> tuple[dict, Path]:
    if version not in _SAVED:
        _SAVED[version] = _states(version, factory.mktemp("states"))
    return _SAVED[version]


def _states(version: str, out: Path) -> tuple[dict, Path]:
    """The workload's states as ``version`` writes them, and its manifest."""
    manifest = out / "manifest.json"
    if version == THIS_BUILD:
        probe.states(str(out), str(manifest))
    else:
        if not _online():
            pytest.skip("offline: the released wheel cannot be downloaded")
        python = compare.released_python(version)
        # `-I`: the released build imports its own package, not this checkout's.
        subprocess.run(
            [
                str(python),
                "-I",
                str(REPO / "scripts" / "release_probe.py"),
                "--states",
                str(out),
                str(manifest),
            ],
            check=True,
        )
    return json.loads(manifest.read_text(encoding="utf-8")), out


@pytest.fixture(scope="module", params=REFUSED)
def refused(request, tmp_path_factory):
    """A release before 1.0: its version, its manifest, its states."""
    version = request.param
    manifest, out = _states(version, tmp_path_factory.mktemp(f"states-{version}"))
    return version, manifest, out


@pytest.fixture(scope="module", params=LOADED)
def loaded(request, tmp_path_factory):
    """A release from 1.0, or this build: its version, manifest, states."""
    version = request.param
    manifest, out = _saved(version, tmp_path_factory)
    return version, manifest, out


def test_every_spec_was_saved_by_the_release_at_an_older_schema(refused):
    version, manifest, _ = refused
    assert manifest["version"] == version
    # The specs that reach the paths the first workload did not are written
    # against the 1.0 API: a release before it may refuse one by a parameter
    # it lacks (review round 9, J-2). The first workload's are held as before.
    reach = {name for name, *_ in probe.REACH}
    assert [n for n in manifest["saved"] if n not in reach] == [
        n for n in _buildable(version) if n not in reach
    ]
    newer = {name for name, *_ in probe.WORKLOAD} - set(manifest["saved"]) - reach
    assert set(manifest["refused"]) - reach == newer
    builders = {name: builder for name, builder, *_ in probe.WORKLOAD}
    for name, why in manifest["refused"].items():
        if name not in reach and not _parameter_newer(name, version):
            # The refusal names the builder a spec calls, which two specs of
            # one kind (`glm`, `glm_tweedie_cap`) share.
            assert why.startswith("AttributeError") and builders.get(name, name) in why, (
                name,
                why,
            )
    # An older schema: the refusal below is by the version, not the layout.
    assert manifest["schema"] < rp.schema_version()


def test_a_pre_1_0_state_is_refused_by_its_version(refused):
    version, manifest, states = refused
    built = _built(version)
    for name, _, _, reads in probe.WORKLOAD:
        if name not in manifest["saved"]:
            continue
        specs = [built[r] for r in reads] + [built[name]]
        with pytest.raises(ValueError) as e:
            rp.ModelBank.load(states / f"{name}.state", specs=specs)
        message = str(e.value)
        assert "written by a version of rheon older than this one reads" in message, message
        assert "fit it on its input" in message, message


def _floats(frame: pl.DataFrame, prefix: str = "") -> dict[str, np.ndarray]:
    """Every float in a frame, by column, with structs and lists opened."""
    out: dict[str, np.ndarray] = {}
    for name in frame.columns:
        s = frame[name]
        if s.dtype == pl.Struct:
            out.update(_floats(s.struct.unnest(), f"{prefix}{name}."))
            continue
        if isinstance(s.dtype, pl.List):
            # Flattened by hand, not with `explode`, whose default polars is
            # changing: nulls stay NaN, empty lists add nothing.
            flat = _flatten(s.to_list())
            if flat and all(isinstance(v, float) for v in flat):
                out[f"{prefix}{name}"] = np.array(flat, dtype=float)
            continue
        if s.dtype == pl.Float64:
            out[f"{prefix}{name}"] = s.to_numpy()
    return out


def _flatten(values: list) -> list:
    out: list = []
    for v in values:
        if isinstance(v, list):
            out.extend(_flatten(v))
        else:
            out.append(float("nan") if v is None else v)
    return out


def _worst_gap(got: pl.DataFrame, want: pl.DataFrame) -> float:
    """The largest gap between two frames' floats, relative to ``1 + |v|``,
    after their nulls are held to the same rows."""
    a, b = _floats(got), _floats(want)
    assert a.keys() == b.keys()
    worst = 0.0
    for name in a:
        u, v = a[name], b[name]
        assert u.shape == v.shape, name
        np.testing.assert_array_equal(np.isnan(u), np.isnan(v), err_msg=name)
        ok = np.isfinite(v)
        if ok.any():
            worst = max(worst, float((np.abs(u[ok] - v[ok]) / (1 + np.abs(v[ok]))).max()))
    return worst


def _tables(bank: rp.ModelBank, name: str) -> list[pl.DataFrame]:
    """What a model keeps and a row does not show (``probe.tables``): the
    rows a closed group emits, the coefficients where the kind has them (the
    rest refuse by name), and ``marginal``'s pairs table."""
    return list(probe.tables(bank, name).values())


def test_a_released_state_loads_and_goes_on_as_this_builds_own(loaded):
    version, manifest, states = loaded
    assert manifest["saved"] == _buildable(version)
    assert set(manifest["refused"]) == {n for n, *_ in probe.WORKLOAD} - set(manifest["saved"])
    df = probe.stream()
    first, second = df.head(probe.HALF), df.slice(probe.HALF)
    built = _built(version)
    # Every file goes on to the bit, as the release comparison holds the
    # outputs (review round 9, J-5: a bound of 1e-12 was described as the
    # comparison's, which allows nothing). A spec a CHANGELOG entry moved
    # since the release is named in `DECLARED`, and held here to its row
    # count, since its rows withheld may move too (task 278's `kalman`);
    # `test_a_moved_spec_goes_on_as_its_release_did` holds every field of it
    # to the release's own continuation. `OWN_WITHIN` and `POWER_WITHIN`
    # name the specs held to a bound.
    moved = _moved(version)
    gaps = {}
    for name, _, _, reads in probe.WORKLOAD:
        if name not in manifest["saved"]:
            continue
        specs = [built[r] for r in reads] + [built[name]]
        file_bank = rp.ModelBank.load(states / f"{name}.state", specs=specs)
        # A released file before `PINS_HELD` keeps the in-sample warm-up
        # (review 1211, EWR-01), so this build's own is under it too.
        if _holds_its_gate_form(version):
            own = rp.ModelBank(specs)
        elif _holds_its_pins(version):
            # A file of 2.2.0 holds its pins, but not the noise gate's form
            # 763 added after it: it loads with that pinned (`pin_released`).
            own = rp.ModelBank(_gate_released(specs))
        else:
            own = rp.ModelBank(_in_sample(specs))
        own.fit_predict(first)
        got_rows = file_bank.fit_predict(second).select(name)
        want_rows = own.fit_predict(second).select(name)
        if name in moved:
            assert got_rows.height == want_rows.height, name
            continue
        gap = _worst_gap(got_rows, want_rows)
        for got, want in zip(_tables(file_bank, name), _tables(own, name), strict=True):
            assert got.height == want.height, name
            if got.height:
                gap = max(gap, _worst_gap(got, want))
        gaps[name] = gap
    within = {**OWN_WITHIN, **POWER_WITHIN}
    wrong = {k: f"{v:.1e}" for k, v in gaps.items() if not v <= within.get((k, version), 0.0)}
    assert not wrong, wrong


def _moved(version: str) -> set[str]:
    """The specs a CHANGELOG entry moved since ``version``: its files go on
    from their own numbers, not this build's."""
    if version == THIS_BUILD:
        return set()
    return {n for (n, since), _ in DECLARED.items() if _version(version) <= _version(since)}


#: The releases whose moved specs go on as the release itself goes on from
#: the same file, run under its own wheel: every release whose files load
#: and that has a spec a CHANGELOG entry moved since (a release with none
#: goes on as this build's own in every spec, above).
#: The CHANGELOG says so of each entry in `DECLARED`: `sgd` loads with the
#: old rules and goes on to the bit, `kalman` goes on as it was fitted,
#: `holt` with the textbook gains, the residual spread folding only the
#: residuals it reported, `hmm` exactly as that release did, `huber`'s
#: sketch with its fixed buckets, a Huber file of 1.2.0 on the scale it was
#: fitted with. Measured 2026-10-31: every field of every moved spec of the
#: five to the bit but those `WITHIN`, `ROUNDED`, `UPPER_READ`, `YOUNG` and `RESETS` name.
RESUMED = _from_1_0([v for v in RELEASES if _major(v) >= 1 and _moved(v)])

#: The golden pipeline's tolerance, the library's bound for a move within
#: rounding (`tests/test_golden_pipeline.py`).
GOLDEN = 1e-12

#: Where a moved spec's file goes on within a tolerance of its release's own
#: continuation, not to the bit, relative to ``1 + |v|``, as `DECLARED` is
#: keyed: ``(spec, the newest release whose files it covers)``.
#: - `lasso`'s `tol` is relative to the target's spread since 1.3.0, and a
#:   state of an earlier schema goes on within 1e-9 (CLAUDE.md rule 5's third
#:   exception): 6.8e-10 at most here.
#: - A windowed file of 1.2.0 or older recorded no per-row decay factors,
#:   so once a snapshot taken after its load is the window's edge it goes on
#:   within the golden tolerance (rule 5's first exception): 2.9e-15 here.
#: - A blocked `ewridge`'s target cross-moments moved in their last bits in
#:   1.1.0: a file of 1.0.x goes on within rounding, 8.3e-16 here.
#: - `holt` divides once into each denominator on its row-to-row chain and
#:   multiplies by the reciprocal since task 291a, so a file of any release
#:   goes on within rounding (CLAUDE.md rule 5's fifth exception): its
#:   predictions by about 2e-16, and the diagnostics derived from many rows,
#:   which amplify a last bit (the calibration's Wald, Ramsey's RESET), by up
#:   to 2.0e-13 here, inside the golden tolerance.
#: - `bocpd`'s diagonal form of two features or more adds its log densities
#:   as the logs of products of blocks of 8 (rule 5's sixteenth exception), so
#:   a file of any release goes on within rounding of that release's own
#:   continuation, not to the bit: 1.8e-13 at most here (`run_mean`), inside
#:   the golden tolerance.
#: - `sgd` and `pa` under `standardize` read each row in the stream's own
#:   unit of weight since review C1 (rule 5's twenty-third exception), so a
#:   file of any release, its rows weighted, goes on by the new read from the
#:   old read's moments and fit. Measured 2026-11-20 on every 1.x and 2.0.0
#:   release, the largest gap of any field, of `1 + |v|`: the predictions,
#:   residuals and coefficients 2.9e-3 (`sgd_logistic`) to 2.1e-2 (`pa`,
#:   `pa_pa1`), so 0.06; a diagnosed spec's statistics up to 6.6e-2
#:   (`full_sgd`'s Jarque-Bera) and 8.0e-2 (`full_pa`'s `hit_rate`), so
#:   0.25. No non-float field, no null and no withheld row moved.
WITHIN: dict[tuple[str, str], float] = {
    ("bocpd", "1.5.0"): GOLDEN,
    ("full_holt", "1.3.0"): GOLDEN,
    ("holt", "1.3.0"): GOLDEN,
    ("full_lasso", "1.3.0"): 1e-9,
    ("lasso_window", "1.3.0"): 1e-9,
    # Rule 5's hundred-and-sixth exception (PLAN 908), but for `WIDER`.
    ("full_lasso", "2.1.0"): 1e-9,
    **{
        (name, "1.2.0"): GOLDEN
        for name in ("ridge_window", "ridge_both", "marginal_window", "lasso_window")
    },
    ("ew_class_window", "1.2.0"): GOLDEN,
    ("ridge_blocked", "1.0.1"): GOLDEN,
    **{(name, "2.0.0"): 0.25 if name.startswith("full_") else 0.06 for name in READ_ANEW},
    # PLAN 678: a release's `expectile` file goes on under the penalty at the
    # rows' own weights from its seeded moments. At the default ridge it parts
    # from the release's own continuation, relative to `1 + |v|` (macOS
    # arm64, 2026-12-06): `expectile` and `expectile_refit_span` by 2.4e-6 at
    # most, in `resid_y`; `full_expectile` by 6.1e-5, in `abs_resid_q0.1_y`
    # on two rows (its predictions 3.1e-6, its diagnostics 1.5e-5).
    ("expectile", "2.1.0"): 1e-5,
    ("expectile_refit_span", "2.1.0"): 1e-5,
    ("full_expectile", "2.1.0"): 2e-4,
    # PLAN 828 (rule 5's ninety-fourth exception, tier (b)): `expectile` ages
    # its refit buffer by one running decay factor, so a 2.2.0 file continues
    # within rounding (`expectile` 1.8e-16, `full_expectile` 3.3e-13 here),
    # inside the golden tolerance (`GOLDEN = 1e-12`).
    ("expectile", "2.2.0"): GOLDEN,
    ("full_expectile", "2.2.0"): GOLDEN,
}

#: Rule 5's hundred-and-sixth exception (the user's, 2026-12-24; PLAN 908): a
#: `lasso` solve reaches the optimum it stopped short of on correlated
#: features, from other starts, so a released file goes on to this build's own
#: run within what `tol` leaves (1e-10 of the target's spread), not to the bit.
#: By spec and release, how far, relative to ``1 + |v|``. Measured 2026-12-24
#: on macOS arm64, the same for both releases: `lasso` 6.5e-12, `enet`
#: 6.9e-12, `lasso_split` 5.8e-10. A 2.2.0 `full_lasso` parts by 9.9e-4, in the
#: residual spread and what is read from it at a penalty of 0: its decayed sums
#: hold the residuals of early solves that had stopped short, which fade with
#: the half-life. Nulls, `weight_sum` and every other type stay exact.
OWN_WITHIN: dict[tuple[str, str], float] = {
    **{
        (name, version): 1e-9
        for name in ("lasso", "enet", "lasso_split")
        for version in ("2.1.0", "2.2.0")
    },
    ("full_lasso", "2.2.0"): 2e-3,
}

#: `isotonic` decays by one power function on every system, where a release up
#: to 2.2.0 took the platform's, so a file's kept weights part from this build's
#: own by a last bit where the two powers do: 8 units of 2**-52, relative to
#: ``1 + |v|``, as in `test_a_2_2_0_isotonic_goes_on_within_its_powers_rounding`.
#: Measured 0 on macOS arm64 and 6.0e-16 (2.7 units) on windows-2022,
#: 2026-12-27; a last bit moved at random in every power gives 6.3 at most.
POWER_WITHIN: dict[tuple[str, str], float] = {
    ("isotonic", "2.1.0"): 2.0**-49,
    ("isotonic", "2.2.0"): 2.0**-49,
}

#: The same exception, a file against its release's own continuation: the
#: fields held wider than `WITHIN`, by prefix, for a spec's files of one
#: release. Each divides by a small spread (the residual's own, or what a
#: regression of the residuals leaves), so what `tol` leaves of a residual is
#: more of it: 1.34e-9 in `ramsey_reset_z__p0.05` and 1.03e-9 in
#: `zscore_z__p0.05`, every other field under 1e-9 (macOS arm64, 2026-12-24).
WIDER: dict[tuple[str, str], tuple[tuple[str, ...], float]] = {
    ("full_lasso", "2.1.0"): (("ramsey_reset_", "zscore_"), 5e-9),
}

#: The `expectile` specs whose 2.1.0 files load with their raw moments seeded
#: from their sums and go on under the new penalty (PLAN 678; rule 5's
#: fiftieth exception), each within its `WITHIN` bound.
MOMENTS_SEEDED = ("expectile", "expectile_refit_span", "full_expectile")


#: `ZERO_WEIGHT_MOVED`'s bound, relative to ``1 + |v|``. Measured 2026-11-21
#: on every 1.x and 2.0.0 release, the probe's rows of weight 0 all in the
#: first half: 4.2e-2 in `ridge_session`'s residuals (3.7e-2 in its
#: predictions), whose saved session and clock a zero-weight row moved;
#: every other spec 5.4e-11 at most (`enet`).
ZERO_WEIGHT_WITHIN = 0.05


def _within(name: str, version: str) -> float:
    """The widest tolerance `WITHIN` gives ``name`` for a file of ``version``."""
    found = [
        t for (n, since), t in WITHIN.items() if n == name and _version(version) <= _version(since)
    ]
    return max(found, default=0.0)


#: A diagnosed state of schema 61-63 goes on to this build's values in its
#: windowed `cusum_*` and `cusum_sq_*` fields while their sums are young
#: (CLAUDE.md rule 5's fourth exception): each is its sum over the square
#: root of its null's share of the plain variance, which this build reads at
#: the sums' age, `r(x)`, where a release read the filled share `r(inf)` at
#: every age. So where a young field parts from the release's, the two are
#: one sum read at two shares, `got / release = sqrt(r(inf) / r(x))`, and the
#: share it implies, `r(x) = r(inf) (release / got)²`, lies above the filled
#: one and at most 1 (the plain sum's, `x = 0`). The filled shares, by field
#: prefix: the CUSUM of squares' 1/2 (`cusum_null` at its own memory) in every
#: diagnosed spec; the CUSUM's `h_m / (h_m + h_c)` beside a fit that absorbs
#: a level, least squares or a quantile fit with an intercept, 1/2 here, its
#: fit's and its own memory being one; the other fits' CUSUM keeps the plain
#: sum, share 1 at every age, so it has no young form and goes on to the bit
#: (checks.rs, `cusum_absorber`). Measured 2026-10-31 on every 1.x release:
#: every such difference implies a share in `(1/2, 1]`; `full_holt`'s, on the
#: second half's rows 179-199 only, are its CUSUM of squares' first rows --
#: its diagnostics wait for the trend's memory to settle, the spread for
#: Kish's 10 rows, so its sums begin there, aged 0 to 0.5 (`q = e^{-x}` 1 to
#: 0.61), and the release divided them by 1/2 from their first row.
YOUNG_SQ = {"cusum_sq_": 0.5}
YOUNG = {**YOUNG_SQ, "cusum_": 0.5}
#: The diagnosed specs whose fit absorbs a level, so whose CUSUM is young too.
ABSORBS = {"full_ewridge", "full_rls", "full_lasso", "full_kalman", "full_quantile"}


def _young_rows(u: pl.Series, v: pl.Series, filled: float) -> tuple[np.ndarray, np.ndarray]:
    """The rows where a young field ``u`` parts from the release's ``v`` as
    one sum read at a younger share, and the rows where it parts otherwise:
    a null against a number, a sign, or an implied share outside
    ``(filled, 1]``."""
    a = u.cast(pl.Float64).to_numpy()
    b = v.cast(pl.Float64).to_numpy()
    nan_a, nan_b = np.isnan(a), np.isnan(b)
    differ = ~nan_a & ~nan_b & (a != b)
    with np.errstate(divide="ignore", invalid="ignore"):
        share = filled * (b / a) ** 2
    explained = differ & (a * b > 0) & (share > filled) & (share <= 1.0 + 1e-12)
    return explained, (nan_a != nan_b) | (differ & ~explained)


#: The fields whose arithmetic changed since 1.3.0 within rounding, by the
#: CHANGELOG's Fixed entry: the residuals' skewness reads `m_2·√m_2`, two
#: correctly rounded operations, where it read the platform's `pow`. They
#: and the Jarque-Bera statistic built on them move by an ulp or two (4e-16
#: of `1 + |v|` at most here), in every spec that emits its tails.
ROUNDED = (("skew_", "jarque_bera_"), 1e-15)

#: The diagnostics read from a co-moment matrix's upper triangle, by the
#: CHANGELOG's Changed entry (CLAUDE.md rule 5's sixth exception): every
#: `EwCov` keeps its matrix as the lower triangle and reads an upper entry as
#: its mirror, rounded apart from the entry a release kept on its own. The
#: specification, calibration and break tests and the information
#: coefficient each solve from one triangle and read their cross terms from
#: the other, so they part from every release's by rounding, in every
#: diagnosed spec. Measured 2026-11-01 on every 1.x release, of `1 + |v|`:
#: `calibration_*` 1.1e-13, `ramsey_reset_*` 3.9e-14, `break_wald_*`
#: 1.1e-14, `breusch_pagan_*` 8.8e-16, `ic_*` 2.7e-16.
UPPER_READ = (("calibration_", "ramsey_reset_", "break_wald_", "breusch_pagan_", "ic_"), GOLDEN)

#: A spec whose drift detector resets the model, by its flag: from the row
#: after one that fires, every field is what a fresh bank fed those rows
#: returns (the CHANGELOG's Fixed entry, "starts the model over exactly"),
#: so a file goes on as its release did up to its first reset, and as a
#: fresh bank of this build after it. A stream saved before the noise gate's
#: bound keeps the in-sample warm-up rule (review 1211, EWR-01), its resets
#: too, so the fresh bank is under ``error_inflation_form="in_sample"``.
RESETS = {"ridge_reset": "drift_y"}

#: The kinds whose warm-up reads ``error_inflation_form``.
INFLATION_FORM_KINDS = frozenset({"ewridge", "ar", "vector_ar", "hawkes"})


def _gate_released(specs: list[dict]) -> list[dict]:
    """``specs`` under the noise gate every release through 2.2.0 resolved
    for ``rls`` and a linear-Gaussian ``kalman`` (PLAN 763, schema 76): off,
    on the in-sample (``rls``) or per-row (``kalman``) form, which a file of
    those releases pins at its load."""
    out = []
    for s in specs:
        model = s.get("model", {})
        linear = model.get("type") == "kalman" and (
            model.get("family") in (None, "gaussian")
            and model.get("link") in (None, "identity")
            and model.get("filter") in (None, "linear")
        )
        if (model.get("type") == "rls" or linear) and s.get("error_inflation_form") is None:
            s = {
                **s,
                "error_inflation_form": "in_sample" if model.get("type") == "rls" else "per_row",
            }
            if s.get("max_error_inflation") is None:
                s = {**s, "max_error_inflation": float("inf")}
        out.append(s)
    return out


def _in_sample(specs: list[dict]) -> list[dict]:
    """``specs`` under the warm-up, selection, default-ridge and drift settings
    a released file pins, the noise gate's among them (`_gate_released`)."""
    specs = _gate_released(specs)
    out = []
    for s in specs:
        extra: dict[str, object] = {}
        model = s.get("model", {})
        if model.get("type") in INFLATION_FORM_KINDS and s.get("error_inflation_form") is None:
            extra["error_inflation_form"] = "in_sample"
        if (s.get("emit_selected") or s.get("emit_averaged")) and s.get(
            "selection_half_life"
        ) is None:
            extra["selection_half_life"] = "own"
        if (
            model.get("type") in {"ewridge", "huber", "quantile"}
            and model.get("ridge") is None
            and model.get("ridge_factor") is None
            and not model.get("standardize")
            and not model.get("evidence")
            and model.get("ridge_scale", "mean") != "sum"
        ):
            extra["model"] = {**model, "ridge": 1e-6}
        if s.get("emit_drift"):
            kind = s.get("drift_kind") or "page_hinkley"
            opts = dict(s.get("drift_options") or {})
            if kind == "page_hinkley":
                if s.get("clock") is None and s.get("drift_threshold") is None:
                    extra["drift_threshold"] = 20.0
                if "cap" not in opts:
                    opts["cap"] = float("inf")
                    extra["drift_options"] = opts
            elif kind == "cusum":
                if s.get("clock") is None and s.get("drift_threshold") is None:
                    extra["drift_threshold"] = 5.0
                if "autocorr_adjust" not in opts:
                    opts["autocorr_adjust"] = False
                    extra["drift_options"] = opts
            elif kind == "kswin":
                changed = False
                if "alpha" not in opts and "false_alarm_rate" not in opts:
                    opts["alpha"] = 0.005
                    changed = True
                if "window_rows" not in opts:
                    opts["window_rows"] = 100
                    changed = True
                if "stat_size" not in opts and "min_effect_size" not in opts:
                    opts["stat_size"] = 30
                    changed = True
                if changed:
                    extra["drift_options"] = opts
        if (
            model.get("type") == "krls"
            and model.get("kernel") != "linear"
            and model.get("gamma") is None
            and model.get("scale_precision") is None
        ):
            k = max(len(s.get("features", [])), 1)
            extra["model"] = {**model, "gamma": 1.0 / k}
        if (
            model.get("type") == "rcov"
            and model.get("kind", "kernel") == "kernel"
            and model.get("bandwidth") is None
            and model.get("iv_floor") is None
        ):
            extra["model"] = {**model, "iv_floor": 1.0}
        if model.get("type") == "bocpd":
            patched = dict(model)
            if patched.get("prior_level") is None:
                patched["prior_level"] = "fixed"
            if patched.get("mean_precision_prior") is None:
                patched["mean_precision_prior"] = 1.0
            # Every release to 2.4.0 dropped runs by `prune_below` alone
            # (PLAN 987, schema 78).
            if patched.get("max_break_date_error") is None:
                patched["max_break_date_error"] = float("inf")
            # Nor left a far value of the first rows out of the prior, and a
            # full prior without its degrees of freedom had ``d + 2`` of them.
            # The shrinkage under ``"full"`` with no covariance given has no
            # setting that turns it off.
            if patched.get("covariance_prior") is None and patched.get("obs_var") is None:
                patched.setdefault("warm_outlier_threshold", float("inf"))
            elif (
                patched.get("covariance_type") == "full"
                and patched.get("degrees_of_freedom_prior") is None
            ):
                patched["degrees_of_freedom_prior"] = len(s.get("features", [])) + 2.0
            if patched != model:
                extra["model"] = patched
        if model.get("type") == "gmm" and model.get("reg_covar") is None:
            extra["model"] = {**model, "reg_covar": 1e-6}
        out.append(s | extra if extra else s)
    return out


def _learned_clock_kept(
    mine: pl.DataFrame,
    want: pl.DataFrame,
    name: str,
    spec: dict,
    second: pl.DataFrame,
    wrong: dict[str, list[str]],
    used: dict[str, int],
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """``learned_clock`` moves only on a row with a target to learn (review
    2026-11-23, STRM-4): where the release's names the clock of a row whose
    every target is null, this build's names an earlier row's; everywhere
    else the two are equal. Checked here, and the column left out of the
    general comparison."""
    field = f"{name}.learned_clock"
    if field not in mine.columns:
        return mine, want
    clock = spec.get("clock")
    targets = [t for t in spec.get("targets", []) if isinstance(t, str)]
    if clock is None or not targets or len(targets) != len(spec.get("targets", [])):
        return mine, want
    only_predicted = set(
        second.filter(pl.all_horizontal(pl.col(t).is_null() for t in targets))[clock].to_list()
    )
    bad = []
    for i, (g, w) in enumerate(zip(mine[field].to_list(), want[field].to_list(), strict=True)):
        if g == w:
            continue
        if w in only_predicted and (g is None or g < w):
            used["learned_clock"] = used.get("learned_clock", 0) + 1
            continue
        bad.append(f"{field} at row {i}: {g!r} against the release's {w!r}")
    if bad:
        wrong[f"{name}.learned_clock"] = bad[:3]
    return mine.drop(field), want.drop(field)


def _plain(frame: pl.DataFrame) -> pl.DataFrame:
    """A frame's struct columns opened, an Enum as its values: a release's
    `withheld_reason` has fewer categories, and its rows compare by value."""
    out = frame.select(
        pl.col(c).struct.unnest().name.prefix(f"{c}.") if frame[c].dtype == pl.Struct else pl.col(c)
        for c in frame.columns
    )
    return out.with_columns(pl.col(pl.Enum, pl.Categorical).cast(pl.String))


def _gaps(u: pl.Series, v: pl.Series) -> tuple[np.ndarray, np.ndarray]:
    """Each row's gap between two float columns or float lists, relative to
    ``1 + |v|`` (0 where they agree to the bit, NaN against NaN and null
    against null included; inf where their nulls, NaNs or lengths part), and
    whether the row agrees to the bit."""
    if isinstance(v.dtype, pl.List) or isinstance(u.dtype, pl.List):
        pairs = list(zip(u.to_list(), v.to_list(), strict=True))
    else:
        pairs = [([a], [b]) for a, b in zip(u.to_list(), v.to_list(), strict=True)]
    gap = np.zeros(len(pairs))
    exact = np.ones(len(pairs), dtype=bool)
    for i, (x, y) in enumerate(pairs):
        if (x is None) != (y is None) or (x is not None and len(x) != len(y)):
            gap[i], exact[i] = np.inf, False
            continue
        if x is None:
            continue
        a = np.array(_flatten(x), dtype=float)
        b = np.array(_flatten(y), dtype=float)
        nan_a, nan_b = np.isnan(a), np.isnan(b)
        if (nan_a != nan_b).any():
            gap[i], exact[i] = np.inf, False
            continue
        ok = ~nan_b
        exact[i] = bool((a[ok] == b[ok]).all())
        if ok.any():
            gap[i] = float((np.abs(a[ok] - b[ok]) / (1 + np.abs(b[ok]))).max())
    return gap, exact


def _differences(
    got: pl.DataFrame,
    want: pl.DataFrame,
    *,
    within: float = 0.0,
    young: dict[str, float] | None = None,
    against: str = "the release's",
    counted: dict[str, int] | None = None,
    converted: np.ndarray | None = None,
    wider: tuple[tuple[str, ...], float] = ((), 0.0),
) -> list[str]:
    """Where ``got`` parts from ``want``, field by field: the first row, both
    values, how many rows and the largest gap relative to ``1 + |v|``. Every
    field ``want`` reports is compared; floats to the bit, or within
    ``within``, or within ``wider``'s bound where a field starts with one of
    its prefixes (`WIDER`); a field starting with a prefix of ``young`` to the bit but
    on rows where it is the release's sum read at a younger share than the
    prefix's filled one (`YOUNG`), which ``counted["young"]`` counts; and,
    where ``converted`` gives the rows held, a field starting with a prefix
    of `CONVERTED` held on those rows alone, the rows it parts on elsewhere
    counted in ``counted["converted"]``."""
    got, want = _plain(got), _plain(want)
    if got.height != want.height:
        return [f"{got.height} rows against {against} {want.height}"]
    lost = sorted(set(want.columns) - set(got.columns))
    if lost:
        return [f"{against} fields {lost} are gone"]
    out = []
    for c in want.columns:
        u, v = got[c], want[c]
        floats = any(
            d.is_float() or (isinstance(d, pl.List) and d.inner.is_float())
            for d in (u.dtype, v.dtype)
        )
        if floats:
            gap, exact = _gaps(u, v)
            field = c.split(".", 1)[-1]
            prefix = next((p for p in young or {} if field.startswith(p)), None)
            if prefix is not None:
                explained, bad = _young_rows(u, v, (young or {})[prefix])
                # The spec's own tolerance holds here too (`lasso`'s 1e-9
                # moves the sums the share divides).
                bad &= ~(gap <= within)
                if counted is not None:
                    counted["young"] = counted.get("young", 0) + int(explained.sum())
            else:
                tol = max(within, ROUNDED[1]) if field.startswith(ROUNDED[0]) else within
                if field.startswith(UPPER_READ[0]):
                    tol = max(tol, UPPER_READ[1])
                if field.startswith(wider[0]):
                    tol = max(tol, wider[1])
                bad = ~exact & ~(gap <= tol)
                if converted is not None and field.startswith(CONVERTED):
                    if counted is not None:
                        counted["converted"] = counted.get("converted", 0) + int(
                            (bad & ~converted).sum()
                        )
                    bad &= converted
        else:
            gap, bad = None, ~(u.eq_missing(v).to_numpy())
        if bad.any():
            row = int(np.flatnonzero(bad)[0])
            size = f"{int(bad.sum())} rows"
            if gap is not None:
                size += f", the largest gap {float(gap[bad].max()):.1e} of 1 + |v|"
            out.append(f"{c} at row {row}: {u[row]!r} against {against} {v[row]!r} ({size})")
    return out


@pytest.fixture(scope="module", params=RESUMED)
def resumed(request, tmp_path_factory):
    """A release's moved specs: its files, and what the release reports on
    the second half of the stream from each, run under its own wheel."""
    version = request.param
    manifest, states = _saved(version, tmp_path_factory)
    names = sorted(_moved(version) & set(manifest["saved"]))
    out = tmp_path_factory.mktemp(f"resumed-{version}")
    subprocess.run(
        [
            str(compare.released_python(version)),
            "-I",
            str(REPO / "scripts" / "release_probe.py"),
            "--resume",
            str(states),
            str(out),
            *names,
        ],
        check=True,
    )
    return version, names, states, out


def _after_reset(rows: pl.DataFrame, second: pl.DataFrame, name: str, flag: str) -> np.ndarray:
    """Each row after its group's first reset in ``rows``."""
    fired = rows[name].struct.field(flag).fill_null(False).to_numpy().astype(bool)
    groups = second["g"].to_numpy()
    after = np.zeros(len(fired), dtype=bool)
    for g in np.unique(groups):
        at = np.flatnonzero((groups == g) & fired)
        if at.size:
            after |= (groups == g) & (np.arange(len(fired)) > at[0])
    return after


def _fresh(spec: list[dict], second: pl.DataFrame, after: np.ndarray, name: str) -> pl.DataFrame:
    """A fresh bank's rows on each group's rows after its first reset, in
    the stream's order."""
    rows = second.with_row_index("_at").filter(pl.Series(after))
    parts = [
        rp.ModelBank(spec).fit_predict(rows.filter(pl.col("g") == g)).select("_at", name)
        for g in rows["g"].unique(maintain_order=True)
    ]
    return pl.concat(parts).sort("_at").drop("_at")


def test_a_moved_spec_goes_on_as_its_release_did(resumed):
    """A spec a CHANGELOG entry moved since a release: this build loads the
    release's file and goes on as the release itself goes on from it, every
    field of every row and of the tables `probe.tables` reads, to the bit,
    run under the release's own wheel (`WITHIN`, `ROUNDED`, `UPPER_READ`,
    `YOUNG` and `RESETS` name the declared exceptions). `withheld_reason`
    compares by value, since this build's Enum has categories the release's
    has not."""
    version, names, states, out = resumed
    assert names, f"{version}: no spec of its moved since"
    built = _built(version)
    work = {name: reads for name, _, _, reads in probe.WORKLOAD}
    second = probe.stream().slice(probe.HALF)
    wrong: dict[str, list[str]] = {}
    used: dict[str, int] = {
        "young": 0,
        "reset": 0,
        "conformal": 0,
        "converted": 0,
        "prior": 0,
        "restart": 0,
        "new_statistics": 0,
        "row_weight": 0,
        "kish": 0,
        "cut_at_read": 0,
        "trend_on_the_clock": 0,
        "predictive": 0,
        "label_window": 0,
        "identified": 0,
        "pit": 0,
        "restarted_readers": 0,
        "penalized": 0,
        "ftrl_aged": 0,
        "kalman_discount": 0,
        "kish_floor": 0,
        "own_size": 0,
        "replayed": 0,
    }
    for name in names:
        specs = [built[r] for r in work[name]] + [built[name]]
        bank = rp.ModelBank.load(states / f"{name}.state", specs=specs)
        if name in LABEL_WINDOW and _version(version) <= _version("2.1.0"):
            # The transition is in the state as loaded, and said.
            assert bank.summary(name)["label_window_inherited"].any(), (name, version)
            assert "inherited_label_window" in bank.explain(), (name, version)
        got = {"rows": bank.fit_predict(second).select(name), **probe.tables(bank, name)}
        if name in LABEL_WINDOW and _version(version) <= _version("2.1.0"):
            # Ended by the stream's end, and saved so.
            assert not bank.summary(name)["label_window_inherited"].any(), (name, version)
            again = rp.ModelBank.load_bytes(bank.save_bytes())
            assert "inherited_label_window" not in again.explain(), (name, version)
        # The young sums moved after 1.3.0 (below): a later release's file
        # reads them as this build does, and a diagnosed spec of it moved by
        # another entry is held by that entry's bound alone.
        young = (
            (YOUNG if name in ABSORBS else YOUNG_SQ)
            if name.startswith("full_") and _version(version) <= _version("1.3.0")
            else None
        )
        rule = dict(within=_within(name, version), young=young)
        if (name, version) in WIDER:
            rule["wider"] = WIDER[(name, version)]
        if name in ZERO_WEIGHT_MOVED and _version(version) <= _version("2.0.0"):
            rule["within"] = max(rule["within"], ZERO_WEIGHT_WITHIN)
        if name in CUT_AT_READ and _version(version) <= _version("2.0.0"):
            rule["within"] = max(rule["within"], CUT_AT_READ[name])
            used["cut_at_read"] += 1
        if name in TREND_ON_THE_CLOCK and _version(version) <= _version("2.2.0"):
            rule["within"] = max(rule["within"], TREND_ON_THE_CLOCK[name])
            used["trend_on_the_clock"] += 1
        if (
            _version(version) <= _version("1.4.0")
            and (name, "1.4.0") in DECLARED
            and DECLARED[(name, "1.4.0")].endswith("residual spread")
        ):
            # Each group's first row of the second half, where the saved
            # radius is shown.
            groups = second["g"].to_numpy()
            first = np.zeros(len(groups), dtype=bool)
            first[np.unique(groups, return_index=True)[1]] = True
            rule["converted"] = first
            used["conformal"] += 1
        prior = _version(version) <= _version(UNDER_THE_PRIOR.get(name, "0.0.0"))
        restart = _version(version) <= _version(RESTARTED_LEVEL.get(name, "0.0.0"))
        kish = _version(version) <= _version(KISH_FROM_LOAD.get(name, "0.0.0"))
        ftrl_aged = _version(version) <= _version(FTRL_AGED.get(name, "0.0.0"))
        kalman_discount = _version(version) <= _version(KALMAN_DISCOUNT.get(name, "0.0.0"))
        own_size = _version(version) <= _version(OWN_SIZE.get(name, "0.0.0")) or (
            name in SIZED_BETWEEN
            and _version(SIZED_BETWEEN[name][0])
            <= _version(version)
            <= _version(SIZED_BETWEEN[name][1])
        )
        replayed = name in REPLAYED and (
            _version(REPLAYED[name][0]) <= _version(version) <= _version(REPLAYED[name][1])
        )
        own_rows: dict[str, pl.DataFrame] | None = None
        for table in sorted(p.name.split(".")[-2] for p in out.glob(f"{name}.*.parquet")):
            want = pl.read_parquet(out / f"{name}.{table}.parquet")
            if table not in got:
                wrong[f"{name}.{table}"] = ["not reported by this build"]
                continue
            mine = got[table]
            if table == "rows" and _version(version) <= _version(KISH_FLOOR.get(name, "0.0.0")):
                mine, want, wrong[f"{name}.rows' floor"], n = _kish_floor_masked(
                    mine, want, name, OWN_SIZE_GATES if own_size else frozenset()
                )
                used["kish_floor"] += n
            if prior:
                used["prior"] += 1
                wrong[f"{name}.{table}"] = _under_the_prior(mine, want)
                continue
            if own_size:
                used["own_size"] += 1
                if (
                    table == "rows"
                    and name in PIT_SEEDED
                    and _version(version) <= _version("2.1.0")
                    and not _read_at_the_row(name, version)
                ):
                    used["pit"] += 1
                    mine, want, wrong[f"{name}.rows' breaks"] = _pit_seeded(
                        mine, want, OWN_SIZE_GATES
                    )
                wrong[f"{name}.{table}"] = _own_size(mine, want, name, table == "rows")
                if table == "rows" and name in QUANTILE_CONQUER:
                    wrong[f"{name}.rows' pred"] = _quantile_pred(mine, want, version)
                continue
            if replayed:
                used["replayed"] += 1
                wrong[f"{name}.{table}"] = _own_size(mine, want, name, table == "rows")
                continue
            if ftrl_aged:
                used["ftrl_aged"] += 1
                if table == "rows" and name in PIT_SEEDED and not _read_at_the_row(name, version):
                    used["pit"] += 1
                    mine, want, wrong[f"{name}.rows' breaks"] = _pit_seeded(mine, want)
                wrong[f"{name}.{table}"] = _under_the_prior(mine, want)
                continue
            if kalman_discount:
                used["kalman_discount"] += 1
                if table == "rows" and name in PIT_SEEDED:
                    if not _read_at_the_row(name, version):
                        used["pit"] += 1
                    mine, want, wrong[f"{name}.rows' breaks"] = _pit_seeded(mine, want)
                wrong[f"{name}.{table}"] = _under_the_prior(mine, want)
                continue
            if restart:
                used["restart"] += 1
                wrong[f"{name}.{table}"] = _restarted_level(mine, want, name, table)
                continue
            if kish:
                used["kish"] += 1
                wrong[f"{name}.{table}"] = _kish_from_load(mine, want, table == "rows")
                continue
            if name in LABEL_WINDOW and _version(version) <= _version("2.1.0"):
                # Under the row-time window (`LABEL_WINDOW`): as this build
                # goes on from both halves, the window's first rows aside,
                # under the in-sample warm-up a released file keeps.
                if own_rows is None:
                    used["label_window"] += 1
                    own = rp.ModelBank(_in_sample(specs))
                    own.fit_predict(probe.stream().head(probe.HALF))
                    own_rows = {
                        "rows": own.fit_predict(second).select(name),
                        **probe.tables(own, name),
                    }
                wrong[f"{name}.{table}"] = (
                    _label_window(mine, own_rows["rows"], name, version)
                    if table == "rows"
                    else _differences(
                        mine, own_rows[table], against="this build's own", within=GOLDEN
                    )
                )
                continue
            if name in CUT_AT_READ and _version(version) == _version("2.1.0"):
                # Under the new cut (`CUT_AT_READ`): as this build goes on
                # from both halves, the served fit's first rows aside.
                if own_rows is None:
                    used["cut_at_read"] += 1
                    own = rp.ModelBank(_in_sample(specs))
                    own.fit_predict(probe.stream().head(probe.HALF))
                    own_rows = {
                        "rows": own.fit_predict(second).select(name),
                        **probe.tables(own, name),
                    }
                wrong[f"{name}.{table}"] = (
                    _cut_at_read(mine, own_rows["rows"], name)
                    if table == "rows"
                    else _differences(mine, own_rows[table], against="this build's own")
                )
                continue
            if table == "rows" and any(
                n == name and _version(version) <= _version(since) for n, since in NEW_STATISTICS
            ):
                # Under the new statistic (`NEW_STATISTICS`): as this build
                # goes on from both halves, `since_flag` aside.
                used["new_statistics"] += 1
                own = rp.ModelBank(_in_sample(specs))
                own.fit_predict(probe.stream().head(probe.HALF))
                ours = _plain(own.fit_predict(second).select(name))
                wrong[f"{name}.rows"] = _differences(
                    _plain(mine).drop(f"{name}.since_flag"),
                    ours.drop(f"{name}.since_flag"),
                    against="this build's own",
                )
                continue
            if (
                table == "rows"
                and name in PREDICTIVE
                and _version(version) <= _version(PREDICTIVE_SINCE)
            ):
                # Under the predictive densities (`PREDICTIVE`).
                used["predictive"] += 1
                own = rp.ModelBank(_in_sample(specs))
                own.fit_predict(probe.stream().head(probe.HALF))
                ours = _plain(own.fit_predict(second).select(name))
                mine, want = _plain(mine), _plain(want)
                served = [f"{name}.class"] + [c for c in want.columns if ".p_" in c]
                assert len(served) > 2, (name, want.columns)
                wrong[f"{name}.rows' probabilities"] = _differences(
                    mine.select(served),
                    ours.select(served),
                    against="this build's own",
                    within=PREDICTIVE[name],
                ) + _class_from_probabilities(mine.drop_nulls(served), name)
                mine, want = mine.drop(served), want.drop(served)
            left = np.ones(second.height, dtype=bool)
            if table == "rows" and name in RESETS:
                after = _after_reset(mine, second, name, RESETS[name])
                assert after.any(), f"{name}: no reset fired in the second half"
                used["reset"] += 1
                fresh = _fresh(_in_sample(specs), second, after, name)
                wrong[f"{name}.rows after its resets"] = _differences(
                    mine.filter(pl.Series(after)), fresh, against="a fresh bank's"
                )
                mine, want = mine.filter(pl.Series(~after)), want.filter(pl.Series(~after))
                left = ~after
            if table == "rows" and name in ZERO_WEIGHT_MOVED:
                counts = (second["w"].is_null() | (second["w"] != 0.0)).to_numpy()
                if "converted" in rule:
                    rule["converted"] = rule["converted"][counts]
                counts = counts[left]
                mine, want = mine.filter(pl.Series(counts)), want.filter(pl.Series(counts))
                # Which row of a chunk carries `coef` follows the rows that
                # count; the coefficients themselves are the `coef` table's.
                mine = _plain(mine).drop(f"{name}.coef", strict=False)
                want = _plain(want).drop(f"{name}.coef", strict=False)
            if table == "rows":
                mine, want = _learned_clock_kept(
                    _plain(mine), _plain(want), name, built[name], second, wrong, used
                )
            if table == "rows" and _read_at_the_row(name, version):
                # Read at the row's own weight (`READ_AT_THE_ROW`).
                used["row_weight"] += 1
                own = rp.ModelBank(_in_sample(specs))
                own.fit_predict(probe.stream().head(probe.HALF))
                ours = _plain(own.fit_predict(second).select(name))
                mine = _plain(mine)
                infl = [c for c in mine.columns if c.startswith(f"{name}.error_inflation_")]
                folded = [
                    c for c in mine.columns if c.split(".", 1)[-1].startswith(INFLATION_FOLDED)
                ]
                assert infl and folded, (name, mine.columns)
                wrong[f"{name}.rows' error_inflation"] = _differences(
                    mine.select(infl), ours.select(infl), against="this build's own"
                )
                mine = mine.drop(infl + folded)
                want = _plain(want).drop(infl + folded)
            if (
                table == "rows"
                and name in CUT_AT_READ
                and f"{name}.class" in _plain(mine).columns
                and _version(version) <= _version("2.0.0")
            ):
                wrong[f"{name}.rows' class"] = _class_from_probabilities(mine, name)
                mine = _plain(mine).drop(f"{name}.class")
                want = _plain(want).drop(f"{name}.class")
            if table == "rows" and name in _restarts(version):
                # Rule 5's sixty-fifth exception: the moved readers restarted on the
                # clock at the load (`CALIBRATION_KEPT`).
                used["restarted_readers"] += 1
                mine, want = _plain(mine), _plain(want)
                gone = [
                    c for c in want.columns if c.split(".", 1)[-1].startswith(RESTARTED_READERS)
                ]
                assert gone, (name, want.columns)
                mine = mine.drop(
                    [c for c in mine.columns if c.split(".", 1)[-1].startswith(RESTARTED_READERS)]
                )
                want = want.drop(gone)
            if (
                table == "rows"
                and name in PIT_SEEDED
                and _version(version) <= _version("2.1.0")
                and not _read_at_the_row(name, version)
            ):
                # Rule 5's sixty-second exception (`PIT_SEEDED`); a file read
                # at the row's weight holds these fields to nothing already.
                used["pit"] += 1
                mine, want, wrong[f"{name}.rows' breaks"] = _pit_seeded(mine, want)
            if table == "rows" and name in IDENTIFIED and _version(version) <= _version("2.1.0"):
                used["identified"] += 1
                own = rp.ModelBank(_in_sample(specs))
                own.fit_predict(probe.stream().head(probe.HALF))
                want, wrong[f"{name}.rows' identification"] = _identified(
                    mine, want, own.fit_predict(second).select(name), name
                )
                mine = _plain(mine)
            if table == "rows" and name in BREAD_PENALIZED:
                used["penalized"] += 1
                mine, want, wrong[f"{name}.rows' robust errors"] = _penalized_bread(mine, want)
            held = rule if table == "rows" else {k: v for k, v in rule.items() if k != "converted"}
            wrong[f"{name}.{table}"] = _differences(mine, want, counted=used, **held)
        # The rows were compared: the release wrote them, all of them.
        assert pl.read_parquet(out / f"{name}.rows.parquet").height == second.height, name
    # The exceptions were used: the comparisons they excuse ran, and moved.
    # The young sums moved after 1.3.0 (task 278, D-B5), so a later
    # release's files read them as this build does and use no exception.
    # From rule 5's sixty-second exception the young fields are among those
    # `PIT_SEEDED` excuses, so no file uses the young one.
    young_moved = _version(version) <= _version("1.3.0") and any(
        n.startswith("full_") and n not in PIT_SEEDED for n in names
    )
    assert used["reset"] == len(set(RESETS) & set(names)), used
    restated = {n for n, since in NEW_STATISTICS if _version(version) <= _version(since)}
    assert used["new_statistics"] == len(restated & set(names)), used
    # A file of 1.4.0 or older holds a radius, and its interval moved; one of
    # 1.5.0 holds the multiplier, so the conformal entry covers none of its
    # specs.
    radius = sum(
        DECLARED.get((n, "1.4.0"), "").endswith("residual spread")
        and _version(version) <= _version("1.4.0")
        for n in names
    )
    assert used["conformal"] == radius and (used["converted"] > 0) == (radius > 0), used
    assert bool(used["young"]) == young_moved, used
    under = [n for n in names if _version(version) <= _version(UNDER_THE_PRIOR.get(n, "0.0.0"))]
    assert bool(used["prior"]) == bool(under), used
    kished = [n for n in names if _version(version) <= _version(KISH_FROM_LOAD.get(n, "0.0.0"))]
    assert bool(used["kish"]) == bool(kished), used
    sized = [
        n
        for n in names
        if _version(version) <= _version(OWN_SIZE.get(n, "0.0.0"))
        or (
            n in SIZED_BETWEEN
            and _version(SIZED_BETWEEN[n][0]) <= _version(version) <= _version(SIZED_BETWEEN[n][1])
        )
    ]
    assert bool(used["own_size"]) == bool(sized), used
    replays = [
        n
        for n in names
        if n in REPLAYED
        and _version(REPLAYED[n][0]) <= _version(version) <= _version(REPLAYED[n][1])
    ]
    assert bool(used["replayed"]) == bool(replays), used
    # `learned_clock`'s exception excused a row: the temporal spec's held
    # rows include ones with no target, released under its `embargo`.
    if "ridge_datetime" in names:
        assert used.get("learned_clock", 0) > 0, used
    restarted = [n for n in names if _version(version) <= _version(RESTARTED_LEVEL.get(n, "0.0.0"))]
    assert bool(used["restart"]) == bool(restarted), used
    cut = [n for n in names if n in CUT_AT_READ and _version(version) <= _version("2.1.0")]
    assert used["cut_at_read"] == len(cut), used
    trended = [
        n for n in names if n in TREND_ON_THE_CLOCK and _version(version) <= _version("2.2.0")
    ]
    assert used["trend_on_the_clock"] == len(trended), used
    predicted = [
        n for n in names if n in PREDICTIVE and _version(version) <= _version(PREDICTIVE_SINCE)
    ]
    assert used["predictive"] == len(predicted), used
    keyed = [n for n in names if n in LABEL_WINDOW and _version(version) <= _version("2.1.0")]
    assert used["label_window"] == len(keyed), used
    # A 2.1.0 file of an `IDENTIFIED` spec is held to this build's own
    # (`CUT_AT_READ`); an older one to its release's, the rows the rule
    # withholds aside.
    judged = [n for n in names if n in IDENTIFIED and _version(version) <= _version("2.0.0")]
    assert used["identified"] == len(judged), used
    pit = [
        n
        for n in names
        if n in PIT_SEEDED
        and _version(version) <= _version("2.1.0")
        and not _read_at_the_row(n, version)
    ]
    assert used["pit"] == len(pit), used
    # An `ftrl` file read at the weights' own size since 788 is held by
    # `_own_size`, which the ageing's rule comes before no longer.
    ftrl_specs = [
        n
        for n in names
        if _version(version) <= _version(FTRL_AGED.get(n, "0.0.0"))
        and not _version(version) <= _version(OWN_SIZE.get(n, "0.0.0"))
    ]
    assert bool(used["ftrl_aged"]) == bool(ftrl_specs), used
    kalman_specs = [
        n for n in names if _version(version) <= _version(KALMAN_DISCOUNT.get(n, "0.0.0"))
    ]
    assert bool(used["kalman_discount"]) == bool(kalman_specs), used
    kept = [n for n in names if n in _restarts(version)]
    assert used["restarted_readers"] == len(kept), used
    reread = [
        n
        for n in names
        if _read_at_the_row(n, version)
        and not (_version(version) <= _version(KALMAN_DISCOUNT.get(n, "0.0.0")))
    ]
    assert used["row_weight"] == len(reread), used
    wrong = {k: v for k, v in wrong.items() if v}
    assert not wrong, "\n".join(f"{k}: {line}" for k, v in sorted(wrong.items()) for line in v)


def _kish_floor_masked(
    got: pl.DataFrame, want: pl.DataFrame, name: str, gates: frozenset[str]
) -> tuple[pl.DataFrame, pl.DataFrame, list[str], int]:
    """`got` with the release's row in place of its own on each row where
    the default floor parts from the release's (`KISH_FLOOR`): one withholds
    below `min_weight` and the other serves the fit, the weight the same to
    the bit. Any other parting on such a row is named; how many rows were
    put in place is returned. A row where the two part only between serving
    and one of `gates` is left to the caller's own check (`OWN_SIZE_GATES`,
    which `_own_size` holds)."""
    got, want = _plain(got), _plain(want)
    reason, weight = f"{name}.withheld_reason", f"{name}.weight_sum"
    if got.height != want.height or reason not in got.columns or reason not in want.columns:
        return got, want, [], 0
    a, b = got[reason].to_list(), want[reason].to_list()
    gated = gates | {None}
    rows = [
        i
        for i, (x, y) in enumerate(zip(a, b, strict=True))
        if x != y and not (x in gated and y in gated)
    ]
    if not rows:
        return got, want, [], 0
    # A floor's reasons: `deco` holds each value's level to the same floor
    # and names a level short of it `below_warm_rows`.
    floors = ({None, "below_min_weight"}, {None, LEVEL_FLOOR.get(name, "below_min_weight")})
    out = [
        f"{reason} at row {i}: {a[i]!r} against the release's {b[i]!r}"
        for i in rows
        if {a[i], b[i]} not in floors
    ]
    if weight in got.columns and weight in want.columns:
        u, v = got[weight].to_numpy(), want[weight].to_numpy()
        out += [
            f"{weight} at row {i}: {u[i]!r} against the release's {v[i]!r}"
            for i in rows
            if u[i].tobytes() != v[i].tobytes()
        ]
    # Each side serves its fit where its reason is None and withholds it
    # where the floor does: a row the floor passes and the model then nulls
    # with no reason is a parting of its own (`lasso`'s targets once were).
    for side, frame, reasons in (("this build's", got, a), ("the release's", want, b)):
        for c in (c for c in frame.columns if c.startswith(f"{name}.pred")):
            nulls = frame[c].is_null().to_list()
            out += [
                f"{c} at row {i}: {side} row is {'null' if nulls[i] else 'served'} "
                f"with reason {reasons[i]!r}"
                for i in rows
                if nulls[i] != (reasons[i] == "below_min_weight")
            ]
    mask = pl.Series(np.isin(np.arange(got.height), rows))
    shared = [c for c in got.columns if c in want.columns and got[c].dtype == want[c].dtype]
    got = got.with_columns(
        pl.when(mask).then(want[c]).otherwise(pl.col(c)).alias(c) for c in shared
    )
    return got, want, out, len(rows)


def _kish_from_load(got: pl.DataFrame, want: pl.DataFrame, rows: bool) -> list[str]:
    """Where a tree that reads its weights by Kish from the load
    (`KISH_FROM_LOAD`) parts from the release's continuation in what that
    reading leaves alone: `weight_sum` and the clocks to the bit,
    `withheld_reason` by value, every float a number, null or NaN where the
    release's is, and `class` a class where the release's is. Its rows must also
    part somewhere, or the entry has nothing left to excuse."""
    got, want = _plain(got), _plain(want)
    if got.height != want.height:
        return [f"{got.height} rows against the release's {want.height}"]
    out = []
    moved = False
    for c in want.columns:
        if c not in got.columns:
            out.append(f"the release's field {c} is gone")
            continue
        u, v = got[c], want[c]
        field = c.split(".", 1)[-1]
        if (
            u.dtype.is_float()
            and v.dtype.is_float()
            and field != "weight_sum"
            and not (field.endswith("_clock"))
        ):
            a, b = u.to_numpy(), v.to_numpy()
            bad = np.isnan(a) != np.isnan(b)
            moved |= not np.array_equal(a, b, equal_nan=True)
        elif field == "class":
            bad = (u.is_null() != v.is_null()).to_numpy()
            moved |= not u.equals(v, check_names=False, null_equal=True)
        else:
            bad = ~(u.eq_missing(v).to_numpy())
        if bad.any():
            row = int(np.flatnonzero(bad)[0])
            out.append(f"{c} at row {row}: {u[row]!r} against the release's {v[row]!r}")
    if rows and not moved:
        out.append("goes on as the release did: take it off KISH_FROM_LOAD")
    return out


def _own_size(got: pl.DataFrame, want: pl.DataFrame, name: str, rows: bool) -> list[str]:
    """Where a `glm` file that reads its rows at the weights' own size from
    the load (`OWN_SIZE`) parts from the release's continuation in what that
    reading leaves alone: `weight_sum` and the clocks to the bit; on the rows,
    `withheld_reason` the release's but between serving and a gate that
    reads the fit's error (`OWN_SIZE_GATES`); on every row whose reason is
    the release's, every float a number, null or NaN where the release's is.
    Its rows must also part somewhere, or the entry has nothing left to
    excuse."""
    got, want = _plain(got), _plain(want)
    if got.height != want.height:
        return [f"{got.height} rows against the release's {want.height}"]
    out = []
    same = np.ones(got.height, dtype=bool)
    why = f"{name}.withheld_reason"
    if why in want.columns and why in got.columns:
        u, v = got[why].cast(pl.String), want[why].cast(pl.String)
        same = u.eq_missing(v).to_numpy()
        gated = np.array(
            [a is None or a in OWN_SIZE_GATES for a in u.to_list()], dtype=bool
        ) & np.array([b is None or b in OWN_SIZE_GATES for b in v.to_list()], dtype=bool)
        bad = ~same & ~gated
        if bad.any():
            row = int(np.flatnonzero(bad)[0])
            out.append(f"{why} at row {row}: {u[row]!r} against the release's {v[row]!r}")
    moved = False
    for c in want.columns:
        if c not in got.columns:
            out.append(f"the release's field {c} is gone")
            continue
        if c == why:
            continue
        u, v = got[c], want[c]
        field = c.split(".", 1)[-1]
        if field == "weight_sum" or field.endswith("_clock"):
            bad = ~(u.eq_missing(v).to_numpy())
        elif u.dtype.is_float() and v.dtype.is_float():
            a, b = u.to_numpy(), v.to_numpy()
            bad = (np.isnan(a) != np.isnan(b)) & same
            moved |= not np.array_equal(a, b, equal_nan=True)
        elif isinstance(u.dtype, pl.List) or isinstance(v.dtype, pl.List):
            bad = (u.is_null() != v.is_null()).to_numpy() & same
            moved |= not u.equals(v, check_names=False, null_equal=True)
        elif field.startswith("drift_") and u.dtype == pl.Boolean and v.dtype == pl.Boolean:
            # A residual-fed drift alarm moves with the moved predictions;
            # keep its nullity aligned with the release on same-reason rows.
            bad = (u.is_null() != v.is_null()).to_numpy() & same
            moved |= not u.equals(v, check_names=False, null_equal=True)
        elif name in BANDIT_SIZED and field == "arm":
            # The arm is the best of the moved scores.
            bad = (u.is_null() != v.is_null()).to_numpy() & same
        else:
            bad = ~(u.eq_missing(v).to_numpy()) & same
        if bad.any():
            row = int(np.flatnonzero(bad)[0])
            out.append(f"{c} at row {row}: {u[row]!r} against the release's {v[row]!r}")
    if rows and not moved:
        out.append("goes on as the release did: take it off OWN_SIZE or REPLAYED")
    return out


def _quantile_pred(got: pl.DataFrame, want: pl.DataFrame, version: str) -> list[str]:
    """Where a `quantile` file's predictions are further from the release's
    than `QUANTILE_PRED`."""
    got, want = _plain(got), _plain(want)
    out = []
    for c in (c for c in want.columns if c.split(".", 1)[-1].startswith("pred_")):
        a, b = got[c].to_numpy().astype(float), want[c].to_numpy().astype(float)
        off = np.nan_to_num(np.abs(a - b) / (1.0 + np.abs(b)))
        if off.max() > QUANTILE_PRED[version]:
            out.append(f"{c} at row {off.argmax()}: {off.max():.3g} of 1 + |v| from the release's")
    return out


def _under_the_prior(got: pl.DataFrame, want: pl.DataFrame) -> list[str]:
    """Where a file that goes on under a rule the release never ran
    (`UNDER_THE_PRIOR`) parts from the release's continuation in what that
    rule leaves alone: `weight_sum` to the bit, `withheld_reason` by value,
    and every float a number, null or NaN where the release's is."""
    got, want = _plain(got), _plain(want)
    if got.height != want.height:
        return [f"{got.height} rows against the release's {want.height}"]
    out = []
    for c in want.columns:
        if c not in got.columns:
            out.append(f"the release's field {c} is gone")
            continue
        u, v = got[c], want[c]
        field = c.split(".", 1)[-1]
        if field == "weight_sum":
            gap, exact = _gaps(u, v)
            bad = ~exact
        elif u.dtype.is_float() and v.dtype.is_float():
            a, b = u.to_numpy(), v.to_numpy()
            bad = np.isnan(a) != np.isnan(b)
        elif isinstance(u.dtype, pl.List) or isinstance(v.dtype, pl.List):
            bad = (u.is_null() != v.is_null()).to_numpy()
        elif u.dtype.is_integer() and v.dtype.is_integer():
            # `state`, the argmax of the posteriors the prior moves: a
            # number where the release's is, as the floats are.
            bad = (u.is_null() != v.is_null()).to_numpy()
        else:
            bad = ~(u.eq_missing(v).to_numpy())
        if bad.any():
            row = int(np.flatnonzero(bad)[0])
            out.append(f"{c} at row {row}: {u[row]!r} against the release's {v[row]!r}")
    return out


def _restarted_level(got: pl.DataFrame, want: pl.DataFrame, name: str, table: str) -> list[str]:
    """Where a file whose level restarts on load (`RESTARTED_LEVEL`) parts
    from the release's continuation in what the restart leaves alone: `u`,
    `weight_sum` and `settled_frac` to the bit; `rho` and `loglik` null on a
    run of first rows and numbers after it, which ends inside the frame;
    `withheld_reason` `below_warm_rows` on that run and the release's value
    after; and in any other table, a number wherever the release has one."""
    got, want = _plain(got), _plain(want)
    if got.height != want.height:
        return [f"{got.height} rows against the release's {want.height}"]
    out = []
    if table != "rows":
        for c in want.columns:
            u, v = got[c], want[c]
            floats = u.dtype.is_float() or isinstance(u.dtype, pl.List)
            if floats and not (u.is_null() == v.is_null()).all():
                out.append(f"{c}: a null where the release has a number, or the reverse")
        return out
    rho = got[f"{name}.rho"].to_numpy().astype(float)
    learned = np.isfinite(rho)
    if not learned.any():
        return [f"{name}.rho: the level never relearned"]
    first = int(np.flatnonzero(learned)[0])
    if not learned[first:].all():
        out.append(f"{name}.rho: null after the level relearned at row {first}")
    for field in ("u", "weight_sum", "settled_frac"):
        c = f"{name}.{field}"
        _, exact = _gaps(got[c], want[c])
        if not exact.all():
            row = int(np.flatnonzero(~exact)[0])
            out.append(f"{c} at row {row}: {got[c][row]!r} against the release's {want[c][row]!r}")
    loglik = got[f"{name}.loglik"].to_numpy().astype(float)
    if np.isfinite(loglik[:first]).any():
        out.append(f"{name}.loglik: a number before the level relearned")
    reason = got[f"{name}.withheld_reason"]
    if not (reason[:first] == "below_warm_rows").all():
        out.append(f"{name}.withheld_reason: not below_warm_rows before the level relearned")
    if not reason[first:].eq_missing(want[f"{name}.withheld_reason"][first:]).all():
        out.append(f"{name}.withheld_reason: the release's differs after the level relearned")
    return out


def test_a_young_field_parts_only_as_the_same_sum_at_a_younger_share():
    """`_young_rows` excuses a row only where this build's value is the
    release's sum over the square root of a share above the filled one and
    at most 1: the filled share itself, a value further from 0 than the
    release's, a flipped sign and a null against a number are each refused."""
    rel = pl.Series([1.0, -2.0, 3.0, 4.0, 5.0, None, 6.0, 7.0])
    got = pl.Series(
        [
            1.0,  # the filled share: equal
            -2.0 * np.sqrt(0.5 / 0.8),  # a share of 0.8
            3.0 * np.sqrt(0.5),  # the plain sum, share 1
            4.0 * np.sqrt(0.5 / 1.2),  # a share above 1
            5.5,  # further from 0: a share below the filled one
            1.0,  # a number where the release has none
            -6.0,  # the sign flipped
            None,  # none where the release has one
        ]
    )
    explained, bad = _young_rows(got, rel, 0.5)
    assert explained.tolist() == [False, True, True, False, False, False, False, False]
    assert bad.tolist() == [False, False, False, True, True, True, True, True]


def test_a_released_file_without_the_clock_horizon_goes_on_with_none(loaded):
    """A release's file of a `HORIZON_PINNED` spec loads under the caller's
    spec, which leaves the horizon to the embargo; says once that it goes on
    with `horizon_span=0`; holds the pin in what it saves, which loads back
    under the same spec to the same bytes; and goes on as a bank built with
    `horizon_span=0` from both halves (the release's own continuation, where
    a CHANGELOG entry moved the spec since, is
    `test_a_moved_spec_goes_on_as_its_release_did`'s). This build's own file,
    and a file of `HORIZON_ON_CLOCK` or later, holds the horizon on the clock
    and says nothing."""
    version, manifest, states = loaded
    names = sorted(_pinned(version) & set(manifest["saved"]))
    if version == THIS_BUILD or _version(version) >= _version("2.1.0"):
        assert names == sorted(HORIZON_PINNED), (version, names)
    else:
        assert names == ["ridge_delay_calibrated", "ridge_delay_checks"], (version, names)
    df = probe.stream()
    first, second = df.head(probe.HALF), df.slice(probe.HALF)
    built = _built(version)
    moved = _moved(version)
    for name in names:
        bank = rp.ModelBank.load(states / f"{name}.state", specs=[built[name]])
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            got = bank.fit_predict(second).select(name)
        pinned = [str(w.message) for w in said if PINNED_NOTICE in str(w.message)]
        saved = bank.save_bytes()
        again = rp.ModelBank.load_bytes(saved, specs=[built[name]])
        assert again.save_bytes() == saved, (version, name)
        if _horizon_on_clock(version):
            assert not pinned, (version, name, pinned)
            continue
        assert len(pinned) == 1 and f'spec "{name}"' in pinned[0], (version, name, pinned)
        pin = {**built[name], "horizon_span": 0.0}
        own = rp.ModelBank(_in_sample([pin]))
        own.fit_predict(first)
        want = own.fit_predict(second).select(name)
        if name in moved:
            assert got.height == want.height, (version, name)
            continue
        assert _worst_gap(got, want) == 0.0, (version, name)


def test_a_released_calibration_on_the_clock_keeps_its_horizon(loaded):
    """A release's file of a `CALIBRATION_KEPT` spec loads under its spec,
    says once that the moved readers restarted on the clock, holds their
    forms on the clock in what it saves, which loads back to the same bytes,
    and reads them again after the load (`break_wald_*` a number on some row
    of the second half). Every field but the restarted readers' goes on as
    the release's own continuation does, calibration included
    (`test_a_moved_spec_goes_on_as_its_release_did`, by `RESTARTED_READERS`).
    The restarted readers are held to no release: they fold the continuing
    fit's residuals from forms a new group starts with, which no bank built
    here reproduces (a fresh bank fits afresh, so its residuals differ);
    that the forms are exactly a fresh group's at the load is held in Rust
    (`bank::old_horizon`'s `the_adopted_forms_are_a_fresh_sets`). This
    build's own file says nothing. A release before 2.1.0's calibration
    read no horizon on the clock, so its file is pinned
    (`test_a_released_file_without_the_clock_horizon_goes_on_with_none`)."""
    version, manifest, states = loaded
    names = sorted(CALIBRATION_KEPT & set(manifest["saved"]))
    assert names == sorted(CALIBRATION_KEPT), (version, names)
    if version != THIS_BUILD and not _restarts(version):
        return
    second = probe.stream().slice(probe.HALF)
    built = _built(version)
    for name in names:
        bank = rp.ModelBank.load(states / f"{name}.state", specs=[built[name]])
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            got = _plain(bank.fit_predict(second).select(name))
        restarted = [str(w.message) for w in said if RESTARTED_NOTICE in str(w.message)]
        saved = bank.save_bytes()
        again = rp.ModelBank.load_bytes(saved, specs=[built[name]])
        assert again.save_bytes() == saved, (version, name)
        if version == THIS_BUILD:
            assert not restarted, (name, restarted)
            continue
        assert len(restarted) == 1 and f'spec "{name}"' in restarted[0], (version, restarted)
        walds = [c for c in got.columns if c.split(".", 1)[-1].startswith("break_wald_")]
        assert walds, got.columns
        for c in walds:
            assert got[c].is_not_nan().fill_null(False).any(), (version, c)


def test_no_released_file_reaches_the_factor():
    """Rule 5's sixty-third exception restarts the breaks' factor of a file
    with `emit_breaks` under a horizon. The workload holds none: a spec that
    adds one must be held here as `PIT_SEEDED`'s are, the three fields a
    number wherever the release's is."""
    assert not FACTOR_RESTARTED, sorted(FACTOR_RESTARTED)


def test_every_declared_move_names_a_spec_and_a_release():
    names = {name for name, *_ in probe.WORKLOAD}
    for (name, since), why in DECLARED.items():
        # Offline the 1.x releases are not listed; a declared move is of one.
        # A move made after this tree's own version was cut, and before PyPI
        # has it, is since that version.
        listed = since in RELEASES if PUBLISHED is not None else _major(since) >= 1
        listed = listed or since == metadata.version("rheon")
        assert name in names and listed and why, (name, since, why)
    # A tolerance excuses only a declared move, of the same releases' files,
    # and only within rounding (1e-9), but rule 5's twenty-third exception's:
    # a weighted `sgd` or `pa` file goes on by a new read, not within
    # rounding of its release (`WITHIN`'s bounds of 0.06 and 0.25); and its
    # fiftieth's: a 2.1.0 `expectile` file goes on from seeded moments under
    # the new penalty (`WITHIN`'s bounds of 1e-5 and 2e-4).
    for (name, since), tol in WITHIN.items():
        if name in READ_ANEW and since == "2.0.0":
            most = 0.25
        elif name in MOMENTS_SEEDED and since == "2.1.0":
            most = 2e-4
        else:
            most = 1e-9
        assert (name, since) in DECLARED and 0 < tol <= most, (name, since, tol)
    # The hundred-and-sixth exception's: only the specs of a `lasso`.
    kinds = {name: kind for name, kind, *_ in probe.WORKLOAD}
    for name, _ in [*OWN_WITHIN, *WIDER]:
        assert kinds[name] == "lasso", name
    for (name, _), tol in POWER_WITHIN.items():
        assert kinds[name] == "isotonic" and tol <= 2.0**-49, name
    assert set(WIDER) <= set(WITHIN)
    assert set(RESETS) <= {n for n, _ in DECLARED}


def test_a_release_is_listed_once_uploaded_unless_yanked():
    """``pypi_releases`` reads PyPI's JSON as ``pip`` does: a final version
    with at least one file, not every file yanked. A prerelease, a version
    whose files are all yanked and one with no file are left out, and the
    rest come oldest first by number, not by text."""
    file, yanked = {"yanked": False}, {"yanked": True}
    doc = {
        "releases": {
            "1.10.0": [file],
            "1.9.0": [file, yanked],
            "1.2.0": [yanked, yanked],
            "1.3.0": [],
            "2.0.0rc1": [file],
            "0.13.0": [file],
        }
    }
    assert pypi_releases(json.dumps(doc)) == ["0.13.0", "1.9.0", "1.10.0"]


def test_every_1_x_release_on_pypi_is_held():
    """The 1.x releases the test holds are the ones PyPI lists, read when the
    suite is collected: the first is 1.0.0, each is a final version, and the
    four before 1.0 stay literal beside them."""
    if PUBLISHED is None:
        pytest.skip("offline: PyPI's list of releases cannot be read")
    assert PUBLISHED[0] == "1.0.0" and "1.4.0" in PUBLISHED, PUBLISHED
    assert RELEASES == PRE_1_0 + PUBLISHED
    assert [v for v in LOADED if v != THIS_BUILD] == PUBLISHED


def test_the_policy_page_says_where_the_releases_come_from():
    """``docs/VERSIONS.md``'s section on state files across releases says
    the 1.x releases are read from PyPI and names no list to edit on release
    day: a list of releases by name went stale there (task 269, review 8
    F-2), and keeping one current was a commit after every release (task
    317). It does not call every release's files refused. The section moved
    from RELEASE-READINESS.md's *A released build's state files* in task 338
    stage 9."""
    page = (REPO / "docs" / "VERSIONS.md").read_text(encoding="utf-8")
    section = page.split("### State files across releases", 1)[1].split("\n### ", 1)[0]
    section = section.split("\n## ", 1)[0]
    flat = " ".join(section.split())
    assert "read from PyPI" in flat, "the section does not say the releases are read from PyPI"
    assert "Add each release" not in flat and "joins the same way, on its release day" not in flat
    assert "any release so far is refused" not in flat


def _changelog_entries() -> list[str]:
    """Each bullet of ``CHANGELOG.md``, its lines joined: an entry runs from
    a line opening with ``- `` to the next such line, blank line or heading."""
    entries: list[str] = []
    current: list[str] | None = None
    for line in (REPO / "CHANGELOG.md").read_text(encoding="utf-8").splitlines():
        if line.startswith("- "):
            if current:
                entries.append(" ".join(current))
            current = [line[2:].strip()]
        elif current is not None and line.startswith("  ") and line.strip():
            current.append(line.strip())
        else:
            if current:
                entries.append(" ".join(current))
            current = None
    if current:
        entries.append(" ".join(current))
    return entries


def test_a_change_against_the_policy_is_on_the_policy_page():
    """A CHANGELOG entry that says a change went against the release policy
    names a setting, as ``name="value"`` in backticks, that
    ``docs/VERSIONS.md``'s *Defaults changed in a minor release* names too:
    the page records each departure from its own table, with the reason
    (task 270, review 9's R4-2: ``huber_scale``'s default moved in a minor
    and the page did not say). The policy moved there from
    RELEASE-READINESS.md's *The policy* in task 338 stage 9."""
    import re

    page = (REPO / "docs" / "VERSIONS.md").read_text(encoding="utf-8")
    policy = page.split("### Defaults changed in a minor release", 1)[1].split("\n### ", 1)[0]
    against = [e for e in _changelog_entries() if "against the policy" in " ".join(e.split())]
    assert against, "no CHANGELOG entry says it went against the policy"
    for entry in against:
        settings = set(re.findall(r"`([a-z_][a-z0-9_]*)=", entry))
        assert settings, f"names no setting: {entry[:120]}"
        assert any(f"`{s}`" in policy or f"`{s}=" in policy for s in settings), (
            f"the policy names none of {sorted(settings)}: {entry[:120]}"
        )


#: The last release without the Huber refit (task 277). A `huber` or
#: `sgd(loss="huber")` state it saved goes on here to the bit; a fresh
#: `huber_refit_rows = 0` is its `huber` to the bit only where no MAD sketch
#: is kept (`huber_scale = "rms"`), since the next release anchors that
#: sketch (task 278).
BEFORE_REFIT = "1.3.0"

_REFIT_SCRIPT = """
import json, sys
import polars as pl
import importlib, importlib.util
name = 'rheon.polars' if importlib.util.find_spec('rheon') else 'polars_online'
po = importlib.import_module(name)
specs, data, out = json.loads(sys.argv[1]), sys.argv[2], sys.argv[3]
frames = [po.ModelBank([s]).fit_predict(pl.read_parquet(data)).select(s["name"]) for s in specs]
pl.concat(frames, how="horizontal").write_parquet(out)
"""


def test_no_refit_is_the_release_before_it_to_the_bit(tmp_path):
    """``huber_refit_rows = 0`` turns off the refit 1.4.0 put on by default.
    On 2,000 rows of two targets at a level of 1,000 with 12.5% one-sided
    outliers, nulls and zero weights, where the default's refit runs on both
    targets and moves each (the activation check below):

    - **a state 1.3.0 saved goes on to the bit**, every ``huber`` spec:
      under both scales and with feature sets, saved by 1.3.0 at row 1,000
      and loaded here, it reports what 1.3.0's own run reports on the rows
      after it; ``sgd``'s Huber loss under each schedule does within 3e-3,
      since it reads each weighted row in the stream's own unit of weight
      (rule 5's twenty-third exception). The file has no
      ``huber_refit_rows`` and loads with the refit off, so it never refits
      rows its stream has passed; it keeps 1.3.0's fixed sketch buckets and
      the ``sgd`` steps it was fitted with.
    - **a fresh ``huber_refit_rows = 0`` is 1.3.0's ``huber`` to the bit
      under ``huber_scale = "rms"``**, which keeps no MAD sketch. Under the
      MAD, the default, it parts from 1.3.0 by the sketch's anchor (task 278:
      the sketch keeps each residual in units of the first one it takes,
      where 1.3.0's buckets were fixed), by less than a sketch bucket moves a
      prediction; 6.0e-5 of ``1 + |v|`` here at the level of 1,000, 1.6e-3
      on the second target.
    - ``sgd``'s Huber loss is held fresh to the activation check alone: task
      278's sgd group (D1, D2, D-S: the clip, AdaGrad's epsilon and the
      intercept in the target's own spread and level) moved its steps, so
      with the refit off it does not give 1.3.0's numbers."""
    if not _online():
        pytest.skip("offline: the released wheel cannot be downloaded")
    rng = np.random.default_rng(12)
    n, half = 2000, 1000
    x = rng.standard_normal(n)
    z = rng.standard_normal(n)
    y0 = 1000.0 + 2.0 * x - z + 0.5 * rng.standard_normal(n)
    y0[(rng.random(n) < 0.25) & (x > 0)] += 50.0
    y1 = np.where(np.arange(n) % 7 == 3, np.nan, -3.0 * x + rng.standard_t(3, n))
    w = np.where(np.arange(n) % 11 == 5, 0.0, rng.uniform(0.5, 1.5, n))
    df = pl.DataFrame({"x": x, "z": z, "y0": y0, "y1": y1, "w": w}).with_columns(
        pl.col("y1").fill_nan(None)
    )
    data = tmp_path / "rows.parquet"
    df.write_parquet(data)
    head = tmp_path / "head.parquet"
    df.head(half).write_parquet(head)
    c = dict(targets=["y0", "y1"], features=["x", "z"], half_life=float("inf"), weight="w")
    released = [
        rp.spec.huber("h_mad", **c),
        rp.spec.huber("h_rms", huber_scale="rms", **c),
        rp.spec.huber("h_sets", feature_sets={"x": ["x"], "both": ["x", "z"]}, **c),
        *[
            rp.spec.sgd(f"s_{s}", loss="huber", schedule=s, learning_rate=0.05, **c)
            for s in ("constant", "inv_scaling", "adagrad")
        ],
    ]
    out = tmp_path / "released.parquet"
    saved = tmp_path / "bank.state"
    for script, rows, to in ((_REFIT_SCRIPT, data, out), (_SAVE_SCRIPT, head, saved)):
        subprocess.run(
            [
                str(compare.released_python(BEFORE_REFIT)),
                "-I",
                "-c",
                script,
                json.dumps(released),
                str(rows),
                str(to),
            ],
            check=True,
        )
    then = pl.read_parquet(out)

    def run(rows: int | None) -> pl.DataFrame:
        frames = []
        for s in released:
            model = dict(s["model"])
            if rows is not None:
                model["huber_refit_rows"] = rows
            if (
                model.get("type") == "huber"
                and model.get("ridge") is None
                and not model.get("standardize")
            ):
                model["ridge"] = 1e-6
            spec = {**s, "model": model}
            if rows == 0 and model.get("type") == "huber" and spec.get("min_weight") is None:
                # 1.3.0 checked omitted min_weight against raw weight sum (k_total = 3.0);
                # since 2.2.0 omitted min_weight on huber reads Kish effective sample size.
                spec["min_weight"] = 3.0
            frames.append(rp.ModelBank([spec]).fit_predict(df).select(s["name"]))
        return pl.concat(frames, how="horizontal")

    def plain(frame: pl.DataFrame) -> pl.DataFrame:
        # `withheld_reason`'s Enum gained categories after the release (task
        # 278); its values are compared, as strings.
        return frame.select(
            pl.col(c).struct.unnest().name.prefix(f"{c}.") for c in frame.columns
        ).with_columns(pl.col(pl.Enum).cast(pl.String))

    # A state 1.3.0 saved goes on to the bit, every `huber` spec, past the
    # 500 rows the default would refit at. The `sgd` specs read each weighted
    # row in the stream's own unit of weight since review C1 (rule 5's
    # twenty-third exception), so they go on by that read from 1.3.0's fit,
    # not to the bit: their predictions within 3e-3 of `1 + |v|` of 1.3.0's
    # own continuation (measured 2026-11-20: 8.1e-4 at most, `s_constant`'s
    # second target; 5e-6 to 5e-5 elsewhere), with the same nulls.
    huber = [s["name"] for s in released if s["name"].startswith("h_")]
    resumed = rp.ModelBank.load(saved, specs=released).fit_predict(df.slice(half))
    assert plain(resumed.select(huber)).equals(
        plain(then.slice(half).select(huber)), null_equal=True
    )
    for name in (s["name"] for s in released if s["name"].startswith("s_")):
        got, want = _floats(resumed.select(name)), _floats(then.slice(half).select(name))
        for field in (f for f in want if ".pred_" in f):
            u, v = got[field], want[field]
            np.testing.assert_array_equal(np.isnan(u), np.isnan(v), err_msg=field)
            ok = np.isfinite(v)
            gap = (np.abs(u[ok] - v[ok]) / (1 + np.abs(v[ok]))).max()
            assert gap < 3e-3, (field, gap)

    off = run(0)
    assert plain(off.select("h_rms")).equals(plain(then.select("h_rms")), null_equal=True)
    for name in ("h_mad", "h_sets"):
        # The anchor moved it (activation), and by no more than a bucket of
        # the sketch moves a prediction.
        assert not off[name].equals(then[name], null_equal=True), name
        got, want = _floats(off.select(name)), _floats(then.select(name))
        for field in (f for f in want if ".pred_" in f):
            u, v = got[field], want[field]
            np.testing.assert_array_equal(np.isnan(u), np.isnan(v), err_msg=field)
            ok = np.isfinite(v)
            assert (np.abs(u[ok] - v[ok]) / (1 + np.abs(v[ok]))).max() < 1e-2, field
    moved = run(None)
    for s in released:
        assert not moved[s["name"]].equals(then[s["name"]], null_equal=True), s["name"]


_SAVE_SCRIPT = """
import json, sys
import polars as pl
import importlib, importlib.util
name = 'rheon.polars' if importlib.util.find_spec('rheon') else 'polars_online'
po = importlib.import_module(name)
specs, data, out = json.loads(sys.argv[1]), sys.argv[2], sys.argv[3]
bank = po.ModelBank(specs)
bank.fit_predict(pl.read_parquet(data))
bank.save(out)
"""


def test_a_bank_of_the_release_before_the_refit_resumes_without_it_in_its_groups(tmp_path):
    """A bank 1.3.0 saved holds `huber` groups fitted without the refit, and
    its file has no `huber_refit_rows`: loaded here, each restored group goes
    on as 1.3.0 did -- its state says the refit is off, so it never refits
    rows its stream has passed, and it keeps 1.3.0's fixed sketch buckets --
    to the bit against 1.3.0's own continuation, past 500 rows; a group the
    bank first sees after the load is built from the spec, whose default
    refits at 500 rows, as a fresh bank's does. One bank, two rules: the
    restored groups' and the new one's. Before its refit the new group is a
    bank's whose refit waits past the rows, its scale read from the same
    buffered residuals (task 323)."""
    if not _online():
        pytest.skip("offline: the released wheel cannot be downloaded")
    rng = np.random.default_rng(21)
    first, second = 150, 600

    def rows(groups: list[str], n: int, t0: float) -> pl.DataFrame:
        k = len(groups) * n
        x = rng.standard_normal(k)
        y = 1000.0 + 2.0 * x + 0.5 * rng.standard_normal(k)
        y[(rng.random(k) < 0.25) & (x > 0)] += 50.0
        t = t0 + np.repeat(np.arange(n, dtype=float), len(groups))
        return pl.DataFrame({"g": groups * n, "t": t, "x": x, "y": y})

    head = rows(["a", "b"], first, 0.0)
    tail = rows(["a", "b", "c"], second, float(first))
    data = tmp_path / "head.parquet"
    head.write_parquet(data)
    c = dict(targets=["y"], features=["x"], group="g", clock="t", gap_cap=10.0)
    spec = rp.spec.huber("m", half_life=float("inf"), **c)
    saved = tmp_path / "bank.state"
    whole = tmp_path / "whole.parquet"
    pl.concat([head, tail]).write_parquet(whole)
    went_on = tmp_path / "went_on.parquet"
    for script, rows, to in ((_SAVE_SCRIPT, data, saved), (_REFIT_SCRIPT, whole, went_on)):
        subprocess.run(
            [
                str(compare.released_python(BEFORE_REFIT)),
                "-I",
                "-c",
                script,
                json.dumps([spec]),
                str(rows),
                str(to),
            ],
            check=True,
        )
    # 1.3.0's own run over both parts, its rows after the save.
    then = pl.read_parquet(went_on).with_columns(g=pl.concat([head, tail])["g"]).slice(head.height)
    resumed = rp.ModelBank.load(saved, specs=[spec]).fit_predict(tail)
    # The resumed 1.3.0 bank pins 1.3.0's absolute default ridge (1e-6) and
    # its fixed refit count (500 rows, the rule a release before schema 75
    # resolved) across its groups, new group "c" included.
    spec_pinned = {**spec, "model": {**spec["model"], "ridge": 1e-6, "huber_refit_rows": 500}}
    waits = {**spec_pinned, "model": {**spec_pinned["model"], "huber_refit_rows": 10_000}}
    one_pass = rp.ModelBank([waits])
    one_pass.fit_predict(head)
    restored = one_pass.fit_predict(tail)
    fresh_c = rp.ModelBank([spec_pinned]).fit_predict(tail.filter(pl.col("g") == "c"))

    def plain(frame: pl.DataFrame) -> pl.DataFrame:
        # `withheld_reason`'s Enum gained categories after the release (task
        # 278); its values are compared, as strings.
        return frame["m"].struct.unnest().with_columns(pl.col(pl.Enum).cast(pl.String))

    for g in ("a", "b"):
        mine = plain(resumed.filter(pl.col("g") == g))
        assert mine.equals(plain(then.filter(pl.col("g") == g)), null_equal=True), g
    new = resumed.filter(pl.col("g") == "c")["m"]
    assert new.equals(fresh_c["m"], null_equal=True)
    # The new group's refit ran: it parts from a refit that waits after its
    # 500th row.
    p = new.struct.field("pred_y").to_numpy()
    q = restored.filter(pl.col("g") == "c")["m"].struct.field("pred_y").to_numpy()
    differ = np.flatnonzero(~((p == q) | (np.isnan(p) & np.isnan(q))))
    assert differ.size and differ[0] >= 500, differ[:3]


#: Fits ``rows`` rows a call and saves the bank after each number of rows in
#: ``cuts``, under the wheel that runs it, printing for each whether that
#: wheel loads its own file.
_REFUSED_SCRIPT = """
import json, sys
import polars as pl
from rheon import polars as rp
spec, data, out, cuts = json.loads(sys.argv[1]), sys.argv[2], sys.argv[3], json.loads(sys.argv[4])
df, bank, at, loads = pl.read_parquet(data), rp.ModelBank([spec]), 0, []
for cut in cuts:
    bank.fit_predict(df.slice(at, cut - at))
    at = cut
    bank.save(f"{out}/{cut}.state")
    try:
        rp.ModelBank.load(f"{out}/{cut}.state", specs=[spec])
        loads.append(True)
    except ValueError:
        loads.append(False)
bank.fit_predict(df.slice(at)).write_parquet(f"{out}/rest.parquet")
print(json.dumps(loads))
"""


def _light_after_heavy() -> tuple[dict, pl.DataFrame, list[int]]:
    """`krls` with its scale learned, on weights of 0.3, 0.2 and 0.1 and then
    rows of 1e-20, too light to move their sum."""
    i = np.arange(1_200)
    x = np.where(i < 3, 2.0 - i, i).astype(float)
    w = np.where(i < 3, 0.1 * (3.0 - i), 1e-20)
    spec = rp.spec.krls("m", features=["x"], targets=["y"], kernel="rbf", weight="w")
    return spec, pl.DataFrame({"x": x, "y": np.sin(x), "w": w}), [64, 128, 1_024]


def _falling() -> tuple[dict, pl.DataFrame, list[int]]:
    """`tdigest` at a half-life of 8 rows on a falling level: the rows of no
    weight left lie above the new ones."""
    rng = np.random.default_rng(1)
    y = -0.01 * np.arange(3_000) + rng.standard_normal(3_000)
    spec = rp.spec.tdigest("m", targets=["y"], quantiles=[0.25, 0.5, 0.75], half_life=8.0)
    return spec, pl.DataFrame({"y": y}), [400, 800, 1_600, 2_400]


@pytest.mark.parametrize("stream", [_light_after_heavy, _falling])
def test_a_state_2_2_0_saved_and_refused_loads_and_goes_on(stream, tmp_path):
    """2.2.0 saved sketches of more points than its own load takes, where
    rounding in the sum of the weights stopped them from merging. Those files
    load here, as the ones 2.2.0 loads do, and go on as 2.2.0 itself went on
    from the rows, whose sketch was never cut: what is cut holds a share of
    the weight at the rounding of 1. What the bank saves then loads too."""
    if not _online():
        pytest.skip("offline: the released wheel cannot be downloaded")
    spec, df, cuts = stream()
    data = tmp_path / "rows.parquet"
    df.write_parquet(data)
    ran = subprocess.run(
        [
            str(compare.released_python("2.2.0")),
            "-I",
            "-c",
            _REFUSED_SCRIPT,
            json.dumps(spec),
            str(data),
            str(tmp_path),
            json.dumps(cuts),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    loads = json.loads(ran.stdout)
    # A file on each side: one 2.2.0 loads and one it refuses.
    assert set(loads) == {True, False}, loads
    then = pl.read_parquet(tmp_path / "rest.parquet")
    for cut in cuts:
        bank = rp.ModelBank.load(tmp_path / f"{cut}.state", specs=[spec])
        out = bank.fit_predict(df.slice(cut))
        again = rp.ModelBank.load_bytes(bank.save_bytes(), specs=[spec])
        assert again.save_bytes() == bank.save_bytes(), cut
        for name in then["m"].struct.fields:
            theirs = then["m"].struct.field(name)
            if not theirs.dtype.is_float():
                continue
            a = theirs.to_numpy()
            b = out["m"].struct.field(name).to_numpy()[-then.height :]
            np.testing.assert_allclose(b, a, rtol=1e-12, atol=1e-12, err_msg=f"{cut} {name}")


#: Fits the rows before ``cut``, saves the bank, and writes what the wheel that
#: runs it gives for the rows after it.
_CONTINUED_SCRIPT = """
import json, sys
import polars as pl
from rheon import polars as rp
spec, data, out, cut = json.loads(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4])
df, bank = pl.read_parquet(data), rp.ModelBank([spec])
bank.fit_predict(df.head(cut))
bank.save(f"{out}/cut.state")
bank.fit_predict(df.slice(cut)).write_parquet(f"{out}/rest.parquet")
"""


def _continued(
    spec: dict, df: pl.DataFrame, cut: int, tmp_path: Path
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """What this build gives for the rows after ``cut`` from the file 2.2.0
    saved there, and what 2.2.0 gave."""
    if not _online():
        pytest.skip("offline: the released wheel cannot be downloaded")
    data = tmp_path / "rows.parquet"
    df.write_parquet(data)
    subprocess.run(
        [
            str(compare.released_python("2.2.0")),
            "-I",
            "-c",
            _CONTINUED_SCRIPT,
            json.dumps(spec),
            str(data),
            str(tmp_path),
            str(cut),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    bank = rp.ModelBank.load(tmp_path / "cut.state", specs=[spec])
    out = bank.fit_predict(df.slice(cut))["m"].struct.unnest()
    return out, pl.read_parquet(tmp_path / "rest.parquet")["m"].struct.unnest()


@pytest.mark.parametrize(
    ("leaf_model", "cap"),
    [("ridge", 20_500), ("ridge", 23_500), ("perceptron", 21_000), ("perceptron", 21_500)],
)
def test_a_full_tree_of_linear_leaves_goes_on_as_2_2_0_did(leaf_model, cap, tmp_path):
    """A tree with linear leaves, on rows of weight 1, at a ``max_state_bytes``
    it fills. Its leaves keep no mean row weight, so none is counted against
    the cap: the same leaves split and the same go to sleep, at the same rows.
    Counted, eight bytes a leaf, three of the four parted on 70 to 1,600 of the
    rows after the load, and the perceptron at 21,000 was refused as damaged."""
    n = 40_000
    rng = np.random.default_rng(3)
    x = rng.normal(size=(n, 3))
    y = np.sign(x[:, 0]) * x[:, 1] * 2 + np.where(x[:, 2] > 0.5, 3, 0) + x[:, 0]
    y += 0.2 * rng.normal(size=n)
    df = pl.DataFrame({"a": x[:, 0], "b": x[:, 1], "c": x[:, 2], "y": y})
    spec = rp.spec.hoeffding_tree_regressor(
        "m",
        targets=["y"],
        features=["a", "b", "c"],
        leaf_prediction="model",
        leaf_model=leaf_model,
        grace_period=100.0,
        max_state_bytes=cap,
    )
    got, want = _continued(spec, df, n // 2, tmp_path)
    assert got["pred_y"].equals(want["pred_y"], null_equal=True)


@pytest.mark.parametrize("weight", [1.0, 0.1])
def test_a_2_2_0_tree_takes_a_cut_at_the_floor_in_any_unit_of_weight(weight, tmp_path):
    """A tree of mean leaves whose cuts leave exactly ``min_child_weight`` rows
    on a side, on weights all 1 and all 0.1. The count of five rows of 0.1 is
    computed a last bit under 5: 2.2.0 refused those cuts, and took them at
    weights of 1. A file of the first goes on to the bit. One of the second,
    which had met no such cut when it was saved, goes on as the tree of weights
    of 1 does, and so parts from 2.2.0 by up to 7.9 on a target of standard
    deviation 2.6."""
    n = 20_000
    rng = np.random.default_rng(105)
    x = rng.normal(size=(n, 3))
    y = np.sign(x[:, 0]) * x[:, 1] * 2 + np.where(x[:, 2] > 0.5, 3, 0) + x[:, 0]
    y += 0.2 * rng.normal(size=n)
    df = pl.DataFrame({"a": x[:, 0], "b": x[:, 1], "c": x[:, 2], "y": y, "w": np.ones(n)})
    spec = rp.spec.hoeffding_tree_regressor(
        "m",
        targets=["y"],
        features=["a", "b", "c"],
        weight="w",
        leaf_prediction="mean",
        grace_period=50.0,
    )
    got, ones = _continued(spec, df, 1_000, tmp_path)
    assert got["pred_y"].equals(ones["pred_y"], null_equal=True)
    if weight == 1.0:
        return
    got, want = _continued(spec, df.with_columns(w=pl.lit(weight)), 1_000, tmp_path)
    p = got["pred_y"].to_numpy()
    np.testing.assert_allclose(p, ones["pred_y"].to_numpy(), rtol=0.0, atol=1e-9)
    gap = np.max(np.abs(p - want["pred_y"].to_numpy()))
    assert 7.0 < gap < 8.0, gap


def _uneven_isotonic() -> tuple[dict, pl.DataFrame]:
    n = 3_000
    rng = np.random.default_rng(42)
    x = np.round(rng.uniform(0, 1, n), 2)
    y = (rng.uniform(0, 1, n) < x).astype(float)
    t = np.cumsum(rng.choice([0.3, 1.0, 1.7, 2.2, 5.1], n))
    spec = rp.spec.isotonic(
        "m",
        targets=["y"],
        features=["x"],
        clock="t",
        gap_cap=1e9,
        half_life=37.3,
        out_of_bounds="clip",
        min_weight=0,
    )
    return spec, pl.DataFrame({"t": t, "x": x, "y": y})


def _rounded_gamma() -> tuple[dict, pl.DataFrame]:
    rng = np.random.default_rng(42)
    y = np.round(rng.gamma(400.0, 2.0, 3_000))
    spec = rp.spec.dist_fit("m", targets=["y"], family="gamma", resolution=1.0, half_life=200.0)
    return spec, pl.DataFrame({"y": y})


def test_a_2_2_0_isotonic_goes_on_within_its_powers_rounding(tmp_path):
    """``isotonic`` takes its decay from one power function on every system,
    where 2.2.0 took the platform's. Either is within a last place of the true
    power, so a kept weight moves by at most two, and a mean of targets of 0 and
    1 by twice that and its own rounding: 8 units of ``2**-52`` hold it. The
    weight a file holds is a product over its rows, two last places each. Whether
    any row moves is the platform's: Apple's power moves one in 50 at the most
    under a ``half_life``, by 2 units."""
    spec, df = _uneven_isotonic()
    got, want = _continued(spec, df, 1_500, tmp_path)
    rows = want["weight_sum"].to_numpy()
    for name in want.columns:
        if not want[name].dtype.is_float():
            assert got[name].equals(want[name], null_equal=True), name
            continue
        a, b = got[name].to_numpy(), want[name].to_numpy()
        assert np.array_equal(np.isnan(a), np.isnan(b)), name
        bound = 2.0**-51 * rows * (rows + 1.0) if name == "weight_sum" else 2.0**-49
        assert np.nanmax(np.abs(a - b) - bound, initial=-1.0) <= 0.0, name


def test_a_2_2_0_gamma_goes_on_within_its_searchs_tolerance(tmp_path):
    """The score of a rounded row under a ``dist_fit`` gamma of shape 20 and up
    is computed in another order, so a row's search stops elsewhere within its
    tolerance, a gain of 1e-15 in the log likelihood: some 4e-8 of a standard
    error a row. This file is 3,000 rows of gamma(400, 2) rounded to 1 under a
    half-life of 200, whose shape has a relative standard error of 0.08. It goes
    on within 1e-5 of that, and serves the same rows; the gap is 9e-8 here, and
    2.1e-7 at most over 24 other draws. It grows with the shape and as the
    half-life shortens."""
    spec, df = _rounded_gamma()
    got, want = _continued(spec, df, 1_500, tmp_path)
    moved = 0
    for name in want.columns:
        if not want[name].dtype.is_float():
            assert got[name].equals(want[name], null_equal=True), name
            continue
        a, b = got[name].to_numpy(), want[name].to_numpy()
        assert np.array_equal(np.isnan(a), np.isnan(b)), name
        gap = np.nanmax(np.abs(a - b) / np.maximum(1.0, np.abs(b)), initial=0.0)
        assert gap <= 8e-7, (name, gap)
        moved += int(np.sum(np.isfinite(b) & (a != b)))
    assert moved > 0, "the rows do not reach the kernel"


#: What a release runs under its own interpreter for the test below: each
#: spec's bank fed the first half and saved.
_SAVE_MISREAD_SCRIPT = """
import json, sys
import polars as pl
from rheon import polars as rp
specs, df = json.loads(sys.argv[1]), pl.read_parquet(sys.argv[2])
for name, spec in specs.items():
    bank = rp.ModelBank([spec])
    bank.fit_predict(df)
    bank.save(f"{sys.argv[3]}/{name}.state")
"""


@pytest.mark.parametrize("kind", ["holt", "kalman"])
@pytest.mark.parametrize("version", ["2.1.0", "2.2.0"])
def test_a_later_targets_diagnostics_start_over_where_a_release_misread_it(kind, version, tmp_path):
    """2.1.0 and 2.2.0 took the residuals of a multi-target ``holt`` or
    ``kalman`` with ``forecast_spans`` against the first target's value (rule
    5's hundred-and-seventeenth exception). Such a file loads with the later
    target's diagnostics starting over: its ``sigma`` and ``mae`` are those of
    the rows after the load, by their definitions. The release read the same
    spec without ``forecast_spans`` right, and its file goes on with all it
    learned: every prediction and every field of the first target are that
    file's, to the bit."""
    if not _online():
        pytest.skip("offline: the released wheel cannot be downloaded")
    rng = np.random.default_rng(3)
    n, half, h = 600, 300, 40.0
    x, level = rng.normal(size=n), np.cumsum(rng.normal(size=n) * 0.2)
    df = pl.DataFrame(
        {
            "t": np.cumsum(rng.choice([1, 1, 2, 5], n)).astype(float),
            "x": x,
            "y0": level + x,
            "y1": 50 - 2 * level + 3 * rng.normal(size=n),
        }
    )
    build, own = (
        (rp.spec.holt, {})
        if kind == "holt"
        else (rp.spec.kalman, {"features": ["x"], "coef_half_life": 60.0})
    )
    common = {
        "targets": ["y0", "y1"],
        "clock": "t",
        "gap_cap": 1e9,
        "half_life": h,
        "emit_sigma": True,
        "emit_zscore": True,
        "conformal": 0.9,
        "emit_autocorr": True,
        "emit_metrics": ["r2", "mae"],
    }
    specs = {
        "spans": build("m", forecast_spans=[3.0, 9.0], **own, **common),
        "plain": build("m", **own, **common),
    }
    data = tmp_path / "rows.parquet"
    df.head(half).write_parquet(data)
    python = str(compare.released_python(version))
    args = [json.dumps(specs), str(data), str(tmp_path)]
    subprocess.run([python, "-I", "-c", _SAVE_MISREAD_SCRIPT, *args], check=True)

    rest = df.slice(half)
    banks = {k: rp.ModelBank.load(tmp_path / f"{k}.state", specs=[s]) for k, s in specs.items()}
    saved = banks["spans"].save_bytes()
    got, right = (banks[k].fit_predict(rest)["m"].struct.unnest() for k in ("spans", "plain"))
    for name in right.columns:
        if name.endswith("_y0") or name.startswith(("pred_", "resid_")):
            assert got[name].equals(right[name], null_equal=True), name

    t, r = rest["t"].to_numpy(), got["resid_y1"].to_numpy()
    np.testing.assert_allclose(r, rest["y1"].to_numpy() - got["pred_y1"].to_numpy(), atol=1e-12)
    w = np.exp2((t - t[-1]) / h)

    def before(v: np.ndarray) -> np.ndarray:
        """The weighted mean of the rows before each, from the second on."""
        return np.cumsum(w * v)[:-1] / np.cumsum(w)[:-1]

    want = {"sigma_y1": np.sqrt(before(r**2)), "mae_y1": before(np.abs(r))}
    for name, value in want.items():
        assert got[name][0] is None, name
        np.testing.assert_allclose(got[name].to_numpy()[1:], value, rtol=1e-9, err_msg=name)
    # As a fresh bank's: nothing on the row the diagnostics start at.
    for name in ("zscore_y1", "lo_y1", "hi_y1", "coverage_y1", "autocorr_y1", "r2_y1"):
        assert got[name][0] is None and got[name].null_count() < got.height, name
    assert got["sigma_y0"][0] is not None

    # Saved again, the file is this build's: it loads as it is and starts
    # nothing over.
    again = rp.ModelBank.load_bytes(saved, specs=[specs["spans"]])
    assert again.save_bytes() == saved
    assert again.fit_predict(rest)["m"].struct.unnest().equals(got, null_equal=True)
    bank = rp.ModelBank.load_bytes(banks["spans"].save_bytes(), specs=[specs["spans"]])
    assert bank.last_row()["sigma_y1"][0] is not None


#: What a `dist_fit` with a `resolution` moved after 2.3.0, a case each: its
#: spec, whether its rows are heavy-tailed, and the level they stand at. The
#: width of a `weibull` cell and the far tails of an `nig` are read with less
#: rounding, and a `normal` fit past 4.5e7 steps from 0 sums its information
#: over cells laid about 0. From 2**44 on, 2.3.0 starts no fit here.
LATTICE_FITS: dict[str, tuple[dict, bool, float]] = {
    "weibull": ({"family": "weibull", "floc": -40.0, "resolution": 0.25}, False, 0.0),
    "weibull_fine": ({"family": "weibull", "floc": -40.0, "resolution": 2.0**-6}, False, 0.0),
    "nig": ({"family": "nig", "resolution": 0.25}, True, 0.0),
    "normal_far": ({"family": "normal", "resolution": 0.25}, False, 2.0**26),
    "normal_farther": ({"family": "normal", "resolution": 0.25}, False, 2.0**40),
}

#: Run under the release: each case fitted on its rows up to the save, saved,
#: and fitted on the rest.
LATTICE_PROBE = """
import json, sys
import polars as pl
from rheon import polars as rp

folder, saved_at = sys.argv[1], int(sys.argv[2])
for name, spec in json.load(open(f"{folder}/specs.json")).items():
    rows = pl.read_parquet(f"{folder}/{name}.rows.parquet")
    bank = rp.ModelBank([rp.spec.dist_fit("m", **spec)])
    bank.fit_predict(rows.head(saved_at))
    bank.save(f"{folder}/{name}.state")
    bank.fit_predict(rows.slice(saved_at)).write_parquet(f"{folder}/{name}.out.parquet")
"""


def _lattice_rows(heavy: bool, level: float, step: float) -> list[float]:
    """1,200 rows on ``step`` about ``level``, by a congruential generator and
    the four operations, which every platform rounds alike: a sum of twelve
    uniforms, over a uniform where ``heavy``."""
    x = 12345
    rows = []
    for _ in range(1200):
        total = 0.0
        for _ in range(12):
            x = (x * 1103515245 + 12345) % 2**31
            total += x / 2**31
        x = (x * 1103515245 + 12345) % 2**31
        z = (total - 6.0) * 1.3
        rows.append(level + round((z / (0.6 + x / 2**31) if heavy else z) / step) * step)
    return rows


def test_a_2_3_0_lattice_fit_goes_on_within_its_bound(tmp_path):
    """A `dist_fit` with a `resolution` saved by 2.3.0 goes on as 2.3.0 did,
    within the bounds the CHANGELOG states: 1e-7 of each number, or of 1
    where it is smaller, and 1e-6 for a row's log score."""
    if not _online():
        pytest.skip("offline: the released wheel cannot be downloaded")
    saved_at = 900
    specs = {
        name: {"targets": ["y"], "half_life": 120.0, **kw}
        for name, (kw, _, _) in LATTICE_FITS.items()
    }
    (tmp_path / "specs.json").write_text(json.dumps(specs), encoding="utf-8")
    for name, (kw, heavy, level) in LATTICE_FITS.items():
        rows = pl.DataFrame({"y": _lattice_rows(heavy, level, kw["resolution"])})
        rows.write_parquet(tmp_path / f"{name}.rows.parquet")
    python = str(compare.released_python("2.3.0"))
    subprocess.run([python, "-I", "-c", LATTICE_PROBE, str(tmp_path), str(saved_at)], check=True)
    wrong = {}
    for name, (_, _, level) in LATTICE_FITS.items():
        rows = pl.read_parquet(tmp_path / f"{name}.rows.parquet").slice(saved_at)
        got = rp.ModelBank.load(tmp_path / f"{name}.state").fit_predict(rows).unnest("m")
        want = pl.read_parquet(tmp_path / f"{name}.out.parquet").unnest("m")
        checked = 0
        for field, theirs in _floats(want).items():
            mine = _floats(got)[field]
            assert (np.isnan(mine) == np.isnan(theirs)).all(), (name, field)
            # A location is read from its level, or 1e-7 of it says nothing.
            size = np.maximum(1.0, np.abs(theirs - (level if field == "loc_y" else 0.0)))
            gap = np.nanmax(np.abs(mine - theirs) / size, initial=0.0)
            checked += np.isfinite(theirs).sum()
            if not gap <= (1e-6 if field.startswith("log_score") else 1e-7):
                wrong[name, field] = f"{gap:.1e}"
        assert checked > 1000, name
    assert not wrong, wrong


#: The first release with the online wrappers (`online_bagging_*`,
#: `online_boosting_classifier`).
WRAPPED_SINCE = "2.3.0"
WRAPPED = [v for v in RELEASES if _version(v) >= _version(WRAPPED_SINCE)]

#: A wrapper's bases, each with the settings its form of state turns on.
TREE_BASES = ("amrules", "hoeffding_tree", "hat", "sgt")
REGRESSOR_BASES: dict[str, dict] = {
    "ewridge": {"type": "ewridge"},
    "rls": {"type": "rls"},
    "lasso": {"type": "lasso", "penalties": [0.01]},
    "ftrl": {"type": "ftrl", "loss": "squared"},
    "pa": {"type": "pa"},
    "krls": {"type": "krls"},
    "isotonic": {"type": "isotonic"},
    "amrules": {"type": "amrules"},
    "hoeffding_tree": {"type": "hoeffding_tree_regressor"},
    "hat": {"type": "hat_regressor"},
    "sgt": {"type": "sgt_regressor"},
    "sgd": {"type": "sgd", "learning_rate": 0.01},
    "sgd_huber": {"type": "sgd", "learning_rate": 0.01, "loss": "huber"},
    "glm_poisson": {"type": "glm", "family": "poisson"},
    "glm_gamma": {"type": "glm", "family": "gamma"},
    "huber": {"type": "huber"},
    "huber_rms": {"type": "huber", "huber_scale": "rms"},
    "huber_no_refit": {"type": "huber", "huber_refit_rows": 0},
    "huber_refit_100": {"type": "huber", "huber_refit_rows": 100},
    "quantile": {"type": "quantile", "quantile": 0.9},
    "quantile_no_refit": {"type": "quantile", "quantile": 0.5, "quantile_refit_rows": 0},
    "quantile_refit_100": {"type": "quantile", "quantile": 0.5, "quantile_refit_rows": 100},
    "expectile": {"type": "expectile", "expectile": 0.9},
    "expectile_refit_100": {"type": "expectile", "expectile": 0.3, "refit_rows": 100},
}
CLASSIFIER_BASES: dict[str, dict] = {
    "ew_class": {"type": "ew_class", "precision_prior": 1e-3},
    "hoeffding_tree": {"type": "hoeffding_tree_classifier"},
    "hat": {"type": "hat_classifier"},
    "sgt": {"type": "sgt_classifier"},
    "sgd": {"type": "sgd", "loss": "logistic", "learning_rate": 0.1},
    "ftrl": {"type": "ftrl", "loss": "logistic"},
    "glm": {"type": "glm", "family": "binomial"},
    "glm_refit_100": {"type": "glm", "family": "binomial", "refit_rows": 100},
}
#: The rows a wrapper is saved after: its first; while its members' first rows
#: wait for a refit; about a refit's own row; and long past it.
WRAPPED_CUTS = (1, 30, 99, 200, 700)
WRAPPED_ON = 60


def _wrapped_specs() -> dict[str, dict]:
    """Each wrapper over each base, at the default cap, and with three members
    at the least cap the release takes (``"least"``). ``n_models`` is the
    default but where the default cap holds no ten refits of 100 rows."""
    out: dict[str, dict] = {}
    forms = [("online_bagging_regressor", b, kw) for b, kw in REGRESSOR_BASES.items()]
    for builder in ("online_bagging_classifier", "online_boosting_classifier"):
        forms += [(builder, b, kw) for b, kw in CLASSIFIER_BASES.items()]
    for builder, name, base in forms:
        kw: dict = {"base": base, "features": ["x0"] if name == "isotonic" else ["x0", "x1", "x2"]}
        if builder == "online_bagging_regressor":
            kw["targets"] = [{"glm_poisson": "count", "glm_gamma": "size"}.get(name, "y")]
        else:
            kw |= {"label": "label", "classes": ["down", "up"]}
        if name not in TREE_BASES:
            kw["half_life"] = 80.0
        if name.endswith("_100"):
            kw["n_models"] = 5
        out[f"{builder} {name}"] = {"builder": builder, "kw": kw, "least": False}
        # An isotonic fit at the least cap its first row takes is refused its
        # next distinct value, by the release as by this build; and a wrapper
        # over `sgd` takes a cap only under `loss="huber"`.
        if name not in ("isotonic", "sgd"):
            least = {"builder": builder, "kw": kw | {"n_models": 3}, "least": True}
            out[f"{builder} {name}, least cap"] = least
    return out


#: Run under the release: each spec fitted in one run, saved at each cut, and
#: every row's output kept.
WRAPPED_PROBE = """
import json, sys
import polars as pl
from rheon import polars as rp

folder, cuts = sys.argv[1], json.loads(sys.argv[2])
rows = pl.read_parquet(f"{folder}/rows.parquet")

def bank(case, cap):
    kw = case["kw"] if cap is None else case["kw"] | {"max_state_bytes": cap}
    return rp.ModelBank([getattr(rp.spec, case["builder"])("m", **kw)])

def takes(case, cap):
    try:
        bank(case, cap).fit_predict(rows.head(1))
    except ValueError:
        return False
    return True

def least(case):
    low, high = 1, 2**20
    assert takes(case, high), case
    while high - low > 1:
        mid = (low + high) // 2
        low, high = (low, mid) if takes(case, mid) else (mid, high)
    return high

for i, case in enumerate(json.load(open(f"{folder}/cases.json")).values()):
    b = bank(case, least(case) if case["least"] else None)
    at, parts = 0, []
    for cut in cuts:
        parts.append(b.fit_predict(rows[at:cut]))
        b.save(f"{folder}/{i}-{cut}.state")
        at = cut
    parts.append(b.fit_predict(rows[at:]))
    pl.concat(parts).select("m").write_parquet(f"{folder}/{i}.out.parquet")
"""


@pytest.mark.parametrize("version", WRAPPED)
def test_a_released_wrapper_loads_at_any_row_and_goes_on(version, tmp_path):
    """A wrapper a release saved, over each base, at its first row, while its
    members wait for their refit, and long after, at the default cap and at
    the least the release takes: each file loads, goes on to the bit as the
    release's own unbroken run did, and what it saves loads back the same
    with no cap to raise.

    The workload above saves each spec once, after 200 rows, and wraps trees
    and `ew_class`, which hold no rows for a refit. A base that does is given
    all its share of the cap for them, so a field added to its saved form is
    past the cap until the refit frees the rows: 2.4.0 called 2.3.0's files of
    a bagged `quantile` damaged, and no released file here was one."""
    if not _online():
        pytest.skip("offline: the released wheel cannot be downloaded")
    rng = np.random.default_rng(3)
    n = max(WRAPPED_CUTS) + WRAPPED_ON
    x = rng.standard_normal((n, 3))
    y = 1.0 + x @ [1.0, 2.0, -1.0] + rng.standard_t(3, n)
    rows = pl.DataFrame(
        {f"x{i}": x[:, i] for i in range(3)}
        | {
            "y": y,
            "count": rng.poisson(np.exp(0.3 * x[:, 0] + 0.2)).astype(float),
            "size": np.exp(0.2 * x[:, 0]) * rng.gamma(3.0, 1.0, n),
            "label": np.where(y + rng.standard_normal(n) > 1.0, "up", "down"),
        }
    )
    rows.write_parquet(tmp_path / "rows.parquet")
    cases = _wrapped_specs()
    (tmp_path / "cases.json").write_text(json.dumps(cases), encoding="utf-8")
    cuts = json.dumps(WRAPPED_CUTS)
    python = str(compare.released_python(version))
    subprocess.run([python, "-I", "-c", WRAPPED_PROBE, str(tmp_path), cuts], check=True)
    wrong = {}
    for i, case in enumerate(cases):
        want = pl.read_parquet(tmp_path / f"{i}.out.parquet")
        for cut in WRAPPED_CUTS:
            try:
                bank = rp.ModelBank.load(tmp_path / f"{i}-{cut}.state")
            except ValueError as e:
                wrong[case, cut] = str(e)
                continue
            saved = bank.save_bytes()
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                again = rp.ModelBank.load_bytes(saved)
            assert again.save_bytes() == saved, (case, cut)
            got = bank.fit_predict(rows[cut : cut + WRAPPED_ON]).select("m")
            gap = _worst_gap(got, want[cut : cut + WRAPPED_ON])
            if gap != 0.0:
                wrong[case, cut] = f"{gap:.1e}"
    assert not wrong, wrong


#: The notices a 2.4.0 file of `PINNED_TOGETHER` gives: the spec, and words of
#: one notice. Each is given once, and nothing else of these settings is.
PINNED_TOGETHER_SAID = [
    *(("tube", key) for key in ("eps_outlier_threshold", "start_outlier_threshold")),
    ("tube", "judging the features alone"),
    ("level", "start_outlier_threshold"),
    ("pa", "eps_outlier_threshold"),
    *(("breaks", key) for key in ("max_break_date_error", "warm_outlier_threshold")),
    *(("full", key) for key in ("max_break_date_error", "warm_outlier_threshold")),
    ("full", "the full covariance's prior"),
]

#: Run under the release: a grouped bank of every kind whose rules schema 78
#: moved, saved after its first rows, and the rows it gives after the save.
PINNED_TOGETHER_PROBE = """
import json, sys
import polars as pl
from rheon import polars as rp

folder, cut = sys.argv[1], int(sys.argv[2])
rows = pl.read_parquet(f"{folder}/rows.parquet")
x = {"features": ["x0", "x1"], "group": "g"}
fit = x | {"targets": ["y"], "half_life": 40.0}
step = {"learning_rate": 0.05, "schedule": "constant"}
s = rp.spec
specs = [
    s.sgd("tube", loss="epsilon_insensitive", eps=0.1, outlier_threshold=5.0, **step, **fit),
    s.sgd("level", loss="quantile", quantile=0.9, **step, **fit),
    s.pa("pa", eps=0.1, **fit),
    s.bocpd("breaks", prune_below=0.01, **x),
    s.bocpd("full", covariance_type="full", prune_below=0.01, **x),
]
json.dump(specs, open(f"{folder}/specs.json", "w"))
bank = rp.ModelBank(specs)
bank.fit_predict(rows[:cut])
bank.save(f"{folder}/bank.state")
bank.fit_predict(rows[cut:]).write_parquet(f"{folder}/out.parquet")
"""


def test_a_2_4_0_bank_of_every_moved_kind_goes_on_and_says_each_rule_once(tmp_path):
    """One 2.4.0 file holds `sgd`, `pa` and `bocpd` together, the kinds whose
    defaults moved at schema 78. Loaded, each spec keeps its own release's
    rules: every row is the release's own to the bit, those of a group first
    met after the load included, and each rule kept is said once, by this bank
    and by the one loaded from what this build saves of it.

    The rows hold what the rules are about: a far target and a far feature
    among each group's first rows, and a break after the load. A new bank of
    the same specs gives other rows for every spec, so the test would see a
    rule that was not kept."""
    if not _online():
        pytest.skip("offline: the released wheel cannot be downloaded")
    rng = np.random.default_rng(78)
    n, cut = 900, 400
    # Groups 0 and 1 from the start, and group 2 from the load on.
    g = np.where(np.arange(n) < cut, np.arange(n) % 2, np.arange(n) % 3)
    within = np.array([int((g[:i] == k).sum()) for i, k in enumerate(g)])
    x = rng.standard_normal((n, 2))
    x[np.arange(n) >= 650] += 3.0
    y = 1.0 + x @ [1.0, -2.0] + 0.3 * rng.standard_normal(n)
    y[within == 5] = 1e4
    x[within == 7, 0] = 40.0
    rows = pl.DataFrame({"g": g, "x0": x[:, 0], "x1": x[:, 1], "y": y})
    rows.write_parquet(tmp_path / "rows.parquet")
    python = str(compare.released_python("2.4.0"))
    subprocess.run([python, "-I", "-c", PINNED_TOGETHER_PROBE, str(tmp_path), str(cut)], check=True)
    want = pl.read_parquet(tmp_path / "out.parquet")

    file = (tmp_path / "bank.state").read_bytes()
    for again in range(2):
        bank = rp.ModelBank.load_bytes(file)
        file = bank.save_bytes()
        # A bank says what its load kept at its first rows, and not again.
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            got = bank.fit_predict(rows[cut:])
            bank.fit_predict(rows.tail(1))
        assert got.equals(want, null_equal=True), again
        words = [str(w.message) for w in said]
        for name, key in PINNED_TOGETHER_SAID:
            given = [w for w in words if f'spec "{name}"' in w and key in w]
            assert len(given) == 1, (again, name, key, words)

    new = rp.ModelBank(json.loads((tmp_path / "specs.json").read_text(encoding="utf-8")))
    new.fit_predict(rows[:cut])
    got = new.fit_predict(rows[cut:])
    for name in ("tube", "level", "pa", "breaks", "full"):
        assert not got[name].equals(want[name], null_equal=True), name
