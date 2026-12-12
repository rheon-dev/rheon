"""Second opinions for the tree ensembles: river 0.26.1's bagging, leveraging
bagging, AdaBoost and BOLE on the same rows as rheon-core's wrappers.

The ensembles live in ``rheon-core`` alone, so the example
``crates/rheon-core/examples/ensemble_e1.rs`` runs them, one seed a stream,
and this module runs river on the same streams: SplitMix64 from ``618_001 +
seed`` draws the same rows in both. Each stream gives a log loss in each
library, so the difference is paired by stream and its standard error is
the spread of the per-stream differences, which removes the stream's own
difficulty from it (a third to a tenth of the unpaired one here).

Parity is asked only where the two libraries do the same thing: river's rule
for the trees (``merit_preprune=False``) and the leaves both libraries score
the same way, majority (``mc``) and naive Bayes (``nb``). Not parity, and
why:

- the adaptive leaf in the bags: river learns a row resampled ``k`` times as
  ``k`` calls, and its adaptive leaf scores copies 2 to ``k`` after copy 1
  was learned, where rheon scores the row once, before learning it;
- ``oza_boost`` with majority leaves: river gives a member worse than chance
  a vote of 1, rheon a vote of 0;
- ``bole`` with naive Bayes leaves: river's BOLE scales the Poisson rate by
  the rows seen over twice the member's correct weight, rheon by the member's
  own total; and ``bole`` with a drift detector, which river's has not.
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

import pytest
from river import ensemble, tree

from cargo_build import built_executable

TIER = "extended"
pytestmark = [pytest.mark.extended(reason="river's ensembles over 50 streams of 2000 rows")]

SEEDS = 50
MASK = (1 << 64) - 1


class SplitMix64:
    """The generator of the example's E1 stream, to the bit."""

    def __init__(self, seed: int) -> None:
        self.s = seed & MASK

    def next_u64(self) -> int:
        self.s = (self.s + 0x9E3779B97F4A7C15) & MASK
        z = self.s
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
        return z ^ (z >> 31)

    def next_u01(self) -> float:
        return (self.next_u64() >> 11) / float(1 << 53)


def river_model(wrapper: str, leaf: str, seed: int):  # noqa: ANN201 (river's types)
    base = tree.HoeffdingTreeClassifier(grace_period=50, delta=1e-4, leaf_prediction=leaf)
    if wrapper == "single":
        return base
    if wrapper == "oza_bag":
        return ensemble.BaggingClassifier(model=base, n_models=10, seed=seed)
    if wrapper == "lev_bag":
        return ensemble.LeveragingBaggingClassifier(model=base, n_models=10, w=6, seed=seed)
    if wrapper == "oza_boost":
        return ensemble.AdaBoostClassifier(model=base, n_models=10, seed=seed)
    assert wrapper == "bole"
    return ensemble.BOLEClassifier(model=base, n_models=10, seed=seed)


def river_log_loss(wrapper: str, leaf: str, seed: int) -> float:
    """River's mean log loss over rows 500 to 1999 of stream ``seed``, each
    row predicted before it is learned (the example's scoring, to the clip)."""
    rng = SplitMix64(618_001 + seed)
    m = river_model(wrapper, leaf, seed)
    ll = 0.0
    for i in range(2000):
        x = [rng.next_u01() * 2.0 - 1.0 for _ in range(4)]
        y = int(x[0] * x[1] + 0.6 * x[2] - 0.3 * x[3] > 0.0)
        if rng.next_u01() < 0.05:
            y = 1 - y
        xd = dict(enumerate(x))
        if i >= 500:
            py = m.predict_proba_one(xd).get(y)
            py = 0.5 if py is None or not math.isfinite(py) else min(max(py, 1e-15), 1 - 1e-15)
            ll -= math.log(py)
        m.learn_one(xd, y)
    return ll / 1500


@pytest.fixture(scope="module")
def ensemble_e1(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The example ``ensemble_e1``, built once a module."""
    return built_executable(tmp_path_factory, "rheon-core", "ensemble_e1", example=True)


def rheon_log_losses(exe: Path, lines: list[str]) -> dict[str, list[float]]:
    """Each configuration line's per-seed log losses from the example."""
    res = subprocess.run(
        [str(exe)],
        input="\n".join(lines) + "\n",
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    out: dict[str, list[float]] = {}
    for row in res.stdout.splitlines():
        key, values = row.split("\t")
        out[key] = [float(v) for v in values.split()]
    return out


def paired(xs: list[float], ys: list[float]) -> tuple[float, float]:
    """The mean of the per-stream differences ``xs - ys`` and its standard error."""
    d = [a - b for a, b in zip(xs, ys, strict=True)]
    n = len(d)
    m = sum(d) / n
    return m, math.sqrt(sum((v - m) ** 2 for v in d) / (n - 1) / n)


# (wrapper, leaf, drift detector): river's rule, the leaves both libraries
# score alike. The bands measured when this was written (mean difference,
# paired se): oza_bag nb +0.0007 (0.0006); lev_bag nb +0.0000 (0.0024) and
# mc +0.0002 (0.0022); oza_boost nb -0.0018 (0.0017); bole mc without its
# detector -0.0027 (0.0016).
PARITY = [
    ("oza_bag", "nb", False),
    ("lev_bag", "nb", False),
    ("lev_bag", "mc", False),
    ("oza_boost", "nb", False),
    ("bole", "mc", False),
]


def test_the_single_tree_is_rivers_under_rivers_rule(ensemble_e1: Path) -> None:
    """Under river's rule the single tree is river's to five places on every
    leaf: the same splits on the same rows, and the same leaf reads (river's
    adaptive leaf is the hard switch by correct weight there, and a lone tree
    learns each row once, so no copy is scored in-sample)."""
    leaves = ["mc", "nb", "nba"]
    ours = rheon_log_losses(ensemble_e1, [f"single {lf} 0 1e-4 0 {SEEDS}" for lf in leaves])
    for lf in leaves:
        theirs = [river_log_loss("single", lf, s) for s in range(SEEDS)]
        m, se = paired(ours[f"single {lf} 0 1e-4 0 {SEEDS}"], theirs)
        assert abs(m) <= 1e-4, f"single {lf}: rheon - river = {m:+.6f} (paired se {se:.6f})"


@pytest.mark.parametrize(("wrapper", "leaf", "drift"), PARITY)
def test_the_ensembles_are_rivers_within_three_paired_standard_errors(
    ensemble_e1: Path, wrapper: str, leaf: str, drift: bool
) -> None:
    """Under river's rule, on the leaves both libraries score alike, the
    ensemble's mean log loss is river's within three standard errors of the
    paired difference, either way. The wrappers draw their resampling counts
    from different generators (Philox here, numpy's there), so the members
    differ stream by stream and the difference is a noise of known size, not
    zero; a wrapper whose equations departed from the published ones
    (Oza and Russell's Poisson bagging, Bifet et al.'s leveraging, Oza's
    boosting rate, BOLE's ordering) moves the mean by many of its se."""
    key = f"{wrapper} {leaf} 0 1e-4 {int(drift)} {SEEDS}"
    ours = rheon_log_losses(ensemble_e1, [key])[key]
    theirs = [river_log_loss(wrapper, leaf, s) for s in range(SEEDS)]
    m, se = paired(ours, theirs)
    assert se > 0.0, key
    assert abs(m) <= 3.0 * se, f"{key}: rheon - river = {m:+.4f} (paired se {se:.4f})"
