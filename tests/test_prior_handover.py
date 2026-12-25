"""A child under ``prior_from`` has its parent's prior only where the parent serves.

The parent hands its coefficients down once its own noise gate is open. The
oracle folds the whole bank from the raw rows in numpy: the pooled fit, its
gate, and each group's fit toward the parent's coefficients or, while the
parent's gate is shut, on its own rows alone.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import polars as pl
import pytest

import rheon.polars as rp

TIER = "essential"

RIDGE = 1e-3
GROUPS = 8


def _fit(
    z: np.ndarray, y: np.ndarray, w: np.ndarray, tau: float = 0.0, prior: Any = 0.0
) -> tuple[np.ndarray, float, float]:
    """The ridge fit of rows ``z`` at weights ``w``, toward ``prior`` with ``tau`` rows.

    Returns the coefficients, the effective degrees of freedom and Kish's size.
    """
    p = z.shape[1]
    gram = (z.T * w) @ z
    slopes = np.r_[0.0, np.ones(p - 1)]
    system = gram + np.diag(w.sum() * RIDGE * slopes + tau)
    beta = np.linalg.solve(system, z.T @ (w * y) + tau * prior)
    edf = float(np.trace(np.linalg.solve(system, gram)))
    return beta, edf, float(w.sum() ** 2 / (w * w).sum())


def _ratio(edf: float, kish: float, has_prior: bool) -> float:
    """The noise gate's ratio of a fit: under a prior the rows fitted, else a row not seen."""
    if has_prior:
        return float(np.sqrt(1.0 + edf / kish))
    spare = kish - edf - 1.0
    return float(np.sqrt(1.0 + edf / spare)) if spare > 0.0 else np.inf


def _stream(seed: int, k: int, ticks: int, spread: float) -> dict[str, np.ndarray]:
    """A row of every group a tick: coefficients ``spread`` around pooled ones, unit noise."""
    r = np.random.default_rng(seed)
    beta = 0.5 * r.standard_normal(k + 1) + spread * r.standard_normal((GROUPS, k + 1))
    g = np.tile(np.arange(GROUPS), ticks)
    z = np.column_stack([np.ones(len(g)), r.standard_normal((len(g), k))])
    mean = np.einsum("ij,ij->i", z, beta[g])
    w = np.exp(r.uniform(-1.0, 1.0, len(g)))
    t = np.repeat(np.arange(ticks, dtype=float), GROUPS)
    return {"g": g, "t": t, "z": z, "y": mean + r.standard_normal(len(g)), "w": w, "mean": mean}


def _fold(
    s: dict[str, np.ndarray], half_life: float, tau: float, limit: float
) -> dict[str, np.ndarray]:
    """Each row's child prediction under the parent's gate at ``limit``, and what goes into it.

    ``ungated`` is the child of a parent that hands down whatever it has fitted.
    """
    n, p = s["z"].shape
    out = {f: np.full(n, np.nan) for f in ("child", "ungated")}
    out["open"] = np.zeros(n, bool)

    def rows_at(rows: np.ndarray, i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            s["z"][rows],
            s["y"][rows],
            s["w"][rows] * 0.5 ** ((s["t"][i] - s["t"][rows]) / half_life),
        )

    # The parent after its first i rows, and whether it would serve row i.
    parents: list[tuple[np.ndarray | None, bool]] = []
    for i in range(n):
        z, y, w = rows_at(np.arange(i), i)
        # The first solve waits for a row a coefficient.
        solved = i > 0 and parents[-1][0] is not None
        if not solved and (i == 0 or w.sum() ** 2 / (w * w).sum() < p):
            parents.append((None, False))
            continue
        beta, edf, kish = _fit(z, y, w)
        ratio = _ratio(edf, kish, has_prior=False)
        # An infinite limit is no gate.
        parents.append((beta, bool(ratio < limit or np.isinf(limit))))
    for i in range(n):
        own = np.flatnonzero(s["g"][:i] == s["g"][i])
        # A group's first row reads the parent as it stands; a later one, the
        # parent as it stood after the group's last row.
        prior, is_open = parents[own[-1] + 1 if len(own) else i]
        out["open"][i] = is_open
        for name, has in (("child", is_open), ("ungated", prior is not None)):
            if len(own) == 0:
                if has:
                    out[name][i] = s["z"][i] @ prior
                continue
            z, y, w = rows_at(own, i)
            if has:
                unit = w.sum() / (0.5 ** ((s["t"][i] - s["t"][own]) / half_life)).sum()
                beta, edf, kish = _fit(z, y, w, tau * unit, prior)
            elif w.sum() ** 2 / (w * w).sum() >= p:
                beta, edf, kish = _fit(z, y, w)
            else:
                continue
            if _ratio(edf, kish, has_prior=bool(has)) < np.sqrt(2.0):
                out[name][i] = s["z"][i] @ beta
    return out


def _bank(
    s: dict[str, np.ndarray], half_life: float, tau: float, limit: float
) -> dict[str, np.ndarray]:
    k = s["z"].shape[1] - 1
    x = [f"x{i}" for i in range(k)]
    df = pl.DataFrame({c: s[c] for c in "gtyw"} | {c: s["z"][:, i + 1] for i, c in enumerate(x)})
    base: dict[str, Any] = {
        "targets": ["y"],
        "features": x,
        "clock": "t",
        "gap_cap": 1e6,
        "half_life": half_life,
        "weight": "w",
        "ridge": RIDGE,
        "solve_every": 0.0,
        "max_rows_between_solves": 1,
    }
    bank = rp.ModelBank(
        [
            rp.spec.ewridge("parent", **base, max_error_inflation=limit),
            rp.spec.ewridge("child", **base, group="g", prior_from="parent", prior_weight=tau),
        ]
    )
    out = bank.fit_predict(df)
    return {
        c: out[c].struct.field("pred_y").cast(pl.Float64).fill_null(np.nan).to_numpy()
        for c in ("parent", "child")
    }


@pytest.mark.parametrize("limit", [1.2, np.sqrt(2.0), np.inf])
@pytest.mark.parametrize(
    ("k", "half_life", "tau", "spread"), [(12, 100.0, 1.0, 1.0), (4, 3.0, 5.0, 0.3)]
)
def test_the_child_is_the_fold_of_its_parents_gate(
    k: int, half_life: float, tau: float, spread: float, limit: float
) -> None:
    """Every row's prediction and null, on both sides of the handover and of the gate."""
    s = _stream(888, k, 30, spread)
    want, got = _fold(s, half_life, tau, limit), _bank(s, half_life, tau, limit)
    np.testing.assert_array_equal(np.isfinite(got["child"]), np.isfinite(want["child"]))
    np.testing.assert_allclose(got["child"], want["child"], rtol=1e-7, atol=1e-7)
    handed = want["open"].sum()
    assert 0 < handed < len(want["open"])
    if np.isfinite(limit):
        assert np.isfinite(want["ungated"]).sum() > np.isfinite(want["child"]).sum()


def _by_hand(n: int, k: int, share: float | None, seed: int) -> dict[str, np.ndarray]:
    """``n`` rows, one a tick, near a pooled fit: in turn over two groups, or ``share`` in one."""
    r = np.random.default_rng(seed)
    g = np.arange(n) % 2 if share is None else np.where(r.random(n) < share, 0, r.integers(1, 5, n))
    beta = 0.5 * r.standard_normal(k + 1) + 0.3 * r.standard_normal((5, k + 1))
    z = np.column_stack([np.ones(n), r.standard_normal((n, k))])
    mean = np.einsum("ij,ij->i", z, beta[g])
    w = np.exp(r.uniform(-0.5, 0.5, n))
    y = mean + r.standard_normal(n)
    return {"g": g, "t": np.arange(n, dtype=float), "z": z, "y": y, "w": w, "mean": mean}


@pytest.mark.parametrize("half_life", [np.inf, 20.0])
@pytest.mark.parametrize("share", [None, 0.8])
def test_a_child_with_no_prior_is_the_same_spec_alone(
    share: float | None, half_life: float
) -> None:
    """On a row with no prior: the lone spec's prediction to the bit, and its null.

    Where one group holds most of its parent's rows, its own fit has nearly as
    many rows as the pooled one, whose gate is shut. Judged as a fit under a
    prior it was served from the first row a coefficient, at hundreds of times
    the noise.
    """
    error, nulls = [], 0
    for seed in range(12):
        for k in (2, 4, 12):
            s = _by_hand(8 * (k + 1), k, share, 100 * seed + k)
            # One row far heavier than the rest shuts the parent again.
            s["w"][6 * (k + 1)] *= 60.0
            x = [f"x{i}" for i in range(k)]
            cols = {c: s[c] for c in "gtyw"} | {c: s["z"][:, i + 1] for i, c in enumerate(x)}
            base: dict[str, Any] = {
                "targets": ["y"],
                "features": x,
                "clock": "t",
                "gap_cap": 1e6,
                "half_life": half_life,
                "weight": "w",
                "solve_every": 0.0,
                "max_rows_between_solves": 1,
            }
            toward: dict[str, Any] = {"group": "g", "prior_weight": 3.0}
            bank = rp.ModelBank(
                [
                    rp.spec.ewridge("parent", **base),
                    rp.spec.ewridge("lone", **base, group="g"),
                    rp.spec.ewridge("child", **base, **toward, prior_from="parent"),
                ]
            )
            out = bank.fit_predict(pl.DataFrame(cols))
            parent, lone, child = (
                out[c].struct.field("pred_y").cast(pl.Float64).fill_null(np.nan).to_numpy()
                for c in ("parent", "lone", "child")
            )
            n, last, bare = len(child), {}, np.zeros(len(child), bool)
            for i, g in enumerate(s["g"]):
                # The prior came with the group's last row, by the fit the
                # parent reads the row after that one by.
                at = last.get(g, i - 1) + 1
                bare[i] = np.isnan(parent[at])
                last[g] = i
            assert bare.any() and not bare.all(), n
            np.testing.assert_array_equal(child[bare], lone[bare])
            reasons = out["child"].struct.field("withheld_reason").cast(pl.String).to_numpy()
            assert (reasons[bare & np.isnan(child)] == "above_max_error_inflation").all()
            nulls += int((bare & np.isnan(child)).sum())
            error.extend(((child - s["mean"]) ** 2)[bare & np.isfinite(child)])
    assert nulls > 0 and len(error) > 20
    assert np.mean(error) < 1.0


def test_the_rows_no_longer_served_were_the_parents_estimation_error() -> None:
    """The rows a shut parent's coefficients served, against the true mean in noise variances.

    Over eight streams of twelve features, the groups far from their parent:
    ten times the noise and more, and several times that of the rows still
    served.
    """
    before, after = [], []
    for seed in range(8):
        s = _stream(seed, 12, 20, 1.0)
        old = _fold(s, 100.0, 1.0, np.sqrt(2.0))["ungated"]
        new = _bank(s, 100.0, 1.0, np.sqrt(2.0))["child"]
        error = (old - s["mean"]) ** 2
        lost = np.isfinite(old) & ~np.isfinite(new)
        before.extend(error[lost])
        after.extend(((new - s["mean"]) ** 2)[np.isfinite(new)])
        # Where both serve, the prediction is the one it was.
        both = np.isfinite(old) & np.isfinite(new)
        np.testing.assert_allclose(new[both], old[both], rtol=1e-7, atol=1e-7)
    assert len(before) > 50
    assert np.mean(before) > max(10.0, 3.0 * np.mean(after))
