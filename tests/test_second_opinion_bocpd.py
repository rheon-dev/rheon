"""``bocpd``'s pruned run-length posterior against the whole one that
``bayesian_changepoint_detection`` computes.

Every other ``bocpd`` oracle turns pruning off (``prune_below = 0``,
``max_run`` past the stream), but a user runs the defaults, ``prune_below =
1e-6``, ``max_break_date_error = 0.5`` and ``max_run = 10,000``. Here the model
runs at them, and with ``max_break_date_error = inf``, which drops runs by
``prune_below`` alone, and the package -- Adams and MacKay's recursion with nothing pruned, at the
normal-inverse-gamma prior ``"diag"`` is at one feature -- gives the
posterior that pruning approximates.

**By ``prune_below`` alone** (``inf``), pruning drops whole runs, so what it
keeps is the package's posterior up to one known factor. Write ``L_c(r)`` for
the model's joint over run length ``r`` after ``c`` rows (its state keeps it
unnormalised, as the log joint ``P(r_c = r, x_1..c)``), ``J_c(r)`` for the
package's, and ``Z_c`` for the package's evidence ``P(x_1..c)``. A run of
``r >= 1`` rows grows from the empty run of ``c - r`` rows before by the same
factors on both sides, so a kept run is the package's run scaled by what its
birth kept:

    L_c(r) / J_c(r) = L_{c-r}(0) / J_{c-r}(0)

and the empty run is born of the whole posterior, ``L_c(0) = H |L_{c-1}|
exp(loglik_c)``. That identity holds for every kept run on every row; a run
whose statistics were moved to another run's place by a drop, or a drop of
the empty run, breaks it.

Every factor ``rho_s = L_s(0) / J_s(0)`` follows from the mass pruned:
the empty run is born of the whole posterior on both sides, so ``ln rho_s``
is ``ln(|L_{s-1}| / Z_{s-1}) + loglik_s - loglik*_s``, and

    |L_c| / Z_c = prod_s (1 - delta_s) exp(loglik_s - loglik*_s)

``delta_s`` the share of row ``s``'s posterior the prune dropped, each
dropped run under ``prune_below`` (so ``delta_s <= prune_below`` times the
runs dropped), ``loglik_s`` the model's row log predictive and
``loglik*_s`` the package's. Every kept entry is then at most ``kappa_c``
times the package's, ``kappa_c`` the largest ``rho`` of a kept run's birth,
and for nonnegative vectors ``a <= kappa b`` the total-variation distance
of their normalisations is at most ``1 - |a| / (kappa |b|)``. That is the
bound: ``p_change``, the posterior probability of ``r <= 1``, is within it
of the package's, and the posterior's mode, which dates the run's start
(``run_mode``), is the package's wherever the package's mode leads the next
run length by more than twice it. The bound is loose where the package
keeps much of its mass on lineages the prune cut (it reaches 1 on one of
the fifty streams, whose ``p_change`` moved 2.5e-5); it is a bound, not an
estimate.

**At a tolerance** a dropped run's mass goes to the next younger run kept, and
grows from there by that run's predictive. So a kept run's joint is the sum
over the rows it stands for: of each such birth, its mass grown under its own
run until that was dropped and under the runs that took it in after. That sum
is taken here with the package's densities alone, row by row (``replay``),
from the model's kept lengths and nothing else of it. Of it, the part that was
never handed on is the package's posterior with lineages cut, as above, and
the rest is what the folds added, ``E_c``. So the distance to the package's
posterior is at most ``|E_c| / |L_c|`` and the bound above of the first part,
together. The lengths kept are held to the rule: those dropped are under
``prune_below`` of the mass and their neighbours within the tolerance.

``max_run`` is not a truncation: the runs that reach ``max_run - 1`` rows
fold into one, which then forgets as an exponentially weighted run, so its
predictive is no run's in the package and no bound from dropped mass holds
past it. What the fold must leave alone is held: every run below the cap,
by the identity above. At the default ``max_run`` the fold first acts after
9,999 rows of one regime; it is held at a cap of 30, where it acts on every
row once a regime is that long.

The robust emission (``robust_beta``) has no third-party implementation. It
weighs each row by ``(pi(x) / pi(mode))^beta`` under each run, in the
message the row passes and in what the run learns. Knoblauch, Jewson and
Damoulas' (2018) robust BOCPD, the nearest published method, is another
posterior: generalised Bayes under the beta-divergence loss ``-f(x)^beta /
beta + integral f^(1 + beta) / (1 + beta)``, whose parameter posterior is
not conjugate and which they approximate variationally, so it cannot hold
this one. The last test holds the robust emission to its own definition,
written from the model's documentation, with scipy's Student-t density in
place of the model's.
"""

from __future__ import annotations

import functools
import json
import math
import sys
from typing import Any

import bayesian_changepoint_detection.online_changepoint_detection as bcd
import numpy as np
import polars as pl
import pytest
from scipy.special import logsumexp
from scipy.stats import t as student_t

import ledger
from rheon import polars as rp

TIER = "mixed"

SEEDS = range(50)

#: The default ``prune_below`` the model runs at, read by the bound.
PRUNE_BELOW = 1e-6

#: The prior: the default hazard, the package's ``StudentT(alpha =
#: nu0/2, beta = covariance_prior/2, kappa = mean_precision_prior, mu =
#: mean_prior)`` at the default ``degrees_of_freedom_prior`` 3.
HAZARD = 250.0
KAPPA0 = 1.0
PSI0 = 1.0
NU0 = 3.0

#: The identity's error in nats, one log joint against the package's,
#: whose magnitude grows with the rows (about 1.4 a row). Measured
#: 2026-11-04 over ``SEEDS`` (aarch64, macOS): the worst 1.16e-11 at 600
#: rows. Each side sums ``n`` row log predictives, each rounded to a few
#: ulps of a number near 1, and the package normalises each column, so the
#: error grows with ``n u``; the bound leaves about ten times the worst.
IDENTITY_TOL = 1e-10

#: ``p_change`` against the package beyond the bound, absolute:
#: ``TestBocpdAtALevel``'s round-off at level 0.
P_TOL = 1e-9


def stream(seed: int, n: int = 600) -> np.ndarray:
    """Four mean shifts of 1.5 to 4 noise standard deviations at random rows:
    each collapses the posterior, which is where the prune drops the most."""
    rng = np.random.default_rng(seed)
    level = np.zeros(n)
    for cut in np.sort(rng.choice(np.arange(30, n - 30), 4, replace=False)):
        level[cut:] += rng.choice([-1.0, 1.0]) * rng.uniform(1.5, 4.0)
    return level + rng.normal(0.0, 1.0, n)


def spec(**kw: Any) -> dict[str, Any]:
    return rp.spec.bocpd(
        "b",
        features=["x"],
        hazard_rows=HAZARD,
        covariance_type="diag",
        mean_prior=[0.0],
        mean_precision_prior=KAPPA0,
        covariance_prior=[PSI0],
        min_weight=0.0,
        **kw,
    )


def model_run(x: np.ndarray, **kw: Any) -> tuple[pl.DataFrame, list[dict[int, float]]]:
    """The model's rows, and after each its log joint over the kept run
    lengths, read from the state the bank writes as JSON (the model emits
    the posterior's mode and mean only)."""
    bank = rp.ModelBank([spec(**kw)])
    outs, joints = [], []
    for v in x:
        outs.append(bank.fit_predict(pl.DataFrame({"x": [v]})).unnest("b"))
        state = json.loads(bank.write_json())["states"][0][0][1]
        model = state["models"][0]["model"]["Bocpd"]
        joints.append(
            {int(run["len"]): lj for run, lj in zip(model["runs"], model["logjoint"], strict=True)}
        )
    return pl.concat(outs), joints


ledger.guard(
    "bocpd_pruning",
    lambda: [
        rp.ModelBank([spec(max_break_date_error=math.inf)]).fit_predict(
            pl.DataFrame({"x": stream(s)})
        )
        for s in range(10)
    ],
    oracles=["bayesian-changepoint-detection"],
    bits=52,
)

ledger.guard(
    "bocpd_spaced",
    lambda: [rp.ModelBank([spec()]).fit_predict(pl.DataFrame({"x": stream(s)})) for s in range(10)],
    oracles=["bayesian-changepoint-detection"],
    bits=52,
)


class Recording(bcd.StudentT):
    """The package's model, keeping each row's predictive densities, which
    its recursion uses and does not return."""

    def __init__(self, *args: float) -> None:
        super().__init__(*args)
        self.densities: list[np.ndarray] = []

    def pdf(self, data: float) -> np.ndarray:
        p = super().pdf(data)
        self.densities.append(p)
        return p


def package_run(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The package's posterior ``R[r, c]`` after ``c`` rows, its log evidence
    ``ln Z_c`` (``ln Z_0 = 0``), and each row's log predictive."""
    model = Recording(NU0 / 2.0, PSI0 / 2.0, KAPPA0, 0.0)
    r, _ = bcd.online_changepoint_detection(
        x, functools.partial(bcd.constant_hazard, HAZARD), model
    )
    loglik = np.log([r[: c + 1, c] @ model.densities[c] for c in range(len(x))])
    return r, np.concatenate([[0.0], np.cumsum(loglik)]), loglik


def kept_shares(
    delta: np.ndarray, loglik: np.ndarray, loglik_pkg: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """From the dropped shares and the two predictives: ``ln(|L_c| / Z_c)``,
    the share of the package's evidence the model keeps after ``c`` rows
    (index 0 before any row), and ``ln rho_c = ln(L_c(0) / J_c(0))``, the
    share its empty run after ``c`` rows keeps. The empty run is born of the
    whole posterior on both sides, ``H |L_{c-1}| exp(loglik_c)`` against ``H
    Z_{c-1} exp(loglik*_c)``, so ``ln rho_c`` is the share after ``c - 1``
    rows plus ``loglik_c - loglik*_c``; the prune then keeps ``1 - delta_c``
    of the model's."""
    before = np.concatenate([[0.0], np.cumsum(np.log1p(-delta[:-1]) + (loglik - loglik_pkg)[:-1])])
    rho = np.concatenate([[0.0], before + loglik - loglik_pkg])
    whole = np.concatenate([[0.0], before + loglik - loglik_pkg + np.log1p(-delta)])
    return whole, rho


def identity_error(
    joints: list[dict[int, float]],
    r: np.ndarray,
    log_z: np.ndarray,
    rho: np.ndarray,
    below: int | None = None,
) -> float:
    """The worst ``|ln L_c(r) - ln J_c(r) - ln rho_{c-r}|`` over every kept
    run (shorter than ``below`` where given)."""
    worst = 0.0
    for c, joint in enumerate(joints, start=1):
        for length, lj in joint.items():
            if below is not None and length >= below:
                continue
            g = lj - np.log(r[length, c]) - log_z[c]
            worst = max(worst, abs(g - rho[c - length]))
    return worst


def dropped_shares(
    out: pl.DataFrame, joints: list[dict[int, float]]
) -> tuple[np.ndarray, np.ndarray]:
    """The share of each row's posterior the prune dropped -- the joint after
    the row against the one before its prune, ``|L_{c-1}| exp(loglik_c)`` --
    and how many runs it dropped."""
    total = np.array([logsumexp(list(j.values())) for j in joints])
    kept = total - np.concatenate([[0.0], total[:-1]]) - out["loglik"].to_numpy()
    runs = np.array([len(j) for j in joints])
    return -np.expm1(kept), np.concatenate([[1], runs[:-1]]) + 1 - runs


def pruning_check(seed: int) -> dict[str, float]:
    """The model pruning by ``prune_below`` alone against the package on one
    stream:
    the identity's error, the dropped shares against the rule, ``p_change``
    beyond the bound, and ``run_mode`` where the bound decides it."""
    x = stream(seed)
    n = len(x)
    out, joints = model_run(x, max_break_date_error=math.inf)
    r, log_z, loglik_pkg = package_run(x)
    delta, dropped = dropped_shares(out, joints)
    whole, rho = kept_shares(delta, out["loglik"].to_numpy(), loglik_pkg)
    # The bound after each row. Every kept run is at most kappa_c times the
    # package's, kappa_c the largest rho of a kept run's birth, so the
    # distance is at most 1 - |L_c| / (kappa_c Z_c). Against kappa_c, not 1:
    # a share lost long ago scales every later birth alike and moves no
    # posterior.
    kappa = np.array([max(rho[c - length] for length in j) for c, j in enumerate(joints, 1)])
    bound = np.maximum(-np.expm1(whole[1:] - kappa), 0.0)
    p_model = out["p_change"].to_numpy()
    p_pkg = r[0, 1:] + r[1, 1:]
    # run_mode is the mode before the row: R[:, t] and the bound after
    # t rows.
    top2 = np.sort(r[:, :n], axis=0)[-2:]
    before = np.concatenate([[0.0], bound[:-1]])
    decided = top2[1] - top2[0] > 2.0 * before + 2.0 * P_TOL
    modes = r[:, :n].argmax(axis=0)
    return {
        "identity": identity_error(joints, r, log_z, rho),
        "rule": float(np.max(delta - PRUNE_BELOW * dropped)),
        "least_delta": float(delta.min()),
        "dropped": float(dropped.sum()),
        "largest_bound": float(bound.max()),
        "p_excess": float(np.max(np.abs(p_model - p_pkg) - bound)),
        "p_moved": float(np.abs(p_model - p_pkg).max()),
        "decided": float(decided.sum() / n),
        "mode_misses": float((out["run_mode"].to_numpy()[decided] != modes[decided]).sum()),
    }


def assert_pruning(m: dict[str, float]) -> None:
    # Evidence the prune binds: runs dropped, and p_change moved off the
    # package's by more than round-off.
    assert m["dropped"] > 100 and m["p_moved"] > 1e-8, m
    assert m["identity"] <= IDENTITY_TOL, m
    # Each dropped run held under prune_below: the shares by the rule, to the
    # round-off of a difference of two log-sums near 1.4 n.
    assert m["rule"] <= 1e-11 and m["least_delta"] >= -1e-11, m
    assert m["p_excess"] <= P_TOL, m
    assert m["decided"] >= 0.5 and m["mode_misses"] == 0, m


class TestPruningByMassAloneIsThePackagesPosterior:
    """At the default ``prune_below`` and ``max_run``, and no tolerance, the
    kept runs are the
    package's up to their births' kept shares, and ``p_change`` and
    ``run_mode`` are within the bound the dropped mass gives."""

    def test_one_seed(self):
        m = pruning_check(0)
        print({k: f"{v:.3g}" for k, v in m.items()})
        assert_pruning(m)

    @pytest.mark.oracle_grid(reason="50 seeds of 600 rows, the state read after every row")
    def test_fifty_seeds(self):
        rows = [pruning_check(s) for s in SEEDS]
        for key in rows[0]:
            values = [r[key] for r in rows]
            print(f"{key}: worst {max(values):.3g}, least {min(values):.3g}")
        ledger.record("bocpd_pruning", "identity_nats", [r["identity"] for r in rows], floor=2e-11)
        ledger.record("bocpd_pruning", "mode_misses", [r["mode_misses"] for r in rows], exact=True)
        for m in rows:
            assert_pruning(m)


#: The default ``max_break_date_error``.
TOL = 0.5


def replay(
    joints: list[dict[int, float]], r: np.ndarray, densities: list[np.ndarray], tol: float
) -> tuple[list[dict[int, float]], np.ndarray, np.ndarray, int]:
    """The model's joint after each row by its definition, from the package's
    densities and the lengths the model kept: the log joint, the log mass of
    the lineages never cut, their largest kept share against the package's
    (``kappa``), and the runs dropped. Each row's kept lengths are held to the
    rule as they are read."""
    h = 1.0 / HAZARD
    whole, uncut = {0: 0.0}, {0: 0.0}
    out, kept_mass, kappas, dropped = [], [], [], 0
    log_z = 0.0
    for c, joint in enumerate(joints):
        density = np.log(densities[c])
        z_before = log_z
        log_z += float(logsumexp(density, b=r[: c + 1, c]))

        def grown(m: dict[int, float], density: np.ndarray = density) -> dict[int, float]:
            on = {k: v + density[k] for k, v in m.items()}
            new = {k + 1: v + math.log1p(-h) for k, v in on.items()}
            new[0] = math.log(h) + float(logsumexp(list(on.values())))
            return new

        whole, uncut = grown(whole), grown(uncut)
        total = float(logsumexp(list(whole.values())))
        lengths = sorted(whole)
        oldest, leader = lengths[-1], max(whole, key=lambda k: whole[k])
        younger = 0
        for at, length in enumerate(lengths):
            share = math.exp(whole[length] - total)
            if length in joint:
                if not (length in (0, oldest, leader) or share >= PRUNE_BELOW * (1 - 1e-9)):
                    # Light, so kept only for the gap it would leave.
                    assert lengths[at + 1] - younger > tol * length, (c, length)
                younger = length
                continue
            assert share < PRUNE_BELOW * (1 + 1e-9), (c, length)
            assert lengths[at + 1] - younger <= tol * length, (c, length)
            whole[younger] = float(np.logaddexp(whole[younger], whole.pop(length)))
            del uncut[length]
            dropped += 1
        out.append(dict(whole))
        kept_mass.append(float(logsumexp(list(uncut.values()))))
        # Against the package's joint, ``R[:, c + 1]`` of its evidence. A run
        # the package holds under the least normal double has lost its digits
        # there, and can move no probability by more than that.
        ours = ((v, r[k, c + 1]) for k, v in uncut.items())
        kappas.append(max(v - math.log(p) - log_z for v, p in ours if p >= sys.float_info.min))
        assert log_z != z_before
    return out, np.array(kept_mass), np.array(kappas), dropped


def spaced_check(seed: int) -> dict[str, float]:
    """The model at its defaults against the package on one stream."""
    x = stream(seed)
    n = len(x)
    out, joints = model_run(x)
    model = Recording(NU0 / 2.0, PSI0 / 2.0, KAPPA0, 0.0)
    r, _ = bcd.online_changepoint_detection(
        x, functools.partial(bcd.constant_hazard, HAZARD), model
    )
    loglik_pkg = np.log([r[: c + 1, c] @ model.densities[c] for c in range(n)])
    log_z = np.cumsum(loglik_pkg)
    want, uncut, kappa, dropped = replay(joints, r, model.densities, TOL)
    identity = max(
        abs(lj - w[length]) for j, w in zip(joints, want, strict=True) for length, lj in j.items()
    )
    total = np.array([logsumexp(list(w.values())) for w in want])
    handed_on = -np.expm1(uncut - total)
    bound = np.clip(handed_on, 0.0, 1.0) + np.maximum(-np.expm1(uncut - kappa - log_z), 0.0)
    p_pkg = r[0, 1:] + r[1, 1:]
    p_model = out["p_change"].to_numpy()
    top2 = np.sort(r[:, :n], axis=0)[-2:]
    before = np.concatenate([[0.0], bound[:-1]])
    decided = top2[1] - top2[0] > 2.0 * before + 2.0 * P_TOL
    modes = r[:, :n].argmax(axis=0)
    return {
        "identity": identity,
        "dropped": float(dropped),
        "p_excess": float(np.max(np.abs(p_model - p_pkg) - bound)),
        "p_moved": float(np.abs(p_model - p_pkg).max()),
        "evidence_moved": float(np.abs(out["loglik"].to_numpy().sum() - log_z[-1])),
        "decided": float(decided.sum() / n),
        "mode_misses": float((out["run_mode"].to_numpy()[decided] != modes[decided]).sum()),
    }


def assert_spaced(m: dict[str, float]) -> None:
    assert m["dropped"] > 100 and m["p_moved"] > 1e-8, m
    assert m["identity"] <= IDENTITY_TOL, m
    assert m["p_excess"] <= P_TOL, m
    assert m["decided"] >= 0.5 and m["mode_misses"] == 0, m


class TestDefaultPruningIsThePackagesPosteriorByCells:
    """At the defaults a kept run's joint is the sum, under the package's
    densities, over the rows it stands for, the runs dropped are those the
    rule lets go, and ``p_change`` and ``run_mode`` are within the bound the
    mass handed on gives."""

    def test_one_seed(self):
        m = spaced_check(0)
        print({k: f"{v:.3g}" for k, v in m.items()})
        assert_spaced(m)

    @pytest.mark.oracle_grid(reason="50 seeds of 600 rows, the state read after every row")
    def test_fifty_seeds(self):
        rows = [spaced_check(s) for s in SEEDS]
        for key in rows[0]:
            values = [r[key] for r in rows]
            print(f"{key}: worst {max(values):.3g}, least {min(values):.3g}")
        ledger.record("bocpd_spaced", "identity_nats", [r["identity"] for r in rows], floor=2e-11)
        ledger.record("bocpd_spaced", "mode_misses", [r["mode_misses"] for r in rows], exact=True)
        for m in rows:
            assert_spaced(m)


def test_the_fold_leaves_every_run_below_the_cap_the_packages():
    """At ``max_run = 30`` the fold acts on every row of a regime past 29
    rows. Every run below the cap is still the package's up to its birth's
    kept share; the folded run is not, and ``p_change`` moves by far more
    than any pruning bound, which is why only the runs below it are held."""
    x = stream(0)
    out, joints = model_run(x, max_run=30, max_break_date_error=math.inf)
    r, log_z, loglik_pkg = package_run(x)
    delta, _ = dropped_shares(out, joints)
    _, rho = kept_shares(delta, out["loglik"].to_numpy(), loglik_pkg)
    folded = sum(1 for j in joints if 29 in j)
    moved = float(np.abs(out["p_change"].to_numpy() - (r[0, 1:] + r[1, 1:])).max())
    error = identity_error(joints, r, log_z, rho, below=29)
    print(f"rows with a folded run {folded}, p_change moved {moved:.3f}, identity {error:.2e}")
    assert folded > 300 and moved > 0.05
    assert error <= IDENTITY_TOL


# --- a hazard on the clock, through the package's hazard function --------------------


def package_on_steps(x: np.ndarray, after: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The package's posterior ``R``, its modes and each row's log predictive,
    with ``after[c]`` the chance of a break after row ``c``. The package takes
    no vector of hazards: it calls its hazard function once a row, on that
    row's run lengths, so a function that counts its calls gives each row
    its own chance."""
    calls = iter(range(len(x)))

    def hazard_function(r: np.ndarray) -> np.ndarray:
        return np.full(r.shape, after[next(calls)])

    model = Recording(NU0 / 2.0, PSI0 / 2.0, KAPPA0, 0.0)
    r, maxes = bcd.online_changepoint_detection(x, hazard_function, model)
    loglik = np.log([r[: c + 1, c] @ model.densities[c] for c in range(len(x))])
    return r, maxes, loglik


def test_a_clock_hazard_on_irregular_steps_is_the_packages_with_each_steps_chance():
    """``hazard = tau`` on a number clock puts the chance ``h = 1 - exp(-dt /
    tau)`` of the step into a row before the row (task 547). The package
    applies its hazard after the row it is called on, so a hazard function
    that returns the *next* step's chance makes its ``R[:, c]``, the
    posterior before row ``c``, the clock form's: the model's ``run_mode``
    and ``run_mean`` read it and its ``loglik`` is that posterior's
    predictive. The clock form's ``p_change`` is the chance row ``c`` began
    a run with no break after it yet, ``R[1, c + 1] / (1 - h_{c + 1})``,
    whatever the chance the function gave after the last row. Irregular
    steps in seconds, shared stamps among them (no chance at all), nothing
    pruned, and a level that moves twice."""
    rng = np.random.default_rng(547)
    n, tau = 300, 40.0
    gaps = rng.exponential(10.0, n).round(1)
    gaps[0] = 0.0
    gaps[rng.random(n) < 0.05] = 0.0
    secs = np.cumsum(gaps)
    level = np.where(np.arange(n) < 100, 0.0, np.where(np.arange(n) < 220, 3.0, -1.0))
    x = level + rng.normal(0.0, 1.0, n)
    # The chance of the step after row c, and an arbitrary one after the last.
    after = np.concatenate([-np.expm1(-np.diff(secs) / tau), [0.5]])
    r, maxes, loglik = package_on_steps(x, after)
    clock = rp.spec.bocpd(
        "b",
        features=["x"],
        hazard=tau,
        clock="t",
        gap_cap=1e9,
        covariance_type="diag",
        mean_prior=[0.0],
        mean_precision_prior=KAPPA0,
        covariance_prior=[PSI0],
        prune_below=0.0,
        max_run=n + 2,
        min_weight=0.0,
    )
    out = rp.ModelBank([clock]).fit_predict(pl.DataFrame({"t": secs, "x": x})).unnest("b")
    # Tolerances: ``TestBocpdAtALevel``'s at level 0, one recursion against
    # another through libm.
    np.testing.assert_allclose(out["p_change"], r[1, 1:] / (1.0 - after), rtol=0, atol=P_TOL)
    np.testing.assert_allclose(out["run_mean"], np.arange(n + 1) @ r[:, :n], rtol=1e-9)
    np.testing.assert_allclose(out["loglik"], loglik, rtol=1e-9, atol=1e-9)
    np.testing.assert_array_equal(out["run_mode"], maxes[:n])
    # The steps acted: a stamp shared with the row before begins no run.
    shared = np.flatnonzero(gaps[1:] == 0.0) + 1
    assert len(shared) > 5 and (out["p_change"].to_numpy()[shared] == 0.0).all()
    assert out["p_change"].max() > 0.5


#: The clock form's gap cap, its ``tau`` and the steps the test below puts
#: at the cap and beside it, in clock units.
GAP_CAP = 30.0
CAP_TAU = 40.0
AT_THE_CAP = (29.9, 30.0, 30.1, 30.0 + 1e-9, 45.0, 120.0, 600.0)


def test_a_clock_hazard_is_the_packages_on_both_sides_of_the_gap_cap():
    """A step past ``gap_cap`` counts as the cap, so the chance it carries is
    ``1 - exp(-min(d, cap) / tau)``. The package, fed each step's chance so
    capped, is the clock form's posterior on every learned row, with steps
    below the cap, at it, a hair past it and far past it, and shared stamps.
    A row of weight 0 counts in no clock: its step goes to the next learned
    row, so a gap it splits into two pieces below the cap is one step past
    it, capped once, and its wild value is learned by no run.

    Tolerances: ``TestBocpdAtALevel``'s at level 0, as the test above, one
    recursion against another through libm. Measured 2026-11-24 (aarch64,
    Linux): ``p_change`` 2.8e-14, ``run_mean`` 5.1e-14 relative, ``loglik``
    4.5e-14, ``run_mode`` exact. The package fed the uncapped chances instead
    misses ``p_change`` by 0.82, so the bound sees the cap."""
    rng = np.random.default_rng(5472)
    n = 300
    gaps = rng.exponential(10.0, n).round(1)
    gaps[0] = 0.0
    gaps[rng.random(n) < 0.05] = 0.0
    far = rng.choice(np.arange(1, n), 30, replace=False)
    gaps[far] = rng.uniform(GAP_CAP, 8.0 * GAP_CAP, len(far)).round(1)
    near = rng.choice(np.setdiff1d(np.arange(1, n), far), len(AT_THE_CAP), replace=False)
    gaps[near] = AT_THE_CAP
    # Three steps of 50, each split into two pieces of 25 by a row of
    # weight 0 forty noise sds out.
    split = rng.choice(np.setdiff1d(np.arange(1, n), np.concatenate([far, near])), 3, replace=False)
    gaps[split] = 50.0
    secs = np.cumsum(gaps)
    level = np.where(np.arange(n) < 100, 0.0, np.where(np.arange(n) < 220, 3.0, -1.0))
    x = level + rng.normal(0.0, 1.0, n)
    frame = pl.DataFrame({"t": secs, "x": x, "w": np.ones(n)})
    weightless = pl.DataFrame({"t": secs[split] - 25.0, "x": 40.0, "w": 0.0})
    stream = pl.concat([frame, weightless]).sort("t", maintain_order=True)
    learned = stream["w"].to_numpy() > 0
    steps = np.diff(secs)
    assert learned.sum() == n and (stream["x"].filter(pl.Series(~learned)) == 40.0).all()
    # Both sides of the cap, and within a hair of it on both.
    assert (steps > GAP_CAP).sum() >= 35 and ((steps > 0) & (steps < GAP_CAP)).sum() > 200
    assert (np.abs(steps - GAP_CAP) < 0.2).sum() >= 4
    assert (np.abs(steps[split - 1] - 50.0) < 1e-9).all()
    capped = -np.expm1(-np.minimum(steps, GAP_CAP) / CAP_TAU)
    # The chance of the step after each learned row, an arbitrary one after
    # the last.
    after = np.concatenate([capped, [0.5]])
    r, maxes, loglik = package_on_steps(x, after)
    spec = rp.spec.bocpd(
        "b",
        features=["x"],
        hazard=CAP_TAU,
        clock="t",
        gap_cap=GAP_CAP,
        weight="w",
        covariance_type="diag",
        mean_prior=[0.0],
        mean_precision_prior=KAPPA0,
        covariance_prior=[PSI0],
        prune_below=0.0,
        max_run=n + 2,
        min_weight=0.0,
    )
    out = rp.ModelBank([spec]).fit_predict(stream).unnest("b").filter(pl.Series(learned))
    np.testing.assert_allclose(out["p_change"], r[1, 1:] / (1.0 - after), rtol=0, atol=P_TOL)
    np.testing.assert_allclose(out["run_mean"], np.arange(n + 1) @ r[:, :n], rtol=1e-9)
    np.testing.assert_allclose(out["loglik"], loglik, rtol=1e-9, atol=1e-9)
    np.testing.assert_array_equal(out["run_mode"], maxes[:n])
    # The cap acted: the package on the uncapped steps is another posterior.
    uncapped = np.concatenate([-np.expm1(-steps / CAP_TAU), [0.5]])
    r_far, _, _ = package_on_steps(x, uncapped)
    missed = np.abs(out["p_change"].to_numpy() - r_far[1, 1:] / (1.0 - uncapped)).max()
    print(f"p_change against the uncapped chances: {missed:.3g}")
    assert missed > 1e-3


# --- the robust emission against its definition ---------------------------------------

#: The robust emission's prior: two features, each the normal-inverse-gamma
#: at these values.
ROBUST_HAZARD = 100.0
ROBUST_NU0 = 3.0


def robust_stream(seed: int, n: int = 200) -> np.ndarray:
    """Two features; their means move by (3, -2) noise sds at row 100; and
    two rows 15 sds out on the first feature, one in each regime: the rows
    the robust weight is for."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2))
    x[n // 2 :] += [3.0, -2.0]
    x[[n // 5, 3 * n // 4], 0] += 15.0
    return x


def robust_model(x: np.ndarray, beta: float | None) -> pl.DataFrame:
    """The robust emission at ``beta``, or the plain one at ``None``."""
    features = [f"x{i}" for i in range(x.shape[1])]
    spec = rp.spec.bocpd(
        "b",
        features=features,
        hazard_rows=ROBUST_HAZARD,
        covariance_type="diag",
        robust_beta=beta,
        mean_prior=[0.0] * x.shape[1],
        mean_precision_prior=KAPPA0,
        covariance_prior=[PSI0],
        degrees_of_freedom_prior=ROBUST_NU0,
        prune_below=0.0,
        max_run=len(x) + 2,
        min_weight=0.0,
    )
    frame = pl.DataFrame({f: x[:, i] for i, f in enumerate(features)})
    return rp.ModelBank([spec]).fit_predict(frame).unnest("b")


def robust_definition(x: np.ndarray, beta: float) -> dict[str, np.ndarray]:
    """The β-power weighted recursion the model states, from its definition,
    with scipy's Student-t density.

    Run ``r`` holds its rows at weights ``w``: ``W = sum w``, the weighted
    mean ``m`` and scatter ``S`` of each feature. Its predictive, per
    feature, is the normal-inverse-gamma posterior's Student-t at ``W``
    pseudo-rows: ``nu = nu0 + W``, ``kappa = kappa0 + W``, location
    ``(kappa0 mu0 + W m) / kappa`` and squared scale ``psi (kappa + 1) /
    (nu kappa)``, ``psi = psi0 + S + kappa0 W (m - mu0)^2 / kappa``. A row
    ``x`` gets the weight ``w_r = min(1, (pi_r(x) / pi_r(mode))^beta)`` under
    each run, the density at ``x`` over the density at the predictive's
    mode, and passes the tempered message ``pi_r(x)^(w_r)``: growth
    ``J(r + 1) = J(r) pi^w (1 - H)``, the empty run ``sum J pi^w H``. Each
    run then learns the row at its ``w_r``, by the weighted Welford step.
    ``p_change`` is the posterior of ``r <= 1`` after the row; ``run_mode``,
    ``run_mean`` and ``loglik`` (``ln sum p pi``, untempered) are read from
    the posterior before it."""
    n, d = x.shape
    h = 1.0 / ROBUST_HAZARD
    weight = np.zeros(1)
    mean = np.zeros((1, d))
    scatter = np.zeros((1, d))
    length = np.zeros(1)
    joint = np.zeros(1)
    out = {k: np.zeros(n) for k in ("p_change", "run_mode", "run_mean", "loglik")}
    for t, row in enumerate(x):
        kappa = KAPPA0 + weight[:, None]
        nu = ROBUST_NU0 + weight[:, None]
        loc = weight[:, None] * mean / kappa
        psi = PSI0 + scatter + KAPPA0 * weight[:, None] / kappa * mean**2
        scale = np.sqrt(psi * (kappa + 1.0) / (nu * kappa))
        density = student_t.logpdf(row, df=nu, loc=loc, scale=scale).sum(axis=1)
        at_mode = student_t.logpdf(loc, df=nu, loc=loc, scale=scale).sum(axis=1)
        w = np.minimum(1.0, np.exp(beta * (density - at_mode)))
        before = np.exp(joint - logsumexp(joint))
        out["run_mode"][t] = length[np.argmax(before)]
        out["run_mean"][t] = before @ length
        out["loglik"][t] = logsumexp(np.log(before) + density)
        base = joint + w * density
        joint = np.concatenate([[logsumexp(base) + np.log(h)], base + np.log1p(-h)])
        out["p_change"][t] = np.exp(logsumexp(joint[:2]) - logsumexp(joint))
        grown = weight + w
        dev = row - mean
        moved = mean + (w / np.where(grown > 0, grown, 1.0))[:, None] * dev
        scatter = np.vstack([np.zeros(d), scatter + w[:, None] * dev * (row - moved)])
        mean = np.vstack([np.zeros(d), moved])
        weight = np.concatenate([[0.0], grown])
        length = np.concatenate([[0.0], length + 1.0])
    return out


#: Absolute on ``p_change``, relative to ``1 + |x|`` on ``run_mean`` and
#: ``loglik``. Measured 2026-11-04 over the seeds and betas below (aarch64,
#: macOS): the worst 1.4e-13 (a ``run_mean`` near 100). Each side sums the
#: same few hundred log densities through its own log-sum-exp.
ROBUST_TOL = 1e-11


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("beta", [0.05, 0.1, 0.3])
def test_the_robust_emission_is_its_definition(beta, seed):
    """``robust_beta`` at 0.05 and 0.1, which find the shift, and 0.3, which
    the module documents as forgiving whole regimes: each is the β-power
    weighted recursion written from its definition, row for row."""
    x = robust_stream(seed)
    out = robust_model(x, beta)
    want = robust_definition(x, beta)
    p_err = float(np.abs(out["p_change"].to_numpy() - want["p_change"]).max())
    errors = {
        "p_change": p_err,
        **{
            k: float((np.abs(out[k].to_numpy() - want[k]) / (1.0 + np.abs(want[k]))).max())
            for k in ("run_mean", "loglik")
        },
    }
    print({k: f"{v:.2g}" for k, v in errors.items()})
    np.testing.assert_array_equal(out["run_mode"].to_numpy(), want["run_mode"])
    # Evidence the weight acted: the plain emission reads the first 15-sd
    # row as a break, the robust one does not.
    outlier = len(x) // 5
    plain = robust_model(x, None)["p_change"][outlier]
    print(f"p_change at the outlier: plain {plain:.3f}, robust {out['p_change'][outlier]:.3g}")
    assert plain > 0.5 > out["p_change"][outlier]
    assert max(errors.values()) <= ROBUST_TOL, errors


# --- negative-binomial hazard + known-variance emission vs exact 2^T + scipy -


def _nb_kv_stream(seed: int, n: int = 10, d: int = 1) -> np.ndarray:
    """Short stream with a mid-stream level shift for exact 2^(T-1) all-paths
    enumeration."""
    rng = np.random.default_rng(7000 + seed * 17 + d)
    x = rng.normal(0.0, 1.0, (n, d))
    x[n // 2 :, 0] += 3.0
    if d > 1:
        x[n // 2 :, 1] -= 2.0
    return x


def _nb_kv_model(
    x: np.ndarray,
    *,
    k: int,
    p: float,
    obs_var: float | list[float],
    mu0: list[float],
    tau0_sq: list[float],
) -> pl.DataFrame:
    d = x.shape[1]
    features = [f"x{i}" for i in range(d)]
    s = rp.spec.bocpd(
        "b",
        features=features,
        hazard_kind="neg_binomial",
        hazard_k=k,
        hazard_p=p,
        obs_var=obs_var,
        mean_prior=mu0,
        covariance_prior=tau0_sq,
        prune_below=0.0,
        max_run=100,
        min_weight=0.0,
    )
    frame = pl.DataFrame({f: x[:, i] for i, f in enumerate(features)})
    return rp.ModelBank([s]).fit_predict(frame).unnest("b")


def _nb_kv_exact_enumeration(
    x: np.ndarray,
    *,
    k: int,
    p: float,
    obs_var: np.ndarray,
    mu0: np.ndarray,
    tau0_sq: np.ndarray,
) -> dict[str, np.ndarray]:
    """Exact 2^(T-1) all-paths enumeration using ``scipy.stats.nbinom`` and
    ``scipy.stats.norm`` — shares zero recursion with the Rust implementation.

    For each row ``t`` (0-indexed, ``m = t + 1`` observations), enumerates all
    ``2^t`` binary changepoint indicators after rows ``0..t-1`` (plus the break
    indicator after row ``t`` for ``p_change = P(r_{t+1} <= 1 | x_{0..t})``).
    Closed-form segment log-marginal under ``mu ~ N(mu0, tau0_sq)``,
    ``x_i | mu ~ N(mu, obs_var)`` evaluated via ``scipy.stats.norm.logpdf`` on
    the predictive decomposition or direct multivariate marginal."""
    import itertools

    from scipy.stats import nbinom, norm

    t_len, d = x.shape

    def log_nb_pmf(length: int) -> float:
        """P(L = length) for L ~ NegBinomial(k, p) on {k, k+1, ...}."""
        if length < k:
            return -np.inf
        return float(nbinom.logpmf(length - k, k, p))

    def log_nb_surv(length: int) -> float:
        """P(L >= length) = P(L > length - 1) for L ~ NegBinomial(k, p)."""
        if length <= k:
            return 0.0
        # nbinom counts failures before k successes: L = k + failures.
        # L >= length <=> failures >= length - k <=> failures > length - k - 1.
        return float(nbinom.logsf(length - k - 1, k, p))

    def log_nb_hazard(run_len: int) -> tuple[float, float]:
        """(ln H(r), ln(1 - H(r))) where H(r) = P(L = r+1) / P(L >= r+1)."""
        t_step = run_len + 1
        if t_step < k:
            return -np.inf, 0.0
        lp = log_nb_pmf(t_step)
        ls = log_nb_surv(t_step)
        ln_h = lp - ls
        h = float(np.exp(ln_h))
        return ln_h, float(np.log1p(-h)) if h < 1.0 else -np.inf

    def seg_log_marginal(seg: np.ndarray) -> float:
        """Exact log marginal density of a segment under independent per-feature
        Normal-Normal conjugate models, computed via scipy.stats.norm."""
        m = len(seg)
        if m == 0:
            return 0.0
        total = 0.0
        for j in range(d):
            v = obs_var[j]
            t2 = tau0_sq[j]
            # Sequential exact marginal using scipy.stats.norm.logpdf
            s_sum = 0.0
            for idx in range(m):
                post_var = 1.0 / (1.0 / t2 + idx / v)
                post_mu = post_var * (mu0[j] / t2 + s_sum / v)
                total += float(norm.logpdf(seg[idx, j], loc=post_mu, scale=np.sqrt(v + post_var)))
                s_sum += seg[idx, j]
        return total

    def seg_post_mean(seg: np.ndarray) -> np.ndarray:
        m = len(seg)
        if m == 0:
            return mu0.copy()
        post_var = 1.0 / (1.0 / tau0_sq + m / obs_var)
        return post_var * (mu0 / tau0_sq + seg.sum(axis=0) / obs_var)

    # Precompute hazard table from scipy.stats.nbinom
    haz = [log_nb_hazard(r) for r in range(t_len + 2)]

    p_change = np.zeros(t_len)
    run_mean = np.zeros(t_len)
    run_mode = np.zeros(t_len, dtype=np.int64)
    loglik = np.zeros(t_len)
    pred = np.zeros((t_len, d))

    # Memoize segment log-marginals.
    memo: dict[tuple[int, int], float] = {}

    def seg_lm(a: int, b: int) -> float:
        if a > b:
            return 0.0
        key = (a, b)
        if key not in memo:
            memo[key] = seg_log_marginal(x[a : b + 1])
        return memo[key]

    for t in range(t_len):
        # Enumerate all 2^t break histories after rows 0 .. t-1.
        # Prior on a break history: each completed segment of length L gives
        # P(L = length) = prod_{r=0}^{L-2} (1 - H(r)) * H(L - 1); the open
        # final segment of length r_t before row t gives P(L >= r_t + 1).
        by_run_before: dict[int, list[float]] = {}
        # Joint after row t and after hazard step following row t (for p_change):
        post_after_r: dict[int, list[float]] = {}
        all_with_t: list[float] = []
        all_before_t: list[float] = []
        for bits in itertools.product((0, 1), repeat=t):
            # Completed segments from bits[0..t-1]
            prior = 0.0
            start = 0
            seg_ll = 0.0
            valid = True
            for j, b in enumerate(bits):
                if b == 1:
                    length = j - start + 1
                    lp = log_nb_pmf(length)
                    if not np.isfinite(lp):
                        valid = False
                        break
                    prior += lp
                    seg_ll += seg_lm(start, j)
                    start = j + 1
            if not valid:
                continue
            r_before = t - start
            ls_before = log_nb_surv(r_before + 1)
            if not np.isfinite(ls_before):
                continue
            log_w_before = prior + ls_before + seg_ll + seg_lm(start, t - 1)
            all_before_t.append(log_w_before)
            by_run_before.setdefault(r_before, []).append(log_w_before)

            # Include observation x[t] in the current segment [start..t].
            log_w_with_t = prior + ls_before + seg_ll + seg_lm(start, t)
            all_with_t.append(log_w_with_t)

            # Transition after row t: break (r' = 0) or grow (r' = r_before + 1).
            ln_h, ln_1mh = haz[r_before]
            if np.isfinite(ln_h):
                post_after_r.setdefault(0, []).append(log_w_with_t + ln_h)
            if np.isfinite(ln_1mh):
                post_after_r.setdefault(r_before + 1, []).append(log_w_with_t + ln_1mh)

        log_z_before = float(logsumexp(all_before_t))
        log_z_with_t = float(logsumexp(all_with_t))
        loglik[t] = log_z_with_t - log_z_before

        # Pre-row run posterior
        r_keys = sorted(by_run_before)
        r_logp = np.array([float(logsumexp(by_run_before[r])) - log_z_before for r in r_keys])
        r_probs = np.exp(r_logp)
        run_mean[t] = float(sum(r * prob for r, prob in zip(r_keys, r_probs, strict=True)))
        top_lp = float(r_logp.max())
        run_mode[t] = min(r for r, lp in zip(r_keys, r_logp, strict=True) if lp == top_lp)
        # Predictive mean weighted by pre-row run posterior
        pred_t = np.zeros(d)
        for r, prob in zip(r_keys, r_probs, strict=True):
            pred_t += prob * seg_post_mean(x[t - r : t])
        pred[t] = pred_t

        # Post-row p_change = P(r' <= 1 | x_{0..t})
        post_terms = [float(logsumexp(v)) for v in post_after_r.values()]
        log_z_post = float(logsumexp(post_terms))
        small = []
        for r_small in (0, 1):
            if r_small in post_after_r:
                small.extend(post_after_r[r_small])
        p_change[t] = float(np.exp(logsumexp(small) - log_z_post)) if small else 0.0

    return {
        "p_change": p_change,
        "run_mean": run_mean,
        "run_mode": run_mode,
        "loglik": loglik,
        "pred": pred,
    }


NB_KV_CASES = [
    (1, 0.1, 1, 0.8),
    (3, 0.25, 1, 1.2),
    (5, 0.4, 3, [0.5, 1.0, 2.0]),
]


def _nb_kv_errors(seed: int) -> dict[str, float]:
    worst = {"p_change": 0.0, "run_mean": 0.0, "loglik": 0.0, "pred": 0.0, "mode_misses": 0.0}
    for k, p, d, obs_var in NB_KV_CASES:
        x = _nb_kv_stream(seed, n=10, d=d)
        mu0 = [0.2 * i for i in range(d)]
        tau0_sq = [1.0 + 0.5 * i for i in range(d)]
        obs_arr = np.broadcast_to(np.asarray(obs_var, dtype=float), (d,)).copy()
        out = _nb_kv_model(x, k=k, p=p, obs_var=obs_var, mu0=mu0, tau0_sq=tau0_sq)
        want = _nb_kv_exact_enumeration(
            x,
            k=k,
            p=p,
            obs_var=obs_arr,
            mu0=np.asarray(mu0, dtype=float),
            tau0_sq=np.asarray(tau0_sq, dtype=float),
        )
        worst["p_change"] = max(
            worst["p_change"], float(np.abs(out["p_change"].to_numpy() - want["p_change"]).max())
        )
        worst["run_mean"] = max(
            worst["run_mean"],
            float(
                (
                    np.abs(out["run_mean"].to_numpy() - want["run_mean"])
                    / (1.0 + np.abs(want["run_mean"]))
                ).max()
            ),
        )
        worst["loglik"] = max(
            worst["loglik"],
            float(
                (
                    np.abs(out["loglik"].to_numpy() - want["loglik"])
                    / (1.0 + np.abs(want["loglik"]))
                ).max()
            ),
        )
        preds = np.column_stack([out[f"pred_x{i}"].to_numpy() for i in range(d)])
        worst["pred"] = max(
            worst["pred"],
            float((np.abs(preds - want["pred"]) / (1.0 + np.abs(want["pred"]))).max()),
        )
        worst["mode_misses"] += float((out["run_mode"].to_numpy() != want["run_mode"]).sum())
    return worst


ledger.guard(
    "bocpd_nb_known_var",
    lambda: [
        _nb_kv_model(
            _nb_kv_stream(s, n=10, d=d),
            k=k,
            p=p,
            obs_var=obs_var,
            mu0=[0.2 * i for i in range(d)],
            tau0_sq=[1.0 + 0.5 * i for i in range(d)],
        )
        for s in range(10)
        for k, p, d, obs_var in NB_KV_CASES
    ],
    oracles=["scipy"],
    bits=52,
)

NB_KV_TOL = 1e-11


class TestNbHazardAndKnownVarianceOracle:
    """Negative-binomial run-length hazard (``k = 1, 3, 5``) combined with
    known-variance normal emission (``d = 1, 3``) against exact ``2^(T-1)``
    all-paths enumeration using ``scipy.stats.nbinom`` and ``scipy.stats.norm``."""

    def test_one_seed(self):
        e = _nb_kv_errors(0)
        print({k: f"{v:.3g}" for k, v in e.items()})
        assert e["mode_misses"] == 0.0
        assert max(e[k] for k in ("p_change", "run_mean", "loglik", "pred")) <= NB_KV_TOL, e

    @pytest.mark.oracle_grid(
        reason=(
            "50 seeds of exact 2^(T-1) enumeration for negative-binomial hazard and "
            "known-variance emission against scipy"
        )
    )
    def test_fifty_seeds(self):
        rows = [_nb_kv_errors(s) for s in SEEDS]
        for key in ("p_change", "run_mean", "loglik", "pred"):
            vals = [r[key] for r in rows]
            print(f"{key}: worst {max(vals):.3g}, p95 {np.quantile(vals, 0.95):.3g}")
            ledger.record("bocpd_nb_known_var", f"{key}_error", vals, floor=1e-12)
        ledger.record(
            "bocpd_nb_known_var", "mode_misses", [r["mode_misses"] for r in rows], exact=True
        )
        assert all(r["mode_misses"] == 0.0 for r in rows)
        assert (
            max(max(r[k] for k in ("p_change", "run_mean", "loglik", "pred")) for r in rows)
            <= NB_KV_TOL
        )
