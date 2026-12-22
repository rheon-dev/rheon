"""A prior stated in rows counts rows of the stream's own mean weight.

``ewridge``'s ``prior_weight`` (from ``prior_from`` or a ``coef_prior``
column) and ``bandit``'s ``ridge`` are read over the decayed mean weight of
the rows the fit is read from, ``m = sum(lam^age w) / sum(lam^age)``, so a
factor on every weight moves no output but ``weight_sum``: to the bit at a
power of two, where every sum scales exactly, and to rounding at any other
factor. A row learned late (``label_clock``) counts by its age, as it does
where it is learned in its place. ``kalman``'s prior is sized the same way on
every public surface.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from conftest import _toml_value, spec_toml
from rheon import polars as rp

TIER = "essential"

pytestmark = pytest.mark.filterwarnings("ignore::rheon.ReadinessWarning")

XY: dict[str, Any] = dict(targets=["y", "z"], features=["x0", "x1"])
CLOCK: dict[str, Any] = dict(clock="t", gap_cap=50.0, half_life=20.0)


def _stream(n: int = 360, seed: int = 802) -> pl.DataFrame:
    """Two groups on an irregular clock, weights over two decades with zeros
    (the first row among them), null targets, a parent's coefficients in a
    column, a logged arm and its reward, and a label time up to 6 units
    late."""
    rng = np.random.default_rng(seed)
    t = np.cumsum(rng.choice([0.5, 1.0, 2.0], size=n))
    x = rng.standard_normal((n, 2)) * [1.0, 3.0] + [0.0, 2.0]
    y = 0.5 + x @ np.array([1.0, -0.4]) + 0.4 * rng.standard_normal(n)
    z = -1.0 + x @ np.array([0.3, 0.2]) + 0.6 * rng.standard_normal(n)
    z[rng.choice(n, n // 10, replace=False)] = np.nan
    w = np.exp(rng.uniform(-2.3, 2.3, n))
    w[rng.choice(n, n // 20, replace=False)] = 0.0
    w[0] = 0.0
    arm = rng.integers(0, 3, n)
    return pl.DataFrame(
        {
            "t": t,
            "g": np.array(["a", "b"])[np.arange(n) % 2],
            "x0": x[:, 0],
            "x1": x[:, 1],
            "y": y,
            "z": z,
            "w": w,
            "p": [[0.4, 0.8, -0.3, -0.5, 0.2, 0.1]] * n,
            "arm": np.array(["l", "m", "r"])[arm],
            "reward": 1.0 + 0.5 * arm * x[:, 0] + 0.3 * rng.standard_normal(n),
            "label": t + rng.uniform(0.0, 6.0, n),
        }
    ).with_columns(pl.col("z").fill_nan(None))


def _priors(**kw: Any) -> list[dict[str, Any]]:
    """A pooled parent, and grouped children toward it and toward a column,
    in the forms the prior's solve takes."""
    base: dict[str, Any] = {**XY, **CLOCK, "ridge": 0.05, **kw}
    child: dict[str, Any] = {**base, "group": "g", "prior_weight": 8.0}
    ungated: dict[str, Any] = {"max_error_inflation": float("inf")}
    e = rp.spec.ewridge
    out = [
        e("parent", **base),
        e("raw", prior_from="parent", emit_error_inflation=True, **child),
        e("std", prior_from="parent", standardize=True, prior_include_intercept=False, **child),
        e("column", coef_prior="p", standardize=True, emit_se_coef=True, coef_every=0.0, **child),
        e("rare", coef_prior="p", emit_influence=True, **{**child, "max_rows_between_solves": 7}),
        e("pairwise", coef_prior="p", target_gaps="pairwise", **child),
        # At the default gate a bounded fit with a prior withholds every row.
        e("boxed", coef_prior="p", coef_min=-0.5, coef_max=0.6, **{**child, **ungated}),
    ]
    if "label_clock" not in kw:
        out.append(e("window", coef_prior="p", window_size=30.0, **child))
    return out


def _bandits(**kw: Any) -> list[dict[str, Any]]:
    base: dict[str, Any] = dict(
        arm="arm", arms=["l", "m", "r"], reward="reward", features=["x0", "x1"], **CLOCK, **kw
    )
    return [
        rp.spec.bandit("ucb", policy="linucb", **base),
        rp.spec.bandit("lints", policy="lints", seed=3, **base),
        rp.spec.bandit("greedy", policy="epsilon_greedy", seed=4, fit_intercept=False, **base),
    ]


def _flat(out: pl.DataFrame, spec: str) -> dict[str, np.ndarray]:
    """A spec's fields as columns of doubles, one a list's element."""
    cols: dict[str, np.ndarray] = {}
    s = out[spec].struct.unnest()
    for c in s.columns:
        if s.schema[c] == pl.List(pl.Float64) or isinstance(s.schema[c], pl.Array):
            wide = [([] if v is None else list(v)) for v in s[c].to_list()]
            width = max((len(v) for v in wide), default=0)
            for i in range(width):
                cols[f"{c}[{i}]"] = np.array(
                    [v[i] if v and v[i] is not None else np.nan for v in wide]
                )
        elif s.schema[c].is_numeric():
            cols[c] = s[c].cast(pl.Float64).fill_null(np.nan).to_numpy()
        else:
            codes = s[c].cast(pl.String).fill_null("").to_list()
            cols[c] = np.array([float(hash(v) % 2**40) for v in codes])
    return cols


def _assert_free(a: pl.DataFrame, b: pl.DataFrame, spec: str, c: float) -> int:
    """``b``, fitted at ``c`` times the weights of ``a``, holds its outputs."""
    fa, fb = _flat(a, spec), _flat(b, spec)
    exact = float(np.log2(c)).is_integer()
    assert fa.keys() == fb.keys()
    served = 0
    for name, want in fa.items():
        got = fb[name] / c if name.startswith("weight_sum") else fb[name]
        np.testing.assert_array_equal(np.isnan(want), np.isnan(got), err_msg=f"{spec}.{name}")
        if exact:
            np.testing.assert_array_equal(want, got, err_msg=f"{spec}.{name} x{c}")
        else:
            np.testing.assert_allclose(
                got, want, rtol=1e-8, atol=1e-9, err_msg=f"{spec}.{name} x{c}"
            )
        served += int(np.isfinite(want).sum()) if name.startswith(("pred", "score")) else 0
    return served


@pytest.mark.parametrize("c", [2.0**10, 2.0**-10, 1e3, 1e-3])
@pytest.mark.parametrize("late", [False, True], ids=["in order", "label_clock"])
@pytest.mark.parametrize("kind", ["ewridge", "bandit"])
def test_a_factor_on_every_weight_moves_no_output(kind: str, late: bool, c: float) -> None:
    df = _stream()
    kw: dict[str, Any] = {"weight": "w", **({"label_clock": "label"} if late else {})}
    specs = _priors(**kw) if kind == "ewridge" else _bandits(**kw)
    one = rp.ModelBank(specs).fit_predict(df)
    at = rp.ModelBank(specs).fit_predict(df.with_columns(pl.col("w") * c))
    for spec in specs:
        assert _assert_free(one, at, spec["name"], c) > 300, spec["name"]


@pytest.mark.parametrize("weighted", [False, True], ids=["weights of 1", "weighted"])
def test_a_late_label_counts_its_row_whole(weighted: bool) -> None:
    """A fit under any delay is the fit with no delay, less the rows not yet
    learned. A last row past every label reads both with every row learned,
    so they agree to rounding. Counted at the weight its age had left it, a
    late row was a light one, and the prior of a stream of equal weights
    shrank."""
    df = _stream()
    # A row a group, past every label, and of weight 1: one of weight 0
    # releases no held row.
    end = pl.col("t") + 10.0
    df = pl.concat([df, df.tail(2).with_columns(end, end.alias("label"), pl.lit(1.0).alias("w"))])
    kw: dict[str, Any] = {"weight": "w"} if weighted else {}
    e = rp.spec.ewridge
    child: dict[str, Any] = {**XY, **CLOCK, "group": "g", "prior_weight": 8.0, "coef_prior": "p"}
    specs = [
        e("raw", ridge=0.0, **child, **kw),
        e("std", ridge=0.05, standardize=True, **child, **kw),
        e("window", ridge=0.05, window_size=60.0, **child, **kw),
        *_bandits(**kw),
    ]
    late = [{**s, "label_clock": "label"} for s in specs]
    now = rp.ModelBank(specs).fit_predict(df)
    then = rp.ModelBank(late).fit_predict(df)
    for spec in specs:
        name = spec["name"]
        a, b = _flat(now, name), _flat(then, name)
        read = [f for f in a if f.startswith(("pred_", "score"))]
        if name == "greedy":
            read.remove("score")
        for f in read:
            assert np.isfinite(a[f][-2:]).all(), (name, f)
            np.testing.assert_allclose(b[f][-2:], a[f][-2:], rtol=1e-9, err_msg=f"{name}.{f}")


KALMAN: dict[str, dict[str, Any]] = {
    "plain": {"coef_half_life": 50.0},
    "raw": {"coef_half_life": 50.0, "standardize": False},
    "tight": {"coef_half_life": 80.0, "p0": 0.01},
    "root": {"coef_half_life": 50.0, "covariance_form": "square_root"},
    "shared": {"coef_half_life": 50.0, "share_p": True},
    "prior": {"coef_half_life": 50.0, "coef_prior": [[0.4, 0.8, -0.3], [-0.5, 0.2, 0.1]]},
    "smoothed": {"coef_half_life": 50.0, "smooth_lag": 3, "emit_loglik": True},
}


def _kalmans() -> list[dict[str, Any]]:
    return [
        rp.spec.kalman(n, **XY, **CLOCK, weight="w", group="g", **kw) for n, kw in KALMAN.items()
    ]


@pytest.mark.parametrize("c", [2.0**10, 2.0**-10])
def test_kalmans_prior_is_free_of_the_weights_unit(c: float) -> None:
    """The bank builds every linear ``kalman`` with its noise a weight's
    precision at the stream's own scale, the prior with it."""
    df = _stream()
    one = rp.ModelBank(_kalmans()).fit_predict(df)
    at = rp.ModelBank(_kalmans()).fit_predict(df.with_columns(pl.col("w") * c))
    for name in KALMAN:
        assert _assert_free(one, at, name, c) > 300, name


def test_the_cli_reads_the_priors_in_the_same_unit(rheon_cli: Path, tmp_path: Path) -> None:
    """The command line builds the same models: its file at ``2^10`` times the
    weights holds the bank's outputs at the weights themselves."""
    df = _stream()
    kalmans = [{**s, "name": f"kalman_{s['name']}"} for s in _kalmans()]
    specs = [*_priors(weight="w"), *_bandits(weight="w"), *kalmans]
    # In the command's own chunks: a chunk's last row carries `coef`.
    bank = rp.ModelBank(specs)
    want = pl.concat([bank.fit_predict(part) for part in df.iter_slices(97)])
    c = 2.0**10
    df.with_columns(pl.col("w") * c).write_parquet(tmp_path / "in.parquet")
    top = {
        "input": (tmp_path / "in.parquet").as_posix(),
        "output": (tmp_path / "out.parquet").as_posix(),
        "chunk_size": 97,
    }
    lines = [f"{k} = {_toml_value(v)}" for k, v in top.items()]
    cfg = tmp_path / "bank.toml"
    cfg.write_text("\n".join([*lines, *map(spec_toml, specs)]) + "\n", encoding="utf-8")
    res = subprocess.run(
        [str(rheon_cli), "--config", str(cfg), "--quiet"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert res.returncode == 0, res.stderr
    got = pl.read_parquet(tmp_path / "out.parquet")
    for spec in specs:
        _assert_free(want, got, spec["name"], c)
