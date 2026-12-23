"""Every base of the online wrappers saves a state its bank loads.

A wrapper refuses a saved state whose members hold more than their shares of
its ``max_state_bytes``, so a member that grows past its share makes a file
the bank that wrote it cannot read. Each base and method is therefore saved
along a short stream at the default cap, at every row in the extended tier,
and loaded. The stream is built to make members grow and be replaced: noise
over forty octaves, which fills a residual sketch, more rows than a refit
holds under a share, and a level that turns half way, which fires the
detectors.

``crates/rheon-core/tests/model_contract/bases_within_their_share.rs`` does
the same at the least cap each base takes, where a count a byte short shows.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp

TIER = "mixed"

CAP = 262_144
#: What a bank's file holds beside its groups' states: the spec and the
#: header, whose size the columns' names set.
FILE = 6_000

REGRESSORS: dict[str, dict[str, Any]] = {
    "ewridge": {},
    "ewridge standardized": {"standardize": True},
    "ewridge evidence": {"evidence": True},
    "ewridge bounded": {"coef_min": 0.0},
    "rls": {},
    "ftrl": {"loss": "squared"},
    "sgd": {},
    "sgd huber": {"loss": "huber"},
    "sgd huber, 40 rows": {"loss": "huber", "huber_refit_rows": 40},
    "sgd huber, no refit": {"loss": "huber", "huber_refit_rows": 0},
    "sgd huber, rms scale": {"loss": "huber", "huber_scale": "rms"},
    "sgd quantile": {"loss": "quantile", "quantile": 0.3},
    "sgd poisson": {"loss": "poisson"},
    "sgd adagrad": {"schedule": "adagrad", "l1": 0.01},
    "pa": {},
    "pa averaged": {"average": True},
    "krls": {},
    "krls gamma": {"gamma": 0.5},
    "krls 20 atoms": {"max_atoms": 20},
    "lasso": {"penalties": [0.05]},
    "glm": {"family": "poisson"},
    "huber": {},
    "huber, no refit": {"huber_refit_rows": 0},
    "quantile": {"quantile": 0.8},
    "quantile, no refit": {"quantile": 0.8, "quantile_refit_rows": 0},
    "expectile": {"expectile": 0.8},
    "isotonic": {},
    "hoeffding_tree_regressor": {"grace_period": 30.0},
    "hat_regressor": {"grace_period": 30.0},
    "sgt_regressor": {"grace_period": 30.0},
    "amrules": {},
}
CLASSIFIERS: dict[str, dict[str, Any]] = {
    "ew_class": {"precision_prior": 1.0},
    "ftrl": {"loss": "logistic"},
    "sgd": {"loss": "logistic"},
    "glm": {"family": "binomial"},
    "hoeffding_tree_classifier": {"grace_period": 30.0},
    "hat_classifier": {"grace_period": 30.0},
    "sgt_classifier": {"grace_period": 30.0},
}


#: The bases that take no ``half_life``: trees and rules, which watch their
#: errors instead.
UNDECAYED = ("hoeffding_tree", "hat_", "sgt_", "amrules")


def _decay(kind: str, kw: dict[str, Any]) -> dict[str, Any]:
    """A half life for a base that takes one, unless ``kw`` gives it."""
    return {} if kind.startswith(UNDECAYED) or "half_life" in kw else {"half_life": 300.0}


def _names(k: int) -> list[str]:
    return [f"f{j}" for j in range(k)]


def _rows(k: int, n: int, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, k))
    eta = x.sum(1)
    turned = np.arange(n) >= n // 2
    y = eta + rng.standard_t(3, n) * np.exp2(rng.integers(-20, 20, n) * 1.0) * 1e-4
    lab = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-3.0 * eta))) ^ turned
    return pl.DataFrame(
        {
            **{f: x[:, j] for j, f in enumerate(_names(k))},
            "y": np.where(turned, y - 200.0, y),
            "count": rng.poisson(np.where(turned, 40.0, 2.0)).astype(float),
            "lab": np.where(lab, "b", "a"),
            "w": rng.uniform(0.3, 2.0, n),
        }
    )


def _regressor(name: str, k: int, **kw: Any) -> dict:
    options = REGRESSORS[name]
    kind = re.split(r"[ ,]", name)[0]
    counted = "poisson" in (options.get("family"), options.get("loss"))
    return rp.spec.online_bagging_regressor(
        "m",
        features=_names(1 if kind == "isotonic" else k),
        targets=["count" if counted else "y"],
        base={"type": kind, **options},
        weight="w",
        **_decay(kind, kw),
        **({} if kw.get("method") == "oza" else {"adwin_delta": 0.3}),
        **kw,
    )


def _classifier(wrapper: str, kind: str, k: int, **kw: Any) -> dict:
    return getattr(rp.spec, f"online_{wrapper}_classifier")(
        "m",
        features=_names(k),
        label="lab",
        classes=["a", "b"],
        base={"type": kind, **CLASSIFIERS[kind]},
        weight="w",
        **_decay(kind, kw),
        **({} if kw.get("method") == "oza" else {"adwin_delta": 0.3}),
        **kw,
    )


SWEEP = [
    pytest.param(_regressor(n, 4, method=m, emit_n_replaced=m != "oza"), id=f"{n}-{m}")
    for n in REGRESSORS
    for m in ("oza", "adwin", "leveraging")
] + [
    pytest.param(
        _classifier(w, n, 4, method=m, emit_n_replaced=m in ("adwin", "leveraging")),
        id=f"{w}-{n}-{m}",
    )
    for n in CLASSIFIERS
    for w, methods in (
        ("bagging", ("oza", "adwin", "leveraging")),
        ("boosting", ("oza", "adwin", "bole")),
    )
    for m in methods
]


def _loads_what_it_saves(spec: dict, path: Path, step: int) -> None:
    df = _rows(4, 200)
    whole = rp.fit_predict(df, [spec])["m"]
    bank = rp.ModelBank([spec])
    for i in range(0, df.height, step):
        bank.fit_predict(df.slice(i, step))
        bank.save(path)
        assert path.stat().st_size <= CAP + FILE, i
        loaded = rp.ModelBank.load(path)
        done = i + step
        if done % 40 == 0:
            rest = loaded.fit_predict(df.slice(done))["m"]
            assert rest.equals(whole.slice(done), null_equal=True), i


@pytest.mark.parametrize("spec", SWEEP)
def test_every_base_loads_what_it_saves(spec, tmp_path):
    _loads_what_it_saves(spec, tmp_path / "bag.state", 20)


@pytest.mark.extended(reason="a save and a load at each of 200 rows, 3 s a base and method")
@pytest.mark.parametrize("spec", SWEEP)
def test_every_base_loads_what_it_saves_at_every_row(spec, tmp_path):
    _loads_what_it_saves(spec, tmp_path / "bag.state", 1)


# ---------------------------------------------------------------------------
# sgd under the Huber loss


@pytest.mark.parametrize("method", ["oza", "adwin", "leveraging"])
def test_an_sgd_bases_refit_is_inside_the_wrappers_cap(method, tmp_path):
    """Ten members of 20 features under 256 KB. The model alone holds up to
    1,000 rows of 20 features for its refit, 168 KB; ten such saved 1.6 MB."""
    df = _rows(20, 1_500, seed=1)
    kw = {"method": method, "emit_n_replaced": method != "oza"}
    spec = _regressor("sgd huber", 20, max_state_bytes=CAP, **kw)
    path = tmp_path / "bag.state"
    whole = rp.fit_predict(df, [spec])["m"]
    bank = rp.ModelBank([spec])
    for i in range(0, df.height, 25):
        bank.fit_predict(df.slice(i, 25))
        bank.save(path)
        assert path.stat().st_size <= CAP + FILE, i
        rest = rp.ModelBank.load(path).fit_predict(df.slice(i + 25))["m"]
        assert rest.equals(whole.slice(i + 25), null_equal=True), i
    if method != "oza":
        assert whole.struct.field("n_replaced")[-1] > 0


def test_a_boosted_refit_is_inside_the_wrappers_cap(tmp_path):
    """Boosting takes classifiers, of which `glm` holds the rows of a refit."""
    df = _rows(20, 600, seed=2)
    for method in ("oza", "adwin", "bole"):
        spec = _classifier("boosting", "glm", 20, method=method, max_state_bytes=CAP)
        path = tmp_path / "boost.state"
        whole = rp.fit_predict(df, [spec])["m"]
        bank = rp.ModelBank([spec])
        for i in range(0, df.height, 25):
            bank.fit_predict(df.slice(i, 25))
            bank.save(path)
            assert path.stat().st_size <= CAP + FILE, (method, i)
            rest = rp.ModelBank.load(path).fit_predict(df.slice(i + 25))["m"]
            assert rest.equals(whole.slice(i + 25), null_equal=True), (method, i)


# ---------------------------------------------------------------------------
# krls's dictionary


def _atoms(path: Path) -> set[int]:
    """Every ``max_atoms`` in the saved members and the copy a replacement
    starts from. msgpack writes an integer under 128 as its own byte, and
    ``None``, which the spec's own may be, as one above."""
    raw = path.read_bytes()
    return {raw[at.end()] for at in re.finditer(rb"max_atoms", raw) if raw[at.end()] < 128}


def _surface(n: int, k: int = 2, seed: int = 3) -> pl.DataFrame:
    """A surface a kernel of width 1 needs a hundred atoms for, whose level
    turns half way."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(-3.0, 3.0, (n, k))
    y = np.sin(2.0 * x[:, 0]) * np.cos(x[:, -1]) + 0.3 * rng.standard_normal(n)
    y[n // 2 :] += 5.0
    return pl.DataFrame({**{f: x[:, j] for j, f in enumerate(_names(k))}, "y": y, "w": 1.0})


def _krls(k: int = 2, base: dict[str, Any] | None = None, **kw: Any) -> dict:
    return rp.spec.online_bagging_regressor(
        "m", features=_names(k), targets=["y"], base={"type": "krls", **(base or {})}, **kw
    )


def _held(k: int, m: int, width_given: bool) -> float:
    """The docstring's count of a member of ``m`` atoms, one target."""
    scale = 0 if width_given else 128 + 32 * k
    return 9 / 8 * (1024 + scale + 8 * (m * (m + 1) + m * k + 4 * m + 4))


@pytest.mark.parametrize("base", [{}, {"gamma": 1.0}], ids=["measured width", "given width"])
@pytest.mark.parametrize("method", ["oza", "adwin"])
def test_a_krls_bases_default_dictionary_fits_a_share(method, base, tmp_path):
    """The atoms are set where the bank is built, by the docstring's count,
    and saved: a stream resumed goes on to the bit, a replaced member too."""
    kw = {} if method == "oza" else {"adwin_delta": 0.3, "emit_n_replaced": True}
    spec = _krls(base=base, method=method, **kw)
    df = _surface(1_200)
    whole = rp.fit_predict(df, [spec])["m"]
    path = tmp_path / "bag.state"
    bank = rp.ModelBank([spec])
    seen = set()
    for i in range(0, df.height, 60):
        bank.fit_predict(df.slice(i, 60))
        bank.save(path)
        assert path.stat().st_size <= CAP + FILE, i
        seen |= _atoms(path)
        rest = rp.ModelBank.load(path).fit_predict(df.slice(i + 60))["m"]
        assert rest.equals(whole.slice(i + 60), null_equal=True), i
    (m,) = seen
    detector = 0 if method == "oza" else 1_040
    assert _held(2, m, bool(base)) <= (CAP - 64) / 10 - 8 - detector
    # The most atoms that fit: one more, given, is refused, and `m` is not.
    _krls(base={**base, "max_atoms": m}, method=method, **kw)
    with pytest.raises(ValueError, match=f"lower max_atoms in base to at most {m},"):
        _krls(base={**base, "max_atoms": m + 1}, method=method, **kw)
    if method != "oza":
        assert whole.struct.field("n_replaced")[-1] > 0


def test_a_larger_cap_holds_krlss_own_default(tmp_path):
    bank = rp.ModelBank([_krls(base={"gamma": 1.0}, max_state_bytes=1 << 20)])
    bank.fit_predict(_surface(100))
    bank.save(tmp_path / "bag.state")
    assert _atoms(tmp_path / "bag.state") == {100}


def test_a_dictionary_the_table_sets_is_never_cut(tmp_path):
    """It is held as given, or refused by its bytes with both remedies, and
    each remedy works as named."""
    bank = rp.ModelBank([_krls(base={"max_atoms": 20})])
    bank.fit_predict(_surface(100))
    bank.save(tmp_path / "bag.state")
    assert _atoms(tmp_path / "bag.state") == {20}

    says = (
        r"10 members need \d+ bytes, past max_state_bytes \(262144\)\. Raise "
        r"max_state_bytes to at least (\d+), lower max_atoms in base to at most (\d+), or"
    )
    with pytest.raises(ValueError, match=says) as e:
        _krls(base={"max_atoms": 80})
    cap, atoms = map(int, re.search(says, str(e.value)).groups())  # type: ignore[union-attr]
    _krls(base={"max_atoms": 80}, max_state_bytes=cap)
    _krls(base={"max_atoms": atoms})
    with pytest.raises(ValueError, match=f"at least {cap}, lower max_atoms in base to at most 79"):
        _krls(base={"max_atoms": 80}, max_state_bytes=cap - 1)
    with pytest.raises(ValueError, match=f"lower max_atoms in base to at most {atoms}, or"):
        _krls(base={"max_atoms": atoms + 1})


def test_a_width_a_share_cannot_measure_is_refused():
    """The sketches that measure the kernel's width take some 5 KB a feature
    before the first atom, past a tenth of 256 KB at six. No dictionary is
    small enough then, so the refusal names the width, which needs none when
    given, and a dictionary only where the table's own would not fit then."""
    with pytest.raises(ValueError, match=r"10 members need \d+ bytes, past") as e:
        _krls(6)
    assert ", set gamma in base, or" in str(e.value)
    assert "max_atoms" not in str(e.value)
    need = int(re.search(r"at least (\d+)", str(e.value))[1])  # type: ignore[index]
    _krls(6, max_state_bytes=need)
    _krls(6, base={"gamma": 0.5})
    with pytest.raises(ValueError, match="set gamma in base with max_atoms at most") as e:
        _krls(6, base={"max_atoms": 90})
    atoms = int(re.search(r"max_atoms at most (\d+)", str(e.value))[1])  # type: ignore[index]
    _krls(6, base={"max_atoms": atoms, "gamma": 0.5})
    with pytest.raises(ValueError, match="lower max_atoms in base"):
        _krls(6, base={"max_atoms": atoms + 1, "gamma": 0.5})


# ---------------------------------------------------------------------------
# Refusals


@pytest.mark.parametrize(
    ("base", "says"),
    [
        ({"type": "krls", "window_rows": 50}, "window_rows"),
        ({"type": "krls", "window_size": 50.0}, "window_size"),
        ({"type": "sgd", "loss": "huber", "huber_refit_span": 50.0}, "huber_refit_span"),
        ({"type": "sgd", "loss": "huber", "refit_budget": 1.0}, "refit_budget"),
    ],
)
def test_a_window_or_a_clocked_refit_is_refused_by_name(base, says):
    with pytest.raises(ValueError, match=says):
        rp.spec.online_bagging_regressor("m", features=["f0"], targets=["y"], base=base)
