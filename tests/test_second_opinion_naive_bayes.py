"""``ew_class``'s discrete naive Bayes likelihoods held to scikit-learn and river.

Every form keeps decayed weighted counts, so its fit at a row is scikit-learn's
estimator of the same name fitted on every learned row before it with
``sample_weight`` equal to the row's weight times ``0.5 ** (age / half_life)``,
``age`` the clock from the learned row to the predicted one, and the same
``alpha``, ``binarize`` and ``norm``: ``MultinomialNB``, ``BernoulliNB``,
``ComplementNB`` and ``CategoricalNB`` (``min_categories`` set to the declared
counts). The estimator is refitted from the raw rows at each predicted row, so it
shares no arithmetic with the model's mean-form counts. A class no learned row has
carried is not one of scikit-learn's ``classes_``: the model gives it posterior
exactly 0. Under a window of clock units without decay, the rows are those of age
under the window. river's ``naive_bayes`` estimators are a second opinion row for
row at no decay and unit weights.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pytest
from river import naive_bayes as river_nb
from sklearn.naive_bayes import BernoulliNB, CategoricalNB, ComplementNB, MultinomialNB

from rheon import polars as rp

TIER = "essential"

CLASSES = ["a", "b", "c"]
P = 4
CATS = [3, 2, 4, 3]


def _stream(likelihood: str, seed: int, n: int = 160, unit: bool = False):
    """Counts, real values or codes whose distribution moves with the class,
    irregular clock gaps, uneven and zero weights and null labels (or unit
    weights and every row labelled, for river)."""
    rng = np.random.default_rng(808_000 + seed)
    y = rng.integers(len(CLASSES), size=n)
    if likelihood in ("multinomial", "complement"):
        rates = rng.uniform(0.2, 4.0, size=(len(CLASSES), P))
        x = rng.poisson(rates[y]).astype(float)
        # Fractional counts are counts too (a tf-idf weight).
        x[rng.random(n) < 0.2] *= 0.5
    elif likelihood == "bernoulli":
        shift = rng.normal(0.0, 1.0, size=(len(CLASSES), P))
        x = shift[y] + rng.normal(0.0, 1.0, size=(n, P))
    else:
        probs = [rng.dirichlet(np.ones(m), size=len(CLASSES)) for m in CATS]
        x = np.column_stack(
            [[rng.choice(m, p=probs[j][c]) for c in y] for j, m in enumerate(CATS)]
        ).astype(float)
    dt = rng.uniform(0.2, 2.5, size=n)
    dt[0] = 0.0
    t = np.cumsum(dt)
    if unit:
        w = np.ones(n)
        lab = np.ones(n, dtype=bool)
    else:
        w = rng.uniform(0.3, 2.0, size=n)
        w[rng.random(n) < 0.08] = 0.0
        lab = rng.random(n) > 0.1
    return x, y, t, w, lab


def _estimator(likelihood: str, alpha: float, binarize: float, norm: bool):
    if likelihood == "multinomial":
        return MultinomialNB(alpha=alpha)
    if likelihood == "bernoulli":
        return BernoulliNB(alpha=alpha, binarize=binarize)
    if likelihood == "complement":
        return ComplementNB(alpha=alpha, norm=norm)
    return CategoricalNB(alpha=alpha, min_categories=np.array(CATS))


def _frame(x, y, t, w, lab) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "t": t,
            "w": w,
            "lab": [CLASSES[c] if keep else None for c, keep in zip(y, lab, strict=True)],
            **{f"x{j}": x[:, j] for j in range(P)},
        },
        schema={"t": pl.Float64, "w": pl.Float64, "lab": pl.String}
        | {f"x{j}": pl.Float64 for j in range(P)},
    )


def _run(likelihood: str, frame: pl.DataFrame, **kw) -> np.ndarray:
    extra = {"n_categories": CATS} if likelihood == "categorical" else {}
    spec = rp.spec.ew_class(
        "nb",
        features=[f"x{j}" for j in range(P)],
        label="lab",
        classes=CLASSES,
        likelihood=likelihood,
        clock="t",
        gap_cap=100.0,
        weight="w",
        min_weight=0.0,
        **extra,
        **kw,
    )
    out = rp.ModelBank([spec]).fit_predict(frame).select("nb").unnest("nb")
    return np.column_stack([out[f"p_{c}"].to_numpy() for c in CLASSES])


def _sklearn_rows(likelihood, x, y, t, w, lab, *, half_life, window, alpha, binarize, norm):
    """Each row's posteriors from scikit-learn refitted on the rows before it."""
    out = np.full((len(y), len(CLASSES)), np.nan)
    for i in range(len(y)):
        age = t[i] - t[:i]
        sw = w[:i] * np.power(0.5, age / half_life)
        keep = lab[:i] & (w[:i] > 0)
        if window is not None:
            keep &= age < window
        if not keep.any():
            continue
        est = _estimator(likelihood, alpha, binarize, norm)
        est.fit(x[:i][keep], y[:i][keep], sample_weight=sw[keep])
        p = est.predict_proba(x[i : i + 1])[0]
        row = np.zeros(len(CLASSES))
        row[est.classes_] = p
        out[i] = row
    return out


CASES = [
    ("multinomial", {"alpha": 1.0}),
    ("multinomial", {"alpha": 0.3}),
    ("bernoulli", {"alpha": 1.0, "binarize": 0.0}),
    ("bernoulli", {"alpha": 0.5, "binarize": 0.4}),
    ("complement", {"alpha": 1.0}),
    ("complement", {"alpha": 0.7, "norm": True}),
    ("categorical", {"alpha": 1.0}),
    ("categorical", {"alpha": 2.5}),
]


@pytest.mark.parametrize("half_life", [math.inf, 6.0])
@pytest.mark.parametrize(("likelihood", "kw"), CASES)
def test_each_likelihood_is_sklearns_fit_on_the_decayed_weights(likelihood, kw, half_life):
    """At no decay and under decay, every row's posteriors are scikit-learn's
    estimator fitted on the rows before it, weighted by their decay to the
    row: within 1e-12 absolute, where the two differ only in the order of their
    sums and the mean form's rounding."""
    seed = CASES.index((likelihood, kw)) + (0 if math.isinf(half_life) else 100)
    x, y, t, w, lab = _stream(likelihood, seed=seed)
    got = _run(likelihood, _frame(x, y, t, w, lab), half_life=half_life, **kw)
    want = _sklearn_rows(
        likelihood,
        x,
        y,
        t,
        w,
        lab,
        half_life=half_life,
        window=None,
        alpha=kw["alpha"],
        binarize=kw.get("binarize", 0.0),
        norm=kw.get("norm", False),
    )
    ready = ~np.isnan(want[:, 0])
    assert np.isnan(got[~ready]).all()
    assert ready.sum() > 100
    err = np.max(np.abs(got[ready] - want[ready]))
    assert err < 1e-12, f"{likelihood} {kw} half_life={half_life}: {err:.3e}"


@pytest.mark.parametrize("likelihood", ["multinomial", "bernoulli", "complement", "categorical"])
def test_a_window_is_sklearns_fit_on_the_rows_inside_it(likelihood):
    """Under ``window_size`` with no decay, a row's posteriors are scikit-learn's
    fit on the learned rows of age under the window."""
    x, y, t, w, lab = _stream(likelihood, seed=11)
    got = _run(likelihood, _frame(x, y, t, w, lab), half_life=math.inf, window_size=12.0)
    want = _sklearn_rows(
        likelihood,
        x,
        y,
        t,
        w,
        lab,
        half_life=math.inf,
        window=12.0,
        alpha=1.0,
        binarize=0.0,
        norm=False,
    )
    ready = ~np.isnan(want[:, 0])
    assert ready.sum() > 100
    assert np.max(np.abs(got[ready] - want[ready])) < 1e-11


@pytest.mark.parametrize(
    ("likelihood", "estimator"),
    [
        ("multinomial", lambda: river_nb.MultinomialNB(alpha=1.0)),
        ("bernoulli", lambda: river_nb.BernoulliNB(alpha=1.0, true_threshold=0.0)),
    ],
)
def test_river_agrees_row_for_row_at_no_decay(likelihood, estimator):
    """river's estimators, learned one row at a time and read before each row,
    give the same posteriors at no decay and unit weights. river counts a
    feature only once it has seen it, so the comparison starts at the first
    row every feature has appeared on (a value of 0 is a feature seen)."""
    x, y, t, w, lab = _stream(likelihood, seed=5, unit=True)
    got = _run(likelihood, _frame(x, y, t, w, lab), half_life=math.inf)
    model = estimator()
    # river's Bernoulli adds 1e-9 to each probability before its log, which
    # moves a posterior by about that much; its multinomial adds nothing.
    tol = 1e-8 if likelihood == "bernoulli" else 1e-12
    seen: set[int] = set()
    compared = 0
    for i in range(len(y)):
        xi = {f"x{j}": float(x[i, j]) for j in range(P)}
        if len(seen) == len(CLASSES):
            proba = model.predict_proba_one(xi)
            want = np.array([proba.get(c, 0.0) for c in range(len(CLASSES))])
            assert np.max(np.abs(got[i] - want)) < tol, f"row {i}: {got[i]} {want}"
            compared += 1
        model.learn_one(xi, int(y[i]))
        seen.add(int(y[i]))
    assert compared > 100


def test_a_row_the_likelihood_cannot_read_is_withheld_and_learns_nothing():
    """A negative count (multinomial, complement) or a code outside its
    feature's categories (categorical) reports nothing, names its reason and
    teaches nothing: the rows after it read as after a row of weight 0. A row
    of positive weight moves the clock, so the refused row's decay is taken at
    it where a row of weight 0 leaves it to the next row; the two agree to the
    rounding of one decay factor taken in two steps or one."""
    for likelihood, bad, reason in [
        ("multinomial", -1.0, "feature_negative"),
        ("complement", -2.0, "feature_negative"),
        ("categorical", 7.0, "feature_not_a_category"),
        ("categorical", 0.5, "feature_not_a_category"),
    ]:
        x, y, t, w, lab = _stream(likelihood, seed=3, n=60)
        x_bad = x.copy()
        x_bad[30, 1] = bad
        w_zero = w.copy()
        w_zero[30] = 0.0
        extra = {"n_categories": CATS} if likelihood == "categorical" else {}
        spec = rp.spec.ew_class(
            "nb",
            features=[f"x{j}" for j in range(P)],
            label="lab",
            classes=CLASSES,
            likelihood=likelihood,
            half_life=10.0,
            clock="t",
            gap_cap=100.0,
            weight="w",
            min_weight=0.0,
            **extra,
        )
        out = rp.ModelBank([spec]).fit_predict(_frame(x_bad, y, t, w, lab)).unnest("nb")
        ref = rp.ModelBank([spec]).fit_predict(_frame(x, y, t, w_zero, lab)).unnest("nb")
        assert out["withheld_reason"][30] == reason, likelihood
        assert out["class"][30] is None
        cols = [f"p_{c}" for c in CLASSES]
        got = out.slice(31).select(cols).to_numpy()
        want = ref.slice(31).select(cols).to_numpy()
        assert np.max(np.abs(got - want)) < 1e-12, likelihood
        # `weight_sum` is read before the row's own decay: at the row after
        # the refused one it has taken the refused row's step already.
        got = out["weight_sum"].slice(32).to_numpy()
        want = ref["weight_sum"].slice(32).to_numpy()
        assert np.max(np.abs(got / want - 1.0)) < 1e-14, likelihood


def test_coef_is_each_class_mean_of_what_it_counts():
    """``coef`` holds each class's mean of what its likelihood counts: one entry
    per category under categorical, named ``<feature>=<code>``."""
    x, y, t, w, lab = _stream("categorical", seed=9, n=80, unit=True)
    spec = rp.spec.ew_class(
        "nb",
        features=[f"x{j}" for j in range(P)],
        label="lab",
        classes=CLASSES,
        likelihood="categorical",
        n_categories=CATS,
        half_life=math.inf,
        min_weight=0.0,
    )
    bank = rp.ModelBank([spec])
    bank.fit(_frame(x, y, t, w, lab))
    coef = bank.coef()
    terms = coef["term"].unique(maintain_order=True).to_list()
    assert terms == [f"x{j}={c}" for j, m in enumerate(CATS) for c in range(m)]
    for ci, c in enumerate(CLASSES):
        rows = x[y == ci]
        want = [float(np.mean(rows[:, j] == k)) for j, m in enumerate(CATS) for k in range(m)]
        got = coef.filter(pl.col("class") == c)["coef"].to_list()
        assert np.max(np.abs(np.array(got) - np.array(want))) < 1e-14


def test_settings_a_likelihood_does_not_read_are_refused():
    base = {"features": ["x0"], "label": "lab", "classes": CLASSES, "half_life": 5.0}
    for kw, words in [
        ({"likelihood": "multinomial", "binarize": 0.5}, "binarize applies only"),
        ({"alpha": 0.5, "precision_prior": 0.1}, "applies only under a naive Bayes likelihood"),
        ({"likelihood": "categorical"}, "needs n_categories"),
        ({"likelihood": "bernoulli", "precision_prior": 0.1}, "precision_prior"),
        ({"likelihood": "bernoulli", "covariance_type": "tied"}, "covariance_type"),
        ({"likelihood": "complement", "priors": [0.2, 0.3, 0.5]}, "reads no class prior"),
        ({"likelihood": "multinomial", "alpha": 0.0}, "alpha must be finite and above 0"),
        (
            {"likelihood": "categorical", "n_categories": [100_000]},
            "raise max_state_bytes",
        ),
    ]:
        with pytest.raises(ValueError, match=words):
            rp.ModelBank([rp.spec.ew_class("nb", **base, **kw)])
    # A written max_state_bytes is the cap.
    rp.ModelBank(
        [
            rp.spec.ew_class(
                "nb",
                **base,
                likelihood="categorical",
                n_categories=[100_000],
                max_state_bytes=1 << 30,
            )
        ]
    )


LIKELIHOODS = ["multinomial", "bernoulli", "complement", "categorical"]


def _spec(likelihood: str, **kw):
    extra = {"n_categories": CATS} if likelihood == "categorical" else {}
    return rp.spec.ew_class(
        "nb",
        features=[f"x{j}" for j in range(P)],
        label="lab",
        classes=CLASSES,
        likelihood=likelihood,
        clock="t",
        gap_cap=100.0,
        weight="w",
        min_weight=0.0,
        **extra,
        **kw,
    )


@pytest.mark.parametrize("window", [None, 12.0])
@pytest.mark.parametrize("likelihood", LIKELIHOODS)
def test_one_chunk_or_many_give_the_same_rows(likelihood, window):
    """Hard rule 3, and a save mid-stream: the stream fed whole, in chunks of
    one and seven rows, or saved and loaded at row 61, gives every field to
    the bit (``coef``, emitted on each chunk's last row, where both have it)."""
    x, y, t, w, lab = _stream(likelihood, seed=21)
    frame = _frame(x, y, t, w, lab)
    kw = {"half_life": 8.0} if window is None else {"half_life": math.inf, "window_size": window}
    spec = _spec(likelihood, **kw)
    whole = rp.ModelBank([spec]).fit_predict(frame).unnest("nb")
    has = whole["coef"].is_not_null()
    for size in (1, 7):
        bank = rp.ModelBank([spec])
        parts = pl.concat(
            [bank.fit_predict(frame.slice(i, size)) for i in range(0, frame.height, size)]
        ).unnest("nb")
        assert parts.drop("coef").equals(whole.drop("coef"), null_equal=True), size
        assert parts.filter(has)["coef"].equals(whole.filter(has)["coef"]), size
    a = rp.ModelBank([spec])
    head = a.fit_predict(frame.head(61))
    b = rp.ModelBank.load_bytes(a.save_bytes(), [spec])
    resumed = pl.concat([head, b.fit_predict(frame.slice(61))]).unnest("nb")
    assert resumed.drop("coef").equals(whole.drop("coef"), null_equal=True)


@pytest.mark.parametrize("likelihood", LIKELIHOODS)
def test_a_row_of_weight_zero_is_not_there_for_the_rows_after_it(likelihood):
    """Hard rule 9: rows of weight 0 put between the stream's rows, with their
    own features and labels, leave every other row's output as it was."""
    x, y, t, w, lab = _stream(likelihood, seed=33, n=80)
    xz, yz, _, _, _ = _stream(likelihood, seed=34, n=80)
    base = _frame(x, y, t, w, lab).with_columns(pl.lit(False).alias("extra"))
    # Each extra row stands halfway to the next row, at weight 0.
    mid = np.append((t[:-1] + t[1:]) / 2, t[-1] + 0.5)
    extra = _frame(xz, yz, mid, np.zeros_like(w), np.ones_like(lab)).with_columns(
        pl.lit(True).alias("extra")
    )
    both = pl.concat([base, extra]).sort("t", maintain_order=True)
    spec = _spec(likelihood, half_life=8.0)
    ref = rp.ModelBank([spec]).fit_predict(base.drop("extra")).unnest("nb")
    got = rp.ModelBank([spec]).fit_predict(both.drop("extra")).unnest("nb").filter(~both["extra"])
    cols = [f"p_{c}" for c in CLASSES] + ["weight_sum"]
    a = got.select(cols).to_numpy()
    b = ref.select(cols).to_numpy()
    assert np.array_equal(np.isnan(a), np.isnan(b))
    ok = ~np.isnan(b)
    assert np.max(np.abs(a[ok] - b[ok]) / np.maximum(1.0, np.abs(b[ok]))) < 1e-13
