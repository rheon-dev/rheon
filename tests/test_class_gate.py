"""Which rows ``multinomial`` and ``ordinal`` serve, scored against the truth.

Each stream is drawn from its own coefficients, so the excess log loss of a
served row, ``KL(p_true || p)``, is known exactly. A gate is judged by the
share of rows it serves and by what those rows' probabilities cost: it must
serve a stream one of whose classes is rare, and must not open on the
overconfident rows of a fit with too few rows a coefficient. The statistic
itself is held in ``crates/rheon-core/src/class_risk/tests.rs``, and each
model's reading of it in its ``gate_tests.rs``.

The scored rows are the stream's own: a row is predicted before its label is
read, so each is a fresh row to the fit. Rows before a fifth of the stream
are left out, as the start is not what these hold.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp

TIER = "extended"

pytestmark = pytest.mark.extended(reason="ten streams of 1,000 to 4,000 rows a case")

STREAMS = 10
INF = float("inf")


@dataclass(frozen=True)
class Draw:
    """Streams of one kind: ``p_true`` and the frame, a group a stream."""

    kind: str
    classes: int
    features: int
    frame: pl.DataFrame
    truth: np.ndarray

    def spec(self, **kw) -> dict:
        build = getattr(rp.spec, self.kind)
        return build(
            "m",
            features=[f"x{i}" for i in range(self.features)],
            label="y",
            classes=[str(c) for c in range(self.classes)],
            group="g",
            coef_every=0,
            **kw,
        )


@dataclass(frozen=True)
class Scored:
    served: np.ndarray
    excess: np.ndarray
    coef: np.ndarray
    probs: np.ndarray

    def share(self, rows) -> float:
        return float(self.served[:, rows].mean())

    def cost(self, rows) -> float:
        return float(self.excess[:, rows][self.served[:, rows]].mean())


def multinomial_truth(rng, x, shares, scale):
    """Slopes N(0, scale² / k) a class; the intercepts hold the classes near
    their shares."""
    c, k = len(shares), x.shape[1]
    slopes = rng.normal(size=(c, k)) * scale / np.sqrt(k)
    a = np.log(shares)
    z0 = x @ slopes.T
    for _ in range(200):
        z = z0 + a
        p = np.exp(z - z.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        a = a + 0.7 * (np.log(shares) - np.log(p.mean(axis=0)))
    return a, slopes


def softmax(z):
    p = np.exp(z - z.max(axis=1, keepdims=True))
    return p / p.sum(axis=1, keepdims=True)


#: Each latent distribution of `ordinal`: a draw of it, and its cdf.
LINKS = {
    "probit": (lambda rng, n: rng.normal(size=n), np.vectorize(NormalDist().cdf)),
    "logit": (lambda rng, n: rng.logistic(size=n), lambda u: 1 / (1 + np.exp(-u))),
    "cloglog": (lambda rng, n: -rng.gumbel(size=n), lambda u: -np.expm1(-np.exp(u))),
}


def draw(
    kind,
    k,
    shares,
    n,
    *,
    scale=1.0,
    seed=0,
    dies_at=None,
    vanishes_at=None,
    streams=STREAMS,
    link="logit",
):
    """``streams`` groups of ``n`` rows, features ``N(0, I)``; the slopes 0
    from ``dies_at``, or no row of the last class from ``vanishes_at``."""
    shares = np.asarray(shares, float)
    c = len(shares)
    frames, truths = [], []
    for g in range(streams):
        rng = np.random.default_rng([seed, g])
        x = rng.normal(size=(n, k))
        on = np.ones(n) if dies_at is None else (np.arange(n) < dies_at).astype(float)
        if kind == "multinomial":
            a, b = multinomial_truth(rng, x[:2000], shares, scale)
            p = softmax(a + on[:, None] * (x @ b.T))
        else:
            b = rng.normal(size=k) * scale / np.sqrt(k)
            noise, cdf = LINKS[link]
            latent = np.sort(x @ b + noise(rng, n))
            cuts = latent[(np.cumsum(shares)[:-1] * n).astype(int)]
            eta = on * (x @ b)
            f = cdf(cuts[None, :] - eta[:, None])
            p = np.diff(np.column_stack([np.zeros(n), f, np.ones(n)]), axis=1)
        if vanishes_at is not None:
            p[vanishes_at:, -1] = 0.0
            p /= p.sum(axis=1, keepdims=True)
        y = (rng.random(n)[:, None] > p.cumsum(axis=1)[:, :-1]).sum(axis=1)
        frames.append(
            pl.DataFrame({f"x{i}": x[:, i] for i in range(k)}).with_columns(
                y=pl.Series(y).cast(pl.String), g=pl.lit(g), t=pl.int_range(n)
            )
        )
        truths.append(p)
    return Draw(kind, c, k, pl.concat(frames), np.stack(truths))


def score(d: Draw, half_life: float, **kw) -> Scored:
    out = rp.ModelBank([d.spec(half_life=half_life, **kw)]).fit_predict(d.frame).unnest("m")
    p = out.select(f"p_{c}" for c in range(d.classes)).to_numpy().reshape(d.truth.shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(d.truth > 0, d.truth * (np.log(d.truth) - np.log(p)), 0.0)
    served = ~np.isnan(p[:, :, 0])
    streams = served.shape
    # The class, every probability and the reason open and shut together.
    np.testing.assert_array_equal(out["class"].is_null().to_numpy().reshape(streams), ~served)
    assert (np.isnan(p).all(axis=2) == ~served).all()
    np.testing.assert_array_equal(
        (out["withheld_reason"] == "not_identified").fill_null(False).to_numpy().reshape(streams),
        ~served,
    )
    coef = out["coef"].is_not_null().to_numpy().reshape(streams)
    return Scored(served, terms.sum(axis=2), coef, p)


def even(c: int) -> list[float]:
    return [1 / c] * c


def rare(c: int, share: float) -> list[float]:
    return [(1 - share) / (c - 1)] * (c - 1) + [share]


@pytest.mark.parametrize("kind", ["multinomial", "ordinal"])
def test_a_rare_class_does_not_shut_the_gate(kind):
    """A class of 0.1% leaves the others' probabilities sound: held to every
    class's share instead, the gate served 1.5% and 2.6% of these rows."""
    d = draw(kind, 2, rare(4, 0.001), 4_000, seed=1)
    for se_gate in ("log_odds", "probability"):
        s = score(d, 100.0, se_gate=se_gate)
        rows = slice(800, None)
        assert s.share(rows) >= 0.98, (se_gate, s.share(rows))
        assert s.cost(rows) <= 0.02, (se_gate, s.cost(rows))
        # The coefficients wait for the class all the same.
        assert s.coef[:, rows].mean() < 0.5


@pytest.mark.parametrize("se_gate", ["log_odds", "probability"])
def test_an_overfitted_fit_stays_shut(se_gate):
    """4 even classes on 10 features: 33 coefficients on 14 rows of Kish
    weight at a half-life of 5, and on 58 at 20. Weighed by its own fitted
    probabilities, such a fit's error reads small on its most overconfident
    rows, which erred 1.56 and 0.46 nats."""
    d = draw("multinomial", 10, even(4), 2_000, seed=2)
    rows = slice(400, None)
    assert score(d, 5.0, se_gate=se_gate).share(rows) <= 0.01
    s = score(d, 20.0, se_gate=se_gate)
    assert s.share(rows) <= 0.02
    if s.served[:, rows].sum() >= 200:
        assert s.cost(rows) <= 1 / 8


@pytest.mark.parametrize("se_gate", ["log_odds", "probability"])
def test_an_overfitted_ordinal_fit_stays_shut(se_gate):
    d = draw("ordinal", 10, even(2), 2_000, seed=3)
    assert score(d, 5.0, se_gate=se_gate).share(slice(400, None)) <= 0.02


def test_a_class_that_vanishes_leaves_the_others_served():
    """Held to every class's share, the gate shut for good here."""
    d = draw("multinomial", 2, even(4), 2_000, seed=4, vanishes_at=1_000)
    s = score(d, 20.0)
    rows = slice(1_300, None)
    assert s.share(rows) >= 0.5, s.share(rows)
    assert s.cost(rows) <= 0.07, s.cost(rows)
    # The coefficients, by contrast, wait for a class of no rows.
    assert not s.coef[:, rows].any()


@pytest.mark.parametrize("kind", ["multinomial", "ordinal"])
def test_the_coefficients_and_the_probabilities_wait_apart(kind):
    """``coef`` asks that the rows place every class and reads no feature: a
    rare class withholds it on rows whose probabilities are served, and even
    classes on many features give it on rows whose probabilities are not."""
    s = score(draw(kind, 2, rare(4, 0.001), 1_000, seed=7), 100.0)
    assert (s.served & ~s.coef).any()
    s = score(draw(kind, 10, even(4), 1_000, seed=8), 20.0)
    assert (s.coef & ~s.served).any()


def test_a_sharp_row_is_served_by_its_probability_and_not_by_its_log_odds():
    d = draw("multinomial", 2, even(4), 2_000, scale=5.0, seed=5)
    rows = slice(400, None)
    by_p = score(d, 20.0, se_gate="probability")
    by_z = score(d, 20.0)
    assert by_p.share(rows) >= 0.6, by_p.share(rows)
    assert by_p.cost(rows) <= 0.05, by_p.cost(rows)
    assert by_z.share(rows) <= 0.1, by_z.share(rows)
    # The probabilities themselves are the same, and the default serves no
    # row the other withholds.
    assert not (by_z.served & ~by_p.served).any()
    np.testing.assert_array_equal(by_z.probs[by_z.served], by_p.probs[by_z.served])


@pytest.mark.parametrize("link", ["probit", "cloglog"])
@pytest.mark.parametrize("half_life", [200.0, INF])
def test_the_default_serves_a_sound_fit_under_every_link(link, half_life):
    """Past the logit a class's log-odds grow unsure in a tail whatever the
    rows. Read at the row, that shut the default on 31% of a cloglog's rows
    with no half-life; read on the link's scale it does not, and the rows
    served cost no more than every row does."""
    d = draw("ordinal", 3, even(4), 3_000, seed=9, link=link)
    rows = slice(600, None)
    s = score(d, half_life, link=link)
    assert s.share(rows) >= 0.95, s.share(rows)
    every = score(d, half_life, link=link, max_se=INF)
    assert s.cost(rows) <= 1.05 * every.cost(rows), (s.cost(rows), every.cost(rows))


@pytest.mark.parametrize("kind", ["multinomial", "ordinal"])
def test_the_stream_contracts_on_a_rare_class(kind):
    """The gate reads the class weights and the last step's factor, so the
    chunks, a save, the row's own label and a row of weight 0 are each held
    on a stream whose rare class comes and goes."""
    d = draw(kind, 2, rare(4, 0.01), 900, seed=6, streams=2)
    df = d.frame.with_columns(w=pl.lit(1.0)).sort("t", "g")
    spec = d.spec(half_life=20.0, weight="w")
    whole = rp.ModelBank([spec]).fit_predict(df)
    p = whole.unnest("m")["p_0"]
    assert 0 < p.is_null().sum() < p.len()
    for size in (1, 113):
        bank = rp.ModelBank([spec])
        parts = [bank.fit_predict(df[i : i + size]) for i in range(0, df.height, size)]
        assert pl.concat(parts).equals(whole), size
    # Saved and resumed: the factor the gate reads is formed from the state.
    bank = rp.ModelBank([spec])
    first = bank.fit_predict(df[:1_001])
    rest = rp.ModelBank.load_bytes(bank.save_bytes()).fit_predict(df[1_001:])
    assert pl.concat([first, rest]).equals(whole)
    # Out of sample: another label on a row moves nothing before it, nor its
    # own output but the coefficients read after it.
    at = 1_200
    label = "3" if df["y"][at] != "3" else "0"
    other = df.with_row_index("i").with_columns(
        y=pl.when(pl.col("i") == at).then(pl.lit(label)).otherwise("y")
    )
    got = rp.ModelBank([spec]).fit_predict(other.drop("i")).unnest("m").drop("y", "coef")
    assert got[: at + 1].equals(whole.unnest("m").drop("y", "coef")[: at + 1])
    assert not got.equals(whole.unnest("m").drop("y", "coef"))
    # A row of weight 0 is predicted, as the same row learned is, and leaves
    # the rows after it alone.
    at = at + int(np.argmax(p[at:].is_not_null()))
    row = df[at : at + 1].with_columns(w=pl.lit(0.0))
    mixed = rp.ModelBank([spec]).fit_predict(pl.concat([df[:at], row, df[at:]]))
    assert pl.concat([mixed[:at], mixed[at + 1 :]]).equals(whole)
    unlearned, learned = (o.unnest("m").drop("w", "coef")[at] for o in (mixed, whole))
    assert unlearned["p_0"].is_not_null().all()
    assert unlearned.equals(learned)
