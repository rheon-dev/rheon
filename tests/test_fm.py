"""``fm``: the factorization machine through the bank (PLAN 813, 902).

The core holds the score against a longhand sum over pairs, one step against
its equations, the scale's switches and the stated state size
(``crates/rheon-core/src/fm/tests.rs``), and ``tests/test_second_opinion.py``
river's score and scipy's minimiser. Here:

- whole streams against the docstring's equations written out in numpy,
  every pair a term of its own (``_longhand``);
- the units: a feature's, the target's and the weights' move no prediction;
- on a user-by-item interaction the machine reaches the noise floor where
  ``sgd`` on the same columns cannot, and comes near a ridge given every
  pair as a column;
- the stream contracts: chunk invariance, save and resume to the bit, a
  null target, zero-weight rows (hard rule 9), late labels;
- each group draws its own latents, and the same ones whatever its chunks;
- refusals, by name.
"""

from __future__ import annotations

import itertools
import json
import math

import numpy as np
import polars as pl
import pytest
from scipy.special import expit

from rheon import polars as rp

TIER = "essential"

USERS = [f"u{k}" for k in range(4)]
ITEMS = [f"i{k}" for k in range(4)]


def _ratings(n: int = 6_000, seed: int = 3) -> pl.DataFrame:
    """One-hot users and items; the rating a product of their tastes."""
    rng = np.random.default_rng(seed)
    u, i = rng.integers(0, 4, n), rng.integers(0, 4, n)
    taste = np.array([1.0, -1.0, 0.5, -0.5])
    y = taste[u] * taste[i] + 0.1 * rng.standard_normal(n)
    cols = {c: (u == k).astype(float) for k, c in enumerate(USERS)}
    cols |= {c: (i == k).astype(float) for k, c in enumerate(ITEMS)}
    g = np.where(rng.random(n) < 0.5, "a", "b")
    return pl.DataFrame({**cols, "y": y, "g": g, "w": rng.uniform(0.5, 2.0, n)})


def _fm(**kw) -> dict:
    kw = {"n_factors": 4, "half_life": float("inf"), "seed": 1, **kw}
    return rp.spec.fm("m", targets=["y"], features=USERS + ITEMS, **kw)


def _dense(n: int, seed: int, p: int = 4) -> pl.DataFrame:
    """Normal features with a linear part, two products and noise."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, p))
    y = 1.0 + x[:, 0] - 0.5 * x[:, 1] + 0.8 * x[:, 0] * x[:, 2] - 0.6 * x[:, 1] * x[:, 3]
    y += 0.5 * rng.standard_normal(n)
    return pl.DataFrame(
        {**{f"x{j}": x[:, j] for j in range(p)}, "y": y, "w": rng.uniform(0.5, 2.0, n)}
    )


def _dense_fm(p: int = 4, **kw) -> dict:
    kw = {"n_factors": 3, "half_life": 200.0, "seed": 1, "min_weight": 0, **kw}
    return rp.spec.fm("m", targets=["y"], features=[f"x{j}" for j in range(p)], **kw)


def _state(bank: rp.ModelBank) -> dict:
    """The one model a bank of one spec and one group holds."""
    return json.loads(bank.write_json())["states"][0][0][1]["models"][0]["model"]["Fm"]


def _pred(spec: dict, df: pl.DataFrame) -> np.ndarray:
    return rp.ModelBank([spec]).fit_predict(df).unnest("m")["pred_y"].to_numpy()


def _tail_mae(out: pl.DataFrame, name: str = "m") -> float:
    return float(out.unnest(name)["resid_y"].tail(1_000).abs().mean())


@pytest.mark.parametrize("fields", [None, ["user"] * 4 + ["item"] * 4])
def test_a_pair_no_linear_fit_sees_is_learned(fields):
    df = _ratings()
    fm = _tail_mae(rp.ModelBank([_fm(fields=fields)]).fit_predict(df))
    sgd = rp.spec.sgd("s", targets=["y"], features=USERS + ITEMS, half_life=float("inf"))
    linear = _tail_mae(rp.ModelBank([sgd]).fit_predict(df), "s")
    # The noise's MAE is 0.08; the linear fit's floor is the interaction's.
    assert fm < 0.12 < 0.4 < linear, (fm, linear)


def test_chunks_and_a_save_change_nothing():
    df = _ratings(1_500)
    # `coef` on every row: by default it comes at each chunk's end.
    spec = _fm(group="g", weight="w", half_life=60.0, fields=["u"] * 4 + ["i"] * 4, coef_every=0)
    whole = rp.ModelBank([spec]).fit_predict(df)
    for size in (1, 7, 250):
        bank = rp.ModelBank([spec])
        parts = [bank.fit_predict(df[s : s + size]) for s in range(0, df.height, size)]
        assert pl.concat(parts).equals(whole), size
    warm = rp.ModelBank([spec])
    first = warm.fit_predict(df[:600])
    second = rp.ModelBank.load_bytes(warm.save_bytes()).fit_predict(df[600:])
    assert pl.concat([first, second]).equals(whole)


def test_each_group_draws_its_own_latents():
    df = _ratings(200).with_columns(y=(pl.col("y") > 0).cast(pl.Float64))
    # A logistic group's first row reads its latents alone (the weights are
    # 0), about its own moments; the second is the first with a pair in it.
    df = pl.concat([df.with_columns(g=pl.lit("a")), df.with_columns(g=pl.lit("b"))])
    df = df.with_columns(t=pl.int_range(pl.len()).over("g")).sort("t", maintain_order=True)
    spec = _fm(group="g", min_weight=0, loss="logistic")
    out = rp.ModelBank([spec]).fit_predict(df).unnest("m")
    a, b = (out.filter(pl.col("g") == g)["pred_y"].to_numpy() for g in "ab")
    assert a[0] == b[0] == 0.5
    assert (a[2:] != b[2:]).any()
    # The draws are the group's: the same whatever rows come before.
    alone = rp.ModelBank([spec]).fit_predict(df.filter(pl.col("g") == "b")).unnest("m")
    np.testing.assert_array_equal(alone["pred_y"].to_numpy(), b)


def test_a_zero_weight_row_teaches_nothing():
    df = _ratings(400).with_columns(
        w=pl.when(pl.int_range(pl.len()) % 7 == 0).then(0.0).otherwise(pl.col("w"))
    )
    spec = _fm(weight="w", half_life=50.0, min_weight=0)
    out = rp.ModelBank([spec]).fit_predict(df).unnest("m")
    kept = df.with_row_index().filter(pl.col("w") > 0.0)
    alone = rp.ModelBank([spec]).fit_predict(kept.drop("index")).unnest("m")
    # It moves no clock either: the rows that teach are the same rows, so
    # each prediction is too.
    got = out["pred_y"].gather(kept["index"]).to_numpy()
    np.testing.assert_array_equal(got, alone["pred_y"].to_numpy())


def test_a_null_target_teaches_the_features_spread_and_nothing_else():
    df = _dense(600, 5)
    spec = _dense_fm()
    bank = rp.ModelBank([spec])
    bank.fit_predict(df)
    before = _state(bank)
    # Inside a tenth of a spread the centre stays, so nothing else can move.
    bank.fit_predict(df[:3].with_columns(y=pl.lit(None, dtype=pl.Float64)))
    after = _state(bank)
    assert after["scaler"]["var"] != before["scaler"]["var"]
    assert after["scaler"]["center"] == before["scaler"]["center"]
    for key in ("beta", "latent", "target"):
        assert after[key] == before[key], key


def test_logistic_is_a_probability_against_a_label():
    rng = np.random.default_rng(5)
    x = rng.uniform(-1.0, 1.0, (4_000, 2))
    hit = (x[:, 0] * x[:, 1] > 0).astype(float)
    df = pl.DataFrame({"a": x[:, 0], "b": x[:, 1], "hit": hit})
    spec = rp.spec.fm(
        "m", targets=["hit"], features=["a", "b"], loss="logistic", n_factors=2,
        half_life=float("inf"),
    )  # fmt: skip
    p = rp.ModelBank([spec]).fit_predict(df).unnest("m")["pred_hit"].tail(1_000).to_numpy()
    assert ((p >= 0.0) & (p <= 1.0)).all()
    assert ((p > 0.5) == (hit[-1_000:] > 0.5)).mean() > 0.9


@pytest.mark.parametrize(
    ("kw", "says"),
    [
        (dict(n_factors=0), "n_factors"),
        (dict(init_scale=0.0), "init_scale"),
        (dict(latent_rate=0.0), "latent_rate"),
        (dict(learning_rate=0.0), "learning_rate"),
        (dict(l2_latent=-1.0), "l2_latent"),
        (dict(power=0.5, schedule="constant"), "power is inv_scaling's"),
        (dict(schedule="adagrad"), "adagrad"),
        (dict(fields=["a"]), "fields gives 1 labels for 8 features"),
        (dict(n_factors=1_000, fields=[str(k) for k in range(8)]), "max_state_bytes"),
        (dict(loss="hinge"), "loss"),
    ],
)
def test_each_setting_is_refused_by_name(kw, says):
    with pytest.raises(ValueError, match=says):
        rp.ModelBank([_fm(**kw)])


def test_a_removed_setting_says_what_replaced_it():
    for gone in ("init_std", "clip_gradient"):
        spec = _fm()
        spec["model"][gone] = 1.0
        with pytest.raises(ValueError, match=gone):
            rp.ModelBank([spec])
        with pytest.raises(TypeError, match=gone):
            _fm(**{gone: 1.0})


def _longhand(x, y, w, v, *, half_life, fields, lr=1.0, power=1.0, constant=False, lat=8.0,
              l2=0.0, l2v=0.0, intercept=True, logistic=False, clock=None):  # fmt: skip
    """``fm``'s predictions, by its docstring's equations with every pair a
    term of its own. ``v`` is the draws, ``[feature, field, factor]``, and
    ``clock`` the rows' times, one apart without it. A NaN in ``y`` is a null."""
    p, f, v = x.shape[1], fields, v.copy()
    lams = 0.5 ** (np.diff(np.arange(len(x)) if clock is None else clock, prepend=0) / half_life)
    b0, b = 0.0, np.zeros(p)
    # The features: centre, mean, variance, mean absolute deviation, and the
    # variance when the scale was last known (0 while it is not).
    c, m = (x[0].copy(), x[0].copy()) if intercept else (np.zeros(p), np.zeros(p))
    s2, mad, known, bar = np.zeros(p), np.zeros(p), np.zeros(p), np.zeros(p)
    big = rows = kn = kd = 0.0  # their weight, its rows, and Kish's two sums
    ym = yv = yd = tw = tn = level = unit = ybar = 0.0  # the target's
    learned = []  # the target's rows' weights, decayed
    out, moves, seen = [], 0, set()

    def moments(old, xt, wt):
        """Mean and variance of a history of weight ``old`` and one row."""
        mean = (old * m + wt * xt) / (old + wt) if intercept else np.zeros(p)
        var = (old * (s2 + (m - mean) ** 2) + wt * (xt - mean) ** 2) / (old + wt)
        return mean, np.where(var > (1e-14 * mean) ** 2, var, 0.0)  # a constant's rounding

    def pair_weights():
        g = np.zeros((p, p))
        for i in range(p):
            for j in range(p):
                if i != j:
                    g[i, j] = (1.0 if logistic else unit) * (v[i, f[j]] @ v[j, f[i]])
        return g

    for xt, yt, wt, lam in zip(x, y, w, lams, strict=True):
        one = big / rows if rows else 1.0
        old = max(lam * big, min(one, big))
        mean, var = moments(old, xt, one)
        z = np.array(
            [(xt[i] - mean[i]) / math.sqrt(var[i]) if var[i] > 0 else 0.0 for i in range(p)]
        )
        a = np.where(known > 0, xt - c, z)
        sd = np.where(known > 0, np.sqrt(var), 1.0)
        # A feature's bound: the first row past it teaches the moments, at the
        # bound; the next one is held to twice the square, and not learned. A
        # gap that leaves its history less than a row's weight ends a run.
        bar = bar if lam * big >= one else np.zeros(p)
        # Its share of the features' memory or the target's, the larger, and
        # at most an ordinary row's of the first.
        given = not math.isnan(yt)
        share = max(wt / (old + wt), wt / (lam * tw + wt) if given else 0.0)
        square = min(share, one / (old + one)) * (xt - m) ** 2
        bore = kn**2 / kd if kd else 1.0
        past = (known > 0) & (square > s2)
        begun = past & (bar == 0) & (bore * mad**2 >= s2 / 0.09)
        goes = past & (bar > 0) & (square > bar)
        seen |= {"new level"} if (past & (bar > 0) & (square <= bar)).any() else set()
        far = begun | goes
        bar = np.where(goes, 2 * bar, np.where(begun, 2 * s2, 0.0))
        seen |= {"far"} if far.any() else set()
        g = pair_weights()
        r = b0 + b @ a + sum(g[i, j] * a[i] * a[j] for i in range(p) for j in range(i + 1, p))
        out.append(float(expit(r)) if logistic else r)

        before, had = lam * tw, level
        one = tw / tn if tn else wt  # one row's weight before this one
        tw, tn = before + wt * given, lam * tn + given
        u = tw / tn
        gain = lr if constant else lr / (1.0 + before / u) ** power
        h, curve, omega = (4.0 * gain, 0.25, wt / u) if logistic else (gain, 1.0, wt / u)
        first, level, held = level == 0.0, level + wt * given, not given
        s0, sy, base, borne = 1.0, 1.0, h * omega, False
        learned = learned if given else [lam * q for q in learned]
        if not logistic and given:
            # One row's weight, or all there has been.
            hist = max(before, min(u, had))
            square = (yt - ym) ** 2 * min(wt, one) / (hist + min(wt, one))
            heard = sum(learned) ** 2 / sum(q * q for q in learned) if learned else 0.0
            learned = [lam * q for q in learned] + [wt]
            now = sum(learned) ** 2 / sum(q * q for q in learned)
            held, first_far, bar_was, ybar = False, False, ybar if before >= one else 0.0, 0.0
            if yv > 0.0 and square > yv:
                if bar_was > 0.0:
                    held = square > bar_was
                    ybar = 2 * bar_was if held else 0.0
                    seen.add("target's run" if held else "target's new level")
                elif heard * yd**2 >= yv / 0.09 and yv >= 2.0**-52 * ym**2:
                    first_far, ybar = True, 2 * yv
                    yt = ym + math.copysign(math.sqrt(yv * (hist + wt) / wt), yt - ym)
                    seen.add("bounded")
            at, vw, dw = ym, yv, yd
            if not held:
                at = (hist * ym + wt * yt) / (hist + wt)
                yv = (hist * (yv + (ym - at) ** 2) + wt * (yt - at) ** 2) / (hist + wt)
                yv = yv if hist else 0.0  # one value has no spread
                yd = (hist * yd + wt * abs(yt - at)) / (hist + wt) if hist else 0.0
            if first_far:
                yd = min(math.sqrt(yv), dw * math.sqrt(yv / vw * heard / now))
            ym, s0, sy, base = at, unit, math.sqrt(yv), max(h * omega, wt / level)
            # Known as a feature's scale is, its rows counted without decay.
            borne = yv > 0.0 and level / u * yd**2 >= yv / 0.09
            seen.add("waits" if yv > 0.0 and not borne and not unit else "")
        e = out[-1] - yt
        if first and intercept and not logistic:
            b0 = yt
        elif held or far.any():
            unit = unit or (sy if not logistic and borne and not held else 0.0)
        else:
            q = curve * base + curve * h * omega * (z @ z) + h * max(l2, lat * l2v if s0 else 0.0)
            dv = np.zeros_like(v)
            for i in range(p):
                for k in set(f):
                    js = [j for j in range(p) if j != i and f[j] == k]
                    if not js or not s0:
                        continue
                    met = sum(v[j, f[i]] * a[j] for j in js)
                    t = sum((v[j, f[i]] @ v[j, f[i]]) * sd[j] ** 2 for j in js)
                    rate = lat / (sy + s0 * t)
                    q += curve * h * omega * z[i] ** 2 * s0 * rate * (met @ met)
                    dv[i, k] = h * rate * (e * z[i] / sd[i] * omega * met + l2v * sy * v[i, k])
            cap = min(1.0, 1.0 / q)
            seen.add(cap < 1.0)
            db = cap * h * (e * z / sd * omega + l2 * b)
            b, v = b - db, v - cap * dv
            if intercept:
                # It steps at the mean and is held where the row was read.
                b0 += db @ (a - z * sd) - cap * base * e
            unit = unit or (sy if not logistic and borne else 0.0)

        was_m, was_s2, was_mad = m, s2, mad
        edge = np.minimum(np.sqrt(s2 * (old + wt) / wt), np.abs(xt - m))
        xt = np.where(begun, m + np.copysign(edge, xt - m), xt)
        keep = old / big if big else 0.0
        away = np.abs(xt - m) * (old / (old + wt) if intercept else 1.0)
        mad = (old * mad + wt * away) / (old + wt)
        m, s2 = moments(old, xt, wt)
        big, rows = old + wt, keep * rows + 1.0
        size = wt / (big / rows)
        kn, kd = keep * kn + size, keep**2 * kd + size**2
        ratio = np.sqrt(s2 / np.where(begun, was_s2, 1.0) * bore * kd / kn**2)
        mad = np.where(begun, np.minimum(np.sqrt(s2), was_mad * ratio), mad)
        m, s2, mad = (np.where(goes, a, b) for a, b in ((was_m, m), (was_s2, s2), (was_mad, mad)))
        bears = kn**2 / kd * mad**2
        lost = (known > 0) & (bears < s2 / 0.36) & (s2 < known)
        found = (known == 0) & (s2 > 0) & (bears >= s2 / 0.09)
        shift = np.zeros(p)
        if intercept:
            shift = np.where((known > 0) & (lost | (np.abs(m - c) > 0.1 * np.sqrt(s2))), m - c, 0.0)
            moves += int(shift.any())
            g = pair_weights()
            b0 += b @ shift + 0.5 * shift @ g @ shift
            b = b + g @ shift
            c = np.where(found | (known == 0), m, c + shift)
        by = np.where(
            lost, np.sqrt(s2), np.where(found, 1.0 / np.sqrt(np.where(s2 > 0, s2, 1.0)), 1.0)
        )
        b, v = b * by, v * by[:, None, None]
        known = np.where(
            lost, 0.0, np.where(found | ((known > 0) & (bears >= s2 / 0.09)), s2, known)
        )
        seen |= {"lost"} if lost.any() else set()
    return np.array(out), moves, seen


@pytest.mark.parametrize(
    "kw",
    [
        {},
        {"fields": ["a", "b", "a", "c"], "l2": 0.05, "l2_latent": 0.02},
        {"loss": "logistic", "learning_rate": 0.7, "l2": 0.02},
        {"fit_intercept": False, "power": 0.6, "latent_rate": 3.0},
        {"schedule": "constant", "learning_rate": 0.08, "fields": ["a", "a", "b", "b"]},
        {"loss": "logistic", "schedule": "constant", "learning_rate": 0.05},
    ],
)
def test_a_stream_is_its_equations(kw):
    """700 rows at a half-life of 30 with uneven weights and a drifting
    column, so the centres move and the cap binds and does not; a
    column that is 0 but in 15 rows of 350 has its scale known and lost. One
    target in 60 lies far out, and is read at the bound, and two runs of them
    are held back, one until it is the new level; one value in 90 of
    another column does, its row teaching the features' moments alone, twice
    in runs, of 5 rows and of one long enough to be the new level."""
    df = _dense(700, 9).with_columns(
        x1=pl.col("x1") + pl.int_range(pl.len()) * 0.02,
        x3=((pl.int_range(pl.len()) % 350) < 15).cast(pl.Float64) * 3.0,
        y=pl.col("y") * pl.when(pl.int_range(pl.len()) % 60 == 59).then(30.0).otherwise(1.0)
        + pl.when(pl.int_range(pl.len()).is_between(400, 405))
        .then(1e4)
        .when(pl.int_range(pl.len()).is_between(640, 655))
        .then(60.0)
        .otherwise(0.0),
        x2=pl.col("x2")
        + pl.when((pl.int_range(pl.len()) % 90 == 85) | pl.int_range(pl.len()).is_between(300, 304))
        .then(1e3)
        .when(pl.int_range(pl.len()).is_between(560, 580))
        .then(30.0)
        .otherwise(0.0),
    )
    logistic = kw.get("loss") == "logistic"
    if logistic:
        df = df.with_columns(y=(pl.col("y") > 1.0).cast(pl.Float64))
    spec = _dense_fm(half_life=30.0, weight="w", l2_latent=kw.get("l2_latent", 0.0), **{
        k: val for k, val in kw.items() if k != "l2_latent"
    })  # fmt: skip
    probe = rp.ModelBank([spec])
    probe.fit_predict(df[:1])
    fields = (
        [sorted(set(kw["fields"])).index(k) for k in kw["fields"]] if "fields" in kw else [0] * 4
    )
    v = np.array(_state(probe)["latent"][0]).reshape(4, max(fields) + 1, 3)
    x = df.select("x0", "x1", "x2", "x3").to_numpy()
    want, moves, seen = _longhand(
        x, df["y"].to_numpy(), df["w"].to_numpy(), v, half_life=30.0, fields=fields,
        lr=kw.get("learning_rate", 1.0), power=kw.get("power", 1.0),
        constant=kw.get("schedule") == "constant", lat=kw.get("latent_rate", 8.0),
        l2=kw.get("l2", 0.0), l2v=kw.get("l2_latent", 0.0),
        intercept=kw.get("fit_intercept", True), logistic=logistic,
    )  # fmt: skip
    assert {"lost", "far", "new level"} <= seen
    assert ("waits" in seen) != logistic, "the pairs' scale is not the first spread"
    for what in ("bounded", "target's run", "target's new level"):
        assert (what in seen) != logistic, what
    assert {True, False} <= seen, "the cap on both sides"
    assert moves > 10 or not kw.get("fit_intercept", True)
    np.testing.assert_allclose(_pred(spec, df), want, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("kw", [{}, {"fields": ["a", "b", "a", "c"]}, {"loss": "logistic"}])
def test_a_far_light_row_after_a_gap_is_its_equations(kw):
    """Gaps of 5 to 60 half-lives, the first row after each light and one
    feature of it far out: past the bound at its share of the target's memory,
    and inside it at its share of the features'. Its value is then in the
    features' moments as it is, or where it doubles the variance."""
    n, half_life = 900, 30.0
    at = np.array([300, 400, 500, 600, 700, 800])
    x = _dense(n, 9).select("x0", "x1", "x2", "x3").to_numpy().copy()
    w, t = np.ones(n), np.arange(n, dtype=float)
    x[at, [0, 1, 2, 3, 0, 1]] += [100.0, -20.0, 300.0, 1e4, 1e3, -20.0]
    w[at] = [1e-6, 1e-3, 1e-6, 1e-12, 1e-12, 1e-3]
    for row, gap in zip(at, [5, 20, 30, 40, 60, 60], strict=True):
        t[row:] += gap * half_life
    y = _dense(n, 9)["y"].to_numpy()
    if logistic := kw.get("loss") == "logistic":
        y = (y > 1.0).astype(float)
    df = pl.DataFrame({**{f"x{j}": x[:, j] for j in range(4)}, "y": y, "w": w, "t": t})
    spec = _dense_fm(half_life=half_life, weight="w", clock="t", gap_cap=1e9, **kw)
    bank = rp.ModelBank([spec])
    bank.fit_predict(df[:1])
    fields = [0, 1, 0, 2] if "fields" in kw else [0] * 4
    v = np.array(_state(bank)["latent"][0]).reshape(4, max(fields) + 1, 3)
    want, _, seen = _longhand(
        x, y, w, v, half_life=half_life, fields=fields, logistic=logistic, clock=t
    )
    assert "far" in seen
    np.testing.assert_allclose(_pred(spec, df), want, rtol=1e-8, atol=1e-8)
    bank, passed, start = rp.ModelBank([spec]), [], 0
    for row in at.tolist():
        bank.fit(df[start:row])
        before = bank.summary("m")["n_passed_over"].item()
        bank.fit(df[row : row + 1])
        passed.append(bank.summary("m")["n_passed_over"].item() - before)
        start = row + 1
    assert passed == [0, 1, 1, 1, 1, 1]


@pytest.mark.parametrize("kw", [{}, {"fields": ["a", "b", "a", "c"]}])
def test_a_returning_target_is_its_equations(kw):
    """The target null for 5, 15 and 1 half-lives, and a gap of 40 before a row
    of next to no weight at an ordinary value: on the row after each the
    target's spread is still half of what came before."""
    n, half_life = 1_200, 30.0
    x = _dense(n, 9).select("x0", "x1", "x2", "x3").to_numpy()
    w, t, y = np.ones(n), np.arange(n, dtype=float), _dense(n, 9)["y"].to_numpy().copy()
    for start, stop in [(200, 350), (450, 900), (950, 980)]:
        y[start:stop] = np.nan
    w[1_050], t[1_050:] = 1e-12, t[1_050:] + 40 * half_life
    df = pl.DataFrame({**{f"x{j}": x[:, j] for j in range(4)}, "y": y, "w": w, "t": t})
    df = df.with_columns(pl.col("y").fill_nan(None))
    spec = _dense_fm(half_life=half_life, weight="w", clock="t", gap_cap=1e9, **kw)
    bank = rp.ModelBank([spec])
    bank.fit_predict(df[:1])
    fields = [0, 1, 0, 2] if "fields" in kw else [0] * 4
    v = np.array(_state(bank)["latent"][0]).reshape(4, max(fields) + 1, 3)
    want, _, _ = _longhand(x, y, w, v, half_life=half_life, fields=fields, clock=t)
    np.testing.assert_allclose(_pred(spec, df), want, rtol=1e-8, atol=1e-8)


@pytest.mark.parametrize(
    ("kw", "gap_cap"),
    [
        ({}, 1e9),
        ({}, 300.0),
        ({"fields": ["a", "b", "b", "a"]}, 1e9),
        ({"fields": ["a", "b", "b", "a"]}, 300.0),
        ({"loss": "logistic"}, 1e9),
        ({"loss": "logistic"}, 300.0),
    ],
)
def test_a_wild_light_row_after_a_gap_leaves_the_later_rows_near(kw, gap_cap):
    """Next to no weight on a value far out, first after 40 half-lives, with
    the gap taken whole or capped at 10: the next 300 rows are predicted about
    as they are where it weighs nothing. Uncapped, the first two forms' errors
    were up to hundreds of times that one's."""
    n, at, half_life = 1_500, 800, 30.0
    df = _dense(n, 13).with_columns(
        t=pl.int_range(pl.len()) + 40.0 * half_life * (pl.int_range(pl.len()) >= at)
    )
    truth = 1.0 + df["x0"] - 0.5 * df["x1"] + 0.8 * df["x0"] * df["x2"] - 0.6 * df["x1"] * df["x3"]
    truth = truth.to_numpy()
    if kw.get("loss") == "logistic":
        df, truth = df.with_columns(y=(pl.col("y") > 1.0).cast(pl.Float64)), expit(truth - 1.0)
    spec = _dense_fm(half_life=half_life, weight="w", clock="t", gap_cap=gap_cap, **kw)

    def error(weight: float, by: float) -> float:
        hit = pl.int_range(pl.len()) == at
        rows = df.with_columns(
            w=pl.when(hit).then(weight).otherwise(1.0), x0=pl.col("x0") + by * hit.cast(pl.Float64)
        )
        return float(np.sqrt(np.mean((_pred(spec, rows) - truth)[at + 1 : at + 301] ** 2)))

    clean = error(0.0, 0.0)
    for weight, by in [(1e-12, 1e6), (1e-12, 1e3), (1e-6, -1e3), (1e-3, 30.0)]:
        assert error(weight, by) < 1.25 * clean, (weight, by, clean)


def test_summary_counts_the_rows_a_bound_passed_over():
    """None of an ordinary normal stream's, each row of a run of wild ones,
    and the same count from many chunks and across a save; null on a model
    that has no such bound."""
    df = _dense(3_000, 4)
    row = pl.int_range(pl.len())
    wild = df.with_columns(
        x1=pl.col("x1") + pl.when(row.is_between(2_000, 2_006)).then(1e5).otherwise(0.0)
    )
    # A run of far targets: its first row is learned at the bound.
    off = df.with_columns(y=pl.col("y") + 1e5 * row.is_between(1_000, 1_006).cast(pl.Float64))
    for frame, want in ((df, 0), (wild, 7), (off, 6)):
        bank = rp.ModelBank([_dense_fm(half_life=100.0)])
        bank.fit(frame)
        assert bank.summary("m")["n_passed_over"].to_list() == [want]
    parts = rp.ModelBank([_dense_fm(half_life=100.0)])
    parts.fit(wild[:2_003])
    parts = rp.ModelBank.load_bytes(parts.save_bytes())
    for chunk in wild[2_003:].iter_slices(7):
        parts.fit(chunk)
    assert parts.summary("m")["n_passed_over"].to_list() == [7]
    other = rp.ModelBank([rp.spec.sgd("m", targets=["y"], features=["x0"], half_life=100.0)])
    other.fit(df)
    assert other.summary("m")["n_passed_over"].null_count() == 1


@pytest.mark.parametrize(("half_life", "share"), [(10.0, 0.25), (30.0, 0.052), (100.0, 0.007)])
def test_a_skewed_features_rows_past_the_bound(half_life, share):
    """Ten lognormal features, nothing in them wild: the share of the rows the
    docs give is passed over, and the fit holds the linear truth that explains
    85% of the target's variance."""
    n = 20_000
    rng = np.random.default_rng(17)
    x = (np.exp(rng.standard_normal((n, 10))) - math.exp(0.5)) / 2.16
    mean = 1.0 + 2.0 * x[:, 0] - x[:, 1] + 0.5 * x[:, 2]
    df = pl.DataFrame({f"x{j}": x[:, j] for j in range(10)}).with_columns(
        y=pl.Series(mean + rng.standard_normal(n))
    )
    bank = rp.ModelBank([_dense_fm(10, half_life=half_life)])
    pred = bank.fit_predict(df).unnest("m")["pred_y"].to_numpy()
    passed = bank.summary("m")["n_passed_over"][0] / n
    assert abs(passed / share - 1.0) < 0.2, passed
    if half_life > 10.0:
        assert np.median(np.abs(pred - mean)[n // 2 :]) < 0.5 * np.std(mean)


@pytest.mark.parametrize("half_life", [100.0, float("inf")])
@pytest.mark.parametrize("fields", [None, ["a", "a", "b", "b"]])
def test_a_unit_moves_no_prediction(half_life, fields):
    df = _dense(2_000, 3)
    kw = dict(half_life=half_life, fields=fields, weight="w", l2=0.01, l2_latent=0.01)
    base = _pred(_dense_fm(**kw), df)
    xs = pl.col("^x.*$")
    for factor in (2.0**10, 2.0**-7):
        for scaled in (df.with_columns(xs * factor), df.with_columns(x2=pl.col("x2") * factor)):
            np.testing.assert_array_equal(_pred(_dense_fm(**kw), scaled), base)
        got = _pred(_dense_fm(**kw), df.with_columns(y=pl.col("y") * factor))
        np.testing.assert_array_equal(got / factor, base)
        got = _pred(_dense_fm(**kw), df.with_columns(w=pl.col("w") * factor))
        np.testing.assert_array_equal(got, base)
    for factor in (10.0, 1e-3):
        moved = df.with_columns(xs * factor, y=pl.col("y") * factor, w=pl.col("w") * factor)
        got = _pred(_dense_fm(**kw), moved) / factor
        np.testing.assert_allclose(got, base, rtol=1e-8, atol=1e-8)
    # A level in the features and the target is no part of the fit.
    moved = df.with_columns(xs + 1000.0, y=pl.col("y") + 1000.0)
    # (The first row's prediction is 0 wherever the target is.)
    np.testing.assert_allclose(_pred(_dense_fm(**kw), moved)[1:] - 1000.0, base[1:], atol=1e-6)


def test_the_fit_is_near_a_ridge_given_every_pair():
    """The ceiling: ``ewridge`` with the pairs as columns, the truth in its
    span. At a half-life of 1,000 the machine is within a tenth of the
    noise of it, and well under the linear fit."""
    df = _dense(12_000, 21)
    truth = (
        1.0 + pl.col("x0") - 0.5 * pl.col("x1")
        + 0.8 * pl.col("x0") * pl.col("x2") - 0.6 * pl.col("x1") * pl.col("x3")
    )  # fmt: skip
    mu = df.select(truth).to_series().to_numpy()
    xs = [f"x{j}" for j in range(4)]
    pairs = [(a, b) for i, a in enumerate(xs) for b in xs[i + 1 :]]
    wide = df.with_columns(**{f"{a}{b}": pl.col(a) * pl.col(b) for a, b in pairs})

    def rmse(spec, frame):
        return float(np.sqrt(np.mean((_pred(spec, frame) - mu)[6_000:] ** 2)))

    fm = rmse(_dense_fm(half_life=1000.0), df)
    kw = dict(targets=["y"], half_life=1000.0)
    ceiling = rmse(rp.spec.ewridge("m", features=[*xs, *(a + b for a, b in pairs)], **kw), wide)
    linear = rmse(rp.spec.ewridge("m", features=xs, **kw), df)
    assert ceiling < fm < ceiling + 0.05 < 0.5 < linear, (ceiling, fm, linear)


def test_late_labels_are_learned_at_their_own_time():
    df = _dense(1_500, 8).with_columns(t=pl.int_range(pl.len()).cast(pl.Float64))
    late = df.with_columns(k=pl.col("t") + 1.0 + (pl.int_range(pl.len()) % 5))
    kw = dict(clock="t", gap_cap=10.0, half_life=100.0)
    prompt = _pred(_dense_fm(**kw), df)
    got = _pred(_dense_fm(label_clock="k", **kw), late)
    y = df["y"].to_numpy()
    tail = slice(500, None)
    a, b = (float(np.nanmean((p[tail] - y[tail]) ** 2)) for p in (prompt, got))
    assert abs(b / a - 1.0) < 0.1, (a, b)


def test_two_targets_are_two_machines():
    """A target's fit is its own: the same whatever the other's values or
    nulls, but for the draws, which are by position."""
    df = _dense(800, 4).with_columns(z=-3.0 * pl.col("y") + 100.0)
    holes = df.with_columns(z=pl.when(pl.int_range(pl.len()) % 3 == 0).then(None).otherwise("z"))
    kw = dict(n_factors=3, half_life=200.0, min_weight=0, features=["x0", "x1", "x2", "x3"])
    both = rp.spec.fm("m", targets=["y", "z"], **kw)
    out = [rp.ModelBank([both]).fit_predict(d).unnest("m") for d in (df, holes)]
    assert out[0]["pred_y"].equals(out[1]["pred_y"])
    alone = rp.ModelBank([rp.spec.fm("m", targets=["y"], **kw)]).fit_predict(df).unnest("m")
    assert out[0]["pred_y"].equals(alone["pred_y"])
    assert out[0]["resid_z"].tail(200).std() < 3.0 * 0.8


def test_a_break_in_level_is_met_by_the_drift_reset():
    """Every feature up by 100 at a row, the target a function of the
    distance from the level: the pairs carry over, and at a long half-life
    the fit does not come back by itself; reset at the break, it does."""
    n, at = 8_000, 4_000
    df = _dense(n, 21)
    noise = 0.5
    moved = df.with_columns(
        pl.col("^x.*$") + 100.0 * (pl.int_range(pl.len()) >= at).cast(pl.Float64)
    )
    y = df["y"].to_numpy()

    def rmse(out, rows):
        return float(np.sqrt(np.mean((out["pred_y"].to_numpy() - y)[rows] ** 2)))

    kw = dict(half_life=5_000.0, emit_drift=True)
    left = rp.ModelBank([_dense_fm(**kw)]).fit_predict(moved).unnest("m")
    reset = rp.ModelBank([_dense_fm(drift_action="reset", **kw)]).fit_predict(moved).unnest("m")
    flags = np.flatnonzero(reset["drift_y"].fill_null(False).to_numpy())
    assert (flags < at).sum() == 0 and at <= flags[0] < at + 20, flags
    settled = slice(at + 1_000, None)
    assert rmse(reset, settled) < 1.15 * noise
    assert rmse(left, settled) > 10.0 * noise


@pytest.mark.parametrize("fields", [None, ["a", "a", "b", "b"]])
@pytest.mark.parametrize("form", ["prompt", "null", "late"])
@pytest.mark.parametrize("run", [1, 5, 20])
def test_an_outlier_leaves_the_later_rows_as_they_were(run, form, fields):
    """A target 1e6 spreads out from row 1,500, alone or in a run: on plain
    rows, among null targets, and as labels that come after newer rows, in any
    chunks. Late labels put ordinary rows among a run's, so that several of
    its rows are read at the bound and not one: their mark is gone within 5
    half-lives."""
    n, at = 4_000, 1_500
    i = pl.int_range(pl.len())
    df = _dense(n, 13).with_columns(
        t=i.cast(pl.Float64), k=(i + 1 + 7 * (i % 4 == 0)).cast(pl.Float64)
    )
    hit = df.with_columns(y=pl.when(i.is_between(at, at + run - 1)).then(2e6).otherwise("y"))
    if form == "null":
        gone = i % 3 == 1
        df, hit = (d.with_columns(y=pl.when(gone).then(None).otherwise("y")) for d in (df, hit))
    kw = dict(half_life=300.0, clock="t", gap_cap=100.0, fields=fields)
    spec = _dense_fm(**kw, **({"label_clock": "k"} if form == "late" else {}))
    want, got = _pred(spec, df), _pred(spec, hit)
    truth = _dense(n, 13)["y"].to_numpy()
    rows = slice(at + (1_500 if form == "late" and run > 1 else 100), None)
    plain, after = (float(np.mean((p - truth)[rows] ** 2)) for p in (want, got))
    assert after < 1.1 * plain, (after, plain)
    bank = rp.ModelBank([spec])
    parts = [bank.fit_predict(hit[a : a + 777]).unnest("m")["pred_y"] for a in range(0, n, 777)]
    np.testing.assert_array_equal(pl.concat(parts).to_numpy(), got)


@pytest.mark.parametrize("fields", [None, ["a", "a", "b", "b"]])
@pytest.mark.parametrize("form", ["prompt", "null", "late", "logistic"])
@pytest.mark.parametrize("run", [1, 5, 20])
def test_a_wild_feature_leaves_the_later_rows_as_they_were(run, form, fields):
    """A feature 1e6 spreads out in one group, on one row or a run of them: on
    plain rows, on rows of no target, on ones whose labels come after newer
    rows, and under the logistic loss. The later rows are near the untouched stream's, the
    other group's are its own to the bit, and neither the chunks nor a save
    and a load about the row change one."""
    n, at = 6_000, 2_000
    i = pl.int_range(pl.len())
    df = _dense(n, 13).with_columns(
        g=(i % 2).cast(pl.String),
        t=i.cast(pl.Float64),
        k=(i + 1 + 14 * (i % 5 == 0)).cast(pl.Float64),
    )
    if form == "logistic":
        df = df.with_columns(y=(pl.col("y") > 1.0).cast(pl.Float64))
    wild = i.is_between(at, at + 2 * run - 1) & (i % 2 == 0)
    hit = df.with_columns(x2=pl.when(wild).then(1e6).otherwise("x2"))
    if form == "null":
        df, hit = (d.with_columns(y=pl.when(wild).then(None).otherwise("y")) for d in (df, hit))
    kw = dict(half_life=200.0, clock="t", gap_cap=100.0, fields=fields, group="g")
    if form in ("late", "logistic"):
        kw |= {"label_clock": "k"} if form == "late" else {"loss": "logistic"}
    spec = _dense_fm(**kw)
    want, got = _pred(spec, df), _pred(spec, hit)
    np.testing.assert_array_equal(want[1::2], got[1::2])
    truth = df["y"].to_numpy()
    rows = np.arange(at + 2 * run, n, 2)
    plain, after = (float(np.nanmean((p - truth)[rows] ** 2)) for p in (want, got))
    assert after < 1.02 * plain, (after, plain)
    cuts = [0, 777, at - 1, at, at + 1, at + 2, at + 15, 5_000, n]
    bank, parts = rp.ModelBank([spec]), []
    for a, b in itertools.pairwise(cuts):
        bank = rp.ModelBank.load_bytes(bank.save_bytes())
        parts.append(bank.fit_predict(hit[a:b]).unnest("m")["pred_y"])
    np.testing.assert_array_equal(pl.concat(parts).to_numpy(), got)
