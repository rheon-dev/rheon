"""Which rows ``quantile`` takes as saying one thing: those predicted before the
first of them was known, whatever makes a row wait and whatever releases it.

The rule is written out here from each row's own times, when it was predicted
and when its target was known, and held to the place the saved state keeps for
the block it has open: where on the stream's clock the block's first row was
learned. The state keeps that one place for both times; the two part only where
a row is predicted between a target being known and any row releasing it, and a
row that is predicted releases what is known before it is.
"""

from __future__ import annotations

import json
from collections.abc import Callable

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp

TIER = "essential"
#: The rows a fit starts on, some of them scored against no level.
WARM = 60
#: From here on a prediction moves by a tenth or two while its target is waited for.
SETTLED = 150
HALF_LIFE = 5000.0


def _stream(seed: int, n: int = 400) -> pl.DataFrame:
    """Rows at times that tie, crowd and leave gaps, some of weight 0 (a run of
    them in a gap among them) and some without a target, in two groups; a label
    time after most rows, out of order, and at a few. The first rows are far
    apart, so that each is learned alone while the fit starts."""
    rng = np.random.default_rng(seed)
    step = rng.choice([0.0, 0.5, 1.0, 2.0, 30.0], size=n, p=[0.2, 0.3, 0.3, 0.15, 0.05])
    step[:WARM] = 30.0
    t = np.cumsum(step)
    weight = np.where(rng.random(n) < 0.15, 0.0, 1.0)
    late = np.where(rng.random(n) < 0.1, 0.0, rng.integers(1, 12, n) / 2.0)
    x = rng.normal(size=n)
    y = 0.5 * x + rng.normal(size=n)
    return pl.DataFrame(
        {
            "t": t,
            "g": rng.integers(0, 2, n),
            "x": x,
            "y": pl.Series(y).set(pl.Series(rng.random(n) < 0.05), None),
            "w": weight,
            "label": t + late,
        }
    )


def _bank(**wait) -> rp.ModelBank:
    options = {"targets": ["y"], "features": ["x"], "quantile": 0.8, "half_life": HALF_LIFE}
    options |= {"clock": "t", "gap_cap": 1e9, "weight": "w", "group": "g"}
    options |= {"quantile_refit_rows": 0, "min_weight": 3.0} | wait
    return rp.ModelBank([rp.spec.quantile("m", **options)])


def _levels(bank: rp.ModelBank) -> dict[int, dict]:
    states = json.loads(bank.write_json(pretty=False))["states"][0]
    return {
        json.loads(g)[0] if g.startswith("[") else int(g): body["models"][0]["model"]["Robust"][
            "level"
        ][0]
        for g, body in states
    }


def _open_since(level: dict) -> float | None:
    until = level["blocks"]["until"]
    if until is None:
        return None
    (at, removed) = until["Raw"]
    return at - removed


class _Blocks:
    """The rule, from the times: ``known`` of a row's own."""

    def __init__(self) -> None:
        self.held: list[dict] = []
        self.first: dict | None = None
        self.place: float | None = None
        self.joined = 0
        #: Of the rows of the open block, those under their prediction and all of
        #: them; the same of the closed ones, decayed to the newest row learned.
        self.open = [0.0, 0.0]
        self.closed = [0.0, 0.0]
        self.last = self.taken = -float("inf")
        #: Whether a row was learned whose side is not known here. One waiting is
        #: held against the level that stands as it is learned, which is not to
        #: be had but within some tenths of the prediction it was given.
        self.near = False

    def goes_on_from(self, level: dict) -> None:
        """The sums as the state has them, from here on kept by the rule."""
        blocks = level["blocks"]
        self.open = [blocks["under"], blocks["staked"]]
        self.closed = [blocks["all_under"], blocks["all_staked"]]
        self.near = False

    def release(self, now: float) -> None:
        due = [r for r in self.held if r["known"] <= now]
        self.held = [r for r in self.held if r["known"] > now]
        for r in sorted(due, key=lambda r: r["known"]):
            self.learn(r, now)

    def learn(self, r: dict, place: float) -> None:
        # A row's age is from its own time, and one without a target ages the
        # others too. A row's stake is its weight over the heaviest taken: under
        # 1 for one older than the newest of them.
        last, self.last = self.last, max(r["at"], self.last)
        self.closed = [0.5 ** ((self.last - last) / HALF_LIFE) * v for v in self.closed]
        if r["off"] is None:
            return
        self.taken = max(r["at"], self.taken)
        stake = 0.5 ** ((self.taken - r["at"]) / HALF_LIFE)
        first = self.first
        # A row before the first at its very time, whose target is known at it,
        # was predicted before that one was there to learn.
        if first is not None and (r["at"] < first["known"] or r["row"] < first["row"]):
            self.joined += 1
        else:
            self.first, self.place = r, place
            self.closed = [a + b for a, b in zip(self.closed, self.open, strict=True)]
            self.open = [0.0, 0.0]
        self.open = [self.open[0] + stake * (r["off"] < 0), self.open[1] + stake]
        self.near |= abs(r["off"]) < 0.4


def _held_to_the_rule(
    rows: pl.DataFrame,
    bank: rp.ModelBank,
    known: Callable[[dict], float | None],
    drains: bool = False,
    since: int = WARM,
    sums: bool = True,
) -> int:
    """Row by row, the open block's place in the state against the rule's, and
    the rows under their prediction and all of them, in it and in those closed:
    the weights are 1 or 0, so the newest row learned counts as one. Without
    ``sums`` the place alone, for a target that is not the column ``y``."""
    want, summed = {0: _Blocks(), 1: _Blocks()}, 0
    for i, r in enumerate(rows.iter_rows(named=True)):
        b = want[r["g"]]
        learns = r["w"] > 0
        if learns:
            b.release(r["t"])
        pred = bank.fit_predict(rows.slice(i, 1))["m"][0].get("pred_y")
        # A row without a target is learned too: it ages the others.
        if learns and (when := known(r)) is not None:
            off = None if r["y"] is None else r["y"] - (r["y"] if pred is None else pred)
            b.held.append({"at": r["t"], "known": when, "row": i, "off": off})
        if drains and i % 37 == 36 and i + 1 < len(rows):
            to = r["t"] + 0.5 * (rows["t"][i + 1] - r["t"])
            bank.drain_to(to)
            for each in want.values():
                each.release(to)
        for g, level in _levels(bank).items():
            rule, blocks = want[g], level["blocks"]
            if i >= since:
                assert _open_since(level) == rule.place, (i, g)
            if i <= SETTLED or rule.near or not sums:
                rule.goes_on_from(level)
                continue
            summed += 1
            got = [blocks[k] for k in ("under", "staked", "all_under", "all_staked")]
            assert got == pytest.approx(rule.open + rule.closed, rel=1e-9), (i, g)
    assert summed > 1.6 * (len(rows) - SETTLED) or not sums, summed
    return sum(b.joined for b in want.values())


@pytest.mark.parametrize("drains", [False, True], ids=["", "drained"])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_a_block_is_the_rows_predicted_before_its_first_was_known(seed, drains):
    """Under an ``embargo``, under label times that come out of order, some of
    them at the row's own or before it, and with a drain between two rows."""
    rows = _stream(seed)
    assert _held_to_the_rule(rows, _bank(embargo=4.0), lambda r: r["t"] + 4.0, drains) > 60
    assert _held_to_the_rule(rows, _bank(label_clock="label"), lambda r: r["label"], drains) > 40


def test_a_formula_targets_rows_are_a_block_until_the_first_resolves():
    """A mean over the next 3 time units, known at the first row past them,
    which a row at the very end is not. The
    fit starts among crowded rows, so the blocks are asked about once a gap has
    closed those of its start. A row with none in that time has no target."""
    rows = _stream(4).with_columns(pl.lit(0).alias("g"), pl.col("y").fill_null(0.0))
    ahead = rp.ops.ewm_mean("y", half_life=1.0, window_size=3.0, reverse=True).alias("ahead")
    bank = _bank(targets=[ahead], embargo=3.0)
    t = rows.filter(pl.col("w") > 0)["t"].to_numpy()

    def known(r: dict) -> float | None:
        ahead = (t > r["t"]) & (t < r["t"] + 3.0)
        past = t[t > r["t"] + 3.0]
        return float(past[0]) if ahead.any() and len(past) else None

    blocks = _held_to_the_rule(rows, bank, known, since=200, sums=False)
    assert blocks > 60


def test_label_times_an_embargo_after_each_row_are_the_embargo():
    rows = _stream(5).with_columns(label=pl.col("t") + 4.0)
    one, other = _bank(embargo=4.0), _bank(label_clock="label")
    pred = [b.fit_predict(rows)["m"].struct.field("pred_y") for b in (one, other)]
    assert pred[0].equals(pred[1]) and _levels(one) == _levels(other)


@pytest.mark.parametrize("wait", [{"embargo": 4.0}, {"label_clock": "label"}], ids=str)
def test_the_blocks_do_not_see_the_chunks_nor_a_save(wait):
    """One chunk, chunks of one row, and a bank saved and loaded with rows held
    and a block open give the same predictions and the same state."""
    rows = _stream(6)
    whole = _bank(**wait)
    pred = whole.fit_predict(rows)["m"].struct.field("pred_y")
    parts, saved = _bank(**wait), _bank(**wait)
    one, two = [], []
    open_and_held = 0
    for i in range(len(rows)):
        one.append(parts.fit_predict(rows.slice(i, 1))["m"].struct.field("pred_y"))
        two.append(saved.fit_predict(rows.slice(i, 1))["m"].struct.field("pred_y"))
        if i % 20 == 19:
            open_and_held += any(v["blocks"]["alone"] > 0 for v in _levels(saved).values())
            saved = rp.ModelBank.load_bytes(saved.save_bytes())
    assert pred.equals(pl.concat(one)) and pred.equals(pl.concat(two))
    assert open_and_held > 10
    assert _levels(whole) == _levels(parts) == _levels(saved)


def test_a_row_of_weight_0_is_not_there():
    """Left out, the rows of weight 0 leave the state as it is."""
    rows = _stream(7)
    assert (rows["w"] == 0).any()
    with_them, without = _bank(embargo=4.0), _bank(embargo=4.0)
    with_them.fit_predict(rows)
    without.fit_predict(rows.filter(pl.col("w") > 0))
    assert _levels(with_them) == _levels(without)


def test_a_group_has_blocks_of_its_own():
    rows = _stream(8)
    both = _bank(embargo=4.0)
    both.fit_predict(rows)
    for g in (0, 1):
        alone = _bank(embargo=4.0)
        alone.fit_predict(rows.filter(pl.col("g") == g))
        got, want = _levels(both)[g], _levels(alone)[g]
        # The place is on each group's own clock, which starts at its first row.
        assert got == want


def test_a_stream_that_holds_no_row_takes_no_power():
    """Known at its own time, a row is learned before the next is predicted: a
    block of one, and the design effect is 1 to the bit. A spec that cannot hold
    a row keeps no block at all."""
    rows = _stream(9).with_columns(label=pl.col("t"))
    none, direct = _bank(), _bank(label_clock="label")
    pred = [b.fit_predict(rows)["m"].struct.field("pred_y") for b in (none, direct)]
    learned = rows["w"] > 0
    assert pred[0].filter(learned).equals(pred[1].filter(learned))
    for a, b in zip(_levels(none).values(), _levels(direct).values(), strict=True):
        assert not any(a["blocks"].values())
        assert b["blocks"]["across"] == 0.0 and b["blocks"]["within"] > 0.0
        assert all(bet["alike"] == 1.0 for v in (a, b) for bet in v["bets"].values())


@pytest.mark.parametrize("power", [-330, 330])
def test_the_weights_unit_is_nothing_to_the_bets(power):
    """Weights near 1e-99 or 1e99, a power of two times others: a row's stake is
    its weight over the heaviest held, so every sum the bets and the blocks keep
    is the same to the bit, but the weight of the rows since a bet began. One row
    of a weight 1e-90 of the rest leaves them numbers."""
    rows, unit = _stream(10), 2.0**power
    if power > 0:
        light = pl.int_range(pl.len()) == 200
        rows = rows.with_columns(w=pl.when(light).then(1e-90).otherwise("w"))
    banks = [_bank(embargo=4.0, min_weight=None) for _ in range(2)]
    banks[0].fit_predict(rows)
    banks[1].fit_predict(rows.with_columns(pl.col("w") * unit))
    one, other = (_levels(b) for b in banks)
    for g in (0, 1):
        assert one[g]["blocks"] == other[g]["blocks"] and one[g]["blocks"]["all_staked"] > 50.0
        for bet in ("two", "three"):
            a, b = one[g]["bets"][bet], other[g]["bets"][bet]
            assert b.pop("held") == a.pop("held") * unit
            assert a == b
