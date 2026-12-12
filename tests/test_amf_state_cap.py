"""Acceptance tests for AMF forests' state-cap contract through ``ModelBank``.

- Loading a 16 MiB-grown forest under a 256 KiB ``max_state_bytes`` is refused
  in the cap's own words, never pruned silently; without the key it loads under
  a forest's 64 MiB default and goes on to the bit.
- Loading at ``state_bytes() - 1`` is refused with ``above max_state_bytes of``.
- Loading at exact ``state_bytes()`` (or larger) succeeds and continues to the
  bit.
- A one-time warning is emitted on the exact row where a tree first reaches the
  byte cap, absent one row before and absent on every row afterward (including
  across save/load).
"""

from __future__ import annotations

import re
import warnings

import numpy as np
import polars as pl
import pytest

from rheon import polars as rp

TIER = "essential"


def _reg_frame(start: int, n: int) -> pl.DataFrame:
    idx = np.arange(start, start + n, dtype=np.float64)
    x0 = (idx * 0.618_033_988_7) % 1.0 + idx * 1e-4
    x1 = (idx * 0.381_966_011_3) % 1.0 - idx * 1e-4
    y = np.sin(3.0 * x0) + x1 * x1
    return pl.DataFrame({"x0": x0, "x1": x1, "y": y})


def _clf_frame(start: int, n: int) -> pl.DataFrame:
    idx = np.arange(start, start + n, dtype=np.float64)
    x0 = (idx * 0.618_033_988_7) % 1.0 + idx * 1e-4
    x1 = (idx * 0.381_966_011_3) % 1.0 - idx * 1e-4
    lab = np.where((np.arange(start, start + n) % 2) == 0, "a", "b")
    return pl.DataFrame({"x0": x0, "x1": x1, "lab": lab})


def _extract_forest_bytes(msg: str) -> int:
    m = re.search(r"its forest holds (\d+) bytes in the state file", msg)
    assert m is not None, f"missing forest byte count in: {msg}"
    return int(m.group(1))


def _reg_spec(**kw) -> dict:
    return rp.spec.amf_regressor("reg", targets=["y"], features=["x0", "x1"], seed=7, **kw)


def _clf_spec(**kw) -> dict:
    return rp.spec.amf_classifier(
        "clf", features=["x0", "x1"], label="lab", classes=["a", "b"], seed=7, **kw
    )


@pytest.mark.parametrize("kind", ["regressor", "classifier"])
def test_amf_refuses_load_past_cap_and_continues_to_the_bit_at_or_above_size(kind: str) -> None:
    cap_16m = 16 << 20
    cap_32m = 32 << 20
    if kind == "regressor":
        first = _reg_frame(0, 450)
        tail = _reg_frame(450, 80)
        mk = _reg_spec
        col = "reg"
    else:
        first = _clf_frame(0, 600)
        tail = _clf_frame(600, 80)
        mk = _clf_spec
        col = "clf"

    bank = rp.ModelBank([mk(max_state_bytes=cap_16m)])
    bank.fit_predict(first)
    saved = bank.save_bytes()

    # 1. Loaded under 256 KiB, every other model's default: refused, not damaged.
    # Without the key a forest's default is 64 MiB, so it loads and goes on to the bit.
    with pytest.raises(ValueError, match="above max_state_bytes of 262144") as exc_small:
        rp.ModelBank.load_bytes(saved, specs=[mk(max_state_bytes=262_144)])
    err_small = str(exc_small.value)
    assert "its forest" in err_small
    assert "damaged" not in err_small
    held = _extract_forest_bytes(err_small)
    assert held > 262_144
    assert bank.save_bytes() == saved
    no_key = rp.ModelBank.load_bytes(saved, specs=[mk()])
    grown = rp.ModelBank.load_bytes(saved, specs=[mk(max_state_bytes=cap_16m)])
    assert no_key.fit_predict(tail)[col].equals(grown.fit_predict(tail)[col], null_equal=True)

    # 2. Loaded at state_bytes() - 1: refused with "above max_state_bytes of".
    under = held - 1
    with pytest.raises(ValueError, match=f"above max_state_bytes of {under}") as exc_under:
        rp.ModelBank.load_bytes(saved, specs=[mk(max_state_bytes=under)])
    assert "damaged" not in str(exc_under.value)

    # 3. Loaded at exact state_bytes(): succeeds, immediate predict matches to the bit,
    # stays bounded, and re-saves/re-loads cleanly.
    at_exact = rp.ModelBank.load_bytes(saved, specs=[mk(max_state_bytes=held)])
    assert at_exact.predict(tail)[col].equals(bank.predict(tail)[col], null_equal=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        at_exact.fit_predict(tail)
    assert len(caught) == 1
    assert "max_state_bytes" in str(caught[0].message)
    resaved = at_exact.save_bytes()
    rp.ModelBank.load_bytes(resaved, specs=[mk(max_state_bytes=held)])

    # 4. Loaded under a larger cap: continues bit-for-bit identically.
    resumed = rp.ModelBank.load_bytes(saved, specs=[mk(max_state_bytes=cap_32m)])
    got = resumed.fit_predict(tail)[col]
    fresh = rp.ModelBank([mk(max_state_bytes=cap_32m)])
    fresh.fit_predict(first)
    want = fresh.fit_predict(tail)[col]
    assert got.equals(want, null_equal=True)

    # 5. Forest already at its own cap, reloaded at exact state_bytes(): bit-for-bit.
    tight = 20_000
    capped = rp.ModelBank([mk(max_state_bytes=tight)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        capped.fit_predict(first)
    capped_saved = capped.save_bytes()
    with pytest.raises(ValueError) as exc_probe:
        rp.ModelBank.load_bytes(capped_saved, specs=[mk(max_state_bytes=2_000)])
    exact_bytes = _extract_forest_bytes(str(exc_probe.value))
    assert exact_bytes <= tight
    with pytest.raises(ValueError, match=f"above max_state_bytes of {exact_bytes - 1}"):
        rp.ModelBank.load_bytes(capped_saved, specs=[mk(max_state_bytes=exact_bytes - 1)])
    want_capped = capped.fit_predict(tail)[col]
    reloaded = rp.ModelBank.load_bytes(capped_saved, specs=[mk(max_state_bytes=exact_bytes)])
    got_capped = reloaded.fit_predict(tail)[col]
    assert got_capped.equals(want_capped, null_equal=True)


@pytest.mark.parametrize("kind", ["regressor", "classifier"])
def test_amf_cap_notice_fires_once_on_the_cap_row_and_not_before_or_after(kind: str) -> None:
    if kind == "regressor":
        # 1 tree, k=2 => 96 B/node, fixed overhead = 64 + 48 + 16 = 128 B; 7 nodes => 800 B.
        cap = 128 + 7 * 96
        spec = _reg_spec(n_estimators=1, max_state_bytes=cap)
        df = pl.DataFrame(
            {
                "x0": [float(i) for i in range(20)],
                "x1": [0.0] * 20,
                "y": [0.5 * i for i in range(20)],
            }
        )
    else:
        # 1 tree, k=2, C=2 => 104 B/node, fixed overhead = 64 + 16 = 80 B; 7 nodes => 808 B.
        cap = 80 + 7 * 104
        spec = _clf_spec(n_estimators=1, split_pure=True, max_state_bytes=cap)
        df = pl.DataFrame(
            {
                "x0": [float(i) for i in range(20)],
                "x1": [0.0] * 20,
                "lab": ["a" if i % 2 == 0 else "b" for i in range(20)],
            }
        )

    bank = rp.ModelBank([spec])
    for i in range(12):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            bank.fit_predict(df.slice(i, 1))
        if i < 3:
            assert not caught, (
                f"{kind} row {i}: unexpected warning {[str(w.message) for w in caught]}"
            )
        elif i == 3:
            assert len(caught) == 1, f"{kind} row 3: expected 1 warning, got {caught}"
            msg = str(caught[0].message)
            assert "max_state_bytes" in msg and str(cap) in msg, msg
        else:
            assert not caught, (
                f"{kind} row {i}: duplicate warning {[str(w.message) for w in caught]}"
            )

    # Reload under same cap: still silent on subsequent rows.
    reloaded = rp.ModelBank.load_bytes(bank.save_bytes(), specs=[spec])
    with warnings.catch_warnings(record=True) as after_reload:
        warnings.simplefilter("always")
        reloaded.fit_predict(df.slice(12, 8))
    assert not after_reload, [str(w.message) for w in after_reload]


@pytest.mark.parametrize("kind", ["regressor", "classifier"])
def test_a_forest_without_a_cap_grows_past_256_kib_to_its_own_default(kind: str) -> None:
    """A forest's default ``max_state_bytes`` is 64 MiB, not every other model's
    256 KiB (PLAN 694; the user, 2026-12-12: "Raise the amf default to match
    river"): with no cap given, ten trees of two features go on cutting past
    256 KiB without a notice."""
    first = _reg_frame(0, 1_500) if kind == "regressor" else _clf_frame(0, 1_500)
    mk = _reg_spec if kind == "regressor" else _clf_spec
    bank = rp.ModelBank([mk()])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bank.fit_predict(first)
    assert not [w for w in caught if "max_state_bytes" in str(w.message)]
    assert 262_144 < bank.total_bytes() < 64 << 20
