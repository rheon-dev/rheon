"""Edge-case tests for the native Python bindings (``rheon._rheon``).

Pins argument-validation and error-mapping branches in ``crates/rheon-py``
that higher-level Python wrappers either pre-check or only reach on specific
inputs:

- ``sarima_filter`` exogenous length and ragged-row validation;
- ``threads_arg`` handling of negative integers below ``i64::MIN``;
- ``gramfit::read`` co-moments length check for invalid lengths that are
  neither full (``k * k``) nor packed (``k * (k + 1) // 2``);
- ``save_checkpoint`` preserving syscall ``OSError`` (including ``EINVAL`` on
  macOS for a trailing ``/.`` path) rather than converting it to ``ValueError``.
"""

from __future__ import annotations

import array
import errno
import os
import sys
from pathlib import Path

import pytest

import rheon.polars as rp
from rheon import _rheon as native

TIER = "essential"


def test_sarima_filter_rejects_mismatched_and_ragged_exog() -> None:
    """``exog`` must have ``len(y)`` rows and equal width across every row."""
    y: list[float | None] = [1.0, 2.0]
    order = (1, 0, 0)
    seasonal = (0, 0, 0, 0)
    # Valid parameter vector for AR(1) with k = 1 exogenous regressor (beta, ar1, sigma2).
    params = [0.5, 0.2, 1.0]

    # Sanity check: matching length and uniform width succeeds.
    w_hat, y_hat = native.sarima_filter(y, order, seasonal, params, [[1.0], [2.0]])
    assert len(w_hat) == len(y_hat) == 2

    # Uniform row widths, but too many rows (len(exog) != len(y)).
    with pytest.raises(ValueError, match="exog must hold one row of the same length"):
        native.sarima_filter(y, order, seasonal, params, [[1.0], [2.0], [3.0]])

    # Uniform row widths, but too few rows (len(exog) != len(y)).
    with pytest.raises(ValueError, match="exog must hold one row of the same length"):
        native.sarima_filter(y, order, seasonal, params, [[1.0]])

    # Matching row count (len(exog) == len(y)), but ragged inner row lengths.
    with pytest.raises(ValueError, match="exog must hold one row of the same length"):
        native.sarima_filter(y, order, seasonal, params, [[1.0], [1.0, 2.0]])


def test_threads_arg_distinguishes_huge_negative_from_huge_positive() -> None:
    """Integers outside ``i64`` still use the negative vs too-many refusal text."""
    huge_neg = -(1 << 100)
    with pytest.raises(ValueError) as neg_exc:
        native.thread_pool_size(huge_neg)
    neg_msg = str(neg_exc.value)
    assert "is not a number of threads" in neg_msg
    assert "is more threads than one pool may have" not in neg_msg

    huge_pos = 1 << 100
    with pytest.raises(ValueError, match="is more threads than one pool may have"):
        native.thread_pool_size(huge_pos)


def _f64(xs: list[float]) -> array.array[float]:
    return array.array("d", xs)


@pytest.mark.parametrize("typecode", ["d", "f"])
def test_gram_read_reports_full_size_when_comoments_is_neither_full_nor_packed(
    typecode: str,
) -> None:
    """For ``k = 2``, length 2 is neither full (4) nor packed (3), so the error names 4."""
    bad_comoments = array.array(typecode, [1.0, 2.0])
    gram = (
        2,  # k
        10.0,  # weight_sum
        _f64([0.0, 0.0]),  # means (k)
        bad_comoments,  # comoments (len 2 != kk=4 and != k*(k+1)/2=3)
        _f64([0.0, 0.0]),  # cross_moments (m * k)
        _f64([0.0, 0.0]),  # means_by_target (m * k)
        _f64([0.0, 0.0]),  # cross_centered (m * k)
        _f64([10.0]),  # target_weights (m)
        _f64([0.0]),  # target_means (m)
        _f64([1.0]),  # target_vars (m)
        _f64([10.0]),  # target_n_kish (m)
        None,  # target_within_parts
    )
    with pytest.raises(
        ValueError,
        match=r"comoments has 2 entries, but a Gram of 2 columns and 1 targets has 4\.",
    ):
        native.gram_lars_paths([gram], [[0]], [0, 1], None, [1.0], None, None)


def test_save_checkpoint_trailing_dot_raises_os_error(tmp_path: Path) -> None:
    """A syscall error on rename stays an ``OSError``, unlike synthetic stage refusals."""
    bank = rp.ModelBank([rp.spec.ewridge("m", features=["x"], targets=["y"], half_life=10.0)])
    state = bank.save_bytes()

    # Contrast: synthetic InvalidInput from check_stages is a ValueError.
    with pytest.raises(ValueError, match="no stage is given"):
        native.save_checkpoint(str(tmp_path / "empty.ckpt"), [])

    # A trailing ``/.`` passes path-name parsing and fails in ``rename`` (EINVAL on
    # macOS, EBUSY on Linux, EACCES on Windows); it must remain an OSError.
    sub = tmp_path / "sub"
    sub.mkdir()
    trailing_dot = os.path.join(str(sub), ".")
    with pytest.raises(OSError) as exc_info:
        native.save_checkpoint(trailing_dot, [("bank", state)])
    if sys.platform == "darwin":
        assert exc_info.value.errno == errno.EINVAL
    # The temporary sibling created before rename must be cleaned up on drop.
    assert list(tmp_path.iterdir()) == [sub]
