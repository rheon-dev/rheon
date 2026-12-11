"""Interval evaluation metrics (``interval_metrics``) and quantile pinball / D²
helpers for :mod:`rheon.polars.eval`.

Split into a private helper module to keep ``eval.py`` well under the source
size cap while sharing its validation, slot-unpacking, and ``min_samples``
conventions.
"""

from __future__ import annotations

import bisect
import itertools
import math
import numbers
import re
import sys
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import polars as pl

from rheon import spec as _spec_mod
from rheon._errors import WrongTypeError

#: Bound matching ``rheon_core::INPUT_BOUND`` / ``eval._INPUT_BOUND``.
_INPUT_BOUND = 1e100

#: Column names reserved by :func:`interval_metrics`.
INTERVAL_PRODUCED = (
    "slot",
    "target",
    "pred",
    "y",
    "nominal_coverage",
    "n",
    "coverage",
    "mean_width",
    "winkler",
    "ssc",
    "window_start",
)

_MULTI_LO_RE = re.compile(r"^lo_c([^_]+)_(.+)$")
_SINGLE_LO_RE = re.compile(r"^lo_(.+)$")


def num_label(v: float) -> str:
    """Format a quantile or coverage level like Rust's ``num_label``."""
    if v == 0.0:
        return "0"
    a = abs(v)
    if math.isfinite(v) and not (1e-6 <= a < 1e7):
        s = f"{v:e}"
        mant, exp = s.split("e")
        mant = mant.rstrip("0").rstrip(".")
        return f"{mant}e{int(exp)}"
    if a < 1e-4:
        return f"{v:.16f}".rstrip("0").rstrip(".")
    return f"{v:.15g}"


def check_bool_flag(who: str, name: str, value: object) -> bool:
    """Validate a boolean flag, refusing non-bool values cleanly."""
    if not isinstance(value, bool):
        msg = f"{who}: {name} must be a bool, but it is {value!r}. Pass True or False."
        raise WrongTypeError(msg)
    return value


def check_quantiles(who: str, quantiles: Sequence[float] | None) -> list[float]:
    """Validate an optional sequence of quantile levels strictly inside (0, 1)."""
    if quantiles is None:
        return []
    if isinstance(quantiles, (str, bytes)) or not isinstance(quantiles, Sequence):
        msg = (
            f"{who}: quantiles must be a sequence of numbers between 0 and 1, "
            f"but it is {quantiles!r}. Pass a list of levels such as [0.1, 0.5, 0.9], or None."
        )
        raise WrongTypeError(msg)
    if len(quantiles) == 0:
        msg = (
            f"{who}: quantiles cannot be empty. Pass one or more quantile levels "
            "between 0 and 1 (such as [0.1, 0.5, 0.9]), or None."
        )
        raise ValueError(msg)
    out: list[float] = []
    seen: set[float] = set()
    for q in quantiles:
        if isinstance(q, bool) or not isinstance(q, numbers.Real):
            msg = (
                f"{who}: quantiles must hold numbers between 0 and 1, but one entry is {q!r}. "
                "Pass numeric quantile levels between 0 and 1."
            )
            raise WrongTypeError(msg)
        qf = float(q)
        if not (math.isfinite(qf) and 0.0 < qf < 1.0):
            msg = (
                f"{who}: quantiles must each be above 0 and below 1, but one entry is {q!r}. "
                "Set each quantile level strictly between 0 and 1."
            )
            raise ValueError(msg)
        if qf in seen:
            msg = (
                f"{who}: quantiles lists {num_label(qf)} more than once. "
                "List each quantile level at most once."
            )
            raise ValueError(msg)
        seen.add(qf)
        out.append(qf)
    return out


def quantile_col_names(quantiles: Sequence[float]) -> list[str]:
    """Column names added to ``metrics`` / ``window_metrics`` for ``quantiles``."""
    names: list[str] = []
    for q in quantiles:
        lbl = num_label(q)
        names.append(f"pinball_q{lbl}")
        names.append(f"d2_pinball_q{lbl}")
    return names


def _weighted_percentile_avg(y: Sequence[float], w: Sequence[float], q: float) -> float:
    """Weighted ``q``-quantile by the averaged inverted CDF, as
    ``sklearn.utils.stats._weighted_percentile`` with ``average=True``: the
    first value whose cumulative weight passes ``q`` times the total, or the
    mean of it and the next value of weight where the cumulative weight
    meets that target exactly. "Exactly" is to the cumulative sums'
    rounding, ``n eps`` relative to the total, on either side of the
    target: scikit-learn's
    tolerance is an absolute ``eps``, so its quantile moved with the
    weights' scale (on 0..99 at equal weights, the median read 50.5 at a
    weight of 1e-20 a row and 49.5 at 1), and a cumulative sum a rounding
    below the target skipped the tie (the 0.1-quantile read 10.0 at a
    weight of 0.001 a row and 9.5 at 1). The two agree at weights of order
    1."""
    order = sorted(range(len(y)), key=y.__getitem__)
    ys = [float(y[i]) for i in order]
    ws = [float(w[i]) for i in order]
    cdf = list(itertools.accumulate(ws))
    total = cdf[-1]
    target = q * total
    if target == 0.0:
        target = math.nextafter(0.0, 1.0)
    max_idx = len(ys) - 1
    idx = min(bisect.bisect_left(cdf, target), max_idx)
    # The cumulative sums' rounding: `n` additions, each within `eps` of
    # the running total, so within `n eps` of the total in all.
    tol = len(ws) * sys.float_info.epsilon * total

    def tie(at: int) -> float:
        nxt = min(at + 1, max_idx)
        if ws[nxt] == 0.0:
            r = bisect.bisect_right(cdf, cdf[at])
            nxt = at if r > max_idx else r
        return 0.5 * (ys[at] + ys[nxt])

    # A cumulative weight a rounding below the target is the target.
    if idx > 0 and target - cdf[idx - 1] <= tol:
        return tie(bisect.bisect_left(cdf, cdf[idx - 1]))
    if cdf[idx] - target > tol:
        return ys[idx]
    return tie(idx)


def _pinball_expr(err: pl.Expr, q: float) -> pl.Expr:
    """Elementwise pinball loss ``max(q * e, (q - 1) * e)``."""
    return pl.when(err >= 0.0).then(q * err).otherwise((q - 1.0) * err)


def _weighted_percentile_search_expr(y_col: str, cdf_col: str, q: float) -> pl.Expr:
    """Polars aggregation expression for the averaged inverted-CDF weighted
    ``q``-quantile on positive-weight rows already sorted by ``y_col`` with
    precomputed cumulative weights ``cdf_col``.

    Uses ``O(log n)`` binary search (``search_sorted``) and matches
    :func:`_weighted_percentile_avg` (relative tie tolerance ``n * eps * total``
    on both sides of ``q * total``).
    """
    y = pl.col(y_col)
    cdf = pl.col(cdf_col)
    n = pl.len().cast(pl.Int64)
    max_idx = n - 1
    total = cdf.last()
    tol = n.cast(pl.Float64) * sys.float_info.epsilon * total
    target = pl.max_horizontal(q * total, pl.lit(math.nextafter(0.0, 1.0)))
    idx = cdf.search_sorted(target, side="left").first().cast(pl.Int64).clip(upper_bound=max_idx)
    cdf_idx = cdf.gather(idx).first()
    idx_m1 = pl.when(idx > 0).then(idx - 1).otherwise(0)
    cdf_prev = cdf.gather(idx_m1).first()
    at1 = cdf.search_sorted(cdf_prev, side="left").first().cast(pl.Int64)
    nxt1 = (at1 + 1).clip(upper_bound=max_idx)
    val1 = 0.5 * (y.gather(at1).first() + y.gather(nxt1).first())
    val2 = y.gather(idx).first()
    nxt3 = (idx + 1).clip(upper_bound=max_idx)
    val3 = 0.5 * (y.gather(idx).first() + y.gather(nxt3).first())
    return (
        pl.when((idx > 0) & ((target - cdf_prev) <= tol))
        .then(val1)
        .when((cdf_idx - target) > tol)
        .then(val2)
        .otherwise(val3)
    )


def _unweighted_percentile_list_expr(ys_col: str, q: float) -> pl.Expr:
    """O(1) Polars expression for the averaged inverted-CDF unweighted
    ``q``-quantile from a sorted list column ``ys_col``."""
    ys = pl.col(ys_col)
    n = ys.list.len().cast(pl.Int64)
    nf = n.cast(pl.Float64)
    max_idx = n - 1
    tol = nf * sys.float_info.epsilon * nf
    target = pl.max_horizontal(q * nf, pl.lit(math.nextafter(0.0, 1.0)))
    idx = (target.ceil().cast(pl.Int64) - 1).clip(0, max_idx)
    cdf_idx = (idx + 1).cast(pl.Float64)
    cdf_prev = idx.cast(pl.Float64)
    at1 = (idx - 1).clip(0, max_idx)
    nxt3 = (idx + 1).clip(upper_bound=max_idx)
    val1 = 0.5 * (ys.list.get(at1) + ys.list.get(idx))
    val2 = ys.list.get(idx)
    val3 = 0.5 * (ys.list.get(idx) + ys.list.get(nxt3))
    return (
        pl.when((idx > 0) & ((target - cdf_prev) <= tol))
        .then(val1)
        .when((cdf_idx - target) > tol)
        .then(val2)
        .otherwise(val3)
    )


def _unweighted_percentile_scalar(ys: pl.Series, q: float) -> float:
    """O(1) unweighted averaged inverted-CDF ``q``-quantile on a sorted non-empty Series."""
    n = ys.len()
    nf = float(n)
    max_idx = n - 1
    tol = nf * sys.float_info.epsilon * nf
    target = max(q * nf, math.nextafter(0.0, 1.0))
    idx = min(max(math.ceil(target) - 1, 0), max_idx)
    if idx > 0 and target - float(idx) <= tol:
        return 0.5 * (float(ys[idx - 1]) + float(ys[idx]))
    if float(idx + 1) - target > tol:
        return float(ys[idx])
    nxt = min(idx + 1, max_idx)
    return 0.5 * (float(ys[idx]) + float(ys[nxt]))


def pinball_and_d2_frame(
    df: pl.DataFrame | pl.LazyFrame,
    spec_name: str,
    slots: list[tuple[str, str, pl.Expr]],
    keep: list[str],
    keys: list[str],
    quantiles: Sequence[float],
    min_samples: int,
    *,
    weight: str | None = None,
    prepare: Callable[[pl.DataFrame], pl.DataFrame] | None = None,
    scored_fn: Callable[[pl.DataFrame], pl.DataFrame],
    weighed_fn: Callable[[pl.DataFrame, str | None], pl.DataFrame],
) -> pl.DataFrame:
    """Compute exact ``pinball_q<τ>`` and ``d2_pinball_q<τ>`` per ``keys``."""
    if isinstance(df, pl.LazyFrame):
        roots = {r for _, _, y in slots for r in y.meta.root_names()}
        needed = {spec_name, *keep, *roots}
        frame = df.select([c for c in df.collect_schema() if c in needed]).collect()
    else:
        frame = df

    from rheon.polars import eval as _eval

    col_names = quantile_col_names(quantiles)
    # Keys stay inside Polars throughout so Categorical, Enum, Datetime("ns"),
    # and null keys keep their exact dtypes (review 584, P7-3).
    parts: list[pl.DataFrame] = []
    key_schema: dict[str, Any] | None = None
    group_keys = [k for k in keys if k not in ("slot", "target")]

    for slot, target, y_expr in slots:
        long = frame.select(
            *keep,
            pl.lit(slot).alias("slot"),
            pl.lit(target).alias("target"),
            pl.col(spec_name).struct.field(slot).alias("pred"),
            y_expr.alias("y"),
        )
        long = scored_fn(long)
        if prepare is not None:
            long = prepare(long)
        long = weighed_fn(long, weight)
        key_schema = {k: long.schema[k] for k in keys}
        if long.is_empty():
            continue

        all_keys = long.select(keys).unique(maintain_order=True)
        pos = long.filter(pl.col("__w") > 0.0) if weight is not None else long
        if pos.is_empty():
            parts.append(
                all_keys.with_columns(pl.lit(None, dtype=pl.Float64).alias(c) for c in col_names)
            )
            continue

        taken = {*pos.columns, *col_names}
        c_ys = _eval._free(taken, "pb_ys")
        c_cdf = _eval._free(taken, "pb_cdf")
        yn_cols = [_eval._free(taken, f"pb_yn_{i}") for i in range(len(quantiles))]

        if not group_keys:
            # Single group (only constant slot/target): avoid group_by overhead.
            n_val = pos.height
            if n_val < min_samples:
                parts.append(
                    all_keys.with_columns(
                        pl.lit(None, dtype=pl.Float64).alias(c) for c in col_names
                    )
                )
                continue
            if weight is None:
                ys_sorted = pos["y"].sort()
                yn_vals: list[float | None] = [
                    _unweighted_percentile_scalar(ys_sorted, q) if n_val >= 2 else None
                    for q in quantiles
                ]
                nf = float(n_val)
                err_pred = pl.col("y") - pl.col("pred")
                aggs_u: list[pl.Expr] = []
                for q, y_null in zip(quantiles, yn_vals, strict=True):
                    lbl = num_label(q)
                    pb = _pinball_expr(err_pred, q).sum() / nf
                    aggs_u.append(pb.alias(f"pinball_q{lbl}"))
                    if y_null is None:
                        aggs_u.append(pl.lit(None, dtype=pl.Float64).alias(f"d2_pinball_q{lbl}"))
                    else:
                        denom = _pinball_expr(pl.col("y") - y_null, q).sum() / nf
                        aggs_u.append(
                            pl.when(denom > 0.0).then(1.0 - pb / denom).alias(f"d2_pinball_q{lbl}")
                        )
                vals_df = pos.select(aggs_u)
            else:
                if n_val >= 2:
                    s_min = (
                        pos.select("y", "__w")
                        .sort("y", maintain_order=True)
                        .with_columns(pl.col("__w").cum_sum().alias(c_cdf))
                    )
                    yn_row = s_min.select(
                        _weighted_percentile_search_expr("y", c_cdf, q).alias(yn_c)
                        for q, yn_c in zip(quantiles, yn_cols, strict=True)
                    )
                    yn_vals = [float(yn_row[yn_c][0]) for yn_c in yn_cols]
                else:
                    yn_vals = [None for _ in quantiles]
                w_col = pl.col("__w")
                w_sum = w_col.sum()
                err_pred = pl.col("y") - pl.col("pred")
                aggs_w: list[pl.Expr] = []
                for q, y_null in zip(quantiles, yn_vals, strict=True):
                    lbl = num_label(q)
                    pb = (w_col * _pinball_expr(err_pred, q)).sum() / w_sum
                    aggs_w.append(pl.when(w_sum > 0.0).then(pb).alias(f"pinball_q{lbl}"))
                    if y_null is None:
                        aggs_w.append(pl.lit(None, dtype=pl.Float64).alias(f"d2_pinball_q{lbl}"))
                    else:
                        denom = (w_col * _pinball_expr(pl.col("y") - y_null, q)).sum() / w_sum
                        aggs_w.append(
                            pl.when((w_sum > 0.0) & (denom > 0.0))
                            .then(1.0 - pb / denom)
                            .alias(f"d2_pinball_q{lbl}")
                        )
                vals_df = pos.select(aggs_w)
            parts.append(pl.concat([all_keys, vals_df], how="horizontal"))
            continue

        # Multi-group path: compute per-group null quantiles first (1 row per group),
        # join the tiny G-row table back, and aggregate pinball + D² in one pass.
        if weight is None:
            yn_df = (
                pos.select(*group_keys, "y")
                .group_by(group_keys, maintain_order=False)
                .agg(pl.col("y").sort().alias(c_ys))
                .select(
                    *group_keys,
                    *(
                        _unweighted_percentile_list_expr(c_ys, q).alias(yn_c)
                        for q, yn_c in zip(quantiles, yn_cols, strict=True)
                    ),
                )
            )
            joined = pos.select(*group_keys, "y", "pred").join(
                yn_df, on=group_keys, how="left", nulls_equal=True
            )
            n_pos = pl.len().cast(pl.Int64)
            w_sum = n_pos.cast(pl.Float64)
            ok_pb = n_pos >= min_samples
            err_pred = pl.col("y") - pl.col("pred")
            aggs_g: list[pl.Expr] = []
            for q, yn_c in zip(quantiles, yn_cols, strict=True):
                lbl = num_label(q)
                pb = _pinball_expr(err_pred, q).sum() / w_sum
                denom = _pinball_expr(pl.col("y") - pl.col(yn_c), q).sum() / w_sum
                aggs_g.append(pl.when(ok_pb).then(pb).alias(f"pinball_q{lbl}"))
                aggs_g.append(
                    pl.when(ok_pb & (n_pos >= 2) & (denom > 0.0))
                    .then(1.0 - pb / denom)
                    .alias(f"d2_pinball_q{lbl}")
                )
        else:
            grouped = (
                pos.select(*group_keys, "y", "__w")
                .group_by(group_keys, maintain_order=False)
                .agg(
                    pl.col("y").sort().alias("y"),
                    pl.col("__w").sort_by("y", maintain_order=True).cum_sum().alias(c_cdf),
                )
            )
            yn_df = (
                grouped.explode(["y", c_cdf])
                .group_by(group_keys, maintain_order=False)
                .agg(
                    _weighted_percentile_search_expr("y", c_cdf, q).alias(yn_c)
                    for q, yn_c in zip(quantiles, yn_cols, strict=True)
                )
            )
            joined = pos.select(*group_keys, "y", "pred", "__w").join(
                yn_df, on=group_keys, how="left", nulls_equal=True
            )
            w_col = pl.col("__w")
            n_pos = pl.len().cast(pl.Int64)
            w_sum = w_col.sum()
            ok_pb = (n_pos >= min_samples) & (w_sum > 0.0)
            err_pred = pl.col("y") - pl.col("pred")
            aggs_g = []
            for q, yn_c in zip(quantiles, yn_cols, strict=True):
                lbl = num_label(q)
                pb = (w_col * _pinball_expr(err_pred, q)).sum() / w_sum
                denom = (w_col * _pinball_expr(pl.col("y") - pl.col(yn_c), q)).sum() / w_sum
                aggs_g.append(pl.when(ok_pb).then(pb).alias(f"pinball_q{lbl}"))
                aggs_g.append(
                    pl.when(ok_pb & (n_pos >= 2) & (denom > 0.0))
                    .then(1.0 - pb / denom)
                    .alias(f"d2_pinball_q{lbl}")
                )

        scored_df = joined.group_by(group_keys, maintain_order=False).agg(aggs_g)
        part_df = all_keys.join(
            scored_df, on=group_keys, how="left", nulls_equal=True, maintain_order="left"
        )
        parts.append(part_df)

    if not parts:
        schema: dict[str, Any] = {}
        for k in keys:
            if key_schema is not None:
                schema[k] = key_schema[k]
            else:
                schema[k] = (
                    pl.String if k in ("slot", "target") else frame.schema.get(k, pl.Float64)
                )
        for c in col_names:
            schema[c] = pl.Float64
        return pl.DataFrame(schema=schema)
    return pl.concat(parts, how="vertical")


def _check_positive_int(who: str, name: str, value: object, floor: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        msg = f"{who}: {name} must be a whole number, but it is {value!r}. Pass an integer."
        raise WrongTypeError(msg)
    iv = int(value)
    if iv < floor:
        msg = (
            f"{who}: {name} must be at least {floor}, but it is {iv}. "
            f"Set {name} to {floor} or more."
        )
        raise ValueError(msg)
    return iv


def _parse_coverage_filter(
    who: str, coverage: float | Sequence[float] | None
) -> list[float] | None:
    if coverage is None:
        return None
    if isinstance(coverage, bool):
        msg = (
            f"{who}: coverage must be a number or sequence of numbers in (0, 1), "
            f"got {coverage!r}. Pass a coverage level such as 0.9, or leave coverage out."
        )
        raise WrongTypeError(msg)
    if isinstance(coverage, numbers.Real):
        vals = [float(coverage)]
    elif isinstance(coverage, Sequence) and not isinstance(coverage, (str, bytes)):
        vals = []
        for x in coverage:
            if isinstance(x, bool) or not isinstance(x, numbers.Real):
                msg = (
                    f"{who}: coverage entries must be numbers in (0, 1), got {x!r}. "
                    "Pass numeric coverage levels strictly between 0 and 1."
                )
                raise WrongTypeError(msg)
            vals.append(float(x))
        if not vals:
            msg = (
                f"{who}: coverage cannot be an empty sequence. Pass one or more coverage levels "
                "between 0 and 1, or None."
            )
            raise ValueError(msg)
    else:
        msg = (
            f"{who}: coverage must be a number or sequence of numbers in (0, 1), "
            f"got {coverage!r}. Pass a coverage level such as 0.9, or leave coverage out."
        )
        raise WrongTypeError(msg)
    for v in vals:
        if not (math.isfinite(v) and 0.0 < v < 1.0):
            msg = (
                f"{who}: coverage levels must be strictly between 0 and 1, got {v!r}. "
                "Set each coverage level strictly between 0 and 1."
            )
            raise ValueError(msg)
    return vals


def _conformal_slots(
    probe: pl.DataFrame,
    spec_name: str,
    written: dict[str, Any] | None,
    targets: Sequence[str] | None,
    coverage_filter: list[float] | None,
    who: str,
    slots_fn: Callable[
        [pl.DataFrame, str | dict[str, Any], Sequence[str] | None, str],
        tuple[str, list[tuple[str, str, pl.Expr]]],
    ],
) -> list[tuple[str, str, float, str, str, pl.Expr]]:
    """Resolve ``(slot, target, nominal_coverage, lo_field, hi_field, y_expr)``
    tuples from ``spec`` and the bank struct column."""
    _, pred_slots = slots_fn(probe, written or spec_name, targets, who)
    pred_map = {slot: (target, y_expr) for slot, target, y_expr in pred_slots}
    dtype = probe.schema[spec_name]
    assert isinstance(dtype, pl.Struct)
    field_set = {f.name for f in dtype.fields}

    found: list[tuple[str, str, float, str, str, pl.Expr]] = []
    if written is not None:
        idx = _spec_mod.output_index(written)
        lo_rows = idx.filter(pl.col("kind") == "lo")
        hi_rows = idx.filter(pl.col("kind") == "hi")
        if lo_rows.is_empty():
            msg = (
                f"{who}: spec {spec_name!r} has no conformal interval fields (lo_*, hi_*). "
                "Set conformal (such as 0.9 or [0.8, 0.9]) on the spec."
            )
            raise ValueError(msg)
        # Each lo field's hi field and prediction by what output_index says
        # they are about -- the target and the grid point, and for hi the
        # level -- never by parsing a name: a target named ``close_px`` reads
        # as a level ``lose`` of a slot ``px`` to the multi-level pattern.
        grid = ("target", "instance", "ridge", "feature_set", "penalty")

        def key(row: dict[str, Any], *extra: str) -> tuple[Any, ...]:
            return tuple(row.get(c) for c in (*grid, *extra))

        preds = {
            key(r): str(r["field"])
            for r in idx.filter(pl.col("kind") == "pred").iter_rows(named=True)
        }
        his = {key(r, "coverage"): str(r["field"]) for r in hi_rows.iter_rows(named=True)}
        for lo_r in lo_rows.iter_rows(named=True):
            lo_f = str(lo_r["field"])
            hi_f = his.get(key(lo_r, "coverage"))
            pred_name = preds.get(key(lo_r))
            if hi_f is None or pred_name is None:
                continue
            if pred_name not in pred_map or lo_f not in field_set or hi_f not in field_set:
                continue
            lvl = float(lo_r["coverage"])
            target, y_expr = pred_map[pred_name]
            found.append((pred_name, target, lvl, lo_f, hi_f, y_expr))
    else:
        # Name-only discovery from struct fields. The single-level reading
        # (``hi_<s>`` and ``pred_<s>`` both fields) is tried first, and a
        # field both readings fit is refused, asking for the spec dict: a
        # target named ``c…_…`` reads as a multi-level field.
        for f in dtype.fields:
            fname = f.name
            single = _SINGLE_LO_RE.match(fname)
            multi = _MULTI_LO_RE.match(fname)
            single_fits = (
                single is not None
                and f"hi_{single.group(1)}" in field_set
                and f"pred_{single.group(1)}" in pred_map
            )
            multi_fits = (
                multi is not None
                and f"hi_c{multi.group(1)}_{multi.group(2)}" in field_set
                and f"pred_{multi.group(2)}" in pred_map
            )
            if single_fits and multi_fits:
                msg = (
                    f"{who}: field {fname!r} of spec {spec_name!r} reads both as a single-level "
                    "interval and as a multi-level one, so its target and level cannot be told "
                    "from its name. Pass the spec dict as spec."
                )
                raise ValueError(msg)
            if single_fits:
                multi = None
            if multi is not None:
                lvl_str, suffix = multi.group(1), multi.group(2)
                hi_f = f"hi_c{lvl_str}_{suffix}"
                pred_name = f"pred_{suffix}"
                if hi_f in field_set and pred_name in pred_map:
                    try:
                        lvl = float(lvl_str)
                    except ValueError:
                        continue
                    target, y_expr = pred_map[pred_name]
                    found.append((pred_name, target, lvl, fname, hi_f, y_expr))
            elif single is not None:
                suffix = single.group(1)
                hi_f = f"hi_{suffix}"
                pred_name = f"pred_{suffix}"
                if hi_f in field_set and pred_name in pred_map:
                    if coverage_filter is None or len(coverage_filter) != 1:
                        msg = (
                            f"{who}: spec {spec_name!r} was passed by name with single-level "
                            "conformal fields (lo_*, hi_*), which do not encode the nominal "
                            "coverage level. Pass the spec dict as spec, or set coverage= "
                            "(such as coverage=0.9)."
                        )
                        raise ValueError(msg)
                    target, y_expr = pred_map[pred_name]
                    found.append((pred_name, target, coverage_filter[0], fname, hi_f, y_expr))

    if not found:
        msg = (
            f"{who}: output column {spec_name!r} has no conformal interval fields (lo_*, hi_*). "
            "Set conformal (such as 0.9 or [0.8, 0.9]) on the spec."
        )
        raise ValueError(msg)

    if coverage_filter is not None and written is not None:
        avail = sorted({x[2] for x in found})
        want = set(coverage_filter)
        missing = sorted(
            c
            for c in want
            if not any(math.isclose(c, a, rel_tol=0.0, abs_tol=1e-12) for a in avail)
        )
        if missing:
            msg = (
                f"{who}: requested coverage {missing} not present in spec {spec_name!r}, "
                f"which has conformal levels {avail}. Choose from {avail}, or leave coverage out."
            )
            raise ValueError(msg)
        found = [
            x for x in found if any(math.isclose(x[2], c, rel_tol=0.0, abs_tol=1e-12) for c in want)
        ]
    elif coverage_filter is not None and written is None:
        want = set(coverage_filter)
        found = [
            x for x in found if any(math.isclose(x[2], c, rel_tol=0.0, abs_tol=1e-12) for c in want)
        ]
        if not found:
            msg = (
                f"{who}: no conformal interval fields match coverage={coverage_filter}. "
                "Pass a coverage level present in the spec's output, or leave coverage out."
            )
            raise ValueError(msg)

    return found


def _usable(expr: pl.Expr) -> pl.Expr:
    return expr.is_not_null() & expr.is_finite() & (expr.abs() <= _INPUT_BOUND)


def _stratum_from_rank(a: pl.Expr, n_expr: pl.Expr, ssc_bins: int) -> pl.Expr:
    """Assign each row's width stratum in ``0 .. ssc_bins - 1`` from its 0-based
    ``rank(method="min") - 1`` position ``a`` and group count ``n_expr``
    (``n_expr >= ssc_bins``), keeping tied widths in one stratum (review 584, P7-11)."""
    q_sz = n_expr // ssc_bins
    r_sz = n_expr % ssc_bins
    split_pt = r_sz * (q_sz + 1)
    return pl.when(a < split_pt).then(a // (q_sz + 1)).otherwise(r_sz + (a - split_pt) // q_sz)


def compute_interval_metrics(
    df: pl.DataFrame | pl.LazyFrame,
    spec: str | dict[str, Any],
    *,
    group: str | Iterable[str] | None,
    targets: Sequence[str] | None,
    weight: str | None,
    window_rows: int | None,
    ssc_bins: int,
    min_samples: int,
    coverage: float | Sequence[float] | None,
    spec_of_fn: Callable[[str, str | dict[str, Any]], tuple[str, dict[str, Any] | None]],
    probe_fn: Callable[[pl.DataFrame | pl.LazyFrame], pl.DataFrame],
    check_min_samples_fn: Callable[[str, int], None],
    check_columns_fn: Callable[..., None],
    group_keys_fn: Callable[[str | Iterable[str] | None], list[str]],
    kept_fn: Callable[[pl.DataFrame, Sequence[str]], list[str]],
    slots_fn: Callable[
        [pl.DataFrame, str | dict[str, Any], Sequence[str] | None, str],
        tuple[str, list[tuple[str, str, pl.Expr]]],
    ],
    weighed_fn: Callable[[pl.DataFrame, str | None], pl.DataFrame],
) -> pl.DataFrame:
    """Backend for :func:`rheon.polars.eval.interval_metrics`."""
    who = "rp.eval.interval_metrics"
    spec_name, written = spec_of_fn(who, spec)
    check_min_samples_fn(who, min_samples)
    ssc_bins_i = _check_positive_int(who, "ssc_bins", ssc_bins, floor=1)
    win_rows_i = (
        None
        if window_rows is None
        else _check_positive_int(who, "window_rows", window_rows, floor=1)
    )
    cov_filter = _parse_coverage_filter(who, coverage)
    probe = probe_fn(df)
    check_columns_fn(probe, who, group=group, weight=weight, produced=INTERVAL_PRODUCED)
    conf_slots = _conformal_slots(probe, spec_name, written, targets, cov_filter, who, slots_fn)

    gkeys = group_keys_fn(group)
    keep = kept_fn(probe, [*gkeys, *([] if weight is None else [weight])])
    if isinstance(df, pl.LazyFrame):
        roots = {r for _, _, _, _, _, y in conf_slots for r in y.meta.root_names()}
        needed = {spec_name, *keep, *roots}
        frame = df.select([c for c in df.collect_schema() if c in needed]).collect()
    else:
        frame = df

    out_keys = ["slot", "target", "nominal_coverage", *gkeys]
    if win_rows_i is not None:
        out_keys.append("window_start")
    metric_cols = ("n", "coverage", "mean_width", "winkler", "ssc")
    agg_keys = [*gkeys, *(["window_start"] if win_rows_i is not None else [])]

    from rheon.polars import eval as _eval

    frames_out: list[pl.DataFrame] = []
    for slot, target, level, lo_f, hi_f, y_expr in conf_slots:
        alpha = 1.0 - level
        inv_alpha = 2.0 / alpha
        long = frame.select(
            *keep,
            pl.col(spec_name).struct.field(lo_f).cast(pl.Float64).alias("__lo"),
            pl.col(spec_name).struct.field(hi_f).cast(pl.Float64).alias("__hi"),
            y_expr.cast(pl.Float64).alias("y"),
        )
        long = long.filter(_usable(pl.col("y")) & _usable(pl.col("__lo")) & _usable(pl.col("__hi")))
        long = weighed_fn(long, weight)
        if weight is not None:
            long = long.filter(pl.col("__w") > 0.0)
        if long.is_empty():
            continue

        taken = {*long.columns, *out_keys, *metric_cols}
        c_width = _eval._free(taken, "iv_w")
        c_hit = _eval._free(taken, "iv_h")
        c_wink = _eval._free(taken, "iv_k")
        c_rank = _eval._free(taken, "iv_r")
        c_ws = _eval._free(taken, "iv_ws")
        c_hs = _eval._free(taken, "iv_hs")
        c_stratum = _eval._free(taken, "iv_s")
        c_scov = _eval._free(taken, "iv_c")
        c_bw = _eval._free(taken, "iv_b")

        lo_c = pl.col("__lo")
        hi_c = pl.col("__hi")
        y_c = pl.col("y")
        li = pl.when(lo_c <= hi_c).then(lo_c).otherwise(hi_c)
        ui = pl.when(lo_c <= hi_c).then(hi_c).otherwise(lo_c)
        width_e = ui - li
        hit_e = ((li <= y_c) & (y_c <= ui)).cast(pl.Float64)
        pen_lo = pl.when(y_c < li).then(li - y_c).otherwise(0.0)
        pen_hi = pl.when(y_c > ui).then(y_c - ui).otherwise(0.0)
        wink_e = width_e + inv_alpha * (pen_lo + pen_hi)

        sel_cols: list[pl.Expr] = [
            *(pl.col(gk) for gk in gkeys),
            *([] if weight is None else [pl.col("__w")]),
            width_e.alias(c_width),
            hit_e.alias(c_hit),
            wink_e.alias(c_wink),
        ]
        if win_rows_i is not None:
            row_idx = (
                pl.int_range(0, pl.len(), dtype=pl.Int64).over(gkeys)
                if gkeys
                else pl.int_range(0, pl.len(), dtype=pl.Int64)
            )
            sel_cols.append(((row_idx // win_rows_i) * win_rows_i).alias("window_start"))
        long = long.select(sel_cols)

        n_e = pl.len().cast(pl.Int64)
        if weight is not None:
            wc = pl.col("__w")
            w_sum_e = wc.sum()
            cov_e = (wc * pl.col(c_hit)).sum() / w_sum_e
            mw_e = (wc * pl.col(c_width)).sum() / w_sum_e
            wk_e = (wc * pl.col(c_wink)).sum() / w_sum_e
            ok_e = (n_e >= min_samples) & (w_sum_e > 0.0)
        else:
            nf_e = n_e.cast(pl.Float64)
            cov_e = pl.col(c_hit).sum() / nf_e
            mw_e = pl.col(c_width).sum() / nf_e
            wk_e = pl.col(c_wink).sum() / nf_e
            ok_e = n_e >= min_samples

        main_aggs = [
            n_e.alias("n"),
            pl.when(ok_e).then(cov_e).alias("coverage"),
            pl.when(ok_e).then(mw_e).alias("mean_width"),
            pl.when(ok_e).then(wk_e).alias("winkler"),
        ]

        if ssc_bins_i == 1:
            base = (
                long.group_by(agg_keys, maintain_order=False).agg(main_aggs)
                if agg_keys
                else long.select(main_aggs)
            )
            base = base.with_columns(pl.col("coverage").alias("ssc"))
        elif not agg_keys:
            base = long.select(main_aggs)
            n_tot = long.height
            if n_tot < min_samples or n_tot < ssc_bins_i:
                base = base.with_columns(pl.lit(None, dtype=pl.Float64).alias("ssc"))
            else:
                a = pl.col(c_width).rank(method="min").cast(pl.Int64) - 1
                stratum = _stratum_from_rank(a, pl.lit(n_tot, dtype=pl.Int64), ssc_bins_i)
                if weight is not None:
                    strata = long.group_by(stratum.alias(c_stratum)).agg(
                        ((pl.col("__w") * pl.col(c_hit)).sum() / pl.col("__w").sum()).alias(c_scov),
                        pl.col("__w").sum().alias(c_bw),
                    )
                else:
                    strata = long.group_by(stratum.alias(c_stratum)).agg(
                        (pl.col(c_hit).sum() / pl.len().cast(pl.Float64)).alias(c_scov),
                        pl.len().cast(pl.Float64).alias(c_bw),
                    )
                ssc_val = strata.select(
                    pl.when((pl.col(c_bw) > 0.0).all()).then(pl.col(c_scov).min()).alias("ssc")
                )
                base = pl.concat([base, ssc_val], how="horizontal")
        else:
            # Single group_by computes main metrics AND per-group min-ranks in one hash partition.
            extra_aggs: list[pl.Expr] = [
                (pl.col(c_width).rank(method="min").cast(pl.Int64) - 1).alias(c_rank),
                pl.col(c_hit).alias(c_hs),
            ]
            if weight is not None:
                extra_aggs.append(pl.col("__w").alias(c_ws))
            grouped = long.group_by(agg_keys, maintain_order=False).agg([*main_aggs, *extra_aggs])
            drop_cols = [c_rank, c_hs, *([] if weight is None else [c_ws])]
            base = grouped.drop(drop_cols)

            ssc_floor = max(min_samples, ssc_bins_i)
            elig = grouped.filter(pl.col("n") >= ssc_floor)
            if elig.is_empty():
                base = base.with_columns(pl.lit(None, dtype=pl.Float64).alias("ssc"))
            else:
                expl_cols = [c_rank, c_hs, *([] if weight is None else [c_ws])]
                flat = elig.select(*agg_keys, "n", *expl_cols).explode(expl_cols)
                stratum = _stratum_from_rank(pl.col(c_rank), pl.col("n"), ssc_bins_i)
                if weight is not None:
                    strata = flat.group_by([*agg_keys, stratum.alias(c_stratum)]).agg(
                        ((pl.col(c_ws) * pl.col(c_hs)).sum() / pl.col(c_ws).sum()).alias(c_scov),
                        pl.col(c_ws).sum().alias(c_bw),
                    )
                else:
                    strata = flat.group_by([*agg_keys, stratum.alias(c_stratum)]).agg(
                        (pl.col(c_hs).sum() / pl.len().cast(pl.Float64)).alias(c_scov),
                        pl.len().cast(pl.Float64).alias(c_bw),
                    )
                ssc_df = strata.group_by(agg_keys, maintain_order=False).agg(
                    pl.when((pl.col(c_bw) > 0.0).all()).then(pl.col(c_scov).min()).alias("ssc")
                )
                base = base.join(ssc_df, on=agg_keys, how="left", nulls_equal=True)

        frames_out.append(
            base.with_columns(
                pl.lit(slot, dtype=pl.String).alias("slot"),
                pl.lit(target, dtype=pl.String).alias("target"),
                pl.lit(level, dtype=pl.Float64).alias("nominal_coverage"),
            ).select(*out_keys, *metric_cols)
        )

    if not frames_out:
        schema: dict[str, Any] = {
            "slot": pl.String,
            "target": pl.String,
            "nominal_coverage": pl.Float64,
        }
        for gk in gkeys:
            schema[gk] = frame.schema[gk]
        if win_rows_i is not None:
            schema["window_start"] = pl.Int64
        schema["n"] = pl.Int64
        for mc in metric_cols[1:]:
            schema[mc] = pl.Float64
        return pl.DataFrame(schema=schema)

    return pl.concat(frames_out, how="vertical").sort(out_keys)
