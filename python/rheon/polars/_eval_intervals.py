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


def _pinball_loss_arr(
    y: Sequence[float], pred: Sequence[float] | float, w: Sequence[float], q: float
) -> float:
    """Weighted mean pinball loss for quantile level ``q``."""
    w_sum = sum(w)
    if isinstance(pred, (int, float)):
        c = float(pred)
        total = sum(
            wi * max(q * (yi - c), (q - 1.0) * (yi - c)) for yi, wi in zip(y, w, strict=True)
        )
    else:
        total = sum(
            wi * max(q * (yi - pi), (q - 1.0) * (yi - pi))
            for yi, pi, wi in zip(y, pred, w, strict=True)
        )
    return total / w_sum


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

    col_names = quantile_col_names(quantiles)
    # Each key is kept as a one-row frame of the group's own rows, never
    # rebuilt from Python objects: a Categorical, an Enum or a nanosecond
    # clock keeps its dtype, so the join back is on equal dtypes (review
    # 584, P7-3).
    parts: list[pl.DataFrame] = []
    key_schema: dict[str, Any] | None = None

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
        for _, part in long.group_by(keys, maintain_order=True):
            y_arr = part["y"].cast(pl.Float64).to_list()
            p_arr = part["pred"].cast(pl.Float64).to_list()
            w_arr = part["__w"].cast(pl.Float64).to_list()
            pos = [i for i, wi in enumerate(w_arr) if wi > 0.0]
            n_pos = len(pos)
            row: dict[str, Any] = {}

            def keep_row(part: pl.DataFrame = part, row: dict[str, Any] = row) -> None:
                parts.append(
                    part.select(keys)
                    .head(1)
                    .with_columns(pl.lit(row.get(c), dtype=pl.Float64).alias(c) for c in col_names)
                )

            if n_pos < min_samples:
                keep_row()
                continue
            y_pos = [y_arr[i] for i in pos]
            p_pos = [p_arr[i] for i in pos]
            w_pos = [w_arr[i] for i in pos]
            w_sum = sum(w_pos)
            for q in quantiles:
                lbl = num_label(q)
                if w_sum <= 0.0:
                    row[f"pinball_q{lbl}"] = None
                    row[f"d2_pinball_q{lbl}"] = None
                    continue
                pb = _pinball_loss_arr(y_pos, p_pos, w_pos, q)
                row[f"pinball_q{lbl}"] = pb
                if n_pos < 2:
                    row[f"d2_pinball_q{lbl}"] = None
                else:
                    y_null = _weighted_percentile_avg(y_pos, w_pos, q)
                    denom = _pinball_loss_arr(y_pos, y_null, w_pos, q)
                    row[f"d2_pinball_q{lbl}"] = None if denom <= 0.0 else 1.0 - pb / denom
            keep_row()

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


def _score_interval_arrays(
    y: Sequence[float],
    lo: Sequence[float],
    hi: Sequence[float],
    w: Sequence[float],
    alpha: float,
    ssc_bins: int,
) -> tuple[float | None, float | None, float | None, float | None]:
    """Compute ``(coverage, mean_width, winkler, ssc)`` on un-crossed intervals
    over positive-weight rows."""
    inv_alpha = 2.0 / alpha
    widths: list[float] = []
    hits: list[float] = []
    pos_w: list[float] = []
    cov_num = 0.0
    width_num = 0.0
    winkler_num = 0.0
    w_sum = 0.0
    for yi, loi, hii, wi in zip(y, lo, hi, w, strict=True):
        if wi <= 0.0:
            continue
        li = loi if loi <= hii else hii
        ui = hii if loi <= hii else loi
        width = ui - li
        hit = 1.0 if li <= yi <= ui else 0.0
        pen_lo = li - yi if yi < li else 0.0
        pen_hi = yi - ui if yi > ui else 0.0
        widths.append(width)
        hits.append(hit)
        pos_w.append(wi)
        w_sum += wi
        cov_num += wi * hit
        width_num += wi * width
        winkler_num += wi * (width + inv_alpha * (pen_lo + pen_hi))

    if w_sum <= 0.0:
        return None, None, None, None

    cov = cov_num / w_sum
    mean_width = width_num / w_sum
    winkler = winkler_num / w_sum

    # Size-stratified coverage over positive-weight rows only: sort widths
    # ascending, split into ssc_bins equal-count bins (matching MAPIE's
    # regression_ssc / regression_ssc_score), requiring positive-weight
    # stratum support in every bin.
    n = len(widths)
    if n < ssc_bins:
        ssc: float | None = None
    else:
        order = sorted(range(n), key=widths.__getitem__)
        q_sz, r_sz = divmod(n, ssc_bins)
        # The equal-count cuts, each moved past the run of equal widths it
        # falls in: a stratum is a set of sizes, so equal sizes share one
        # (fewer strata where widths repeat), where a cut by position put
        # rows of one width in two strata by their place in the frame
        # (review 584, P7-11). Without ties the cuts are MAPIE's.
        cuts: list[int] = []
        pos = 0
        for b_idx in range(ssc_bins - 1):
            pos += q_sz + (1 if b_idx < r_sz else 0)
            cut = pos
            while 0 < cut < n and widths[order[cut]] == widths[order[cut - 1]]:
                cut += 1
            if cut < n and (not cuts or cut > cuts[-1]):
                cuts.append(cut)
        bin_covs: list[float] = []
        valid = True
        start = 0
        for end in [*cuts, n]:
            b_slice = order[start:end]
            start = end
            if not b_slice:
                valid = False
                break
            bw = sum(pos_w[i] for i in b_slice)
            if bw <= 0.0:
                valid = False
                break
            bin_covs.append(sum(pos_w[i] * hits[i] for i in b_slice) / bw)
        ssc = min(bin_covs) if valid and bin_covs else None
    return cov, mean_width, winkler, ssc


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

    rows_out: list[dict[str, Any]] = []
    for slot, target, level, lo_f, hi_f, y_expr in conf_slots:
        alpha = 1.0 - level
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

        if gkeys:
            # Keyed by their exact values (a nanosecond clock as its physical
            # integer); the result's key columns get their dtype back below.
            from rheon.polars import eval as _eval

            long = long.with_columns(_eval._exact_key_exprs(long.schema, gkeys))
            groups_iter: Iterable[tuple[tuple[Any, ...], pl.DataFrame]] = long.group_by(
                gkeys, maintain_order=True
            )
        else:
            groups_iter = [((), long)]

        for gvals, part in groups_iter:
            y_all = part["y"].cast(pl.Float64).to_list()
            lo_all = part["__lo"].cast(pl.Float64).to_list()
            hi_all = part["__hi"].cast(pl.Float64).to_list()
            w_all = part["__w"].cast(pl.Float64).to_list()

            if win_rows_i is None:
                slices: list[tuple[int | None, int, int]] = [(None, 0, len(y_all))]
            else:
                slices = [
                    (start, start, min(start + win_rows_i, len(y_all)))
                    for start in range(0, len(y_all), win_rows_i)
                ]

            for w_start, s0, s1 in slices:
                n = s1 - s0
                rec: dict[str, Any] = {
                    "slot": slot,
                    "target": target,
                    "nominal_coverage": level,
                }
                for gk, gv in zip(gkeys, gvals, strict=True):
                    rec[gk] = gv
                if w_start is not None:
                    rec["window_start"] = w_start
                rec["n"] = n
                if n < min_samples:
                    rec["coverage"] = None
                    rec["mean_width"] = None
                    rec["winkler"] = None
                    rec["ssc"] = None
                else:
                    cov, mw, wink, ssc = _score_interval_arrays(
                        y_all[s0:s1], lo_all[s0:s1], hi_all[s0:s1], w_all[s0:s1], alpha, ssc_bins_i
                    )
                    rec["coverage"] = cov
                    rec["mean_width"] = mw
                    rec["winkler"] = wink
                    rec["ssc"] = ssc
                rows_out.append(rec)

    metric_cols = ("n", "coverage", "mean_width", "winkler", "ssc")
    if not rows_out:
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

    overrides: dict[str, Any] = {
        "slot": pl.String,
        "target": pl.String,
        "nominal_coverage": pl.Float64,
        "n": pl.Int64,
        "coverage": pl.Float64,
        "mean_width": pl.Float64,
        "winkler": pl.Float64,
        "ssc": pl.Float64,
    }
    if win_rows_i is not None:
        overrides["window_start"] = pl.Int64
    from rheon.polars import eval as _eval

    key_schema = {gk: frame.schema[gk] for gk in gkeys}
    overrides.update(_eval._physical_schema(key_schema))
    out = pl.DataFrame(rows_out, schema_overrides=overrides).select(*out_keys, *metric_cols)
    return _eval._restore_keys(out, key_schema).sort(out_keys)
