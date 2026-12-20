"""When each row and each output field is known: the times a spec reads.

Three times belong to a row. Its *predict time* is its own clock value. Its
*known time* is when its target may be used: the predict time with no delay,
plus the ``embargo``, or the row's ``label_clock`` value. Its *learn time* is
when the bank folds it into the model: just before the first row of weight
above 0 whose clock is at or past the known time is predicted. A row's *age*
when another row is predicted is the clock between the two, a step longer
than ``gap_cap`` counted as ``gap_cap``. Decay and a window read the age; the
known time decides only when a row is learned.

This module holds what :meth:`~rheon.polars.ModelBank.explain` prints and
which output fields are known at their row (*pre-target*) and which only once
the row's target is (*post-target*), which
:meth:`~rheon.polars.ModelBank.check_lookahead` and the output reference read.
"""

from __future__ import annotations

from typing import Any

#: Output field kinds (``rp.spec.output_index``'s ``kind``) that read the
#: row's own target, so on a model with a target they are known only at the
#: row's known time: *post-target* fields. They are the row's error and what
#: is formed from it, and the fit written after the row is learned. Every
#: other field is *pre-target*, known at the row's own clock, so a later step
#: may read it on the same row: the prediction and its interval, the weight
#: and readiness fields, the clocks, and the diagnostics, which each row
#: reads as they stood before its own error. A model without a target has
#: only pre-target fields: what it learns from a row, its columns, is known
#: at the row. Measured, not assumed: on every model at its fullest, a
#: change to one row's target with no delay moves on that row exactly the
#: fields of these kinds (``tests/test_times_contract.py``).
POST_TARGET_KINDS = frozenset(
    {
        # The row's error, and what is formed from it.
        "resid",
        "zscore",
        "studentized",
        "drift",
        "influence",
        "pit",
        "log_score",
        "loglik",
        "mahal",
        "lm",
        "lm_jump",
        # The fit written after the row is learned.
        "coef",
        "support_coef",
        "se_coef",
        "se_coef_hc0",
        "se_coef_hc2",
        "se_coef_hac",
        "se_coef_cluster",
        "dfbetas",
        "smoothed_coef",
        "smoothed_se_coef",
        "smoothed_for",
        "smoothed_state",
        # The factors filtered with the row's own series, and smoothed with
        # the rows after the one they describe.
        "factor",
        "smoothed_factor",
    }
)


def has_target(spec: dict[str, Any]) -> bool:
    """Whether the spec learns a target: a column or formula in ``targets``
    that is not also a feature, or a classifier's ``label`` or a bandit's
    ``reward``."""
    model = spec.get("model", {})
    feats = set(spec.get("features") or [])
    own = [t for t in spec.get("targets") or [] if not isinstance(t, str) or t not in feats]
    return bool(own) or any(isinstance(model.get(k), str) for k in ("label", "reward"))


def post_target(spec: dict[str, Any], kind: str) -> bool:
    """Whether a field of ``kind`` on ``spec`` is post-target. The smoother
    on the clock (``smooth_span``) reads a value before the row that carries
    it, so its fields are pre-target where the rows form's are not."""
    if kind.startswith("smoothed") and spec.get("model", {}).get("smooth_span") is not None:
        return False
    return kind in POST_TARGET_KINDS and has_target(spec)


def _clock_word(spec: dict[str, Any]) -> str:
    clock = spec.get("clock")
    return f"{clock}" if clock else "the row's place in its group"


def _span(value: Any) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _known(spec: dict[str, Any], t: str) -> tuple[str, str]:
    """The known time's formula and the setting it comes from."""
    targets = spec.get("targets") or []
    formulas = [x for x in targets if not isinstance(x, str)]
    label = spec.get("label_clock")
    embargo = spec.get("embargo")
    if label is not None:
        cols = label if isinstance(label, str) else ", ".join(label)
        return f"the row's {cols}", "label_clock"
    if formulas:
        return (
            f"once its forward window has closed and {t} + {_span(embargo)} has passed",
            "formula target and embargo",
        )
    if embargo is not None:
        return f"{t} + {_span(embargo)}", "embargo"
    return t, "no delay"


def explain_spec(spec: dict[str, Any]) -> str:
    """One spec's block of :meth:`~rheon.polars.ModelBank.explain`."""
    model = spec.get("model", {})
    kind = model.get("type", "?")
    t = _clock_word(spec)
    head = f'spec "{spec["name"]}" ({kind})'
    if spec.get("clock"):
        head += f', clock "{spec["clock"]}"'
    if spec.get("group"):
        head += f', group "{spec["group"]}"'
    known, source = _known(spec, t)
    delayed = source != "no delay"
    lines = [
        head,
        f"  predicted at     {t}, from the rows learned before it",
        f"  target known at  {known}   ({source})",
    ]
    if delayed:
        lines.append(
            "  learned          just before the first row of its group of weight above 0 "
            f"whose {t} is at or past that is predicted; rows known at one instant in "
            "arrival order; a row of weight 0 releases nothing"
        )
    else:
        lines.append(
            "  learned          right after its own prediction, before the next row is "
            "predicted; a row of weight 0 teaches nothing"
        )
    gap = spec.get("gap_cap")
    age = f"  age              the {t} from a learned row to the row predicted"
    if gap is not None and spec.get("clock"):
        age += f"; a step longer than gap_cap ({_span(gap)}) counts as {_span(gap)}"
    lines.append(age)
    half_life = spec.get("half_life")
    if spec.get("lam") is not None:
        lines.append(
            f"  decay            a learned row counts its weight times lam ** age "
            f"(lam={spec['lam']})"
        )
    elif half_life is not None and half_life not in ("inf", float("inf")):
        hl = half_life if isinstance(half_life, list) else [half_life]
        shown = ", ".join(_span(h) for h in hl)
        lines.append(
            f"  decay            a learned row counts its weight times 0.5 ** (age / half_life), "
            f"half_life {shown}"
        )
    window = model.get("window_size", spec.get("window_size"))
    if window is not None:
        closed = model.get("closed", "right")
        edge = "at most" if closed == "both" else "under"
        line = f"  window_size {_span(window)}   the learned rows of age {edge} {_span(window)}"
        if source == "label_clock":
            line += (
                "; a row whose label comes once it is that old is never learned "
                "(summary's labels_outside_window)"
            )
        lines.append(line)
    if delayed:
        lines.append(
            "  diagnostics      each residual enters when its row is learned, against the "
            "prediction that row was served"
        )
    parent = model.get("prior_from")
    if parent:
        lines.append(
            f'  prior_from "{parent}"  read as "{parent}" stood before this row; "{parent}" '
            "learns each target no earlier than this spec may use it"
        )
    for role in ("a", "b"):
        side = model.get(role) if kind == "seqtest" else None
        if side:
            lines.append(
                f'  seqtest {role} "{side}"  each trial counted when this spec learns the row, '
                f'no earlier than "{side}" knows its residual'
            )
    return "\n".join(lines)


#: The line a spec's block ends with while its window holds rows a file of
#: an earlier version kept by their label time.
INHERITED_LINE = (
    "  inherited       this bank was loaded from a file an earlier version saved, whose "
    "window kept rows by their label time: every field that reads the window is withheld "
    "(withheld_reason inherited_label_window) until those rows have left it"
)


def explain(specs: list[dict[str, Any]], inherited: list[bool] | None = None) -> str:
    """Every spec's block, in spec order, a blank line between; a spec whose
    window still holds rows an earlier version kept by label time
    (``inherited``) says so."""
    flags = inherited or [False] * len(specs)
    return "\n\n".join(
        explain_spec(s) + ("\n" + INHERITED_LINE if held else "")
        for s, held in zip(specs, flags, strict=True)
    )


#: The fields ``emit_clocks`` adds, which ``check_lookahead`` turns on to
#: read each row's times and leaves out of its comparison.
_CLOCK_FIELDS = ("scored_clock", "learned_clock", "known_clock")


def _target_columns(spec: dict[str, Any]) -> set[str]:
    """The columns whose values are the spec's targets: its column targets,
    and a classifier's ``label`` or a bandit's ``reward``."""
    model = spec.get("model", {})
    cols = {t for t in spec.get("targets") or [] if isinstance(t, str)}
    for key in ("label", "reward"):
        if isinstance(model.get(key), str):
            cols.add(model[key])
    return cols


def _has_formula(spec: dict[str, Any]) -> bool:
    return any(not isinstance(t, str) for t in spec.get("targets") or [])


def _group_rows(spec: dict[str, Any], frame: Any) -> list[list[int]]:
    """For each row of ``frame``, the rows of its group under ``spec``, in
    order: every row for a spec without a ``group``."""
    group = spec.get("group")
    cols = [] if group is None else [group] if isinstance(group, str) else list(group)
    if not cols:
        every = list(range(frame.height))
        return [every] * frame.height
    out: list[list[int]] = [[] for _ in range(frame.height)]
    rows = frame.select(cols).with_row_index("_row")
    for members in rows.group_by(cols, maintain_order=True).agg("_row")["_row"].to_list():
        for r in members:
            out[r] = members
    return out


def _known_row(members: list[int], scored: list[Any], r: int, known: Any) -> int | None:
    """The first row of ``r``'s group, ``members``, predicted at or past
    ``known``: the row from which a spec without a clock may use ``r``'s
    target, on the stream's own order. ``None`` where no row of the frame
    is."""
    return next((m for m in members if m >= r and scored[m] >= known), None)


def check_lookahead(
    specs: list[dict[str, Any]],
    frame: Any,
    *,
    n: int,
    seed: int | None,
    threads: int | None,
) -> Any:
    """What :meth:`~rheon.polars.ModelBank.check_lookahead` returns."""
    import polars as pl

    from rheon.polars import ModelBank
    from rheon.spec import output_index

    if isinstance(frame, pl.LazyFrame):
        frame = frame.collect()
    run_specs = [{**s, "emit_clocks": True} for s in specs]
    checked = [i for i, s in enumerate(specs) if not _has_formula(s)]
    columns = sorted(
        {
            c
            for s in specs
            for c in _target_columns(s)
            if c in frame.columns and frame.schema[c].is_numeric()
        }
    )
    names = [s["name"] for s in specs]
    empty = {
        "spec": pl.Series([], dtype=pl.String),
        "row": pl.Series([], dtype=pl.Int64),
        "known_clock": pl.Series([], dtype=pl.Float64),
        "first_moved_clock": pl.Series([], dtype=pl.Float64),
        "ok": pl.Series([], dtype=pl.Boolean),
    }
    if not columns or not checked:
        return pl.DataFrame(empty)

    def run(df: pl.DataFrame) -> pl.DataFrame:
        return ModelBank(run_specs, threads=threads).fit_predict(df).select(names)

    base = run(frame)
    usable = frame.with_row_index("_row").filter(
        pl.any_horizontal(pl.col(c).is_not_null() & pl.col(c).is_finite() for c in columns)
    )["_row"]
    rows = usable.sample(min(n, usable.len()), seed=seed).sort().to_list()
    pre = {}
    for i in checked:
        index = output_index(run_specs[i])
        pre[i] = [
            f
            for f, k in zip(index["field"], index["kind"], strict=True)
            if not post_target(specs[i], k) and f not in _CLOCK_FIELDS
        ]
    # A spec without a clock counts each group's rows (``scored_clock`` is a
    # row's index in its group), so two groups' clocks are on two counts and
    # do not compare. Its time is the stream's order: a row is compared by
    # where it sits in the frame, and the target by the first row of its
    # group predicted at or past its known time.
    in_order = {
        i: (_group_rows(specs[i], frame), base[names[i]].struct.field("scored_clock").to_list())
        for i in checked
        if specs[i].get("clock") is None
    }
    records: list[dict[str, Any]] = []
    for r in rows:
        bumped = frame.with_columns(
            pl.when(pl.int_range(pl.len()) == r)
            .then(pl.col(c) + 1.0 + pl.col(c).abs())
            .otherwise(pl.col(c))
            .alias(c)
            for c in columns
        )
        moved = run(bumped)
        for i in checked:
            name = names[i]
            a, b = base[name].struct.unnest(), moved[name].struct.unnest()
            fields = [f for f in a.columns if f not in _CLOCK_FIELDS]
            diff = pl.Series([False] * a.height)
            for f in fields:
                diff = diff | a[f].ne_missing(b[f]).fill_null(True)
            reads_as_feature = bool(set(columns) & set(specs[i].get("features") or []))
            own = not reads_as_feature and any(
                a[f].ne_missing(b[f]).fill_null(True)[r] for f in pre[i] if f in a.columns
            )
            known = a["known_clock"][r]
            others = diff.to_list()
            others[r] = False
            first = next((j for j, d in enumerate(others) if d), None)
            first_clock = a["scored_clock"][first] if first is not None else None
            if first is None:
                later = True
            elif known is None:
                later = False
            elif i in in_order:
                members, scored = in_order[i]
                at = _known_row(members[r], scored, r, known)
                later = at is not None and first >= at
            else:
                later = first_clock >= known
            records.append(
                {
                    "spec": name,
                    "row": r,
                    "known_clock": known,
                    "first_moved_clock": first_clock,
                    "ok": later and not own,
                }
            )
    if not records:
        return pl.DataFrame(empty)
    return pl.DataFrame(records, infer_schema_length=None)
