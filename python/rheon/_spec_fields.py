"""The spec helpers that name a bank's output fields: :func:`output_fields`,
:func:`output_index`, :func:`coef_fields` and :func:`coef_index`, exported
as ``rheon.spec``'s. They read a spec as the bank does, through the
extension, and live apart from the builders in ``_spec.py``.

Three of them return a Polars frame, so they import Polars when called, and
refuse without it, naming the extra that installs it; ``import rheon``
imports no Polars.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from rheon import _spec
from rheon._rheon import spec_coef_fields, spec_output_fields, spec_output_index
from rheon._spec import _json

if TYPE_CHECKING:
    import polars as pl
else:
    from rheon._duration import _PolarsTypes as pl


def _need_polars(who: str) -> None:
    """Refuse, naming the extra, when Polars cannot be imported: ``who``
    returns a Polars frame, which the extension makes through Polars."""
    try:
        import polars  # noqa: F401
    except ImportError:
        raise ImportError(
            f"{who}: it returns a Polars frame, and Polars is not installed. Install it "
            'with the extra: pip install "rheon[polars]".'
        ) from None


def output_fields(spec: dict[str, Any]) -> list[str]:
    """Return the field names a spec writes in output order.

    Use this helper to inspect a spec's fields before feeding any data. For an
    entire bank, read :attr:`rheon.polars.ModelBank.output_fields`; to inspect
    each field's metadata and dtype, use :func:`output_index`.

    .. rubric:: Parameters

    ``spec``
        Spec dictionary returned by a builder in :mod:`rheon.spec`.

    .. rubric:: Returns

    List of field names in the exact order they appear in the output column.

    .. rubric:: Raises

    ``ValueError``
        If ``spec`` is malformed or fails spec validation.

    .. rubric:: Examples

    Inspect the output field names of a two-ridge regression spec:

    .. code-block:: python

        spec = rp.spec.ewridge(
            "ridge", targets=["y"], features=["x0", "x1"], half_life=100.0, ridge=[1e-6, 0.1]
        )
        fields = rp.spec.output_fields(spec)
        print(fields[:4])                         # each ridge value's prediction and residual
        print(fields[4:])                         # the fields the ridge values share

    .. code-block:: text

        ['pred_y__r0.000001', 'resid_y__r0.000001', 'pred_y__r0.1', 'resid_y__r0.1']
        ['weight_sum', 'settled_frac', 'withheld_reason', 'coef', 'support_coef']

    .. rubric:: See also

    - :func:`output_index`, structured metadata table for every field.
    - `OUTPUTS.md
      <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md>`_,
      output field reference across all models.
    """
    return spec_output_fields(_json(spec))


def output_index(spec: dict[str, Any]) -> pl.DataFrame:
    """Return a Polars frame describing every field a spec writes.

    Use this helper to look up field names by filtering on metadata such as
    ``kind``, ``target``, ``ridge``, or ``half_life`` rather than assembling
    names by hand. For bare field names use :func:`output_fields`, and for
    positions inside ``coef`` lists use :func:`coef_fields`.

    .. rubric:: Parameters

    ``spec``
        Spec dictionary returned by a builder in :mod:`rheon.spec`.

    .. rubric:: Returns

    Polars ``DataFrame`` with one row per field in output order. Every row is
    uniquely identified by the columns other than ``field``:

    ``field``
        Exact field name in the output column.
    ``kind``
        Field stem such as ``pred``, ``resid``, ``sigma``, ``weight_sum``,
        ``coef``, ``penalty_selected``, or ``selected``.
    ``target``
        Target column associated with the field, or null.
    ``instance``
        Instance suffix such as ``"@h500"``, or ``""`` for a single instance
        (matching :meth:`~rheon.polars.ModelBank.coef`,
        :meth:`~rheon.polars.ModelBank.gram`, and
        :meth:`~rheon.polars.ModelBank.closed_groups`). Null on cross-instance
        selection/averaging fields and spec-level clocks.
    ``half_life``, ``lam``
        Instance decay parameters. ``half_life`` is in clock units (seconds for
        durations such as ``300.0`` for ``"5m"``, ``inf`` for no decay, null
        under ``lam``); ``lam`` holds the spec's ``lam`` and is null under
        ``half_life``.
    ``ridge``, ``feature_set``, ``penalty``
        Grid parameters (ridge penalty, feature-set name, lasso penalty), null
        when the spec has no such grid.
    ``quantile``
        Quantile level for ``resid_quantiles``, ``mahal_quantiles``,
        ``pinball``, ``tdigest``, or ``ddsketch`` fields.
    ``coverage``
        Nominal coverage level for conformal fields (``lo``, ``hi``,
        ``coverage``, ``width``, ``winkler``), or null.
    ``lag``
        Lag in learned rows for an ``ew_cov`` ``lag_corr`` field.
    ``component``
        Principal-component index for ``pc<j>_*`` fields, or period index ``k``
        for ``spectral`` ``power_p<k>_<t>`` fields.
    ``state``
        Hidden-state index for ``hmm`` posteriors (``filtered_state<s>``,
        ``predicted_state<s>``).
    ``class``
        Class label for ``ew_class`` posteriors (``p_<class>``).
    ``columns``
        Input columns represented by the field (single column for univariate
        moments, feature health, or ``bocpd`` predictive means; ordered pair for
        covariances/correlations; all features for ``mahal``, PCA, clustering,
        and regime outputs; or block names for ``deco``), or null.
    ``dtype``
        Polars dtype tag declared before reading data: ``f64``, ``bool``,
        ``list[f64]``, ``list[list[f64]]`` (embargoed ``kalman`` smoothed
        outputs), ``enum`` (ordered ``Enum`` for ``class`` or ``selected_<t>``),
        ``cat`` (``Categorical`` for ``withheld_reason``), ``i64`` (counts,
        states, row indices, ids, cluster labels), ``clock`` (``scored_clock``,
        ``learned_clock``, ``smoothed_for`` matching the clock column's dtype),
        or ``list[clock]`` (embargoed or clock-span ``smoothed_for``).

    .. rubric:: Raises

    ``ImportError``
        If Polars is not installed.
    ``ValueError``
        If ``spec`` is malformed or fails spec validation.

    .. rubric:: Examples

    Look up a grid prediction field using ``df`` from `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        grid = rp.spec.ewridge(
            "m", targets=["y"], features=["x0", "x1"], half_life=[100.0, 500.0], ridge=[1e-6, 0.5]
        )
        out = rp.ModelBank([grid]).fit_predict(df)    # a half-life grid by a ridge grid
        idx = rp.spec.output_index(grid)
        name = idx.filter(
            (pl.col("kind") == "pred")
            & (pl.col("target") == "y")
            & (pl.col("ridge") == 0.5)
            & (pl.col("half_life") == 500.0)
        )["field"].item()
        print(name, out["m"].struct.field(name).count())

    .. code-block:: text

        pred_y__r0.5@h500 394

    .. rubric:: See also

    - :func:`output_fields`, field names alone.
    - :func:`coef_fields`, positions and unnested names of ``coef`` entries.
    - `OUTPUTS.md
      <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md>`_,
      output field reference across all models.

    .. rubric:: Notes

    **Field naming grammar.** Names are built directly by the Rust extension so
    this table cannot drift from runtime output. Reading left to right, each name
    combines ``kind``, optional qualifier (``q`` quantile, ``l`` lag), target or
    column names, grid point after ``__`` (``r`` ridge, ``p`` penalty), and
    instance suffix after ``@`` (``h`` half-life). Indexed families attach their
    index directly to the stem (``pc0_var``, ``filtered_state0``,
    ``pc0_loading_x1``).
    """
    _need_polars("rheon.spec.output_index")
    return spec_output_index(_json(spec))


def coef_fields(spec: dict[str, Any]) -> pl.DataFrame:
    """Return a Polars frame mapping every coefficient to its list position and unnested name.

    Use this helper to index a coefficient inside ``coef`` lists across
    instances or to look up the column names created by
    :meth:`~rheon.polars._frame.LazyFrameRheonNamespace.unnest`. For a single
    ``coef`` list's layout without instance columns, use :func:`coef_index`.

    .. rubric:: Parameters

    ``spec``
        Spec dictionary returned by a builder in :mod:`rheon.spec`.

    .. rubric:: Returns

    Polars ``DataFrame`` with one row per instance, target, grid point, and
    term. Empty (with the same schema) for kinds without fixed-layout
    coefficients (``ew_cov``, ``seqtest``, ``marginal``, ``rcov``,
    ``corrchange``, ``bocpd``, ``audit``, and ``micro``). Columns:

    ``field``
        ``coef`` list field name (``coef``, or ``coef@h500`` on a half-life
        grid).
    ``position``
        Zero-based index inside that ``coef`` list.
    ``name``
        Column name emitted by
        :meth:`~rheon.polars._frame.LazyFrameRheonNamespace.unnest`:
        ``coef_{target}_{term}{combo}{instance}`` (for example
        ``coef_y_x1__r0.5@h500``), or ``coef_{entry}{instance}`` for
        :func:`deco`.
    ``target``, ``instance``, ``half_life``, ``lam``, ``ridge``, ``feature_set``, ``penalty``
        Same metadata columns as :func:`output_index` (``target`` holds the
        label column for :func:`ew_class`, entry name for :func:`deco`, and null
        for :func:`kmeans` and :func:`hmm`).
    ``cluster``, ``state``, ``class``, ``arm``
        Entity identifier for :func:`kmeans` centers, :func:`hmm` states,
        :func:`ew_class` classes, or bandit arms; null for other kinds.
    ``term``
        Term label: ``"intercept"``, a feature name, ``"level"`` / ``"trend"``
        for :func:`holt`, or ``"rho"`` for :func:`deco`.

    .. rubric:: Raises

    ``ImportError``
        If Polars is not installed.
    ``ValueError``
        If ``spec`` is malformed or fails spec validation.

    .. rubric:: Examples

    Locate a slope inside a half-life-by-ridge grid using ``df`` from
    `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        grid = rp.spec.ewridge(
            "m", targets=["y"], features=["x0", "x1"], half_life=[100.0, 500.0], ridge=[1e-6, 0.5]
        )
        out = rp.ModelBank([grid]).fit_predict(df)    # a half-life grid by a ridge grid
        cf = rp.spec.coef_fields(grid)
        row = cf.filter(
            (pl.col("target") == "y")
            & (pl.col("term") == "x1")
            & (pl.col("ridge") == 0.5)
            & (pl.col("half_life") == 500.0)
        ).row(0, named=True)
        slope = out["m"].struct.field(row["field"]).list.get(row["position"])
        print(row["field"], row["position"], row["name"])

    .. code-block:: text

        coef@h500 5 coef_y_x1__r0.5@h500

    .. rubric:: See also

    - :func:`coef_index`, single-list layout shared across instances.
    - :func:`output_index`, metadata table for every output field.
    - :meth:`~rheon.polars._frame.LazyFrameRheonNamespace.unnest`, which emits
      the named columns.

    .. rubric:: Notes

    Generated directly from the Rust layout rules so indices cannot drift from
    runtime output. Entries appear in declaration order across targets and grid
    points (intercept first when present, then features; features excluded from
    a feature set read ``0.0``). The ``coef_`` prefix and target prevent
    collisions with input feature columns after unnesting.
    """
    _need_polars("rheon.spec.coef_fields")
    return spec_coef_fields(_json(spec))


#: :func:`coef_index`'s columns, of a :func:`coef_fields` frame.
_INDEX_COLUMNS = (
    "position",
    "target",
    "ridge",
    "feature_set",
    "penalty",
    "cluster",
    "state",
    "class",
    "arm",
    "term",
)


def _index_columns(fields: pl.DataFrame) -> pl.DataFrame:
    """:func:`coef_index`'s columns of a :func:`coef_fields` frame: the one
    place they are chosen, so a bank with no coefficients lays out the empty
    frame :meth:`ModelBank.coef` gives with them too (review round 4, SF3)."""
    return fields.select(_INDEX_COLUMNS)


def _coef_index_schema() -> pl.Schema:
    """The schema of every :func:`coef_index` frame, whatever the spec: the
    empty layout of a spec with no coefficients."""
    return _index_columns(
        coef_fields(_spec.ew_cov("_", features=["_"], stats=["mean"], half_life=1.0))
    ).schema


def coef_index(spec: dict[str, Any]) -> pl.DataFrame:
    """Return a Polars frame giving the shared position layout of a spec's ``coef`` lists.

    Use this helper to find which position inside any instance's ``coef`` list
    holds a given coefficient. For the per-instance field names and unnested
    column names, use :func:`coef_fields`.

    .. rubric:: Parameters

    ``spec``
        Spec dictionary returned by a builder in :mod:`rheon.spec`.

    .. rubric:: Returns

    Polars ``DataFrame`` with one row per position, mapping ``position`` to
    ``target``, ``ridge``, ``feature_set``, ``penalty``, ``cluster``, ``state``,
    ``class``, ``arm``, and ``term`` (``"intercept"``, feature name, ``"level"``
    / ``"trend"`` for :func:`holt`, or ``"rho"`` for :func:`deco`). Empty with
    the same schema for specs without a fixed ``coef`` layout (``ew_cov``,
    ``seqtest``, ``micro``, ``marginal``, ``rcov``, ``corrchange``, ``bocpd``,
    and ``audit``).

    .. rubric:: Raises

    ``ImportError``
        If Polars is not installed.
    ``ValueError``
        If ``spec`` is malformed or fails spec validation.

    .. rubric:: Examples

    Look up a coefficient position using ``df`` from `Example data
    <https://github.com/rheon-dev/rheon/blob/main/docs/EXAMPLE-DATA.md>`_:

    .. code-block:: python

        grid = rp.spec.ewridge(
            "m", targets=["y"], features=["x0", "x1"], half_life=[100.0, 500.0], ridge=[1e-6, 0.5]
        )
        out = rp.ModelBank([grid]).fit_predict(df)    # a half-life grid by a ridge grid
        ci = rp.spec.coef_index(grid)
        pos = ci.filter(
            (pl.col("target") == "y") & (pl.col("ridge") == 0.5) & (pl.col("term") == "x1")
        )["position"].item()
        slope = out["m"].struct.field("coef@h100").list.get(pos)
        print(ci.height, pos)

    .. code-block:: text

        6 5

    .. rubric:: See also

    - :func:`coef_fields`, per-instance field names and unnested column names.
    - :func:`output_index`, metadata table for every output field.
    """
    _need_polars("rheon.spec.coef_index")
    import polars as pl

    cf = coef_fields(spec)
    if cf.is_empty():
        return _index_columns(cf)
    return _index_columns(cf.filter(pl.col("field") == cf["field"][0]))
