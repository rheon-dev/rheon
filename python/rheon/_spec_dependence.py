"""The nonlinear dependence builder, :func:`dependence`: a part of
:mod:`rheon.spec`, split from ``_spec.py`` to keep it under the repository's
file-size cap. Import it from :mod:`rheon.spec`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Literal, Unpack

from rheon._duration import Duration
from rheon._kwargs import CommonKwargs
from rheon._spec import TargetList, _checked, _common, _listed, _who
from rheon._spec_words import quoted, refusal


def _target_names(targets: TargetList) -> list[str]:
    names: list[str] = []
    for t in targets:
        if isinstance(t, str):
            names.append(t)
        elif isinstance(t, Mapping):
            name = t.get("name") or t.get("column")
            if isinstance(name, str):
                names.append(name)
        elif hasattr(t, "meta"):
            # A target written as a window expression, by its output name, as
            # a formula target is read (review 584, P7-14).
            try:
                names.append(t.meta.output_name())
            except Exception:  # noqa: BLE001 - a nameless expression names no edges
                continue
    return names


def _resolve_edges(
    who: str,
    param: str,
    role_singular: str,
    role_plural: str,
    names: Sequence[str],
    edges: dict[str, list[float]] | list[list[float]] | None,
) -> list[list[float]] | None:
    if edges is None:
        return None
    if isinstance(edges, dict):
        problems: list[Exception] = []
        missing = [c for c in names if c not in edges]
        if missing:
            problems.append(
                ValueError(
                    f"{who}: {param} must give edges for every {role_singular}, but it has none "
                    f"for {_listed([quoted(c) for c in missing])}. Add a list of edges for each, "
                    f"or pass a list of lists in the order of {role_plural}."
                )
            )
        extra = [c for c in edges if c not in names]
        if extra:
            verb = f"is not a {role_singular}" if len(extra) == 1 else f"are not {role_plural}"
            pronoun = "it" if len(extra) == 1 else "them"
            problems.append(
                ValueError(
                    f"{who}: {param} must name only {role_plural}, but it names "
                    f"{_listed([quoted(c) for c in extra])}, which {verb}. "
                    f"Remove {pronoun} from {param}, or add {pronoun} to {role_plural}."
                )
            )
        if problems:
            raise refusal(who, problems)
        return [list(edges[c]) for c in names]
    resolved = [list(e) for e in edges]
    if len(resolved) != len(names):
        raise ValueError(
            f"{who}: {param} must hold one list of edges for each {role_singular}, "
            f"{len(names)} in all, but it holds {len(resolved)}. Give one list for each "
            f"{role_singular}, in the order of {role_plural}."
        )
    return resolved


@_checked
def dependence(
    name: str,
    *,
    targets: TargetList,
    features: list[str],
    measures: list[Literal["mi", "mi_mm", "spearman", "kendall", "xi"]] | None = None,
    bins: int | None = None,
    target_bins: int | None = None,
    bin_rule: Literal["quantile", "fixed"] | None = None,
    bin_warm_rows: int | None = None,
    bin_warm_span: float | Duration | None = None,
    bin_edges: dict[str, list[float]] | list[list[float]] | None = None,
    target_bin_edges: dict[str, list[float]] | list[list[float]] | None = None,
    window_rows: int | None = None,
    window_size: float | Duration | None = None,
    closed: Literal["right", "both"] = "right",
    rank_every: float | Duration | None = None,
    rank_every_rows: int | None = None,
    **common: Unpack[CommonKwargs],
) -> dict[str, Any]:
    """Online nonlinear dependence between every feature and target pair.

    Use it to detect nonlinear, non-monotone, or rank relationships such as parabolic,
    periodic, or threshold patterns that linear correlation misses. Every measure is
    computed out-of-sample before learning each row and is also available as a tidy
    table via :meth:`rheon.polars.ModelBank.dependence`. Use :func:`marginal` for linear
    slopes and binned averages, or :func:`ew_cov` for joint linear correlations.

    .. rubric:: Parameters

    The shared stream parameters (such as ``clock``, ``group``, and ``weight``) are
    documented in :mod:`rheon.spec`. ``half_life`` or ``lam`` decays the
    mutual-information tables; when omitted, rows carry equal weight (across all history
    or inside a hard window). Finite decay is mutually exclusive with hard windows and
    with rank measures. A weight-0 row counts in no clock, window, or warm-up, and a
    null target leaves that target's pairs unchanged. This model's own parameters:

    ``targets``
        Target columns (or formula targets) paired with every column in ``features``.
        Required.
    ``features``
        Feature columns paired with every column in ``targets``. Required.
    ``measures``
        Non-empty subset of ``"mi_mm"`` (Miller-Madow bias-corrected binned mutual
        information in nats), ``"mi"`` (plug-in binned MI in nats), ``"spearman"``
        (Spearman rank correlation), ``"kendall"`` (Kendall's tau-b), and ``"xi"``
        (Chatterjee's xi). Default ``None`` selects ``["mi_mm"]`` to remove the upward
        finite-sample bias of plug-in ``"mi"`` on independent streams.
    ``bins``
        Number of bins per feature when ``"mi"`` or ``"mi_mm"`` is active (2 to 65,534).
        Default ``None`` chooses the largest ``B <= 16`` keeping at least five rows per
        joint cell when sample size is known at spec time, or 16 otherwise (see Notes).
        Refused alongside ``bin_edges`` or when neither MI measure is active.
    ``target_bins``
        Number of bins per target when ``"mi"`` or ``"mi_mm"`` is active (2 to 65,534).
        Default ``None`` matches ``bins``. Refused alongside ``target_bin_edges`` or
        when neither MI measure is active.
    ``bin_rule``
        Rule for learning interior bin edges during warm-up: ``"quantile"`` (default,
        equal-weight quantiles) or ``"fixed"`` (equal-width intervals across the warm-up
        range).
    ``bin_warm_rows``
        Positive-weight rows held before bin edges are fixed and replayed into the joint
        tables (at least 2). Default ``None`` sizes the warm-up from the bin counts (see
        Notes). Mutually exclusive with ``bin_warm_span``.
    ``bin_warm_span``
        Span held before bin edges are fixed (requiring at least 2 positive-weight
        rows), in clock units (or a duration on a temporal clock). Checked live against
        ``max_state_bytes``; mutually exclusive with ``bin_warm_rows``. Default ``None``.
    ``bin_edges``
        Fixed strictly increasing interior bin edges per feature, as a dict keyed by
        column name or a list of lists in ``features`` order. Default ``None``.
    ``target_bin_edges``
        Fixed strictly increasing interior bin edges per target, as a dict keyed by
        target name or a list of lists in ``targets`` order. Providing both
        ``bin_edges`` and ``target_bin_edges`` skips warm-up so MI starts immediately.
        Default ``None``.
    ``window_rows``
        Hard window of the latest this many positive-weight rows (at least 2). Required
        when any rank measure is active unless ``window_size`` is set. Refused alongside
        ``window_size`` or finite decay. Default ``None``.
    ``window_size``
        Hard window spanning this duration, in clock units (or a duration on a temporal
        clock). Checked live against ``max_state_bytes``; required for rank measures
        unless ``window_rows`` is set. Refused alongside ``window_rows`` or finite
        decay. Default ``None``.
    ``closed``
        Boundary inclusion for ``window_size``: ``"right"`` (default, excludes rows at
        exact age ``window_size``) or ``"both"`` (includes them). Refused without
        ``window_size``.
    ``rank_every``
        Refresh cadence for per-row ``"spearman"`` and ``"xi"`` values, in clock units
        (or a duration on a temporal clock). Held constant between refreshes, while
        :meth:`rheon.polars.ModelBank.dependence` always computes fresh ranks. Mutually
        exclusive with ``rank_every_rows`` and refused when neither measure is active.
        Default ``None``.
    ``rank_every_rows``
        Refresh cadence for per-row ``"spearman"`` and ``"xi"`` values in learned rows
        (at least 1). Default ``None`` refreshes every learned row. Mutually exclusive
        with ``rank_every`` and refused when neither measure is active.
    ``max_state_bytes``
        Maximum state size per group in bytes (default ``262144``, 256 KB; at most the
        bank's ``max_total_bytes``). Fixed sizes are checked when building the spec;
        dynamic sizes under ``window_size`` or ``bin_warm_span`` issue a readiness
        warning past half and fail before exceeding the cap.

    .. rubric:: Output

    One output column, named after the spec, holds a record of these fields on each row.
    `docs/OUTPUTS.md#dependence
    <https://github.com/rheon-dev/rheon/blob/main/docs/OUTPUTS.md#dependence>`_ lists
    every field's type and null conditions:

    ``mi_mm_<f>_<t>``, ``mi_<f>_<t>``, ``spearman_<f>_<t>``, ``kendall_<f>_<t>``, ``xi_<f>_<t>``
        One field per active measure in ``measures`` order, feature ``f``, and target
        ``t``. Null while MI edges are warming up, before enough observations exist, or
        when a column is constant or confined to a single bin. Rank measures count rows
        unweighted, while ``weight_sum`` sums row weights.
    ``weight_sum``
        Accumulated positive weight before the current row (decayed or inside the hard
        window).
    ``settled_frac``, ``withheld_reason``
        Standard readiness fields (:mod:`rheon.spec`). ``withheld_reason`` reports
        ``"below_warm_rows"`` while MI bin edges are warming up, even when rank measures
        are already emitting.

    .. rubric:: Raises

    In addition to the shared spec errors (:mod:`rheon.spec`), ``ValueError`` for empty,
    duplicate, or unknown ``measures``, rank measures without ``window_rows`` or
    ``window_size``, finite decay alongside a hard window or rank measure, both
    ``window_rows`` and ``window_size`` set, ``closed="both"`` without ``window_size``,
    invalid bin counts or non-monotone edges, unused binning or rank-cadence settings,
    or state exceeding ``max_state_bytes`` (checked at build time for fixed state and
    during ``fit_predict`` for dynamic spans).

    .. rubric:: Update equation

    For each feature-target pair ``(x, y)`` over the active sample (all history, decayed
    tables, or the hard window), with joint bin weights ``n_ab``, marginals ``n_a`` and
    ``n_b``, total weight ``N``, occupied bin counts ``B_xy``, ``B_x``, ``B_y``, Kish
    effective count ``N_e = (sum w)**2 / sum(w**2)``, concordant/discordant pair
    counts ``n_c``/``n_d``, tie counts ``n_1``/``n_2``, total pairs ``n_0``, and sorted
    ranks ``r_i``/``l_i``:

    .. code-block:: text

        MI     = sum_{n_ab > 0} (n_ab / N) * ln((n_ab / n_a) * (N / n_b))
        MI_MM  = MI - (B_xy - B_x - B_y + 1) / (2 * N_e)
        tau_b  = (n_c - n_d) / sqrt((n_0 - n_1) * (n_0 - n_2))
        rho    = corr(avg_rank(x), avg_rank(y))
        xi     = 1 - n * sum |r_{i+1} - r_i| / (2 * sum l_i * (n - l_i))

    .. rubric:: Examples

    This example generates a noisy parabola ``y = x**2`` with near-zero linear
    correlation and reads nonlinear dependence from :meth:`rheon.polars.ModelBank.dependence`:

    .. code-block:: python

        import numpy as np

        rng = np.random.default_rng(7)
        x = rng.uniform(-2.0, 2.0, 600)
        y = x**2 + 0.1 * rng.standard_normal(600)
        frame = pl.DataFrame({"x": x, "y": y})

        spec = rp.spec.dependence(
            "dep",
            targets=["y"],
            features=["x"],
            measures=["mi", "mi_mm", "spearman", "kendall", "xi"],
            bins=10,
            bin_warm_rows=200,
            window_rows=300,
        )
        bank = rp.ModelBank([spec])
        out = bank.fit_predict(frame)
        row = bank.dependence("dep").row(0, named=True)
        print(f"mi={row['mi']:.2f}, xi={row['xi']:.2f}, spearman={row['spearman']:+.2f}")

    .. code-block:: text

        mi=1.26, xi=0.87, spearman=+0.04

    .. rubric:: See also

    - :meth:`rheon.polars.ModelBank.dependence`, for the tidy table of every pair's
      current nonlinear dependence readings.
    - :func:`marginal`, for linear correlation, slope, lags, and binned mean target
      curves.
    - :func:`ew_cov`, for joint exponentially weighted covariance and linear correlation.

    .. rubric:: Notes

    **Miller-Madow bias correction.** Plug-in ``"mi"`` matches
    ``sklearn.metrics.mutual_info_score`` on the same discretized bins and is clamped at
    0 against rounding noise, leaving an upward finite-sample bias of roughly
    ``(B_x - 1)(B_y - 1) / (2 * N_e)`` under independence. ``"mi_mm"`` (the default)
    subtracts the Miller-Madow correction using Kish's effective count ``N_e`` and
    stays unclamped below 0 so averages over independent streams stay centered near 0; a
    negative reading indicates no detected dependence.

    **Automatic bin count and warm-up sizing.** When ``bins`` is omitted and sample size
    ``N`` is known at spec time (``window_rows`` or ``(1 + lam) / (1 - lam)`` on a row
    clock), ``bins`` picks the largest ``B <= 16`` with ``5 * B**2 <= N`` (for example,
    7 at a 300-row window or 5 at a 50-row half-life) to keep plug-in bias small;
    otherwise it defaults to 16. Under unequal row ``weight``, set ``bins`` explicitly so
    ``5 * bins * target_bins`` does not exceed the expected Kish size. When
    ``bin_warm_rows`` is omitted, it defaults to
    ``max(ceil(125 * max(B_x, B_y)**2 / 32), 5 * B_x * B_y)`` (shrunk to ``window_rows``
    and capped to fit ``max_state_bytes``), holding each edge's rank standard error
    within a quarter of a bin.

    **Per-column warm-up and window re-binning.** Without a hard window, any column whose
    effective count falls short when warm-up finishes keeps buffering until ready (or is
    abandoned as null if buffering would pass half of ``max_state_bytes``). A column that
    is constant during warm-up or drifts into a single bin emits null rather than 0. When
    a hard window also stores values for a rank measure, bin edges are re-learned from
    the window on the rank cadence so drifting columns keep equal-mass bins.

    **Rank measures and tie handling.** ``tau_b`` runs incrementally in ``O(W)`` per row
    per pair and trims expired rows at the row's clock stamp before reading. ``rho``
    matches ``scipy.stats.spearmanr``. ``xi`` equals ``scipy.stats.chatterjeexi``
    averaged analytically over random tie breaks in ``x`` using sorted ranks and prefix
    sums, avoiding spurious dependence when arrival order matches time order on tied
    features.
    """
    who = _who(name)
    feat_list = list(features)
    resolved_x_edges = _resolve_edges(who, "bin_edges", "feature", "features", feat_list, bin_edges)
    resolved_y_edges = _resolve_edges(
        who,
        "target_bin_edges",
        "target",
        "targets",
        _target_names(targets),
        target_bin_edges,
    )
    model: dict[str, Any] = {
        "type": "dependence",
        "measures": None if measures is None else list(measures),
        "bins": bins,
        "target_bins": target_bins,
        "bin_rule": bin_rule,
        "bin_warm_rows": bin_warm_rows,
        "bin_warm_span": bin_warm_span,
        "bin_edges": resolved_x_edges,
        "target_bin_edges": resolved_y_edges,
        "window_rows": window_rows,
        "window_size": window_size,
        "closed": None if closed == "right" else closed,
        "rank_every": rank_every,
        "rank_every_rows": rank_every_rows,
    }
    model = {k: v for k, v in model.items() if v is not None}
    return _common(name, model, targets=targets, features=feat_list, **common)
