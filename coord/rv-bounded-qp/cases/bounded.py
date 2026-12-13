"""Bounded ewridge fits at ordinary target scales (LIN-01): what the qp tolerance change moves."""


def _specs(po, ctx):
    k = ctx["k"]
    common = dict(
        targets=ctx["targets"],
        features=ctx["features"],
        group=ctx["group"],
        clock="t",
        gap_cap=ctx["gap_cap"],
        half_life=ctx["half_life"],
        weight="w",
    )
    return [
        po.spec.ewridge("nonneg", coef_min=0.0, **common),
        po.spec.ewridge("box", coef_min=-0.3, coef_max=0.3, **common),
        po.spec.ewridge("simplex", coef_min=0.0, coef_sum=1.0, **common),
        po.spec.ewridge("std_nonneg", coef_min=0.0, standardize=True, ridge=1e-3, **common),
        po.spec.ewridge("win_nonneg", coef_min=0.0, window_size=ctx["half_life"] * 2, **common),
        po.spec.ewridge("grid_nonneg", coef_min=0.0, ridge=[1e-6, 1e-2, 1.0], **common),
        po.spec.ewridge(
            "prior_box",
            coef_min=-0.5,
            coef_max=0.5,
            coef_prior=[[0.1] * (k + 1)] * len(ctx["targets"]),
            **common,
        ),
    ]


CASES = [
    {"name": "bounded/k4-g3", "rows": 20_000, "k": 4, "groups": 3, "chunk": 700, "specs": _specs},
    {"name": "bounded/k8-g1", "rows": 20_000, "k": 8, "groups": 0, "chunk": None, "specs": _specs},
    {
        "name": "bounded/k6-t2-save-shift",
        "rows": 20_000,
        "k": 6,
        "targets": 2,
        "groups": 2,
        "chunk": 900,
        "save_at": 0.5,
        "shift": True,
        "specs": _specs,
    },
]
