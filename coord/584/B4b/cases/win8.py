"""B4b: the windows operators WIN-8 (option (d)) touches, and the harmonic profile."""


def _ops(window, closed, nullish):
    def windows(po, ctx):
        x, x1 = ctx["features"][0], ctx["features"][1]
        hl = ctx["half_life"]
        kw = {"half_life": hl, "closed": closed}
        if window:
            kw["window_size"] = window * hl
        f = {
            "mean": po.ops.ewm_mean(x, **kw),
            "var": po.ops.ewm_var(x, **kw),
            "std": po.ops.ewm_std(x, **kw),
            "sum": po.ops.ewm_sum(x, **kw),
            "rate": po.ops.ewm_rate(x, **kw),
            "mean_x1": po.ops.ewm_mean(x1, **kw),
            "var_x1": po.ops.ewm_var(x1, **kw),
        }
        return dict(clock="t", gap_cap=ctx["gap_cap"], group=ctx["group"], **f)

    return windows


def _profile(stat, k):
    def windows(po, ctx):
        hl = ctx["half_life"]
        f = {
            "p": po.ops.ewm_profile(
                ctx["features"][0], period=7.0 * hl, harmonics=k, half_life=20 * hl, stat=stat
            )
        }
        return dict(clock="t", gap_cap=ctx["gap_cap"], group=ctx["group"], **f)

    return windows


CASES = []
for window in (None, 3):
    for closed in ("right", "left", "both", "none"):
        for nulls in (0.0, 0.3):
            CASES.append(
                {
                    "name": f"win8/w{window}-{closed}-n{nulls}",
                    "item": "win8",
                    "rows": 20_000,
                    "k": 2,
                    "groups": 3,
                    "chunk": 1000,
                    "null_features": nulls,
                    "save_at": 0.5,
                    "windows": _ops(window, closed, nulls),
                    "timed": False,
                }
            )
for stat in ("mean", "var", "std"):
    for k in (1, 2, 8):
        CASES.append(
            {
                "name": f"profile/{stat}-K{k}",
                "item": "profile",
                "rows": 20_000,
                "k": 1,
                "groups": 2,
                "chunk": 1000,
                "null_features": 0.1,
                "windows": _profile(stat, k),
                "timed": False,
            }
        )
