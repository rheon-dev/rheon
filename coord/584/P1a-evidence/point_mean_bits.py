"""acc.rs plus_point says its (m_b - m_a) / W form makes an unwindowed adjust=True mean match Polars to the bit.
Transcribe Queue::push's unwindowed PointMean fold and compare bits with Polars ewm_mean(adjust=True, ignore_nulls=False)."""
import math, random, struct
import polars as pl
def ulps(a, b):
    ia = struct.unpack("<q", struct.pack("<d", a))[0]; ib = struct.unpack("<q", struct.pack("<d", b))[0]
    return abs(ia - ib)
for hl in [1.0, 5.0, 20.0, 100.0]:
    for nulls in [False, True]:
        random.seed(7)
        xs = [random.gauss(0, 1) for _ in range(2000)]
        if nulls:
            for i in (0, 15, 16, 88, 500, 501, 502): xs[i] = None
        want = pl.DataFrame({"x": xs}).select(pl.col("x").ewm_mean(half_life=hl, adjust=True, ignore_nulls=False))["x"].to_list()
        # rheon: row clock tau += 1 a row; total (s, w) at total_at; f = exp2(-(tau - total_at)/hl)
        s = w = None; total_at = None; tau = 0.0; worst = 0; nbad = 0; n = 0
        first = True
        for i, x in enumerate(xs):
            tau += 1.0
            own_w = 0.0 if x is None else 1.0
            if s is None:
                s, w = (x if x is not None else 0.0), own_w; total_at = tau
            else:
                f = 2.0 ** (-((tau - total_at) / hl))
                sw = f * w  # scaled_point
                if own_w > 0.0:
                    if sw <= 0.0: s, w = x, 1.0
                    else:
                        W = sw + 1.0; s = s + (x - s) / W; w = W
                else:
                    w = sw
                total_at = tau
            if x is not None and want[i] is not None:
                u = ulps(s, want[i]); worst = max(worst, u); nbad += u != 0; n += 1
        print(f"half_life {hl} nulls {nulls}: {nbad} of {n} rows differ from Polars, worst {worst} ulps")
