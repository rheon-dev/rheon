"""sarima's slots from the clock (sarima.rs:724-733, missing_slots): each row
advances round(d_clock / spacing) slots, at least 1, rounded step by step with
no remainder carried. Rows on a unit grid whose stamps jitter by +-J (uniform):
the slots the model counts against the slots the clock spans, and against a
rule that carries the remainder (slot index = round((t - t0) / spacing))."""
import numpy as np

def rust_round(x):  # f64::round: half away from zero
    return np.sign(x) * np.floor(np.abs(x) + 0.5)

rng = np.random.default_rng(0)
n = 10_000
for J in (0.2, 0.25, 0.3, 0.4):
    t = np.arange(n) + rng.uniform(-J, J, n)
    d = np.diff(t)
    step = np.maximum(rust_round(d), 1.0)           # n < 1 -> the next slot
    model_slots = int(step.sum())
    phantom = int((step == 2).sum())
    carried = rust_round(t - t[0])
    exact = int(carried[-1])
    worst = int(np.abs(carried - np.arange(n)).max())
    print(f"jitter +-{J}: true slots {n - 1}, model counts {model_slots} "
          f"({phantom} rows each preceded by a slot that is not there; drift {model_slots - (n - 1)}); "
          f"remainder carried: {exact} slots, no row more than {worst} slot from its place")
