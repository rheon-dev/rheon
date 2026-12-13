"""Replica of the stream's bookkeeping under `label_clock` (3d174eac1):

- stream/label_delay.rs `hold_for_label` / `release_labels` / `hold_row`:
  a row is buffered with the step it ARRIVED with (`plan.d_clock`, the
  stream clock's step, capped at gap_cap), and released with the step of the
  clock of labels learned (`adv.d_clock`, label time less the label time
  before it, capped at gap_cap, 0 for the first).
- stream.rs:5523-5529: `pending_clock += plan.d_clock` on a buffered or
  parked row, `-= plan.d_clock` on a released one (the LABEL step).
- stream.rs:4457-4460: a scored row's step is
  `score_d = min(pending_clock + d_clock, gap_cap)`.
- stream.rs:4443: `settled_frac` reads `decay_time + pending_clock`.

What the row is actually away from the newest label the model has learned:
`now - L_last` (the model learned that row AT its label time), or, on the
embargo's reading, `now - clock of the newest row learned`.
"""
import math

def run(rows, cap=math.inf, name=""):
    """rows: (clock, label or None), in arrival order."""
    pending = []            # (label, arrival clock), ordered by label
    held = 0.0              # Persisted::pending_clock
    decay_time = 0.0
    prev = None             # stream clock
    learned = None          # clock of labels learned
    newest_row = None       # arrival clock of the newest row learned
    print(f"--- {name} (gap_cap = {cap})")
    print(f"{'clock':>7} {'score_d':>9} {'now-L_last':>11} {'now-T_last':>11} {'held':>8} {'decay_time':>10}")
    for t, lab in rows:
        d = 0.0 if prev is None else min(t - prev, cap)
        prev = t
        # release every held row whose label time the clock has reached
        while pending and pending[0][0] <= t:
            l, arrived = pending.pop(0)
            step = 0.0 if learned is None else min(l - learned, cap)
            learned = l
            newest_row = arrived
            held -= step            # stream.rs:5527
            decay_time += step
        score_d = min(held + d, cap)
        true_label = (t - learned) if learned is not None else float("nan")
        true_row = (t - newest_row) if newest_row is not None else float("nan")
        print(f"{t:7.1f} {score_d:9.1f} {true_label:11.1f} {true_row:11.1f} {held:8.1f} {decay_time:10.1f}")
        held += d                   # buffered or parked: stream.rs:5525
        if lab is not None:
            pending.append((lab, t))
            pending.sort(key=lambda p: p[0])

# 1. The first label is a day late (1440 minutes), every later one a minute.
rows = [(0.0, 1440.0)] + [(float(t), float(t) + 1.0) for t in range(1441, 1450)]
run(rows, name="first label 1440 late, the rest 1 late")

# 2. Constant delay 6: the case the embargo-equivalence test covers.
rows = [(float(t), float(t) + 6.0) for t in range(0, 40, 4)]
run(rows, name="constant delay 6")

# 3. A batch at one clock whose labels spread over a gap longer than gap_cap.
rows = [(0.0, 30.0), (0.0, 60.0), (0.0, 90.0), (0.0, 120.0), (0.0, 150.0),
        (180.0, 200.0), (185.0, 205.0), (190.0, 210.0), (230.0, 250.0)]
run(rows, cap=60.0, name="batch at clock 0, labels 30..150, next row at 180")
