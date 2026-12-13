# M5-port: the instruments behind REVIEW-M5.md

Python ports of `dist_fit`'s guard and four of its fits at rheon/main 3d174eac1, written for the 584 review; scratch, not
part of the repo. `trusted.py` (trusted.rs), `tfit.py` (student_t.rs + t_fit.rs), `skt.py` (skew_t.rs + skewt_fit.rs),
`jsu.py` and `nig.py` (johnson_su.rs, nig.rs, fit4.rs; `nig.py` holds the generic `Fit4`).

Run: `./run.sh <script.py>` prepends `rh.py` and runs under slot 1's interpreter (`.claude/slots/1/.venv`, whose extension
was built at 3d174eac1). The paths inside `rh.py` and `run.sh` point at the review session's scratch directory: change
them to this folder first.

- `val_*.py`: each port against the build (every row's verdict, the reported parameters).
- `probe*.py`: the build alone, as a black box (the GED's shortfall, extreme values, weights, timing, normal streams).
- `exp_*.py`: the ports with the exact box decrement, scipy's maximum, and changed guards or starts; `out_*.txt` their output.
  `out_f4.txt` is `exp_f4.py`'s, `out_t1.txt` is `exp_t1.py`'s.
- `exp_jsu2.py` (a prior weight tempered by the guard's statistic) and `exp_f4b.py`'s start (taken at the score test's
  first rejection, with no precision condition) are attempts that did not work; the review says so.
