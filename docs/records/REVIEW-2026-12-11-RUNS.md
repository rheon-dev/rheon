<!-- kind: record -->
# Runs Behind the 2026-12-11 Review

*Scope:* What was run on a built copy of `rheon` for [REVIEW-2026-12-11.md](REVIEW-2026-12-11.md), and what each run showed: the build, the lead's three checks with their scripts in full, and the five verifiers' reports, one section per finding run.

*Status:* As written on 2026-12-11. The verifiers' sections are their own reports. Only their headings, anchors and file paths were changed to fit this record, so a verifier's "I" is that verifier. Nothing here has been acted on.

## The build and the machine

- **Commit:** `47f024631e40c12147b62c4dae8dc316fba29e4e` on `main`, version 2.1.0. `main` moved during the review; the review's record says what that changes.
- **Build:** `maturin develop --profile dev-wheel`, with the crates that `Cargo.lock` lists and the Python packages that `uv.lock` lists, and nothing else. `dev-wheel` is the project's own test profile: the release profile's optimisation level and numerics, without thin LTO and with many codegen units. The wheels' AVX2 target features were not set.
- **Python side:** Python 3.13, polars 2.1.0, numpy 2.5.2, scipy 1.18.1.
- **Machine:** 4 shared cores (Intel Xeon, 2.1 GHz), with a load average between 4 and 11 while the runs were made, because several reviewers shared it.
- **What that means for timings:** read every timing as a ratio between two cases measured in the same script, not as an absolute cost. The released wheels are built with thin LTO and AVX2, so rheon's own loops are somewhat faster there than here.
- **How the runs were made:** through the public Python API only (`rheon.polars`, `rheon.stats`), with fixed seeds, from scripts kept outside the checkout. No file in the checkout was changed, and nothing was fetched from the network.

## How to read this record

- Each finding that a verifier ran has a section headed with its id. The review's "Run on the built library" line for that finding links to it.
- A verifier's verdict is one of: confirmed, confirmed with a correction, or not confirmed. No finding came back not confirmed.
- `scratch/<area>/<name>` names a script or its saved output among the review's working files. Those are not in the repository (hard rule 1 keeps data and tool output out, and the gate lints every Python file in it). They were handed to the owner with the review.
- "New defects met on the way" in a verifier's section are the items the review lists as RUN-01 to RUN-10.
- Finding ids such as `EWR-01` are the review's. Follow one by opening [REVIEW-2026-12-11.md](REVIEW-2026-12-11.md) and searching for the id.

## The lead's three checks

The lead re-ran three results with scripts of its own, written without looking at the reviewers' scripts, so that the findings listed first in the review rest on two independent runs each. Each script is printed in full with its output.

<a id="lead-gap-01"></a>
### GAP-01: look-ahead through a column prior under `label_clock`

The script builds 600 rows on an irregular clock, with a label delay drawn per row from 0, 1, 5 and 40 clock units. An upstream `ewridge` writes its per-row `coef`, and a child `ewridge` takes that column as `coef_prior`. For each of eight labels with a delay of 40, it adds 1,000 to that one label, refits both, and counts the child's predictions that changed at rows whose clock is before the time the label becomes known. A causal fit changes none.

```python
"""Lead's own check of GAP-01: a column coef_prior fed from an undelayed upstream coef,
child under label_clock with per-row delays. Perturb one label and count prediction cells
that move before that label's known time."""
import warnings
import numpy as np, polars as pl
from rheon import polars as rp
warnings.simplefilter("ignore")
rng = np.random.default_rng(7)
n = 600
t = np.cumsum(rng.integers(1, 4, n)).astype(np.float64)
x1 = rng.standard_normal(n); x2 = rng.standard_normal(n)
y0 = 0.6 * x1 - 0.3 * x2 + rng.standard_normal(n)
delay = rng.choice([0.0, 1.0, 5.0, 40.0], n)
F = ["x1", "x2"]

def frame(y, lab):
    return pl.DataFrame({"t": t, "x1": x1, "x2": x2, "y": y, "lab": lab})

def run(y, lab, upstream_delayed, child_kw):
    df = frame(y, lab)
    up_kw = {"label_clock": "lab"} if upstream_delayed else {}
    up = rp.ModelBank([rp.spec.ewridge("u", targets=["y"], features=F, clock="t", half_life=50.0,
                                       gap_cap=10.0, coef_every=0, **up_kw)]).fit_predict(df)
    df = df.with_columns(up.unnest("u")["coef"].alias("upc"))
    c = rp.ModelBank([rp.spec.ewridge("c", targets=["y"], features=F, clock="t", half_life=50.0,
                                      gap_cap=10.0, coef_prior="upc", prior_weight=5.0,
                                      **child_kw)]).fit_predict(df)
    return c.unnest("c")["pred_y"].to_numpy()

def early_cells(lab, upstream_delayed, child_kw, known_time):
    base = run(y0, lab, upstream_delayed, child_kw)
    moved = 0; first = None
    rows = [j for j in range(50, n - 60) if delay[j] == 40.0][:8]
    for j in rows:
        y1 = y0.copy(); y1[j] += 1000.0
        p = run(y1, lab, upstream_delayed, child_kw)
        kt = known_time(j)
        # prediction rows after j whose clock is strictly before the label's known time
        early = [r for r in range(j + 1, n) if t[r] < kt]
        diff = [r for r in early if not (np.isnan(base[r]) and np.isnan(p[r])) and base[r] != p[r]]
        moved += len(diff)
        if diff and first is None:
            r = diff[0]; first = (j, t[j], kt, r, t[r], base[r], p[r])
    return moved, len(rows), first

lab = t + delay
print("A. undelayed upstream coef as prior, child label_clock with per-row delays:",
      early_cells(lab, False, {"label_clock": "lab"}, lambda j: lab[j]))
print("B. upstream with the same label_clock:",
      early_cells(lab, True, {"label_clock": "lab"}, lambda j: lab[j]))
lab7 = t + 7.0
print("C. undelayed upstream, child label_clock = t + 7 for every row:",
      early_cells(lab7, False, {"label_clock": "lab"}, lambda j: lab7[j]))
print("D. undelayed upstream, child embargo=7:",
      early_cells(lab7, False, {"embargo": 7.0}, lambda j: t[j] + 7.0))
```

Output. Each line gives the number of prediction cells that moved early, the number of labels perturbed, and the first such cell as (label row, label clock, time the label is known, prediction row, prediction clock, prediction before, prediction after).

```text
A. undelayed upstream coef as prior, child label_clock with per-row delays: (102, 8, (53, np.float64(112.0), np.float64(152.0), 57, np.float64(123.0), np.float64(-0.10299051340944027), np.float64(2.1346822103430094)))
B. upstream with the same label_clock: (0, 8, None)
C. undelayed upstream, child label_clock = t + 7 for every row: (0, 8, None)
D. undelayed upstream, child embargo=7: (0, 8, None)
```

Reading:

- **A, the finding.** With the upstream fit not delayed and the child under a per-row `label_clock`, 102 predictions moved early over the eight labels. The first: the label at row 53 (clock 112) is known at clock 152, and the prediction at row 57 (clock 123) moved from -0.103 to 2.135.
- **B.** With the upstream under the same `label_clock`, no cell moved.
- **C.** With a constant delay of 7 on the child's `label_clock`, no cell moved.
- **D.** With `embargo=7` on the child, no cell moved.

So the leak needs all of: a column prior, an upstream that learns from a label sooner than the child may, and delays that differ by row. GAP-01 in the review has the code path and the proposed check.

<a id="lead-ewr-01"></a>
### EWR-01 and RUN-01: the first predictions `ewridge` serves

The script fits 400 independent groups with unit noise at the default gates, finds the first row at which a prediction is served, and prints the root-mean-square of prediction minus target at that row and at 1, 4 and 10 rows after it. The noise alone gives 1.0, and a fit of `k` coefficients on many rows gives a little above 1.

```python
"""Lead's own checks on the built copy: the first prediction `ewridge` serves under
half_life=inf, and the default gate in warm-up at a finite half-life (EWR-01, RUN-01).
The default ridge on small-scale features is in lead_ridge.py."""
import warnings
import numpy as np, polars as pl
from rheon import polars as rp
warnings.simplefilter("ignore")

# error of the first served predictions, k features, unit noise, many independent groups
def first_served(k, half_life, groups=400, rows=None, **kw):
    rng = np.random.default_rng(3)
    rows = rows or 6 * k + 40
    g = np.repeat(np.arange(groups), rows)
    X = rng.standard_normal((groups * rows, k))
    beta = rng.standard_normal(k)
    noise = rng.standard_normal(groups * rows)
    y = X @ beta + noise
    df = pl.DataFrame({"g": g, **{f"x{i}": X[:, i] for i in range(k)}, "y": y})
    u = rp.ModelBank([rp.spec.ewridge("m", targets=["y"], features=[f"x{i}" for i in range(k)],
                                      half_life=half_life, group="g", **kw)]).fit_predict(df).unnest("m")
    pred = u["pred_y"].to_numpy().reshape(groups, rows)
    err = pred - (X @ beta).reshape(groups, rows) - noise.reshape(groups, rows)   # pred - y
    served = ~np.isnan(pred)
    first = served.argmax(axis=1)
    f = int(np.median(first))
    res = []
    for off in (0, 1, 4, 10):
        r = f + off
        col = err[:, r][served[:, r]]
        res.append((r, float(np.sqrt(np.mean(col ** 2))), int(served[:, r].sum())))
    return f, res

for k, h in ((10, float("inf")), (10, 500.0), (3, 500.0)):
    f, res = first_served(k, h)
    print(f"k={k}, half_life={h}: first served row index (0-based) {f}; rms of (pred - y) in noise sds at rows",
          ", ".join(f"{r}: {v:.2f} ({m} streams)" for r, v, m in res))
```

```text
k=10, half_life=inf: first served row index (0-based) 11; rms of (pred - y) in noise sds at rows 11: 25.30 (400 streams), 12: 5.93 (400 streams), 15: 2.19 (400 streams), 21: 1.49 (400 streams)
k=10, half_life=500.0: first served row index (0-based) 12; rms of (pred - y) in noise sds at rows 12: 5.93 (400 streams), 13: 2.88 (400 streams), 16: 1.82 (400 streams), 22: 1.43 (400 streams)
k=3, half_life=500.0: first served row index (0-based) 5; rms of (pred - y) in noise sds at rows 5: 2.99 (400 streams), 6: 1.93 (400 streams), 9: 1.38 (400 streams), 15: 1.18 (400 streams)
```

Reading:

- **`half_life=inf`, 10 features.** The first served row (index 11) has error 25.3 noise standard deviations: an exactly determined fit of 11 unknowns on 11 rows. One row later it is 5.9. This is RUN-01.
- **`half_life=500`, 10 features.** The first served row is one later (index 12), at 5.9, then 2.9, 1.8 and 1.4 by ten rows on. This is EWR-01 at a finite half-life.
- **`half_life=500`, 3 features.** 3.0 at the first served row, then 1.9, 1.4 and 1.2.

Verifier v1's run of EWR-01 used the defaults with no half-life argument and measured 7.5, 3.4, 1.9 and 1.4 at 10 features; the two sets of numbers come from different gates being the binding one and agree in what they show, which is that the default gate opens several rows before the prediction error is near the noise.

<a id="lead-ewr-02"></a>
### EWR-02: the default ridge on small-scale features

The script fits one feature `x = s * z` for a unit normal `z` against `y = 0.5 z + 0.1 e`, so the true slope per unit of `x` is `0.5 / s`, at the default `ridge`, with `standardize=True`, and with `ridge=0`. It reads the share of the true slope that is kept from the last 5,000 predictions, and counts the warnings raised.

```python
"""Lead's own check of the default ridge on small-scale features (built copy)."""
import warnings
import numpy as np, polars as pl
from rheon import polars as rp
rng = np.random.default_rng(1)
n = 20000
z = rng.standard_normal(n); e = rng.standard_normal(n)
print("share of the true slope kept, ewridge at defaults, half_life=1000 rows; warnings raised")
for s in (1.0, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4):
    x = s * z; y = 0.5 * z + 0.1 * e                # true slope per unit x is 0.5/s
    df = pl.DataFrame({"x": x, "y": y})
    row = []
    for name, kw in (("default", {}), ("standardize=True", {"standardize": True}), ("ridge=0", {"ridge": 0.0})):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            u = rp.ModelBank([rp.spec.ewridge("m", targets=["y"], features=["x"], half_life=1000.0,
                                              coef_every=0, **kw)]).fit_predict(df).unnest("m")
        c = u["coef"].to_list()[-1]
        # pred at the last rows against 0.5 z gives the kept share without relying on coef order
        p = u["pred_y"].to_numpy()[-5000:]; zz = z[-5000:]
        kept = float(np.dot(p - p.mean(), zz - zz.mean()) / np.dot(zz - zz.mean(), zz - zz.mean()) / 0.5)
        row.append(f"{name} {kept:.4f} ({len(w)} warning{'s' if len(w)!=1 else ''})")
    print(f"  scale {s:g}: " + "; ".join(row), "| coef cell:", [None if v is None else float(f'{v:.4g}') for v in c])
```

```text
share of the true slope kept, ewridge at defaults, half_life=1000 rows; warnings raised
  scale 1: default 1.0008 (0 warnings); standardize=True 1.0008 (0 warnings); ridge=0 1.0008 (0 warnings) | coef cell: [0.001795, 0.4996]
  scale 0.01: default 0.9907 (0 warnings); standardize=True 1.0008 (0 warnings); ridge=0 1.0008 (0 warnings) | coef cell: [0.001795, 49.96]
  scale 0.003: default 0.8988 (0 warnings); standardize=True 1.0008 (0 warnings); ridge=0 1.0008 (0 warnings) | coef cell: [0.001795, 166.5]
  scale 0.001: default 0.4950 (1 warning); standardize=True 1.0008 (0 warnings); ridge=0 1.0008 (0 warnings) | coef cell: [0.001795, 499.6]
  scale 0.0003: default 0.0808 (1 warning); standardize=True 1.0008 (0 warnings); ridge=0 1.0008 (0 warnings) | coef cell: [0.001795, 1665.0]
  scale 0.0001: default 0.0094 (1 warning); standardize=True 1.0008 (0 warnings); ridge=0 1.0008 (0 warnings) | coef cell: [0.001795, 4996.0]
```

Reading:

- **At the default,** the fit keeps 0.99 of the slope at scale 1e-2, 0.90 at 3e-3, 0.50 at 1e-3, 0.08 at 3e-4 and 0.01 at 1e-4.
- **The warning** fires at 1e-3 and below, which is where half the slope is already gone. The 10% loss at 3e-3 raises nothing.
- **`standardize=True` and `ridge=0`** give 1.0008 at every scale, with no warning.

The number that sets the loss is `ridge / (n_eff * var(x))`, the default ridge against the feature's own weighted sum of squares: an absolute `1e-6` is small beside a feature of scale 1 and large beside one of scale 1e-3. EWR-02 in the review proposes a ridge stated relative to the feature's scale.

<a id="v1"></a>
## Verifier v1: EW-ridge, the linear models, CEN-04 and PERF-01

Everything below was run on the built library (commit `47f0246`, dev-wheel build) through the public Python API. Scripts are in `scratch/verify-v1-ewridge-linear/`. Monte Carlo replications are run as `group`s of one bank (independent state per group), fixed seeds. "Noise" is the target's noise sd, 1 unless said. All assigned findings were reached.

| id | verdict | severity as filed | my view |
|---|---|---|---|
| EWR-01 | confirmed by run | High | High; one case is worse than filed (`half_life=inf`) |
| EWR-02 | confirmed by run; the claim about the warning is wrong | High | High |
| EWR-04 | confirmed by run; small-weight case is warned, not silent | Medium | Medium |
| EWR-03 | confirmed by run; not silent | Medium | Medium (narrow) |
| LIN-02 | confirmed by run; also reachable at the default ridge | High | High |
| LIN-01 | confirmed by run | High | Medium to High (silent, but needs `sd(y) * abs(corr)` under about 1e-11) |
| LIN-03 | confirmed by run | Medium | Medium; the RMSE gain does not hold at n = 600 |
| CEN-04 | confirmed by run | Medium | Medium |
| PERF-01 | confirmed in part (shares are lower on this build) | Medium | Medium |

---

<a id="run-ewr-01"></a>
### EWR-01: the default noise gate in warm-up

**Verdict: confirmed by run.** Scripts `ewr01_gate.py`, `ewr01_edge.py`, `ewr01_sigma.py`, `ewr01_sigma2.py`, `ewr01_steady.py`.

Code read: `ewridge.rs:3956` is `(1.0 + edf / n).sqrt()`, default limit `sqrt(2)` at `spec.rs:3679-3695`, own floor `k_total` at `stream/build.rs:378-383`. References are right.

Default `ewridge`, Gaussian features, replications as groups. Realised = rms of `y - pred` over the noise sd on served rows; the median-based column is robust to the heavy tail. Exact theory with an intercept is `sqrt((n+1)(n-2) / (n(n-k-2)))`.

| k (k_total) | half-life | rows learned | served | realised rms | median-based | theory | finding's figure |
|---|---|---|---|---|---|---|---|
| 10 (11) | inf | 11 | 100% | 26.6 | 4.89 | inf | not in the table |
| 10 | inf or 1e6 | 12 | 100% | 7.49 | 3.00 | inf | 6.98 |
| 10 | any | 13 | 100% | 3.44 | 2.32 | 3.44 | 3.27 |
| 10 | any | 16 | 100% | 1.91 | 1.77 | 1.92 | 1.90 |
| 10 | any | 23 | 100% | 1.417 | 1.39 | 1.411 | 1.41 |
| 3 (4) | inf | 4 | 100% | 31.1 | 2.89 | inf | not in the table |
| 3 | inf | 5 / 6 / 9 | 100% | 3.86 / 2.17 / 1.36 | | - / 2.2 / 1.39 | 3.84 / 2.18 / 1.41 |
| 50 (51) | inf | 51 | 100% | 24.8 | 10.1 | inf | not in the table |
| 50 | inf | 52 / 53 / 103 | 100% | 11.9 / 6.5 / 1.35 | | - / 7.2 / 1.41 | 11.4 / - / 1.41 |

The gate serves every row shown. The first two or three served rows have infinite theoretical variance, so their rms depends on the sample; the median column is the stable reading.

What I tried in order to refute it, and what happened:
- A different gate on the Rust side: none. `withheld_reason` is `above_max_error_inflation` up to the floor row and null from the next row on, in all 4,000 replications.
- The library's own per-row field disagrees with its gate. `error_inflation_y` (`emit_error_inflation`, the per-row leverage form) reads above `sqrt(2)` on 98%, 95%, 82% and 38% of the served rows at 12, 13, 16 and 23 rows learned (k = 10), median 2.92, 2.29, 1.70, 1.36. It tracks the median-based realised error closely.
- Steady state (control): at `n_kish / k_total = 2.3` the gate statistic is 1.198 and the realised error 1.228; at 4.0, 1.118 against 1.129. The finding's statement that the gate is nearly right in steady state holds.

**Fix emulation.** Candidate 2 (`edf / (n - edf - 1)`) at equal weights is the same as setting `max_error_inflation = sqrt(1 + kt / (2 kt + 1))`. With that limit the first served row has 9, 23, 103 rows learned (k = 3, 10, 50) and realised 1.434, 1.410, 1.396 against the target 1.414. So the proposed statistic does what the finding says.

**Corrections and additions to the finding.**
1. NEW, worse than the table: under `half_life = inf` (and `lam = 1`) with any ridge above 0, the first served row has exactly `k_total` rows learned, an interpolating fit. Realised rms 25 to 123, median-based 4.6 to 4.9 noise sds (`ewr01_edge.py`). It is decided by the ridge's cut of `edf`: `ridge = 0` withholds that row, `ridge = 1e-12` serves it. Under any decay the weight is just under `k_total` and the first served row is one later. Where: `ewridge.rs:5177` (`n_eff >= min_weight` with the weight exactly `k_total`) with `ewridge.rs:3956`.
2. The sigma effect is real but does not come through the gate. `sigma_y^2` at row 1000 (k = 10, true 1): mean 1.129, median 1.091 at half-life 1e6; mean 1.86, median 1.128 at `inf` (at row 200: median 1.37 and 1.53). A feed that started at 23 rows would read about 1.05. The finding's "about 8%" is right for the mean. But `sigma` is identical to every printed digit under `max_error_inflation = 1.216`, `min_weight = 23` and `min_weight = 44`, and `sigma` is emitted from row 12 or 13 while `pred` is still null: it is fed from the model's own floor whatever the gates say (`ewridge.rs:5988-6016`). So a new gate statistic alone will not clean `sigma`, `se_coef` or `zscore`; the own floor (or the residual feed) has to move with it.
3. NEW, same root: the first served residual also enters the robust-SE meat. At `half_life = inf`, n = 400, k = 4, `se_coef_hc0` averages 1.15 to 1.21 of the coefficients' true spread; dropping that one residual from a numpy rebuild of the meat gives 1.04 to 1.10 (`lin02_baseline.py`). `docs/DIAGNOSTICS.md:426` claims 0.96 to 1.10 in variance.

<a id="run-ewr-02"></a>
### EWR-02: the default `ridge = 1e-6` is absolute

**Verdict: confirmed by run. The finding's statement that a stream gets no warning is wrong at default settings.** Scripts `ewr02_scale.py`, `ewr02_warn.py`.

The scale test (20,000 rows, 3 features, half-life 2000, target unchanged; predictions from features `s * x` against features `x`, rows 5000 on):

| feature scale `s` | max abs pred difference | rms difference / sd(signal) | share of the signal kept | finding's kept share |
|---|---|---|---|---|
| 1e-1 | 3.9e-4 | 1.0e-4 | 0.9999 | |
| 1e-2 | 3.9e-2 | 1.0e-2 | 0.990 | 0.990 |
| 1e-3 | 1.94 | 0.51 | 0.498 | 0.507 |
| 3e-4 | 3.54 | 0.93 | 0.082 | 0.083 |
| 1e-4 | 3.82 | 1.01 | 0.0099 | 0.0098 |
| 1e-5 | 3.86 | 1.02 | 0.0002 | 0.0001 |
| 1e2, 1e4 | 3.9e-6 | 1.0e-6 | 1.0000 | |

At `1e-4 * x` the default fit predicts essentially the mean: the difference from the unit-scale fit is as large as the signal itself.

- `standardize=True`: max abs difference 2e-14 to 3e-14 at every scale from 1e-5 to 1e4. This is the proposed fix emulated (a relative ridge is the correlation-form solve), and it works.
- `ridge=0.0`: also 2e-14 to 3e-14, so nothing else in the default path depends on feature scale.

**Does the library warn?** Partly. `coef` is written at chunk ends by default (`stream.rs:2464-2465`, `CoefPlan::ChunkEnds`), so the `if plan.want_coef` block at `stream.rs:5478` runs in every default bank and query. A `ReadinessWarning` naming the feature ("0.00973 data and 0.991 ridge") was raised in one chunk, 20 chunks and a `LazyFrame` query. It does not fire in three cases:

| case | slope kept | warning |
|---|---|---|
| feature sd 1.1e-3 to 1e-2 (data share at or above 0.5) | 0.55 to 0.99 | none |
| feature sd 1e-4, stream shorter than 4.3 half-lives (`settled_frac < 0.95`, `stream.rs:832`); tested at 1 and 2.5 half-lives | 0.0099 | none |
| feature sd 1e-4, `half_life = inf` (`settled_frac` is NaN) | 0.0099 | none |

So up to 45% of a slope can be lost with no warning, and 99% under `half_life = inf` or a long half-life. The warning's advice ("lower ridge below the feature's variance") is addressed to a user who set no ridge. The docstring does document the hazard (`_spec.py:1606-1614`).

Severity High stands. Reaches LIN-02 at defaults, see there.

<a id="run-ewr-04"></a>
### EWR-04: the default floor is compared with the raw weight sum

**Verdict: confirmed by run.** Scripts `ewr04_weights.py`, `ewr04_pattern.py`.

Same data (k = 10, half-life 1000), weight column constant `c`:

| weight `c` | first served row (rows learned) | served of 20,000 | note |
|---|---|---|---|
| 1 | 12 | 19,988 | |
| 1e-3 | never | 0 | weight tops out at 1.44 |
| 1e-2 | 2,073 | 17,927 | |
| 0.1 | 115 | 19,885 | |
| 10, 100, 1e4 | 2 | 19,992 | |

Once served, predictions agree with `c = 1` to 7e-14, so only readiness depends on the unit. Hand-scaling `min_weight = 11e-3` at `c = 1e-3` restores the `c = 1` behaviour exactly.

Large weights (2,000 replications, `ewr04_pattern.py`): at weight 100 and `half_life = inf`, 100% of rows are served from 2 rows learned against 11 unknowns, with rms error 2.3 to 5.8 noise sds on rows 2 to 10 and 33 at row 11. A prediction of the mean would have rms 3.3. At half-life 1000 the share served is 22% to 99% on those rows (decay and the ridge decide the knife-edge). This settles the finding's open lead: those rows are served.

Corrections:
- Small weights are not silent. A `ReadinessWarning` fires once the stream is within 5% of steady state: "weight_sum tops out near 1.44, below 11, one for each of the model's 11 coefficients ... Increase half_life above 7630". So the state is known to the code. Its advice treats it as a row-rate problem, and `withheld_reason` reads `above_max_error_inflation` on all 20,000 rows though the floor is the cause.
- With unit weights the same floor withholds for good under fast decay: k_total = 11, half-life 5.72 gives a steady weight of 8.8 and `n_kish` 16.5; 0% of rows are served (`ewr01_steady.py`), where the gate statistic would read 1.29.

<a id="run-ewr-03"></a>
### EWR-03: the jitter ladder on a mixed-scale collinear design

**Verdict: confirmed by run; the rung is taken on about half the solves, and the result is not silent.** Scripts `ewr03_jitter.py`, `ewr03_fix.py`.

Design: `a` (sd `big`), `a2` an exact copy, `s` (sd `small`, true slope `1/small`), noise 0.5, `standardize=False`, half-life 2000. A fit that keeps `s` has residual rms 0.50; one that erases it, 1.118.

| ridge | big / small | served | residual rms on served rows | slope of `s` (true) | `solve_failures` |
|---|---|---|---|---|---|
| 0 | 1 / 1 | 10,373 | 0.499 | null on the last row (1) | 795 |
| 0 | 1e2 / 1e-2 | 10,266 | 0.501 | 99.3 (100) | 795 |
| 0 | 1e3 / 1e-3 | 9,980 | 0.633 | null on the last row (1000) | 795 |
| 0 | 1e4 / 1e-4 | 9,208 | 1.115 | 1.48 (10,000) | 795 |
| 0 | 1e5 / 1e-4 | 9,848 | 1.119 | 0.0148 (10,000) | 795 |
| 1e-12 | 1e4 / 1e-4 | 9,208 | 1.115 | 1.48 | 795 |

The finding's table has 1.53 and 0.014 for the last two; the binary gives 1.48 and 0.0148. The finding's open lead is answered: on an exact duplicate, rounding decides each solve. About half the rows are withheld as `ill_conditioned` and half are served from a jittered solve.

Corrections:
- The finding says `support_coef` is null on a jittered solve, so no warning can name the damaged column. In the run `support_coef` is `[0.5, 0.5, 0.000149]` and a `ReadinessWarning` names `"s"` as "1.49e-4 data and 1 ridge" (the user set `ridge = 0`, so the wording misleads, but the column is named). `solve_failures` is 795.
- With the default ridge the same design at 1e4 / 1e-4 is mostly EWR-02 (slope 97.9), not the jitter.

**Fix emulation.** `standardize=True, ridge=0` makes the first rung `eps` per column, which is the proposed per-column jitter. Result at 1e3/1e-3, 1e4/1e-4, 1e5/1e-4: all 19,995 rows served, residual rms 0.5002, slope 9,927 against 10,000 (sampling error), `solve_failures` 795. The per-column form fixes it and also removes the `ill_conditioned` flicker.

Severity Medium is right: it needs an exact or near duplicate, a ridge of 0 or near it, mixed scales and `standardize=False`.

<a id="run-lin-02"></a>
### LIN-02: robust standard errors on a ridge fit

**Verdict: confirmed by run.** Scripts `lin02_sandwich.py`, `lin02_baseline.py`, `lin02_default.py`.

4 features with pairwise correlation 0.9, heteroskedastic noise, n = 400, `half_life = inf`, 1,500 replications. Truth is the sd of the library's own ridge coefficients across replications. A numpy rebuild of `B^-1 M B^-1` from the library's own out-of-sample residuals matches `se_coef_hc0` to 0.9% to 1.5% (the worst of 20 replications), which confirms the bread carries no ridge (`sandwich.rs:1248-1320`).

| ridge | `se_coef_hc0` / true spread | finding | numpy `(B+P)^-1 M (B+P)^-1`, `P = ridge * W` on slopes |
|---|---|---|---|
| 1e-6 | 1.15 to 1.21 | 0.98 to 1.04 | 1.15 to 1.21 |
| 3e-2 | 1.31 to 1.38 | 1.29 to 1.33 | 1.01 to 1.06 |
| 3e-1 | 3.54 to 3.83 | 3.43 to 3.67 | 1.00 to 1.04 |
| 3 | 12.5 to 13.3 | 11.8 to 12.3 | 1.05 to 1.08 |

The proposed bread fixes it. The 1.15 to 1.21 baseline at ridge 1e-6 is not the ridge: it is the first served residual in the meat (EWR-01, item 3 there).

Addition: it is reachable at default settings through EWR-02 (`lin02_default.py`, default ridge, independent features of sd `s`):

| feature sd | slope kept | `se_coef_hc0` / true spread (median) |
|---|---|---|
| 1, 1e-2 | 1.00, 0.99 | 1.02 to 1.06 |
| 2e-3 | 0.80 | 1.26 to 1.28 |
| 1e-3 | 0.50 | 2.03 to 2.05 |
| 5e-4 | 0.20 | 5.06 to 5.25 |

So the finding's "at the default 1e-6 on unit-scale features nothing moves" is right, but on returns-scale features the default already doubles the robust SE. `docs/DIAGNOSTICS.md:415` validates the sandwich on unpenalised fits only.

<a id="run-lin-01"></a>
### LIN-01: the bounded QP's absolute tolerance floor

**Verdict: confirmed by run.** Scripts `lin01_qp.py`, `lin01_warn.py`. Reference: `scipy.optimize.lsq_linear` on the same rows.

`ewridge(coef_min=0.0)`, target multiplied by `s`; `coef / s` should not depend on `s`.

| case | sd(y) | `coef / s` | error against scipy | slopes stuck at 0 |
|---|---|---|---|---|
| high R^2, n = 4000, k = 6 | 1 to 1e-9, 1e6 | 0.644, 0.390, 0.197, 0, 0, 0.089 | 2e-4 (ridge and last row) | none |
| | 1e-10 | 0.645, 0.390, 0.197, 0, 0, 0 | 0.14 | [5] |
| | 1e-11 | 0, 0.401, 0, 0, 0, 0 | 1.0 | [0, 2, 5] |
| | 1e-12 | all 0 | 1.0 | [0, 1, 2, 5] |
| weak signals, n = 200,000, k = 5 | 1 to 1e-8 | matches scipy to 6e-5 | | none |
| | 1e-9 | third slope 0 | 0.22 | [2] |
| | 1e-10 to 1e-12 | all 0 | 1.0 | all four |
| high R^2, half-life 500 | 1e-10 | correct | | none |
| | 1e-11 | all 0 | 1.0 | all four |

The failure begins one decade lower than the finding's port in the high-R^2 case (1e-10 against 1.7e-9) and at the same place in the weak-signal case. `coef_max = 0` fails the same way. A box `[-0.1 s, 0.1 s]` at sd(y) = 1e-11 leaves all six coefficients on the lower bound: residual rms 1.08 sd(y), worse than predicting the mean (0.79 at unit scale). No warning, `solve_failures` = 0, unbounded fits are exact at every scale.

Severity: the result is silent and wrong, which argues for High. Its reach argues for Medium: it needs `sd(y) * abs(corr)` under about 1e-11, which means targets such as squared one-second returns, or weak signals (correlation 0.01) on a target of sd 1e-9. Ordinary fractional returns (sd 1e-5 and up) are far from it. I could not emulate the fix other than by rescaling the target, which works (the `s = 1` rows).

<a id="run-lin-03"></a>
### LIN-03: HAC with Bartlett at `2h` lags

**Verdict: confirmed by run.** Script `lin03_hac.py`. The numpy rebuild of the Bartlett sandwich from the library's residuals matches `se_coef_hac` to 0.5% to 2.7%.

Mean SE over the slope's true spread, 400 replications each, `half_life = inf`:

| case | library, default (2h) | library, `robust_se_lags=h` | library, 4h | trapezoid on the same 2h lags | truncated at h-1 |
|---|---|---|---|---|---|
| n=4000, h=10, phi=0.98 | 0.889 | 0.815 | 0.923 | 0.963 | 0.967 |
| n=4000, h=30, phi=0.98 | 0.887 | 0.813 | 0.919 | 0.957 | 0.961 |
| n=600, h=10, phi=0.98 | 0.908 | 0.835 | 0.944 | 0.980 | 0.985 |
| n=4000, h=10, phi=0.5 | 1.012 | 0.988 | 1.021 | 1.037 | 1.038 |

The under-read is 9% to 11% with a persistent feature (the finding says 8% to 15%; its h = 30 figure of 0.85 is 0.887 here). No replication gave a non-positive variance for either alternative.

Correction: the finding says the relative RMSE of the SE also falls. That holds at n = 4000 (0.145 to 0.117 and 0.102 at h = 10; 0.169 to 0.159 and 0.138 at h = 30). At n = 600 the trapezoid is worse (0.266 to 0.298) and only the truncated window improves (0.258). At phi = 0.5 both alternatives are slightly worse (0.094 to 0.111 and 0.103), as the finding says. For scale: `se_coef_hc0` and `se_coef` read 0.20 to 0.33 of the true spread in the persistent cases, so the HAC at 2h already removes most of the error; this is a refinement.

<a id="run-cen-04"></a>
### CEN-04: every-row solves under `half_life = inf`

**Verdict: confirmed by run.** Script `cen04_inf.py`. Wall time, min of 3, `threads=1`, dev-wheel build, 4 cores shared (load average about 5 during the run).

| k | rows | `half_life=inf` | `half_life=1e15` | speed-up | rms prediction difference, in units of the fit's own estimation error |
|---|---|---|---|---|---|
| 5 | 400,000 | 1,192 ns/row (839k rows/s) | 505 ns/row (1.98M) | 2.4x | 0.089 |
| 20 | 200,000 | 2,902 ns/row (345k) | 651 ns/row (1.54M) | 4.5x | 0.088 |
| 50 | 100,000 | 9,891 ns/row (101k) | 1,131 ns/row (884k) | 8.7x | 0.086 |

`half_life = 1e9` gives the same times and differences as 1e15. Controls: `half_life=1e15, max_rows_between_solves=1` reproduces the `inf` predictions to 2e-12 at the `inf` cost, so the schedule is the whole difference. `lam=1.0` and an explicit `solve_every=0` are bit-identical to `inf`. The 0.09 is the staleness the finite default already accepts (the finding's 0.08 SE). The largest single difference (0.22 to 0.31) is in warm-up. The docstring does state the every-row default (`_spec.py:1714-1718`), so this is a documented discontinuity, as the finding says.

One more difference between the two: the first served row is one row earlier under `inf` (the interpolating fit of EWR-01, item 1).

<a id="run-perf-01"></a>
### PERF-01: the solve's share of a row at the default cadence

**Verdict: confirmed in part.** The cost of one solve matches the finding; the shares are lower on this build because the rest of a row costs two to three times the finding's derived figure. Scripts `perf01_cpu.py` (CPU time of the process, configurations interleaved, min of 7) and `perf01_cadence.py` (wall time; too noisy to use, load average was 5 to 11 from other reviewers). I checked `scratch/perf/measure.py`: its `solve_share` case does what it claims; I kept its data and spec (irregular clock with mean step 1, `min_weight = k`) and used `max_rows_between_solves=1` for the every-row case. Sparse is `solve_every = half_life`. dev-wheel build, `threads=1`.

| k | half-life | default ns/row (rows/s) | sparse ns/row (rows/s) | every row ns/row | solve share of a default row | finding's share | one solve, us (finding) |
|---|---|---|---|---|---|---|---|
| 5 | 1000 | 431 (2.32M) | 428 (2.34M) | 1,054 | 0.01 | 0.17 | 0.63 (0.56) |
| 5 | 100 | 687 (1.46M) | 508 (1.97M) | 971 | 0.26 | - | 0.46 |
| 20 | 1000 | 636 (1.57M) | 516 (1.94M) | 2,764 | 0.19 | 0.28 | 2.25 (1.84) |
| 20 | 100 | 1,460 (685k) | 590 (1.69M) | 2,539 | 0.60 | 0.80 | 1.95 |
| 50 | 1000 | 1,566 (639k) | 1,141 (876k) | 9,647 | 0.27 | 0.46 | 8.51 (9.75) |
| 50 | 100 | 4,579 (218k) | 1,059 (945k) | 10,126 | 0.77 | 0.90 | 9.07 |

The direction and the mechanism hold: at half-life 100 the solve is 60% of a row at k = 20 and 77% at k = 50, and a sparse schedule is 2.5x and 4.3x faster. The finding's 80% to 90% and its half-life-1000 figures are too high for this machine: the non-solve part of a row is 430 to 1,140 ns here against the 139 to 571 ns the finding derived from the project's M4 Pro log. Treat the shares as machine-dependent; the per-solve costs agree within 25%. The small-share cells (k = 5, half-life 1000) are within timing noise.

---

### New defects met on the way

- NEW (High, with EWR-01): under `half_life = inf` or `lam = 1` and any ridge above 0, the first served prediction is from an exactly determined fit (`k_total` rows on `k_total` unknowns), rms error 25 to 123 noise sds. `ewridge.rs:5177` with `ewridge.rs:3956`; `ewr01_edge.py`.
- NEW (Medium): `sigma` (and so `se_coef`, `zscore`, and the robust-SE meat) is fed from the model's own floor whatever `min_weight` or `max_error_inflation` is set to, and `sigma_y` is emitted while `pred_y` is null. A user who raises either gate to skip the bad early rows does not clean `sigma`. `ewridge.rs:5988-6016`, `ewridge.rs:1505-1527`; `ewr01_sigma2.py`.
- NEW (Low): at small weights `withheld_reason` reads `above_max_error_inflation` on every row though the weight floor is the cause. `ewridge.rs:3907-3909` returns before any ratio is computed; `ewr04_weights.py`.
- NEW (Low): the ridge-share warning tells a user who set no ridge to "lower ridge", and on a jittered `ridge = 0` fit reports "1 ridge". `stream.rs:5555-5562`.

### Notes on method

- Timings were taken on a machine shared with other reviewers (load average 4 to 11). CEN-04 uses wall time, min of 3; its ratios are large enough to stand. PERF-01 uses process CPU time, min of 7.
- The LIN-02 and LIN-03 numpy rebuilds match the library to about 1% rather than to rounding; I did not chase the remainder (most likely which early rows enter the meat). The conclusions rest on the library's own outputs against the Monte Carlo spread, not on the rebuilds.
- LIN-01's `coef_sum`, EWR-01's candidates 1 and 3, and LIN-03's effect on the HAC Wald forms in `specification.rs` were not tested.

<a id="v2"></a>
## Verifier v2: the streaming layer and the bank

Built library: commit 47f0246, dev-wheel build, 4 cores. The machine was
shared throughout (load average 7 to 10 on 4 cores), which matters only for BANK-01's timings.
All scripts and their saved outputs are in `scratch/verify-v2-stream-bank/`.

<a id="v2-guarantees"></a>
### Part 1: the two guarantees

**Result: both hold on everything tested. No failure, no undocumented exception.**

- Chunk invariance: 45 specs at 3,000 rows, six comparisons each, all bit-identical; plus every
  one of the 49 model builders at basic settings (1,500 rows), all bit-identical.
- Causality: 34 specs at 1,200 rows, no output moved before a label's learn row and no row's own
  target reached its own prediction; four must-fail controls all failed as designed.

#### What was wrong with the two prepared scripts

`chunk_inv.py` ran, but 12 of its 32 specs were refused by the library before any row was read and
were printed as `[skip]`, and four more reported `DIFF` on `coef` only because they had no coef
schedule (the documented exception). So as written it tested 16 specs.

| spec in the original | why it did not run | what I did |
|---|---|---|
| three `ewridge window ...` | a hard window needs `half_life` (`inf` is allowed) | `half_life=inf` |
| `ewridge session`, `session_gap embargo` | `session` and `session_gap` must come together | `session` with `session_gap=20`, and with `"reset"` |
| `ewridge inf memory` | `emit_feature_health` needs a finite memory | `feature_health_half_life=50` |
| `lasso` | needs `penalties`, largest first | `[0.1, 0.01]` |
| `kalman` (two) | needs `coef_half_life`; **`label_clock` is refused for `kalman`** | embargo spec kept; `label_clock` one replaced by a weighted spec |
| `holt` | takes no `features` | removed them |
| `ar label_clock` | **`ar` refuses both `label_clock` and `embargo`** (documented refusals) | `ar` plain and `ar` with a window and weights |
| `quantile` | needs `quantile` | `0.3` |
| `marginal` | refuses `emit_sigma`; writes one output field | read through `bank.marginal()` instead (below) |
| `ew_cov` | takes no `targets` | removed them |
| `pa`, `ftrl`, `sgd`, `huber` | no coef schedule, so `coef` rows moved | `coef_every=0` |

Other changes: the comparison no longer hashes values (it compares 64-bit patterns directly and
has a self-test for one ULP, signed zero, NaN payload, null against NaN, and list cells); chunks
are fed as explicit slices to one `ModelBank`, so the test does not depend on the frame
namespace's own slicing; `ewridge skip step back` had no backward step in its data, so I added a
frame with 25 small backward steps and one of 500 units (77 rows skipped, a restart at row 1,500,
checked in `chunk_back_check.py`).

`causality.py` had the same refused specs, and three weaknesses in what it could detect:

1. It never checked that a row's own target leaves its own prediction alone. It removed the
   perturbed row from the list before testing. Now a `pred_*` field moving on the perturbed row
   is a failure.
2. It could not show that it is able to fail. Now four controls judge a spec by a stricter rule
   than the spec has (embargo 7 judged as 14, no delay judged as `label_clock`, ungrouped judged
   as grouped, a formula target judged too early) and all four fail, with `pred`, `sigma` and
   `coef` named at the first early row.
3. For `ftrl` on a 0/1 target, adding 100 to `y` changes the label only when `y` was negative, so
   half its perturbations did nothing. Now the label is flipped.

I also added a second test (B below), zero-weight rows as perturbation targets, a no-delay
`prior_from` spec (the case where a parent's post-row fit could reach the child's same-row
prediction), and two formula-target specs.

Does the test perturb only labels not yet known? Yes. The learn row is computed in the script
from the input columns alone, by `TIME-RULES.md` ("A row's three times", rules 1, 2, 5, 8): with
no delay the next row of the same group; under `embargo=d` the first later row of the same group
with weight above 0 and `t_s - t_j >= d` (a difference, on the raw clock, not capped by
`gap_cap`, as `label_delay.rs:602-625` also says); under `label_clock` the first such row with
`t_s >= lab_j`; a zero-weight row is never learned. The rule is also tight: with `solve_every=0`
the first prediction to move is exactly the learn row in 6 of 6 shifts.

#### Chunk invariance (`chunk_inv2.py` -> `chunk_inv2.out`, 75 to 170 s depending on load)

Frame: 3,000 rows, 3 groups, 10% repeated clock values, 2% gaps of 30 against `gap_cap=5`, 3% NaN
targets, 2% NaN in one feature, 15% zero weights, label times 0 to 40 ahead, a session column.
Each spec: the all-rows run against (1) chunks of 1, (2) chunks of 7, (3) chunks of 1,000, (4) the
lazy path `lf.rheon.fit_predict(chunk_size=7)`, (5) chunks of 1,000 with
`save_bytes`/`ModelBank.load` at each boundary, (6) `threads=2` against `threads=1`. Every leaf
field of the output struct, bit for bit. "Rows predicted" is the count of non-null predictions,
to show the comparison is not of nulls.

| spec (all with `coef_every=0` unless noted) | leaf fields | rows predicted | result |
|---|---|---|---|
| ewridge, every diagnostic on (`sigma`, `zscore`, metrics, conformal, autocorr, drift, error inflation, SEs, robust SEs, clocks, specification, tails, breaks, feature health, residual quantiles) | 42 | 2,932 | pass |
| ewridge half-life grid [10, 50, 250], selected and averaged | 27 | 2,932 | pass |
| ewridge, weights with zeros, all diagnostics | 42 | 2,932 | pass |
| ewridge, group, all diagnostics | 42 | 2,922 | pass |
| ewridge, embargo 7, all diagnostics | 42 | 2,930 | pass |
| ewridge, embargo 7, group, weight | 42 | 2,919 | pass |
| ewridge, embargo 7, `drift_action="reset"` (threshold 3) | 42 | 2,885 | pass |
| ewridge, `label_clock`, all diagnostics | 42 | 2,928 | pass |
| ewridge, `label_clock`, group, weight | 42 | 2,914 | pass |
| ewridge, `label_clock`, `max_held_rows=5`, `drop_oldest` | 42 | 2,928 | pass |
| ewridge, window 60 | 8 | 2,929 | pass |
| ewridge, window 60, embargo 7 | 8 | 2,925 | pass |
| ewridge, window 60, `label_clock` | 8 | 2,926 | pass |
| ewridge, session with `session_gap=20` | 42 | 2,932 | pass |
| ewridge, session with `session_gap="reset"`, embargo 7 | 42 | 2,683 | pass |
| ewridge, `on_step_back="skip"`, group | 8 | 2,922 | pass |
| ewridge, `half_life=inf`, all diagnostics | 42 | 2,933 | pass |
| rls, embargo 7 (`sigma`, `zscore`, conformal) | 11 | 2,930 | pass |
| rls, `label_clock`, weight | 7 | 2,930 | pass |
| lasso, two penalties, embargo 7 | 11 | (per penalty) | pass |
| pa, embargo 7 | 7 | 2,930 | pass |
| ftrl, 0/1 target, embargo 7 | 7 | 2,930 | pass |
| kalman, embargo 7 | 7 | 2,930 | pass |
| kalman, weight | 7 | 2,934 | pass |
| holt, embargo 7 | 7 | 2,993 | pass |
| ar lags [1, 2] | 7 | 2,881 | pass |
| ar, window 60, weight | 7 | 2,863 | pass |
| krls, embargo 7 | 6 | 2,930 | pass |
| krls, window 60, embargo 7 | 6 | 2,930 | pass |
| sgd, embargo 7, weight | 7 | 2,930 | pass |
| huber, `label_clock` | 8 | 2,928 | pass |
| quantile 0.3, embargo 7 | 8 | 2,930 | pass |
| marginal, `label_clock` (one output field; see below) | 1 | - | pass |
| ew_cov | 12 | - | pass |
| extra: formula target (forward `ewm_mean`, window 6), embargo 7 | 8 | 2,928 | pass |
| extra: formula target `closed="both"`, embargo 6 = window, group | 8 | 2,898 | pass |
| extra: `prior_from` a parent spec, child grouped, embargo 7, all diagnostics | 42 | 2,930 | pass |
| extra: `coef_every=13` on the clock, group, SEs | 9 | 2,922 | pass |
| extra: `max_rows_between_coefs=5`, group, embargo 7 | 9 | 2,920 | pass |
| extra: `group_close="session"` | 8 | 2,586 | pass |
| extra, backward steps: `on_step_back="skip"`, `restart_after_step_back=100`, group, embargo 7, all diagnostics | 42 | 2,882 | pass |
| extra, backward steps: restart, `label_clock`, conformal | 11 | 2,895 | pass |
| extra, backward steps: rls, restart, weight | 7 | 2,910 | pass |
| control: ewridge embargo 7, default coef schedule | 9 | 2,930 | only `coef`, `support_coef`, `se_coef` rows differ |
| control: huber `label_clock`, default coef schedule | 8 | 2,928 | only `coef`, `support_coef` rows differ |

45 specs, 270 comparisons, 0 differences outside the two controls. The controls show the
documented exception and nothing more: in chunks of 1 the all-rows run and the chunked run differ
on 2,929 `coef` rows, in chunks of 1,000 on 2, and on no other field. `threads=2` is identical in
the controls too.

Two further checks (`chunk_marginal.py` -> `chunk_marginal.out`):

- The stream reviewer named the sharded `marginal` flush at the end of each run
  (`stream.rs:5666-5670`) as the one place where a chunk boundary changes what a model does.
  `bank.marginal()` after the whole frame is bit-identical for chunks of 1, 7, 1,000 and all
  rows and for 1, 2 and 4 threads, on four specs: default; `shards=2` with weights; `shards=3`
  with `label_clock` and groups; `shards="auto"` with embargo and a two-half-life grid.
- The saved state itself (`save_bytes()` after the whole frame) is byte-identical across chunks
  of 3,000, 1,000, 7 and 1 for all nine specs tried (ewridge plain, embargo with group and weight,
  `label_clock` with `drop_oldest`, window with `label_clock`; rls, kalman, krls, huber, ew_cov).
  The docs do not promise this; it is stronger than what they promise.

Breadth (`chunk_all_models.py`, `chunk_rest_models.py` -> `.out`): all **49** builders in
`rp.spec`, one basic spec each (weights where the model takes them, no delay), 1,500 rows, chunks
of 1, 7 and 500 against all rows: 49 pass, 0 fail. The 35 models beyond the 14 above are covered
at this depth only.

Not covered: Datetime clocks (every clock here is a float), the `rheon` command line, integer
group keys only, the 35 other models under delays.

#### Causality (`causality2.py` -> `causality2.out`)

Frame: 1,200 rows, 3 groups, 15% repeated clock values, 20% zero weights, label times 0 to 40
ahead.

- **Test A**, one label: shift one row's target (by 100 or by 0.37, alternating; flipped for the
  0/1 target), rerun, compare every leaf field. Six rows per spec, plus two zero-weight rows on
  weighted specs. Fails if any field moves between the row and its learn row, or if `pred_*`
  moves on the row itself.
- **Test B**, all future labels: for cut rows 350, 700 and 1,000, replace the target of every row
  whose label is not yet known when the cut row is predicted (all later rows, and earlier rows
  still held) with an unrelated random value. Fails if any `pred_*` moves at or before the cut,
  or any field moves on a row whose own target was untouched.

"Tight / later / never" counts the six shifts by where the first prediction moved: exactly at the
learn row, after it, or nowhere. "Held" is the number of not-yet-known labels at or before the
three cuts that test B replaced.

| spec | leaf fields | tight / later / never | zero-weight rows inert | held | result |
|---|---|---|---|---|---|
| ewridge no delay, all diagnostics | 43 | 6/0/0 | - | 3 | pass |
| ewridge no delay, weight | 43 | 5/1/0 | 2 of 2 | 445 | pass |
| ewridge no delay, grid selected/averaged, group | 27 | 6/0/0 | - | 9 | pass |
| ewridge embargo 7, all diagnostics | 43 | 6/0/0 | - | 22 | pass |
| ewridge embargo 7, weight, group | 43 | 6/0/0 | 2 of 2 | 463 | pass |
| ewridge embargo 7, grid selected/averaged | 27 | 6/0/0 | - | 22 | pass |
| ewridge embargo 7, drift reset | 43 | 5/0/1 | - | 22 | pass |
| ewridge embargo 7, session | 43 | 5/1/0 | - | 22 | pass |
| ewridge embargo 7, window 60 | 11 | 6/0/0 | - | 22 | pass |
| ewridge `label_clock`, all diagnostics | 43 | 6/0/0 | - | 34 | pass |
| ewridge `label_clock`, weight, group | 43 | 6/0/0 | 2 of 2 | 478 | pass |
| ewridge `label_clock`, grid selected/averaged | 27 | 6/0/0 | - | 34 | pass |
| ewridge `label_clock`, window 60 | 8 | 6/0/0 | - | 34 | pass |
| ewridge `prior_from` parent, no delay | 43 | 3/3/0 | - | 3 | pass |
| ewridge `prior_from` parent, embargo 7 | 43 | 3/3/0 | - | 22 | pass |
| ewridge `prior_from` parent, `label_clock`, weight | 8 | 5/1/0 | 2 of 2 | 471 | pass |
| rls embargo 7 | 12 | 6/0/0 | - | 22 | pass |
| rls `label_clock`, weight | 10 | 6/0/0 | 2 of 2 | 471 | pass |
| lasso embargo 7 | 11 | 6/0/0 | - | 22 | pass |
| kalman embargo 7 | 10 | 6/0/0 | - | 22 | pass |
| kalman no delay, weight | 7 | 6/0/0 | 2 of 2 | 445 | pass |
| holt embargo 7 | 7 | 6/0/0 | - | 22 | pass |
| ar no delay | 7 | 6/0/0 | - | 3 | pass |
| ar no delay, window 60, weight | 7 | 6/0/0 | 2 of 2 | 445 | pass |
| krls embargo 7 | 6 | 6/0/0 | - | 22 | pass |
| sgd embargo 7, weight | 7 | 6/0/0 | 2 of 2 | 461 | pass |
| huber `label_clock` | 8 | 6/0/0 | - | 34 | pass |
| quantile embargo 7 | 8 | 4/1/1 | - | 22 | pass |
| ftrl embargo 7, 0/1 target | 10 | 6/0/0 | - | 22 | pass |
| pa embargo 7 | 7 | 6/0/0 | - | 22 | pass |
| extra: formula target, forward window 6, embargo 7 | 11 | 0/6/0 | - | 4 | pass |
| extra: formula target `closed="both"`, embargo 6 = window, group | 8 | 0/6/0 | - | 4 | pass |
| extra: ewridge embargo 7, `solve_every=0`, all diagnostics | 43 | 6/0/0 | - | 22 | pass |
| extra: ewridge `label_clock`, weight, `solve_every=0` | 8 | 6/0/0 | 2 of 2 | 471 | pass |
| control: embargo 7 judged as 14 | 8 | - | - | - | fails, as it must |
| control: no delay judged as `label_clock` | 8 | - | - | - | fails, as it must |
| control: formula target (embargo 7) judged 3 units after the row | 8 | - | - | - | fails, as it must |
| control: ungrouped judged as grouped | 8 | - | - | - | fails, as it must |

Fields that moved on the perturbed row itself, which is the complete list:

- No delay: `resid`, `zscore`, `studentized`, `conformal_p`, `drift`, `influence` (the row's own
  residual), and `coef`, `se_coef_hc0` (documented as written after the row is learned).
- Under `embargo` or `label_clock`: `resid`, `zscore`, `studentized`, `conformal_p`, `influence`
  only. `coef` and `drift` do not move there, which is right: the row is not yet learned, and a
  drift is flagged on the row that releases it.
- Formula targets: nothing.

The "later" and "never" entries were each looked at (`causality_probe.py`,
`causality_probe2.py`) and none is a defect:

- `ewridge` solves on a schedule, so a prediction can keep the last solve's coefficients for a
  few rows after a row is learned, while `sigma` moves at the learn row. With `solve_every=0`
  the count is 6/0/0. Documented (`docs/OUTPUTS.md:171`, GLOSSARY "solve cadence").
- `prior_from`: the child is grouped and was judged by the earlier, ungrouped bound.
- Drift reset: the one "never" is a row learned just before a reset wiped the fit.
- `quantile`: a shift that does not change the sign of the residual does not change its gradient.
- Formula targets: the bound is deliberately conservative.

One point worth passing on: chunk size 1 equal to all rows is itself a proof that no output
depends on any later row's features or target, since at chunk size 1 a row's output is returned
before the next row is given. What the causality test adds is the own-row target and the delay
rules, where the label is already in the bank's hands.

### Part 2: the assigned findings

<a id="run-str-01"></a>
#### STR-01: selection among a half-life grid ranks slots over different memories

- **Verdict: confirmed by run.** Script `str01_grid.py` -> `str01_grid.out` (the reviewer's
  `lab_grid.py` with a mechanism check added).
- Mechanism, on the how-to's own data (seed 9, 40,000 rows, half-lives 25 to 6,400): rebuilding
  each slot's score in numpy as the exponentially weighted mean of its squared residuals at the
  slot's own decay reproduces the library's `sigma_y@h*` to 6 decimal places on every row past
  2,000, and its argmin equals the library's `selected_y` on 100.00% of those rows. So the code
  does what the finding says, and the file and line references are right.
- Numbers, mean squared error from row 100:

  | | library (my run) | finding |
  |---|---|---|
  | best fixed slot `@h100` | 1.0243 | 1.0249 (guide), 1.0244 |
  | `pred_y__selected` | 1.0434 | 1.0439, 1.0424 |
  | share of rows on `@h25` | 41.0% | 41% |
  | slot changes per 1,000 rows | 88.2 | 87.5 |

- The better answer, emulated from the library's own per-slot predictions (selection in numpy on
  one common scoring memory, from earlier rows only). Excess error over the best fixed slot in
  hindsight, units of 1e-4, mean and standard error:

  | rule | stationary, 6 seeds | best half-life switching, 5 seeds |
  |---|---|---|
  | library `pred_y__selected` | 193.7 ± 3.5 | +233.8 ± 30.0 |
  | common memory 100 | 9.9 ± 1.3 | -154.6 ± 5.3 |
  | common memory 400 | 2.4 ± 1.3 | -139.5 ± 3.1 |
  | common memory 1,600 | 1.5 ± 0.8 | -49.3 ± 3.1 |
  | common memory 6,400 | 1.5 ± 0.5 | -12.6 ± 1.3 |

  The finding claimed 188 ± 6 and 2.6 ± 1.2 on the stationary stream; mine agree. On the
  switching stream it claimed +166 ± 15 for the code; I get +234 ± 30 on other seeds, same sign.
- Correction: none to the substance. The choice of the common memory trades the two streams
  (6,400 is best when nothing changes and nearly useless when the best half-life changes), so the
  default the finding suggests (the grid's geometric mean, 400 here) is a reasonable middle and
  not obviously optimal.
- Severity: High is fair for the feature. In absolute terms the loss in this example is 1.9% of
  the error, and the guide already warns that short half-lives "win streaks partly by noise".

<a id="run-str-02"></a>
#### STR-02: `average_eta = 1` ignores how much evidence the scores hold

- **Verdict: confirmed in part.** The default is as poor as stated. The proposed `eta = W/2`
  helps only together with STR-01. Script `str02_eta.py` -> `str02_eta.out`, and the averaged
  rows of `str01_grid.out`.
- Through the public API, with the library's own scores, 6 seeds, same units:

  | rule | excess |
  |---|---|
  | `average_eta=1` (default) | 233.1 ± 34.8 |
  | `average_eta=3` | 146.8 ± 11.5 |
  | `average_eta=10` | 106.2 ± 1.7 |
  | `average_eta=18` (the finding's fallback, half the short slot's weight) | 119.2 ± 1.7 |
  | `average_eta=72` | 160.7 ± 2.1 |
  | `average_eta=289` | 182.4 ± 2.6 |
  | hard selection | 193.7 ± 3.5 |
  | plain mean of the five slots | 343.5 ± 74.8 |

  So the default average is worse than hard selection, as claimed (finding: 224 ± 26 and
  103 ± 4 at 10). But raising `eta` alone past about 10 makes it worse again, because it only
  sharpens toward the noisy own-decay ranking of STR-01.
- With STR-01's common memory (numpy, from the library's predictions), `eta = W/2` gives
  -3.7 ± 1.0 at memory 400 and -4.1 ± 1.8 at 100 (finding: -3.2 ± 1.1 and -2.7 ± 2.1), and
  -144 and -169 on the switching stream. That part is confirmed.
- Corrections: (1) the finding's fallback "without [STR-01], half the smaller of the two slots'
  score weights" is not better than a fixed 10 here. Changing the default without STR-01 would be
  a small gain at best. (2) "Close to an equal-weight mean" overstates it: the default sits
  between the plain mean (343) and selection (194).
- Severity: High only as a pair with STR-01. Alone, Medium.

<a id="run-str-03"></a>
#### STR-03: `pred_<t>__selected` is null whenever the lowest-`sigma` slot is gated

- **Verdict: confirmed by run.** Part 3 of `str01_grid.py`, and `str02_eta.py`.
- Half-lives [25, 400], `min_weight=100`, 5,000 rows: `@h25` never predicts
  (`below_min_weight`), `@h400` predicts on 4,890 rows. On 2,768 of those (57%)
  `pred_y__selected` is null, and they are exactly the rows where `sigma@h25 < sigma@h400`.
  `pred_y__averaged` is null on none of them. `selected_y` is null on the same rows.
- At default gates (no `min_weight`) the same grid loses 1 row, so this bites only under an
  explicit gate that keeps the leading slot shut.
- The code is as described (`assembly.rs:483-498` against `:429-436`). The proposed one-line fix
  (require a finite prediction in the selection loop) would by construction pick `@h400` on those
  rows; I could not emulate it through the API beyond that.
- Severity: Medium is right.

<a id="run-str-04"></a>
#### STR-04: `sigma` folds warm-up errors at face value

- **Verdict: confirmed by run.** Script `str04_sigma.py` -> `str04_sigma_inf.out`,
  `str04_sigma_h.out` (the reviewer's `lab_sigma.py` did not run: it gave no `half_life`).
- 300 independent streams as groups, unit noise, `half_life=inf`, default settings. Ratio of the
  library's `sigma` to the true noise scale:

  | features | row | library median | library 90th pct | finding median / 90th | recursive fold, median / 90th |
  |---|---|---|---|---|---|
  | 3 | 100 | 1.15 | 1.66 | 1.15 / 1.75 | 0.99 / 1.09 |
  | 10 | 100 | 1.41 | 2.64 | 1.40 / 2.97 | 1.00 / 1.11 |
  | 10 | 300 | 1.16 | 1.69 | 1.16 / 1.88 | 1.00 / 1.06 |
  | 10 | 1,000 | 1.06 | 1.26 | 1.06 / 1.33 | 1.00 / 1.03 |
  | 30 | 300 | 1.43 | 2.45 | 1.42 / 2.87 | 1.00 / 1.05 |
  | 30 | 1,000 | 1.16 | 1.56 | 1.15 / 1.75 | 1.00 / 1.03 |

  The recursive fold is the proposed fix, rebuilt from the library's own columns as the running
  mean of `(resid / error_inflation)^2`. It works.
- Effect on `zscore`: its standard deviation over the 50 rows before row 100 / 300 / 1,000 is
  0.71 / 0.83 / 0.91 at 10 features and 0.55 / 0.70 / 0.83 at 30, where 1 is right.
- Finite half-life: 10 features at half-life 200 give a median of 1.27 at row 100, 1.09 at 300,
  1.02 at 1,000; 30 features at half-life 500 give 1.82, 1.29, 1.07. The finding's figures (1.33,
  1.14; 1.77, 1.38, 1.07) are against that row's own error scale, mine against the noise.
- Correction: the medians match to two decimals; the 90th percentiles on the library are 5 to
  15% lower than the re-implementation's, probably the default ridge taming the first rows.
- Severity: Medium is right.

<a id="run-str-05"></a>
#### STR-05: `ljung_box` reads the raw residual and over-rejects

- **Verdict: confirmed by run** (the level) **and by reading** (which residual). Script
  `str05_ljung.py` -> `str05_ljung.out`; `checks.rs:1160-1166`; `docs/DIAGNOSTICS.md:113`.
- Model exactly right, 24 half-lives, 10 lags, rejection rate at the 5% point of chi-squared(10)
  on each stream's last row:

  | half-life | features | feature AR(1) | streams | mean Q | library rejects | finding |
  |---|---|---|---|---|---|---|
  | 20 | 10 | 0 | 600 | 9.46 | 4.7% ± 0.9 | 5.1% |
  | 20 | 10 | 0.95 | 600 | 10.82 | 9.3% ± 1.2 | 8.6% |
  | 50 | 20 | 0 | 400 | 9.62 | 3.3% ± 0.9 | 5.0% |
  | 50 | 20 | 0.95 | 400 | 11.60 | 11.5% ± 1.6 | 11.9% |
  | 200 | 20 | 0.95 | 150 | 11.48 | 8.0% ± 2.2 | 9.7% |

- The specification tests are fed `row.resid`, and the tails two blocks above are fed the
  recursive residual, while the guide's sentence lists Ljung-Box, Breusch-Pagan and RESET among
  the tests that "consume `v_t`". The mismatch is real.
- Severity: Low is right.

<a id="run-bank-01"></a>
#### BANK-01: the `"auto"` Gram thread rule counts every task as equal

- **Verdict: confirmed by run for the mechanism; the size of the loss could not be tested here.**
  Scripts `bank01_gram.py` -> `bank01_p4_block.out`, `bank01_p4_block_m1.out`, `bank01_p4.out`;
  `bank01_par.py`.
- What can be seen here. One wide `ewridge` (2,000 features, `gram_block_rows=256`, 2,048 rows,
  solves switched off), pool of 4 threads, share of the call's CPU time on its four busiest
  threads (from `/proc/self/task`, median of 3 interleaved rounds):

  | bank | tasks | rule gives | CPU shares by thread |
  |---|---|---|---|
  | wide alone, `auto` | 1 | 4 | 0.36, 0.22, 0.21, 0.19 |
  | wide alone, `gram_threads=1` | 1 | 1 | 0.58, 0.15, 0.14, 0.12 |
  | wide + 1 narrow spec, `auto` | 2 | 4 | 0.41, 0.20, 0.18, 0.18 |
  | wide + 2 narrow specs, `auto` | 3 | 1 | 0.55, 0.16, 0.14, 0.13 |
  | wide + 2 narrow, wide `gram_threads=4` | 3 | (given) | 0.37, 0.22, 0.22, 0.18 |
  | wide + 2 narrow, wide `gram_threads=1` | 3 | (given) | 0.54, 0.15, 0.14, 0.14 |

  Adding a second two-feature spec (the two together take 0.008 s of a 0.7 s call) moves the wide
  Gram from the split profile to the one-thread profile. One narrow spec does not, exactly as
  `2T > P` says for 4 threads. An explicit `gram_threads=4` restores the split, so that is the
  workaround today. The wide spec's predictions are bit-identical in every configuration.
- What cannot be seen here. The time lost. With a load average of 7 to 10 on 4 cores the process
  gets about one core in total (CPU over wall time was 0.97 to 1.27 in every configuration), so
  even the wide spec alone gains nothing from four Gram threads on this machine: wall time of
  `gram_threads=1` over `auto` is 0.95 and 1.02 in the two runs. The finding's "about 3x" rests on the project's
  14-core measurements and needs a quiet machine with several free cores to confirm.
- Correction: none to the rule as described. Severity Medium stands as unverified in size.

<a id="run-bank-04"></a>
#### BANK-04: a default written out explicitly is refused as a different spec at load

- **Verdict: confirmed by run** for the refusal. The second half (some defaults pinned by the
  state, others re-read from the code) needs two builds and was not tested. Scripts
  `bank04_defaults.py`, `bank04b.py` -> `bank04.out`.
- A bank saved under a plain `ewridge` spec after 300 rows, reloaded with one default spelled
  out. Each spelled-out value was first shown to give bit-identical outputs to the plain spec on
  a fresh bank, so it is the default.

  | spelled out | load |
  |---|---|
  | `ridge=1e-6` | refused: "differs at model.ridge: null in the file, 1e-6 in the bank" |
  | `min_settled_frac=0.0` | refused |
  | `drift_delta=0.5` (with `emit_drift`) | refused |
  | `resid_autocorr_lag=1` (with `emit_autocorr`) | refused |
  | `average_eta=1.0` (grid, `emit_averaged`) | refused |
  | `held_overflow="refuse"`, `drift_action="flag"`, `on_step_back="error"` | accepted |
  | `gram_threads="auto"`, `ridge_scale="mean"`, `fit_intercept=True` | accepted |

- The message is clear and names the field, so the user is told what happened; the cost is that
  pinning a default before an upgrade cannot be done on an existing state.
- Severity: Low is right.

<a id="run-bank-03"></a>
#### BANK-03: default chunk of 100,000 rows at any width

- **Verdict: confirmed by run, with the gain from the fix about half of what the arithmetic
  suggests.** Scripts `bank03_make.py`, `bank03_run.py` -> `bank03_500.out`, `bank03_1000.out`.
- Lazy path, `scan_parquet` -> `lf.rheon.fit_predict([marginal over every feature])` ->
  `sink_parquet`, 300,000 rows of float64 in 20,000-row files, one fresh process per
  measurement, peak resident memory (59 MiB after imports):

  | columns | chunk | peak with the bank | Polars alone, same batches |
  |---|---|---|---|
  | 500 | default 100,000 | 1,413 MiB | 992 MiB |
  | 500 | 20,000 | 936 MiB | - |
  | 500 | 10,000 | 654 MiB | 593 MiB |
  | 1,000 | default 100,000 | 2,931 MiB | 1,934 MiB |
  | 1,000 | 10,000 | 1,564 MiB | 929 MiB |

- The finding's arithmetic (three frames: 1.1 GiB at 500 columns, 2.2 GiB at 1,000) is slightly
  low: measured 1.3 and 2.8 GiB above the baseline, about 3.5 chunks. Memory grows in proportion
  to the width at the default, as claimed.
- Correction: a width-aware default would not bring 1,000 columns to 0.2 GiB. Polars' own
  read-ahead is a floor of 0.9 GiB here with no bank at all, so 10,000-row chunks cut the peak by
  2.2x at 500 columns and 1.9x at 1,000, not 10x. Reaching the finding's figure also needs the
  read-ahead capped, which `docs/how-to/bound-memory.md` covers.
- Wall time was not worse at 10,000 rows (2.2 s against 3.4 s at 500 columns; 3.7 s against 5.3 s
  at 1,000), but these are single runs on a loaded machine: no claim on speed.
- Severity: Medium is fair.

### New defects met on the way

None. Three things that are not defects but will save the next reader time:

- `ar` refuses both `embargo` and `label_clock`, and `kalman` refuses `label_clock`. Both are
  refused with a reason when the spec is built.
- `marginal` writes only `weight_sum` to the output frame; its content is read with
  `bank.marginal()`.
- The stream reviewer's `lab_sigma.py` and both prepared scripts fail on builder arguments, not
  on logic. `lab_grid.py` and `lab_ljung.py` ran as written.

### Not reached

- BANK-04's second half (which defaults a state pins).
- BANK-01's time loss (machine too loaded to show any thread speed-up).
- Causality for the 35 models outside the 14 in the table.

<a id="v3"></a>
## Verifier v3: state-space models, regimes and time

Every run below is the built library (commit `47f0246`, dev-wheel
build, 4 cores shared), through the public Python API. Scripts and their saved outputs are in
`scratch/verify-v3-statespace-regimes-time/` (`<name>.py`, `<name>.out`).
Code citations are to the repository at that commit.

| id | verdict | severity as filed | my view of severity |
|---|---|---|---|
| TS-01 | confirmed by run; one statement in it is wrong (`gap_cap` is required, not "uncapped") | High | High stands, bounded by `gap_cap` |
| TS-02 | confirmed by run for `ar`; `vector_ar` by reading only | Medium | Medium at most (`bic` already does better) |
| REG-01 | confirmed by run, digit for digit | High | High |
| REG-02 | confirmed by run; one number in it is too optimistic | High | High for the power; the fix needs a threshold that depends on the half-life |
| REG-03 | confirmed by run | Medium | Medium |
| REG-05 | confirmed by run | Medium | Medium |
| TIME-01 | confirmed by run for the numerics and the state size; the "High" case is narrower than filed | Medium (High in one regime) | Medium; Low on ordinary data |
| TIME-02 / REG-04 | confirmed in part: the under-inflation is real and reachable; its size in use is 1.0 to 1.3 times, not 2 to 40 | Medium | Low to Medium |
| TIME-03 | confirmed by run | Low | Low |

Not reached by run: `vector_ar`'s criterion (TS-02), `kalman`'s horizon variance and reverting
slots (TS-01), the windowed regressions (TIME-01 was run on `ew_cov` only),
`drift_action="reset"` (REG-03 counted flags only).

---

<a id="run-ts-01"></a>
### TS-01: `kalman` charges drift as `q·D²`

**Verdict: confirmed by run.** The code is as cited (`kalman.rs:890-898` `d*d`; `:3790-3845`
the charge once per observation over `elapsed`).

**What I ran.** `ts01_gap_info.py`: a scalar slope, no intercept, `standardize=False`, a dense
stream at spacing 1, then one gap `D`. The filter's own prior variance is read from its gain
(`Δcoef = K·e`, so `P⁻ = Kz / (z²(1 − Kz))`); the same read on `rp.spec.rls(half_life=h)` gives
the exponentially weighted fit's. `ts01_pred.py`: the finding's session stream (390 rows, a gap
`G`, `h = 200`), excess squared error over the 20 rows after each gap, three seeds of 120
sessions, `kalman(coef_half_life=h)` against `rls(half_life=h)` on the same rows.

Information kept across one gap (`gap_cap` above the gap):

| `h` | gap | half-life means | `rls` keeps | `kalman` keeps | finding | first-row gain, `rls` / `kalman` |
|---|---|---|---|---|---|---|
| 50 | 5 | 0.933 | 0.9330 | 0.744 | 0.741 | 0.014 / 0.018 |
| 50 | 25 | 0.707 | 0.7071 | 0.104 | 0.103 | 0.019 / 0.118 |
| 50 | 50 | 0.500 | 0.5000 | 0.028 | 0.028 | 0.026 / 0.331 |
| 390 | 39 | 0.933 | 0.9330 | 0.270 | 0.270 | 0.002 / 0.007 |
| 390 | 195 | 0.707 | 0.7071 | 0.015 | 0.015 | 0.003 / 0.109 |

The filter keeps `1/(1 + (ln2/h)·D²)` to three digits in every cell, and the 0.331 against 0.027
gain the finding quotes is exact.

Excess squared error after each gap, `h = 200`:

| truth | gap `G` | `gap_cap` | `kalman` | `rls` | ratio | finding (`kalman` / discount) |
|---|---|---|---|---|---|---|
| constant | 200 | above `G` | 0.0749 | 0.0026 | 29 | 0.0705 / 0.0026 |
| constant | 1050 | above `G` | 0.2886 | 0.0375 | 7.7 | 0.288 / 0.035 |
| constant | 1050 | 200 | 0.0749 | 0.0026 | 29 | |
| constant | 1050 | 50 | 0.0072 | 0.0019 | 3.7 | |
| constant | 1050 | 17 | 0.0022 | 0.0018 | 1.2 | |
| constant | 1050 | 5 | 0.0018 | 0.0018 | 1.0 | |
| walk | 200 | above `G` | 0.0785 | 0.0060 | 13 | 0.0706 / 0.0058 |
| walk | 1050 | above `G` | 0.2885 | 0.0418 | 6.9 | 0.270 / 0.039 |
| walk | 1050 | 50 | 0.0160 | 0.0167 | 1.0 | |

At regular spacing (`G = 1`) the two models agree to the fourth digit, as task 150 says.

**Corrections to the finding.**

1. "The default is uncapped" is wrong. `gap_cap` is required whenever `clock` is given
   (`crates/rheon-polars/src/spec.rs:2617-2625`; the builder refuses with "gap_cap is required
   when clock is given"), and without a clock every step is 1. So with a clock the step `D` is
   at most `gap_cap`, and the information kept across any gap is at least
   `1/(1 + (ln2/h)·gap_cap²)` (confirmed: `h = 50`, gap 1000, cap 20 keeps 0.154; cap 50 keeps
   0.028).
2. The cap bounds the damage but does not remove it at the caps people set. It is harmless only
   below about a third of `sqrt(h/ln2)` (`h = 200`: cap 5 gives 1.0 times `rls`'s error, cap 17
   gives 1.2 times, cap 50 gives 3.7 times, cap 200 gives 29 times). The project's general
   examples pair a half-life with a cap of 0.4 to 3 half-lives (`docs/CHEATSHEET.md:18` 50 at
   half-life 100, `:105` 20 at 50, `:69` "30m" at "10m").
3. One path has no cap at all, with or without a clock: a run of rows whose target is null.
   `elapsed` sums the steps and the sum is charged squared on the next observation. No clock,
   `h = 50`, target null for 25 rows: `kalman` keeps 0.097, `rls` keeps 0.697; 50 rows: 0.027
   against 0.493 (`ts01_pred.py`, part C). This is the reachable case at any setting.

**Does the proposed answer fix it?** `rls` at the same half-life is the discount form
(`P⁻ = P·2^(D/h)`), so the `rls` columns above are the emulation: 4 to 30 times lower error
after a gap, equal at regular spacing. I did not test the two additions the finding proposes
with it (the cap of the aged variance at the prior, and `q·D` for a user-given `q`).

---

<a id="run-ts-02"></a>
### TS-02: `ar` chooses the order by AIC at a small effective sample

**Verdict: confirmed by run** for `ar`. `vector_ar/fit.rs:339-392` is as cited (`ld + 2f/n`);
not run.

**What I ran.** `ts02_aic.py`: AR(1), `φ = 0.5`, 200,000 rows a cell through
`rp.spec.ar(select=...)`, excess one-step squared error against the true conditional mean. Then
a numpy emulation of `ar.rs:507-643` on 40,000 rows, which reproduces the library's chosen
order on every row and its predictions to 1.6e-14, with AICc's penalty swapped in.

| half-life (Kish n) | max order | `aic` | `bic` | `hqic` | all lags | true order | emulated AICc (and `aic` on the same 40,000 rows) | finding `aic` / AICc |
|---|---|---|---|---|---|---|---|---|
| 10 (28.9) | 10 | 0.176 | 0.138 | 0.150 | 0.507 | 0.073 | 0.127 (0.172) | 0.1745 / 0.1338 |
| 20 (57.7) | 10 | 0.078 | 0.050 | 0.057 | 0.223 | 0.036 | 0.059 (0.074) | 0.0753 / 0.0597 |
| 20 (57.7) | 20 | 0.083 | 0.050 | 0.057 | 0.476 | 0.036 | 0.059 (0.080) | 0.0845 / 0.0639 |
| 50 (144) | 10 | 0.029 | 0.016 | 0.019 | 0.081 | 0.014 | 0.024 (0.027) | 0.0313 / 0.0270 |
| 200 (577) | 10 | 0.0072 | 0.0037 | 0.0044 | 0.019 | 0.0035 | not run | 0.0081 / 0.0078 |

Orders above the truth: `aic` 24% to 28% of rows at every half-life; AICc 11% (h = 10), 18%
(h = 20), 22% (h = 50).

**Corrections.** None to the numbers. One addition: on this truth the `bic` the library already
offers beats AICc at every half-life (0.050 against 0.059 at h = 20), so "make AICc what the
docs recommend under a half-life" is not clearly right. AICc is the right repair of `aic`
itself, worth 9% to 26% of its excess error at Kish n under 150.

---

<a id="run-reg-01"></a>
### REG-01: `bocpd` stops dating changes once the level has moved

**Verdict: confirmed by run.** The library reproduces the reviewer's re-implementation to the
printed digit.

**What I ran.** `reg01_stairs.py`: the finding's staircase (9 quiet rows, `+5σ` every 200 rows,
12 steps, 40 streams, seed 11) through `rp.spec.bocpd("b", features=["x"])` at defaults.

| step | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| dated within 50 rows, defaults | 1.00 | 1.00 | 1.00 | 1.00 | 0.95 | 0.47 | 0.05 | 0.15 | 0.00 | 0.00 | 0.00 | 0.00 |
| finding | 1.00 | 1.00 | 1.00 | 1.00 | 0.95 | 0.47 | 0.05 | 0.15 | 0.00 | 0.00 | 0.00 | 0.00 |
| `p_change > 0.5` in 50 rows, defaults | 0.38 | 0.17 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

With `mean_precision_prior=0.01`, and with `1e-4`, every step is dated in every stream (1.00
twelve times). Steps of `3σ` fail the same way at defaults (0.53 dated at step 6, 0.00 at step
12). Spurious restarts per 1,000 quiet rows: 0.04 at the default, 0.06 at 0.01, 0.07 at 1e-4. A
single `+4σ` shift at level `L`: defaults 1.00, 1.00, 0.88, 0.03, 0.00, 0.00, 0.00 at `L` = 0,
10, 20, 30, 50, 100, 1000; `0.01` gives 1.00 through `L = 100` and 0.00 at 1000; `1e-4` gives
0.93 at 1000.

**Corrections.** None. The finding's option (b) is a public setting today and does what it says,
including its remaining wall at `L = 1000`. Option (c) cannot be emulated through the API. Note
for the owner: at defaults `p_change` crosses 0.5 on 38% of streams at the first step and never
from the third, so a user who thresholds `p_change` loses the staircase two steps before
`run_mode` does.

---

<a id="run-reg-02"></a>
### REG-02: Page-Hinkley's default threshold has almost no power

**Verdict: confirmed by run.**

**What I ran.** `drift_harness.py` feeds a residual series to the library's detectors (an
`ewridge` on one pure-noise feature with no intercept, so `resid` is the series).
`reg02_ph.py`: 100 runs a cell, a flag in the `8h` rows after the step.

| half-life | step | caught at default 20 | finding | caught at 8 | caught at 5 |
|---|---|---|---|---|---|
| 50 | sd ×3 | 0.00 | 0.00 | 0.84 | 0.99 |
| 50 | sd ×5 | 0.37 | 0.375 | 1.00 | 1.00 |
| 50 | mean +4σ | 0.46 | 0.517 | 1.00 | 1.00 |
| 100 | sd ×2 | 0.00 | 0.00 | 0.35 | 0.81 |
| 100 | sd ×3 | 0.34 | 0.34 | 0.98 | 1.00 |
| 100 | mean +2σ | 0.00 | 0.018 | 0.94 | 1.00 |
| 200 | sd ×2 | 0.01 | 0.022 | 0.77 | 0.98 |
| 200 | sd ×3 | 0.98 | 0.978 | 1.00 | 1.00 |
| 200 | mean +1σ | 0.00 | 0.00 | 0.00 | 0.21 |
| 200 | mean +2σ | 0.74 | 0.775 | 1.00 | 1.00 |
| 500 | sd ×2 | 0.43 | 0.537 | 0.99 | 1.00 |
| 500 | mean +1σ | 0.00 | 0.00 | 0.05 | 0.44 |

No flag before the break at the default in any cell.

**Corrections.**

1. "Siegmund's approximation puts the threshold for one false alarm per 100,000 rows near 3.6 to
   4" does not hold in the library, where the scale and the mean are estimated. Measured on
   1,000,000 Gaussian rows at half-life 200 (`reg03_far.py`): threshold 4 gives 7.6 flags per
   100,000, threshold 5 gives 1.2, threshold 8 gives 0. At half-life 50, threshold 8 flagged in
   3 of 300 healthy 2,000-row stretches. A threshold set from a false-alarm target has to depend
   on the half-life.
2. Lowering the threshold alone is not an option: uncapped at 8 on Student-t(3) residuals the
   library gives 76.6 flags per 100,000 rows (default: 5.7; the finding says 6.48, the docs 5.6).

**Does the proposed answer fix it?** Emulated in `reg02_cap.py` by clipping the residual at 4
times its own EW root mean square before feeding it, threshold 8. Caught: sd ×2 at half-lives
50, 100, 200: 0.06, 0.31, 0.75 (finding 0.07, 0.30, 0.74); sd ×3: 0.82, 0.98, 1.00 (finding
0.61, 0.97, 1.00). False flags per 100,000 at half-life 200: Gaussian 0.00, Student-t(3) 3.8
(finding 1.06; my emulation overstates, because the library's scale is then the clipped
series'). So cap 4 with threshold 8 beats the default on both axes at half-life 200. At
half-life 50 it flagged in 3 of 200 healthy 2,000-row stretches.

---

<a id="run-reg-03"></a>
### REG-03: the drift detectors' defaults sit at very different false-alarm rates

**Verdict: confirmed by run.**

**What I ran.** `reg03_far.py`: 40 healthy streams of 25,000 i.i.d. Gaussian residuals
(1,000,000 rows a cell), half-life 200, every `drift_kind` at its default.

| detector | flags per 100,000 rows | rows per flag | finding |
|---|---|---|---|
| `page_hinkley` (0.5, 20) | 0.00 | none in 1e6 | about e^57 |
| `cusum` (k 0.5, h 5) | 215.8 | 463 | 469 |
| `kswin` (alpha 0.005, 100, 30) | 124.9 | 801 | mean 733, median 608 |
| `adwin` | 0.00 | none in 1e6 | not given |
| `ddm`, `error_above_sigma` 1 / 2 | 2.9 / 6.2 | 34,000 / 16,000 | not given |
| `eddm`, `error_above_sigma` 1 / 2 | 27.0 / 22.6 | 3,700 / 4,400 | not given |
| `cusum`, h 8.05 | 10.7 | 9,346 | target 10,000 |
| `cusum`, h 10.3 | 2.0 | 50,000 | target 100,000 |
| `kswin`, alpha 1e-4 | 7.0 | 14,286 | 13,732 |

`ddm` and `eddm` have no default for what counts as an error, so they have no default operating
point; most of `ddm`'s flags (25 of 29, 48 of 62) fall in the first five half-lives.

**Corrections.** `cusum` at h 10.3 gives one flag per 50,000 rows here, not 100,000 (20 flags,
so plus or minus a quarter); the estimated scale costs about a factor of two at that depth. The
equalising thresholds are otherwise right.

---

<a id="run-reg-05"></a>
### REG-05: `gmm`'s absolute `reg_covar` stops small-scale features from starting

**Verdict: confirmed by run.** `gmm.rs:1365-1397` tests the covariance before `reg_covar` less
`reg_covar·I`, as cited.

**What I ran.** `reg05_gmm.py`: two clusters 4 sd apart, 2 features, 6,000 rows, the same data
times a scale, defaults otherwise.

| cluster sd | `full` | `diag` | `spherical` | `tied` |
|---|---|---|---|---|
| 1, 1e-2, 2e-3, 1e4 | starts at row 64, accuracy 0.997 | row 16 or 32 | row 32 | row 64 or 128 |
| 1e-3 | never (`not_identified` on 5,999 rows) | row 128 | row 32 | row 2,048 |
| 5e-4 | never | row 2,048 | row 2,048 | never |
| 1e-4 | never | never | never | never |
| 1e-4 with `reg_covar=1e-14` | row 64, 0.997 | row 16 | row 32 | row 128 |

**Corrections.** The edge is not sharp at 1e-3: between about 1e-3 and 5e-4 some covariance
types start, 8 to 130 times later than at unit scale, because the floor then blurs the
responsibilities enough to inflate each component's own covariance past it. Below that no type
starts. The docstring states the behaviour, as the finding says.

**Does the proposed answer fix it?** Yes as far as it can be emulated: `reg_covar` scaled by
the features' variance (1e-14 at sd 1e-4, 1e2 at sd 1e4) gives the unit-scale run's first
scored row and accuracy in all four types.

---

<a id="run-time-01"></a>
### TIME-01: hard windows evict by subtraction

**Verdict: confirmed by run** for the growth of the error with stream length and for the state
size. The severity "High for `half_life=inf` with a short window on a long stream" is not
supported for ordinary data.

**What I ran.** `time01_window.py big`, `time01_extra.py`:
`rp.spec.ew_cov(features=["x"], stats=["var"], half_life=inf, window_size=100, bias=True)`
against the variance of the same rows in extended precision. (`time01_edge.py` settles which
rows: the read on row `t` covers rows `t−99 … t−1`, matched to 2e-15.)

A stationary sd-1 stream, window 100, 200 reads at each length:

| stream rows | median relative error | max | random-walk column, median |
|---|---|---|---|
| 1e4 | 8.7e-14 | 2.1e-13 | 5.7e-11 |
| 1e5 | 8.0e-13 | 1.5e-12 | 1.7e-9 |
| 1e6 | 4.9e-12 | 1.1e-11 | 1.8e-8 |
| 4e6 | 3.1e-11 | 9.1e-11 | 7.4e-7 |

The finding's quiet window after an sd-1 history:

| stream rows | window | window sd | library relative error | finding |
|---|---|---|---|---|
| 1e5 | 100 | 1 | 9.3e-13 | 4.2e-13 |
| 1e6 | 100 | 1 | 3.0e-13 | 4.9e-12 |
| 4e6 | 100 | 1 | 3.5e-11 | 9.6e-12 |
| 1e6 | 100 | 1e-3 | 1.9e-7 | 1.6e-8 |
| 1e6 | 100 | 1e-4 | 1.9e-3 | 1.2e-3 |
| 4e6 | 100 | 1e-4 | 2.3e-3 | 1.2e-4 |
| 4e6 | 20 | 3e-4 | 3.9e-5 | 3.2e-4 |
| 4e6 | 100 | 1e-5 | output is 0.0 (truth 8.2e-11) | read as no spread |

State size (`ModelBank.total_bytes()`), `half_life=inf`: 44 bytes a window row at 1 feature, 274
at 5, 3,442 at 20, against 24, 56 and 176 bytes for the row itself. The reported figure is
`8(k² + k + 3)` a row, the budget's count; I could not read the true heap from Python.

**Corrections.** The error grows with the stream as the finding says (linearly on a stationary
column, as `(N/W)²` on a random walk, both measured), and the last row confirms the silent zero.
But at 4,000,000 rows a stationary column is wrong in the eleventh digit and a random walk in
the seventh. The result is visibly wrong only when the window's variance is some 1e8 times
smaller than the history's (sd ratio 1e-4: 0.2%; 1e-5: zero). Individual cells differ from the
re-implementation by up to a factor of 20 either way; the scaling is the same.

---

<a id="run-time-02"></a>
<a id="run-reg-04"></a>
### TIME-02 / REG-04: `sup_inflation` under-inflates small tail levels

**Verdict: confirmed in part.** The quadrature defect is real, it is reachable, and the library's
value is the under-resolved one. Its effect at the degrees of freedom that occur in use is 1.0 to
1.3 times the pair level at 1e-4, not the 2 to 40 times in the two findings' tables, and a
Monte Carlo through the library shows it is a small part of the false alarms where there is an
excess.

**The public path.** `rp.spec.corrchange(kind="sequential")`. `alpha_adjust="bonferroni"` is the
default, so any spec with more than two features tests each pair below 0.05: 20 features give
2.6e-4. One pair with a small `alpha` reaches it too.

**Reading the library's inflation** (`time02_read_infl.py`). On a monitored row
`stat = raw / w / infl(ν̂, alpha)` (`corrchange.rs:2087-2122`) and only `infl` depends on
`alpha`, so the ratio of `stat` at two levels on the same rows is the ratio of the library's
inflations. `ν̂` is recovered from the ratio at 0.01 against 0.2, where the code's rule and the
exact law agree.

| history, `ν̂` | pair level | library `infl` ratio to 0.2 | code's rule (my copy) | exact law | realised level over nominal |
|---|---|---|---|---|---|
| 40 rows, 9.55 | 1e-3 | 1.3300 | 1.3358 | 1.3374 | 1.03 |
| | 1e-4 | 1.5013 | 1.5103 | 1.5482 | 1.27 |
| | 1e-5 | 1.6530 | 1.6643 | 1.8093 | 2.14 |
| | 1e-6 | 1.7721 | 1.7850 | 2.1321 | 5.11 |
| 100 rows, 15.35 | 1e-3 | 1.1832 | 1.1823 | 1.1857 | 1.02 |
| | 1e-4 | 1.2754 | 1.2740 | 1.2890 | 1.12 |
| | 1e-5 | 1.3636 | 1.3618 | 1.4074 | 1.44 |
| | 1e-6 | 1.4401 | 1.4380 | 1.5426 | 2.36 |

The exact law was computed two ways that agree to ten digits (a converged trapezoid in `ln s²`
and the Student-t series the TIME-02 reviewer gives). This script ran past the two-minute limit
and I stopped it after two of its six cases; the saved output holds those two.

**What `ν̂` is in use.** Read on every stream that came near the boundary in the Monte Carlo
below: median 14.4 (10% to 90%: 10.6 to 18.1) at a 40-row Gaussian history, 12.6 (8.7 to 16.6)
at 40 rows of Student-t(4), 9.3 (6.8 to 12.2) at a 12-row history. The lowest among the flagged
streams was 6.3, and none sat at the table's floor of 1.5. (This read cannot tell values under
about 3 apart.) The findings' large factors (3 to 76 times) are at `ν` of 1.5 to 5.

**Realised false-alarm rate, by Monte Carlo** (`time02_pair_mc.py`, with `supmix.py`). One pair
at the pair level of 20 features (2.63e-4), nothing changed. Each stream near the boundary is
re-read at `alpha = 1e-9` to get the unflagged path, which is then judged again with the exact
inflation in place of the library's.

| columns | history | streams | flagged by the library | with the exact inflation |
|---|---|---|---|---|
| Gaussian | 40 | 60,000 | 18 = 1.14 × nominal | 18 = 1.14 × |
| Student-t(4) | 40 | 40,000 | 53 = 5.04 × | 48 = 4.56 × |
| Gaussian | 12 | 60,000 | 74 = 4.69 × | 71 = 4.50 × |

The family-wise rate at the defaults (`time02_fwer.py`, share of streams with any flag, nominal
at most 0.05): 2 features, 100 rows: 0.040; 20 features: 0.041 (100 rows), 0.052 (40 rows); 40
features, 40 rows: 0.058; 20 features of Student-t(4): 0.127 (100 rows), 0.202 (40 rows).

**Corrections to both findings.** The inflation numbers are right. The statement that the
family-wise level "is exceeded by up to 2 to 5 times" because of the quadrature is not what the
library shows: the exact inflation removes 0 of 18, 5 of 53 and 3 of 74 false alarms. The closed
form through `student_t_sf` (TIME-02's answer) is still the right repair, and cheap. The silent
`hi < 1e3` cap needs `ν` near 1.5, which I could not produce.

**NEW (brief): the sequential test's small pair levels are 4 to 5 times too liberal for another
reason.** `crates/rheon-core/src/corrchange.rs:2014-2030` (`scale_dof`) and `:2059-2122`. With
the exact inflation the pair-level false-alarm rate is still 4.6 times nominal on Student-t(4)
columns at a 40-row history and 4.5 times on Gaussian columns at a 12-row history, and the
default 20-feature spec flags 13% to 20% of unchanged Student-t(4) streams against a stated 5%.
`ν̂` reads 9 to 17 on the Student-t(4) streams, about what it reads on Gaussian ones. One
12-row Gaussian stream in 60,000 flagged at `alpha = 1e-9`. Cause not isolated. Student-t(4) has
no fourth moment, so the heavy-tail case is outside the test's assumptions; the 12-row Gaussian
case is not.

---

<a id="run-time-03"></a>
### TIME-03: the feature KS p-value under serial dependence

**Verdict: confirmed by run.**

**What I ran.** `time03_ks.py`: 2,000 stationary Gaussian AR(1) streams a cell,
`feature_ks_window_rows=500`, `feature_ks_recent_rows=100`, one test a stream. The library's
`ks_p` equals scipy's exact two-sample p on the same two samples to 2e-15.

| AR(1) | p < 0.05 | p < 0.001 | finding | p < 0.05 at effective sizes | p < 0.001 at effective sizes |
|---|---|---|---|---|---|
| 0 | 0.043 | 0.0005 | 0.05 / 0.001 | 0.042 | 0.0000 |
| 0.3 | 0.123 | 0.0045 | 0.12 / 0.012 | 0.038 | 0.0005 |
| 0.6 | 0.276 | 0.0715 | 0.28 / 0.07 | 0.050 | 0.0015 |
| 0.9 | 0.702 | 0.4415 | 0.73 / 0.47 | 0.126 | 0.0150 |
| 0.98 | 0.952 | 0.8400 | 0.96 / 0.86 | 0.283 | 0.0675 |

**Corrections.** The limit is stated in two places, not one: the how-to the finding cites, and
the builder's own docstring with measured rates (`python/rheon/spec.py:1389-1392`: 10% at AR(1)
0.5, 52% to 62% at 0.9). `docs/DIAGNOSTICS.md:553` does omit it, as the finding says. The
proposed effective-size p (lag-one autocorrelation of the median indicator, computed here from
the library's `ks_stat`) gives the finding's right-hand columns: nominal to 0.6, 0.13 at 0.9.

<a id="v4"></a>
## Verifier v4: GLMs, covariance and volatility

Verifier `v4-glm-cov-vol`. Commit `47f0246`, built library (dev-wheel
build, 4 shared cores). Every number below is from the built library through the public Python
API unless a column says "numpy". Scripts are in
`scratch/verify-v4-glm-cov-vol/`. All nine assigned findings were reached.

Summary of verdicts

| id | verdict | severity as filed | my view of severity |
|---|---|---|---|
| GLM-01 | confirmed by run; "On record" needs a correction | High | High for the rare-event rate; the proposed fix overshoots (see below) |
| GLM-02 | confirmed in part: the numbers hold, "nothing warns" is wrong | High | Medium-High |
| GLM-03 | confirmed by run | Medium | Medium |
| COV-01 | confirmed by run | High | High |
| COV-02 | confirmed by run | Medium | Medium |
| COV-03 | confirmed in part: real, about half the filed counts on a correlation matrix | Medium | Low-Medium |
| VOL-01 | confirmed by run | High | High at xi2 >= 1e-3, nil at 1e-4 |
| VOL-02 | confirmed in part: at defaults 5-9 times the stated level for t(5), not 30-60 | High | Medium at defaults; High with an explicit `warm_rows` |
| VOL-03 | confirmed by run | Medium | Medium |

---

<a id="run-glm-01"></a>
### GLM-01: `ftrl` under a half-life, fixed prior against decaying evidence

Verdict: **confirmed by run.** The reviewer's transcription matches the library to the third digit.

Ran: `glm01_ftrl_rate.py`, `glm01_ftrl_slope.py`, `glm01_light.py`. Bernoulli target with no
signal, one pure-noise feature, `rp.spec.ftrl` at defaults plus `half_life` (row clock), 60,000
rows, mean prediction over the last 30,000, 3 seeds.

| true rate | half-life | library mean prediction | ratio to truth | finding |
|---|---|---|---|---|
| 0.05 | 50 | 0.2314 | 4.6 | 0.2304 |
| 0.05 | 100 | 0.1700 | 3.4 | 0.1689 |
| 0.05 | 1000 | 0.0699 | 1.4 | 0.0685 |
| 0.05 | inf | 0.0502 | 1.0 | - |
| 0.01 | 50 | 0.2103 | 20.6 | 0.2099 |
| 0.01 | 100 | 0.1448 | 14.2 | 0.1444 |
| 0.01 | 1000 | 0.0353 | 3.5 | 0.0350 |
| 0.01 | inf | 0.0106 | 1.0 | - |

Slope kept (truth 1 per feature sd), library against the finding: logistic H=50 sd 1: 0.545
(0.538); logistic H=100 sd 1: 0.696 (0.687); logistic H=100 sd 0.1: 0.026 (0.026); squared H=100
sd 1: 0.925 (0.922); squared H=100 sd 0.1: 0.114 (0.115); logistic H=1000 sd 1: 0.961 (0.946).
`standardize=True` does not help the intercept (0.1701 at 5%, H=100), as expected.

Corrections to the finding's text

1. "On record ... Nothing found on the default logistic loss" is wrong.
   `docs/how-to/choose-ftrl-penalties.md:23` says "Penalty bias hits 0/1 logistic targets
   hardest, since logistic curvature is at most 0.25", gives a 50-seed measurement at
   `half_life=200`, and recommends `beta=0.1, l2=0`. So the owner knows the logistic case and
   documents a remedy. What is new in the finding is the size on a rare event's *rate* (1% read
   as 14%) and that the default, not a tuned setting, does it.
2. The documented remedy is not enough for a rare event, and is numerically the finding's "base
   aged" column: `beta=0.1, l2=0` gives 0.0777 / 0.0651 / 0.0521 for 5% and 0.0479 / 0.0312 /
   0.0129 for 1% at H = 50 / 100 / 1000 (finding's "base aged": 0.0754 / 0.0629 / 0.0505 and
   0.0473 / 0.0307 / 0.0125). A 1% event still reads 3 to 5 times too high at H <= 100.
3. **The full proposed fix overshoots.** Parts (1) and (2) together leave no steady-state prior
   on the intercept, which I emulated with `beta=0, l2=0`:

   | true rate | H | default | `beta=0.1, l2=0` | `beta=0, l2=0` |
   |---|---|---|---|---|
   | 0.05 | 50 | 0.2314 | 0.0777 | 0.0400 |
   | 0.05 | 100 | 0.1700 | 0.0651 | 0.0455 |
   | 0.01 | 50 | 0.2103 | 0.0479 | 0.0015 |
   | 0.01 | 100 | 0.1448 | 0.0312 | 0.0048 |
   | 0.01 | 1000 | 0.0353 | 0.0129 | 0.0098 |

   With no prior, a 1% event is predicted at 0.48% at H=100 and 0.15% at H=50: a bias of the
   opposite sign. My reading of the cause, not checked in the code: FTRL's per-coordinate step
   under decayed sums divides the rare large gradient by a sum that already holds it, and the
   many small ones by a sum that does not. An exponentially weighted mean of the target is
   unbiased on the same data, so this is the algorithm, not the data. It appears where
   `n_eff * rate` is of order 1. So "age the base and take the intercept
   out of `l2`" fixes the upward bias and exposes a downward one at short half-lives; the owner
   should see both columns before choosing. Emulation is not exact (an aged base still damps the
   first rows), but the steady state is the same.

Severity High stands for the rate claim. Confidence can be raised from medium to high.

---

<a id="run-glm-02"></a>
### GLM-02: `huber` / `quantile` default `standardize=False`, `ridge=1e-6`

Verdict: **confirmed in part.** The shrink is exactly as derived; the claim "nothing warns, the
coefficient is simply small" is wrong.

Ran: `glm02_ridge_scale.py` (200,000 rows, slope 0.5 per feature sd, noise sd 0.1,
`half_life=inf`, and again at 1000), `glm02_warn.py`.

| feature sd | theory v/(v+1e-6) | huber kept | quantile kept | ewridge kept | out-of-sample R2 (huber; truth 0.962) |
|---|---|---|---|---|---|
| 1 | 1.0000 | 0.9993 | 0.9995 | 0.9995 | 0.9615 |
| 1e-2 | 0.9901 | 0.9878 | 0.9895 | 0.9896 | 0.9614 |
| 3e-3 | 0.9000 | 0.8848 | 0.8993 | 0.8998 | 0.9489 |
| 1e-3 | 0.5000 | 0.4617 | 0.5035 | 0.5003 | 0.6833 |
| 5e-4 | 0.2000 | 0.1766 | 0.2014 | 0.2003 | 0.3097 |
| 1e-4 | 0.0099 | 0.0085 | 0.0100 | 0.0099 | 0.0163 |

With `standardize=True` or `ridge=0`: kept 0.9993-0.9995 and R2 0.9615 at every scale, so the
proposed default fixes it. Huber is a little worse than the formula, as the finding says.
`ewridge` behaves identically (another reviewer's area).

Corrections to the finding's text

1. "Nothing warns" is false. Two things report it:
   - `support_coef` is written by default on every `coef` row and is the kept share itself
     (`huber` at sd 1e-3: 0.466; `ewridge`: 0.501). `docs/OUTPUTS.md:217`.
   - A `ReadinessWarning` fires once per instance when a coefficient's `support_coef` is below
     0.5: "the coefficient of "x" is 0.016 data and 0.984 ridge ... lower ridge below the
     feature's variance" (`crates/rheon-polars/src/stream.rs:5513-5562`).
2. What the warning does not cover, which is the true size of the defect:
   - a shrink of 10% to 50% (feature sd between 1e-3 and 3e-3) is silent;
   - at `half_life=inf` it never fires at all, even at 1% kept, because the notice requires
     `settled_enough` and "a stream without decay never settles" (`stream.rs:829-841`). I saw 0
     warnings at `half_life=inf` for every scale and 1 at `half_life=1000` from sd 1e-3 down
     (`quantile` from 1.5e-3 down, since its `support_coef` reads lower than the kept share:
     0.13 at sd 1e-3 against a kept slope of 0.50).

   NEW (minor, same lines): the ridge-dominance notice cannot fire under `half_life=inf`, the
   setting where a mis-scaled ridge is permanent. `crates/rheon-polars/src/stream.rs:5513-5521`
   with `:839-841`.

Severity: I would put it at Medium-High rather than High: the default is wrong for return-scale
features, but the worst half of the range is announced under a finite half-life.

---

<a id="run-glm-03"></a>
### GLM-03: `sgd` default constant `learning_rate=0.01`

Verdict: **confirmed by run.**

Ran: `glm03_sgd_rate.py`, `glm03_sgd_corr.py`. White standardized features, stationary truth,
noise variance 1, 60,000 rows, excess out-of-sample MSE over the noise on the last half, 2 seeds.

| k | half-life | sgd default | LMS theory at 0.01 | `inv_scaling`, `power=1`, `learning_rate=1` | `ewridge` same half-life | (1-lam)(k+1)/2 |
|---|---|---|---|---|---|---|
| 5 | 100 | 0.0297 | 0.0309 | 0.0202 | 0.0201 | 0.0207 |
| 5 | 1000 | 0.0299 | 0.0309 | 0.0020 | 0.0020 | 0.0021 |
| 20 | 100 | 0.1183 | 0.1173 | 0.0788 | 0.0760 | 0.0725 |
| 20 | 1000 | 0.1194 | 0.1173 | 0.0073 | 0.0073 | 0.0073 |
| 50 | 100 | 0.3418 | 0.3423 | 0.2119 | 0.1849 | 0.1761 |
| 50 | 1000 | 0.3456 | 0.3423 | 0.0173 | 0.0170 | 0.0177 |
| 100 | 100 | 0.9081 | - | 0.5322 | 0.3918 | 0.3488 |
| 100 | 1000 | 0.9089 | - | 0.0358 | 0.0351 | 0.0350 |

The default's error does not move with the half-life, matches the LMS formula, and reaches 0.91
of the noise at k=100 (finding: 0.914). The proposed schedule already exists and tracks `ewridge`.

Attempt to break the proposed default (equicorrelated features, `glm03_sgd_corr.py`; early =
rows 2,000-10,000, late = last half):

| k | rho | H | default early / late | proposed early / late | ewridge early / late |
|---|---|---|---|---|---|
| 20 | 0.9 | 100 | 0.138 / 0.129 | 0.096 / 0.084 | 0.075 / 0.073 |
| 20 | 0.9 | 1000 | 0.138 / 0.130 | **0.267** / 0.010 | 0.008 / 0.007 |
| 20 | 0.99 | 1000 | 0.199 / 0.132 | 0.153 / 0.091 | 0.008 / 0.007 |
| 5 | 0.9 | 1000 | 0.034 / 0.033 | 0.037 / 0.003 | 0.003 / 0.002 |

The proposed rate is better at steady state in every cell, but slower to arrive along weak
directions: at rho 0.9, H=1000 it is twice as bad as the current default over rows 2k-10k. The
finding names this caveat; the table gives its size. Severity Medium is right. The behaviour is
documented ("the coefficients themselves do not decay"), so this is a better-default finding, not
a bug.

---

<a id="run-cov-01"></a>
### COV-01: `ew_cov` shrinkage toward `mu * I`

Verdict: **confirmed by run.** The library's OAS intensity and shrunk correlation equal my
independent numpy OAS (Chen et al. Eq. 23) to four digits.

Ran: `cov01_shrink_units.py`. Two features, true correlation 0.9, column `b` multiplied by
`unit`; state after n rows (`half_life=inf`).

| n | unit | sample corr | lib OAS: s | lib OAS corr | std_a ratio | numpy OAS corr | lib LW: s | lib LW corr | finding OAS / LW |
|---|---|---|---|---|---|---|---|---|---|
| 250 | 1 | 0.925 | 0.0094 | 0.916 | 1.00 | 0.916 | 0.0159 | 0.910 | 0.904 / 0.898 |
| 250 | 10 | 0.925 | 0.0080 | 0.774 | 1.19 | 0.774 | 0.0136 | 0.703 | 0.766 / 0.674 |
| 250 | 100 | 0.925 | 0.0080 | 0.141 | 6.50 | 0.141 | 0.0135 | 0.109 | 0.141 / 0.100 |
| 250 | 1000 | 0.925 | 0.0080 | 0.014 | 64.3 | 0.014 | 0.0135 | 0.011 | - |
| 2000 | 100 | 0.893 | 0.0010 | 0.365 | 2.45 | 0.365 | 0.0021 | 0.263 | 0.366 / 0.277 |
| 2000 | 1000 | 0.893 | 0.0010 | 0.040 | 22.4 | 0.040 | 0.0021 | 0.028 | 0.040 / 0.029 |

(Different seed from the reviewer's, so the unit-1 rows differ in the second digit.) Under a
100-row half-life, unit 100: correlation 0.895 unshrunk, 0.149 with `"oas"`, 0.107 with
`"ledoit_wolf"`, 0.124 with a fixed 0.01; `std_a` reads 6.0, 8.4, 7.2 times too large. The
reported `shrinkage` stays near 0.007-0.014 throughout, so the output gives no hint.

I found no guard, standardisation step or doc sentence that limits this: the docstring
(`_spec.py:3579-3591`) and the how-tos state the target and do not say it presumes one unit.
Severity High is right. I did not run `ew_class` or the 20-series example, and could not emulate
the diagonal-target fix through the API (`shrinkage_target` takes a fixed matrix only).

---

<a id="run-cov-02"></a>
### COV-02: default `dependence` measure is plug-in MI

Verdict: **confirmed by run.**

Ran: `cov02_mi_bias.py`. Independent standard normal columns, defaults (`measures` unset), 300
readings per setting spaced further apart than the window or 8 half-lives. The pure-default
spec and an explicit `["mi", "mi_mm"]` spec gave the same `mi`.

| setting | n_e | (B-1)^2/(2 n_e) | library `mi` mean (sd) | library `mi_mm` mean (sd) | finding mi / mi_mm | reads as Gaussian abs(rho) |
|---|---|---|---|---|---|---|
| window_rows=100 | 100 | 0.0450 | 0.0481 (0.0220) | +0.0034 (0.0224) | 0.0478 / +0.0030 | 0.30 |
| window_rows=300 | 300 | 0.0600 | 0.0605 (0.0152) | +0.0009 (0.0156) | 0.0645 / +0.0047 | 0.34 |
| window_rows=1000 | 1000 | 0.0845 | 0.0887 (0.0099) | +0.0051 (0.0102) | 0.0883 / +0.0044 | 0.40 |
| half_life=50 | 144 | 0.0554 | 0.0577 (0.0198) | +0.0022 (0.0198) | 0.0552 / -0.0002 | 0.33 |
| half_life=200 | 577 | 0.0702 | 0.0721 (0.0103) | +0.0019 (0.0103) | 0.0707 / +0.0005 | 0.37 |
| half_life=1000 | 2885 | 0.0390 | 0.0390 (0.0036) | +0.0000 (0.0036) | 0.0381 / -0.0009 | 0.27 |

Real rho 0.2 at `half_life=200`: `mi` 0.0902 against 0.0725 at rho 0; `mi_mm` 0.0200 against
0.0023; the Gaussian value is 0.0204. So `mi_mm` is nearly unbiased at no cost in spread, and
making it the default fixes what I observed.

Correction: the bias is not unknown to the owner. `dependence.rs:95-103` and the `bins` docstring
state the `(B-1)^2/(2N)` bias and chose the bin rule to cut it "to a fifth". The finding's point
that survives is that the rule holds the remaining bias roughly constant (0.04-0.09 nats) while
the corrected measure sits beside it unused by default. I took the bin counts B from the finding
and did not read them from the library; the means agree with the formula at those B. Severity
Medium is right.

---

<a id="run-cov-03"></a>
### COV-03: `rheon.corr.mp_edge` on an exponentially weighted matrix

Verdict: **confirmed in part.** The effect is real; on a correlation matrix (what the function's
docstring is about and what `ew_cov` emits) the counts are about half to four-fifths of those
filed.

Ran: `cov03_mp_ew.py`. (a) One exponentially weighted correlation matrix from the library's
`ew_cov` (m=40, n_kish=160) equals my numpy matrix to 3.6e-16, so numpy replicates stand in for
the library. (b) Pure noise, eigenvalues above `rheon.corr.mp_edge(n=n_kish, m=m)`:

| m | n_kish | `mp_edge` upper | exact EW edge | EW: mean count above, P(any), mean largest | equal-weight window of n_kish rows | finding count (largest) |
|---|---|---|---|---|---|---|
| 100 | 400 | 2.250 | 2.358 | 0.55, 0.50, 2.268 | 0.05, 0.05, 2.175 | 1.12 (2.294) |
| 400 | 1600 | 2.250 | 2.358 | 2.38, 1.00, 2.328 | 0.00, 0.00, 2.218 | 2.88 (2.343) |
| 400 | 800 | 2.914 | 3.146 | 3.12, 1.00, 3.077 | 0.00, 0.00, 2.875 | 3.75 (3.102) |
| 50 | 500 | 1.732 | 1.772 | 0.22, 0.20, 1.700 | 0.05, 0.05, 1.661 | - |

The two-root edge formula reproduces the finding's table exactly (0.25: [0.302, 2.358]).

Corrections: the reviewer's count used a covariance at known mean 0 and unit variance with 8
replicates; demeaning and normalising to a correlation matrix (40 replicates at m=100) lowers
the count from 1.12 to 0.55 at m=100 and from 2.88 to 2.38 at m=400. At m=40-50 the effect is a
fraction of an eigenvalue. Also, the library does not tell the user to call
`mp_edge(n=n_kish)`; the docstring says "number of observations" and the how-to example is
equal-weight (`docs/how-to/repair-and-score-a-correlation-matrix.md:47`). So this is a missing
mode plus a docstring gap, not a wrong result for the documented call. Severity: Low-Medium.

---

<a id="run-vol-01"></a>
### VOL-01: `rcov` automatic bandwidth from a noise-contaminated sparse variance

Verdict: **confirmed by run.** Code at `rcov.rs:1208-1233` is as described.

Ran: `vol01_rcov.py`. One feature, integrated variance 1 over a block of n returns, iid noise of
variance xi2 on each price, one block per path (60 paths at n=4,680, 40 at n=23,400),
`block_rows=n`, estimates from `closed_groups()`.

| n | xi2 | H by the rule at true xi | auto: mean (RMSE), H used, `rcov_iv_sparse` | fixed H at true xi: mean (RMSE) | `iv_stride=n/20`: mean (RMSE), H | finding: H coded, iv, mean |
|---|---|---|---|---|---|---|
| 4,680 | 1e-4 | 15 | 1.014 (0.073), 18.9, 1.05 | 1.019 (0.068) | 1.013 (0.074), 19.6 | - |
| 4,680 | 1e-3 | 36 | 1.060 (0.108), 32.1, 1.47 | 1.053 (0.106) | 1.049 (0.109), 37.3 | 31.6, 1.47, - |
| 4,680 | 1e-2 | 89 | **1.286 (0.305)**, 45.1, 5.66 | 1.113 (0.179) | 1.121 (0.182), 79.5 | 44.6, 5.63, 1.300 |
| 23,400 | 1e-4 | 37 | 1.024 (0.058), 37.1, 1.23 | 1.024 (0.058) | 1.021 (0.058), 42.2 | - |
| 23,400 | 1e-3 | 93 | 1.089 (0.111), 58.1, 3.34 | 1.047 (0.087) | 1.043 (0.087), 96.8 | 57.8, 3.32, 1.077 |
| 23,400 | 1e-2 | 233 | **1.649 (0.655)**, 65.4, 24.35 | 1.082 (0.139) | 1.090 (0.139), 211.7 | 65.0, 24.4, 1.660 |

The sparse variance, the bandwidth and the bias all match the finding. The second proposed fix
(a stride derived from the block, here `iv_stride = n/20`) can be passed today and restores the
estimate to within a point of the fixed-H column, so it works; I could not emulate the two-scale
de-biasing. Note that even at the right bandwidth the kernel reads 5-11% high at xi2 >= 1e-3, so
the part due to the bandwidth rule is +17 points at n=4,680 and +57 at n=23,400 for xi2 = 1e-2,
+4 points at xi2 = 1e-3 and nothing at 1e-4. `rcov_omega2` is 2.06 times the truth at xi2 = 1e-4,
n=4,680 (the documented upward bias). Severity High stands for noisy series; liquid series are
unaffected.

---

<a id="run-vol-02"></a>
### VOL-02: `garch` start gate under heavy tails

Verdict: **confirmed in part.** The direction is right and the stated level is broken, but at
pure defaults the end-to-end rate for t(5) is 5 to 9 times the stated 0.001, not 30 to 60 times;
the filed factor is what an explicit `warm_rows` gives.

Ran: `vol02_garch_start.py` (outputs kept in `vol02_run1.out`, `vol02_run2.out`,
`vol02_run3.out`). Each series is an independent group of i.i.d. returns scaled to sd 0.01,
`rp.spec.garch("m", targets=["y"], group="g")`; "started" means `var_y` became non-null.

| returns | settings | rows | series | started | rate | first row with a variance: count |
|---|---|---|---|---|---|---|
| iid t(5) | defaults | 4,096 | 1,000 | 4 | 0.40% | 1024: 1, 2048: 3 |
| iid t(5) | defaults | 16,400 | 2,000 | 17 | **0.85%** | 2048: 8, 4096: 2, 8192: 2, 16384: 5 |
| iid t(3) | defaults | 4,096 | 1,000 | 56 | 5.6% | 1024: 17, 2048: 39 |
| iid t(8) | defaults | 8,200 | 600 | 0 | 0% | - |
| iid normal | defaults | 4,096 | 500 | 0 | 0% | - |
| iid t(5) | `warm_rows=512` | 4,100 | 1,000 | 39 | **3.9%** | 512: 10, 1024: 12, 2048: 14, 4096: 3 |
| iid t(5) | `warm_rows=1024` | 4,100 | 1,000 | 46 | **4.6%** | 1024: 19, 2048: 18, 4096: 9 |
| iid normal | `warm_rows=512` | 8,200 | 600 | 0 | 0% | - |
| GARCH(0.08, 0.90), normal | defaults | 4,096 | 300 | 264 | 88% | 1024: 5, 2048: 259 |

Reading: the docstring's promise is "the chance a start ever opens on a series with no process
is at most 0.001 however long it waits" (`_spec_garch.py:356-363`). For i.i.d. t(5) at defaults
it is 0.85% by 16,400 rows (17 of 2,000; a 95% interval of roughly 0.5% to 1.4%), still rising
(5 of the 17 opened at the 16,384-row try), and no start opened before row 1,024. Pooling the
4,096-row counts, 14 of 3,000 (0.47%) had opened by then. With an explicit `warm_rows`, whose
standard-error checks are looser, it is 4-5%, which is the finding's "30 to 60 times". t(3) is
5.6% by 4,096 rows at defaults. Gaussian data never opened (0 of 1,100), so the gate is sound
there, as the finding says.

Corrections: the title's "30 to 60 times" is the likelihood-ratio gate alone; the finding says
it did not measure the standard-error gates, and at defaults they remove most of the false
starts for t(5) (the default start's tighter checks, `_spec_garch.py:382-386`). t(8) at defaults
showed none in 600. I could not emulate the proposed kurtosis scaling through the API.
`dist="t"` on the same t(5) data opened 0 of 60 by 4,100 rows, too few to say more than "below
about 5%".

Severity: Medium at pure defaults, High for anyone who sets `warm_rows` on heavy-tailed returns.
The same cut is reused by `dcc`'s margins, which I did not run.

NEW (performance, measured, not located to a line): while a `dist="t"` start waits, its retries
cost far more than the normal's. 60 series of 4,100 i.i.d. t(5) rows that never start took 19.9 s
with `dist="t"` against 0.9 s with `dist="normal"` (dev-wheel build, 4 cores), about 80
microseconds a row against 4. The start path is `crates/rheon-core/src/garch/series.rs:350-372`
and `garch/fit.rs`; a 1,000-series run of the same did not finish in 12 minutes and I stopped it.

---

<a id="run-vol-03"></a>
### VOL-03: BNS jump statistic biased upward in a window

Verdict: **confirmed by run.** The library's `bns` equals my numpy transcription of the formula
to 1e-14 on every window, so the code is as the finding reads it (`realized/series.rs:481-492`).

Ran: `vol03_bns.py`. i.i.d. normal returns, no jumps, `window_rows=W`, independent windows.

| W | windows | library mean Z | P(Z > z.99) | P(Z > z.95) | 1.28/sqrt(W) | numpy with BV * W/(W-1): mean, P(Z > z.99) | finding mean, P |
|---|---|---|---|---|---|---|---|
| 20 | 150,000 | +0.2815 | 0.0214 | 0.0832 | 0.286 | -0.0008, 0.0153 | +0.284, 0.0220 |
| 78 | 60,000 | +0.1460 | 0.0163 | 0.0671 | 0.145 | +0.0032, 0.0128 | +0.147, 0.0169 |
| 390 | 15,000 | +0.0736 | 0.0130 | 0.0588 | 0.065 | +0.0094, 0.0109 | +0.066, 0.0131 |

Also checked the two places the finding says behave differently:

- Settled decay: mean Z -0.018 at `half_life=20` (15,000 readings) and +0.031 at 100 (3,000
  readings), P(Z > z.99) 0.012 for both. No shift, as the finding says.
- Early rows of an all-history stream (100,000 short streams): mean Z +0.395 after 10 returns,
  +0.281 after 20, +0.198 after 40, matching 1.28/sqrt(k) (0.405, 0.286, 0.202).

The proposed factor removes the shift; the remaining excess over 0.01 is skewness, as stated.
Severity Medium is right. This reopens a recorded decision (`docs/records/REALIZED.md:18-25`),
which the finding says; I did not re-read the record beyond the lines it quotes.

---

### Notes

- Run-time honesty: four of my `garch` runs took about two minutes each (run one after another),
  and one background run (`dist="t"`, 1,000 series) ran about 12 minutes on two cores before I
  stopped it. No file in either checkout was touched; nothing was installed or fetched.
- The reviewers' transcriptions were accurate in all nine cases; no finding was refuted. The
  three that shrink are GLM-02 (a warning and an output field exist), COV-03 (counts about half)
  and VOL-02 (5-9 times the level at defaults, not 30-60).
- Two proposed fixes need a caveat before the owner acts on them: GLM-01's full fix swings a
  rare event's rate from several times too high to about half its value at short half-lives, and
  GLM-03's rate is slower than today's default over the first thousands of rows on correlated
  features.

<a id="v5"></a>
## Verifier v5: Python statistics, windows, trees and the census

Verifier for PY-01, 02, 03, 04, 06, 07; WIN-01, 02, 03; TREE-01, 02, 03, 08; CEN-01, 02, 03, 05.
Every number below marked "library" came from the built copy (commit 47f0246, dev-wheel build, 4 shared cores) through the public Python API. Scripts and
their saved outputs are in `scratch/verify-v5-python-windows-trees/`.
All seeds are fixed in the scripts.

All 17 assigned findings were reached and every planned run finished. None was refuted
outright. Three are confirmed only in part (PY-06, TREE-02, TREE-03), and WIN-03 has one wrong
number. The machine was under load (load average 9 to 10) throughout, so no timing here means
anything.

### Summary table

| id | verdict | severity as filed | my view of severity |
|---|---|---|---|
| PY-01 | confirmed by run | High | High |
| PY-02 | confirmed by run; the quoted critical values check out | High | High (Medium if "documented" counts as mitigation) |
| PY-03 | confirmed by run (a missing output) | Medium | Medium |
| PY-04 | confirmed by run | Medium | Medium |
| PY-06 | confirmed in part: the returned matrix is indefinite, but the proposed matrix still cannot be Cholesky-factored | Medium | Low to Medium |
| PY-07 | confirmed by run, and worse than filed | Low | Medium |
| WIN-01 | confirmed by run | High | High |
| WIN-02 | confirmed by run | Medium | Medium |
| WIN-03 | confirmed by run, one number corrected (the forward read) | Medium | Medium |
| TREE-01 | confirmed by run: 200 of 200 streams split at row 3,400 | High | High |
| TREE-02 | confirmed in part: exact in a closed loop, mild on a logged stream | High | High closed-loop, Medium logged |
| TREE-03 | confirmed in part: the small-scale half only | High | High for small features; the large-scale half does not hold |
| TREE-08 | confirmed by run, all three parts; one part is worse than filed | Medium | Medium |
| CEN-01 | confirmed by run | High | High |
| CEN-02 | confirmed by run | Medium | Medium |
| CEN-03 | confirmed by run | Medium | Medium |
| CEN-05 | confirmed; no visible result moves | Low | Low |

---

<a id="run-py-01"></a>
### PY-01: `giacomini_white(horizon=h)` keeps `lags=0`

**Verdict: confirmed by run.** Script `py01_gw.py`.

Code check: `_eval_compare.py:561-563` (defaults), `:594-597` (the `lags` text), `:819`
(`special_chi2_sf(stat, q)`) are as cited. `lags` is not resolved from `horizon` anywhere on
the path.

What I ran: an exact null, `d_t` an MA(`h-1`) series (the overlap of an `h`-row target), fed to
the library as `resid_b = d`, `resid_a = 0` with `loss=lambda e: e`, so the library's
differential is `d` itself; `horizon=h`, everything else default; one call per cell with
`group=` over the streams.

Rejection at a nominal 5% from the library's own `p_value` (2,000 streams at n = 500, 1,000 at
n = 2,000):

| n | h | default `lags=0` | `lags=h-1` | `lags=2h` | `lags=6h` | finding (default) |
|---|---|---|---|---|---|---|
| 500 | 1 | 4.5 | 4.7 | 5.2 | 5.2 | 5.0 |
| 500 | 5 | **50.9** | 12.1 | 8.5 | 5.5 | 49.8 |
| 500 | 20 | **85.8** | 11.9 | 5.5 | null on every stream | 85.5 |
| 2000 | 5 | **49.1** | 13.5 | 8.3 | 5.9 | 48.4 |
| 2000 | 20 | **84.8** | 12.9 | 8.5 | 4.6 | 83.3 |

With `instrument_lags=0` (the unconditional test) the default still rejects 38.8% at h = 5 and
66.5% at h = 20 (n = 500), so the cause is the variance, as the finding says, not the instruments.

Corrections to the finding's text:
- At n = 500, h = 20, `lags=6h=120` the finding reports "0.0" and reads it as the statistic
  being bounded. In the library that cell is **withheld**: every stream's statistic is null
  (the gate "Bartlett effective degrees of freedom of at least max(q+1, 4)" at
  `_eval_compare.py:633-639`). So the library does not return a test that never rejects; it
  returns no test. The warning against going "far above 2h" should say that.
- The proposed default (`2 * horizon`) would bring 50% and 85% down to about 8% (5.5% to 8.5%
  in my runs), not to 5%. `6h` holds the level better where the gate allows it. The fix is
  real but the residual over-rejection at `2h` is PY-02's subject.

Severity High is right: one keyword stated honestly (`horizon=5`) gives a test that rejects a
true null half the time, at any n.

<a id="run-py-02"></a>
### PY-02: HAC statistics read against N(0,1) / chi-square

**Verdict: confirmed by run**, including the critical values the reviewer quoted from memory.
Scripts `py02_fixedb_cv.py`, `py02_dm.py` (outputs `py02_dm_500.out`, `py02_dm_2000.out`).

(a) The Kiefer-Vogelsang polynomial. I simulated the law of the library's exact statistic
(`mean * n / sqrt(S)`, centred Bartlett sum, `L + 1 = b n`) on iid normal data, n = 1,000,
40,000 streams, and compared its 95% point of `|t|` with
`1.96 + 2.9694 b + 0.4160 b^2 - 0.5324 b^3`:

| b | simulated (bootstrap se) | polynomial | reject % using the polynomial | reject % using 1.96 |
|---|---|---|---|---|
| 0.02 | 2.015 (0.010) | 2.020 | 4.95 | 5.63 |
| 0.05 | 2.096 (0.011) | 2.109 | 4.90 | 6.57 |
| 0.10 | 2.238 (0.012) | 2.261 | 4.84 | 8.24 |
| 0.20 | 2.551 (0.016) | 2.566 | 4.89 | 11.38 |
| 0.30 | 2.877 (0.017) | 2.874 | 5.02 | 14.71 |
| 0.50 | 3.485 (0.020) | 3.482 | 5.02 | 20.74 |
| 1.00 | 4.780 (0.029) | 4.813 | 4.90 | 33.12 |

The polynomial is right to within simulation error over the whole range. The coefficients
were not taken on trust.

(b) The library's `rp.eval.diebold_mariano` under an exact null. `ma`: MA(`h-1`) differential
(identity loss); `sq`: two equally accurate, 0.9-correlated `h`-step error series under the
default squared loss. Rejection at a nominal 5%, two-sided. Columns 1 to 3 use the library's
own `p_value`; the fixed-b columns read the library's own `dm` against the polynomial.

| case | n | h | streams | lib `2h` normal | lib `2h` `reference="t"` | lib `2h` HLN + t | `2h` fixed-b | `max(2h, 1.3 sqrt n)` fixed-b | `6h` fixed-b | `6h` normal |
|---|---|---|---|---|---|---|---|---|---|---|
| ma | 250 | 5 | 8000 | 9.5 | 9.3 | 7.8 | 7.2 | 6.1 | 5.9 | 10.8 |
| ma | 250 | 20 | 8000 | 15.1 | 15.0 | 9.4 | 8.3 | 8.3 | null (gate) | null |
| sq | 250 | 20 | 8000 | 12.7 | 12.5 | 6.8 | 5.8 | 5.8 | null (gate) | null |
| ma | 500 | 20 | 6000 | 11.0 | 10.9 | 8.3 | 7.4 | 7.4 | 6.3 | 14.7 |
| ma | 2000 | 5 | 3000 | 7.0 | 6.9 | 6.9 | 6.7 | 5.2 | 5.3 | 5.9 |
| ma | 2000 | 20 | 3000 | 8.5 | 8.5 | 7.9 | 7.7 | 6.6 | 6.3 | 7.9 |

Monte-Carlo standard error is 0.3 to 0.45 points a cell. Every cell agrees with the finding's
table within that. `reference="t"` is indistinguishable from the normal at `lags > 0`, as
stated. A wider bandwidth without the fixed-b reading is worse on short keys (10.8, 14.7),
so both halves of the proposed fix are needed together.

Corrections:
- The finding's `6h` fixed-b cells at n = 250, h = 20 (7.2 and 5.7) **cannot be had from the
  library**: `lags=120` on 250 rows fails the gate `n > 4 (lags + 1)` and the statistic is null
  on every stream. A `6h` rule needs n > 24h + 4. The advice "about 6h" must be stated with
  that limit, or as `min(6h, n/4 - 1)`.
- Fixed-b does not reach 5% everywhere: 5.2% to 8.3% in my cells. The claim "holds the level
  the docstring says cannot be held" is true in the sense of 5.2% to 7.4% against 7.0% to 15.1%,
  not exactly.
- I did not test Clark-West's one-sided reading or the F-type reading for Giacomini-White, nor
  the decayed (`half_life`) statistics. The finding did not either.

Severity: High is defensible (a documented default advice that rejects 7% to 15% where a table
lookup gives 5% to 8%). The over-rejection is disclosed in the docstring, which some would
count as mitigation.

<a id="run-py-03"></a>
### PY-03: no standard error beside `ic`

**Verdict: confirmed by run** (it is a missing output; the size of the effect is as filed).
Script `py03_ic.py`.

`rp.eval.metrics` on a hand-built output column (`pred_y`, `resid_y`), no relation between
prediction and target, target an `h`-row forward sum, prediction AR(1); n = 2,000, 2,000 streams.
The library's `ic` equals numpy's to five digits on the spot check. Output columns are
`slot, target, g, n, r2, ic, hit_rate, mse, rmse`: no standard error.

| h | AR(1) of prediction | library sd(ic) x sqrt(n) | share with abs(ic) > 1.96/sqrt(n) | Bartlett formula | finding |
|---|---|---|---|---|---|
| 1 | 0.5 | 0.98 | 4.5% | 1.00 | 1.0 / 5% |
| 5 | 0.5 | 1.46 | 17.3% | 1.49 | 1.48 / 17.5% |
| 5 | 0.95 | 2.10 | 36.2% | 2.15 | 2.15 / 36.8% |
| 20 | 0.5 | 1.66 | 24.6% | 1.67 | 1.67 / 24.8% |
| 20 | 0.95 | 3.76 | 61.9% | 3.82 | 3.76 / 60.4% |

No correction. Severity Medium is right.

<a id="run-py-04"></a>
### PY-04: `interval_metrics` `ssc` reads 0.82 for an exactly calibrated 90% interval

**Verdict: confirmed by run.** Script `py04_ssc.py`.

Intervals `[-q s_i, q s_i]` around `y_i = s_i z_i` (coverage exactly nominal whatever the
width), fed as `lo_y`, `hi_y` with a conformal spec for the level; 4,000 keys a cell (300 at
n = 10,000); defaults (`ssc_bins=3`, `min_samples=30`).

| nominal | bins | n | library mean coverage | library mean `ssc` | 5% quantile of `ssc` | exact E[min] (my binomial sum) | finding |
|---|---|---|---|---|---|---|---|
| 0.90 | 3 | 30 | 0.9000 | **0.8203** | 0.700 | 0.8202 | 0.820 |
| 0.90 | 3 | 100 | 0.9000 | 0.8565 | 0.788 | 0.8554 | 0.855 |
| 0.90 | 3 | 300 | 0.9005 | 0.8750 | 0.830 | 0.8744 | 0.874 |
| 0.90 | 3 | 1000 | 0.9002 | 0.8862 | 0.862 | 0.8860 | 0.886 |
| 0.90 | 3 | 10000 | 0.9000 | 0.8956 | 0.889 | 0.8956 | 0.896 |
| 0.90 | 10 | 30 | 0.9010 | 0.5984 | 0.333 | 0.5951 | 0.595 |
| 0.90 | 10 | 100 | 0.8996 | 0.7399 | 0.600 | 0.7391 | 0.739 |
| 0.90 | 10 | 1000 | 0.8999 | 0.8516 | 0.820 | 0.8519 | 0.852 |
| 0.80 | 3 | 30 | 0.7987 | 0.6916 | 0.500 | 0.6928 | 0.693 |
| 0.80 | 3 | 1000 | 0.7999 | 0.7814 | 0.754 | 0.7814 | 0.781 |

"One draw in twenty reads 0.70 or less" at n = 30 is exact (5% quantile 0.700). The proposed
`ssc_expected` is the "exact E[min]" column, and it matches the library to three digits, so
the fix would do what it says. Note for the owner: a minimum over bins is the standard
definition of size-stratified coverage; the defect is the absence of a reference value, not
the statistic. Severity Medium is right.

<a id="run-py-06"></a>
### PY-06: `corr.nearest` returns an indefinite matrix

**Verdict: confirmed in part.** Scripts `py06_cen03_nearest.py` (first half), `py06_cholZ.py`.

Confirmed: the returned matrix has a negative smallest eigenvalue of order `tol`, and no
warning is raised.

| k | tol | iters | min eig of returned Y | Cholesky of Y | min eig of Z (rescaled PSD iterate) | max abs(diag Z - 1) | Frobenius distance Y to Z |
|---|---|---|---|---|---|---|---|
| 3 (Higham) | 1e-8 | 22 | -3.8e-9 | fails | 1.7e-16 | 2.2e-16 | 5.0e-9 |
| 3 | 1e-4 | 11 | -3.4e-5 | fails | 1.4e-16 | 2.2e-16 | 4.4e-5 |
| 20 | 1e-8 | 23 | -1.1e-8 | fails | -2.5e-16 | 2.2e-16 | 1.6e-8 |
| 20 | 1e-4 | 11 | -1.9e-4 | fails | -3.8e-16 | 2.2e-16 | 3.0e-4 |
| 60 | 1e-8 | 45 | -5.6e-8 | fails | -1.5e-15 | 2.2e-16 | 1.3e-7 |
| 60 | 1e-4 | 20 | -4.4e-4 | fails | -1.7e-15 | 2.2e-16 | 1.0e-3 |

On 50 seeded k = 20 pairwise-complete inputs at the defaults, Cholesky of the returned matrix
succeeds on 0 of 50 (min eigenvalue -2.1e-8 to -4.0e-9). The rescaling argument is sound: the
docstring's "clipping it here would break the unit diagonal again" is wrong, since Z has a
unit diagonal to 2.2e-16 and the distance to the input is unchanged to six digits at
`tol=1e-8`.

**What the finding overstates.** It says "A Cholesky of any of these fails" and offers Z as the
answer for "the caller [who] factorizes the result". Z does not pass either: **Cholesky of Z
succeeds on 0 of 50** of the same inputs. The nearest correlation matrix to an indefinite
input lies on the boundary of the cone, so Z is rank-deficient (numerical rank 12 to 16 of 20
here) and a plain Cholesky fails on rounding. What Z buys is that a jitter of 1e-12 suffices
(50 of 50 succeed), where Y needs a jitter above its negative eigenvalue (1e-8 at the default,
1e-4 at `tol=1e-4`), and that eigenvalue-based users (`eigh` square roots, `x' C x >= 0`) get
a valid matrix. That is worth the three lines, but the docstring should also say that the
result is singular by construction and that a caller who needs a Cholesky factor must add a
floor or ask for a minimum eigenvalue (Higham's `delta` variant). Severity: Low to Medium.

<a id="run-py-07"></a>
### PY-07: `gram.solve(ridge=0)` on a collinear system

**Verdict: confirmed by run, and larger than filed.** Script `py07_solve.py`
(`ewridge` bank, `ModelBank.gram`, `rheon.gram.solve`; 5,000 rows).

| system | `ridge=0` (the default) | `ridge=1e-12` | numpy `lstsq` (minimum norm) | `ridge=0`, same rows shuffled |
|---|---|---|---|---|
| `c = a + b` | a 15.89, b 15.40, c -14.90 | 0.501, 0.006, 0.497 | 0.497, 0.003, 0.500 | **-1.51, -2.00, 2.51** |
| `c = 100 a + 3` | icept 0.0009, a 0.568, c 0.0094 | -0.016, 0.008, 0.015 | -0.016, 0.0006, 0.015 | icept 0.157, a 5.77, c -0.043 |
| `b = a` | a 0.567, b 0.933 | 0.7498, 0.7497 | 0.7498, 0.7498 | 0.322, 1.178 |

No warning, no NaN. The same data in another row order gives different coefficients, because
the answer is set by rounding in a null eigenvalue. `standardize=True` gives a third set
(36.2, 35.7, -35.2 for the first system).

Corrections:
- The finding's numbers (`[0.658, 0.162, 0.340]`) came from a re-implementation of
  `_ridge_solves` on an uncentred system. Through the public API the system is centred first
  and the values are larger (15.9, 15.4, -14.9). Same defect, bigger symptom.
- The comment at `gram.py:1920-1921` says "the NaN the docstring promises". The docstring of
  `solve` promises NaN only for a singular *constrained* system (`R A R'`, `gram.py:1490-1491`)
  and for a merged intercept. It promises nothing for an unconstrained collinear system. So
  the comment is wrong twice: about the code and about the docstring.
- Severity: I would file this Medium, not Low. `ridge=0.0` is the function's default, an
  exactly duplicated or summed column is an ordinary input, and the output is a
  plausible-looking coefficient vector that changes with row order.

The proposed fix (drop eigenvalues below `d_max * k * eps`) would give the `lstsq` column;
`ridge=1e-12` already approximates it, which is the cheap emulation.

<a id="run-win-01"></a>
### WIN-01: `ewm_quantile` is accurate relative to zero

**Verdict: confirmed by run.** Scripts `win_lab_confirm_asleft.py` (the reviewer's
`lab_confirm.py`, run unchanged; I read it first and it does what it says) and my own
`win01_quantile.py`.

The reviewer's script uses `half_life=inf` with `window_size`. Mine uses the ordinary call
(`half_life=500` rows, no window, defaults) on 20,000 rows and compares with the exact
exponentially weighted `inverted_cdf` quantile computed in numpy at 200 rows.

| series | q | library max abs error, in sd | distinct library values over 17,500 rows | library range | exact range | max relative error (bound 0.0078) |
|---|---|---|---|---|---|---|
| N(0,1) | 0.50 | 0.000 | 400 | -0.077..0.088 | -0.066..0.087 | 0.0068 |
| price 100, sd 0.05 | 0.05 | 8.5 | 1 | 99.4975 | 99.909..99.924 | 0.0043 |
| price 100, sd 0.05 | 0.50 | **10.1** | **2** | 99.4975 or 100.4975 | 99.995..100.004 | 0.0050 |
| price 100, sd 0.05 | 0.95 | 8.4 | 1 | 100.4975 | 100.076..100.090 | 0.0042 |
| price 100 random walk, step 0.01 | 0.50 | 1.9 (of its 5,000-row sd) | 3 | 99.50, 100.50, 101.50 | 99.62..101.09 | 0.0050 |
| yield 4.25, sd 0.02 | 0.50 | 1.6 | 2 | 4.2185 or 4.2810 | 4.248..4.251 | 0.0074 |
| index 10,000, sd 5 | 0.50 | 9.6 | 1 | 10047.59 | 9999.5..10000.2 | 0.0048 |
| price 100, sd 0.05, `c + ewm_quantile(x - c)` with `c = x[0]` | 0.50 | **0.004** | 38 | 99.9946..100.0045 | 99.9948..100.0037 | 0.0000 |

So the median of a price near 100 with sd 0.05 is 99.4975 or 100.4975 and nothing between: a
step of 1.0, 20 sd. The documented bound (0.78% relative) holds in every cell, so nothing is
wrong with the sketch; what is wrong is recommending it for "a level ... such as a median"
(`ops.py:990`) without saying the accuracy is relative to the distance from zero. The
by-hand centring recipe works through the public API today and brings the error to 0.004 sd,
which is the emulation of the proposed `center=` option.

Corrections: none to the numbers (the finding's 99.497 / 100.498 are the library's 99.49749 /
100.49751). Note that `rp.ewm_quantile` is a moved alias of `rp.ops.ewm_quantile`
(`polars/__init__.py:160`). The exact alternative for a bounded window, `rolling_quantile`,
exists and is unweighted. Severity High is right.

<a id="run-win-02"></a>
### WIN-02: the documented z-score recipe includes the row

**Verdict: confirmed by run.** Scripts `win_lab_confirm_asleft.py`, `win02_zscore.py`.

Library, a row placed k prior sigmas out (unit steps):

| half-life | cap `sqrt((1-a)/a)` | placed 5 | placed 10 | placed 30 | `closed="left"` on both |
|---|---|---|---|---|---|
| 10 | 3.73 | 2.92 | 3.43 | 3.64 | 5.00 / 10.00 / 30.00 |
| 100 | 11.99 | 4.60 | 7.66 | 11.11 | 5.00 / 10.00 / 30.00 |
| 500 | 26.85 | 4.91 | 9.37 | 20.00 | 5.00 / 10.00 / 30.00 |

A 10-sigma row after a pause of g half-lives (half-life 100): 3.47, 1.46, 0.86, 0.38, 0.04 at
g = 0.1, 0.5, 1, 2, 5. The docstring example's second row prints 0.7071. Every number matches
the finding.

One thing I checked that the reviewer's script did not: it ran with `gap_cap=1e12`, so the
long pauses might be unreachable in practice. They are not. At the docs' own settings
(`ops.py:277`: `half_life="30m"`, `gap_cap="5m"`, 1 s ticks), a row arriving after a pause
just inside the cap reads:

| pause | recipe at 3 sigma | at 5 sigma | at 10 sigma | cap |
|---|---|---|---|---|
| 1 s | 2.99 | 4.98 | 9.81 | 50.9 |
| 10 s | 2.94 | 4.77 | 8.48 | 16.1 |
| 60 s | 2.70 | 3.94 | 5.45 | 6.5 |
| 299 s | 2.00 | 2.43 | **2.72** | 2.86 |

So with the documented example's own clock settings no row after a 5-minute quiet spell can
read above 2.86, whatever it does. `closed="left"` reads 3, 5 and 10 in every cell.

Fair limit on the finding: for the how-to's stated purpose (a coefficient per standard
deviation of the feature) the self-inclusive form is a legitimate scaling, and at the
half-life of 500 rows the validation section uses the effect is 2% to 6%. Severity Medium
(documentation) is right.

<a id="run-win-03"></a>
### WIN-03: backward `ewm_mean` on a held value

**Verdict: confirmed by run, with one number corrected.** Script `win03_held.py`.

Flickering quote (100 for 59 s of each minute, 101 for the last second), half-life 60 s, read
at a tick back to 100. Exact decayed time averages of the path, by hand: looking back 100.0230,
looking ahead 100.0116, plain time average 100.0167.

| library read at the tick back to 100 | value |
|---|---|
| `ewm_mean` (default) | **100.9770** |
| `ewm_mean(closed="left")` | 100.9884 |
| `ewm_mean(x - increment(x))` (the previous-value recipe) | 100.0230 |
| `ewm_mean(reverse=True, window_size=3000)` at default `closed="right"` | **100.0230** |
| same with `closed="left"` or `"both"` | 100.0116 |

Silent 55 s then one tick to 101: library 100.4703 (finding 100.470); the recipe reads 100.0000.

Brownian mid at Poisson ticks, library `ewm_mean` against the path's decayed average T
(numpy recursion), 200,000 ticks:

| ticks per half-life | rms(y - T) / rms(x - T) | slope of (x - y) on (x - T) | finding |
|---|---|---|---|
| 100 | 0.017 | 0.987 | 0.017 / 0.987 |
| 20 | 0.078 | 0.935 | 0.078 / 0.935 |
| 5 | 0.264 | 0.772 | 0.264 / 0.772 |
| 1 | 0.693 | 0.347 | 0.693 / 0.347 |
| 0.3 | 0.922 | 0.091 | 0.922 / 0.091 |

Corrections:
- "the forward operator reads 100.012" is not what the library returns at its defaults. It
  returns **100.023**. The forward window is `(t, t + w]` (`ops.py:58-61`), so the row's own
  value, which stands from `t` to the next tick, is left out; the mean starts at the next tick
  and is normalised by the mass it covers. The finding's 100.012 is the library's value under
  `closed="left"`. "Forward less backward reads -0.97" is -0.954 at defaults and -0.965 with
  `closed="left"` forward. The substance (two operators described as mirrors that read one
  path 0.95 apart on a 1-point flicker) stands.
- This sharpens the finding: at its defaults the forward `ewm_mean` is not the path's forward
  time average either. It omits the interval from the row to the next tick, which on sparse
  ticks is most of the window. A user building "next minute's mean less past minute's mean"
  needs `closed="left"` on the forward operator and the previous-value recipe on the backward
  one.
- The finding lists the recipe `ewm_mean(x - increment(x))` as a lead "not run". It runs,
  is accepted by `with_windows`, and equals the path's decayed average to 3e-10 over 200,000
  rows at every tick rate. That lead is closed: the documentation fix can ship the recipe.

Severity Medium is right.

<a id="run-tree-01"></a>
### TREE-01: the Hoeffding tree classifier splits on pure noise

**Verdict: confirmed by run.** Scripts `tree01_noise.py` (output `tree01_noise.out`),
`tree01_probe.py`.

Code check: `hoeffding_tree_classifier.rs:1735-1747` is as quoted. With a runner-up of
positive merit the arm `(best - s) > eps || eps < tau` applies and `best > eps` is never
tested.

What I ran: `rp.spec.hoeffding_tree_classifier` at defaults, k iid N(0,1) features, a label
drawn independently of them, fed in chunks of 200 rows (the grace period). After each chunk
the state was read with `bank.write_json` and the leaves counted. 200 seeded streams of 16,000
rows per setting.

| setting | streams that split | first split row (min / median / max) | leaves at 16,000 rows, median (max) |
|---|---|---|---|
| defaults, 1 feature | 0 / 200 | none | 1 (1) |
| defaults, 2 features | **200 / 200** | 3400 / 3400 / 3400 | 4 (5) |
| defaults, 5 features | **200 / 200** | 3400 / 3400 / 3400 | 4 (5) |
| 2 features, label 30/70 | 200 / 200 | 3400 / 3400 / 3400 | 4 (5) |
| 2 features, 3 classes | 200 / 200 | 8200 / 8200 / 8200 | 2 (2) |
| 2 features, `split_criterion="gini"` | 200 / 200 | 3400 / 3400 / 3400 | 4 (5) |
| 2 features, `tau=0` | 0 / 200 | none | 1 (1) |
| 2 features, `merit_preprune=False` (river's rule) | 200 / 200 | 3400 / 3400 / 3400 | 6 (7) |

The split is deterministic: it fires at the first attempt after `eps < tau`, row 3,224 for two
classes (first grace boundary 3,400) and row 8,098 for three (`R = log2 3`; first boundary
8,200). The children then split again; four or five leaves by 16,000 rows of noise. So
`merit_preprune=True` delays nothing relative to river's rule on two or more features; it only
grows slightly fewer leaves.

`tau=0` gives 0 of 200, which shows the tie arm alone is responsible and emulates the effect
of the proposed `beats_null && (...)` on noise (the real fix keeps `tau` for ties between
features, which `tau=0` does not).

No correction to the finding. Its threshold table (0 of 200 at 3,200, 200 of 200 at 3,400) is
exactly what the library does. Severity High is right; this is the strongest finding in my set.

<a id="run-tree-02"></a>
### TREE-02: the bandit's `alpha = 1.0` is in the reward's unit

**Verdict: confirmed in part.** Scripts `tree02_bandit_alpha.py` (outputs
`tree02_bandit_alpha_pilot.out`, `tree02_bandit_alpha.out`), `tree02_numpy_copy.py`, `tree02_logged.py`,
`tree02_probe.py`.

Code check: `spec/bandit.rs:150` (`alpha: b.alpha.unwrap_or(1.0)`) as cited.

(a) Closed loop, as the finding simulated it. The library's bandit learns from a logged arm,
so I closed the loop through the API: each round is one `fit_predict` of two rows, the
previous pull with its reward and a probe row with null arm and reward (which recommends and
learns nothing); the probe's recommendation is the next pull. Constant context
(`features=["one"]`, `fit_intercept=False`), `half_life=inf`, rewards `s (mu_a + N(0,1))`,
`mu = (0, 0.2)`. A numpy copy of the documented score ran on the same noise.

| reward unit s | `alpha` | rounds x runs | share of pulls on the worse arm | runs over 40% on the worse arm | pull-by-pull agreement with numpy |
|---|---|---|---|---|---|
| 0.001 | default | 20,000 x 16 | 0.490 | 100% | 1.0000 |
| 0.1 | default | 20,000 x 16 | 0.067 | 0% | 1.0000 |
| 1 | default | 20,000 x 16 | 0.318 | 31.2% (5 of 16) | 1.0000 |
| 10 | default | 20,000 x 16 | 0.188 | 18.8% (3 of 16) | 1.0000 |
| 1000 | default | 20,000 x 16 | 0.313 | 31.2% (5 of 16) | 1.0000 |
| 1 | default, numpy copy only | 20,000 x 200 | 0.142 | 14.0% | (the copy) |
| 10 | default, numpy copy only | 20,000 x 200 | 0.270 | 27.0% | (the copy) |
| 1 | 2 | 3,000 x 6 | 0.029 | 0% | 1.0000 |
| 1000 | 2000 | 3,000 x 6 | 0.029 | 0% | 1.0000 |
| 0.001 | 0.002 | 3,000 x 6 | 0.029 | 0% | 1.0000 |

The library reproduces the documented recursion pull for pull on every run (the library
breaks the first tie toward arm `a`, and the copy does the same), so a numpy copy is a valid
stand-in where the library loop is too slow. Each run either locks on the wrong arm or does
not, so 16 runs fix a lock-in rate only to about 10 points; the 200-run copy (script
`tree02_numpy_copy.py`) gives 14.0% at s = 1 and 27.0% at s = 10, against the finding's 17.5%
and 32.5%: within sampling error of each other (about 2.7 points a cell). The finding's ordering (round-robin
at tiny rewards, best near s = 0.1, wrong-arm lock-in in a sixth to a third of runs from s = 1
up) holds. With `alpha` restated in the reward's unit the pulls are identical at every scale
(0.029 on the worse arm, no lock-in), which is what the proposed `alpha * sigma_hat` would give.

(b) The library's own stated use, a logged stream with the arm logged uniformly (20,000 rows,
three unit-spread features, half-life 2,000), rewards multiplied by s:

| s | right arm recommended, second half | rows whose recommendation differs from s = 1 | with `alpha = s` |
|---|---|---|---|
| 1 | 0.998 | 0 | 0 |
| 0.1, 10, 1000 | 0.998 | 0 | 0 |
| 0.001 | 0.894 | 10.6% | 0 |

Correction: the "locks on the wrong arm in a third of runs" failure needs the user to act on
the recommendations (a closed loop). On a logged stream with informative features and even
logging, only the small-reward end shows (89% against 99.8%), because uniform logging feeds
every arm whatever the score says. The finding should say which use it describes. Severity:
High for closed-loop use, Medium for logged evaluation.

<a id="run-tree-03"></a>
### TREE-03: the regression tree's observer `radius = 0.25`

**Verdict: confirmed in part: the small-scale half.** Script `tree03_radius.py`.

Code check: `hoeffding_tree_regressor.rs:146` and `qo.rs:241-243` as cited.

Scale test: the same target in every run, `y = abs(u0) + 1{u1 > 0.5} + 0.1 noise` (sd 0.765),
features `x = s u`, 30,000 rows, defaults. Tail RMSE over the last 5,000 rows; leaves from
`write_json`.

| feature unit s | default `radius=0.25`: tail RMSE | leaves | `radius = 0.25 s`: tail RMSE | leaves |
|---|---|---|---|---|
| 1e-4 | **0.643** | 3 | 0.125 | 41 |
| 1e-2 | **0.643** | 3 | 0.125 | 41 |
| 0.1 | 0.498 | 13 | 0.125 | 41 |
| 1 | 0.125 | 41 | 0.125 | 41 |
| 10 | 0.120 | 73 | 0.125 | 41 |
| 100 | 0.117 | 80 | 0.125 | 41 |
| 1e4 | 0.116 | 77 | 0.125 | 41 |

Confirmed: below unit spread the tree can cut only at 0, ends with 3 leaves and an error five
to six times the noise, with no warning and no output field that says so. A radius scaled with
the feature gives identical results at every scale (0.125, 41 leaves), so the proposed
`radius_f = c * sd_f` would make the model scale-equivariant.

**Not confirmed: the large-scale half.** The finding says a feature whose spread is far above
8 "overflows the slots, which fold into neighbours", implying harm. Measured, large features
do slightly *better* than unit ones (0.116 to 0.120 against 0.125, 73 to 80 leaves against
41): once the 32 slots fill, the nearest-slot merge acts as a finer, data-placed grid. So the
defect is one-sided. It also follows that `c = 0.25` (which reproduces today's unit-scale
behaviour) is not the best constant; a smaller multiple of the spread does better on this
target. Severity High is fair for features below unit spread (returns, yields). The caveat is
in the builder's docstring, as the finding says.

<a id="run-tree-08"></a>
### TREE-08: half-space trees' score scale and `limits` default

**Verdict: confirmed by run, all three parts.** Script `tree08_hst.py`.

Code check: `hst.rs:467-504` sums `r * 2^depth` at every node on the path, as the finding
says; the builder docstring (`_spec_anomaly.py`, "The update") and
`docs/models/bandits-anomalies.md:85-88` give the terminal node only.

(1) Score scale by height (10 trees, `window_rows=250`, two features in (0, 1), library medians
after the first window):

| height | uniform data: ordinary row | uniform: empty-corner row | clustered (sd 0.03): ordinary | outlier | gap | finding |
|---|---|---|---|---|---|---|
| 4 | 0.796 | 0.862 | 0.185 | 0.907 | 0.723 | 0.770 / 0.198 / 0.941 / 0.743 |
| 8 (default) | 0.982 | 0.986 | 0.546 | 0.993 | 0.447 | 0.979 / 0.392 / 0.992 / 0.600 |
| 12 | 0.999 | 0.999 | 0.793 | 0.9997 | 0.207 | 0.999 / 0.811 / 0.9996 / 0.189 |

Same pattern; the cells differ in the second digit because the trees are different random
draws (the clustered-ordinary cell at height 8 is 0.546 in the library against 0.392 in the
re-implementation). Height 12 needs `max_state_bytes` raised (the default cap refuses it).

(2) The documented formula is not the code's. One tree, height 1, one feature, window 250:
the library's two distinct scores are 0.3200 and 0.3467, which is the path-sum form
`1 - (250 + 2 m) / 750` at child masses 120 and 130. The documented terminal-only form would
read 0.6533 and 0.6800. Confirmed by run, not only by reading.

(3) Default `limits` of (0, 1) on the same clustered data in other units, height 8, no warning
in any case:

| features | ordinary row | outlier | distinct scores after warm-up |
|---|---|---|---|
| inside (0, 1) | 0.546 | 0.993 | 846 |
| times 100 | 0.000 | 0.000 | **1** |
| centred (x - 0.5) | 0.178 | 0.989 | 264 |
| z-scored ((x - 0.5) / 0.03) | **0.951** | **0.880** | 642 |
| centred, with `limits` given | 0.546 | 0.993 | |

**Worse than filed:** the finding says features outside their limits give a constant score.
On z-scored features, the most common preprocessing, the score is not constant; it is
*inverted*: outliers score lower (0.880) than ordinary rows (0.951). A constant is at least
visibly broken. Severity Medium is right; the limits default deserves the emphasis.

<a id="run-cen-01"></a>
### CEN-01: the bandit's `ridge = 1.0` is in feature-squared units

**Verdict: confirmed by run.** Script `cen01_bandit_ridge.py`.

Code check: `bandit.rs:104-105` as cited. The ridge default is at `_spec_bandit.py:27`, not
`:17`.

`rp.spec.bandit` at defaults, arm logged uniformly, half-life 2,000, 20,000 rows, three
features, the same contexts and rewards in every run; only the features' unit changes.

| feature unit s | regret per row | fitted slope / true slope | share recommending arm b | predicted `g s^2/(1 + g s^2)` | with `ridge = s^2`: regret, slope ratio | finding |
|---|---|---|---|---|---|---|
| 1 | 0.0000 | 1.003 | 0.544 | 0.999 | 0.0000, 1.003 | 0.0001 / 0.999 |
| 0.1 | 0.0000 | 0.937 | 0.546 | 0.935 | 0.0000, 1.003 | 0.0002 / 0.935 |
| 0.01 | **0.231** | 0.123 | 0.789 | 0.126 | 0.0000, 1.003 | 0.294 / 0.127 |
| 0.001 | **0.981** | 0.0014 | 1.000 | 0.0014 | 0.0000, 1.003 | 0.993 / 0.0015 |
| 1e-4 | **0.981** | 0.0000 | 1.000 | 0.00001 | 0.0000, 1.003 | 0.993 / 0.0000 |

Always recommending arm b has regret 0.984 on this stream, so from s = 0.001 down the default
is a context-free bandit recommending one arm on every row, with nothing in the output to say
so. The shrinkage formula matches to three digits. Restating the prior in the feature's unit
(`ridge = s^2`) restores the s = 1 result exactly at every scale, which is what a
standardized ridge would do. Severity High is right. Together with TREE-02 the bandit has two
unit-bearing defaults; this one bites in the library's own logged use, TREE-02 mostly in a
closed loop.

<a id="run-cen-02"></a>
### CEN-02: `krls` `gamma = 1/k`

**Verdict: confirmed by run.** Script `cen02_krls.py`.

`rp.spec.krls` at defaults (`emit_n_atoms=True` to read the dictionary), k = 4, 3,000 rows,
`y = sin(2 u0) + u1 u2 + 0.1 noise` (sd 1.235), features `x = s u`.

| feature spread | default `gamma`: atoms | tail RMSE | `gamma = 1/(k var)` from the first 200 rows: atoms | tail RMSE | finding's atoms |
|---|---|---|---|---|---|
| 1e-3 | 1 | 1.304 | 100 | 0.541 | 1 |
| 1e-2 | 3 | 1.304 | 100 | 0.541 | 3 |
| 0.1 | 15 | 1.208 | 100 | 0.541 | 15 |
| 1 | 100 | 0.541 | 100 | 0.541 | 100 |
| 10 | 100 | 1.301 | 100 | 0.541 | 100 |
| 1000 | 100 | 1.304 | 100 | 0.541 | 100 |

The atom counts are the finding's exactly. At both ends the model predicts the mean (RMSE
equal to the target's sd) with no warning and no distinguishing field. The scale-free width
gives the unit-scale result at every scale. Severity Medium is right (the docstring discloses
the presumption).

<a id="run-cen-03"></a>
### CEN-03: `corr.nearest` stops at 100 iterations, silently

**Verdict: confirmed by run.** Scripts `cen03_nearest.py` (the reviewer's generators, output
`cen03_nearest.out`) and `py06_cen03_nearest.py` (my own generators).

Library, `tol=1e-8`; "to tol" used `max_iter=5000`; three seeds a cell:

| input | k | iterations to tol | default returns after | min eig at the default's return | min eig when converged | warnings |
|---|---|---|---|---|---|---|
| pairwise, 60 rows, half missing | 10 | 20 to 24 | same | -1e-8 | | 0 |
| | 30 | 47 to 58 | same | -3e-8 to -7e-8 | | 0 |
| | 60 | 81 to 95 | same | -1e-7 | | 0 |
| | 100 | **128 to 151** | 100 (cap) | **-3.7e-6 to -2.2e-5** | -2e-7 | 0 |
| stressed block 0.9 | 30 | 50 to 66 | same | -5e-8 to -8e-8 | | 0 |
| | 60 | 99 to 103 | 99 or 100 (cap, 2 of 3) | -1.3e-7 to -2.2e-7 | -1.2e-7 to -1.5e-7 | 0 |
| | 100 | **159 to 179** | 100 (cap) | **-3.8e-5 to -1.1e-4** | -2.5e-7 | 0 |

These match the finding (130 to 153 and 151 at k = 100; -5e-6 to -2.8e-5).

Additions from my own generators:
- The threshold depends on the input more than "60 to 100 columns" suggests. Pairwise
  correlations with one common factor converged in 58 iterations at k = 100 and needed 115 at
  k = 200 (the finding could not finish k = 200; it takes 110 s here under load).
- A harder stress (a third of the matrix set to 0.9) needs 184, 292 and 546 iterations at
  k = 60, 100, 200, and the default returns matrices with smallest eigenvalue **-1.3e-4,
  -2.5e-3 and -2.4e-2**. That last one is not "two to four digits short of tol"; it is a
  matrix that is not a correlation matrix in any useful sense, returned with no signal.
- The return is a 3-tuple `(matrix, distance, iters)`; `iters == 100` is the only hint and it
  is also what a run that converged on its 100th step returns, as the finding says.

Severity Medium is right; I would put the convergence flag or warning first, as the finding does.

<a id="run-cen-05"></a>
### CEN-05: thirteen constants are 1 to 24 ulp from the nearest double

**Verdict: confirmed; no result anyone could see moves.** Script `cen05_consts.py`
(mpmath, 60 digits).

| constant | source literal | exact | nearest double | literal minus nearest | relative error |
|---|---|---|---|---|---|
| chi-square(1) 0.90 point, `t_fit.rs:92` `WALD_95` | 2.705543454095404 | 2.70554345409541456707... | 2.7055434540954146 | **-24 ulp** | 3.9e-15 |
| chi-square(1) 0.95 point, `ged/fit.rs:84`, `trusted.rs` | 3.841458820694124 | 3.84145882069412595836... | 3.841458820694126 | -4 ulp | 5.0e-16 |
| chi-square(2) 0.95 point, `-2 ln 0.05` | 5.991464547107979 | 5.99146454710798198687... | 5.991464547107982 | -3 ulp | 4.9e-16 |
| `ndtri(0.95)`, `dcc/fit.rs:218` | 1.6448536269514722 | 1.64485362695147271486... | 1.6448536269514726 | -2 ulp | 3.2e-16 |
| `1/ndtri(0.75)`, `audit.rs:175` | 1.482602218505602 | 1.48260221850560186054... | 1.4826022185056018 | +1 ulp | 1.2e-16 |
| `0.5 ln 2 pi`, `special.rs:36` | ...672_7 | 0.91893853320467274178... | 0.9189385332046728 | -1 ulp | 7.9e-17 |
| `ln 2 pi`, `kalman/innovation.rs:14` | ...345_3 | 1.83787706640934548356... | 1.8378770664093456 | -1 ulp | 7.9e-17 |

All the ulp counts I recomputed (five rather than three) agree with the finding. The two
spellings of `0.5 ln 2 pi` and of `ln 2 pi` do parse to different doubles.

Does any of them move a result? No. The largest, `WALD_95`, is used once, in
`eta^2 > WALD_95 * var` (`t_fit.rs:708`, `:737`): a decision flips only if the Wald ratio
lands inside a relative band of 3.9e-15 at 2.7055, a chance of order 1e-16 per test. The 1-ulp
log-likelihood constants change a log likelihood in its last bit, visible only to a bit-for-bit
comparison between two modules.

Correction to the finding's reading of where the digits come from: it says they "look like
the output of a library quantile function pasted in". That is exactly right and checkable:
`scipy.stats.chi2.ppf(0.9, 1)`, `chi2.ppf(0.95, 1)`, `chi2.ppf(0.95, 2)` and `norm.ppf(0.95)`
in the built copy's environment (scipy 1.18.1) return `2.705543454095404`, `3.841458820694124`,
`5.991464547107979` and `1.6448536269514722`: the four literals, bit for bit. The doc comments
on those constants cite scipy as their source (`t_fit.rs:91`, `trusted.rs:88`). So these are
faithful copies of a reference that is itself a few ulp off. Replacing them with correctly
rounded values is harmless, but any test that asserts equality with scipy's value would then
differ in the last digits; the owner may prefer to keep "equal to scipy" and say so. The
two-spellings point is independent of that and stands. Severity Low is right.

---

### New defects met on the way

- **NEW (strengthens TREE-08):** `half_space_trees` at default `limits` on z-scored features
  scores outliers *below* ordinary rows (0.880 against 0.951), with no warning.
  `python/rheon/_spec_anomaly.py:78-85` documents only the "every row scores the same" case.
  Script `tree08_hst.py`, part 2.
- **NEW (strengthens WIN-03):** the forward `ewm_mean` at its default `closed="right"` leaves
  out the row's own standing value (window `(t, t + w]`, `python/rheon/polars/ops.py:58-61`)
  and normalises by the mass it covers, so on sparse ticks it is the average from the next
  tick on, not from the row. It is documented, so it is a convention and not a bug, but
  `ops.py:59` and `:622` call the forward operator "the mirror" of the backward one, and the two
  read one periodic path 0.95 apart. Script `win03_held.py`.
- **NEW (part of PY-07):** the comment at `python/rheon/gram.py:1920-1921` cites a docstring
  promise of NaN that the docstring does not make for an unconstrained system.
- **NEW (limits PY-02's and PY-01's advice):** a `6h` bandwidth is withheld by the library's
  own gate (`n > 4 (lags + 1)` for Diebold-Mariano; effective degrees of freedom for
  Giacomini-White) whenever n is at most 24h + 4. At n = 250 or 500 with h = 20 the wider
  bandwidth the findings recommend returns null. Any change of advice must carry that limit.
  Scripts `py01_gw.py`, `py02_dm.py`.
- **Minor reference errors in the findings:** CEN-01 cites `_spec_bandit.py:17` for
  `ridge=1.0` (it is `:27`); CEN-03 cites `corr.py:271` for the defaults (they are on `:272`).

### What I did not do

- TREE-02's closed loop through the library has 16 runs a scale (it costs a call a round); the
  lock-in rates at 200 runs come from a numpy copy that agreed with the library pull for pull.
- PY-02: Clark-West and Giacomini-White under fixed-b, and the decayed (`half_life`)
  statistics, were not simulated.
- PY-06 / CEN-03: the weighted (`w=`) path of `corr.nearest` was not exercised.
- TREE-01: only the plain classifier was run; the finding says HAT and ARF carry the same rule
  (`hat/classifier.rs:1257-1264`, `arf/classifier.rs:858-862`), which I did not read or run.
