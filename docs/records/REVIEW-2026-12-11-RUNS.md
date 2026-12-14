<!-- kind: record -->
# Runs Behind the 2026-12-11 Review

*Scope:* What was run on a built copy of `rheon` for [REVIEW-2026-12-11.md](REVIEW-2026-12-11.md), and what each run showed: the build, the lead's three checks with their scripts in full, and the five verifiers' reports, one section per finding run. From [Update of 2026-12-12](#update-of-2026-12-12) on, it holds the runs behind [REVIEW-2026-12-11-UPDATE.md](REVIEW-2026-12-11-UPDATE.md): a second build at `52bab89`, the lead's four checks with their scripts in full, the old build against the new one, the hard rules on the new options, the review's scripts run again under both builds, and each change's own claims put to the test. Its last section, [Update: the cited lines at `2e11f39`](#update-the-cited-lines-at-2e11f39), says that nothing was run on the library at the 26 commits after `52bab89`, and holds the one script that compared the cited lines. The runs at `2e11f39` were made afterwards and are in [REVIEW-2026-12-11-EXTENSION.md](REVIEW-2026-12-11-EXTENSION.md).

*Status:* As written on 2026-12-11; the sections from "Update of 2026-12-12" on were added on 2026-12-12, and nothing above them was changed but these two lines; the last section was added later that day. The verifiers' sections are their own reports. Only their headings, anchors and file paths were changed to fit this record, so a verifier's "I" is that verifier. When this was written nothing here had been acted on. How each finding stands at `2e0494b`, after the owner's later commits, is in [REVIEW-2026-12-11-UPDATE-2-STATUS.md](REVIEW-2026-12-11-UPDATE-2-STATUS.md).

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

## Update of 2026-12-12

Everything from here on was added on 2026-12-12 for [REVIEW-2026-12-11-UPDATE.md](REVIEW-2026-12-11-UPDATE.md), which reviews the 29 commits `main` gained after `47f0246`. The update's reviewers wrote their own reports, as the verifiers above did. Only headings, anchors and file paths were changed to fit this record.

### The second build

- **Commit:** `52bab89570d8f8b5399bb826113c24dac3834b95` on `main`, built beside the build at `47f0246` that the sections above used. Below, "the old build" is the one at `47f0246` and "the new build" the one at `52bab89`. Both report version 2.1.0; a saved state carries schema 73 from the old build and 74 from the new.
- **Build:** the same `maturin develop --profile dev-wheel`, from the lock files at `52bab89`. Against the lock files at `47f0246`, `Cargo.lock` gains only the workspace's own `rheon-testkit` crate and `uv.lock` does not change, so the build ran offline and nothing was fetched.
- **Machine:** the same 4 shared cores, with a load average between 8 and 25 while the reviewers ran. Seeded numbers do not depend on that. Timings and memory peaks do, and each report says where that matters.
- **How the runs were made:** as before, through the public Python API with fixed seeds, from scripts kept outside the checkout. A comparison of the two builds runs one script unchanged under each build's interpreter on the same data.
- **Working files:** `scratch/upd-<area>/`. As with the review's, they are not in the repository.

## Update: the lead's four checks

The lead ran the four new findings listed first in the update with scripts of its own, written without the reviewers' scripts, so that each rests on two independent runs. Each script is printed in full with its output.

<a id="upd-lead-hsp-01"></a>
### HSP-01: a state saved before the upgrade is refused as damaged

`scratch/upd-lead/lead_state.py`. Run with `save` under the old build, then with `load` under the new build.

```python
"""Lead's own check of HSP-01. A state saved by the build at 47f0246 and loaded by the build at
52bab89.   older build: python lead_state.py save      newer build: python lead_state.py load"""
import sys, pickle, warnings
import numpy as np, polars as pl
from rheon import polars as rp

rng = np.random.default_rng(20261212)
n = 500
t = np.cumsum(rng.uniform(0.5, 1.5, n))
df = pl.DataFrame({"t": t, "a": rng.standard_normal(n), "b": rng.standard_normal(n)})
df = df.with_columns(y=0.3 * pl.col("a") - 0.2 * pl.col("b") + pl.Series(rng.standard_normal(n)))
base = dict(targets=["y"], features=["a", "b"], clock="t", half_life=80.0, gap_cap=20.0)
CASES = {
    "clock + embargo + emit_specification": dict(embargo=3.0, emit_specification=True),
    "clock + embargo + emit_breaks": dict(embargo=3.0, emit_breaks=True),
    "clock + embargo + emit_robust_se": dict(embargo=3.0, emit_robust_se=True),
    "control: clock + embargo + emit_calibration": dict(embargo=3.0, emit_calibration=True),
    "control: clock + embargo, no diagnostics": dict(embargo=3.0),
    "control: clock, no embargo, emit_specification": dict(emit_specification=True),
    "control: clock + embargo + horizon_rows=3 + emit_breaks": dict(embargo=3.0, horizon_rows=3, emit_breaks=True),
}
mode = sys.argv[1]
if mode == "save":
    saved = {}
    for name, kw in CASES.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            bank = rp.ModelBank([rp.spec.ewridge("m", **base, **kw)])
            bank.fit_predict(df.head(300))
            blob = bank.save_bytes()
            # the saving build loads its own state and goes on
            again = rp.ModelBank.load_bytes(blob).fit_predict(df.tail(200))
        saved[name] = blob
        print(f"saved   {name}: {len(blob)} bytes; the saving build reloads it and runs {again.height} more rows")
    pickle.dump(saved, open("lead_states.pkl", "wb"))
else:
    saved = pickle.load(open("lead_states.pkl", "rb"))
    for name, blob in saved.items():
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out = rp.ModelBank.load_bytes(blob).fit_predict(df.tail(200))
            print(f"LOADS   {name}: runs {out.height} more rows")
        except Exception as e:
            print(f"REFUSED {name}: {type(e).__name__}: {' '.join(str(e).split())[:420]}")
        # does any spec given at the load take it?
        if "control" not in name:
            for extra in (dict(), dict(horizon_span=0), dict(horizon_span=3.0)):
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        sp = rp.spec.ewridge("m", **base, **CASES[name], **extra)
                        rp.ModelBank.load_bytes(blob, specs=[sp]).fit_predict(df.tail(200))
                    print(f"          with the spec given at the load{' and ' + str(extra) if extra else ''}: loads")
                except TypeError as e:
                    print(f"          (load_bytes takes no spec argument here: {str(e)[:120]})"); break
                except Exception as e:
                    print(f"          with the spec given at the load{' and ' + str(extra) if extra else ''}: refused: {' '.join(str(e).split())[:260]}")
```

Under the old build (`save`):

```text
saved   clock + embargo + emit_specification: 5603 bytes; the saving build reloads it and runs 200 more rows
saved   clock + embargo + emit_breaks: 5618 bytes; the saving build reloads it and runs 200 more rows
saved   clock + embargo + emit_robust_se: 4705 bytes; the saving build reloads it and runs 200 more rows
saved   control: clock + embargo + emit_calibration: 4887 bytes; the saving build reloads it and runs 200 more rows
saved   control: clock + embargo, no diagnostics: 4402 bytes; the saving build reloads it and runs 200 more rows
saved   control: clock, no embargo, emit_specification: 4940 bytes; the saving build reloads it and runs 200 more rows
saved   control: clock + embargo + horizon_rows=3 + emit_breaks: 5752 bytes; the saving build reloads it and runs 200 more rows
```

Under the new build (`load`):

```text
REFUSED clock + embargo + emit_specification: ValueError: state file: spec "m": it is damaged, since its residual diagnostics (the calibration, breaks, robust standard errors, specification tests, tails, influence and feature health this spec switches on) are shaped for other features, lags or levels. Load an undamaged copy of the state file, or rebuild it from its input.
          with the spec given at the load: refused: state file: spec "m": it is damaged, since its residual diagnostics (the calibration, breaks, robust standard errors, specification tests, tails, influence and feature health this spec switches on) are shaped for other features, lags or levels. Load an undamag
          with the spec given at the load and {'horizon_span': 0}: refused: state file: its specs do not match the bank's specs: spec "m" (1 of 1) differs at horizon_span: nothing in the file, 0.0 in the bank. Load the state with the specs it was saved with.
          with the spec given at the load and {'horizon_span': 3.0}: refused: state file: its specs do not match the bank's specs: spec "m" (1 of 1) differs at horizon_span: nothing in the file, 3.0 in the bank. Load the state with the specs it was saved with.
REFUSED clock + embargo + emit_breaks: ValueError: state file: spec "m": it is damaged, since its residual diagnostics (the calibration, breaks, robust standard errors, specification tests, tails, influence and feature health this spec switches on) are shaped for other features, lags or levels. Load an undamaged copy of the state file, or rebuild it from its input.
          with the spec given at the load: refused: state file: spec "m": it is damaged, since its residual diagnostics (the calibration, breaks, robust standard errors, specification tests, tails, influence and feature health this spec switches on) are shaped for other features, lags or levels. Load an undamag
          with the spec given at the load and {'horizon_span': 0}: refused: state file: its specs do not match the bank's specs: spec "m" (1 of 1) differs at horizon_span: nothing in the file, 0.0 in the bank. Load the state with the specs it was saved with.
          with the spec given at the load and {'horizon_span': 3.0}: refused: state file: its specs do not match the bank's specs: spec "m" (1 of 1) differs at horizon_span: nothing in the file, 3.0 in the bank. Load the state with the specs it was saved with.
REFUSED clock + embargo + emit_robust_se: ValueError: state file: spec "m": it is damaged, since its residual diagnostics (the calibration, breaks, robust standard errors, specification tests, tails, influence and feature health this spec switches on) are shaped for other features, lags or levels. Load an undamaged copy of the state file, or rebuild it from its input.
          with the spec given at the load: refused: state file: spec "m": it is damaged, since its residual diagnostics (the calibration, breaks, robust standard errors, specification tests, tails, influence and feature health this spec switches on) are shaped for other features, lags or levels. Load an undamag
          with the spec given at the load and {'horizon_span': 0}: refused: state file: its specs do not match the bank's specs: spec "m" (1 of 1) differs at horizon_span: nothing in the file, 0.0 in the bank. Load the state with the specs it was saved with.
          with the spec given at the load and {'horizon_span': 3.0}: refused: state file: its specs do not match the bank's specs: spec "m" (1 of 1) differs at horizon_span: nothing in the file, 3.0 in the bank. Load the state with the specs it was saved with.
LOADS   control: clock + embargo + emit_calibration: runs 200 more rows
LOADS   control: clock + embargo, no diagnostics: runs 200 more rows
LOADS   control: clock, no embargo, emit_specification: runs 200 more rows
LOADS   control: clock + embargo + horizon_rows=3 + emit_breaks: runs 200 more rows
```

**Reading.** The old build saves seven states, reloads each and runs 200 rows further. The new build refuses the three states of a clocked spec with an `embargo` and one of `emit_specification`, `emit_breaks` and `emit_robust_se`, and calls each damaged. Giving the spec at the load does not help: the same spec is refused in the same words, and the spec with `horizon_span=0` or `horizon_span=3.0` written out is refused because the file holds no `horizon_span`. The four controls load and run on: a diagnostic that keeps no long-run variance (`emit_calibration`), no diagnostics, no `embargo`, and `horizon_rows` given beside the `embargo`. This is HSP-01 as filed.

<a id="upd-lead-hsp-03"></a>
### HSP-03: the clock horizon under a `gap_cap` below twice the horizon

`scratch/upd-lead/lead_gap.py`, new build, run three times: `5 2000`, `10 2000` and `21 2000`.

```python
"""Lead's own check of HSP-03 (newer build). One row a weekday, stamped in days. The target sums
noise over the next H days, so its errors overlap for H days; embargo = H, and horizon_span takes
its default (the embargo). Only gap_cap is varied: 50 (never binds), 3.5 (a weekend is not capped)
and 1.5 (every weekend is capped). Nothing in the stream changes, so each test should reject at
about 5%.   usage: python lead_gap.py H streams"""
import sys, warnings, time
import numpy as np, polars as pl
from rheon import polars as rp

H = int(sys.argv[1]); S = int(sys.argv[2])
days = np.arange(0, 3500); days = days[(days % 7) < 5].astype(float)      # 2,500 weekdays
n = len(days)

def one(seed):
    rng = np.random.default_rng(900_000 + seed)
    daily = rng.standard_normal(int(days[-1]) + H + 2)                    # noise on every calendar day
    c = np.concatenate([[0.0], np.cumsum(daily)])
    d = days.astype(int)
    e = (c[d + H] - c[d]) / np.sqrt(H)                                    # sum of the next H days
    x = np.empty(n); x[0] = rng.standard_normal()
    for i in range(1, n):                                                 # a persistent feature
        rho = 0.97 ** (days[i] - days[i - 1])
        x[i] = rho * x[i - 1] + np.sqrt(1 - rho * rho) * rng.standard_normal()
    return pl.DataFrame({"t": days, "x": x, "y": 1.0 + 2.0 * x + e})

for cap in (50.0, 3.5, 1.5):
    kw = dict(targets=["y"], features=["x"], clock="t", half_life=400.0, gap_cap=cap,
              embargo=float(H), emit_breaks=True, emit_robust_se=True)
    cus, wald, tt, ses, slopes = [], [], [], [], []
    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for s in range(S):
            out = rp.ModelBank([rp.spec.ewridge("m", **kw)], threads=1).fit_predict(one(s)).unnest("m")
            last = out.tail(1).to_dicts()[0]
            cus.append(abs(last["cusum_y"]) > 1.96)
            wald.append(last["break_wald_y"] > 5.991)
            slopes.append(last["coef"][1]); ses.append(last["se_coef_hac"][1])
    slopes = np.array(slopes); ses = np.array(ses)
    tt = np.abs(slopes - 2.0) / ses > 1.96
    print(f"H {H:2d} days, gap_cap {cap:4.1f}: |cusum|>1.96 {100*np.mean(cus):5.1f}%   break_wald past its 5% value {100*np.mean(wald):5.1f}%   "
          f"|t| of the slope by se_coef_hac >1.96 {100*np.mean(tt):5.1f}%   mean se over the slope's spread {ses.mean()/slopes.std():.2f}   "
          f"({S} streams, {time.perf_counter()-t0:.0f} s)", flush=True)
print(f"Monte Carlo standard error at 5%: {100*np.sqrt(0.05*0.95/S):.1f} points")
```

```text
H  5 days, gap_cap 50.0: |cusum|>1.96   8.0%   break_wald past its 5% value   7.2%   |t| of the slope by se_coef_hac >1.96   6.5%   mean se over the slope's spread 0.94   (2000 streams, 33 s)
H  5 days, gap_cap  3.5: |cusum|>1.96   8.0%   break_wald past its 5% value   7.2%   |t| of the slope by se_coef_hac >1.96   6.5%   mean se over the slope's spread 0.94   (2000 streams, 32 s)
H  5 days, gap_cap  1.5: |cusum|>1.96   8.8%   break_wald past its 5% value   8.9%   |t| of the slope by se_coef_hac >1.96   8.2%   mean se over the slope's spread 0.90   (2000 streams, 29 s)
Monte Carlo standard error at 5%: 0.5 points
```

```text
H 10 days, gap_cap 50.0: |cusum|>1.96   8.1%   break_wald past its 5% value   6.2%   |t| of the slope by se_coef_hac >1.96   6.3%   mean se over the slope's spread 0.95   (2000 streams, 33 s)
H 10 days, gap_cap  3.5: |cusum|>1.96   8.1%   break_wald past its 5% value   6.2%   |t| of the slope by se_coef_hac >1.96   6.3%   mean se over the slope's spread 0.95   (2000 streams, 34 s)
H 10 days, gap_cap  1.5: |cusum|>1.96  15.2%   break_wald past its 5% value  17.5%   |t| of the slope by se_coef_hac >1.96  12.8%   mean se over the slope's spread 0.78   (2000 streams, 30 s)
Monte Carlo standard error at 5%: 0.5 points
```

```text
H 21 days, gap_cap 50.0: |cusum|>1.96   7.8%   break_wald past its 5% value   5.3%   |t| of the slope by se_coef_hac >1.96   7.4%   mean se over the slope's spread 0.94   (2000 streams, 33 s)
H 21 days, gap_cap  3.5: |cusum|>1.96   7.8%   break_wald past its 5% value   5.3%   |t| of the slope by se_coef_hac >1.96   7.4%   mean se over the slope's spread 0.94   (2000 streams, 33 s)
H 21 days, gap_cap  1.5: |cusum|>1.96  29.7%   break_wald past its 5% value  37.6%   |t| of the slope by se_coef_hac >1.96  23.7%   mean se over the slope's spread 0.61   (2000 streams, 31 s)
Monte Carlo standard error at 5%: 0.5 points
```

**Reading.** Nothing in these streams changes, so each test should reject on about 5% of them. With no gap capped (`gap_cap` of 50 or 3.5) the three rates are 5.3 to 8.1% at every horizon, which is the taper's shortfall that HSP-04 and FAC-01 describe. With every weekend capped (`gap_cap=1.5`) the rates grow with the horizon: 8.8, 8.9 and 8.2% at 5 days, 15.2, 17.5 and 12.8% at 10 days, and 29.7, 37.6 and 23.7% at 21 days, while the mean `se_coef_hac` falls to 0.90, 0.78 and 0.61 of the slope's true spread. The gap_cap of 3.5 and of 50 give the same streams the same numbers, so the loss comes with the cap and not with the weekend. This is HSP-03 as filed.

<a id="upd-lead-ssp-01"></a>
### SSP-01: `hmm` writes smoothed values twice

`scratch/upd-lead/lead_hmm.py`, new build only, because `smooth_span` does not exist in the old one.

```python
"""Lead's own check of SSP-01 (newer build only: smooth_span does not exist in the older one).
hmm and kalman with smooth_span on a unit clock with one long gap; the first row after the gap
has weight 0 or weight 1. Counts how often each observation's smoothed value is written."""
import warnings, collections
import numpy as np, polars as pl
from rheon import polars as rp

rng = np.random.default_rng(77)
n = 80
t = np.arange(n, dtype=float); t[50:] += 40.0            # one gap of 41 before row 50
x = np.where(rng.random(n) < 0.5, -1.0, 1.0) + 0.3 * rng.standard_normal(n)
y = 0.5 * x + rng.standard_normal(n)

def run(kind, w50, gap_cap, chunk=None):
    w = np.ones(n); w[50] = w50
    df = pl.DataFrame({"t": t, "x": x, "y": y, "w": w})
    if kind == "hmm":
        sp = rp.spec.hmm("s", features=["x"], n_components=2, clock="t", weight="w",
                         gap_cap=gap_cap, smooth_span=4.0, warm_rows=10, precision_prior=1.0, half_life=150.0)
    else:
        sp = rp.spec.kalman("s", targets=["y"], features=["x"], clock="t", weight="w",
                            gap_cap=gap_cap, smooth_span=4.0, half_life=150.0, coef_half_life=50.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bank = rp.ModelBank([sp], threads=1)
        if chunk:
            out = pl.concat([bank.fit_predict(df.slice(i, chunk)) for i in range(0, n, chunk)])
        else:
            out = bank.fit_predict(df)
    out = out.unnest("s")
    col = [c for c in out.columns if c.startswith("smoothed_for")][0]
    lists = out[col].to_list()
    times = collections.Counter(v for l in lists for v in (l or []))
    on_zero = [i for i, l in enumerate(lists) if l and w[i] == 0]
    twice = sorted(k for k, c in times.items() if c > 1)
    return sum(times.values()), len(times), twice, on_zero

for kind in ("hmm", "kalman"):
    for w50 in (1.0, 0.0):
        for cap in (5.0, 1000.0):
            tot, obs, twice, on_zero = run(kind, w50, cap)
            tot7, obs7, twice7, on_zero7 = run(kind, w50, cap, chunk=7)
            same = (tot, obs, twice, on_zero) == (tot7, obs7, twice7, on_zero7)
            print(f"{kind:6s} row 50 weight {w50:.0f}, gap_cap {cap:6.0f}: {tot} values written for {obs} observations; "
                  f"written twice: {twice}; rows of weight 0 carrying values: {on_zero}; chunks of 7 the same: {same}")
```

```text
hmm    row 50 weight 1, gap_cap      5: 66 values written for 66 observations; written twice: []; rows of weight 0 carrying values: []; chunks of 7 the same: True
hmm    row 50 weight 1, gap_cap   1000: 66 values written for 66 observations; written twice: []; rows of weight 0 carrying values: []; chunks of 7 the same: True
hmm    row 50 weight 0, gap_cap      5: 69 values written for 65 observations; written twice: [46.0, 47.0, 48.0, 49.0]; rows of weight 0 carrying values: [50]; chunks of 7 the same: True
hmm    row 50 weight 0, gap_cap   1000: 65 values written for 65 observations; written twice: []; rows of weight 0 carrying values: []; chunks of 7 the same: True
kalman row 50 weight 1, gap_cap      5: 76 values written for 76 observations; written twice: []; rows of weight 0 carrying values: []; chunks of 7 the same: True
kalman row 50 weight 1, gap_cap   1000: 76 values written for 76 observations; written twice: []; rows of weight 0 carrying values: []; chunks of 7 the same: True
kalman row 50 weight 0, gap_cap      5: 75 values written for 75 observations; written twice: []; rows of weight 0 carrying values: []; chunks of 7 the same: True
kalman row 50 weight 0, gap_cap   1000: 75 values written for 75 observations; written twice: []; rows of weight 0 carrying values: []; chunks of 7 the same: True
```

**Reading.** Under `hmm`, when row 50 has weight 0 and follows a gap past `gap_cap`, 69 values are written for 65 observations: the observations stamped 46 to 49 are written twice, and row 50, which has weight 0, carries values. With the gap not capped, or with row 50 at weight 1, each observation is written once. `kalman` writes each observation once in all four settings. The count is the same in chunks of 7, so chunk invariance holds and the doubling is in the values themselves. This is SSP-01 as filed.

<a id="upd-lead-fac-02"></a>
### FAC-02: `break_wald` on a slope under a declared horizon

`scratch/upd-lead/lead_wald.py 600`, under both builds. The first two lines of each output are over 600 streams with no break, the last two over 400 streams with a slope break of 0.5.

```python
"""Lead's own check of FAC-02 (both builds). break_wald on a slope alone (no intercept), on a
feature with no memory, while the target's errors overlap for 5 rows. Share of settled rows past
chi2(1)'s 5% value (3.841), with horizon_rows=5 declared and not declared.
Then a slope break of 0.5 at a known row: share of streams where break_wald passes chi2(1)'s 0.1%
value (10.83) within 200 rows.   usage: python lead_wald.py streams"""
import sys, warnings
import numpy as np, polars as pl
from rheon import polars as rp

S = int(sys.argv[1]); L = 5; HL = 50
n = 26 * HL + 200; settled = slice(20 * HL, n)

def errors(rng, s, n):
    z = rng.standard_normal((s, n + L))
    c = np.cumsum(z, axis=1)
    return (c[:, L:] - c[:, :-L]) / np.sqrt(L)                           # each row sums 5 draws: overlap of 5 rows

def wald(v, x, declared, beta=None, t0=None):
    res = []
    for lo in range(0, v.shape[0], 200):
        names = [f"y{i}" for i in range(lo, min(v.shape[0], lo + 200))]
        cols = {"x": x}
        for i, nm in enumerate(names):
            y = v[lo + i].copy()
            if beta is not None:
                y[t0:] += beta * x[t0:]
            cols[nm] = y
        kw = dict(horizon_rows=L) if declared else {}
        sp = rp.spec.ewridge("m", targets=names, features=["x"], half_life=float("inf"),
                             breaks_half_life=float(HL), min_weight=0.0, emit_breaks=True,
                             fit_intercept=False, **kw)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = rp.ModelBank([sp]).fit_predict(pl.DataFrame(cols)).unnest("m")
        res.append(np.stack([out[f"break_wald_{nm}"].cast(pl.Float64).to_numpy() for nm in names]).astype(float))
    return np.concatenate(res)

rng = np.random.default_rng(4242)
x = rng.standard_normal(n); v = errors(rng, S, n)
for declared in (True, False):
    w = wald(v, x, declared)[:, settled]; ok = np.isfinite(w)
    print(f"no break, horizon_rows={'5' if declared else 'not given'}: break_wald past 3.841 on {100*np.mean(w[ok] > 3.841):6.2f}% of settled rows (nominal 5%)", flush=True)
t0 = 20 * HL; n2 = t0 + 200
x2 = rng.standard_normal(n2); v2 = errors(rng, min(S, 400), n2)
for declared in (True, False):
    w = np.nan_to_num(wald(v2, x2, declared, beta=0.5, t0=t0)[:, t0:], nan=0.0)
    print(f"slope break of 0.5, horizon_rows={'5' if declared else 'not given'}: found (past 10.83 within 200 rows) in {100*np.mean((w > 10.83).any(axis=1)):5.1f}% of streams", flush=True)
```

Old build:

```text
no break, horizon_rows=5: break_wald past 3.841 on   0.03% of settled rows (nominal 5%)
no break, horizon_rows=not given: break_wald past 3.841 on   3.83% of settled rows (nominal 5%)
slope break of 0.5, horizon_rows=5: found (past 10.83 within 200 rows) in  40.5% of streams
slope break of 0.5, horizon_rows=not given: found (past 10.83 within 200 rows) in 100.0% of streams
```

New build:

```text
no break, horizon_rows=5: break_wald past 3.841 on   0.00% of settled rows (nominal 5%)
no break, horizon_rows=not given: break_wald past 3.841 on   3.83% of settled rows (nominal 5%)
slope break of 0.5, horizon_rows=5: found (past 10.83 within 200 rows) in   5.8% of streams
slope break of 0.5, horizon_rows=not given: found (past 10.83 within 200 rows) in 100.0% of streams
```

**Reading.** The feature has no memory, so the overlap in the errors does not inflate the slope's variance, and the test without a declared horizon is close to its level (3.83% where 5% is nominal). With `horizon_rows=5` declared, the test passes its 5% value on 0.00% of settled rows on the new build and 0.03% on the old, and a slope break of 0.5 that the undeclared test finds in every stream is found in 5.8% of streams on the new build and 40.5% on the old. This is FAC-02 as filed, and it is worse at `52bab89` than at `47f0246`.

<a id="upd-invariants"></a>
## Update: the old build against the new, and the hard rules on the new options

The report of the update's sixth reviewer. Its three findings are in the update's record under [INV](REVIEW-2026-12-11-UPDATE.md#area-inv).

This part of the update reads no code for its own sake. It runs the build at `47f0246` ("old") and
the build at `52bab89` ("new") side by side on the same data and compares every output field bit
for bit, then holds the new build to the repository's hard rules on the options the 29 commits
added. Both builds are the `dev-wheel` profile on 4 shared cores. Every script named below is in
the scratch folder `scratch/upd-invariants/`; outputs of the runs are under its `out/`.

### Part A. Old build against new build

Scripts: `catalog.py`, `newopts.py`, `mkdata.py`, `mkdata2.py`, `dump.py`, `diffbuilds.py`,
`statediff.py`, `mp.py`, `vutil.py`, `a_cap.py`, `a_cap2.py`, `a_cap3.py`.

**Outputs.** 947 cases ran under both builds on the same frames in the same chunks of 257 rows:
15,081 leaf fields, 2,272,800 rows, every field compared bit for bit (`out/diffbuilds_all.txt`).

| what differs | case x field pairs | sorted as |
|---|---:|---|
| `studentized_*`, `cusum_*`, `cusum_sq_*` under `emit_breaks` | 1,120 | the changelog says it moves |
| `break_wald_*`, only under a horizon (`horizon_rows`, a row or clocked `embargo`) | 220 | the changelog says it moves |
| `breusch_pagan_*`, `ramsey_reset_*`, `ljung_box_*` on a clocked spec with `embargo` and no `horizon_rows` | 239 | the changelog says it moves |
| `se_coef_hac`, a field only the new build writes, same class of spec | 42 | the changelog says it appears |
| anything else | 0 | unannounced |

- No unannounced difference in any field of any case. `break_wald` did not move in any case
  without a horizon; the calibration fields did not move anywhere; no field of a spec without
  `emit_breaks` and without a clocked `embargo` moved.
- Eight cases look different only because the new build refuses `emit_arch_lm` and `emit_white`
  under a clocked `embargo` (announced), so the test's builder left the two keys out there.
- Refusals: no other spec is refused by one build and built by the other. Warnings: the old
  build's warnings that a diagnostic cannot read the horizon from a clocked `embargo` are gone
  (`emit_breaks` in 90 cases, `emit_specification` in 70, `emit_robust_se` in 40, `emit_white`
  and `emit_arch_lm` in 8 each); the new build adds a notice that `ljung_box` is null under a
  horizon on the clock (70 cases) and a warning that the diagnostics have no horizon under
  `label_clock` without an `embargo` (31 cases).

**Saved states** (`out/statediff_all.txt`; 1,878 state files, one mid-stream and one at the end
of each of the 939 cases whose spec dictionary is the same in both builds).

- Schema: `version` 73 in the old build's files, 74 in the new build's, and the same step in
  every model's own `schema_version`.
- Specs with no `emit_breaks` and no horizon reader on a clocked `embargo`: 1,002 files, every
  one the same length, differing only in those schema numbers and the checksum. "No state byte
  moves" holds for them apart from the numbers.
- `emit_breaks`, no clocked `embargo`: 518 files, 502 differ beyond the schema numbers: the
  sums' values (`z1`, `z2`, `z4`, `w4`, `s1`, `s2`), one more number a slot (`z2s`), and under
  `horizon_rows` the old lag products and rings (`p1`, `p2`, `g1`, `ring1`, `ring2`, `pz`,
  `ringz`, `gz`) replaced by the factor's (`fw`, `fs`, `fring`, `zz`). 0 to 1,504 bytes larger.
  The other 16 are `kalman` and `lasso` cases whose breaks fields are still null at that row.
- Clocked `embargo` with `emit_breaks`: 180 files, all differ (423 to 65,859 bytes larger: the
  factor's sums, the clock rings, the specification's two new sums, the sandwich's buckets, and
  the calibration ring's share of the cap, 87,381 down to 29,127 bytes).
- Clocked `embargo`, no `emit_breaks`, with another diagnostic that reads the horizon: 178
  files, 96 differ beyond the schema numbers (the specification's sums and the sandwich's
  buckets, up to 33,309 bytes larger), the other 82 only in the numbers.

**One change in behaviour the changelog states in a clause, measured** (`a_cap.py`, `a_cap2.py`):
the new clock rings share `max_state_bytes`. On a unit clock with two features and the four
diagnostics on (calibration, breaks, specification, robust standard errors), the old build ran
an `embargo` of 800 rows (state 259,907 bytes) and refused nothing up to 1,600. The new build
warns at an `embargo` of 400 (state 243,322 bytes) and refuses the chunk at 800 at the default
cap; with `max_state_bytes` of 1 MiB it runs (474,543 bytes). With calibration alone the two
builds behave alike. The texts of the new warning and refusal carry two wrong figures (INV-02).

### Part B. The invariants at the new build

Scripts: `dump.py`, `cmpdumps.py`, `b_causal.py`, `b_zero.py`, `b_groups.py`, `b_extra.py`,
`b_grow.py`, `b_once.py` to `b_once6.py`, `g_glm.py` to `g_glm6.py`.

**Chunk invariance** (reference: chunks of 257 rows, one thread). Coefficient-carrying fields
are compared only on the specs that pin them to every row (`coef_every=0`), since without a
schedule they ride on a chunk's last row by design.

| against | cases | rows | leaf fields | differences | end-state bytes |
|---|---:|---:|---:|---:|---|
| chunks of 7 | 999 | 2,350,800 | 14,778 | 0 | identical in 999 |
| one chunk | 999 | 2,350,800 | 14,778 | 0 | identical in 999 |
| one row per chunk (the new-option and touched-model cases, and the matrix cases with breaks, specification, robust standard errors or every diagnostic under a clocked `embargo`, `horizon_rows` or a label clock) | 310 | 697,200 | 5,612 | 0 | identical in 310, mid-stream too |
| 3 threads, chunks of 61 | 181 | 387,600 | 2,227 | 0 | identical in 181 |
| lazy frame, `chunk_size=97` | 146 | 303,600 | 2,008 | 0 | not saved |
| save and load at every 13-row chunk | 310 | 697,200 | 5,612 | 0 | identical in 310 |

The 13-row save-and-load run cuts inside every horizon ring, every `robust_se_span` bucket and
every `smooth_span` span of the 52 new-option cases; the smoothed list fields are among the
fields compared.

**No look-ahead** (`b_causal.py`, 52 new-option specs on 1,500 rows, `out/b_causal.txt`). A
single target shifted on 6 rows moves no field before the first row that may have learned it
(the learn row is worked out from the clock, the `embargo` and the group);
every target not yet known at rows 500, 950 and 1,250 replaced moves no field at or before the
cut; under `smooth_span`, changing the carrier row's own features and weight leaves every
`smoothed_*` value at or before it unmoved (456 field checks on 6 to 18 carriers a spec, 15
specs). All 52 pass. Three controls that state a longer embargo, or a group, than the spec has
fail as they must.

**Rows of weight 0** (`b_zero.py`). The same stream with and without its rows of weight 0,
every field on the rows of weight above 0 bit for bit: 52 new-option specs (66,300 rows, 553
fields, the smoothed lists included) and 209 weighted specs of the catalogue (475,794 rows,
2,999 fields). No difference. The new long-run factor and the clock rings hold this to the
bit, not only to the `1e-12` the owner's own tests ask.

**Smoothed fields written once** (`b_once.py`, `b_once6.py`; the 15 `smooth_span` specs, 17
stamp fields, 1,500 rows). Under `kalman` (10 specs, 12 fields, 1,266 to 1,499 values each) no
stamp is written more often than it has rows of weight above 0 in its group, no row of weight 0
carries a value, every carrier is at least the span past the row it is for, and each group's
stamps come in order. Under `hmm` the same holds in four of the five specs, where a carrier
closer than the span is the documented write at a break; the fifth, with a weight column and
groups, fails after a gap past `gap_cap` (INV-03).

**fit, predict and the smoother's pending values** (`b_extra.py`, `b_grow.py`; 37 specs with a
ring or a span). `predict()` leaves the saved state byte-identical and writes no smoothed
value (15 `smooth_span` specs, 200 scored rows each); `fit()` and `fit_predict()` of the same
rows leave the same state bytes and the same next chunk, so no closed value waits in the model
for an output row. The state stays bounded: over 300, 600 and 1,200 rows 34 specs do not grow
by half, and the three grouped ones that do level off (the largest, a grouped `quantile` with
`emit_breaks` under `horizon_span`, peaks near 90,000 bytes while its groups warm up and holds
at 37,052 bytes from 6,000 to 9,000 rows).

**Many small groups on several threads** (`b_groups.py`; 1,500 groups of 3 to 40 rows, 33,205
rows, 27 specs; then 4,000 groups, 86,888 rows, 7 specs with `emit_breaks` under a horizon, all
diagnostics, `kalman` and `hmm` under `smooth_span`, two specs in one bank). Groups differ in
level by tens, in scale by `exp(N(0, 2))`, in NaN pattern and in weights, so one group's value
in another's output would show. For every spec: 2, 3, 4 and 8 threads against 1; the same call
five times at 4 threads; chunks of 1,000 at 4 threads and of 137 at 3; the saved state at 1 and
at 4 threads; the groups fed in another order; 60 groups each run alone. All bit for bit, state
bytes identical, under the new build, and under the old build for the specs it can build (for
the spec with a pooled parent the other group order is refused, since the shared clock then
steps back, and the lone-group run does not apply). One spec, a `glm`, differs between group
orders in both builds, by a documented rule, not a leak (see "Leads not confirmed").

### Part C. Saved state across the two builds

Scripts: `crossload.py`, `c_refused.py`, `c_refused_models.py`, `c_old_clocked.py`,
`c_old_clocked2.py`, `c_cross_detail.py`, `c_corrupt.py`, `xxh3.py`.

**Old state, new build** (`out/crossload_old_new.txt`): 947 states saved by the old build at
row 1,285 (771 on the shorter frame), loaded by the new build with no spec given, continued in
the same chunks, compared with the new build's own uninterrupted stream.

| class | states | result |
|---|---:|---|
| no `emit_breaks`, loads | 542 | all 542 continue bit for bit (893,115 rows continued in all classes, 11,880 fields) |
| `emit_breaks`, no horizon, loads | 126 | 114 differ, in `cusum_*` and `cusum_sq_*` only; `studentized_*` and `break_wald_*` are bit for bit from the first row; no null appears. The other 12 had no breaks value yet at the save |
| `emit_breaks` under `horizon_rows` or a row `embargo`, loads | 133 | 113 differ, in `cusum_*`, `cusum_sq_*`, `break_wald_*`; `studentized_*` bit for bit; nulls only in the resumed run on the first rows (below). The other 20 continue bit for bit |
| clocked `embargo`, no `horizon_rows`, with `emit_breaks`, `emit_specification` or `emit_robust_se` | 138 | **refused as "damaged"** (INV-01) |
| clocked `embargo` with `emit_arch_lm` or `emit_white` | 8 | refused by the spec rule, with a remedy the load does not take (INV-01) |

How large and how long, where the changelog says "nothing restarts ... the old terms fade at
the breaks' memory" (`out/c_cross_detail.txt`; the model's half-life is 60 in most
cases; "default" is the breaks memory a spec gets when it sets none):

| class, field | breaks memory | largest difference | median of the cases' largest | last row after the load still off by more than 0.05 (median, largest) |
|---|---|---:|---:|---|
| no horizon, `cusum` | 20 | 0.875 | 0.011 | none, 336 |
| no horizon, `cusum` | default | 1.19 | 0.013 | none, 1,114 |
| no horizon, `cusum_sq` | default | 10.6 | 0.16 | 106, 1,114 |
| no horizon, `cusum_sq` | 20 | 1.86 | 0.30 | 177, 818 |
| no horizon, `cusum`, `cusum_sq` | `inf` | 1.25, 2.13 | 0.14, 0.23 | never fades in 1,115 rows |
| horizon, `cusum` | default | 2.57 | 0.63 | 315, 1,060 |
| horizon, `cusum_sq` | default | 2.56 | 0.67 | 188, 980 |
| horizon, `break_wald` | default | 3.67 | 1.03 | 426, 1,114 |

The stream ends 1,115 rows after the load, so "1,114" means "to the end". The 10.6 is a `holt`
fit whose `cusum_sq` reads -6.7 in the new build's stream and -17.4 in the resumed run on a row
within ten of the load. On a count target under a horizon `break_wald` differs by up to 4.79.
Under a breaks memory of `inf` the old terms never fade, which follows from the entry's own
words and is worth a sentence in it. Rows where exactly one of the two runs is past 3 in size:
up to 189 for `cusum_sq` with no horizon (median 0), up to 90 for `cusum_sq` and 70 for
`break_wald` under one (medians 0 and 8).

Under a horizon the three fields read null in the resumed run only on the first rows after the
load: `cusum_sq` and `break_wald` on up to 8 rows (the last 9 rows after the load), `cusum` on
up to 14 (the last 16 rows after). Never null where the stream has a value later than that.

**New state, old build** (`out/crossload_new_old.txt`): all 947 refused, one message: "state
file: it was written by a newer version of rheon than this one reads. Upgrade rheon to load it."

**New state, new build** (`out/crossload_new_new.txt`): 999 states resumed mid-stream (the 52
new-option cases among them, the cut inside their rings and spans), 1,067,085 rows continued,
15,745 fields, all bit for bit; and the save-and-load-every-13-rows run of Part B.

**Corrupted new-build states** (`c_corrupt.py`; six specs: `emit_breaks` under `horizon_rows`,
under a clocked `embargo` on `ewridge` and on `quantile`, all ring diagnostics under
`horizon_span` and `robust_se_span`, `kalman` and `hmm` under `smooth_span`; states of 4,963
to 25,526 bytes). With the checksum left as written: every truncation (67,022) and three flips of every byte (201,066), one byte
appended, an empty file, zeros and a doubled file: all refused, with the checksum's or the
file-kind message. With the checksum computed again over the changed bytes, so the decoders
under it are reached: 200,922 single-byte changes, each in a child process with a memory cap
and an alarm, each load followed by a chunk. No child died, none hung (slowest attempt
0.011 s), no panic text: 73,228 refused with a "state file ... damaged" message that names the
part, 361 refused by the spec's own rule (the byte was in the saved spec), 127,276 loaded and
continued (a changed number cannot be told from a real one), and 57 loaded and then refused
the next chunk with an ordinary message (25 a column name, 30 a clock stamp that steps back,
2 the observations the `hmm` smoother holds).

### Part D. Memory and speed

Scripts: `d_mem.py`, `d_time.py`. Dev-wheel build, 4 shared cores, load average 1.0 to 1.3
during these runs.

**Resident memory, 100,000 groups of a five-feature grouped `ewridge`, 20 rows each** (resident
set after the fit less before the bank was made; repeated runs a build, at 1 and 2 threads):

| build | bank's share of resident memory | bytes a group | peak |
|---|---:|---:|---:|
| old | 1,437 to 1,499 MiB | 15,071 to 15,723 | 1,968 to 2,018 MiB |
| new | 925 to 933 MiB | 9,696 to 9,784 | 1,415 to 1,419 MiB |

35 to 38% less. The claim of about 35% holds. `total_bytes()` reads 132,600,000 and the state
file is 302 MiB under both builds: neither number sees the change.

**Rows per second, 200,000 rows, one thread** (two sessions, 9 and 20 timed runs a build, the
builds alternated; each session's median, the range over both in brackets):

| spec | old | new | new / old |
|---|---:|---:|---:|
| `ewridge`, 5 features, row clock | 1,224k to 1,253k (899k-1,350k) | 1,170k to 1,334k (750k-1,415k) | 0.93 to 1.09: not resolved |
| `ewridge`, 5 features, clock, `embargo` 5 | 719k to 730k (562k-838k) | 666k to 749k (477k-852k) | 0.93 to 1.03: not resolved |
| `ewridge`, 5 features, 1,000 groups | 556k to 579k (417k-642k) | 533k to 628k (383k-668k) | 0.96 to 1.08: not resolved |
| `kalman`, 5 features | 1,354k (1,040k-1,479k) | 1,458k (1,142k-1,520k) | 1.08: not resolved |
| `rls`, 5 features | 1,985k (1,714k-2,166k) | 2,026k (1,307k-2,179k) | 1.02 |
| `ewridge`, 2 features, `emit_breaks` | 382k (296k-431k) | 316k (263k-354k) | 0.83 |
| `ewridge`, 2 features, `emit_breaks`, `horizon_rows=5` | 402k to 417k (301k-441k) | 239k to 240k (208k-265k) | 0.57 to 0.60 |

The specs whose outputs did not move show no change in speed that these runs can resolve. With
`emit_breaks` a row costs about 0.54 microseconds more (2.62 to 3.16), 0.83 times the rows a
second where the entry's 840 to 1,050 ns gives 0.80. Under `horizon_rows=5` it costs about 1.7
microseconds more (2.40 to 2.49, then 4.16 to 4.18), a larger step in proportion than the
entry's 952 to 1,315 ns (0.72) on another machine and profile.

<a id="upd-status"></a>
## Update: the review's findings re-run under both builds

The reports of the two reviewers who took the review's 99 findings and 10 run items. Each row of their tables is now the "At `52bab89`" line of its finding in [REVIEW-2026-12-11.md](REVIEW-2026-12-11.md), so the tables are not repeated here. What follows is the rest of the two reports.

### First half: EWR, LIN, GAP, STR, BANK, GAP2, TIME, TS and RUN-01 to RUN-10

Areas EWR, LIN, GAP, STR, BANK, GAP2, TIME, TS and RUN-01 to RUN-10: 50 items.
Reviewed commit `47f0246` (the old build) against the newest main `52bab89` (the new build),
29 commits later. Checked on 2026-12-12.

#### Result

| status | count |
|---|---|
| stands | 50 |
| stands, changed in size | 0 |
| partly fixed | 0 |
| fixed | 0 |
| worse | 0 |
| cannot tell | 0 |

Every script that carries one of these findings prints the same numbers on both builds. Of 73
pairs of outputs compared, 49 are identical byte for byte. The other 24 differ only in wall
times, load averages, the order of an unordered list of counts, a printed object address, the
column a Polars error message names, or (four scripts) quantities that depend on the machine's
load: peak memory, CPU share by thread, and seconds. None of the 29 commits changed a number a
finding rests on. Four findings in this half now also cover code that did not exist at the
reviewed commit; they are listed under "Stands, and the new code has the same property".

#### How this was checked

- Each earlier verification script was run unchanged, by its full path, under both
  interpreters, from a working folder of this check (`scratch/upd-status-a/old/` and
  `scratch/upd-status-a/new/`). Outputs are `scratch/upd-status-a/<tag>.old.out` and `<tag>.new.out`; the
  runner is `scratch/upd-status-a/run.sh`, the batches `batch1.sh` to `batch7.sh`, and `runs.log`
  holds every return code and duration. Most scripts ran with two Polars and two Rayon
  threads; the BANK-01 and BANK-03 scripts ran without that limit, as in the earlier record.
- Both builds use the same profile and the same locked packages. The machine has 4 shared
  cores and its load average was 8 to 25 throughout, so times are not comparable with the
  earlier record's and only roughly comparable between the two builds.
- For findings that were read and not run, the cited code was read at `52bab89` and compared
  with `git diff 47f0246 52bab89 -- <path>`. "Unchanged" below means that diff is empty.
- Line numbers were mapped with `scratch/upd-status-a/linemap.py` (the hunks of `git diff -U0`), and the
  mapped anchors were read at `52bab89`.
- Four small scripts were added where no earlier script existed or new code sat beside a
  finding: `scratch/upd-status-a/run07_gate.py`, `lin03_span.py`, `gap205_new_fields.py`, and a trace
  of `save_steps.py` (`gap2_save_strace.old.txt`, `gap2_save_strace.new.txt`).

#### Items whose status is not plain `stands`

None.

#### Stands, and the new code has the same property

These four keep the status `stands`. The commits after `47f0246` added a second path beside
each, and the finding holds on the new path too.

##### LIN-03, on the clock horizon

With a clock column the horizon is now a span of the clock, `horizon_span`, which defaults to
`embargo`, and the robust standard error reads a Bartlett kernel in time at a bandwidth of
twice that span (`docs/DIAGNOSTICS.md:442`, and the section at `:473`). The lag form the finding measured is
unchanged (`sandwich.rs:1358`) and still used under `horizon_rows`. On the finding's own case
(4,000 rows, horizon 10, feature AR(1) 0.98, 200 streams, `scratch/upd-status-a/lin03_span.py`, new
build only):

| setting | `se_coef_hac` over the true spread |
|---|---|
| `horizon_rows=10` (lags) | 0.916 |
| `horizon_span=10` (kernel in time, bandwidth 20) | 0.912 |
| `horizon_span=20` | 0.955 |

The under-read of 8 to 9% is the same on both forms, as it should be: both are Bartlett
weights that end at twice the horizon.

##### LIN-02, with the clock-lag part of the meat

`covariance_with_meat` gained an additive part for the kernel in time
(`sandwich.rs:1316-1397`, nine lines inserted at `:1371-1379`). The bread is still the Gram
without the ridge (`fold_bread`, `:1178`), so the finding applies to `se_coef_hac` on the
clock as it does to the lag form. Read, not run on the clock path.

##### TS-03, in the span form of the smoother

`smooth_span` adds a second form of the smoother (`kalman/smooth/span.rs`). When a row closes
a span it walks every open slot once (`span.rs:284-304`, `pass_one` over
`ring.slots.iter().enumerate().rev()`), so its cost per closing row grows with the number of
observations inside the span, the same shape the finding describes for the lag. The lag form
is untouched apart from one guard (`kalman/smooth.rs:1026-1029`). Read, not timed.

##### GAP2-05, in the three new duration fields

`scratch/upd-status-a/gap205_new_fields.py`, new build only. Zero where it has no meaning, negatives,
NaN and infinity are refused with worded messages. Magnitude is not tested, as in the finding:

| accepted | result |
|---|---|
| `horizon_span` or `robust_se_span` of 1e-300 or 1e300 | no message |
| `horizon_span="1ns"` on a `Datetime("us")` clock | no message; `gap_cap="1ns"` on the same clock is refused as below the clock's resolution |
| `kalman(smooth_span=1e-300)` | no message; a smoothed value on 599 of 600 rows, each from a span that can hold no later row |
| `kalman(smooth_span=1e300)` | no smoothed value is ever emitted; the only word is the state-size warning once the held rows pass half of `max_state_bytes` |

#### Other things seen while checking

- STR-04 cites `Breaks::studentized` as the place that already holds the recursive residual's
  spread. That function changed meaning: it now returns a normal score through Student's t at
  the spread's Kish size, from the first row with a spread (`breaks.rs:386-397`), where it
  returned `v / s` after 10 Kish rows. The spread itself (`vq / v1`) is still there, the fold
  that feeds `sigma` (`stream.rs:5085-5122`) is unchanged, and the script's numbers are
  identical, so the finding and its proposed source for the fix both stand.
- STR-05: the specification tests still take `row.resid` and the tails still take the
  recursive residual (`checks.rs:1290-1313` against `:1283-1288`), and the guide's sentence at
  `docs/DIAGNOSTICS.md:113` is unchanged.
- BANK-04: `fill_defaults` still makes the same three settings canonical
  (`spec.rs:3214-3241`). The new commits add defaults that are resolved from the code
  (`horizon_span` from `embargo`, for one), which is the second half of the finding; that
  half is still untested by run, as it needs a state file written by one build and read by
  another.
- LIN-06: the mechanical comparison of line ranges marked this finding as touched because
  `:1087-1094` was read as a range of `stream.rs`. It is a range of `rls.rs`, which is
  unchanged.
- BANK-03: peak memory moves by several hundred MiB from run to run on one build (797 to
  1,019 MiB at `chunk_size=10000`), so the earlier record's single figures (1,413 and 654 MiB)
  are within the spread seen here and not a difference between builds.
- BANK-01, GAP2-02, RUN-06: the time or share figures depend on the machine's load. They
  agree between builds within that noise; none is a like-for-like timing.

#### Scripts not run, or run in part

- `time02_read_infl.py` (TIME-02): stopped at 240 s on both builds after the first of its six
  cases, as in the earlier record, where it also ran past two minutes. The lines it printed
  are identical on both builds. `time02_fwer.py` and `time02_pair_mc.py` ran in full.
- `bank03_run.py` at 1,000 columns (BANK-03): not run. It peaks near 3 GiB and needs 2.4 GiB
  of input on a machine that other reviewers were using. The 500-column case was run three times a
  build. The input was written with the earlier `bank03_make.py 500 300000` and removed
  afterwards; the same command recreates it.
- `bank01_par.py` (BANK-01): not run. It only asks whether the pool runs in parallel on this
  machine, which `bank01_gram.py`'s per-thread shares already show.
- `gil_test.py` (GAP2-02): ends with a script error on both builds, at its last step, where it
  feeds one bank the same rows a second time and the bank refuses the clock stepping back. All
  five measurement lines are printed before that, on both builds.
- `save_steps.py` (GAP2-03): its evidence is the order of system calls, not its output, so it
  was run under a trace filtered to `fsync`, `fdatasync`, `rename` and `write`.
- The first reviewers' own scripts for these areas (the models and derivations in numpy that
  do not import the library, and their first runs on the library) were not run again. The
  verifiers' scripts used here test the same claims on the built library, and a script that
  does not import the library cannot differ between builds.
- The second half of BANK-04 and the lost time of BANK-01 remain untested, for the reasons the
  earlier record gives.

### Second half: GLM, VOL, COV, REG, TREE, WIN, PY, PERF and CEN

Scope: GLM-01..05, VOL-01..06, COV-01..05, REG-01..06, TREE-01..13, WIN-01..03, PY-01..10,
PERF-01..06, CEN-01..05 (59 items). Reviewed revision 47f0246 ("old"), newest main 52bab89
("new"), 29 commits apart. Both were built with the same profile and both report version 2.1.0.

#### Result in one paragraph

58 of the 59 stand unchanged and one stands with a changed size (CEN-05: one more copy of a
constant spelled 1 ulp low). None is fixed, partly fixed or worse. The scripts of the first
review's verifiers that belong to these items and call the library were run unchanged under both
builds (all but one wall-time script; one more was stopped at nine minutes; four were run at a
smaller size, listed at the end): 63 output pairs, in which every number that carries a finding is the same to the last
printed digit. The only differences between the two builds' outputs are elapsed-time text, the
wall-time columns of the two timing scripts, the saved state's version number (73 against 74), and
two builder signatures outside this half (`hmm` and `kalman` gained `smooth_span`). This is what
the code says too: of the files these 59 findings cite, the 29 commits changed only
`hoeffding_tree_regressor.rs` (a read-path refactor, cited lines untouched), `ewridge.rs`,
`checks.rs`, `stream.rs`, `spec.rs`, `stream/build.rs`, `stream/model_cfgs.rs`, `lib.rs`,
`special.rs`, `_spec.py`, `_spec_regimes.py`, `budgets.toml`, the manifests and
`docs/DIAGNOSTICS.md` (besides the change log, the plan record and the API listing, which grow
with every commit), and in each the cited code moved without changing.

#### How this was checked

- Run: each script was started by its full path, unchanged, once under each build, from an empty
  working folder, with two threads. A script named below without a folder is in the scratch folder
  `scratch/upd-status-b/`; outputs are `<name>.old.out` and `<name>.new.out` there, the list of runs with
  exit codes and seconds is `runs.log`, the list of scripts and arguments is `manifest.txt`,
  and `cmp.sh` compares every pair after removing elapsed-time text. "identical" below means equal
  byte for byte after that.
- Read: for a finding the first review derived or re-implemented without the library, the cited
  files were compared between the two revisions (`git diff 47f0246 52bab89 -- <path>`). "file
  unchanged" means the diff is empty.
- The machine was shared and heavily loaded for the first half of the runs (load average 10 to 24
  on 4 cores). Seeded numbers do not depend on that. The two timing scripts were run again on both
  builds back to back once the load had fallen to 2 to 3, and those are the figures quoted.

#### Items whose status is not plain `stands`

<a id="upd-cen-05"></a>
##### CEN-05: stands, changed in size (3 low copies of one constant, now 4)

- What the finding says: thirteen constants are not the nearest double to the value they name,
  and two constants are written as two different doubles in different files. One of the two is
  half the log of two pi, 0.918938533204672741...; the nearest double prints as
  `0.918_938_533_204_672_8`, and `0.918_938_533_204_672_7` is the next double below it (error
  7.2e-17 against 3.9e-17).
- At 47f0246 the low spelling was in three places outside tests:
  `crates/rheon-core/src/special.rs:36`, `hoeffding_tree_classifier/observer.rs:13`,
  `dist_fit/johnson_su.rs:50`. The nearest spelling was in three: `dist_fit.rs:616`,
  `dist_fit/student_t.rs:74`, `dist_fit/lattice.rs:35`.
- At 52bab89 all six are as they were (`special.rs:36` is now `special.rs:38`), and a fourth
  low copy is new: `crates/rheon-core/src/special/normal.rs:163`,
  `const LN_SQRT_2PI: f64 = 0.918_938_533_204_672_7;`, local to the new function `ndtri_ln`
  (the normal quantile of a log-probability, used by the break detector's new tail transform at
  `breaks/pit.rs:123` and `breaks/read.rs:145`).
- Numbers side by side: low copies 3 old, 4 new; nearest copies 3 old, 3 new; the other twelve
  constants and the second double-spelled constant (the log of two pi: low in
  `kalman/innovation.rs:14` and `cluster/gmm.rs:605`, nearest in `garch/fit.rs:27`) unchanged. No
  other long numeric literal was added to non-test source in the 29 commits.
- Effect: none a user could see. In `ndtri_ln` the constant enters a sum of size several hundred,
  where 7e-17 is far below one rounding step. The finding was about consistency and still is; the
  new copy is one more place to correct when the constant is given a single definition.
- The first review's `scratch/verify-v5-python-windows-trees/cen05_consts.py` checks literals typed
  into the script, not either build, so it was not re-run as a comparison.

#### Notes on items that stand

- REG-02, neighbouring text changed. The cited sentence and table are word for word the same,
  but two lines next to them changed: the CUSUM figure in the line above the Page-Hinkley
  sentence reads `6.4%` where it read `6.5%` (`docs/DIAGNOSTICS.md:390`), and the sentence under
  the kurtosis table now says `cusum_sq` adapts to tail weight "though not fully" and names a
  shrunk kurtosis (`:558`, was 508). Neither touches Page-Hinkley's defaults or its measured
  power.
- TREE-03, TREE-05, TREE-07. The regression tree's file changed in one place (`:1059-1085`): a
  prediction without leaf intervals now takes a short path and the interval path was moved out of
  line. The observer radius, the threshold grid and the grace-period count are untouched, and the
  radius script gives the same numbers.
- PERF-01, CEN-04. These are timings on a test build on a shared machine. The first pass of both
  ran at load 17 and is kept (`PERF-01.perf01_cpu.*.out`, `CEN-04.cen04_inf.*.out`) but should
  not be quoted; the second pass (`*_r2.*.out`) ran at load 2 to 3 with the two builds back to
  back. Differences between builds are inside the scatter between two passes of one build.
- Saved state. The state written by the new build carries version 74 where the old wrote 73
  (seen in `tree01_probe.py`). It does not bear on any finding here.
- Signatures. `sig_all.py` (new here) prints the signature of every public builder and toolkit
  function. The only differences between builds are `hmm` and `kalman`, which gained
  `smooth_span`. No option used by any script in this half was renamed or refused.

#### Scripts not run, run in part, or run smaller

- `scratch/verify-v3-statespace-regimes-time/time02_read_infl.py` (REG-04): did not finish in 170 s
  under load, nor in nine minutes on a quiet machine with two threads (its exact-law integrals
  are the slow part, not the library). The 30 lines both builds printed before the stop are
  identical; the library's part was printed for all six cases by `reg04_ratios.py`.
- `scratch/verify-v3-statespace-regimes-time/time02_pair_mc.py` (REG-04): run at 20,000 streams
  (`12 20000 gauss 40`) in place of the first review's 60,000; the Student-t and m = 12 cases
  were not run.
- `scratch/verify-v5-python-windows-trees/tree01_noise.py` (TREE-01): 40 streams in place of 200.
- `scratch/verify-v5-python-windows-trees/tree02_bandit_alpha.py` (TREE-02): 6 runs of 3,000 rounds
  in place of 16 runs of 20,000. Pull-by-pull agreement with the script's own copy is 1.0000 on
  both builds.
- `scratch/verify-v1-ewridge-linear/perf01_cpu.py` (PERF-01): 3 repeats in place of 7.
- `scratch/verify-v1-ewridge-linear/perf01_cadence.py` (PERF-01): not run; wall time only, and
  `perf01_cpu.py` measures the same thing by CPU time.
- `scratch/perf/measure.py` (PERF-01 to PERF-04, first review's own timing script): fails at once on
  both builds with the same error (it calls the bank through the top-level module, which has no
  such name on either build). This is a fault in the script, not a change between builds; cases
  `clock` and `targets` were tried (`PERF-04.measure_clock.*.err`, `PERF-02.measure_targets.*.err`).
- The first review's scripts in `scratch/glm/`, `scratch/volatility/`, `scratch/covariance/`, `scratch/regimes/`,
  `scratch/trees/`, `scratch/python/`, `scratch/census/`, `scratch/time/` and all but one in `scratch/windows/`, and
  `cen05_consts.py`, `py02_fixedb_cv.py`, `tree02_numpy_copy.py` among the verifiers': these are
  plain numerical re-implementations that import neither build, so running them twice compares
  nothing. For the findings they support, the cited code was read instead.
- Core-only findings (TREE-06, TREE-11, TREE-12, TREE-13) and the other derived ones (GLM-04,
  GLM-05, VOL-04, VOL-05, VOL-06, COV-04, COV-05, REG-06, TREE-04, TREE-05, TREE-07, TREE-09,
  TREE-10, PY-05, PY-08, PY-09, PY-10, PERF-02 to PERF-06, CEN-05): no script reaches them
  through the built library; status is by reading.

<a id="upd-claims"></a>
## Update: each change's own claims, tested

What the changelog, the plan and the code's own comments say the 29 commits do, put to the test by the reviewer of each area.

### The horizon on a clock: `horizon_span` and `robust_se_span` (HSP)

- **"On 1,600 clean streams ... the kernel in time holds across the change" (the guide's
  table)**: holds within Monte-Carlo error. On 400 streams of the same design the built library
  gave, at the two regime ends, `cusum` 9.2% / 8.2% (the guide: 6.9 / 8.8), `cusum_sq` 7.8 / 5.0
  (7.4 / 7.3), `breusch_pagan` 3.5 / 5.0 (4.2 / 4.6), `ramsey_reset` 7.2 / 5.8 (6.2 / 6.5), the
  `t` of `se_coef_hac` 7.0 / 10.2 (10.1 / 7.6). The CHANGELOG's 7.5 to 10.3% for the CUSUMs is
  consistent.
- **What moved for a clocked spec with an `embargo` and no `horizon_rows`** (the same 400
  streams under both builds, old to new):

  | field | end of rate 1 | end of rate 10 |
  |---|---|---|
  | `cusum` | 46.0% to 9.2% | 78.0% to 8.2% |
  | `cusum_sq` | 29.0% to 7.8% | 76.5% to 5.0% |
  | `break_wald` | 59.2% to 3.8% | 93.2% to 4.5% |
  | `breusch_pagan` | 30.5% to 3.5% | 68.0% to 5.0% |
  | `ramsey_reset` | 45.2% to 7.2% | 86.8% to 5.8% |
  | `ljung_box` | 100% to null | 100% to null |
  | `t` of the slope | `se_coef_hc0` 38.2%; `se_coef_hac` absent to 7.0% | 78.2%; absent to 10.2% |

  The change does what it says for these streams. The same run cost about five times as much a
  row after as before (HSP-05, HSP-06).
- **"the three tests are refused ... Elsewhere nothing moves"**: the refusals are as stated. A
  saved state is elsewhere, and it moves (HSP-01).
- **"a chunk whose row would pass it is refused whole, before any row is learned"**: holds for
  one ring on an `ewridge`, state equal to the byte; fails with two rings under a given cap and
  on a `quantile` fit (HSP-02).
- **"each pair's weight is off from the exact triangle by under `1 / M`" and "the variance
  stays positive semi-definite"**: both hold (`buckets.py`, a line-for-line re-implementation of
  the fold): the largest pair error is 0.0156, the mean error over pairs inside `B` is -1.5e-5
  (same-bucket and edge pairs included, so there is no net bias), the sum of weights is 0.99997
  of the exact one, and the weight matrix's smallest eigenvalue is -3e-15.
- **"On a unit clock `horizon_span = H` ... Newey and West's weight at `2H - 1` lags"**: holds,
  to 2e-16 where the bucket width divides the step and 6e-4 otherwise (HSP-08).
- **"what remains above 5% is the HAC's few effective blocks of `B` inside a half-life of
  50"**: incomplete. The taper leaves about 7% at any memory (HSP-04).
- **Rules 3 and 9 for the clock forms** (the project's test, and `chunk_inv.py`,
  `small_checks.py` part 2 on a clock with tied stamps, gaps past `gap_cap`, a burst and
  weight-0 rows): chunks of 1, 13 and 500 give the one-chunk fields to the bit, and dropping the
  weight-0 rows changes nothing after them.

### The breaks' normal score and the shrunk kurtosis (BRK)

- The raw ratio against 1.96 passed on 5.5%, 6.3% and 10.7% of null rows at Kish sizes 58, 21
  and 5: `e11_changelog_table.py` gives 5.48, 6.34, 10.73%. Held.
- The table of `z` by `v/s` and `nu` (15 entries), and `z` = 8.1676 at `v/s` = 8.526, `nu` =
  400: `e11_changelog_table.py` (mpmath). Held, every entry.
- "A threshold on `|z|` keeps its size at every age": `lib_null_rates.py gauss`, new build.
  Held at breaks half-lives of 20 and more (4.85 to 5.02% from the first row); 4.86% at 5;
  4.35% at 2. Held with the exception in BRK-04.
- "The 10-row wait only kept it from the Cauchy rows": replicas and `lib_null_rates.py`. Held
  for continuous noise, heavy tails included; did not hold for a target on a grid (BRK-02).
- `beta = b2 (K + 2) / K` has mean exactly 3 and variance `24 (K - 1) / ((K + 4)(K + 6))`:
  `e4_b2_constants.py`, exact fractions, `K` = 1 to 400. Held at equal weights. Under filled
  exponential weights the mean is 3.07 and the variance 0.94 of the formula at `K` = 20, and
  3.004 and 0.91 at 100; the slow sums' filled Kish size is about 11.5 half-lives, so `K` is
  20 or more at any half-life above 1.7 rows. First-order right where it is used.
- `cusum_sq` past 1.96 on 4.8% / 5.0% of Gaussian rows (young / late, half-life 200):
  `lib_null_rates.py gauss`, new build, breaks half-life 200: 5.1% (rows 1-5), 4.0% (5-20),
  4.3% (20-150), 5.4% (300 on). Held to within a point.
- A noise doubled at row 30 reads past +3 twenty rows on in 39% of streams:
  `e9_kurtosis_rules.py` (replica), 39.0%, and 62.1% fifty rows on. Held (replica only).
- Past 3 on 0.28% of Gaussian rows on long streams: `lib_null_rates.py gauss`. Held late at the
  default memory and at 200 (0.33% and 0.31%, two-sided); did not hold young or at breaks
  half-lives of 5 and 2 (0.71% and 1.15%) (BRK-01).
- Heavy tails cost about a point more young false alarms on `cusum_sq`: `lib_null_rates.py t5`,
  both builds, default memory: past 1.96 on 5.9 to 8.5% of rows new against 5.1 to 6.8% old
  after row 5. Held. Past +3 it is 1.0 to 2.0% of t(5) rows at every age (2.2 to 2.6% at a
  half-life of 5), against 0.44% either side late on the old build.
- The transform costs about 200 ns a scored row and slot (840 to 1,050 ns a row):
  `lib_timing.py`, both builds. Could not test: at a load of 16 to 25 on a dev-wheel build the
  rows cost 5,000 to 7,000 ns and the gap is inside the spread. `e14_beta_cost.py` confirms
  the incomplete beta is nine tenths of the transform.
- "What is lost: a single row's unbounded weight"; sustained shifts read the same in both
  forms: `lib_power.py`, both builds, 1,500 streams. One row at +8 sd reads `z` of 4.95, 6.53,
  7.31 at breaks half-lives 5, 20, 200 (old 8.26, 7.99, 7.92). A level shift of 0.5, 1, 2, 5 sd
  passes `|cusum| > 3` within 30 rows in 16.7 / 77.2 / 100 / 100% of streams at a half-life of
  200 (old 17.7 / 77.9 / 100 / 100%) with the same median delays, and the same at 20 to
  within 2.4 points. At 5 the new form reads 29.8 / 81.5% against 43.3 / 90.7%, with a
  no-shift rate of 3.7% against 7.3%. Held; the two forms differ by up to a point at 200, not
  0.1.
- "Nothing restarts"; a saved state loads with the new sum seeded: `lib_state.py`. A state
  saved by the old build at row 1,200 loads; no column is null on the next row; `cusum` on that
  row equals the old build's continuation to four decimals; the loaded and the from-scratch
  `cusum_sq` differ by 0.44, 0.05, 0.09 and 2e-12 at rows 1, 10, 50 and 200 at a half-life of
  5, and by 0.01 to 0.04 throughout at 200. Held.
- "Against 60-digit mpmath ... the worst relative error in `z` went from 1.6e-3 to 4.4e-13":
  `e6b_transform_accuracy.py`, `e12_side_switch.py`, `e8_far_tail_port.py`. Did not hold in
  two bands (BRK-05). Elsewhere it held: `nu` from 1 to 150 with planted rows from 3 to 1e100
  spreads agree with mpmath to 12 digits or better, and to 2e-15 on rows whose `v/s` is
  recomputed exactly.
- The inverted expansion from `nu = 5e5` is within `0.1 (x^2 / nu)^3` of `z`:
  `e6b_transform_accuracy.py`, 90 ordinary rows at `nu` from 5e5 to 1.2e6, worst 2.3e-16. Held.
- The oracle ledger's young `cusum_sq` sizes (3.6 to 3.7%): could not test (the ledger's grids
  were not rerun).

### The breaks' long-run factor under a horizon (FAC)

| Claim (CHANGELOG.md:37-127) | Result | Evidence |
|---|---|---|
| "now" sizes of `\|cusum\| > 1.96`: 4.7, 5.1, 4.6, 4.9 with no overlap; 6.1, 5.4, 4.7, 6.7, 6.9 under one | held, but for 200/4/2 (FAC-07) | new build: 4.58, 5.07, 4.50, 5.04; 6.09, 6.08, 4.61, 6.31, 6.34 (`lab_size.py`; 200/20/1 not run) |
| "before (a replica)": 1.9, 3.2, 1.1, 2.9, 4.3, 3.7, 6.0, 0.3, 4.4, 6.8 | held in kind | the old build itself: 2.71, 3.56, 1.49, 3.33, 3.83, 3.93, 5.94, 0.35, 4.24, 5.43 |
| `cusum_sq` 4.8-6.3% | held, top a little higher | 5.04 to 6.56% over nine cells |
| `break_wald` (two coefficients) 2.1-5.3% | held | 2.08 to 4.82% |
| shift passes 3 within 100 rows, memory 20 under 20 lags: 62% 69 / 83% 28 / 89% 19 / 97% 14; before 3, 2, 2, 8% | held | new: 66.8% 63 / 82.8% 29 / 85.8% 20 / 96.0% 15; old: 3.2, 2.5, 2.5, 6.2% (`lab_shift.py`) |
| memory 20 under 4 lags: 93% 43 / 100% 21 / 100% 12 / 100% 8; before 32% 126 / 99% 59 / 100% 45 / 100% 40 | held | new: 91.2% 43 / 100% 21 / 100% 13 / 100% 7; old: 33.8% 130 / 96.2% 62 / 100% 46 / 100% 39 |
| memory 200 under 20 lags: 46% 105 / 98% 60 / 100% 42 / 100% 28 | held | new: 45.5% 104 / 97.8% 65 / 100% 43 / 100% 28 |
| a single row at 1,000 spreads holds `cusum` past 1.96 for 180 rows | failed as worded; holds for a shift that stands | FAC-07 (3) |
| "It lies in `(0, L + 1]`" | not exact | FAC-07 (2) |
| `phi` is the exact null mean | held | dense forms: mean ratio over `phi` 1.000 in every no-overlap cell; replica: mean `f` 1.000 at every age |
| the centred terms are uncorrelated with the CUSUM by construction | held on independent terms | the fit's residual-maker annihilates the weights exactly, for any weights; under an overlap it is approximate (edge rows) |
| null only where `phi`, the centred lag 0 or `nu` is not above 0; no row-count gate | held, with two riders | first `cusum` at row 6; FAC-04 (the fields are there and cannot pass) and FAC-05 (a refused fold is a fourth case) |
| Hill's transform within 1.5e-10 relative, 5.1e-10 absolute, `nu` 20 to 1e6 | held | against scipy's t tail and normal quantile: worst 1.41e-10 relative (at `nu = 25`), 5.15e-10 absolute; the step at the switch `w^2 = nu / 2` is 3.5e-10 or less (`hill_check.py`) |
| Halley's steps: two on most rows | held | 70 of 96 ordinary cases take two steps, 25 three, 1 four; worst relative error 3.1e-11 for tails at least 1e-6 from 1; 159 of 1,354 extreme cases hand over to the general route as designed (`halley_check.py`) |
| cost 952 to 1,315 ns a row | could not test | machine at a load of 15 to 18 (dev-wheel build, 4 cores) |
| state `8 (3L + 30)` bytes, `8 (5L + 53)` on a quantile fit; 336, 720, 1,776 bytes | held by the layout | 14 sums a group and 8 a channel: 1 group and 2 channels, ring of width 3; 2 groups, 3 channels and one more sum, ring of width 5 |
| schema 74: a saved state under a horizon loads with its factor restarted | held for the rows form; see FAC-03 for a clocked state | old-build state, `horizon_rows=3`: loads; fields from the third row after; `cusum` differs from a never-saved run by 0.17 at 50 rows and 0.001 at 600 (`lab_state.py`) |
| chunk invariance, zero-weight rows, a save in mid-stream | held | the project's three tests in `tests/test_breaks_factor.py`, 16 cases, pass on the new build |
| clock sizes 4.5-4.9% and 4.8-6.7% | not reproduced at their cells | only boundary cases were run on a clock (below) |

### The smoother on a clock: `smooth_span` (SSP)

- "the whole-prefix smoother over the rows learned before the clock reached `p(n) + D`"
  (CHANGELOG, builders): `kal_oracle.py` part B, an independent numpy filter and RTS smoother on
  an irregular clock with bursts, long gaps, rows of weight 0 and null targets, 18 runs:
  coefficients to 2.0e-15, the standard errors' ratio to the filter's to 1.3e-13.
  `hmm_oracle.py`, numpy forward-backward on each prefix with fixed parameters, ties and rows of
  weight 0, 8 runs: 5.0e-16. Held.
- "written once, on the first row of weight above 0 at least `D` past `p(n)`": `kal_oracle.py`
  parts A and B, 33 runs with ties, decimal stamps, weights 0, 0.5, 1 and 2 and null targets: 0
  wrong carriers, 0 written twice, 0 missing, order kept, no value on a row of weight 0. Held
  for `kalman`. Did not hold for `hmm` after a break followed by a row of weight 0 (SSP-01);
  held for `hmm` otherwise.
- "(the difference checked exactly)": `kal_break.py`, millisecond `Datetime` grid, 7,020 rows:
  held without an embargo. Did not hold under `embargo` (SSP-04). On a float clock it is one
  double subtraction, as the library's float clocks are everywhere (`embargo_tie.out`: `D`=0.3
  on a 0.1 grid closes one row later on the float clock than on the temporal one).
- "read before that row, so the fields are pre-target and the carrier never changes the value":
  `causal.py`, the targets of a row and all later rows moved, 8 settings (ties, weights,
  `embargo`, `hmm` learning), 960 comparisons of everything written up to that row: 0 moved,
  bit for bit. `groups.py`: another group's rows move nothing. Held.
- "On a row clock `smooth_span = D` gives `smooth_lag = D - 1`'s values one row later, to the
  bit": `rowclock.py`: 0 of up to 498 values differ for one target, weights with zeros, two
  targets under `share_p`, and `hmm` while learning. Held where every row observes the target;
  not with null targets (SSP-09, item 2).
- "Under `embargo = E` the value holds the rows known before `p(n) + D`": `kal_embargo.py`,
  stamps, `D` and `E` in eighths so no rounding is in play, 11 runs: every value is that prefix
  to 7.9e-16 and sits on the first row at `p(n) + D`. Held, the tie aside (SSP-04).
- "`D <= E` is refused; `label_clock` and formula targets are refused": `bounds.py`, numbers and
  durations. Held. `D` just above `E` is accepted and sound (the lag is `D − E`).
- "Nothing is fed back: every prediction is the filter's, to the bit": `invariance.py`, every
  field other than the smoothed ones with and without `smooth_span` (`kalman`, `kalman` under
  `embargo`, `hmm`): none differs. A spec without `smooth_span` gives the same bytes at
  `47f0246` and `52bab89` (the same three hashes; `filt_check.py` likewise). Held, both builds.
- Chunks and save/load (the test file's header): `invariance.py`, 12 settings (two targets,
  `share_p`, no standardizing, `embargo`, a half-life grid, a tiny span, groups, `hmm`), chunks
  of 1, 13 and 97 and a save and load after rows 1, 250 and 699: all bit-equal. Held.
- "a warning past half and the call refused past it", "the bank refused the chunk and learned
  none of it": `cap.py`, `reset_cap.py`: the saved state is byte-equal before and after a refused
  call (`kalman` one and two targets, `hmm`); a later row that closes spans is accepted; a
  loaded bank keeps the cap. Held.
- The bytes an observation (345, 1,649, 2,243, 25,449; 759 observations by default; `hmm` about
  2,977 rows of three states): `bytes_claim.py`, `cap.py`. Held. The saved state grows by 273
  bytes an observation at 3 coefficients, so the count is on the safe side.
- "A row costs one backward pass over the open observations ... `O(n k^2)`": `cost.py`, linear
  in the open observations. Held (and is SSP-02).
- "A break that clears the smoother writes the rows still open with the rows learned so far"
  (`hmm`): `hmm_clear2.py`. Held, SSP-01's case aside.
- "a scoring pass learns nothing, so its lists stay empty" (`2031262`): `scoring.py`, `predict`
  over a capped gap, a session change, rows of weight 0, groups and `embargo`: runs, writes no
  value, leaves the state byte-equal, and learning afterwards equals a bank that never
  predicted. Held; no other path to the scoring instance's model was found.
- "the correction a later row still brings shrinks about as `2 ** (-D / coef_half_life)`"
  (how-to): held at regular spacing, did not hold on an irregular clock (SSP-05).
- The cost to a spec without `smooth_span` ("+0.49%" retired instructions): could not test (it
  needs the Rust bench). Its outputs are unchanged.
- The oracles named (statsmodels, hmmlearn): the project's `tests/test_smooth_span.py` run
  against the new build, 28 passed. Its `kalman` oracle uses stamps with no ties; ties and
  weights other than 0 and 1 are covered here by `tail_consistency.py` (each value equals
  `smoothed_tail` read just before its carrier, to the bit, 736 values) and by the carrier and
  causality checks above.

### Bank memory, the build and test cycle, budgets and CI (MEM)

- "No output bit and no state byte moves" (PLAN 665, bank part): `xbuild.py` on both builds, then
  `xbuild_cmp.py`: 48 grouped specs (14 hand-built `ewridge` and `huber` settings, and 34 kinds
  from a generic builder; 15 kinds that builder could not make are not covered), 37 uneven
  groups, chunks of 3,000, 500, 7 and 1 rows, and 500 at one thread. Outputs: 235 of 240
  comparisons bit for bit; the 5 that differ are the `cusum`, `cusum_sq` and `studentized`
  columns of the one spec with break diagnostics, which PLAN 596 redefines. State (saved after chunks
  of 3,000 and of 7): 94 of 96 files have the same length and the same bytes but the schema
  version (73 to 74) and the 8-byte checksum; the two of the break-diagnostics spec differ in
  length. `par_bits.py` (four specs, 60 groups, 120,000 rows, large
  enough to run on the pool with nested parallel instances): outputs and state identical across
  builds at 4 threads and 1 thread and at three chunkings. Held.
- "100,000 groups' resident memory by about 35%" (CHANGELOG, measured on arm64 macOS):
  `mem_groups.py`, 100,000 groups, 5 features, 20 rows a group: 13,788 bytes a group old, 7,913
  new, -43%; at 25,000 groups 15,167 and 9,538, -37%. Other specs at 25,000 groups: `seqtest`
  10,980 to 6,685 (-39%), a grid of four half-lives 33,164 to 19,441 (-41%), a windowed fit
  29,802 to 24,471 (-18%: the ring dominates). Held, and larger on Linux x86.
- "Live heap 11,923 to 6,477 bytes and 75 to 59 allocations a group": could not test (the
  counting allocator lives in a Rust test); the resident figures above are consistent with it.
- "Stream 3,008 to 2,368 bytes; `EwRidge` 1,792 to 912": could not test (compile-time sizes).
- "Each group's run pays about 230 instructions ... +1.3% and +1.9%": could not test (no
  instruction counter here). CPU time, old and new in turn (`time_ab.sh`): one row a group,
  `ewridge`: new 5 to 8% faster, the two sets of four not overlapping; `seqtest`: old 1.94 to
  2.03, new 1.98 to 2.13, no difference resolved; 100 rows a group: old 0.87 to 0.92, new 0.85
  to 0.97, none resolved; 20,000 groups, a grid on four threads, two specs of different widths:
  none resolved inside a spread of 20 to 50%. Opening a group did not get dearer (least of three
  banks: `ewridge` 9.4 to 13.7 microseconds old, 8.4 to 13.4 new; `seqtest` 7.4 to 9.8 old, 4.4
  to 7.0 new).
- "Budgets only tighten": ten instruction budgets rose, each with its entry; see MEM-02. Held as
  the rule is written.
- "Raised to the count at 47f024631; the fix's count tightens it on the next run" (seven entries
  of e9551a3): the seven budgets are unchanged at `52bab89` after two further rounds. Did not
  hold in the ledger.
- "Oracle raise" (2b3c8ec; `oracles.toml`): no `tolerance` and no `floor` was widened. Twenty-one
  recorded numbers moved away from their ideal, all sizes or delays of the break diagnostics
  after PLAN 596's change of definition; the six of 2b3c8ec are the young `cusum_sq` beside
  `ewridge`, `lasso` and `sgd`, whose size at a nominal 5% went from 6.2 to 6.4% to 3.6 to 3.7%.
  The ledger counts the distance from 5%, which grew from 0.0139 to 0.0143 (and by up to 10% on
  the `quantile` case), so a test that turned from liberal to conservative reads as a small
  raise. Nothing is hidden by it; whether 3.6% is the right size is the breaks review's question.
- "Nothing in the wheel or the command line links it" (`rheon-testkit`): the crate is a
  dev-dependency of the core only, used only by the core's integration tests (never its unit
  tests, so one copy of the core's types is in play), `publish = false`. Held by reading.
- "Nothing built drops or weakens a check" (PLAN 592): the gate runs the same steps in another
  order with the extension built beside the Rust tests and its failure recorded; CI runs each
  shard's tests minus `serial` in processes, then `serial` alone, the two marker expressions
  partitioning what the single run selected; no timing test without the `serial` mark was found.
  Held by reading.
- "Reads 4.3 to 5.7 at load 30 ... a quadratic cost injected still fails" (b304e0d): the changed
  case, five runs of the project's test on the new build at load 17 to 24: 4.67, 4.75, 4.95,
  5.16, 6.86 against an allowed 8; the whole file passes (16 tests, 90 s). Held, with one reading
  in five within 15% of the limit.
- The arm64 timings of 6662b7a: could not test (records of release builds on another machine).

### Invariants and "nothing else moved", tested by run (INV)

- "Every output the same to the bit" outside the named fields (changelog, each entry's *Moves*):
  947 cases, 15,081 fields, both builds: **held**.
- `break_wald_*` moves "under a horizon only" (breaks-factor entry): **held** (0 of the cases
  without a horizon).
- On a clocked spec with `embargo` and no `horizon_rows`, `breusch_pagan`, `ramsey_reset`,
  `ljung_box` move, `se_coef_hac` appears, the three tests are refused, "elsewhere nothing
  moves" (`horizon_span` entry): **held**.
- "With no horizon, not a bit moves" of the state (breaks-factor entry), read as the state of a
  spec without `emit_breaks`: **held** apart from the schema numbers (1,002 files).
- Schema 74 (breaks-factor entry): **held**; an old build refuses a new state with a clear
  message (947 of 947).
- "A saved state (every release's with `emit_breaks`, 2.1.0's included) loads ... Nothing
  restarts" (breaks entry): **held** with no horizon and under `horizon_rows` (259 states);
  **did not hold** under a clocked `embargo` (INV-01).
- "The sums keep their old terms, which fade at the breaks' memory" (breaks entry): **held**;
  sizes in Part C; under `breaks_half_life=inf` they do not fade.
- Under a horizon a loaded state's "three fields read null on the first rows after it ... Every
  other sum continues" (breaks-factor entry): **held** (nulls on at most the first 16 rows,
  `studentized_*` bit for bit).
- Smoothed fields "written once, on the first row of weight above 0 at least `D` past `p(n)`
  ... so the carrier never changes the value" (`smooth_span` entry): the carrier never changes
  the value: **held** (456 checks). Written once on a row of weight above 0: **held** for
  `kalman` (12 fields), **did not hold** for `hmm` (INV-03).
- Clock rings "held to `max_state_bytes` ... warning past half, refusing the chunk at it"
  (`horizon_span` entry): **held** as behaviour; the warning's figure is wrong (INV-02).
- About 35% less resident memory at 100,000 small groups (bank-memory entry): **held**, 35 to
  38%.
- `emit_breaks` at about 840 to 1,050 ns a row (breaks entry): **held** in proportion on this
  machine (0.83 times the rows a second, +0.54 microseconds a row).
- 952 to 1,315 ns a row under a horizon in the rows form (breaks-factor entry): **could not
  test** as stated (another machine and profile); here +1.7 microseconds a row at
  `horizon_rows=5`, 0.57 to 0.60 times the rows a second.

## Update: the cited lines at `2e11f39`

*Added later on 2026-12-12: after this section was written a build was made at `2e11f39` and every finding's script was run on it. Those runs are in [REVIEW-2026-12-11-EXTENSION.md](REVIEW-2026-12-11-EXTENSION.md). The sentence below that nothing was run at `2e11f39` speaks for the time this section was written.*

This section was added after the rest of the update. `main` gained 26 commits, `52bab89` to `2e11f39`, while the update was being written. **Nothing was built and nothing was run on the library at `2e11f39`.** No finding's script was run there, and no number in this record or in the other three speaks for that commit. What was done is a reading, and it is in the update record under [Main moved during the update](REVIEW-2026-12-11-UPDATE.md#main-moved-during-the-update), with a line for every finding in the [coverage record](REVIEW-2026-12-11-COVERAGE.md#update-the-26-commits-after-52bab89-read-against-the-findings).

The one thing that was run is a script over the two records' own citations, as a check on the readers. It reads git objects only.

**What it does.** For each finding block of the review (whose line numbers are of `47f0246`) and of the update record (line numbers of `52bab89`), it takes every `path:line` and `path:line-line` in code spans, reads those lines at the commit they belong to, and looks for the same run of lines, word for word, in the same file at `52bab89` and at `2e11f39`. A range that is there at `52bab89` and not at `2e11f39` was changed by the 26 commits. The places on a finding's "At `52bab89`" line are read at `52bab89`.

**Its limits.**

- It sees only what a finding cites by line. Code a finding names by function, or describes without a place, is not compared.
- A range that had already changed between `47f0246` and `52bab89` is not followed further, unless the finding's "At `52bab89`" line gives its new place.
- It compares text. A comment wrapped again counts as changed, and it cannot say whether a finding still holds. That is the readers' judgment.
- A bare file name is resolved to a path by the full paths in the same block, and failing that to the largest source file of that name. One citation was not resolved: PERF-06's place in a crate outside the repository.
- Ranges longer than 400 lines are skipped.

**What it printed,** run from the root of a clone holding this branch's second commit, as `python3 cited.py 2e11f39`. A range printed twice is cited both in the finding's own lines and on its "At `52bab89`" line.

```text
== main: 109 blocks, 660 cited ranges, 4 blocks with a range changed after 52bab89
LIN-03 | diagnostics.rs:393-400; diagnostics.rs:393-400
TREE-06 | classifier.rs:856-856; classifier.rs:1255-1255; classifier.rs:816-856; classifier.rs:1216-1255
TREE-07 | hoeffding_tree_classifier.rs:2070-2072; hoeffding_tree_regressor.rs:58-58; hoeffding_tree_regressor.rs:697-697; _spec_tree.py:101-101; hoeffding_tree_classifier.rs:2070-2072; hoeffding_tree_regressor.rs:58-58; hoeffding_tree_regressor.rs:697-697; _spec_tree.py:101-101
TREE-09 | regressor.rs:185-197; regressor.rs:185-197
unresolved tokens: 1 in 1 blocks
== update: 36 blocks, 152 cited ranges, 2 blocks with a range changed after 52bab89
FAC-01 | diagnostics.rs:393-400
SSP-09 | _spec_kalman.py:252-259
unresolved tokens: 0 in 0 blocks
```

**Against the readers.** The six blocks it names are the six that the readers called "changed" or "fixed in part": [TREE-06](REVIEW-2026-12-11.md#tree-06), [TREE-07](REVIEW-2026-12-11.md#tree-07), [TREE-09](REVIEW-2026-12-11.md#tree-09) and [LIN-03](REVIEW-2026-12-11.md#lin-03) in the review, [FAC-01](REVIEW-2026-12-11-UPDATE.md#fac-01) and [SSP-09](REVIEW-2026-12-11-UPDATE.md#ssp-09) in the update. In the other 139 blocks, every cited range that is present at `52bab89` is present word for word at `2e11f39`, at the same lines or moved.

`scratch/upd-moved/cited.py`:

```python
"""Which cited line ranges of the review's findings did the commits after 52bab89 change?

For each finding block of the main record (line numbers of 47f0246) and of the update record
(line numbers of 52bab89), take every `path:line` or `path:line-line` it cites, read those lines
at the commit they belong to, and look for the same run of lines, verbatim, in the same file at
52bab89 and at the newer main. A range that is present at 52bab89 and absent at the newer main
was changed by the newer commits.
"""
import re, subprocess, sys, json, functools
REPO = "."  # run from the root of a checkout that has all three commits
OLD, MID, NEW = "47f0246", "52bab89", sys.argv[1]
OUT2 = "docs/records/"  # the review's records, as on the review's branch

def git(*a):
    return subprocess.run(["git", "-C", REPO, *a], capture_output=True, text=True).stdout

@functools.lru_cache(None)
def tree(c):
    return [l for l in git("ls-tree", "-r", "--name-only", c).split("\n") if l]

@functools.lru_cache(None)
def show(c, path):
    r = subprocess.run(["git", "-C", REPO, "show", f"{c}:{path}"], capture_output=True, text=True)
    return None if r.returncode else r.stdout.split("\n")

def resolve(name, c, last):
    """A cited name to a path at commit c. `last` is the last full path seen in the block."""
    files = tree(c)
    if name in files:
        return name
    cands = [f for f in files if f.endswith("/" + name)]
    src = [f for f in cands if "/src/" in f or f.startswith("python/") or f.startswith("docs/")]
    if len(src) == 1:
        return src[0]
    if len(cands) == 1:
        return cands[0]
    if HINT.get(name):
        return HINT[name]
    if last and last.endswith("/" + name):
        return last
    if src:
        AMBIG.append((name, src))
        # the largest source file of that name: the one a bare name most likely means
        return max(src, key=lambda f: len(show(c, f) or []))
    return None

HINT = {}
AMBIG = []

def blocks(path):
    cur, out = None, {}
    for ln in open(path).read().split("\n"):
        m = re.match(r"^###+ ([A-Z0-9]+-\d+)[:.]", ln)
        if m:
            cur = m.group(1); out[cur] = []
        elif re.match(r"^#{2,6} ", ln) or ln.startswith("<a id="):
            cur = None
        if cur:
            out[cur].append(ln)
    return out

def cites(lines, c):
    text = "\n".join(lines)
    last, res, unresolved = None, [], []
    HINT.clear()
    for m in re.finditer(r"`((?:crates|python|docs|scripts|tests)/[A-Za-z0-9_./-]+\.(?:rs|py|md|toml|pyi|yml))(?::[0-9-]+)?`", text):
        HINT.setdefault(m.group(1).split("/")[-1], m.group(1))
        parts = m.group(1).split("/")
        if len(parts) >= 2:
            HINT.setdefault("/".join(parts[-2:]), m.group(1))
    for m in re.finditer(r"`([^`\n]+)`", text):
        tok = m.group(1)
        mm = re.match(r"^([A-Za-z0-9_./-]+\.(?:rs|py|md|toml|pyi|yml))?:(\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*)$", tok)
        if not mm:
            m2 = re.match(r"^([A-Za-z0-9_./-]+\.(?:rs|py|md|toml|pyi|yml))$", tok)
            if m2:
                p = resolve(m2.group(1), c, last)
                if p: last = p
            continue
        name = mm.group(1)
        if name:
            p = resolve(name, c, last)
            if p is None:
                unresolved.append(tok); continue
            last = p
        elif last is None:
            unresolved.append(tok); continue
        for part in mm.group(2).split(","):
            a = int(part.split("-")[0]); b = int(part.split("-")[-1])
            if b < a or b - a > 400:
                continue
            res.append((last, a, b))
    return sorted(set(res)), unresolved

def present(block, lines):
    if lines is None:
        return False
    n = len(block)
    first = block[0]
    for i, l in enumerate(lines):
        if l == first and lines[i:i + n] == block:
            return i + 1
    return False

def run(record, base):
    rows = {}
    for fid, lines in blocks(record).items():
        # the line the update added gives places at 52bab89, not at the block's own commit
        # (a line "At `2e11f39`", added after this script first ran, is left out altogether)
        at = [l for l in lines if l.startswith("- **At `52bab89`")]
        lines = [l for l in lines if not l.startswith("- **At `")]
        cs, unres = cites(lines, base)
        cs = [(p, a, b, base) for (p, a, b) in cs]
        if base != MID and at:
            cs2, unres2 = cites(at, MID)
            cs += [(p, a, b, MID) for (p, a, b) in cs2]
            unres += unres2
        hit = []
        for (p, a, b, c) in cs:
            src = show(c, p)
            if src is None or b > len(src):
                continue
            blk = src[a - 1:b]
            if not any(x.strip() for x in blk):
                continue
            at_mid = present(blk, show(MID, p)) if c != MID else a
            at_new = present(blk, show(NEW, p))
            if at_mid and not at_new:
                hit.append((p, a, b, at_mid))
        rows[fid] = {"cited": len(cs), "changed": hit, "unresolved": unres}
    return rows

if __name__ == "__main__":
    res = {"main": run(OUT2 + "REVIEW-2026-12-11.md", OLD), "update": run(OUT2 + "REVIEW-2026-12-11-UPDATE.md", MID)}
    if len(sys.argv) > 2:
        json.dump(res, open(sys.argv[2], "w"), indent=1)
    for k, rows in res.items():
        tot = sum(r["cited"] for r in rows.values())
        ch = {f: r for f, r in rows.items() if r["changed"]}
        print(f"== {k}: {len(rows)} blocks, {tot} cited ranges, {len(ch)} blocks with a range changed after {MID}")
        for f, r in ch.items():
            print(f, "|", "; ".join(f"{p.split('/')[-1]}:{a}-{b}" + (f" (at {MID}: {m})" if m != a else "") for p, a, b, m in r["changed"]))
        un = {f: r["unresolved"] for f, r in rows.items() if r["unresolved"]}
        print("unresolved tokens:", sum(len(v) for v in un.values()), "in", len(un), "blocks")
```
