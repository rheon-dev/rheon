# Diagnostic Packet: `rheon 2.2.0 -> 2.3.0` Steady-State `quantile` Regression

Below are exact measurements answering all five diagnostic questions across three independent real-time streaming production workloads (**Stream A**, **Stream B**, **Stream C1/C2/C3**), followed by a self-contained 119-line synthetic Python reproducer (`repro_quantile_220_vs_230.py`) verified against both `rheon==2.2.0` and `rheon==2.3.0`.

## Executive Takeaway (Root-Cause Signature)

Across all three workloads, `2.3.0` exhibits a **clean split between cold start and steady state**:
- **Cold-start / extreme-IRLS improvement (worth preserving):** `2.3.0` eliminates sparse cold-start and collinear-group IRLS blowups seen in `2.2.0` (e.g., Stream C1 Day 1 `-17.3%` check loss; Stream B sparse class cold start `-66.9%` MAE; curing extreme divergence on two unstable groups in Streams C2/C3).
- **Persistent steady-state accuracy loss (`+1.8%` to `+20%` overall; `+30%` to `+55%` on low-noise/short-horizon slices):** Once warmed up (from Day 2 onward through Day 16), `2.3.0` inflates steady-state prediction dispersion `std(pred)` by **`1.8×–2.8×`** (`4.4×` on low-scale slices) while long-run empirical coverage `P(y <= pred)` stays nearly unchanged or drops slightly.
- **Empirical mechanism (confirmed by the paired i.i.d. control in Section 5):**
  1. **Clustered / multi-observation settlement runs:** In real-time event-forecast streams, each underlying entity is observed repeatedly over 15–60 minutes and its observations settle together in contiguous bursts at a shared `label_clock` (measured **settlement-order lag-1 residual ACF = `0.51` on Stream B and `0.92` on Streams C1/C2**; **exceedance-indicator `1(r <= q_tau)` lag-1 ACF = `0.80–0.94`** on Streams C1/C2 and `0.20` in clock order on Stream A). This repeatedly trips sequential i.i.d. martingale resets on the residual-level sketch, causing the additive level offset to chase transient bursts *after* they have already reverted due to settlement delay (`P50 = 27–39m`).
  2. **Heteroscedastic scale amplification:** Applying a single oscillating additive scalar level shift per group leaks high-variance long-horizon noise onto tight short-horizon rows (where conditional IQR is `2.8×–4.6×` smaller), amplifying low-scale check loss by `+30%..+55%`.
  3. **Confirmed on zero-`label_clock` streams too:** Stream A does **not** pass `label_clock` to Rheon (it predicts live, holds externally for 25–52m maturity, and feeds settled batches at monotonic `clock`), yet still regresses `+3.15%` raw target-space check loss (`+6.3%..+7.0%` in overnight/early-morning regimes) and `+34.5%` state size.
  4. **Nudge-guard mitigation branch did not resolve it:** Evaluating the quantile nudge-guard mitigation (`default` and `tight` presets) worsened direct Stream A low-scale check loss (`+1.07% -> +4.21%`) and Stream B direct `q286` check loss (`+1.82% -> +2.53%` and `+3.01% -> +4.05%`), consistent with the regression originating in the residual-level offset / betting reset rather than Newton step magnitude alone.

---

## 1. Full Anonymized `quantile` Specifications

All specs below use `fit_intercept = true`, `quantile_refit_rows = 0`, `ridge_scale = default` (unset), and `min_weight = default` (unset). Streams A and B pass an external `weight` column (`1.0` valid, `0.0` during upstream feed outages); Streams C1–C3 use unit weights.

| Stream / Spec | Engine | Evaluated Rows (Warm OOS) | `quantile` ($\tau$) | `half_life` | `gap_cap` | `solve_every` | `quantile_eps` | `ridge` | `standardize` | Settlement (`label_clock` / `embargo`) | Groups | Features (`k` & Types) |
|---|---|---:|---:|---|---|---|---|---:|---|---|---:|---|
| **Stream A (`a_q905`)** | Rust | `8.04M` (7d e2e) / `980k` (2d direct) | `0.905` | `8h` | `45m` | `15m` | `0.18` | `0.25` | `true` | External maturity hold `clamp(h+25m, 25m, 52m)`; no internal `label_clock` | `14` | `k=11` continuous rates, piecewise ratios, log-gaps, intensity (0 binary); target is `sqrt(0.20+h)`-scaled residual |
| **Stream B1 (`b1_q286`, `b1_q50`)** | Rust | `31.41M` (two 3d windows) | `0.285714`, `0.50` | `48h` (`q286`), `72h` (`q50`) | `30m` | `15m` | `0.20` | `0.35` | `true` | Native `label_clock = max(clock+30m, event_t+2m)` (`max_held_rows=900k`) | `3` | `k=80` (~77 continuous state/queue/hinge + ~3 binary regime indicators) |
| **Stream B2 (`b2_q286`, `b2_q50`)** | Rust | `12.28M` (two 3d windows) | `0.285714`, `0.50` | `48h` (`q286`), `72h` (`q50`) | `30m` | `15m` | `0.20` | `0.35` | `true` | Native `label_clock = max(clock+35m, event_t+2m)` (`max_held_rows=600k`) | `2` | `k=65` (~59 continuous + ~6 binary state/regime indicators) |
| **Stream C1 (`c1_q90_pool`)** | Python | `190.6k` (12d OOS / 273k total) | `0.90` | `96h` | `45m` | `30m` | default | `0.25` | `false` | Native `label_clock = max(clock+5m, event_t+3m)` | `1` | `k=25` (19 unit-scaled continuous + 3 spline/hinge/interaction + 3 binary) |
| **Stream C1 (`c1_q90_grp1`, `_24h`)** | Python | `190.6k` (12d OOS) | `0.90` | `72h` (`24h` probe) | `45m` | `30m` | default | `0.25` | `false` | Native `label_clock` | `10` | `k=10` (8 unit-scaled continuous + 2 spline/hinge basis) |
| **Stream C1 (`c1_q90_grp2`)** | Python | `190.6k` (12d OOS) | `0.90` | `72h` | `45m` | `30m` | default | `0.25` | `false` | Native `label_clock` | `15` | `k=10` (grouped by entity × horizon bucket, separating short vs long scales) |
| **Stream C1 (`c1_q286_grp1`, `_grp2`)** | Python | `190.6k` (12d OOS) | `0.2857` | `96h` | `45m` | `30m` | default | `1.50` | `false` | Native `label_clock` | `10`, `15` | `k=10` (8 continuous + 2 spline/hinge basis) |
| **Stream C2 (`c2_q286`)** | Python | `683.9k` (22d OOS / 855k total) | `0.2857` | `120h` | `45m` | `30m` | default | `0.25` | `false` | Native `label_clock` | `5` | `k=25` (22 continuous + 3 spline/hinge basis) |
| **Stream C2 (`c2_q90_168h`, `_24h`)** | Python | `172.0k–190.2k` (well-behaved groups) | `0.90` | `168h`, `24h` | `45m` | `30m` | default | `0.25` | `true` | Native `label_clock` | `5` | `k=25` (`k=31` pooled) continuous + basis features |
| **Stream C3 (`c3_q90_24h`)** | Python | `1.11M` (14d OOS / 1.56M total) | `0.90` | `24h` | `30m` | `30m` | default | `0.15` | `true` | Native `label_clock` | `7` | `k=24` continuous + indicator covariates |

*Notes:*
- Stream B's 90th-percentile head is an `ewridge` + asymmetric conformal head (not `quantile`); Stream B's `quantile` regressions are on `b1_q286`, `b2_q286`, `b1_q50`, and `b2_q50`.
- Serialized state size on Stream A (`a_q905`) increased from `209.9 KB` (`2.2.0`) to `282.3 KB` (`2.3.0`, `+34.5%`). All banks had `solve_failures = 0`, `NaN = 0`, and `0` `bank.check()` errors.

---

## 2. Exact Check Loss (Pinball Loss), MAE, and Empirical Coverage (`2.2.0` vs `2.3.0`)

Check loss is reported in standard pinball form: $\rho_\tau(y - \hat{y}) = \max(\tau (y - \hat{y}), (\tau - 1)(y - \hat{y}))$. Empirical coverage is $P(y \le \hat{y})$.

### 2.1 Stream A — Direct Pre-Postproc `a_q905` ($\tau = 0.905$, 2d Warm OOS, `n = 979,521`)

Target-space check loss (`pb_z`, on normalized target $z$) and physical-unit check loss (`pb_m`, after multiplying by $\sqrt{0.20 + h}$):

| Slice | `n` | `pb_z` (`2.2.0 -> 2.3.0`, $\Delta\%$) | `pb_m` (`2.2.0 -> 2.3.0`, $\Delta\%$) | Cov $P(y \le \hat{y})$ (`2.2.0 -> 2.3.0`) | Mean $\hat{z}$ (`2.2.0 -> 2.3.0`) |
|---|---:|---|---|---|---|
| **All direct rows** | `979,521` | `0.11418 -> 0.11778` (**`+3.15%`**) | `0.39335 -> 0.40676` (**`+3.41%`**) | `90.65% -> 90.60%` | — |
| Short horizon (`0–2m`) | `48,181` | `0.23218 -> 0.23466` (`+1.06%`) | `0.26793 -> 0.27080` (`+1.07%`) | `89.85% -> 89.81%` | — |
| Near horizon (`2–5m`) | `104,775` | `0.12903 -> 0.13287` (`+2.98%`) | `0.24929 -> 0.25658` (`+2.92%`) | `92.65% -> 92.56%` | — |
| Medium horizon (`5–10m`) | `175,714` | `0.11480 -> 0.11838` (`+3.12%`) | `0.32108 -> 0.33130` (`+3.18%`) | `92.31% -> 92.21%` | — |
| Long horizon (`10m+`) | `650,851` | `0.10289 -> 0.10653` (**`+3.53%`**) | `0.44534 -> 0.46143` (**`+3.61%`**) | `89.94% -> 89.90%` | — |
| Early morning (weekday) | `58,879` | `0.09200 -> 0.09839` (**`+6.95%`**) | `0.32235 -> 0.35033` (**`+8.68%`**) | `92.26% -> 92.20%` | `0.5290 -> 0.6114` |
| Overnight | `184,339` | `0.14555 -> 0.15467` (**`+6.27%`**) | `0.50838 -> 0.54029` (**`+6.28%`**) | `90.08% -> 90.51%` | `1.0058 -> 1.1422` |
| Evening (weekday) | `152,347` | `0.11597 -> 0.11887` (`+2.50%`) | `0.38344 -> 0.39495` (`+3.00%`) | `90.18% -> 89.95%` | `0.5795 -> 0.6368` |
| PM peak (weekday) | `168,176` | `0.10762 -> 0.11005` (`+2.25%`) | `0.36847 -> 0.37772` (`+2.51%`) | `90.88% -> 90.85%` | `0.6509 -> 0.6726` |
| AM peak (weekday) | `148,050` | `0.10163 -> 0.10322` (`+1.57%`) | `0.35068 -> 0.35734` (`+1.90%`) | `90.65% -> 89.99%` | `0.5941 -> 0.6018` |
| Midday (weekday) | `267,730` | `0.10752 -> 0.10903` (`+1.40%`) | `0.37464 -> 0.37987` (`+1.39%`) | `90.81% -> 90.85%` | `0.6594 -> 0.6808` |

*End-to-end 7-day Stream A (`8.04M` rows, all 9 time-of-day regimes):* 8 of 9 regimes regressed (`Early morning weekday +4.61%`, `Early morning weekend +3.00%`, `Overnight +2.17%`, `Holiday/off-normal +2.00%`, `PM peak +1.63%`, `Evening +1.48%`, `Midday +1.23%`, `AM peak +0.58%`; only `Weekend day/eve -1.25%`), with overall `pb_m` `0.37459 -> 0.37952 (+1.32%)`, empirical coverage `93.00% -> 92.82%`, and `tail_p95` widening `6.7 -> 7.2`. Notice that in `Early morning (weekday)`, mean $\hat{z}$ jumped `+15.6%` (`0.5290 -> 0.6114`) while coverage stayed flat (`92.26% -> 92.20%`) — a direct signature of excess prediction variance.

### 2.2 Stream B — Direct `b1_q286` & `b2_q286` ($\tau = 0.285714$, 6d Warm OOS, `43.69M` Rows)

Values are in seconds (`check_loss_s = asym_regret_s / 3.5`). Direct `q286` heads regressed on **9/9 time-of-day regimes** and shifted mean bias further negative while inflating MAE:

| Sub-stream / Time-of-Day Regime | `n` | Check Loss $\rho_{0.2857}$ (s) (`2.2.0 -> 2.3.0`, $\Delta\%$) | MAE (s) (`2.2.0 -> 2.3.0`, $\Delta\%$) | Mean Bias $\hat{y}-y$ (s) (`2.2.0 -> 2.3.0`) |
|---|---:|---|---|---|
| **Sub-stream B1 (`b1_q286`) Overall** | `31,413,477` | `42.282 -> 43.053` (**`+1.82%`**) | `118.84 -> 122.35` (`+2.96%`) | `-80.0 -> -84.5` |
| — AM peak | `5,544,924` | `40.138 -> 41.007` (`+2.17%`) | `112.35 -> 115.57` (`+2.86%`) | `-74.9 -> -78.4` |
| — Midday | `7,134,972` | `44.833 -> 45.337` (`+1.12%`) | `125.01 -> 129.76` (`+3.81%`) | `-82.4 -> -91.2` |
| — PM peak | `4,446,567` | `48.186 -> 48.606` (`+0.87%`) | `131.92 -> 137.49` (`+4.22%`) | `-83.0 -> -94.0` |
| — Evening / Overnight | `5,802,366` | `40.502 -> 41.542` (`+2.57%`) | `114.32 -> 116.87` (`+2.23%`) | `-77.7 -> -78.8` |
| — Weekend | `8,484,648` | `39.657 -> 40.629` (`+2.45%`) | `114.10 -> 116.20` (`+1.84%`) | `-81.3 -> -81.7` |
| **Sub-stream B2 (`b2_q286`) Overall** | `12,275,531` | `68.088 -> 70.139` (**`+3.01%`**) | `192.02 -> 201.02` (`+4.69%`) | `-130.3 -> -141.4` |
| — AM peak | `2,138,122` | `58.870 -> 60.520` (`+2.80%`) | `165.93 -> 169.61` (`+2.22%`) | `-112.4 -> -113.2` |
| — Midday | `2,435,591` | `71.066 -> 73.051` (`+2.79%`) | `199.80 -> 210.78` (`+5.49%`) | `-134.6 -> -150.8` |
| — PM peak | `1,506,554` | `79.509 -> 80.860` (`+1.70%`) | `226.42 -> 234.48` (`+3.56%`) | `-157.3 -> -169.8` |
| — Evening / Overnight | `2,573,503` | `68.956 -> 72.371` (**`+4.95%`**) | `192.42 -> 207.47` (`+7.82%`) | `-127.2 -> -146.4` |
| — Weekend | `3,621,761` | `66.171 -> 67.800` (`+2.46%`) | `187.60 -> 194.50` (`+3.68%`) | `-128.9 -> -137.3` |
| **Combined `q286` (9-regime worst slices)** | `43.69M` | Holiday/off-norm **`+4.72%`**, Overnight **`+4.69%`**, Early wkd **`+4.43%`**, Early wknd **`+3.03%`** | Holiday `+7.72%`, Overnight `+6.14%`, Early wkd `+4.97%` | 9/9 regimes worse |

### 2.3 Stream C — Unblended Single-Head & Regime Metrics ($\tau = 0.2857$ and $\tau = 0.90$)

#### Stream C1 Single-Head Breakdown (`12d` Warm OOS, Days 5–16, `n = 190,562`)

Comparing `c1_q90_pool` / `c1_q90_grp1` (which mix short & long horizons in each group) against `c1_q90_grp2` (which isolates horizons into separate groups) cleanly separates the two compounding effects — **both** show `2.0×–2.8×` prediction dispersion inflation, and mixing heteroscedastic scales multiplies the short-horizon blowup to `4.4×`:

| Single Head ($\tau$) | Slice | `n` | Check Loss (`2.2.0 -> 2.3.0`, $\Delta\%$) | MAE (`2.2.0 -> 2.3.0`, $\Delta\%$) | Cov $P(y \le \hat{y})$ (`2.2.0 -> 2.3.0`) | `std(pred)` (`2.2.0 -> 2.3.0`) |
|---|---|---:|---|---|---|---|
| **`c1_q90_pool`** (`0.90`, `96h`) | All OOS | `190,562` | `0.64187 -> 0.74347` (**`+15.83%`**) | `3.569 -> 4.552` (`+27.5%`) | `89.80% -> 88.09%` | `1.495 -> 3.800` (**`2.5×`**) |
| | Short (`0–2m`) | `4,558` | `0.26387 -> 0.40771` (**`+54.51%`**) | `2.241 -> 3.402` (`+51.8%`) | `97.41% -> 90.13%` | `0.908 -> 4.030` (**`4.4×`**) |
| | Long (`15m+`) | `126,406` | `0.72562 -> 0.81692` (`+12.58%`) | `3.931 -> 4.864` (`+23.7%`) | `88.93% -> 88.27%` | `1.272 -> 3.632` (**`2.9×`**) |
| **`c1_q90_grp1`** (`0.90`, `72h`) | All OOS | `190,562` | `0.62052 -> 0.71231` (**`+14.79%`**) | `3.328 -> 4.327` (`+30.0%`) | `89.14% -> 88.27%` | `1.811 -> 3.945` (**`2.2×`**) |
| | Short (`0–2m`) | `4,558` | `0.26010 -> 0.38570` (**`+48.29%`**) | `2.163 -> 3.397` (`+57.0%`) | `97.08% -> 92.72%` | `1.077 -> 3.950` (**`3.7×`**) |
| | Near (`2–5m`) | `13,572` | `0.32188 -> 0.45707` (**`+42.00%`**) | `2.335 -> 3.589` (`+53.7%`) | `94.04% -> 89.75%` | `1.153 -> 3.955` (**`3.4×`**) |
| **`c1_q90_grp2`** (`0.90`, horizon-grouped) | All OOS | `190,562` | `0.62998 -> 0.71607` (**`+13.67%`**) | `3.475 -> 4.307` (`+23.9%`) | `89.44% -> 88.69%` | `1.875 -> 3.918` (**`2.1×`**) |
| | Short (`0–2m`) | `4,558` | `0.21193 -> 0.22883` (`+7.97%`) | `1.534 -> 1.875` (`+22.3%`) | `95.81% -> 96.71%` | `0.787 -> 1.610` (**`2.0×`**) |
| | Long (`15m+`) | `126,406` | `0.71706 -> 0.83153` (**`+15.96%`**) | `3.978 -> 4.993` (`+25.5%`) | `89.35% -> 87.99%` | `1.550 -> 4.130` (**`2.7×`**) |
| **`c1_q286_grp1`** (`0.2857`, `96h`) | All OOS | `190,562` | `0.81175 -> 0.84499` (`+4.09%`) | `2.478 -> 2.522` (`+1.8%`) | `29.48% -> 28.11%` | `0.587 -> 1.153` (**`2.0×`**) |
| | Short (`0–2m`) | `4,558` | `0.29453 -> 0.44348` (**`+50.57%`**) | `0.856 -> 1.099` (`+28.4%`) | `34.99% -> 36.51%` | `0.443 -> 1.150` (**`2.6×`**) |
| | Near (`2–5m`) | `13,572` | `0.42787 -> 0.52212` (**`+22.03%`**) | `1.153 -> 1.310` (`+13.6%`) | `37.42% -> 36.95%` | `0.475 -> 1.175` (**`2.5×`**) |
| **`c1_q286_grp2`** (`0.2857`, horizon-grouped) | All OOS | `190,562` | `0.82308 -> 0.84683` (`+2.89%`) | `2.494 -> 2.513` (`+0.8%`) | `29.46% -> 28.46%` | `0.577 -> 1.105` (**`1.9×`**) |
| | Long (`15m+`) | `126,406` | `0.92742 -> 0.96222` (`+3.75%`) | `2.825 -> 2.857` (`+1.1%`) | `29.40% -> 28.05%` | `0.562 -> 1.240` (**`2.2×`**) |

#### Stream C1 by Time-of-Day Regime (`c1_q90` blended & `c1_q90_grp1_24h` single-head)

| Time-of-Day Regime | `n` | Blend $\rho_{0.90}$ (`2.2.0 -> 2.3.0`, $\Delta\%$) | Blend Cov (`2.2.0 -> 2.3.0`) | `24h` Single $\rho_{0.90}$ (`2.2.0 -> 2.3.0`, $\Delta\%$) | `24h` Cov (`2.2.0 -> 2.3.0`) |
|---|---:|---|---|---|---|
| Early morning (weekend) | `5,219` | `0.3959 -> 0.5200` (**`+31.35%`**) | `97.28% -> 97.28%` | `0.4305 -> 0.6044` (**`+40.39%`**) | `96.46% -> 96.28%` |
| Evening (weekday) | `26,249` | `0.9656 -> 1.2772` (**`+32.27%`**) | `92.31% -> 92.17%` | `0.9592 -> 1.2822` (**`+33.67%`**) | `91.75% -> 90.83%` |
| Early morning (weekday) | `15,253` | `0.5139 -> 0.6309` (**`+22.77%`**) | `94.82% -> 93.34%` | `0.5100 -> 0.6781` (**`+32.96%`**) | `93.27% -> 90.63%` |
| Overnight | `10,377` | `1.2733 -> 1.5867` (**`+24.61%`**) | `84.23% -> 86.88%` | `1.2661 -> 1.6216` (**`+28.08%`**) | `83.66% -> 83.86%` |
| Weekend day/evening | `35,157` | `1.1049 -> 1.3600` (`+23.09%`) | `88.70% -> 89.87%` | `1.0943 -> 1.3313` (`+21.66%`) | `87.10% -> 87.49%` |
| Midday (weekday) | `35,649` | `0.5518 -> 0.6195` (`+12.27%`) | `92.17% -> 91.63%` | `0.5525 -> 0.6319` (`+14.37%`) | `91.90% -> 90.48%` |
| AM peak (weekday) | `28,470` | `0.8159 -> 0.9039` (`+10.79%`) | `87.64% -> 88.76%` | `0.8330 -> 0.9668` (`+16.06%`) | `85.25% -> 86.12%` |
| PM peak (weekday) | `34,188` | `0.8920 -> 0.9056` (`+1.52%`) | `88.18% -> 87.77%` | `0.9140 -> 0.9510` (`+4.05%`) | `85.88% -> 84.38%` |

#### Stream C2 & C3 Highlights (Well-Behaved Groups in `2.2.0`)
- **Stream C2 `c2_q286` (`683.9k` OOS, $\tau=0.2857$):** overall check loss `0.36429 -> 0.40857 (+12.16%)`, MAE `1.028 -> 1.137 (+10.6%)`; `2–5m` check loss `+20.50%`, `Overnight +15.36%`.
- **Stream C2 `c2_q90_168h` (well-behaved groups, $\tau=0.90$):** Domain 1 (`n=172.0k`) check loss `0.1639 -> 0.1976 (+20.56%)`, coverage `88.03% -> 84.47%` (`0–2m`: `+18.29%`, cov `88.88% -> 83.19%`); Domain 2 (`n=190.2k`) check loss `0.1862 -> 0.2039 (+9.51%)`, cov `89.05% -> 88.40%`. *(On a third unstable domain, `2.3.0` cured a `2.2.0` IRLS blowup `78,180 -> 0.4896`.)*
- **Stream C3 `c3_q90_24h` (`1.11M` OOS, $\tau=0.90$, well-behaved in `2.2.0`):** overall check loss `0.2347 -> 0.2551 (+8.69%)`, cov `90.63% -> 87.89%`; `0–2m` `+11.69%` (`cov 90.91% -> 88.24%`), `2–5m` `+9.63%`, disrupted slice `+28.38%`. *(On `c3_q90_72h`, `2.3.0` cured a `2.2.0` IRLS blowup `52.78 -> 0.2461`.)*

---

## 3. Empirically Measured Residual Autocorrelation, Label Delay & In-Flight Concurrency

Measured directly on recent 2–4 day archived slices of each production stream (pooled within-group Pearson ACF at lags `1, 5, 10, 30, 60`, both in `clock` arrival order and in `label_clock` / settlement order, plus exceedance-indicator $1(r \le q_\tau)$ ACF, exact sweep-line concurrent rows in flight per group, and residual skew/kurtosis):

| Stream (Sample `n`, Groups) | Ordering | Lag 1 | Lag 5 | Lag 10 | Lag 30 | Lag 60 | Label Delay (`P50` / `P90` / `P99` / `max`) | In-Flight Rows / Group (`P50` / `P90` / `max`) | Residual Shape (`skew` / `kurt` / Scale Ratio) |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| **Stream A** (`450k`, 2d, `y_z`) | `clock` order (resid) | **`0.277`** | `0.131` | `0.076` | `0.024` | `0.014` | Raw arr: `13.3 / 26.3 / 33.0 / 51.0m` | Raw: `710 / 1,350 / 2,056` | `skew = +5.38`, `kurt = 179.2` |
| | `label_clock` (raw arr) | **`0.228`** | `0.135` | `0.072` | `0.032` | `0.027` | Ext hold: **`37.0 / 50.0 / 52.0 / 52.0m`** | Ext hold: **`1,963 / 3,477 / 4,716`** | Short vs Long IQR: `0.87 vs 2.40` (`2.8×`) |
| | `1(r <= q_0.905)` (`clock`) | **`0.201`** | `0.122` | `0.066` | `0.015` | `0.014` | | | Short vs Long P90: `0.70 vs 2.73` (`3.9×`) |
| **Stream B1** (`558k`, 2d, active) | `clock` order (resid) | `0.181` | `0.085` | `0.055` | `0.034` | `0.029` | **`30.0 / 31.5 / 41.5 / 61.7m`** | **`5,977 / 9,538 / 11,634`** *(sampled)* | `skew = +2.52`, `kurt = 16.9` |
| | **`label_clock` (settle)** | **`0.512`** | **`0.421`** | **`0.385`** | **`0.324`** | **`0.276`** | | *(full prod: up to ~`900k` held across bank)* | |
| | `1(r <= q_0.286)` (settle) | `0.147` | `0.088` | `0.072` | `0.058` | `0.052` | | | |
| | `1(r <= q_0.50)` (settle) | `0.200` | `0.142` | `0.124` | `0.110` | `0.097` | | | |
| **Stream B2** (`56k`, 2d, queued) | `clock` order (resid) | `0.396` | `0.055` | `0.048` | `0.024` | `0.020` | **`30.0 / 33.5 / 43.3 / 61.7m`** | `741 / 1,216 / 1,912` *(sampled)* | `skew = +1.62`, `kurt = 11.0` |
| | **`label_clock` (settle)** | **`0.464`** | **`0.264`** | **`0.224`** | `0.118` | `0.034` | | | |
| | `1(r <= q_0.286)` (settle) | **`0.273`** | `0.080` | `0.068` | `0.043` | `0.009` | | | |
| **Stream C1** (`44.5k`, 4d) | `clock` order (resid) | `0.311` | `0.377` | `0.410` | `0.263` | `0.162` | **`27.1 / 45.7 / 54.7 / 72.9m`** | `46 / 91 / 176` | `skew = +2.27`, `kurt = 11.1` |
| | **`label_clock` (settle)** | **`0.923`** | **`0.678`** | **`0.444`** | **`0.243`** | `0.101` | | | Short vs Long IQR: `0.70 vs 3.22` (`4.6×`) |
| | `1(r <= q_0.90)` (settle) | **`0.914`** | **`0.639`** | **`0.379`** | `0.184` | `0.094` | | | Short vs Long P90: `1.58 vs 6.22` (`3.9×`) |
| | `1(r <= q_0.286)` (settle) | **`0.803`** | **`0.537`** | **`0.342`** | `0.066` | `0.032` | | | |
| **Stream C2** (`84.2k`, 3d) | `clock` order (resid) | `0.109` | `0.139` | `0.280` | `0.206` | `0.178` | **`38.7 / 62.3 / 69.3 / 80.9m`** | `174 / 365 / 936` | `skew = -0.31`, `kurt = 4.5` |
| | **`label_clock` (settle)** | **`0.922`** | **`0.720`** | **`0.542`** | **`0.242`** | **`0.206`** | | | |
| | `1(r <= q_0.90)` (settle) | **`0.943`** | **`0.799`** | **`0.645`** | `0.178` | `0.073` | | | |
| | `1(r <= q_0.286)` (settle) | **`0.892`** | **`0.668`** | **`0.491`** | `0.199` | `0.172` | | | |

**Key structural observation:** Sorting by `label_clock` (the exact order rows enter `learn()` once un-embargoed!) **clusters all 10–30 repeated polls of each single entity event into a contiguous run of nearly identical residuals and exceedance signs** (`lag-1 ACF = 0.92` on C1/C2, `0.51` on B1). Even without `label_clock` (Stream A), localized transient disruption bursts create `lag-1 ACF = 0.28` (`0.20` on the `0.905` exceedance indicator) while labels settle `37m` (`P50`) after prediction time.

---

## 4. Temporal Trajectory (Cold Start vs. Steady-State Persistence)

The regression is **not** a transient startup artifact — across all three streams, `2.3.0` matches or beats `2.2.0` on Day 1 cold start, then crosses over by Day 2 and remains **persistently worse for the entire steady-state horizon (through Day 16)**:

### 4.1 Stream C1 Day-by-Day Trajectory (`c1_q90_grp1` & `c1_q286_grp1`, Day 1 Cold Start -> Day 16 Steady State)

| Day | `n` | `c1_q90_grp1` Check Loss (`2.2.0 -> 2.3.0`, $\Delta\%$) | `q90` Cov (`2.2.0 -> 2.3.0`) | `q90` `std(pred)` (`2.2.0 -> 2.3.0`) | `c1_q286_grp1` Check Loss (`2.2.0 -> 2.3.0`, $\Delta\%$) | `q286` `std(pred)` (`2.2.0 -> 2.3.0`) |
|---|---:|---|---|---|---|---|
| **Day 1 (cold)** | `18,974` | `0.97637 -> 0.80726` (**`-17.32%` win**) | `73.3% -> 84.5%` | `16.73 -> 4.11` | `0.95031 -> 0.98637` (`+3.79%`) | `0.90 -> 1.51` |
| **Day 2** | `21,018` | `0.90564 -> 0.93386` (**`+3.12%`**) | `83.8% -> 87.9%` | `11.32 -> 5.47` | `0.85662 -> 0.88713` (`+3.56%`) | `0.71 -> 1.06` |
| **Day 3** | `21,055` | `0.72893 -> 0.80736` (**`+10.76%`**) | `87.6% -> 87.3%` | `5.01 -> 4.21` | `0.78659 -> 0.82922` (`+5.42%`) | `0.65 -> 1.08` |
| **Day 4** | `20,717` | `0.57045 -> 0.64370` (**`+12.84%`**) | `88.6% -> 88.6%` | `2.19 -> 3.22` | `0.71448 -> 0.76169` (`+6.61%`) | `0.61 -> 1.02` |
| **Day 5 (OOS)** | `20,436` | `0.50992 -> 0.59024` (**`+15.75%`**) | `91.4% -> 89.0%` | `1.72 -> 3.58` | `0.63539 -> 0.66755` (`+5.06%`) | `0.57 -> 0.88` |
| **Day 6** | `12,342` | `0.67182 -> 0.80686` (**`+20.10%`**) | `87.1% -> 87.7%` | `1.79 -> 3.84` | `0.91374 -> 0.92971` (`+1.75%`) | `0.62 -> 1.06` |
| **Day 7** | `11,045` | `0.79735 -> 0.90998` (**`+14.13%`**) | `87.9% -> 87.9%` | `2.00 -> 5.22` | `1.25343 -> 1.27511` (`+1.73%`) | `0.70 -> 1.48` |
| **Day 8** | `18,705` | `0.49946 -> 0.58459` (**`+17.04%`**) | `91.3% -> 88.5%` | `1.66 -> 3.45` | `0.66204 -> 0.69670` (`+5.24%`) | `0.57 -> 1.12` |
| **Day 9** | `20,665` | `0.68952 -> 0.80871` (**`+17.29%`**) | `86.9% -> 87.1%` | `1.69 -> 4.14` | `0.86562 -> 0.91115` (`+5.26%`) | `0.62 -> 1.07` |
| **Day 10** | `20,930` | `0.67803 -> 0.75805` (**`+11.80%`**) | `86.7% -> 87.2%` | `1.67 -> 3.36` | `0.80167 -> 0.83183` (`+3.76%`) | `0.59 -> 1.00` |
| **Day 11** | `21,381` | `0.59780 -> 0.66539` (**`+11.31%`**) | `88.0% -> 88.4%` | `1.81 -> 3.57` | `0.95824 -> 1.00231` (`+4.60%`) | `0.59 -> 1.53` |
| **Day 12** | `20,563` | `0.80951 -> 0.95428` (**`+17.88%`**) | `87.4% -> 87.6%` | `1.85 -> 5.24` | `0.89223 -> 0.92720` (`+3.92%`) | `0.57 -> 1.21` |
| **Day 13** | `12,478` | `0.54491 -> 0.63443` (**`+16.43%`**) | `91.0% -> 89.6%` | `1.97 -> 3.78` | `0.79324 -> 0.83789` (`+5.63%`) | `0.60 -> 1.14` |
| **Day 14** | `10,771` | `0.56699 -> 0.63274` (**`+11.60%`**) | `88.7% -> 88.3%` | `2.00 -> 3.03` | `0.74480 -> 0.76319` (`+2.47%`) | `0.59 -> 0.95` |
| **Day 15** | `18,822` | `0.49483 -> 0.54378` (**`+9.89%`**) | `93.3% -> 89.6%` | `1.86 -> 3.24` | `0.61205 -> 0.64267` (`+5.00%`) | `0.49 -> 0.90` |
| **Day 16 (part)** | `2,424` | `0.53533 -> 0.55218` (`+3.15%`) | `94.7% -> 91.8%` | `1.88 -> 2.88` | `0.51873 -> 0.52927` (`+2.03%`) | `0.51 -> 0.78` |

### 4.2 Stream B & Stream A Day-by-Day Trajectories

- **Stream B (8 calendar days across Window 1 [sparse cold start] + Window 2 [warm steady start]):**
  - `b1_q286` ($\Delta\%$ check loss by day): Day 1 (sparse cold start) `-1.72%`, Day 2 **`+2.31%`**, Day 3 **`+1.51%`**, Day 4 **`+0.46%`**, Day 5 **`+4.66%`**, Day 6 **`+3.11%`**, Day 7 **`+1.72%`**, Day 8 **`+2.37%`**. Window 1 overall `+1.30%` (`43.83 -> 44.40s`); Window 2 (warm) overall **`+2.55%`** (`40.29 -> 41.31s`).
  - `b2_q286` ($\Delta\%$ check loss by day, **8/8 days worse**): Day 1 **`+5.02%`**, Day 2 **`+3.65%`**, Day 3 **`+3.12%`**, Day 4 **`+2.48%`**, Day 5 **`+3.18%`**, Day 6 **`+3.26%`**, Day 7 **`+1.61%`**, Day 8 **`+2.94%`**. Window 1 overall **`+3.29%`** (`71.26 -> 73.60s`); Window 2 overall **`+2.66%`** (`64.43 -> 66.14s`).
- **Stream A (8 calendar days, end-to-end 7-day OOS after 24h warmup):**
  - Day 1 (partial boundary) `-0.59%`, Day 2 **`+3.46%`**, Day 3 **`+1.18%`**, Day 4 **`+1.58%`**, Day 5 **`+2.58%`**, Day 6 **`+0.73%`**, Day 7 `-1.71%` (calm weekend), Day 8 **`+0.66%`**.

---

## 5. Self-Contained Synthetic Python Reproducer (`repro_quantile_220_vs_230.py`, 119 lines)

The script below uses **only** `numpy`, `polars`, and `rheon` (zero external files, zero warnings, ~2s runtime) and tests **both** failure regimes alongside exact **identical-marginal i.i.d. controls**:
- **Scenario A (`SCENARIO_A_BURSTS_EMBARGO` vs `SCENARIO_A_IID_CONTROL`):** Standardized short-HL `tau=0.905` (`half_life="8h"`, `quantile_eps=0.18`, `ridge=0.25`, `embargo="35m"`, `quantile_refit_rows=0`, `k=11`) with transient clustered bursts — reproduces Stream A.
- **Scenario B (`SCENARIO_B_CLUSTERED_LCLK` vs `SCENARIO_B_IID_CONTROL`):** Multi-observation delayed-settlement episodes (`label_clock`, `half_life="48h"`, `ridge=0.25`, `standardize=False`, `quantile_refit_rows=0`, `k=8`) at $\tau = 0.90$ and $\tau = 0.2857$ with heteroscedastic skewed noise — reproduces Streams B & C.

### Verified Output (`rheon==2.2.0` vs `rheon==2.3.0`)

| Scenario / Spec | Slice | Check Loss (`2.2.0 -> 2.3.0`, $\Delta\%$) | MAE (`2.2.0 -> 2.3.0`) | Cov (`2.2.0 -> 2.3.0`) | `std(pred)` (`2.2.0 -> 2.3.0`) |
|---|---|---|---:|---|---|
| **Scenario A (Bursts + 35m embargo, `q905`)** | `steady_all` | `0.09014 -> 0.09477` (**`+5.14%`**) | `0.6165 -> 0.6888` (`+11.7%`) | `90.23% -> 90.91%` | `0.652 -> 0.706` |
| | `low_scale` | `0.09089 -> 0.09604` (**`+5.67%`**) | `0.7318 -> 0.7986` (`+9.1%`) | `93.34% -> 93.80%` | `0.542 -> 0.597` |
| | `high_scale` | `0.09005 -> 0.09403` (**`+4.42%`**) | `0.5555 -> 0.6273` (`+12.9%`) | `88.33% -> 89.21%` | `0.579 -> 0.639` |
| **Scenario A — I.I.D. Control (`q905`)** | `steady_all` | `0.09034 -> 0.09031` (**`-0.03%`**) | `0.6232 -> 0.6222` | `90.47% -> 90.46%` | `0.650 -> 0.651` |
| **Scenario B (Clustered `label_clock`, `q90`)** | `steady_all` | `0.51043 -> 0.53914` (**`+5.62%`**) | `3.1651 -> 3.5600` (`+12.5%`) | `89.01% -> 89.04%` | `2.129 -> 2.633` (`+24%`) |
| | `low_scale` | `0.18905 -> 0.25130` (**`+32.93%`**) | `1.6195 -> 2.0803` (`+28.5%`) | `95.64% -> 91.97%` | `1.036 -> 1.877` (**`+81%`**) |
| **Scenario B (Clustered `label_clock`, `q286`)** | `steady_all` | `0.74737 -> 0.75399` (`+0.89%`) | `2.1229 -> 2.1663` (`+2.0%`) | `28.05% -> 27.99%` | `1.090 -> 1.390` (`+28%`) |
| | `low_scale` | `0.24649 -> 0.33499` (**`+35.90%`**) | `0.6595 -> 0.8643` (`+31.1%`) | `33.07% -> 35.30%` | `1.020 -> 1.327` (`+30%`) |
| **Scenario B — I.I.D. Control (`q90`)** | `steady_all` | `0.49019 -> 0.48990` (**`-0.06%`**) | `3.2032 -> 3.1844` | `90.36% -> 90.16%` | `2.201 -> 2.210` |
| | `low_scale` | `0.17671 -> 0.17462` (**`-1.18%`**) | `1.5889 -> 1.5591` | `97.03% -> 96.67%` | `1.027 -> 1.036` |
| **Scenario B — I.I.D. Control (`q286`)** | `steady_all` | `0.74353 -> 0.74346` (**`-0.01%`**) | `2.0995 -> 2.0924` | `28.59% -> 28.83%` | `1.085 -> 1.088` |

*(Note: On both i.i.d. controls, `2.3.0` matches or slightly improves upon `2.2.0` across all metrics; adding serial clustering + settlement delay with identical marginals immediately triggers the `+5%..+36%` check-loss regression and prediction-dispersion inflation.)*

### Script (`repro_quantile_220_vs_230.py`)

```python
#!/usr/bin/env python3
"""Self-contained synthetic reproducer for rheon 2.2.0 -> 2.3.0 steady-state quantile accuracy loss.

Zero external data or proprietary dependencies (requires only numpy, polars, rheon).
Run identically under rheon==2.2.0 and rheon==2.3.0 to compare steady-state check loss, MAE,
empirical coverage P(y <= pred), prediction dispersion std(pred), and paired i.i.d. controls.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
import numpy as np
import polars as pl
import rheon
import rheon.polars as rp


def check_loss(y: np.ndarray, yhat: np.ndarray, tau: float) -> float:
    e = y - yhat
    return float(np.mean(np.where(e >= 0.0, tau * e, (tau - 1.0) * e)))


def report(title: str, df: pl.DataFrame, specs: list[dict], taus: list[tuple[str, float]],
           warmup_col: str, warmup_min: int, slice_col: str, lo: float, hi: float) -> None:
    bank = rp.ModelBank(specs)
    out = pl.concat(list(bank.fit_predict_batches(df.lazy(), chunk_size=25_000)), rechunk=True)
    ss = out.filter(pl.col(warmup_col) >= warmup_min)
    y, h = ss["y"].to_numpy(), ss[slice_col].to_numpy()
    print(f"\n=== {title} | rheon=={rheon.__version__} ===")
    for name, tau in taus:
        p = ss[name].struct.field("pred_y").to_numpy()
        m = np.isfinite(p)
        for lbl, sm in [("steady_all", m), ("low_scale", m & (h < lo)), ("high_scale", m & (h >= hi))]:
            cl = check_loss(y[sm], p[sm], tau)
            mae = float(np.mean(np.abs(y[sm] - p[sm])))
            cov = 100.0 * float(np.mean(y[sm] <= p[sm]))
            print(f"  {name:5s} {lbl:10s}: check={cl:.5f}  mae={mae:.4f}  cov={cov:5.2f}%  std_pred={np.std(p[sm]):.3f}")


def run_scenario_a(*, clustered: bool, seed: int = 42) -> None:
    """Short-HL standardized tau=0.905 with transient group bursts & fixed 35m settlement embargo."""
    rng = np.random.default_rng(seed)
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    n_ticks, rpt, n_groups = 2016, 40, 4  # 7 days @ 5-min ticks, 80,640 rows
    burst = np.zeros((n_ticks, n_groups))
    for g in range(n_groups):
        b = 0.0
        for t in range(n_ticks):
            b = 0.55 * b + (rng.exponential(1.2) if rng.random() < 0.08 else 0.0)
            burst[t, g] = b
    n = n_ticks * rpt
    t_idx = np.repeat(np.arange(n_ticks), rpt)
    grp = np.tile(np.repeat(np.arange(n_groups), rpt // n_groups), n_ticks)
    hor = rng.uniform(0.5, 22.0, size=n)
    X = rng.normal(0.0, 1.0, size=(n, 11))
    X[:, 0] = (hor - 10.0) / 6.0
    sh = burst[t_idx, grp] if clustered else burst[rng.integers(0, n_ticks, size=n), grp]
    beta = np.array([0.45, 0.35, 0.30, 0.25, 0.20, 0.15, 0.12, 0.18, 0.14, 0.10, 0.22])
    y = np.clip(X @ beta + 0.45 * sh + (np.exp(rng.normal(0.0, 0.55, size=n)) - 1.16) * 0.45, -6.0, 14.0)
    cols = {"clock": [t0 + timedelta(minutes=5 * int(t)) for t in t_idx],
            "grp": [f"g{int(g)}" for g in grp], "hor": hor, "tick": t_idx, "y": y}
    for j in range(11):
        cols[f"f{j}"] = X[:, j]
    specs = [rp.spec.quantile("q905", targets=["y"], features=[f"f{j}" for j in range(11)],
                              quantile=0.905, quantile_eps=0.18, quantile_refit_rows=0, ridge=0.25,
                              standardize=True, solve_every="15m", half_life="8h",
                              gap_cap="45m", embargo="35m", group="grp", clock="clock")]
    tag = "SCENARIO_A_BURSTS_EMBARGO" if clustered else "SCENARIO_A_IID_CONTROL"
    report(tag, pl.DataFrame(cols), specs, [("q905", 0.905)], "tick", 288, "hor", 3.0, 10.0)


def run_scenario_b(*, clustered: bool, seed: int = 42) -> None:
    """Multi-observation delayed-settlement episodes (label_clock) with heteroscedastic skewed noise."""
    rng = np.random.default_rng(seed)
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    n_ep, polls, n_groups = 4500, 12, 4  # 10 days, 54,000 rows, 12 correlated polls/episode
    ep_start = np.sort(rng.uniform(0.0, 10.0 * 86400.0, size=n_ep))
    ep_grp = rng.integers(0, n_groups, size=n_ep)
    ep_shock, ar = np.zeros(n_ep), np.zeros(n_groups)
    for i in range(n_ep):
        g = ep_grp[i]
        ar[g] = 0.72 * ar[g] + rng.normal(0.0, 0.75)
        ep_shock[i] = ar[g] + (np.exp(rng.normal(0.0, 0.75)) - 1.32)
    n = n_ep * polls
    ep_id, grp = np.repeat(np.arange(n_ep), polls), np.repeat(ep_grp, polls)
    hor = np.clip(np.tile(np.linspace(24.0, 0.8, polls), n_ep) + rng.uniform(-0.3, 0.3, size=n), 0.2, 30.0)
    settle_s = np.repeat(ep_start, polls) + 27.0 * 60.0
    poll_s = settle_s - hor * 60.0 - 180.0
    x_ep = rng.normal(0.0, 1.0, size=(n_ep, 7))
    X7 = (x_ep[ep_id] + rng.normal(0.0, 0.4, size=(n, 7))) if clustered else rng.normal(0.0, 1.08, size=(n, 7))
    X = np.column_stack([(hor - 12.0) / 7.0, X7])
    scale = 0.35 + 0.11 * hor
    beta = np.array([1.1, 0.6, -0.45, 0.5, 0.3, -0.35, 0.4, -0.25])
    if clustered:
        eps = scale * (0.88 * ep_shock[ep_id] + 0.30 * rng.normal(0.0, 1.0, size=n))
    else:
        raw_s = rng.normal(0.0, 0.75 / np.sqrt(1.0 - 0.72**2), size=n) + (np.exp(rng.normal(0.0, 0.75, size=n)) - 1.32)
        eps = scale * (0.88 * raw_s + 0.30 * rng.normal(0.0, 1.0, size=n))
    y = np.clip(X @ beta + eps, -10.0, 25.0)
    order = np.argsort(poll_s, kind="mergesort")
    lclk_s = settle_s[order] if clustered else (poll_s[order] + 180.0)
    cols = {"clock": [t0 + timedelta(seconds=float(s)) for s in poll_s[order]],
            "label_clock": [t0 + timedelta(seconds=float(s)) for s in lclk_s],
            "grp": [f"g{int(g)}" for g in grp[order]], "hor": hor[order],
            "day": ((poll_s[order] - poll_s[order][0]) // 86400.0).astype(np.int32) + 1, "y": y[order]}
    for j in range(8):
        cols[f"f{j}"] = X[order, j]
    common = dict(targets=["y"], features=[f"f{j}" for j in range(8)], half_life="48h", ridge=0.25,
                  standardize=False, quantile_refit_rows=0, group="grp", clock="clock",
                  label_clock="label_clock", gap_cap="45m", solve_every="15m")
    specs = [rp.spec.quantile("q90", quantile=0.90, **common), rp.spec.quantile("q286", quantile=0.2857, **common)]
    tag = "SCENARIO_B_CLUSTERED_LCLK" if clustered else "SCENARIO_B_IID_CONTROL"
    report(tag, pl.DataFrame(cols), specs, [("q90", 0.90), ("q286", 0.2857)], "day", 4, "hor", 3.0, 15.0)


if __name__ == "__main__":
    run_scenario_a(clustered=True)
    run_scenario_a(clustered=False)
    run_scenario_b(clustered=True)
    run_scenario_b(clustered=False)
```
