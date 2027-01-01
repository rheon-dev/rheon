<!-- kind: reference -->
# Regimes: what the detectors find, measured

Before relying on a regime or correlation detector, you need to know how accurately it recovers ground truth, how often it triggers false alarms under a stationary null, and where it breaks down. Every detector makes a concrete claim about a stream — whether correlations shifted, how long the current regime has persisted, or which hidden state generated a row. Those claims can only be verified when the underlying truth is known. [`rp.sim.regimes`](how-to/test-a-detector-on-known-truth.md) generates seeded streams alongside their exact ground-truth labels and regimes.

Five rheon models make structural claims about a stream: `deco`, `rcov`, `hmm`, `corrchange`, and `bocpd`. Alongside all five models, these experiments evaluate two methods for recovering correlations from [series that tick at their own times](how-to/align-series-that-tick-at-their-own-times.md): refresh-time sampling and the lagged co-moments of `ew_cov(lags=...)`. Each model's entry in [MODELS.md](MODELS.md) documents its equations and provides a runnable recipe on planted truth.

| section | question | measured on |
|---|---|---|
| [0. The short version](#0-the-short-version) | concise summary of each experiment's findings | |
| [1. Does `hmm` recover the stream that made it?](#1-does-hmm-recover-the-stream-that-made-it) | state-recovery accuracy by initialization method and regime-switching speed | `hmm` |
| [2. Is the monitor the size its paper says?](#2-is-the-monitor-the-size-its-paper-says) | empirical rejection rate under constant correlation | `corrchange`, `kind="monitor"` |
| [3. And is it the power its paper says?](#3-and-is-it-the-power-its-paper-says) | detection rate under a true correlation break | `corrchange`, `kind="monitor"` |
| [4. Where the heavy tails go: `D-hat`](#4-where-the-heavy-tails-go-d-hat) | accuracy and dispersion of the long-run variance denominator | `corrchange`, `kind="monitor"` |
| [5. Two changepoint detectors on the same break](#5-two-changepoint-detectors-on-the-same-break) | false-alarm rate on quiet streams versus detection delay after a break | `corrchange(kind="window")`, `bocpd` |
| [6. The Epps effect, and the two ways out](#6-the-epps-effect-and-the-two-ways-out) | correlation attenuation under asynchronous ticks and recovery accuracy | `rp.stream.refresh_time`, `ew_cov(lags=...)` |
| [7. `deco`: an equicorrelation that moves](#7-deco-an-equicorrelation-that-moves) | steady-state bias of `rho` and adaptation speed across regime switches | `deco` |
| [8. `rcov`: three estimators against each block's truth](#8-rcov-three-estimators-against-each-blocks-truth) | bias and RMSE under microstructure noise and asynchronous sampling | `rcov` |
| [9. The sequential detector against its paper](#9-the-sequential-detector-against-its-paper) | false-alarm rate per monitoring cycle across boundary parameters | `corrchange`, `kind="sequential"` |
| [10. Running them](#10-running-them) | commands and runtimes to reproduce every figure | |

**Every figure comes from `scripts/regime_experiments.py`, using deterministic seeded streams** ([10. Running them](#10-running-them)). Sections 1, 6, and 7 were run on 2026-09-27. Sections 2 through 4 and 9 were first run on 2026-09-28 after adopting the paper's Bartlett kernel weights `1 − l/γ`. They were re-run on 2026-11-22 after moving the monitor to its linear CUSUM form and the sequential detector to Fisher's scale (section 4 stayed identical because its denominator did not change). Sections 5, 8, and 9 were refreshed on 2026-12-13 after `bocpd` adopted `prior_level="birth"` and `mean_precision_prior=0.01`, `rcov` adopted its two-step Parzen-kernel IV pilot, and `corrchange(kind="sequential")` adopted exact Student-`t` boundary inversion and pooled lag-0 variance calibration.

## 0. The short version

**When initialized from data rows alone, `hmm` splits zero-mean streams by direction rather than covariance.** Its default initialization runs k-means over input rows, which cannot distinguish two zero-mean regimes that differ only in correlation. On single-regime streams, data-driven seeding classifies 55 % of rows into the true state (counting the initial 500 unpredicted warm-up rows). Starting from the true covariances lifts accuracy to 98 %. Across regime switches, covariance-initialized filters lock onto each new state in a median of 12 rows, whereas data-seeded filters miss every switch ([§1](#1-does-hmm-recover-the-stream-that-made-it)).

**Scale priors to match your data variance, because oversized priors blind both `hmm` and `bocpd`.** On returns with variance near 1.0, setting `hmm`'s `precision_prior` to 1.0 cuts every implied correlation in half, dropping true-state accuracy from 98 % to 58 %. Setting `bocpd`'s `covariance_prior` too wide similarly makes every observation look expected so genuine breaks go undetected ([its entry in MODELS.md](models/regimes.md#bocpd--how-long-has-this-regime-lasted)). See [§1](#1-does-hmm-recover-the-stream-that-made-it) for the measured `hmm` degradation.

**`corrchange(kind="monitor")` stays at or below nominal size and matches published power.** Wied, Krämer, and Dehling (WKD) tabulate size and power for "i.i.d. bivariate `t_5` innovations". Rheon implements the linear CUSUM form from their asymptotic proof. Across 20,000 draws per cell against a 0.05 nominal level, empirical size ranges from 0.033 to 0.051. Under shared-scale `t_5` draws, size is below WKD Table 1 in five of six cells, and size-adjusted power stays within 0.023 of WKD Table 2 ([§2](#2-is-the-monitor-the-size-its-paper-says), [§3](#3-and-is-it-the-power-its-paper-says)).

**The long-run variance denominator `D-hat` is exact on Gaussian pairs but biased low on tail-dependent `t_5` draws.** On Gaussian pairs at `T = 2000`, `D-hat` averages 0.750 against the asymptotic 0.750. On shared-scale `t_5` pairs, it averages 18 % low at `T = 500` and 9 % low at `T = 2000`, with dispersion that widens rather than shrinks as `T` grows. Despite that bias, the monitor's overall size and power still track WKD's tables closely ([§4](#4-where-the-heavy-tails-go-d-hat)).

**`corrchange(kind="sequential")` controls false alarms across every boundary setting.** Wied and Galeano tabulate false-alarm rates per monitoring cycle on GARCH pairs, where `boundary_gamma` 0.45 inflates their rate to 0.125–0.174 against a nominal 0.05. Comparing correlations on Fisher's scale with pooled lag-0 calibration and exact Student-`t` boundary inversion keeps rheon's rate between 0.030 and 0.063 across every `boundary_gamma` (0.030 to 0.046 at 0.45) over roughly 1000 cycles per cell ([§9](#9-the-sequential-detector-against-its-paper)).

**`corrchange(kind="window")` and `bocpd` sit at opposite ends of the speed-versus-false-alarm trade-off.** On identical streams, `corrchange(kind="window")` detects all 20 correlation breaks in a median of 29 rows while flagging 45.35 rows per 1000 quiet rows. Under its diffuse birth-level prior (`prior_level="birth"`, `mean_precision_prior=0.01`), `bocpd` detects all 20 pure correlation breaks in a median of 112 rows while emitting only 0.25 false alarms per 1000 quiet rows. Rather than one dominating the other, they answer different operational questions ([§5](#5-two-changepoint-detectors-on-the-same-break)).

**Asynchronous ticks crush fine-interval correlation, and both recovery methods restore most of the signal.** A planted 0.8 correlation collapses to 0.095 on one-row previous-tick returns. Refresh-time sampling recovers 0.54 using 19157 aligned returns (16 % of the 119991 raw returns). Lag inversion via `ew_cov(lags=...)` uses every fine return and recovers 0.77, plateauing at a five-seed mean of 0.775 across lags of 256 to 512 rows ([§6](#6-the-epps-effect-and-the-two-ways-out)).

**`deco`'s smoothed `rho` recovers the true equicorrelation and adapts at its half-life.** Single-row estimates are systematically biased downward, as Engle and Kelly warn. Smoothing numerator and denominator separately before dividing removes that ratio bias ([§7](#7-deco-an-equicorrelation-that-moves)).

**Each `rcov` estimator dominates a distinct market microstructure regime.** `plain` is most accurate on clean synchronous returns, `kernel` handles additive price noise cleanly, and `preavg` handles combined noise and asynchronous observations best ([§8](#8-rcov-three-estimators-against-each-blocks-truth)).

## 1. Does `hmm` recover the stream that made it?

`hmm` outputs posterior probabilities across `k` hidden states on every row. Here, four initialization and learning configurations are scored by the fraction of rows assigned to the true generating state.

**None of the streams in the first experiment switched regimes.** `rp.sim.regimes` samples one regime per block; across ten blocks with a 1 % exit probability from state 0, every block in all eight seeds remained in state 0. The first table therefore measures single-regime classification accuracy. Regime transitions are evaluated separately in [Through a switch](#through-a-switch).

| condition | value |
|---|---|
| streams | 8 seeds of `rp.sim.regimes`: two series, 10 blocks of 400 rows (4000 rows each), differenced into 3999 returns |
| states drawn | correlation 0.1 and 0.8 under the sticky transition matrix `[[0.99, 0.01], [0.02, 0.98]]` |
| states realized | state 0 (correlation 0.1) in every block of every seed |
| filter | `k = 2`, `half_life = 4000`, and `precision_prior = 0.01` except in the last row |
| seeded from rows | `warm_rows = 500` and `transition_prior = 200` |
| started from truth | true transition matrix, zero means, and covariances built from the true correlations and each seed's sample variances |
| score | share of rows assigned to state 0 (`filtered_state1` at most 0.5, counting unpredicted warm-up rows as state 0). The script picks the better permutation matching states to truth, which here is this share |

| initialization and learning mode | mean share in true state | worst seed |
|---|---|---|
| seeded from the rows (`warm_rows`), learning | 0.553 | 0.506 |
| true covariances, filter only | 0.979 | 0.966 |
| true covariances, and go on learning | 0.977 | 0.961 |
| true covariances, filter only, `precision_prior` = 1.0 | 0.580 | 0.521 |

**Data-driven seeding splits zero-mean returns by direction rather than correlation.** Default seeding applies k-means to the initial rows. Because both states share mean zero, k-means partitions observations along two opposing directions, producing learned state means averaging 0.64 in maximum magnitude across the eight seeds instead of zero. Because the score credits the 500 unpredicted rows before seeding to state 0, post-seeding accuracy over the remaining 3499 rows is only `(0.553 × 3999 − 500) / 3499 ≈ 0.49`. To detect pure covariance regimes, either supply starting covariances explicitly or engineer features whose mean shifts with the regime. Seeding in units of each feature's spread (`init_metric="spread"`) does not help, since both series are in one unit already. It puts 58 % of the rows in state 0 where the default puts 55 %, and it still misses all 24 switches of the second experiment below.

**Setting `precision_prior` near the data's variance halves every implied correlation.** In the fourth row, the filter runs without learning, so `precision_prior` adds a constant 1.0 diagonal ridge to each supplied covariance throughout the stream. Because return variance is close to 1.0, that ridge halves each state's correlation — destroying the sole distinguishing signal and cutting accuracy from 0.979 to 0.580. Always keep `precision_prior` well below feature variance ([`hmm` in MODELS.md](models/regimes.md#hmm--which-regime-are-we-in)). Setting `bocpd`'s `covariance_prior` too large causes the same failure ([`bocpd` in MODELS.md](models/regimes.md#bocpd--how-long-has-this-regime-lasted)).

**Continuing to learn from true starting covariances preserves accuracy because unused states decay toward their initial prior.** Under online learning, each state shrinks toward a prior weighted by `prior_rows` (defaulting to the feature count, here 2). When starting states are supplied, each state's prior is its own initial covariance rescaled with running feature variances ([`hmm` in MODELS.md](models/regimes.md#hmm--which-regime-are-we-in)). Consequently, the inactive 0.8-correlation state retains its 0.8 covariance rather than absorbing mismatched observations from state 0. Online learning maintains 0.977 mean accuracy (0.961 worst seed), nearly identical to the frozen filter's 0.979 (0.966 worst seed).

Because the public API does not expose the learned transition matrix directly, scoring evaluates the filtered state path that downstream callers consume. Decayed transition counts are still persisted in the JSON state exported by `ModelBank.write_json()`.

### Through a switch

**Initialized with true covariances, `hmm` locks onto each regime switch within a few dozen rows.** Passing `durations=[3, 3]` forces each state to persist for exactly three blocks, alternating between correlations 0.1 and 0.8 across three switches per stream. To filter out random single-row flips, a switch counts as held only once the filter assigns 20 consecutive rows to the new state.

| condition | value |
|---|---|
| streams | 8 seeds of `rp.sim.regimes` with `durations=[3, 3]`: two series, 12 blocks of 400 rows (4799 returns each), switching at rows 1200, 2400, and 3600 (24 switches total) |
| filter | same settings as the single-regime run, using per-row transition hazard `1/1200` for the truth-initialized starts |
| score | share of rows in the true state (missing `filtered_state1` counted as a miss), plus rows elapsed after each switch until 20 consecutive rows match the new state |

| initialization and learning mode | mean share in true state | worst seed | median rows to hold new state | longest | switches never held |
|---|---|---|---|---|---|
| seeded from the rows (`warm_rows`), learning | 0.456 | 0.450 | - | - | 24 of 24 |
| true covariances, filter only | 0.992 | 0.989 | 12 | 32 | 0 of 24 |
| true covariances, and go on learning | 0.987 | 0.978 | 10 | 35 | 0 of 24 |

**Data-seeded models miss all 24 switches.** Because k-means splits observations by sign rather than correlation, the filter never holds either true state for 20 consecutive rows. Accuracy drops below 0.5 because the 500 unpredicted warm-up rows count as misses.

**Online learning tracks switches just as quickly as a frozen filter.** With learning enabled, median lock-on time is 10 rows (worst case 35) with a worst-seed accuracy of 0.978. Without learning, median lock-on is 12 rows (worst case 32) and every seed exceeds 0.989. Even after a regime stays absent for 1,200 rows, its anchored prior preserves its covariance until that regime returns.

## 2. Is the monitor the size its paper says?

`corrchange(kind="monitor")` implements the linear CUSUM form of Wied, Krämer, and Dehling's (WKD) closed-sample correlation constancy test over a fixed span of `T` rows. Specifically, it applies the CUSUM statistic to the delta-method score series from their asymptotic proof against the same limiting distribution. Empirical size is the rejection rate when correlation stays constant. Because WKD's Table 1 specifies "i.i.d. bivariate `t_5` innovations" without stating whether coordinates share a common scaling variable, both `t_5` constructions and Gaussian pairs are evaluated:

| draw | construction | tail behavior |
|---|---|---|
| t5 shared scale | bivariate Gaussian divided by one shared chi-square scale per row, preserving correlation `rho` | tail-dependent: extreme shocks strike both coordinates together |
| t5 independent | bivariate Gaussian with each coordinate divided by an independent scale | identical `t_5` marginals with no joint tail dependence |
| Gaussian | plain bivariate Gaussian | light tails |

| T | rho | WKD Table 1 | t5 shared scale | t5 independent | Gaussian |
|---|---|---|---|---|---|
| 500 | -0.5 | 0.040 | 0.036 | 0.041 | 0.051 |
| 500 | 0.0 | 0.035 | 0.033 | 0.043 | 0.048 |
| 500 | 0.5 | 0.041 | 0.033 | 0.041 | 0.048 |
| 1000 | -0.5 | 0.038 | 0.034 | 0.043 | 0.046 |
| 1000 | 0.0 | 0.034 | 0.036 | 0.044 | 0.047 |
| 1000 | 0.5 | 0.039 | 0.036 | 0.041 | 0.050 |

Each cell averages 20,000 replications at a nominal level of 0.05 (Monte Carlo standard error 0.0015), testing one `T`-row span once with `alpha_adjust="none"`.

**Under shared-scale `t_5` draws, empirical size ranges from 0.033 to 0.036.** That sits below WKD Table 1 in every cell except `T = 1000`, `rho = 0`, where it is 0.002 higher (about one standard error). On heavy tails, the linear CUSUM form is more conservative than WKD's raw correlation difference. Extreme rows lift both the numerator sums and the denominator variance estimate together, and the linear form avoids early-span correlation instability where WKD's original statistic accumulated spurious rejections. Neither `t_5` construction is liberal, peaking at 0.044.

**On Gaussian pairs, empirical size stays tightly aligned with 0.05 (0.046 to 0.051).** Four cells fall slightly below 0.05, while the other two sit at 0.050 and 0.051 (within one standard error). `tests/test_corrchange.py` enforces this calibration at `T = 500` for `rho` = 0 and 0.5, including a 100× rescaled column test. Its extended suite checks 8 to 1000 rows and correlations up to 0.9 under `t_5`, GARCH, and doubling volatility. In those regimes, WKD's original statistic reached 0.26 at correlation 0.9 and 100 rows.

## 3. And is it the power its paper says?

Power measures the rejection rate when correlation genuinely shifts. Following WKD Table 2, the correlation jumps from 0.5 to 0.7 at the midpoint of each span across the same three innovation distributions, scored against both critical-value definitions:

| column | rejection threshold |
|---|---|
| power | asymptotic critical value 1.3581 minus finite-sample correction `0.5826/√T` |
| size-adjusted | empirical 95 % quantile from 1000 null draws of the same distribution and length at constant correlation 0.5 |

| T | innovations | power | size-adjusted | empirical 95% | WKD Table 2 |
|---|---|---|---|---|---|
| 500 | t5 | 0.533 | 0.589 | 1.267 | 0.587 |
| 500 | t5_indep | 0.615 | 0.653 | 1.296 | |
| 500 | normal | 0.855 | 0.863 | 1.316 | |
| 1000 | t5 | 0.830 | 0.853 | 1.298 | 0.830 |
| 1000 | t5_indep | 0.865 | 0.871 | 1.316 | |
| 1000 | normal | 0.997 | 0.997 | 1.348 | |

Each row averages 1000 replications at a nominal level of 0.05.

**On shared-scale `t_5` draws, size-adjusted power matches or slightly exceeds WKD Table 2:** 0.589 versus 0.587 at `T = 500`, and 0.853 versus 0.830 at `T = 1000`. Unadjusted power is 0.533 and 0.830, reflecting the conservative finite-sample size at 500 rows. Independent `t_5` draws achieve 0.615 and 0.865 unadjusted (0.653 and 0.871 size-adjusted).

**On Gaussian pairs, power is substantially higher than WKD's heavy-tailed baseline:** 0.855 unadjusted (0.863 size-adjusted) at `T = 500`, and 0.997 at `T = 1000`. `tests/test_corrchange.py` holds Gaussian power at `T = 500` above a floor derived from WKD's 0.587 minus tolerance.

**Use the size-adjusted column when comparing across innovation distributions.** Every empirical null quantile (1.267 to 1.348) sits below the analytic critical value (1.332 at 500 rows, 1.340 at 1000). Size adjustment removes differences in conservativeness and exceeds unadjusted power in every row except Gaussian `T = 1000`, where both reach 0.997.

## 4. Where the heavy tails go: `D-hat`

The monitor statistic `Q` is `max_j |sum_{t<=j} xi_t| / (sqrt(T) D-hat)`, where `xi_t = x_t y_t - (rho/2)(x_t^2 + y_t^2)` on the standardized span. The denominator `D-hat` estimates the delta-method long-run standard deviation of `sqrt(T)*rho-hat` via the Bartlett long-run variance of `xi`. For elliptical distributions, its asymptotic target has closed form `(1 - rho^2) sqrt(1 + kappa)` with excess kurtosis `kappa = 2/(nu - 4)`. At `rho` = 0.5, that yields 0.750 for Gaussian pairs and 1.299 for `t_5` pairs (`kappa` = 2).

To inspect the exact denominator used internally, the script computes the numerator directly and divides by the model's reported `Q`:

| innovations | T | mean | median | sd | asymptotic |
|---|---|---|---|---|---|
| normal | 500 | 0.741 | 0.743 | 0.058 | 0.750 |
| normal | 2000 | 0.750 | 0.750 | 0.031 | 0.750 |
| t5 | 500 | 1.071 | 1.016 | 0.255 | 1.299 |
| t5 | 2000 | 1.185 | 1.099 | 0.353 | 1.299 |
| t5_indep | 500 | 0.812 | 0.795 | 0.111 | - |
| t5_indep | 2000 | 0.828 | 0.816 | 0.072 | - |

Each row summarizes 200 replications at `rho` = 0.5. Independent `t_5` pairs are non-elliptical and have no closed-form asymptotic entry (`-`).

**On Gaussian pairs, `D-hat` is accurate and converges cleanly.** Its mean rises from 0.741 at `T = 500` to exact agreement at 0.750 for `T = 2000`. Under that fourfold increase in `T`, standard deviation nearly halves from 0.058 to 0.031 (about 0.03), matching standard `√T` delta-method behavior.

**On shared-scale `t_5` pairs, `D-hat` is downward biased and fails to stabilize as `T` grows.** Means of 1.071 (`T = 500`) and 1.185 (`T = 2000`) sit 18 % and 9 % below 1.299, while medians fall 22 % and 15 % low. Standard deviation widens from 0.255 to 0.353. Because `D-hat` relies on fourth moments — which barely exist for `t_5` (`nu > 4`) and have infinite variance — sample estimates cannot converge at a standard rate. Independent `t_5` pairs behave more tamely, with standard deviation dropping from 0.111 to 0.072.

Even with that denominator noise, empirical size (§2) and power (§3) stay closely aligned with WKD's tabulated values.

## 5. Two changepoint detectors on the same break

Both detectors run on the same 20 matched pairs of three-series, 2000-row streams from `rp.sim.regimes`. Within each pair, one stream holds correlation 0.2 throughout while the other jumps from 0.2 to 0.7 at row 1000. False alarms count triggers on the quiet stream, and detection delay counts rows from row 1000 to the first trigger at or after it.

| detector | settings | alarm definition |
|---|---|---|
| `corrchange(kind="window")` | `kind="window"`, `window_rows=100`, `n_perm=100`, `permute_every_rows=100`, `alpha=0.05`, `seed=0` | `flag`: difference between two adjacent 100-row windows exceeds the permutation quantile |
| `bocpd` | `covariance_type="full"`, `hazard_rows=500`, `degrees_of_freedom_prior=5`, `covariance_prior=[0.1]`, `prior_level="birth"` and `mean_precision_prior=0.01` (defaults), `prune_below=1e-8`, `max_run=1200` | because single-row `p_change` cannot detect pure correlation breaks, alarm triggers when the estimated regime start `t - run_mode` jumps forward by more than 50 |

**`bocpd` uses `covariance_type="full"` here rather than its default `"diag"`.** Diagonal covariance treats each feature independently and therefore cannot detect a pure correlation shift ([`bocpd` in MODELS.md](models/regimes.md#bocpd--how-long-has-this-regime-lasted)).

| detector | false alarms / 1000 quiet rows | found the break | median delay | worst delay |
|---|---|---|---|---|
| corrchange, `kind="window"` | 45.35 | 20/20 | 29 | 56 |
| bocpd | 0.25 | 20/20 | 112 | 156 |

**Both detectors solve distinct problems.** `corrchange(kind="window")` tests one targeted hypothesis: whether the correlation matrix shifted between adjacent windows. Aimed directly at this break, it triggers rapidly (median 29 rows, worst 56), while flagging 45.35 per 1000 quiet rows. Because adjacent one-row shifts overlap heavily, quiet flags cluster into runs, making that figure closer to a fraction of rows exceeding the threshold than to independent alarm counts.

`bocpd` maintains a full joint probabilistic model across rows. Pure correlation shifts are invisible to single-row surprise (`p_change`), and under the diffuse birth-level prior (`mean_precision_prior=0.01`) the run-length posterior requires strong multi-row covariance evidence before splitting. It caught all 20 pure correlation breaks (median 112 rows, worst 156). With `max_break_date_error=inf`, which drops every run under `prune_below`, it caught 10 of the 20 (median 208, worst 513): the run that began on the break was often gone before the evidence arrived. In exchange, `bocpd` estimates when the active regime started and triggers only 0.25 false alarms per 1000 quiet rows.

**None of `bocpd`'s alarms are artifacts of `max_run` truncation.** Any run reaching `max_run - 1 = 1199` rows folds into the capped run carrying the largest posterior mass, rescaled back to 1199 rows of weight. On quiet streams that is the oldest run; after a break it becomes the post-break run once it hits the cap. The active regime retains its posterior rank while its reported start advances one row at a time. Once capped, that run behaves like an exponentially weighted fit decaying by `1199 / 1200` per row — an effective half-life of `ln 2 / ln(1200 / 1199)`, or roughly 830 rows.

**Mass-guided folding avoids spurious cap alarms that simpler rules trigger.** Folding into the youngest capped run injects a false alarm on every quiet stream just past row 1200 as the reported start jumps forward, pushing false alarms to 1.00 per 1000. That same artifact fires between rows 1203 and 1207 on three broken streams, making worst delay appear as 207 even though both rules detect 17 of 20 breaks within 200 rows. Folding into the oldest run matches this table's figures only because the oldest run holds the mass when pruning removes dead hypotheses. Without pruning, after a 3-sigma mean shift, folding into the oldest run merges post-break mass into the row-0 statistics from the old regime. That triggers a spurious second jump roughly `max_run` rows later on 17 of 20 streams at `max_run=200`. Both the uncapped posterior and mass-guided folding avoid that phantom break.

## 6. The Epps effect, and the two ways out

The Epps effect describes how measured correlation collapses toward zero at short return intervals whenever assets trade asynchronously ([Series that tick at their own times](explanation/asynchronous-series.md)). Here, two series with true correlation 0.8 run for 120,000 rows, each observed at an expected rate of 0.25 per row (`async_rates`). Previous-tick sampling carries the latest observed value forward and computes fixed-interval returns, pulling correlation down to 0.095 at 1-row spacing:

| sampling interval | returns | correlation |
|---|---|---|
| 1 | 119991 | 0.095 |
| 2 | 59995 | 0.172 |
| 5 | 23998 | 0.346 |
| 20 | 5999 | 0.634 |
| 100 | 1199 | 0.752 |
| 500 | 239 | 0.745 |

Against the 0.8 ground truth, two streaming methods recover most of the lost correlation while consuming different subsets of the stream:

| method | what it uses | correlation |
|---|---|---|
| refresh-time sampling, `rp.stream.refresh_time` | emits a refresh point whenever both series have ticked since the previous point: 19157 returns (16 % of the 119991 fine returns), retaining 81 % of intervening ticks on average | 0.543 |
| lag inversion, `ew_cov(lags=...)` via `rheon.corr.epps_invert` | uses all 119991 fine returns without resampling, inferring correlation at scale `L` from 1-row lagged co-moments | 0.772 at `L` = 192 |

Evaluating lag inversion across 15 horizons `L` on seed 7 and four additional seeds exposes the bias-variance trade-off directly:

| L | seed 7 | mean of 5 seeds | sd across seeds |
|---|---|---|---|
| 1 | 0.095 | 0.101 | 0.004 |
| 2 | 0.170 | 0.178 | 0.005 |
| 4 | 0.294 | 0.301 | 0.005 |
| 8 | 0.456 | 0.457 | 0.003 |
| 16 | 0.608 | 0.602 | 0.004 |
| 32 | 0.699 | 0.697 | 0.006 |
| 64 | 0.742 | 0.744 | 0.005 |
| 96 | 0.757 | 0.758 | 0.003 |
| 128 | 0.765 | 0.767 | 0.001 |
| 192 | 0.772 | 0.774 | 0.004 |
| 256 | 0.770 | 0.775 | 0.008 |
| 384 | 0.766 | 0.775 | 0.015 |
| 512 | 0.765 | 0.774 | 0.019 |
| 768 | 0.760 | 0.771 | 0.026 |
| 1024 | 0.756 | 0.769 | 0.029 |

**The sweep spans both sides of `L`'s optimal plateau** ([The two ways out](explanation/asynchronous-series.md#the-two-ways-out)). The five-seed mean levels off at 0.775 between `L` = 256 and 512 before drifting down, while cross-seed standard deviation climbs from 0.001 at 128 to 0.029 at 1024. Seed 7 peaks slightly earlier at `L` = 192. Any choice between 128 and 512 stays within 0.01 of the 0.775 peak, still slightly below the 0.8 truth.

Because `ew_cov(lags=...)` maintains lagged co-moments directly inside model state, lag inversion runs online without buffering raw ticks. Measured on 2026-09-06 over 20 columns with `lags` 1 to 5, `ew_cov` processed 1.15M rows per second versus 2.12M without lags (five additional 20 × 20 outer products per row plus their lag ring). See [Rows a second for each model](PERFORMANCE.md#rows-a-second-for-each-model) for current throughput figures.

## 7. `deco`: an equicorrelation that moves

`deco` summarizes a correlation matrix by its average off-diagonal correlation. Each row yields a raw ratio `u` (mean cross-product of standardized values divided by mean square), while the tracked level `rho` divides the exponentially weighted mean numerator by the exponentially weighted mean denominator. Here, five series alternate between equicorrelations 0.2 and 0.6:

| condition | value |
|---|---|
| streams | 8 seeds of `rp.sim.regimes`: m = 5, `states=[0.2, 0.6]`, `durations=[3, 3]`, 12 blocks of 400 rows (4799 returns each), 24 switches total |
| model | `rheon.spec.deco` with default `dynamics="ew"` at half-lives of 25, 100, and 400 rows |
| level | `rho` averaged over the final 200 rows of each regime stretch |
| rows to midpoint | rows after a switch until `rho` crosses the midpoint between the two steady-state levels |

| half-life | `rho`'s level, true 0.2 | `rho`'s level, true 0.6 | median rows to midpoint | range | switches never crossed |
|---|---|---|---|---|---|
| 25 | 0.193 | 0.604 | 30 | 8–64 | 0 of 24 |
| 100 | 0.198 | 0.607 | 106 | 64–152 | 0 of 24 |
| 400 | 0.227 | 0.549 | 324 | 266–516 | 0 of 24 |

**`rho` converges to the true equicorrelation, whereas single-row `u` stays severely biased low.** Because the expectation of a ratio differs from the ratio of expectations (as Engle and Kelly warn), raw `u` averages only 0.130 at truth 0.2 and 0.379 at truth 0.6. Adding more columns or lengthening the half-life cannot remove that bias because every row shares one common-factor draw. Averaging numerator and denominator before dividing yields the weighted Gaussian equicorrelation estimator, reading 0.193 and 0.604 at a 25-row half-life.

**Adaptation speed tracks the configured half-life closely.** Just as an exponential moving average reaches the midpoint of a step in one half-life, `rho` crosses the midpoint in a median of 30 rows at half-life 25 and 106 rows at half-life 100. At half-life 400, each 1200-row regime spans only three half-lives, so `rho` never fully reaches the extremes (0.227 and 0.549) and starts closer to the midpoint, crossing it in a median of 324 rows.

## 8. `rcov`: three estimators against each block's truth

`rcov` estimates each closed block's covariance matrix from its intra-block returns. Its three estimators trade variance against resilience to price noise and asynchronous observation across 20 blocks of 2000 rows (true block correlations drawn from 0.3 and 0.8) under four regimes:

| condition | stream distortion |
|---|---|
| clean | none: observed returns match latent returns |
| noise | additive level noise with standard deviation 0.5 (`noise=0.5`), turning returns into an MA(1) with first-lag autocorrelation −0.17 |
| noise, half observed, previous tick | additive noise plus 50 % observation probability per series (`async_rates=[0.5, 0.5]`), carrying forward last prices within each block |
| noise, half observed, refresh time | same noisy asynchronous stream aligned block by block via `rp.stream.refresh_time` |

Each cell reports correlation bias ± standard error / RMSE across 190 closed blocks (10 seeds × 20 blocks, excluding each stream's unclosed final block). `block_rows` sizes the kernel lag ring and pre-averaging window to each condition's median block length: roughly 2000 rows ordinarily, and 602 rows under refresh time.

| condition | `plain` | `kernel` | `preavg` | `preavg`, `psd=False` |
|---|---|---|---|---|
| clean | −0.001 ± 0.001 / 0.016 | −0.004 ± 0.003 / 0.042 | −0.013 ± 0.008 / 0.113 | −0.006 ± 0.005 / 0.074 |
| noise | −0.177 ± 0.006 / 0.197 | −0.011 ± 0.003 / 0.045 | −0.013 ± 0.008 / 0.113 | −0.006 ± 0.005 / 0.074 |
| noise, half observed, previous tick | −0.420 ± 0.014 / 0.465 | −0.095 ± 0.004 / 0.111 | −0.017 ± 0.008 / 0.114 | −0.021 ± 0.005 / 0.078 |
| noise, half observed, refresh time | −0.219 ± 0.008 / 0.246 | −0.017 ± 0.005 / 0.074 | −0.020 ± 0.011 / 0.150 | −0.010 ± 0.008 / 0.106 |

**On clean synchronous returns, `plain` is decisively most accurate.** Its RMSE is 0.016 versus 0.042 for `kernel` and 0.074 at best for `preavg`, because the robust estimators sacrifice efficiency that clean data does not require.

**Microstructure noise slashes `plain` correlation by a third while leaving `kernel` and `preavg` nearly untouched.** Independent price noise inflates individual variances without affecting covariance, biasing `plain` by −0.177. `kernel` RMSE moves only from 0.042 to 0.045. `preavg` shifts by roughly 0.003 per block, canceling to three decimals across 190 blocks.

**Asynchronous sampling is the hardest setting.** Carrying stale prices forward injects zero returns that bias `plain` by −0.420. Summing lagged cross-products keeps `kernel` bias to −0.095, while `preavg`'s multi-row smoothing window spans missed ticks cleanly (bias −0.017 and −0.021). Aligning rows with refresh time reduces `kernel` bias to −0.017 across 602 rows per block, while inflating `preavg` RMSE to 0.150 and 0.106 because fewer aligned rows remain to average.

**`psd=False` lowers `preavg` RMSE across all four conditions** (0.074 versus 0.113 on clean data). `psd=True` remains the default because eigenvalue clipping guarantees a positive semi-definite covariance matrix, whereas the balanced `psd=False` estimator can produce slightly negative eigenvalues. When reading individual correlations rather than inverting a full covariance matrix, the balanced form is more accurate on these streams.

## 9. The sequential detector against its paper

`corrchange(kind="sequential")` implements Wied and Galeano's (2013) online monitoring procedure. After collecting a baseline history of `window_rows` observations, it tests each incoming row across a `monitor_rows` horizon until a break flags or the horizon expires. In their notation, `T` is `monitor_rows / window_rows` and `boundary_gamma` (`γ`) lowers the threshold early in the monitoring period. Rheon compares baseline and monitored correlations on Fisher's z-scale using exact finite-sample variances, whereas Wied and Galeano compared raw correlations starting at the second monitored row. Empirical size is the fraction of stationary cycles that flag falsely. Their Table 2 tests 1000 pairs of independent GARCH(1,1) series mixed to correlation 0.5 per cell; here each cell runs roughly 1000 consecutive cycles on the same GARCH design alongside Gaussian pairs:

| gamma | T | m | W&G Table 2 | GARCH | Gaussian |
|---|---|---|---|---|---|
| 0.0 | 0.5 | 250 | 0.059 | 0.046 | 0.051 |
| 0.0 | 0.5 | 500 | 0.058 | 0.053 | 0.048 |
| 0.0 | 1.0 | 250 | 0.077 | 0.046 | 0.039 |
| 0.0 | 1.0 | 500 | 0.069 | 0.042 | 0.047 |
| 0.0 | 2.0 | 250 | 0.066 | 0.048 | 0.047 |
| 0.0 | 2.0 | 500 | 0.054 | 0.063 | 0.035 |
| 0.0 | 4.0 | 250 | 0.063 | 0.044 | 0.049 |
| 0.0 | 4.0 | 500 | 0.071 | 0.054 | 0.050 |
| 0.25 | 0.5 | 250 | 0.075 | 0.035 | 0.044 |
| 0.25 | 0.5 | 500 | 0.079 | 0.059 | 0.042 |
| 0.25 | 1.0 | 250 | 0.075 | 0.049 | 0.044 |
| 0.25 | 1.0 | 500 | 0.064 | 0.057 | 0.040 |
| 0.25 | 2.0 | 250 | 0.087 | 0.044 | 0.039 |
| 0.25 | 2.0 | 500 | 0.063 | 0.046 | 0.045 |
| 0.25 | 4.0 | 250 | 0.073 | 0.041 | 0.041 |
| 0.25 | 4.0 | 500 | 0.077 | 0.063 | 0.046 |
| 0.45 | 0.5 | 250 | 0.169 | 0.042 | 0.040 |
| 0.45 | 0.5 | 500 | 0.125 | 0.035 | 0.036 |
| 0.45 | 1.0 | 250 | 0.174 | 0.031 | 0.043 |
| 0.45 | 1.0 | 500 | 0.136 | 0.044 | 0.037 |
| 0.45 | 2.0 | 250 | 0.164 | 0.036 | 0.044 |
| 0.45 | 2.0 | 500 | 0.138 | 0.030 | 0.046 |
| 0.45 | 4.0 | 250 | 0.161 | 0.036 | 0.042 |
| 0.45 | 4.0 | 500 | 0.128 | 0.037 | 0.041 |

Nominal size is 0.05 in every row. With 1000 cycles per cell, standard errors are roughly 0.008 near 0.07 and 0.011 near 0.15 (with differences between two rates carrying √2 times that uncertainty).

**For `boundary_gamma` 0 and 0.25, rheon matches or improves upon Wied and Galeano's table in all but one cell.** Only GARCH at `T = 2`, `m = 500` sits higher (0.063 versus 0.054, near one standard error). On their GARCH design, rheon reads 0.035 to 0.063 against their 0.054 to 0.087, and 0.035 to 0.051 on Gaussian pairs. Two finite-sample safeguards prevent over-rejection. First, critical values integrate the boundary's supremum law against a Student-t scale for the pooled baseline and monitoring variance estimate. Second, any baseline that fails the monitor's own constancy test is discarded and rebuilt before monitoring begins.

**At `boundary_gamma` 0.45, Fisher's scale eliminates the severe size distortion in Wied and Galeano's table.** Their raw-correlation test jumped to 0.125–0.174 because the first two monitored rows always yield correlation `±1`, colliding with the lowered initial boundary. On Fisher's scale, those initial rows carry zero information and emit no test statistic, keeping empirical size at 0.030 to 0.044 on GARCH and 0.036 to 0.046 on Gaussian pairs. Early detection speed remains intact, verified ten rows after a break in `tests/test_corrchange.py`.

**Analytic critical values agree with Wied and Galeano's Table 1 within 0.03.** The paper simulated boundaries on a discrete grid that slightly underestimates the continuous supremum. Solving the underlying law directly (`crates/rheon-core/src/boundary.rs`) yields slightly higher values in 11 of 12 Table 1 cells while staying within 0.03 everywhere. Horizons are scaled in Fisher information time as `(monitor_rows − 3)/(window_rows − 3)`, which equals `T` whenever the two lengths match.

`tests/test_corrchange.py` asserts that Gaussian size at `m = 250`, `T = 1` falls between 2.5 % and 7.5 % and verifies critical values against Table 1.

## 10. Running them

Every experiment maps to a named subcommand in `scripts/regime_experiments.py`, and `all` executes the complete suite:

```sh
uv run python scripts/regime_experiments.py all              # run every experiment in table order
uv run python scripts/regime_experiments.py size power dhat  # run selected experiments in order
```

| experiment | section | wall time |
|---|---|---|
| `recovery` | [§1](#1-does-hmm-recover-the-stream-that-made-it) | 0.2 s |
| `switch` | [§1](#through-a-switch) | 0.2 s |
| `size` | [§2](#2-is-the-monitor-the-size-its-paper-says) | 101.6 s |
| `power` | [§3](#3-and-is-it-the-power-its-paper-says) | 3.6 s |
| `dhat` | [§4](#4-where-the-heavy-tails-go-d-hat) | 0.5 s |
| `delay` | [§5](#5-two-changepoint-detectors-on-the-same-break) | 1.3 s |
| `epps` | [§6](#6-the-epps-effect-and-the-two-ways-out) | 3.9 s |
| `deco` | [§7](#7-deco-an-equicorrelation-that-moves) | 0.1 s |
| `rcov` | [§8](#8-rcov-three-estimators-against-each-blocks-truth) | 3.6 s |
| `sequential` | [§9](#9-the-sequential-detector-against-its-paper) | 27.2 s |

Running `all` takes roughly 2.5 minutes of wall time, dominated by the 20,000-draw size study. Timings were recorded on an Apple M4 Pro (14 cores, 48 GB) on 2026-09-27 (Python 3.12.13, Polars 1.44.2, release build). Timings for `size`, `power`, `dhat`, and `sequential` were updated on 2026-11-22 (Python 3.14.6, Polars 2.1.0, development wheel at load 5). Wall times for `delay` and `rcov` come from the initial 2026-09-27 timing run prior to their re-runs.

**Deterministic seeding makes repeated runs on the same build exact.** Seeds derive from `zlib.crc32` (avoiding Python's per-process `hash()` randomization), with zero network downloads or external caches. Because library updates can shift outputs, [the opening summary](#regimes-what-the-detectors-find-measured) records the exact date each section was generated.

**Continuous integration verifies sections 1 and 5 through 9 against `scripts/regime_experiments.py`.** In the extended test tier, `tests/test_regimes_doc.py` re-runs those experiments on macOS so cross-platform `libm` differences cannot shift third decimals. It asserts that every table row and every three-decimal figure in prose matches live output. Sections 2 through 4 remain script-only because the 20,000-replication size study alone takes 102 s.
