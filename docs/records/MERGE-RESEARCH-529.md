<!-- kind: record -->
# Research: Exact or Principled Merges Where Merging Is Not Exact Today (PLAN 529)

**Status:** Complete read-only literature and codebase research (2026-12-09).
No product code, schema layout, or public API is modified here.
This record surveys every model family and diagnostic that Task 528's exact additive-sum merge leaves out, classifies the best known merge method by exactness, bounds its state against rheon's `256 KiB` per-group default cap (`CLAUDE.md`, Task 537), names an independent oracle, and proposes concrete follow-up tasks for the user to choose from.

## 1. Scope and exactness taxonomy

Task 528 covers models whose undecayed, unwindowed state is an exact additive sufficient statistic (the Gram models `ewridge`, `rls` via $P^{-1}$, no-drift `kalman`, `lasso` from Gram; the moments `ew_cov`, `corr`, `audit` counts/moments/HLL, fixed-edge `marginal` bins, `calibration` bins, and `ew_class`'s Gaussian classes).
This survey covers **every remaining family in rheon** (all 47 `ModelKind`s in `v2.1.0` plus the Wave 3 tree/ensemble families from tasks `615–621`), and also identifies several models previously assumed non-exact that in fact admit **exact** or **exact-under-independence** merges.

Each method is assigned one of four exactness classes:

| Class | Meaning |
|---|---|
| **`exact`** | Merging $S$ shards yields the same mathematical object (up to floating-point rounding, or bit-identical under an exact/compensated merge) as running on the union of rows, or satisfies the exact probabilistic validity invariant (e.g. product of independent e-values). |
| **`bounded error`** | Provable finite-sample or asymptotic error bound as an explicit function of shard count $S$, total sample size $N$, dimension $k$, and sketch budget $(\varepsilon, \delta)$, assuming i.i.d. or exchangeable shards where stated. |
| **`heuristic`** | Practical distributed merge with strong empirical quality on well-behaved data, but no worst-case adversarial or finite-sample merge-tree error bound (sensitive to seeding, label alignment, or merge order). |
| **`none`** | No mathematically meaningful merge exists across unordered shards (inherently sequential path dependence, cross-boundary lag/transition coupling, or adaptive state feedback). |

All memory figures are compared against rheon's default per-group state cap of **`256 KiB` (`262,144` bytes)** (`DEFAULT_STATE_BYTES`, ceiling `64 MiB`), with `f64` (`8` bytes) everywhere (CLAUDE.md hard rule 6).

---

## 2. Master summary table

| Family / models | Best principled merge | Exactness class | Explicit error bound | State & memory cost vs `256 KiB` cap | Independent oracle | Recommendation |
|---|---|---|---|---|---|---|
| **`ddsketch`** (`DdSketchModel`, unwindowed/undecayed) | Sparse bucket addition (+ max floor collapse) | **`exact`** | Exact $\alpha$ relative error preserved with zero inflation above $\max_s \text{floor}_s$ (Masson et al. 2019) | `12 B` / live bucket (`~17 KiB` for 10 decades at $\alpha = \tanh(1/128)$); `0` extra bytes | `ddsketch` 3.0.1 `DDSketch.merge` + `numpy` exact quantiles | **Promote into Task 528** (exact additive merge, zero new state) |
| **`isotonic`** (unwindowed/undecayed) | Key-aligned `(x, W, S)` map sum + single PAV pass | **`exact`** | `0` mathematical error (PAV depends only on pooled `(W, S)` per distinct $x$) | `40 B` / distinct $x$ / target (`<= 6,553` distinct $x$ in `256 KiB`); refuses atomically if union exceeds cap | `scikit-learn` `IsotonicRegression` on concatenated shards | **Adopt** (exact; zero extra state; cap-checked union) |
| **`ewm_moments`** (unlagged, undecayed) | Pébay higher-order central co-moment merge (`Summary::merge`) | **`exact`** | Exact to floating-point rounding (or exact superaccumulator) | Already in state (`8 B` / multi-index); `0` extra bytes | `scipy.stats` `moment`/`skew`/`kurtosis` on union | **Promote into Task 528** (`Summary::merge` already implemented) |
| **`spectral`** (unwindowed/undecayed, absolute clock) | Phase-aligned complex trigonometric sum addition | **`exact`** | Exact when all shards reference one clock origin $t_0$ (`e^{2\pi i f(t_s - t_0)}`) | `8(6F+4)` B/target (`~2.5 KiB` at $F=50$); `+8 B` reference origin | `scipy.signal.lombscargle` / `periodogram` on union | **Adopt** only for clocked undecayed streams (needs shared origin) |
| **`bandit`** (`LinUCB`, `LinTS`, `EpsilonGreedy`, undecayed) | Per-arm ridge Gram addition $(D_a, d_a)$ | **`exact`** (reward model) / **`none`** (regret) | Exact ridge posterior under union logging policy; sequential regret is not shard-invariant | `8 A (k(k+1)/2 + k + 1)` B (`~22 KiB` at $A=10, k=20$); `0` extra bytes | Batch ridge per arm (`faer` / `sklearn`) on union | **Adopt** as reward-model pooling with explicit policy-dependence caveat |
| **`seqtest`** (independent shards) | Product of e-values ($\ln E = \sum_s \ln E_s$) | **`exact`** (validity) | Exact Ville validity $\Pr(\sup E \ge 1/\alpha) \le \alpha$ under independent shards (Vovk & Wang 2021); stopping time differs | `32 B` / target; `0` extra bytes | Exact closed-form $\prod_s E_s$ and Monte Carlo null Type-I calibration | **Adopt** as independent-shard evidence pooling (distinct from sequential stream) |
| **`huber`, `glm`, `expectile`, `dist_fit` (non-exp)** | One-step Newton / CSL Hessian-weighted merge (Jordan–Lee–Yang 2019; Battey et al. 2018) | **`bounded error`** | $\|\hat{\beta}_{\text{CSL}} - \hat{\beta}_{\text{full}}\|_2 = O_p(k/N + (S k / N)^{1/2} \cdot \text{local err}) = O_p(S k / N)$ under $S = o(\sqrt{N/k})$; 2-pass exact via Algorithm H for Huber | `0` extra state for `huber`/`glm`/`expectile` (Hessian Gram `8 k(k+1)/2` B already stored: `1.7 KiB` at $k=20$, `160 KiB` at $k=200$); `+8 k` B gradient if 1-step CSL | `statsmodels` `RLM` / `GLM` / `scipy.stats.fit` on union | **Proposed task (Tier 2):** 1-step Hessian-weighted merge for `huber`/`glm`/`expectile`; recommend 2-pass `rheon.gram` Algorithm H when exact Huber is required |
| **`quantile`** (regression) | Smoothed-check-loss Hessian-weighted Newton merge (Chen–Liu–Zhang 2019) | **`bounded error`** | $O_p(\sqrt{k/N} + S k / (N h))$ when bandwidth $h \asymp (k/N)^{2/5}$ and $S = o((N/k)^{1/5})$ | Band Gram already stored (`8 k(k+1)/2` B); needs common pilot $\bar{\beta}$ or 1 extra pass | `statsmodels.QuantReg` / `scipy.optimize.linprog` (HiGHS) on union | **Defer** for 1-pass (narrow shard count ceiling $S = o((N/k)^{1/5})$); prefer multi-round CSL if distributed QR is needed |
| **`sgd`, `pa`** | $n_{\text{eff}}$-weighted parameter averaging (Zinkevich et al. 2010; Zhang et al. 2013) + Polyak–Ruppert `average=True` | **`bounded error`** | Strongly convex: excess risk $O(k/N + S^2 k / N^2)$ (matches central rate when $S \le \sqrt{N}$); general convex: $O(1/\sqrt{N/S})$ (degrades by $\sqrt{S}$ without strong convexity) | `0` extra bytes (`8 k` B weights already stored; `16 k` B with `average=True`) | `scikit-learn` `SGDRegressor` / batch ridge on union | **Proposed task (Tier 1):** cheap 0-byte weighted parameter average with explicit convexity & $S \le \sqrt{N}$ doc |
| **`ftrl`** | Dual/gradient sum merge ($z = \sum z_s$, $n = \sum n_s$) vs parameter average | **`exact`** (linear loss only) / **`bounded error`** (convex) | Exact iff $\nabla \ell(w_t; x_t)$ is independent of $w_t$; for logistic/squared loss, trajectory mismatch gives $O(S / N)$ bias under dual sum or $O(\sqrt{S/N})$ under weight avg | `0` extra bytes (`24 k` B already stored for `zz, n, d`) | Batch L1/L2 logistic/ridge (`scikit-learn`) on union | **Proposed task (Tier 1):** parameter average (safe) + optional dual merge (documented approximate for nonlinear loss) |
| **`kmeans`, `micro`** | Mergeable $(\varepsilon, k)$-coresets / BICO micro-cluster CF union + weighted $k$-means++ re-clustering | **`bounded error`** | $(1 + \varepsilon)$ k-means objective ratio (Feldman & Langberg 2011; Ackermann et al. 2012; Fichtenberger et al. 2013) | `micro` CF summaries: `(16 + 8 d)` B/cluster -> `~1,480` clusters at $d=20$ in `256 KiB`; coreset size $O((k d / \varepsilon^2) \log(1/\delta))$ fits `256 KiB` for $k \le 10, d \le 16, \varepsilon \ge 0.25$ | `scikit-learn` `KMeans` on union (compare objective inertia ratio $\le 1+\varepsilon$) | **Proposed task (Tier 1):** exact CF-union (`ClusterSummary::merge_plain`) + weighted Lloyd/k-means++ over merged `micro`/`kmeans` centers |
| **`pca`** (`StreamPca`) | Full `EwCov` merge (exact) or **Frequent Directions** sketch merge (Liberty 2013; Ghashami et al. 2016) | **`exact`** (via `EwCov`) / **`bounded error`** (FD sketch) | FD: $\|A^\top A - B^\top B\|_2 \le \|A - A_r\|_F^2 / (\ell - r)$ deterministically across arbitrary merge trees | FD sketch: `8 \ell k` B (`32 KiB` at $k=200, \ell=20$; vs `EwCov` `160 KiB` at $k=200$) | `numpy.linalg.svd` / `faer` eigensolver on union | **Proposed task (Tier 2):** delegate exact `pca` merge to `EwCov` when $k \le 180$, or add Frequent Directions option for high-$k$ streaming merge |
| **`tdigest`** (`TDigestModel`) | Centroid union + Dunning $k_1$ merge pass | **`heuristic`** | Empirically $O(1/\delta)$ at tails ($< 2 \times 10^{-3}$ at $\delta=100$); no worst-case adversarial merge-tree bound | `16(\delta + 1)` B centroids (`~1.6–3.2 KiB` at $\delta=100..200$); `0` extra bytes | `tdigest` 0.5.2 / `crick` merge + exact `numpy.quantile` | **Proposed task (Tier 1):** add `TDigest::merge` (`0` extra bytes, explicitly labeled heuristic, alongside exact `DdSketch::merge`) |
| **KLL / Compactor sketch** (alternative for `held_median`, rank quantiles, conformal scores) | Karnin–Lang–Liberty (2016) mergeable compactor hierarchy | **`bounded error`** | $\Pr[\sup_q \lvert \hat{r}(q) - r(q) \rvert > \varepsilon] \le \delta$ under arbitrary merge trees (Agarwal et al. 2013; Karnin et al. 2016; Ivkin et al. 2019 weighted) | $O((1/\varepsilon)\sqrt{\log(1/\varepsilon\delta)})$ `f64`s: `~4–12 KiB` for $\varepsilon=0.005, \delta=10^{-3}$ (easily fits `256 KiB`) | Apache `datasketches` `kll_floats_sketch` + exact `numpy.quantile` | **Proposed task (Tier 2):** add KLL sketch as bounded-error mergeable uniform-rank alternative to `tdigest` & `held_median` |
| **`held_median`** (refit residual median) | Union of held `(r_i, w_i)` rows if within cap, else KLL/DDSketch | **`exact`** (within cap) / **`bounded error`** (via KLL) | `0` if union $\le$ cap; $(\varepsilon, \delta)$ rank error via KLL | `16 B` / row (`<= 16,384` rows in `256 KiB`) | Exact weighted median on concatenated rows | **Do not merge directly** (transient refit buffer; use merged robust fit or KLL) |
| **`tails`** (`Tails` Pébay moments) | Pébay 4th-order central moment merge (`w, w2, mean, M2..M4`) | **`exact`** (fixed inputs) / **`none`** (live residuals) | Exact on fixed input values; undefined on live regression residuals (depend on $\hat{\beta}_{t-1}$) | `48 B` / target; `0` extra bytes | `scipy.stats` `skew`/`kurtosis`/`jarque_bera` | **Keep out of model-residual merge**; allow only on fixed-value streams |
| **`psquared`** | None (5 sequential markers) | **`none`** | No merge operator preserves marker invariants | `128 B` / quantile | — | **Refuse** (point users to `ddsketch`, `tdigest`, or proposed KLL) |
| **`gmm`** | Hungarian component alignment (KL/Wasserstein) + Gaussian sufficient-stat merge | **`heuristic`** | Asymptotically consistent when components are well-separated; fails under label switching, partial collapse, or overlapping modes | `8 K (1 + d + d(d+1)/2)` B already stored (`~17 KiB` at $K=10, d=20$); `0` extra bytes | `scikit-learn` `GaussianMixture` on union (compare log-likelihood & ARI) | **Defer** (heuristic & sensitive to separation; `gmm` also overlaps §5) |
| **`krls`** | Union ALD dictionary + re-project, or Random Fourier Features (`RFF`) | **`heuristic`** (ALD union) / **`bounded error`** (RFF) | RFF: $\sup \lvert k(x,y) - \phi(x)^\top \phi(y) \rvert = O(\sqrt{(\ln D)/D})$ + exact additive $D \times D$ Gram (Rahimi & Recht 2007) | ALD union can exceed $M_{\max}$ (`8 M^2` B); RFF Gram `8 D(D+1)/2` B (`160 KiB` at $D=200$) | Exact kernel ridge (`scikit-learn` `KernelRidge`) on union | **Defer** (`krls` overlaps §5; RFF is a separate kernel-approximation spec) |
| **Single trees (`hoeffding_tree_*`, `hat_*`, `sgt_*`)** | None for arbitrary shards (fixed-topology leaf merge only) | **`none`** | Greedy split thresholds & feature selections are arrival-order dependent | — | — | **Refuse** (point to forest union or federated split histograms) |
| **Forests & ensembles (`arf_*`, `amf_*`, `hst`, `rcf`, `online_bagging_*`)** | Forest union (concatenate trees, optionally subsample to budget $M$) | **`heuristic`** (statistical variance reduction) | Reduces variance on i.i.d. shards; not equivalent to single-shard forest (each shard sees $N/S$ rows per tree); boosting weights are sequential (`none`) | $S \times$ single-shard state unless subsampled back to $M$ trees to stay $\le 256\text{ KiB}$ | Held-out accuracy / log-loss / RMSE vs single-shard forest on union | **Proposed task (Tier 3):** budget-preserving tree-pool union for `arf_*`/`amf_*`/`hst`/`rcf`/`online_bagging_*` once Wave 3 lands in `v73` |
| **`amrules`** | Rule-set union + coverage/conflict pruning | **`heuristic`** | No finite-sample equivalence; ordered rules are order-sensitive | Union capped at `max_state_bytes` by dropping lowest-coverage / redundant rules | Held-out MAE vs single-shard `AmRules` | **Defer** (heuristic; lower value than forest union) |
| **Split conformal (fixed $\alpha$, `conformal_rate = 0`)** | Union of conformity-score multisets (or KLL sketch of scores) | **`exact`** (multiset) / **`bounded error`** (KLL) | Exact finite-sample coverage $1 - \alpha$ under exchangeable shards (or $1 - \alpha - \varepsilon$ with KLL) | Exact multiset `8 N` B (exceeds `256 KiB` past `32,768` rows); KLL `~6 KiB` | Exact empirical $(1-\alpha)$-quantile of union scores (`mapie` / `crepes`) | **Proposed task (Tier 2):** pair with KLL sketch for exchangeable distributed conformal calibration |
| **Sequential diagnostics & time-series (`bocpd`, `drift`, `breaks`, `corrchange`, `ACI`, `hmm`, `holt`, `sarima`, `garch`, `dcc`, `hawkes`, `ar`, `vector_ar`, `rcov`, `deco`, `realized`, `power_variation`)** | None across unordered shards (block-contiguous exceptions noted in §8) | **`none`** | Path/lag/transition dependence destroys invariance under unordered sharding | — | — | **Refuse clearly** with actionable message explaining why order is required |

---

## 3. Family 1 — Robust regression, GLMs, expectiles, and robust covariance

### 3.1 Why `huber`, `quantile`, `expectile`, and `glm` are not exact in one pass

In `crates/rheon-core/src/robust.rs`, `expectile.rs`, and `glm.rs`, every row's contribution to the normal equations is weighted by a function of the **current parameter estimate** $\hat{\beta}_{t-1}$ (and, for `huber`/`quantile`, the running residual scale $\hat{s}_{t-1}$):

- **Huber (`robust.rs`):** IRLS weight $w_{\text{rob}}(r_t) = \min(1, d \hat{s}_{t-1} / |r_t|)$ (or redescending Tukey/Andrews/Hampel/Ramsay weights) depends on $r_t = y_t - z_t^\top \hat{\beta}_{t-1}$.
- **Quantile (`robust.rs`):** smoothed check-loss Newton step places rows with $|r_t| < h$ into the band Gram and rows with $|r_t| \ge h$ into gradient nudges $2h\,\psi_\tau(r_t) z_t$.
- **Expectile (`expectile.rs`):** asymmetric squared-loss weight $|\tau - \mathbf{1}\{r_t < 0\}|$ depends on the sign of $r_t$.
- **GLM (`glm.rs`):** canonical/non-canonical IRLS working weight $W(\eta_t) = (d\mu/d\eta)^2 / V(\mu_t)$ and working response depend on $\eta_t = z_t^\top \hat{\beta}_{t-1}$.

Because shard $s$ computes $\hat{\beta}^{(s)}$ and weights on its own subset of $n_s = N / S$ rows, simply summing the shards' weighted Grams $(G_s, r_s)$ mixes weights evaluated at different trajectories $\{\hat{\beta}^{(s)}_t\}$ rather than at the global MLE/M-estimator $\hat{\beta}^\star$.

### 3.2 Principled merge methods from the literature

1. **Hessian-weighted (precision-weighted) averaging / One-step Newton (Chen & Xie 2014; Battey et al. 2018 *Ann. Statist.*; Jordan, Lee & Yang 2019 *JASA* CSL):**
   - Each shard $s \in \{1, \dots, S\}$ converges (or runs online IRLS/Newton) to its local M-estimator $\hat{\beta}_s$ with local Hessian / weighted Gram $H_s = \sum_{i \in \mathcal{D}_s} w_i W(\hat{\beta}_s; x_i, y_i) z_i z_i^\top$.
   - **Zero-communication (one-shot) Hessian-weighted merge:**
     $$\hat{\beta}_{\text{HW}} = \left(\sum_{s=1}^S H_s\right)^{-1} \sum_{s=1}^S H_s \hat{\beta}_s$$
     When $S$ shards are i.i.d. of size $n = N / S$ and the loss is $C^3$-smooth and strongly convex locally (true for **Huber** away from the kink, **GLM** with canonical/bounded links, **Expectile** under continuous residual density, and smooth **`dist_fit`** MLEs):
     - Simple unweighted averaging $\bar{\beta} = \frac{1}{S}\sum_s \hat{\beta}_s$ reduces variance to $O(k/N)$ but leaves each shard's finite-sample $O(k/n) = O(S k / N)$ bias unreduced — so error matches the pooled oracle iff **$S = o(\sqrt{N/k})$**.
     - Hessian-weighted averaging $\hat{\beta}_{\text{HW}}$ preserves this exact $O_p(\sqrt{k/N} + S k / N)$ rate and also handles **unequal shard sizes** and **heterogeneous covariate designs** (where naive averaging fails even for linear OLS!).
   - **One-step Communication-efficient Surrogate Likelihood (CSL; Jordan, Lee & Yang 2019):**
     - Requires one extra round-trip (pass 2): broadcast pilot $\bar{\beta} = \hat{\beta}_{\text{HW}}$, evaluate exact local gradient $g_s(\bar{\beta})$ on each shard, sum $g(\bar{\beta}) = \frac{1}{N}\sum_s g_s(\bar{\beta})$, and take one Newton step $\hat{\beta}_{\text{CSL}} = \bar{\beta} - H_1(\bar{\beta})^{-1} g(\bar{\beta})$ (or global Hessian $\bar{H}^{-1}$).
     - **Error bound:** After $R$ communication rounds, $\|\hat{\beta}^{(R)} - \hat{\beta}_{\text{full}}\|_2 = O_p((k/n)^{(R+1)/2} + \sqrt{k/N})$, contracting exponentially in $R$ and achieving statistical efficiency even up to $S = o(N^{1 - 1/(R+1)})$.
     - Note: rheon's **`docs/GRAM.md` Algorithm H** (`how-to/fit-huber-on-a-gram.md`) already implements the exact fixed-Gram majorization-minimization version of multi-pass Huber over Polars/Parquet using a single Cholesky factor!

2. **Median-of-Means (MoM) and Geometric Median (Weiszfeld) merges (Minsker 2015 *Bernoulli*; Lugosi & Mendelson 2019 *Found. Comput. Math.*):**
   - For **heavy-tailed or adversarially corrupted shards** (where even one poisoned shard corrupts $\hat{\beta}_{\text{HW}}$), compute the geometric median $\hat{\beta}_{\text{GM}} = \arg\min_\beta \sum_{s=1}^S \|\beta - \hat{\beta}_s\|_2$ (or coordinate-wise / trimmed median of shard Grams).
   - **Error bound (Minsker 2015, Cor. 4.1):** If at most $\alpha S$ shards are arbitrarily corrupted ($\alpha < 1/2$) and shard estimators have variance $\sigma^2 / n$, then with probability $\ge 1 - \delta$, $\|\hat{\beta}_{\text{GM}} - \beta^\star\|_2 \le C_\alpha \sqrt{(k + \log(1/\delta)) / N}$ — optimal sub-Gaussian tails with breakdown point up to 50% of shards, **without** finite-sample exactness.
   - **Trade-off:** Requires $S \ge \Omega(\log(1/\delta))$ independent shards (e.g. $S \ge 15$); degrades when $S$ is small ($S = 2, 3$) or shards are non-i.i.d. (e.g. partitioned by feature range).

3. **Quantile regression (`quantile`):**
   - Non-smooth check loss $\rho_\tau(r)$ has a Dirac-delta second derivative. Chen, Liu & Zhang (2019, *JASA*) smooth $\rho_\tau$ with kernel bandwidth $h \asymp (k/N)^{2/5}$ (exactly rheon's bandwidth schedule in `robust.rs`!) and show that one-shot divide-and-conquer QR achieves the pooled $\sqrt{k/N}$ rate only when $S = o((N/k)^{1/5})$ — much stricter than $o(\sqrt{N/k})$ because smoothing bias is $O(h^2)$ and variance is $O(1/(n h))$. Multi-round CSL (2–3 rounds) relaxes this to $S = o(\sqrt{N/k})$.

4. **Robust covariance (`rcov`, `deco`):**
   - **`rcov` (`rcov.rs`):** computes the Barndorff-Nielsen et al. realized kernel and Jacod et al. pre-averaged Hayashi–Yoshida covariance from **consecutive tick-time returns** $\Delta p_t = p_t - p_{t-1}$ and lag-$h$ autocovariances inside a block. Shuffling rows across shards destroys every return pair $\Delta p_t$ -> **`none`** for unordered shards. Across **disjoint complete time blocks** (e.g. separate trading days), block-level estimates average trivially (exact for block averages), but sub-block sharding cannot merge without boundary ticks.
   - **`deco` (`deco.rs`):** tracks Engle–Kelly equicorrelation via per-observation DCC recursion $Q_t = (1 - \alpha - \beta)\bar{Q} + \alpha \epsilon_{t-1}\epsilon_{t-1}^\top + \beta Q_{t-1}$ -> **`none`** for unordered shards (time-ordered recursion). Only the static undecayed correlation matrix $\bar{Q}$ (equivalently `ew_cov`) merges.

### 3.3 State cost vs `256 KiB` cap & oracles

- **State cost:** `huber`, `quantile`, `expectile`, and `glm` **already store** their weighted lower-triangular Gram / Hessian $H_s$ (`8 \cdot k(k+1)/2` B) and coefficient vector $\hat{\beta}_s$ (`8k` B):
  - At $k = 20$: `1,840` B per target (`0.7%` of `256 KiB`).
  - At $k = 100$: `41,200` B per target (`15.7%` of `256 KiB`).
  - At $k = 200$: `162,400` B per target (`62.0%` of `256 KiB`).
  - **One-shot Hessian-weighted merge adds `0` bytes to per-row state!**
  - Note: for `huber` with MAD residual scale (`huber_scale = "mad"`), merging the per-target `EwQuantile` (DDSketch) scales is also exact (`0` extra bytes).
- **Oracles:** `statsmodels.api.RLM` (Huber/Tukey/Hampel/Andrews/Ramsay), `statsmodels.api.GLM`, `statsmodels.regression.quantile_regression.QuantReg` / `scipy.optimize.linprog` (HiGHS), and batch IRLS expectile on the concatenated shards. Verify $\|\hat{\beta}_{\text{HW}} - \hat{\beta}_{\text{full}}\|_2$ decays as $O(S k / N)$ across $S \in \{2, 4, 8, 16\}$ on i.i.d. streams and matches pooled SE within $O(S/N)$.
- **Recommendation:** Add one-shot Hessian-weighted merge (`bounded error`, `0` extra state) as an explicitly approximate utility for `huber`, `glm`, and `expectile` (refusing decay/window/clock and warning when $S > \sqrt{N/k}$), document `rheon.gram` Algorithm H for exact 2-pass Huber, and keep `quantile` / `rcov` / `deco` out of one-shot state merge.

---

## 4. Family 2 — Stochastic gradient & online convex optimization (`sgd`, `pa`, `ftrl`)

### 4.1 Parameter averaging and Polyak–Ruppert averaging (`sgd`, `pa`)

- **Method:** Given $S$ shards with fitted weights $\hat{w}_s$ (or Polyak–Ruppert averaged weights $\bar{w}_s$ when `average=True`, landed in Task 524) and effective sample weights $W_s = n_{\text{eff}, s}$:
  $$\hat{w}_{\text{merged}} = \frac{\sum_{s=1}^S W_s \hat{w}_s}{\sum_{s=1}^S W_s}$$
  For standardized `sgd`/`pa`, feature means and variances (`EwDiag`) merge **exactly** via Chan's formula, and each shard's standardized slopes $\tilde{w}_s$ are first unscaled to raw units (or re-projected onto the merged standardizer's coordinates: $\tilde{w}_{\text{merged}, j} = \sigma_{\text{merged}, j} \cdot \frac{\sum_s W_s (\tilde{w}_{s,j} / \sigma_{s,j})}{\sum_s W_s}$) before averaging!
- **Known theoretical bounds:**
  - **Parallelized SGD (Zinkevich et al. 2010 *NeurIPS*):** One-shot averaging of $S$ independent SGD runs on $n = N/S$ samples each converges to the global optimum at the same asymptotic variance as $N$-sample SGD for strongly convex smooth losses.
  - **Exact finite-sample rate (Zhang, Duchi & Wainwright 2013 *JMLR*, Thm. 1):** For $\mu$-strongly convex, $L$-smooth losses with bounded third derivatives, one-shot averaging of $S$ local ERM / Polyak-averaged SGD solutions has mean-squared error:
    $$\mathbb{E}\left[\|\hat{w}_{\text{merged}} - w^\star\|_2^2\right] \le \frac{2\,\mathrm{tr}(H^{-1}\Sigma H^{-1})}{N} + O\!\left(\frac{S^2}{N^2}\right) + O\!\left(\frac{S}{N^{3/2}}\right)$$
    Hence **one-shot averaging achieves the minimax optimal $O(1/N)$ centralized rate whenever $S \le O(\sqrt{N})$**!
  - **Non-strongly-convex (general convex / hinge / epsilon-insensitive / `pa`) losses:** Without curvature, shard bias does not cancel as fast; worst-case excess risk scales as $O(1/\sqrt{N/S}) = O(\sqrt{S/N})$ (Shamir & Srebro 2014 *Allerton*), and for Passive-Aggressive (`pa`) linear classifiers, McDonald, Hall & Mann (2010 *NAACL*) prove that one-shot parameter mixing reduces mistake-bound variance by $1/S$ only on linearly separable / low-noise streams, while iterative mixing needs extra passes.
  - **Elastic Averaging SGD (EASGD, Zhang et al. 2015 *NeurIPS*):** Couples workers to a center variable $\tilde{w}$ via quadratic penalty $\frac{\rho}{2}\|w_s - \tilde{w}\|^2$ every $\tau$ steps — **requires synchronous/asynchronous communication during training**, so it is **not** a post-hoc saved-state merge.
- **State cost:** `0` extra bytes (`sgd`: `8 k` B weights + `8 k` B `average` + `24 k` B `EwDiag` = `40 k` B = `8 KiB` at $k = 200$; `pa`: `16 k` B + `24 k` B `EwDiag`).

### 4.2 FTRL-Proximal (`ftrl`)

In `crates/rheon-core/src/ftrl.rs` (McMahan et al. 2013), undecayed state holds three vectors per target: $z = \sum_t (g_t - \sigma_t b_t)$, $n = \sum_t g_t^2$, and $d = \sum_t \sigma_t = \sqrt{n}/\alpha$.

- **Case A — Linear loss ($\ell_t(b) = c_t^\top b$):** Because $g_t = c_t$ does not depend on $b_t$, **pure dual-averaging (`sigma_t = 0`, Xiao 2010) is exact**: $z_{\text{merged}} = \sum_s z_s$ and $n_{\text{merged}} = \sum_s n_s$. However, rheon's `ftrl` supports `Squared` and `Logistic` losses, where $g_t = (p_t - y_t) z_t$ **does** depend on $b_t$, AND includes proximal anchoring $-\sigma_t b_t$ inside $z_t$!
- **Case B — Dual/gradient sum merge on `Squared`/`Logistic`:** Setting $z_{\text{merged}} = \sum_s z_s$ and $n_{\text{merged}} = \sum_s n_s$ (with $\sum_s \sigma_s b_s$ summed and proximal curvature $\sqrt{\sum n_s}/\alpha \le \sum \sqrt{n_s}/\alpha$) **underestimates** the accumulated proximal anchoring denominator by a factor up to $\sqrt{S}$ (since $\sqrt{\sum_s n_s} \approx \frac{1}{\sqrt{S}} \sum_s \sqrt{n_s}$)! That inflates the merged step size by $\sqrt{S}$ unless one instead preserves the additive proximal sum $d_{\text{merged}} = \sum_s d_s$ (which `Ftrl` already tracks for decayed runs!).
  - Keeping $z_{\text{merged}} = \sum_s z_s$ and $d_{\text{merged}} = \sum_s d_s$ solves the exact sum of the shards' proximal surrogate objectives:
    $$\hat{b}_{\text{FTRL-merge}} = \arg\min_b \left\{ \left(\sum_{s=1}^S z_s\right)^\top b + \frac{1}{2} \sum_{i} \left(\frac{\beta}{\alpha} + \sum_{s=1}^S d_{s,i} + \lambda_2\right) b_i^2 + \lambda_1 \|b\|_1 \right\}$$
    Notice two clean properties: (1) it preserves **L1 sparsity** (`|z_merged| <= l1` zeroes coordinates cleanly, unlike raw weight averaging which destroys sparsity unless re-thresholded!), and (2) when $\lambda_1 = 0$, it reduces to **diagonal-AdaGrad-precision-weighted parameter averaging**!
  - **Exactness class:** **`bounded error`** (same $O(1/\sqrt{N} + S/N)$ bias as Hessian-weighted averaging for smooth strongly convex losses; **exact** for linear loss with $\sigma = 0$).
- **State cost:** `0` extra bytes (`24 k` B per target = `4.8 KiB` at $k = 200$).
- **Oracle:** Batch L1/L2 logistic/ridge regression (`scikit-learn` `LogisticRegression` / `ElasticNet`) and single-stream `rheon` `sgd`/`pa`/`ftrl` over $S \in \{2, 4, 8, 16\}$ i.i.d. shards.
- **Recommendation:** Adopt (`Tier 1`): $n_{\text{eff}}$-weighted parameter averaging (re-projected when standardized) for `sgd`/`pa`, and surrogate-objective $(z, d)$-sum merge (plus optional weight average) for `ftrl`, with `0` extra state bytes and explicit documentation that merging is approximate and requires i.i.d. shards with $S \le \sqrt{N}$.

---

## 5. Family 3 — Clustering, mixtures, latent state, PCA, kernels, and bandits

### 5.1 `kmeans` and `micro`: Mergeable $(\varepsilon, k)$-coresets and CF-tree union

- **Existing foundation in rheon:** `crates/rheon-core/src/cluster/summary.rs` **already stores** exact additive sufficient statistics per cluster (`ClusterSummary`: weight $n$, mean $c$, mean squared radius $r^2$, and exact `ClusterSummary::merge_plain` / `merge_welford` — the BIRCH Clustering Feature `(N, LS, SS)` in mean form!) and exact `FeatureMoments` (`EwDiag`).
- **Exactness gap for `kmeans`:** Merging two $k$-means models with only $k$ centers each ($2k$ weighted points) does **not** carry a worst-case $(1+\varepsilon)$ guarantee on the full $k$-means objective unless the intermediate clusters form an **$(\varepsilon, k)$-coreset**.
- **Mergeable $(\varepsilon, k)$-coresets (Har-Peled & Mazumdar 2004 *STOC*; Feldman & Langberg 2011 *STOC*; Ackermann et al. 2012 *JEA* StreamKM++; Fichtenberger et al. 2013 *ESA* BICO):**
  - Every shard compresses its data into $m$ weighted micro-clusters / coreset points $\{(c_j, w_j)\}_{j=1}^m$ (using `micro` CF-trees as in BICO, or $k$-means++ sensitivity sampling as in Feldman–Langberg).
  - **Merge operator:** Take the union of the $S \cdot m$ weighted micro-clusters (exact `ClusterSummary` preservation, `FeatureMoments` Chan-merged), compress back to $m$ via BICO / merge-and-reduce tree if $S \cdot m > m_{\max}$, and run weighted `lloyd` ($k$-means++ + weighted Lloyd iterations, already implemented in `cluster/kmeans.rs`!) to extract $k$ final centers.
  - **Provable error bound:**
    - If each shard maintains an $(\varepsilon, k)$-coreset of size $m = O\!\left(\frac{k d}{\varepsilon^2} \log \frac{k}{\delta}\right)$ (Feldman & Langberg 2011; improved to $\tilde{O}(k \varepsilon^{-4})$ dimension-independent by Cohen-Addad et al. 2021 *STOC*), then for **every** candidate set of $k$ centers $C$:
      $$(1 - \varepsilon)\,\mathrm{cost}(\mathcal{D}, C) \le \mathrm{cost}(\mathcal{C}_{\text{merged}}, C) \le (1 + \varepsilon)\,\mathrm{cost}(\mathcal{D}, C)$$
      across arbitrary binary merge trees of depth $L$ (scaling $\varepsilon \mapsto \varepsilon / L$, adding a $\log S$ factor via Bentley–Saxe merge-and-reduce).
    - **Without a coreset** (merging plain $k$-means states with only $k$ centers per shard via weighted $k$-means++ over $S \cdot k$ centers): **heuristic** with empirical $1.01\text{–}1.15\times$ inertia ratio when clusters are well-separated, and unbounded worst-case error when a single blob is split differently across shards.
- **Concrete byte budget against `256 KiB` cap:**
  - Each `MicroCluster` (`ClusterSummary` in `cluster/micro.rs`) stores `(w, r2, mean[d], ...)` $\approx 32 + 8 d$ bytes (`192 B` at $d = 20$, `832 B` at $d = 100$).
  - Inside `256 KiB`, one group holds up to **`1,365` micro-clusters at $d = 20$** or **`315` micro-clusters at $d = 100$**!
  - Practical coreset sizing ($m \approx 10 k / \varepsilon^2$): for $k = 5, d = 20, \varepsilon = 0.2$, $m = 1,250$ micro-clusters = **`240 KiB`**, fitting inside `256 KiB`! For larger $(k, d)$ or tighter $\varepsilon = 0.05$, $m$ exceeds `256 KiB` and requires raising `max_state_bytes`.
- **Oracle:** `scikit-learn` `KMeans` on the union of all shards; verify merged inertia $\le (1 + \varepsilon) \cdot \mathrm{inertia}_{\text{union}}$ and cluster ARI against ground truth.
- **Recommendation:** **Adopt (`Tier 1`)** exact `micro` CF-union + re-cluster (reusing existing `ClusterSummary::merge_plain` and `kmeans::lloyd`), and optionally offer a coreset-sized `kmeans` merge (with `micro` as shard summary -> final `kmeans`).

### 5.2 `gmm` (Gaussian Mixture Models)

- **Method:** Each shard holds $K$ Gaussian components $\{(\pi_{s,j}, \mu_{s,j}, \Sigma_{s,j})\}$ (exact first/second moments per component *given* soft assignments). Merging $S$ shards faces two obstacles: (a) **label switching** (component $j$ on shard 1 corresponds to component $\pi(j)$ on shard 2), and (b) **partial splitting/merging** (one mode split into two on shard 1, merged on shard 2).
  - **Approach 1 — Hungarian alignment + sufficient-statistic merge:** Align shard $s$'s $K$ components to a reference shard via minimum-cost bipartite matching (`scipy.optimize.linear_sum_assignment`) using symmetric KL divergence or 2-Wasserstein distance $W_2^2(\mathcal{N}_a, \mathcal{N}_b) = \|\mu_a - \mu_b\|^2 + \mathrm{tr}(\Sigma_a + \Sigma_b - 2(\Sigma_a^{1/2}\Sigma_b\Sigma_a^{1/2})^{1/2})$, then Chan-merge each aligned pair's sufficient statistics.
  - **Approach 2 — Hierarchical EM / Gaussian mixture reduction (Vasconcelos & Lippman 1998; Goldberger & Roweis 2005 *NeurIPS*; Song & Wang 2005):** Treat all $S \cdot K$ shard components as a single $SK$-component GMM and run KL-divergence-minimizing EM (using closed-form Gaussian KL + Chan moments — **no raw data needed**) to compress $SK \to K$ components!
- **Exactness class:** **`heuristic`**. Both approaches avoid label-switching errors when components are well-separated (min Mahalanobis separation $\gg \sqrt{d}$), and hierarchical EM handles unequal component splits cleanly, but neither has a worst-case finite-sample approximation bound under overlapping mixtures or poor shard initialization.
- **State cost:** `0` extra bytes (existing `Gmm` stores $(\pi_j, \mu_j, \Sigma_j)$: `~17 KiB` at $K=10, d=20$; fits `256 KiB`).
- **Oracle:** `scikit-learn` `GaussianMixture` fitted on the union (compare held-out log-likelihood gap and clustering ARI).
- **Recommendation:** **Defer** (heuristic, and `gmm` overlaps §5); if built later, prefer Goldberger–Roweis KL-EM mixture reduction over pure Hungarian matching because it gracefully handles split modes.

### 5.3 `hmm` (Hidden Markov Models, online EM)

- **Analysis:** An HMM's state holds both emission sufficient statistics $(\mu_j, \Sigma_j)$ and the **Markov transition count matrix** $A_{ij} = \sum_{t=2}^T \xi_t(i, j)$ computed via forward–backward / online Cappé EM over **consecutive observations** $(x_{t-1}, x_t)$.
  - On **unordered shards**, consecutive rows in shard $s$ were NOT adjacent in time, so shard-level transition counts $A^{(s)}$ measure arbitrary random-jump transitions, not the Markov chain's generator -> **`none`** (mathematically meaningless).
  - On **contiguous time-block shards** (e.g. separate independent days/episodes), emission statistics suffer the same latent-state permutation ambiguity as GMMs, and $S - 1$ cross-boundary transitions are lost (negligible only when block length $L \gg$ mixing time and regimes are identifiable enough to align across blocks via Hungarian matching on emission densities).
- **Exactness class:** **`none`** (unordered shards); **`heuristic`** only for long independent contiguous episodes with aligned emissions.
- **Recommendation:** **Refuse** unordered HMM merging explicitly.

### 5.4 `pca` (`StreamPca`: SVD and CCIPCA)

- **Analysis:** `StreamPca` maintains only the top $r$ principal directions (`8 r k` B under CCIPCA; `8 (r+2) k` B under Brand/Hestenes incremental SVD). Truncated rank-$r$ subspaces from different shards **cannot** merge exactly because variance discarded in the $(r+1)\dots k$ tail on one shard can align with the top-$r$ subspace on another.
- **Two principled solutions:**
  1. **Exact merge via `EwCov` (when $k \le 180$):** Run undecayed `ew_cov` on each shard (`8 k(k+1)/2` B = `130 KiB` at $k = 180$), merge exactly under Task 528, and extract top-$r$ eigenvectors once post-merge. Exact (`0` approximation error).
  2. **Frequent Directions (FD) deterministic matrix sketch (Liberty 2013 *KDD*; Ghashami, Liberty, Phillips & Woodruff 2016 *SIAM J. Comput.*):**
     - Maintain an $\ell \times k$ sketch matrix $B$ ($\ell > r$, e.g. $\ell = 2 r$ or $r + 1/\varepsilon$).
     - **Merge operator:** Vertically stack $[B_1; B_2] \in \mathbb{R}^{2\ell \times k}$, compute thin SVD $U \Sigma V^\top$, shrink squared singular values $\tilde{\sigma}_i^2 = \max(0, \sigma_i^2 - \sigma_\ell^2)$, and set $B_{\text{merged}} = \tilde{\Sigma}_{1:\ell} V_{1:\ell}^\top$.
     - **Deterministic error bound (Ghashami et al. 2016, Thm. 3.1):** Across **any** merge tree and **any** (even adversarial!) shard partition, with zero randomness:
       $$0 \preceq A^\top A - B^\top B \quad \text{and} \quad \|A^\top A - B^\top B\|_2 \le \frac{\|A - A_r\|_F^2}{\ell - r}$$
       where $A_r$ is the best rank-$r$ approximation of the union matrix $A$ (with centered mean handled by merging the exact global mean $m$ and injecting the rank-1 mean-shift vectors $\sqrt{W_s}(m_s - m)$ before shrinking!).
     - **State cost vs `256 KiB` cap:** `8 \ell k + 16 k` bytes. At $k = 500, r = 5, \ell = 32$: **`136 KiB`** (fits `256 KiB` easily, vs `EwCov`'s `1.0 MiB` which breaches the cap by `4x`!).
     - **Oracle:** Exact `numpy.linalg.svd` / `faer` eigendecomposition on the union matrix; assert the exact spectral-norm inequality $\|A^\top A - B^\top B\|_2 \le \|A - A_r\|_F^2 / (\ell - r)$ and PSD inequality $A^\top A - B^\top B \succeq 0$ hold on every test stream.
- **Recommendation:** **Proposed task (`Tier 2`):** Add a Frequent Directions mergeable PCA mode (or sketch helper) for high-dimensional ($k > 180$) sharded PCA, while directing moderate-$k$ users to exact `ew_cov` merge.

### 5.5 `krls` (Kernel RLS) and `bandit` (Contextual Linear Bandits)

- **`krls` (`krls.rs`):** Maintains an ALD dictionary of up to $M$ kernel atoms (`8 M^2` B inverse kernel matrix). Two shards select different ALD dictionaries $\mathcal{D}_1, \mathcal{D}_2$.
  - **Dictionary union + re-projection (`heuristic`):** Pool dictionaries $\mathcal{D}_1 \cup \mathcal{D}_2$, prune back to $M$ atoms via ALD, and project dual weights — loses information whenever $|\mathcal{D}_1 \cup \mathcal{D}_2| > M$ and has no finite-sample exactness bound.
  - **Random Fourier Features (Rahimi & Recht 2007 *NeurIPS*, `bounded error`):** Map $x \mapsto \phi(x) \in \mathbb{R}^D$ using deterministic Philox random frequencies (shift-invariant kernels `rbf`/`laplace`) and run exact `ewridge` on $\phi(x)$. Then shard merging is **exact** in $O(D^2)$ bytes (`160 KiB` at $D = 200$), with uniform kernel approximation error $O(\sqrt{(\ln D)/D})$ — though this is a separate feature-map / model option, not a merge of existing `Krls` states.
- **`bandit` (`bandit.rs`):** Each arm $a \in \{1, \dots, K\}$ stores exact undecayed ridge sums $(D_a, d_a)$ (`8 K (k(k+1)/2 + k + 1)` B, e.g. `22 KiB` for $K = 10, k = 20$).
  - When undecayed, summing $(D_a, d_a)$ across shards gives the **exact** ridge posterior $A_a^{-1} b_a$ for the union of logged `(x, arm, reward)` events!
  - **Crucial caveat:** Exploration decisions (`LinUCB`, `LinTS`, `EpsilonGreedy`) are policy-dependent, so the merged state gives the exact **post-merge serving policy** from the union of logged observations, **not** the same per-row exploration path or cumulative regret as a single sequential run (and Philox draw counter $n$ is summed for future serving only).

---

## 6. Family 4 — Quantile, median, tail, and nonparametric sketches

### 6.1 `ddsketch` (`DdSketchModel`, `ewm_quantile`) — **EXACT**

- **Method (Masson, Rim & Lee 2019 *PVLDB*, §2.2–2.3):** Undecayed, unwindowed `DdSketch` maps every $x$ deterministically via pure-arithmetic `key(x)` (already OS-independent in `crates/rheon-core/src/ddsketch.rs`!) to sparse buckets `(key: i32, weight: f64)` plus `zero_count: f64`.
- **Merge rule:** Sum `zero_count`, `w_sum`, `w2_sum`, and bucket weights at matching integer keys across shards (with exact/compensated summation for permutation bit-identity!). If any shard triggered lowest-bucket collapse (`floor`), set `floor = max(floor_s)` and fold every bucket with `key < floor` into `floor` (and collapse lowest buckets if the union exceeds `max_state_bytes`).
- **Exactness class:** **`exact`**. When no shard collapsed and the union fits `max_state_bytes`, the merged sketch is **mathematically identical** to a single-shard sketch on the union (preserving the exact $\alpha$ relative error bound with **zero** error inflation!). When collapsed, every quantile above `max(floor_s)` still preserves exact $\alpha$ accuracy and every rank remains exact.
- **State cost:** `12 B` per live bucket (`0` extra state bytes). Typical 10-decade range at default $\alpha = \tanh(1/128)$ uses `~1,470` buckets = `17.6 KiB` (`6.9%` of `256 KiB`).
- **Oracle:** `ddsketch` 3.0.1 (`DDSketch.merge`) and exact `numpy.quantile` / tail means on the union.
- **Recommendation:** **Promote directly into Task 528** (exact additive merge, implemented in `rheon_core::shard_merge`!).

### 6.2 `tdigest` (`TDigestModel`) — **HEURISTIC**

- **Method (Dunning & Ertl 2019):** Flush each shard's buffer, pool all shards' centroids (at most $\delta + 1$ per shard), sort by mean, and run one $k_1$ merge pass (alternating ascending/descending sweeps to reduce directional bias).
- **Exactness class:** **`heuristic`**. Empirical rank error stays near $O(1/\delta)$ at extreme tails ($q \in \{0.001, 0.01, 0.99, 0.999\}$), and `tdigest` is already used inside `audit.rs` for pooled median/MAD; however, **no worst-case adversarial error bound exists** (Cormode, Karnin, Liberty, Thaler & Veselý 2021 *ACM TODS* construct merge orders that inflate t-digest rank error past $O(1/\delta)$).
- **State cost:** `16(\delta + 1)` B centroids + buffer (`1.6–3.2 KiB` at $\delta = 100..200$; `0` extra bytes).
- **Oracle:** `tdigest` 0.5.2 / `crick` merge + exact `numpy.quantile` on union across normal, lognormal, Student-$t(3)$, Pareto(2.5), and adversarial sorted-shard inputs.
- **Recommendation:** **Proposed task (`Tier 1`):** Expose `TDigest::merge` with `0` extra bytes, clearly documented as heuristic (empirical accuracy, no adversarial merge-tree guarantee).

### 6.3 KLL / Compactor sketch (principled bounded-error alternative for `held_median`, uniform-rank quantiles, and conformal scores)

- **Method (Agarwal, Cormode, Huang, Phillips, Wei & Yi 2013 *PODS*; Karnin, Lang & Liberty 2016 *FOCS*; Ivkin, Edelman, Kumar & Braverman 2019 *KDD* weighted KLL):**
  - Maintains a hierarchy of compactors (sorted arrays at levels $h = 0, 1, \dots, H$) where capacity shrinks geometrically $c_h \approx k \cdot (2/3)^{H - h}$ down to a floor of 2. Whenever level $h$ overflows, it drops either the even-indexed or odd-indexed half (chosen uniformly via deterministic Philox coin flip, promoting the kept half to level $h + 1$ with double weight).
  - **Merge operator:** Concatenate level-$h$ buffers across shards for each $h = 0, \dots, \max H_s$, then compact bottom-up wherever $|B_h| > c_h$.
- **Exactness class:** **`bounded error`** (provably **fully mergeable** under arbitrary merge trees, including adversarial shard orderings!).
- **Explicit error bound (Karnin, Lang & Liberty 2016, Thm. 1; Cormode et al. 2021):**
  - Setting compactor parameter $k = O\!\left(\frac{1}{\varepsilon} \sqrt{\log \frac{1}{\varepsilon \delta}}\right)$ guarantees uniformly across all quantiles $q \in [0, 1]$ and any merge DAG:
    $$\Pr\!\left[\sup_{x \in \mathbb{R}} \left|\hat{F}(x) - F(x)\right| > \varepsilon\right] \le \delta$$
  - Optimal space complexity $O\!\left(\frac{1}{\varepsilon} \sqrt{\log \frac{1}{\varepsilon \delta}}\right)$ (exponentially better than Greenwald–Khanna's $O(\frac{1}{\varepsilon}\log(\varepsilon N))$ and strictly bounded independent of stream length $N$!).
  - Note on deterministic GK / Q-Digest: fixed-universe Q-Digest has deterministic $\varepsilon$ error for integer/bounded keys; deterministic MRL / GK lacks arbitrary-merge-tree optimality (Agarwal et al. 2013 prove randomized compactors are strictly tighter for arbitrary merges).
- **State cost vs `256 KiB` cap:**
  - Total stored `f64` items $\le 3 k + H$:
    - $\varepsilon = 0.01, \delta = 10^{-3}$ ($k \approx 200$): `~600` floats = **`4.8 KiB`** (`1.8%` of `256 KiB`).
    - $\varepsilon = 0.005, \delta = 10^{-3}$ ($k \approx 400$): `~1,200` floats = **`9.6 KiB`** (`3.7%` of `256 KiB`).
    - $\varepsilon = 0.001, \delta = 10^{-4}$ ($k \approx 2,400$): `~7,200` floats = **`57.6 KiB`** (`22.0%` of `256 KiB`).
  - Weighted KLL (Ivkin et al. 2019) doubles item size (`(value, weight) = 16 B`) -> still only **`9.6–115 KiB`**, comfortably inside `256 KiB`!
- **Oracle:** Apache DataSketches (`datasketches` Python package, `kll_doubles_sketch`, Apache-2.0) and exact `numpy.quantile` over 1,000-shard balanced, left-deep, and adversarial sorted merge trees.
- **Recommendation:** **Proposed task (`Tier 2`):** Add a bounded `KllSketch` in `rheon-core` (deterministic Philox compaction coin flips -> cross-OS bit-exact!) as the provably mergeable uniform-rank quantile sketch and optional backing sketch for distributed split-conformal calibration.

### 6.4 Exact fixed-grid histograms, `psquared`, `held_median`, `tails`, `isotonic`, and `dependence`

- **Exact fixed-grid histograms (fixed user-supplied bin edges):** **`exact`** additive count/moment merge (`0` error on bin counts; value quantization error $\le \Delta/2$). Already how `calibration` bins and fixed-edge `marginal` bins work (`Task 528`).
- **`psquared` (`psquared.rs`, Jain & Chlamtac 1985):** Maintains 5 sequential parabolic markers per quantile (`128 B` / level) updated by piecewise-quadratic interpolation as each sample arrives. Has **no** merge operator -> **`none`**.
- **`held_median` (`held_median.rs`):** Exact weighted order-statistic tree of rows held during a robust refit (`16 B` / row). Merging two trees is exact only by taking the union of held rows (capped at `<= 16,384` rows in `256 KiB`), which is unnecessary once a robust model finishes its refit; where a mergeable median sketch is needed, use `ddsketch` (relative error) or KLL (uniform rank error).
- **`tails` (`tails.rs`):** Note the naming distinction in `rheon-core` — `Tails` is **not** a quantile sketch, it is Pébay's 4th-order central moment accumulator `(w, w2, mean, M2, M3, M4)` (`48 B` / target) over a model's recursive residuals $v_t = (y_t - \hat{y}_t) / \text{infl}_t$. On fixed scalar observations, `Tails` merges **exactly** via Pébay's two-set merge; on a live model's recursive residuals, $v_t$ depends on sequential $\hat{\beta}_{t-1}$ -> **`none`**.
- **`isotonic` (`isotonic.rs`):** Without a window or decay, `Isotonic` stores a sorted map `(x -> (W, S = sum w y))` (`40 B` / distinct $x$ / target) and runs Pool Adjacent Violators (PAV) over those pooled pairs. Summing `(W, S)` by exact key `x` across shards and running one PAV pass is **mathematically exact**! Only caveat: if the union of distinct $x$ values across shards exceeds `max_state_bytes` (`6,553` distinct $x$ at `256 KiB`, 1 target), the merge must refuse atomically naming the merged bytes and cap.
- **`dependence` & adaptive-quantile `marginal` bins:** Quantile bin edges are learned during warm-up from each shard's own sample, so shard 1's edges $\{e_{1,b}\}$ do not match shard 2's $\{e_{2,b}\}$. Direct bin addition is invalid (`none`); merging requires either fixed pre-declared edges (exact) or a 2-pass protocol (Pass 1: merge KLL sketches to get global quantile edges; Pass 2: exact fixed-edge bin merge).

---

## 7. Family 5 — Trees, rules, forests, and ensembles (`615–621` context)

### 7.1 Single decision trees (`hoeffding_tree_classifier`, `hoeffding_tree_regressor`, `hat_*`, `sgt_*`)

- **Why single trees cannot merge exactly:** In `HoeffdingTree*`, `Hat*`, and `Sgt*`, every internal split `(feature, threshold)` is greedily chosen the moment the Hoeffding / $t$ / $F$ bound fires on that shard's arrival sequence. Two shards produce non-isomorphic tree topologies with incompatible split features and cutpoints.
  - **Only narrow exact subcase:** If a **frozen skeleton topology** (fixed internal splits) is broadcast to all shards, then leaf sufficient statistics (`GaussianObs`, `QoObserver`, `LeafLinear` Ridge Gram, `GradHessStats` in `sgt.rs` which already implements `GradHessStats::merge`!) merge **exactly** leaf-by-leaf.
  - **General single-tree merge across arbitrary shards:** **`none`**.

### 7.2 Forests and online bagging ensembles (`arf_*`, `amf_*`, `half_space_trees`, `random_cut_forest`, `online_bagging_*`, `online_boosting_*`)

- **Forest / ensemble union (`arf_*`, `amf_*`, `half_space_trees`, `random_cut_forest`, `online_bagging_*`):**
  - **Method:** Pool the $M$ base trees from each of the $S$ shards into a combined forest of $S \cdot M$ trees (using each tree's shard accuracy/weight or uniform weights), and — to respect rheon's `256 KiB` cap — either keep all $S \cdot M$ if within `max_state_bytes`, or select/subsample the top/stratified $M$ trees (or shrink per-tree node budgets proportionally via `set_state_cap`).
  - **Exactness class:** **`heuristic`** (statistically principled variance reduction on i.i.d. shards, **not** equivalent to a single-shard forest trained on all $N$ rows: each tree saw only $N/S$ rows, so tree depth / bias reflects $N/S$ rather than $N$, while ensemble variance drops by $1/(S \cdot M)$).
  - **Special note on Aggregated Mondrian Forests (`amf_*`, Task 617):** Mondrian processes satisfy **projective consistency** (Roy & Teh 2008; Mourtada, Gaïffas & Scornet 2021 *AoS*): the prior distribution over Mondrian partitions is invariant to data order. However, two shards draw independent random Mondrian realizations on different bounding boxes, so there is no single-tree merge — only forest union (which preserves calibration and cuts variance!).
  - **Online boosting (`online_boosting_*`, Task 618):** Oza–Russell boosting passes sequential Poisson weights $\lambda_m$ from learner $m$ to $m+1$ depending on learner $m$'s online error trajectory, and ADWIN-boosting resets members sequentially -> **`none`** (merging independent boosted chains as a bagged mixture of boosts is a heuristic meta-ensemble, not a merged booster).
- **State cost vs `256 KiB` cap:**
  - Unpruned union grows as $O(S \cdot \text{cap})$, **violating** `256 KiB` as soon as $S \ge 2$!
  - Budget-preserving union (subsampling $M / S$ trees per shard, or setting `max_state_bytes` to $S \cdot \text{cap}$ explicitly) keeps merged state $\le \text{cap}$.
- **Oracle:** Held-out accuracy / log-loss / RMSE comparison against single-shard `river` and `rheon` forests on the union of shards (and verifying improvement over any individual shard's forest).

### 7.3 `amrules` (Task 620)

- **Method:** **Rule-set union** — combine learned rules across shards, deduplicate identical antecedent literal boxes (merging their `LeafLinear` Ridge Grams / mean stats exactly where boxes coincide), and drop lowest-coverage / highest-error redundant rules to stay inside `max_state_bytes`.
- **Exactness class:** **`heuristic`** (valid for `ordered_rule_set = False` unordered rules; for `ordered_rule_set = True`, firing priority depends on discovery order, so merging two ordered lists is ill-defined).
- **State cost:** Bounded by `max_state_bytes` after pruning (`default_rule` merged via weighted average / Ridge Gram).
- **Oracle:** Held-out MAE vs single-shard `AmRules` and `river.rules.AMRules` on the union.

---

## 8. Family 6 — Time-series models and sequential diagnostics

### 8.1 Exact or bounded-error islands

1. **`seqtest` (anytime-valid e-values, `seqtest.rs`):**
   - **Method (Vovk & Wang 2021 *Ann. Statist.*):** If $E_1, \dots, E_S$ are valid e-values computed on **independent** shards ($\mathbb{E}_{H_0}[E_s] \le 1$), their product $E_{\text{total}} = \prod_{s=1}^S E_s$ (equivalently $\ln E_{\text{total}} = \sum_{s=1}^S \ln E_s$, and `n_pos = sum n_pos_s`, `n_neg = sum n_neg_s`) is an **exact** valid e-value ($\mathbb{E}_{H_0}[\prod_s E_s] = \prod_s \mathbb{E}_{H_0}[E_s] \le 1$) satisfying Ville's inequality $\Pr_{H_0}(E_{\text{total}} \ge 1/\alpha) \le \alpha$!
   - **Subtlety:** Because each shard's predictable betting fraction $\lambda_t^{(s)} = \max(0, (n^+_s - n^-_s)/(n_s + 1))$ only observes its own past, $\prod_s E_s$ does **not** equal the sequential single-stream $E_N$ bit-for-bit (and loses a small $O(S \log(N/S))$ Kelly-wealth learning-rate penalty across shards); yet statistical Type-I error validity is **exact**.
   - **Note on p-values (fixed-horizon non-sequential diagnostics):** Where shards produce independent fixed-horizon p-values, Fisher's method ($-2\sum \ln p_s \sim \chi^2_{2S}$), Stouffer's z-score ($\sum \Phi^{-1}(1 - p_s)/\sqrt{S}$), or the Cauchy Combination Test (Liu & Xie 2020 *JASA*, valid even under arbitrary dependence!) combine them without raw data, though none apply to sequentially stopped tests.
   - **State cost:** `32 B` / target (`0` extra bytes).
2. **Non-adaptive split conformal (`Conformal` with `conformal_rate = 0`, exchangeable shards):**
   - When $\alpha_t \equiv \alpha$ is fixed (no adaptive feedback), conformity scores are exchangeable multisets: union of score multisets gives **exact** finite-sample $1 - \alpha$ coverage (or **bounded error** $1 - \alpha - \varepsilon$ using a `~6 KiB` KLL sketch of conformity scores!).
3. **`spectral` (`spectral.rs`, undecayed & unwindowed, clocked):**
   - Generalized Lomb–Scargle sufficient statistics ($A, B, Q, S, U_k, X_k, V_k$) are complex linear sums $\sum_s w_s y_s e^{2\pi i f_k (t - \tau_s)}$. If every shard records its reference clock $t_s$, rotating each shard to a common reference $t^\star = \max_s t_s$ via $e^{2\pi i f_k (t^\star - t_s)}$ and adding is **mathematically exact** (`+8 B` origin stamp per shard).
4. **`ewm_moments` (`ewm_moments.rs`, unlagged & undecayed):**
   - Pébay multivariate central co-moment merge (`Summary::merge` already exists in `ewm_moments/layout.rs:608`!) is **exact** to rounding (`0` extra bytes).
5. **`dist_fit` exponential-family subset (`normal`, and proposed `lognormal`/`gamma`/`exponential` from Task 610):**
   - Exact additive sufficient statistics ($\sum w, \sum w x, \sum w x^2$ or $\sum w \ln x$); non-exponential families (`t`, `skewt`, `ged`, `nig`, `jsu`) fall under §3's 1-step Fisher/Newton CSL merge (`bounded error` $O_p(S/N)$).

### 8.2 Strictly sequential models and diagnostics (`none` for unordered shards)

The following models and diagnostics **cannot be merged across unordered shards** because their estimand is inherently defined by the sequential order of observations, cross-row lags, or path-dependent adaptive feedback:

| Model / diagnostic | Exact obstruction | Contiguous-block note (ordered non-overlapping time slices) |
|---|---|---|
| **`bocpd`** | Run-length posterior $P(r_t \mid y_{1:t})$ tracks contiguous regime durations; shuffling rows destroys all runs | Even across contiguous time blocks, run-length hazard at block boundaries requires sequential forward propagation from the end state of block $s$ into block $s+1$ (i.e. normal `save`/`load` continuation, not parallel sharding) |
| **`drift`** (`ADWIN`, `PageHinkley`, `CUSUM`, `DDM`, `EDDM`, `KSWIN`) | Tests whether the **ordered** stream's mean/error shifted over time | Unordered merge has no meaning; independent parallel streams can only combine alarm flags via Bonferroni/Holm |
| **`breaks`** (`CUSUM`, `CUSUM-sq`, `Chow`, `MOSUM`, `TwinFit`) | Recursive residuals and structural break dates depend on chronological sequence | Same as `drift` |
| **`corrchange`** | Sliding-window / monitoring correlation break detector over chronological windows | Same as `drift` |
| **Adaptive conformal (`ACI`, `conformal_rate > 0`)** | $\alpha_{t+1} = \alpha_t + \gamma(\alpha - \text{err}_t)$ is a sequential feedback control loop | Only non-adaptive (`conformal_rate = 0`) score multisets / KLL sketches merge |
| **`holt`, `sarima`, `garch`, `dcc`, `hawkes`** | State-space / volatility / self-exciting intensity recursions depend on every preceding innovation and inter-event time | Strictly sequential; requires chronological continuation (`save`/`load`), never parallel shard merge |
| **`ar`, `vector_ar`** | Lagged predictors $(y_{t-1}, \dots, y_{t-p})$ require contiguous history | Only if shards are **contiguous time blocks** with $p$-row overlap halos do the underlying lagged Gram matrices merge exactly via Task 528 |
| **`realized`, `power_variation`** | Sum functions of consecutive log-returns $\Delta p_t = p_t - p_{t-1}$ | Unordered: **`none`**. Contiguous time blocks: **exact** additive sum *minus* the $S - 1$ cross-boundary returns (zero error when blocks are separate trading days with overnight returns excluded) |

---

## 9. Concrete recommendations and proposed tasks for the user

To keep `rheon`'s guarantees crystal clear, **exact** merges (Task 528) and **approximate / bounded-error** merges (Task 529) should never share an unmarked API: any approximate merge must declare its exactness class and assumptions (e.g., i.i.d. shards, $S \le \sqrt{N/k}$) in its docstring and return/surface metadata.

Ranked by mathematical rigor, memory safety against the `256 KiB` cap, and user value:

1. **Proposal 529-A — Fold newly identified exact merges into Task 528 (`exact`, `0` extra state):**
   - Include **`ddsketch`** (exact sparse bucket union + collapse-floor handling), **`ewm_moments`** (unlagged, undecayed Pébay merge), **`isotonic`** (unwindowed/undecayed `(x, W, S)` map union + single PAV pass, cap-checked), **`bandit`** (undecayed per-arm Gram union, clearly documenting serving-only reward model), and **`seqtest`** (independent-shard e-value product $\sum \ln E_s$, clearly distinguishing independent-shard validity from single-stream stopping time).
2. **Proposal 529-B — Zero-extra-state approximate merges for Tier-1 online learners (`bounded error` / `heuristic`, `0` extra state, `SCHEMA_VERSION` unchanged):**
   - `sgd` & `pa`: $n_{\text{eff}}$-weighted parameter averaging (re-projected across Chan-merged `EwDiag` when standardized), exploiting `average=True` (Polyak–Ruppert) where enabled.
   - `ftrl`: surrogate-objective $(z, d)$-sum merge preserving L1 sparsity.
   - `micro` & `kmeans`: exact `ClusterSummary` union + weighted `lloyd` re-clustering (with optional coreset sizing warning).
   - `tdigest`: centroid union + $k_1$ merge pass (explicitly documented as heuristic).
   - `huber`, `glm`, `expectile`: one-shot Hessian-weighted merge $(\sum H_s)^{-1} \sum H_s \hat{\beta}_s$ (refusing decay/window/clock; documenting $S \le \sqrt{N/k}$ and pointing to `rheon.gram` Algorithm H for exact 2-pass Huber).
3. **Proposal 529-C — Bounded-error KLL quantile sketch (`bounded error`, `~5–15 KiB` state, new `rheon-core` primitive):**
   - Implement Karnin–Lang–Liberty (2016) mergeable KLL sketch (weighted + unweighted) using deterministic Philox coin flips, giving provable $(\varepsilon, \delta)$ uniform-rank bounds under arbitrary merge trees (oracle: Apache `datasketches`). Unlocks both provably mergeable rank quantiles and bounded-memory distributed split-conformal calibration (`conformal_rate = 0`).
4. **Proposal 529-D — Frequent Directions mergeable PCA (`bounded error`, `8 \ell k` B state):**
   - Add a `method="frequent_directions"` option (or standalone sketch) for high-dimensional ($k > 180$) streaming PCA that merges deterministically across arbitrary merge trees with the exact $\|A^\top A - B^\top B\|_2 \le \|A - A_r\|_F^2 / (\ell - r)$ spectral bound while staying well inside `256 KiB`.
5. **Proposal 529-E — Budget-preserving forest union for Wave 3 ensembles (`heuristic`, after `v73` wiring):**
   - Once Tasks `615–620` land in `ModelState` (`v73`), add budget-bounded tree-pool union for `arf_*`, `amf_*`, `half_space_trees`, `random_cut_forest`, and `online_bagging_*` (subsampling or shrinking to `max_state_bytes`).
6. **Do not build (refuse cleanly with explanation):**
   - One-shot unordered merges for `bocpd`, `drift`, `breaks`, `corrchange`, adaptive conformal (`conformal_rate > 0`), `hmm`, `holt`, `sarima`, `garch`, `dcc`, `hawkes`, `deco`, `psquared`, single trees (`hoeffding_tree_*`, `hat_*`, `sgt_*`), and `online_boosting_*`.
   - Defer `gmm` hierarchical EM and `krls` ALD union unless explicitly requested (heuristic, weak guarantees, and currently overlapping §5 work).
