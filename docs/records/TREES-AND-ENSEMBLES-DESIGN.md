<!-- kind: record -->
# Trees and ensembles: oracle-library scan and design note

*Status: design note before implementation (PLAN 614, 2026-12-08), covering PLAN 606, 608, and 615–621 on top of `HOEFFDING-TREES-DESIGN.md` (`SCHEMA_VERSION = 72`, `v2.1.0` base `143eb1f23`).*

This record scans `river 0.26.1` (`forest`, `tree`, `ensemble`, `rules`), documents the CapyMOA/MOA and paper conventions for every family in PLAN 615–621, settles the four cross-cutting architectural questions before any new tree or ensemble model is built, and recommends a concrete implementation order.

## 1. Scope and starting inventory

### 1.1 Already built in `v2.1.0`

- **`hoeffding_tree_classifier`** (`crates/rheon-core/src/hoeffding_tree_classifier.rs`, `observer.rs`): VFDT (Domingos & Hulten 2000) with per-`(feature, class)` `GaussianObs` (40 B each), `info_gain` / `gini` / `hellinger` criteria, `majority` / `naive_bayes` / `adaptive` leaf modes, exact per-group `max_state_bytes` (default `262_144` B, ceiling `67_108_864` B) with promise-ranked (`total - max(counts)`) graceful observer deactivation, pure-`libm` transcendentals, frequency weights, and no decay/window.
- **`hoeffding_tree_regressor`** (`crates/rheon-core/src/hoeffding_tree_regressor.rs`, `qo.rs`): FIMT-style mean-leaf regression tree (Ikonomovska, Gama & Dzeroski 2011) with bounded Quantization Observers (Mastelini & de Carvalho 2021; `radius = 0.25`, `max_slots = 32`, both `river` `QOSplitter` bugs fixed), variance-reduction + optional two-sample `t`-test `merit_preprune`, one independent tree per target (`cap / n_targets`), multi-target + formula targets, and **full bank-level residual diagnostics including `conformal=` already wired** (symmetric, asymmetric, multi-level, `emit_conformal_p`, verified in `tests/test_hoeffding_tree_regressor.py`). Missing: **linear leaves** (`model` / `adaptive` leaf modes) and optional **per-leaf local intervals**.
- **Reusable core primitives already in `rheon-core`:**
  - `crates/rheon-core/src/drift/adwin.rs`: Bounded (`max_width`), scale-free (`AdwinRange::Window` default; `AdwinRange::Fixed(1.0)` for `[0, 1]` parity with `river`), serde-ready ADWIN2 with pairwise-merge recomputation on cuts (fixing `river`'s variance-cancellation bug).
  - `crates/rheon-core/src/philox.rs`: Counter-based Philox4x64-10 PRNG (`key = [seed, group_hash]`, `counter = [j, lane, n, slot]`), pure integer + `libm::log` cross-OS bit-exact draws, frozen lanes `0..=3` (`bandit` uniform/normal, `half_space_trees`, `random_cut_forest`).
  - `crates/rheon-core/src/conformal.rs` & `conformal_variants.rs`: Bank-level ACI, multi-level, asymmetric, and conformal p-value machinery.
  - `crates/rheon-core/src/ewridge.rs`, `sgd.rs`, `pa.rs`, `ddsketch.rs`, `tdigest.rs`: Online linear and quantile primitives.

Note on PLAN 470: `PLAN 470` governs the unexported batch GBDT adapter (`python/rheon/polars/_gbdt.py`), not online Hoeffding trees (built in PLAN 503).

---

## 2. Oracle-library scan (`river 0.26.1`, MOA/CapyMOA, and papers)

All `river` inspections below were read directly from installed `river 0.26.1` source in `.venv` and verified with live reproductions. Java/JVM is not installed on this Linux host, so CapyMOA/MOA cannot run locally; MOA/CapyMOA differences are cited from their published papers and reference implementations.

### 2.1 Family-by-family matrix

| Task | Family & papers | `river 0.26.1` oracle & defaults | Core math & MOA/CapyMOA differences |
|---|---|---|---|
| **615** | **Adaptive Random Forest (ARF)**<br>Gomes et al. (2017) *ML* 106(9–10):1469–1495 (clf); Gomes et al. (2018) ESANN (reg) | `forest.ARFClassifier`: `n_models=10`, `max_features="sqrt"`, `lambda_value=6`, `disable_weighted_vote=False` (`Accuracy`), `drift_detector=ADWIN(0.001)`, `warning_detector=ADWIN(0.01)`, `grace_period=50`, `delta=0.01`, `tau=0.05`, `leaf_prediction="nba"`.<br>`forest.ARFRegressor`: same forest defaults except `aggregation_method="median"`, `disable_weighted_vote=True` (`MSE`), `leaf_prediction="adaptive"`, `leaf_model=LinearRegression()`, `model_selector_decay=0.95`. | Each tree draws $k \sim \text{Poisson}(\lambda)$ per row (skipping $k = 0$), samples a fixed random feature subset of size `max_features` per leaf at leaf creation, updates active + optional background tree with weight $k$, feeds out-of-sample error to warning/drift ADWINs (`0/1` error for clf; normalized residual for reg), spawns a fresh background tree on warning, and swaps background tree in on drift.<br>**MOA/CapyMOA difference:** Gomes et al. (2018) / MOA uses `FIMT-DD` with Page-Hinkley/ADWIN on residuals and mean aggregation; `river` uses `HoeffdingTreeRegressor` with `(err + 3 sd) / (6 sd)` empirical-rule normalization and defaults to `median` aggregation. Rheon's `AdwinRange::Window` is strictly scale-free without assuming zero-mean Gaussian residuals. |
| **616** | **Hoeffding Adaptive Tree (HAT)**<br>Bifet & Gavaldà (2009) IDA:249–260 | `tree.HoeffdingAdaptiveTreeClassifier` & `Regressor`: `grace_period=200`, `delta=1e-7`, `tau=0.05`, `bootstrap_sampling=True` (leaf Poisson(1)), `drift_window_threshold=300`, `drift_detector=ADWIN(0.002)`, `switch_significance=0.05`; clf `leaf_prediction="nba"`, reg `leaf_prediction="adaptive"`. | Every internal branch tracks an ADWIN detector on its subtree's prediction errors (`0/1` for clf, `abs(y - y_hat)` for reg) and a running error mean/variance. On increasing error drift, the branch spawns an alternate subtree leaf grown in parallel on incoming rows. Once both main and alternate subtrees observe `> drift_window_threshold` rows, a Hoeffding/Bernstein bound (clf: $\sqrt{2 e (1 - e) \ln(2/\alpha)(1/n_a + 1/n_m)}$) or two-sided Welch $z$-test (reg) swaps the alternate in if significantly better, or prunes it if significantly worse.<br>**MOA difference:** MOA attaches an alternate subtree correctly to the branch slot and only switches on passing the test; `river 0.26.1` has a severe parent-pointer overwrite bug (Section 2.2). |
| **617** | **Aggregated Mondrian Forest (AMF)**<br>Lakshminarayanan, Roy & Teh (2014) NeurIPS; Mourtada, Gaïffas & Scornet (2021) *JRSS-B* 83(3):505–533 | `forest.AMFClassifier`: `n_estimators=10`, `step=1.0`, `use_aggregation=True`, `dirichlet=0.5`, `split_pure=False`, `max_nodes=None`.<br>`forest.AMFRegressor`: `n_estimators=10`, `step=1.0`, `use_aggregation=True`, `max_nodes=None`. | Each tree draws a Mondrian process over node bounding boxes $[l_j, u_j]$. For input $x$, range extension $\eta(x) = \sum_j (\max(0, x_j - u_j) + \max(0, l_j - x_j))$; draw $E \sim \text{Exp}(\eta(x))$. If $\tau_{\text{parent}} + E < \tau_{\text{node}}$, insert a split above the node along feature $j$ with probability proportional to its extension and threshold uniform in the extension gap. Every node maintains Dirichlet-smoothed class probabilities $(n_c + \alpha)/(n + \alpha C)$ (clf) or running mean (reg) and log-weight $w_v \leftarrow w_v - \eta_{\text{step}} \ell_t(v)$ (log-loss for clf, $\frac{1}{2}(y - \hat{y})^2$ for reg). Exact Context-Tree Weighting (CTW) recursion computes $\ln W_v = \text{logsumexp}(w_v, \ln W_{\text{left}} + \ln W_{\text{right}})$ bottom-up and aggregates every pruning in closed form at prediction time. **Scaling sensitivity:** $\eta(x)$ sums raw coordinate distances, so feature scaling directly controls split frequency (document clearly; optionally pair with upstream standardization). |
| **618** | **Online Bagging & Boosting Wrappers**<br>Oza & Russell (2001) AISTATS; Oza (2005) SMC; Bifet et al. (2009) KDD (ADWIN Bag/Boost); Bifet et al. (2010) ECML-PKDD (Leveraging Bagging); Barros et al. (2016) IJCNN (BOLE) | `ensemble.BaggingClassifier`, `BaggingRegressor` (`n_models=10`, Poisson(1)); `ADWINBaggingClassifier` (`n_models=10`); `LeveragingBaggingClassifier` (`n_models=10`, `w=6`, `adwin_delta=0.002`, `bagging_method="bag"`); `AdaBoostClassifier`, `ADWINBoostingClassifier`, `BOLEClassifier`. | **Oza Bagging:** $M$ base learners, each updated with $k \sim \text{Poisson}(1)$ (or pass weight $k \cdot w$ for weighted rheon models rather than looping `learn_one` $k$ times where mathematically identical, or $k$ sequential steps when non-linear/SGD!). **ADWIN / Leveraging Bagging:** $k \sim \text{Poisson}(\lambda)$ ($\lambda=1$ or $\lambda=6$); per-member ADWIN monitors **out-of-sample** error; on increasing error drift, reset the member with highest estimated error. **Oza Online Boosting:** sequentially pass $\lambda_m$ starting at $\lambda_1 = 1$, draw $k \sim \text{Poisson}(\lambda_m)$, update $\lambda^{\text{sc}}_m, \lambda^{\text{sw}}_m$ and rescale $\lambda_{m+1} = \lambda_m / (2 \epsilon_m)$ on error or $\lambda_m / (2 (1 - \epsilon_m))$ on hit; vote weight $\ln((1 - \epsilon_m)/\epsilon_m)$ for $\epsilon_m < 0.5$ (and $0$ when $\epsilon_m \ge 0.5$). **ADWIN Boosting:** adds per-member ADWIN resetting the worst member and zeroing its $(\lambda^{\text{sc}}, \lambda^{\text{sw}})$. |
| **619** | **Stochastic Gradient Trees (SGT)**<br>Gouk, Pfahringer & Frank (2019) ACML:1094–1109; Mastelini & de Carvalho (2021) QO | `tree.SGTClassifier` (`BinaryCrossEntropyLoss`) & `SGTRegressor` (`SquaredErrorLoss`): `delta=1e-7`, `grace_period=200`, `init_pred=0.0`, `max_depth=None`, `lambda_value=0.1`, `gamma=1.0`, `feature_quantizer=StaticQuantizer(n_bins=64, warm_start=100)` or `DynamicQuantizer(radius=0.5, std_prop=0.25)`. | Single incremental tree directly minimizing a twice-differentiable loss via second-order Taylor approximation. Each leaf predicts $\hat{f}$, computes $(g_i, h_i)$, updates bin-level `(Var(g), Var(h), Cov(g, h))`. Every `grace_period`, compares the null split (updating $\hat{f} \leftarrow \hat{f} + \Delta_0$ with $\Delta = -\bar{g}/(\bar{h} + \lambda)$) against binary cuts $(\Delta_L, \Delta_R)$ with split penalty $2\gamma/W$. Expected loss change $\bar{\Delta L} = \Delta \bar{g} + \frac{1}{2}\bar{h}\Delta^2$ and its variance $\text{Var}(\Delta L) = \Delta^2 \text{Var}(g) + \frac{1}{4}\Delta^4 \text{Var}(h) + \Delta^3 \text{Cov}(g, h)$ are tested by a one-sided $F_{1, n-1}$ (equivalently $t^2_{n-1}$) test at level $\delta$. **MOA/CapyMOA:** CapyMOA also supports SGT with multi-class and Huber losses and boosted chains (`SGB`). |
| **620** | **AMRules**<br>Almeida, Ferreira & Gama (2013) ECML-PKDD; Duarte, Gama & Bifet (2016) *ACM TKDD* 10(3):1–22 | `rules.AMRules`: `n_min=200`, `delta=1e-7`, `tau=0.05`, `pred_type="adaptive"`, `pred_model=LinearRegression()`, `splitter=TEBSTSplitter()`, `drift_detector=ADWIN()`, `fading_factor=0.99`, `anomaly_threshold=-0.75`, `m_min=30`, `ordered_rule_set=True`, `min_samples_split=5`. | Ordered or unordered set of conjunctive rules (`x_f <= t` or `x_f > t`) plus a default rule. Each rule holds literals, feature QO splitters, a mean + linear consequent with faded-MAE adaptive selection, per-feature mean/variance for Cantelli anomaly filtering (skipping training updates on anomalous rows once weight `> m_min`), and a per-rule ADWIN (or Page-Hinkley) drift detector on `abs(y - y_hat)` that deletes the rule on drift. Every `n_min` learned weight, a rule attempts to append one literal using the Hoeffding variance-ratio test (`best - second > eps` or `eps < tau`); when the default rule expands, it spawns a new rule and resets the default rule. |
| **621** | **Intervals & Model-Tree Linear Leaves**<br>Ikonomovska, Gama & Dzeroski (2011) *DMKD* (FIMT-DD); Romano et al. (2019) / Gibbs & Candès (2021) (conformal) | `tree.HoeffdingTreeRegressor`: `leaf_prediction` in `("adaptive", "model", "mean")`, `leaf_model=LinearRegression()`, `model_selector_decay=0.95`. | **Linear leaves:** Each leaf keeps target stats `(W, mean, S)` plus an online linear learner (standardized SGD-perceptron as in FIMT-DD / `river`, or bounded online `EwRidge` / RLS for scale-free exact fits) inherited from parent on split; `adaptive` tracks exponentially faded MSE of mean vs linear model (`fmse <- rho * fmse + (y - y_hat)^2`) and serves the lower-FMSE predictor.<br>**Intervals:** Global bank-level `conformal=` already works on `hoeffding_tree_regressor`. Per-leaf local intervals can be provided either via (a) existing bank `conformal=` (zero extra tree bytes, heteroscedastic scaling when paired with per-leaf residual scale / normalized nonconformity score $\lvert y - \hat{y} \rvert / \hat{\sigma}_{\text{leaf}}$) or (b) opt-in per-leaf quantile sketches (`DdSketch` / leaf residual scale). |

**Context families scanned and deferred:**
- **`ExtremelyFastDecisionTreeClassifier` (EFDT / HATT, Manapragada et al. 2018):** Keeps active split observers at **every internal branch** (not just leaves) to re-evaluate splits every `min_samples_reevaluate` rows. This multiplies state bytes by $(L + B) / A$ and duplicates HAT's non-stationary role at higher memory cost; not part of `615–621`.
- **`SRPClassifier` / `SRPRegressor` (Streaming Random Patches, Gomes et al. 2019):** Subspace + bagging + warning/drift background models over any learner. Its mechanics are covered by the combination of ARF (`615`) and the generic bagging wrapper (`618`).

### 2.2 Verified upstream bugs in `river 0.26.1` (do not replicate)

Every bug below was confirmed directly in `.venv/.../river/` and reproduced in Python on `river 0.26.1`:

1. **`ADWINBaggingClassifier.learn_one` (`river/ensemble/bagging.py:224–243`):**
   - Evaluates `model.predict_one(x)` **after** `model.learn_one(x, y)` (in-sample error leak).
   - Feeds `int(y_pred == y)` (**accuracy**, `1` when correct) instead of error `int(y_pred != y)` into ADWIN.
   - Checks `estimation > error_estimation` (triggers when accuracy *increases*) and resets `argmax(estimation)` — **evicting the highest-accuracy base model**!
2. **`ADWINBoostingClassifier.learn_one` (`river/ensemble/boosting.py:171–206`):**
   - Hardcodes `utils.random.poisson(1, self._rng)` on line 175 instead of `poisson(lambda_poisson, self._rng)` — never actually boosts!
   - Carries the exact same `int(y_pred == y)` accuracy-as-error bug, evicting the best model on accuracy increases.
3. **`LeveragingBaggingClassifier` (`river/ensemble/bagging.py:355–408`):**
   - Evaluates `self[i].predict_one(x)` after `model.learn_one(x, y)` (in-sample leak).
   - `bagging_method="me"` crashes with `AttributeError: 'Random' object has no attribute 'rand'` (line 365); `bagging_method="half"` crashes with `TypeError: Random.randint() missing 1 required positional argument: 'b'` (line 373).
4. **`AdaBoostClassifier.predict_proba_one` (`river/ensemble/boosting.py:101–102`):**
   - Assigns positive vote weight `model_weight = 1.0` when `epsilon > 0.5` (worse than random) instead of `0.0`.
5. **`ARFRegressor` (`river/forest/adaptive_random_forest.py:953–997`):**
   - When `aggregation_method="mean"` and `disable_weighted_vote=False`, line 966 multiplies `y_pred *= weights` (normalized to sum to `1`) and line 972 then calls `y_pred.mean()`, dividing by `n_models` a second time (reproduced on constant `y = 10.0`, `n_models = 5`: predicts `2.0` instead of `10.0`!).
   - `_new_base_model()` (line 979) omits `min_samples_split=self.min_samples_split`, silently pinning every tree to `5` (reproduced with `min_samples_split=17 -> 5`).
   - `_drift_detector_input` normalizes `(err + 3*sd)/(6*sd)` assuming `mean(err) == 0` and unbounded Gaussian tails; not clipped to `[0, 1]`.
6. **`HoeffdingAdaptiveTreeClassifier` & `Regressor` (`hatc_nodes.py:159–258`, `hatr_nodes.py:130–231`):**
   - When updating `self._alternate_tree.learn_one(...)`, `AdaBranch*` passes `parent=parent, parent_branch=parent_branch` (the **main branch's** parent slot). As soon as an alternate leaf splits, `_attempt_to_split` overwrites `parent.children[parent_branch]` (or `tree._root`) immediately, bypassing `drift_window_threshold` and `switch_significance` (reproduced on a 5,000-row XOR drift stream: `n_alternate_trees = 4`, `n_switch_alternate_trees = 0`, `n_pruned_alternate_trees = 0`).
   - `AdaBranch*.traverse` calls `found_nodes.append(node._alternate_tree.traverse(...))` instead of `extend`, nesting a `list` if an alternate subtree ever splits in place.
   - `AdaBranchRegressor.learn_one` line 196 divides by `math.sqrt(alt_s2_er / alt_n + cur_s2_er / cur_n)` without a zero-variance guard (`ZeroDivisionError`).
7. **`AMFClassifier` (`river/tree/mondrian/mondrian_tree_nodes.py:319–326` and `_river_rust`):**
   - Increments `self.n_samples += 1` **before** evaluating `(count + dirichlet) / (n_samples + dirichlet * n_classes)` for the CTW log-loss weight update (reproduced on steps 2–3: `weight = log(0.5/3.0)` instead of Mourtada et al. Eq. (5)'s predictive probability `log(0.5/2.0)` whose class scores sum to `1`).
8. **`SGTClassifier` & `SGTRegressor` (`stochastic_gradient_tree.py:123–153`, `losses.py:42–48`, `sgt_nodes.py:133–155`, `sgt_quantizer.py:139`):**
   - **Double sigmoid in `SGTClassifier`:** `learn_one` calls `y_pred_raw = self.loss_func.transfer(node.prediction())` and passes `y_pred_raw` to `BinaryCrossEntropyLoss.compute_derivatives`, which calls `self.transfer(y_pred)` a **second time** (reproduced at `pred = 0.0, y = 1.0`: `grad = -0.3775`, `hess = 0.2350` instead of `-0.5`, `0.25`).
   - **`left_dlms +=` accumulation bug (`sgt_nodes.py:137`):** accumulates `left_dlms` across every threshold in the loop instead of recomputing per cut, mixing prior partitions' loss variance into later cuts.
   - **Asymmetric gamma penalty comparison (`sgt_nodes.py:148–149`):** compares unpenalized `loss_mean` against `candidate.merit.loss_mean` which already includes `+ 2 * gamma / W`.
   - **Quadratic grace-period slowdown after null-split leaf updates (`stochastic_gradient_tree.py:131`, `sgt_nodes.py:195`):** sets `last_split_attempt_at = total_weight` before `reset()` zeros `total_weight`, so successive updates wait `gp, 2*gp, 3*gp, ...` rows (reproduced with `grace_period=20, max_depth=0`: updates occur at rows `20, 60`, not `20, 40, 60, ...`).
   - **`StaticQuantizer` crashes with `ZeroDivisionError`** if a feature is constant over `warm_start` rows (line 139).
9. **`AMRules` (`river/rules/amrules.py:50, 135, 401`):**
   - `AdaptiveRegressor` loops `range(int(w))`, dropping fractional weights `w < 1.0`.
   - Keys `self._rules` by `hash(updated_rule)` (collision overwrites another rule).
   - No `max_rules` / memory bound; `score_one` uses `2*var/(var + d^2)` which exceeds `1.0` for `|d| < sd` and skips those features.
10. **`BaseSRPEnsemble._VALID_TRAINING_METHODS` (`streaming_random_patches.py:28–32`):** duplicates `_TRAIN_RESAMPLING` and omits `_TRAIN_RANDOM_SUBSPACES`.

**Oracle testing consequence:** Rheon MUST implement the **correct papers**, never these bugs. Against `river 0.26.1`, exact parity tests apply only to unbugged configurations (e.g., `ARFClassifier`, `ARFRegressor(aggregation_method="median", min_samples_split=5)`, `BaggingClassifier`/`BaggingRegressor`, `AMFRegressor`, `AMFClassifier` accuracy bands, `HoeffdingTreeRegressor` linear leaves); for bugged `river` classes (`ADWINBagging`, `ADWINBoosting`, `LeveragingBagging(me/half)`, `SGTClassifier`, `HAT` alternate switching), pair `river` accuracy comparisons with independent longhand reference implementations of the paper equations.

---

## 3. Architectural Question 1: `half_life`/decay vs drift-replacement (jointly with Task `606`)

### 3.1 Two orthogonal mechanisms

1. **Smooth exponential forgetting (`half_life` / `lam`, row or clock units):**
   Gradually down-weights older observations inside each leaf's sufficient statistics and observers so a fixed tree tracks smooth/gradual drift without tearing down its structure.
2. **Abrupt structural drift-replacement (ADWIN per tree / branch / rule / member):**
   Monitors out-of-sample error sequences with a bounded `Adwin` detector and replaces whole trees (ARF, ADWIN-bagging/boosting), subtrees (HAT), or rules (AMRules) when the error distribution shifts abruptly.

**Rule:** Keep both mechanisms **orthogonal**.
- Default `half_life = "inf"` (no decay) on all trees and ensembles, preserving stationary asymptotic consistency and matching `river` defaults.
- When a user sets a finite `half_life` (or `lam`), the tree applies exponential forgetting inside leaves/observers (Section 3.2).
- ADWIN drift-replacement remains row-observation-based (`SPAN-INVENTORY.md`: ADWIN tests the sequence of observed prediction errors, not clock elapsed time) and composes cleanly with optional `half_life`: `half_life` tracks gradual drift in leaf parameters while ADWIN triggers structural replacement on sudden regime breaks.

### 3.2 Exact mathematics of weights and decay in Hoeffding trees (Task `606`)

Let row $t$ arrive with positive weight $w_t > 0$ after clock step $\Delta t \ge 0$, giving decay factor $f_t = 2^{-\Delta t / h} \in (0, 1]$ ($f_t = 1$ when $h = \infty$).

For any leaf or observer holding accumulated weight $W$ and squared-weight sum $W_2$:
$$
W \leftarrow f_t W + w_t, \qquad W_2 \leftarrow f_t^2 W_2 + w_t^2, \qquad n_{\text{kish}} = \frac{W^2}{W_2}.
$$

**Why Kish effective sample size $n_{\text{kish}} = W^2 / W_2$ is the unique sound quantity under decay (and importance weights):**
1. **Exact undecayed unweighted identity:** When $h = \infty$ and every $w_t = 1$, $W = W_2 = N$, so $n_{\text{kish}} = N$ **to the bit** — zero output move on unweighted `v2.1.0` and `river` streams.
2. **Strict scale invariance:** Scaling all weights by $c > 0$ sends $W \mapsto c W$, $W_2 \mapsto c^2 W_2$, leaving $n_{\text{kish}} = W^2 / W_2$ **invariant**. A Hoeffding bound evaluated at raw $W$ shrinks by $1/\sqrt{c}$ under unit rescaling, whereas $\varepsilon = \sqrt{R^2 \ln(1/\delta) / (2 n_{\text{kish}})}$ depends only on the true effective sample size (equivalent to Hoeffding's inequality for weighted bounded sums $\sum a_i X_i$, whose sub-Gaussian variance proxy is $\frac{R^2}{4}\sum a_i^2 / (\sum a_i)^2 = \frac{R^2}{4 n_{\text{kish}}}$!).
3. **Finite asymptotic ceiling under decay:** For constant $w_t = 1$ and constant decay $f < 1$, $W \to \frac{1}{1-f}$ and $W_2 \to \frac{1}{1-f^2}$, so
   $$
   n_{\text{kish}} \to \frac{1 + f}{1 - f} \approx \frac{2 h}{\ln 2} \approx 2.885\, h.
   $$
   Consequently, a decayed leaf with half-life $h$ can never claim infinite statistical confidence: $\varepsilon$ stops shrinking once $n_{\text{kish}}$ saturates near $2.885\, h$, automatically preventing spurious splits when the forgetting window is too short to distinguish features! (And notice: under the Hoeffding bound for weighted independent bounded variables $Z_i \in [0, R]$ with weights $a_i = f^{t-i} w_i$, $P(|\bar{Z}_w - \mathbb{E}\bar{Z}_w| \ge \varepsilon) \le 2 \exp(-2 \varepsilon^2 (\sum a_i)^2 / (R^2 \sum a_i^2)) = 2 \exp(-2 n_{\text{kish}} \varepsilon^2 / R^2)$, so $n_{\text{kish}}$ is not a heuristic — it is the **exact** Hoeffding exponent!)
4. **Unbiased weighted variance denominator:** For weighted/decayed `GaussianObs` and `TargetVar`, the reliability-weights unbiased variance estimator is
   $$
   s^2 = \frac{S}{W - W_2 / W} = \frac{S}{W (1 - 1 / n_{\text{kish}})}, \qquad \text{valid for } W^2 > W_2 \iff n_{\text{kish}} > 1.
   $$
   When $w_t \equiv 1$ and $f = 1$, $W_2 / W = 1$, reducing **identically** to $S / (W - 1)$. (Compare: raw $S / (W - 1)$ breaks completely under decay whenever $W \le 1$ or under scaled weights $w_t = 0.01$!)
5. **Two-sample `t` test in `HoeffdingTreeRegressor` (`means_differ`):** Under weights/decay, replace $W_L, W_R$ by Kish counts $n_L = W_L^2 / W_{2,L}$, $n_R = W_R^2 / W_{2,R}$, with $df = n_L + n_R - 2$ and pooled variance $(S_L / W_L \cdot n_L + S_R / W_R \cdot n_R) / (n_L + n_R - 2)$ — again reducing identically to the unweighted $t$ test when $w_t \equiv 1, f = 1$.

### 3.3 Empirical oracle measurements (`river 0.26.1` vs `v2.1.0` vs Kish/decayed) — Task `606`

Measured directly against installed `river 0.26.1` (`HoeffdingTreeClassifier` with `GaussianSplitter`, `HoeffdingTreeRegressor`) and `rheon` `v2.1.0` (`143eb1f23`):

1. **Frequency-weight behavior in `river 0.26.1` and `v2.1.0`:**
   - Under `merit_preprune = False`, `rheon` matches `river 0.26.1` across fractional (`w = 0.05`), unit (`w = 1.0`), heavy (`w = 50.0`), and skewed (`90%` at `0.1`, `10%` at `9.1`, `E[w] = 1.0`, $n_{\text{kish}} = N / 8.29$) streams.
   - At `w = 0.05`, `GaussianSplitter` / `GaussianObs` cannot emit positive variance until $\sum w > 1.0$ (row 33 in `river`); at `w = 1e-3` over 400 rows, classifier variance stays zero and regressor never reaches `grace_period = 20` or `min_child_weight = 5` (tail MAE `0.9847` vs `0.1239` at `w = 1.0`).
   - At `w = 1e4` over 400 signal rows, regressor tail MAE degrades `2.8x` (`0.1239 -> 0.3519`) because raw `w` splits on every row with `eps -> 0` and inflated `t^2`.
   - Across `w in {1e-10, 1e-3, 0.05, 1.0, 1e4, 1e10, 1e100}`, `v2.1.0` produces `0` NaNs on both classifier and regressor.
2. **Pure-noise false splits over 20 seeds (`n = 1500, k = 4, grace_period = 50, delta = 1e-4, merit_preprune = True`):**

| Regime | Classifier (`river` / `v2.1.0` freq) | Classifier (Kish $n_{\text{kish}}$) | Regressor (`v2.1.0` freq) | Regressor (Kish $n_{\text{kish}}$ + Kish $t$) |
|---|---:|---:|---:|---:|
| Undecayed, `w = 1` | `0/20` | `0/20` | `0/20` | `0/20` |
| Undecayed, `w = 100` | `20/20` (`247` leaves in `river`) | **`0/20`** | splits (`max_diff = 2.90`) | **`0/20`** |
| Undecayed, skewed `E[w] = 1` (`0.1` / `9.1`) | `3/20` | **`0/20`** | splits (`max_diff = 2.24`) | **`0/20`** |
| Decayed `hl = 100`, `w = 1` | `0/20` (raw decayed $W$) | **`0/20`** | — | **`0/20`** |
| Decayed `hl = 100`, `w = 100` | `20/20` (raw decayed $W$) | **`0/20`** | — | **`0/20`** |

3. **Abrupt concept-drift recovery (regime flip at row 1,500; evaluated on rows 1,700–3,000, 10 seeds):**
   - **Classifier** (accuracy): `hl = inf` (`v2.1.0`/`river`) **`0.0561`** -> `hl = 500` `0.8055` -> `hl = 150` **`0.9956`** -> `hl = 50` **`0.9930`**.
   - **Regressor** (MAE, noise $\sigma = 0.25$, Bayes MAE `0.20`): `hl = inf` **`1.9597`** -> `hl = 500` `1.0433` -> `hl = 150` `0.3780` -> `hl = 50` **`0.2575`**.
4. **Weight-scale invariance across 5 orders of magnitude (`0.001*w`, `1.0*w`, `100*w`, `hl = 150` on uneven exponential clock `dt ~ Exp(1.5)`):**
   - Classifier (`n = 800`): **`0/800` prediction differences**, identical leaf count `(3, 3)`.
   - Regressor (`n = 800`): **`max abs(pred) diff = 4.44e-16`** (2 ulps), identical leaf count `(4, 4)`.

### 3.4 Exact `v72 -> v73` design & lazy decay layout (Task `606`)

1. **Lazy $O(1)$ per-feature-per-row decay:**
   - **Classifier (`HoeffdingTreeClassifier`):** Add `decay: Decay` and `clock: f64` to the tree; add `last_clock: f64`, `since_attempt: f64`, and `counts2: Vec<f64>` (`+16 + 8*C` B) to `ClfLeaf`; add `w2: f64` to `GaussianObs` (`40 -> 48` B). On visiting leaf `L` at `clock`, decay `L`'s counts (`* f`), `counts2` (`* f^2`), `mc_correct`/`nb_correct` (`* f`), and its active `k * C` observers once from `L.last_clock` to `clock`. When `half_life < inf`, clip candidate split range `[lo, hi]` to `[max(lo, pooled_mean - 3*sd), min(hi, pooled_mean + 3*sd)]` (computed via Chan merge over the `C` class observers with zero extra state) so an ancient decayed outlier cannot pin candidate thresholds forever.
   - **Regressor (`HoeffdingTreeRegressor`):** Add `decay: Decay` and `clock: f64` per tree; add `w2: f64` to `TargetVar` (`24 -> 32` B); add `last_clock: f64` to `QoSlot` (`40 -> 56` B); add `last_clock: f64` and `since_attempt: f64` to `RegLeaf` (`35 -> 51` B). On `QoObserver::update`, decay **only the single touched slot** (`O(1)` per feature per row); flush all `<= max_slots` slots only at `grace_period` split evaluation (`best_split`), dropping underflowed slots (`w < f64::MIN_POSITIVE`) and computing exact Chan parallel merge (`w2 = a.w2 + b.w2`). When full at `max_slots` under finite `half_life`, evict a decayed-dead slot (`w < 1e-12 * leaf.stats.w`) before falling back to nearest-slot merge.
   - **Cadence and thresholds under Kish/decay:** `grace_period` counts positive-weight rows since last split attempt (`since_attempt += 1.0`, avoiding steady-state stall when $W_{\infty} < \text{grace\_period}$); `min_child_weight` and `nb_threshold` test $n_{\text{kish}}$ instead of raw $W$; internal Poisson bagging in ARF/HAT/618 uses an internal `(weight, multiplicity)` update (`W += k*w`, `W2 += k*w^2`) so user weights remain scale-invariant while Poisson multiplicity `k` acts as true frequency.
   - **Exact `v72 -> v73` loader (`load_v72_task_606`):** Restores `decay = Decay::Halflife(f64::INFINITY)`, `clock = 0.0`, `last_clock = 0.0`, `since_attempt = leaf.total() - leaf.last_split_attempt`, and `w2 = w` (or sets a legacy frequency flag if Option A keeps `v72` states on frequency weights).
2. **Two user decisions required before landing `v73` code (the 2026-12-06 delegation's rules, deleted; see §8):**
   - **Undecayed weighted trees (`half_life = inf`):** **Option A (Recommended):** Switch `merit_preprune = True` (default) to Kish importance weights ($n_{\text{kish}} = W^2 / W_2$, removing both kinds from `test_weight_scale.py::EXCEPTIONS`, keeping unweighted streams bit-identical to `v2.1.0`/`river`, and keeping `merit_preprune = False` on `river`'s frequency-weight rule for parity; moves weighted `v2.1.0` streams + 5 `v72` fixtures, needing a Rule 5 choice on loaded `v72` states). **Option B (Conservative):** Keep frequency weights when `half_life = inf` (zero `v2.1.0`/`v72` moves) and activate Kish only when `half_life < inf` (or via an explicit `weight_kind` option).
   - **`SCHEMA_VERSION` `72 -> 73` freeze:** Adding persisted `decay`/`w2`/`last_clock` fields requires the coordinator's single `72 -> 73` bump on `macos-aarch64` (Section 6).

### 3.5 Sparse, unbalanced data and the adaptive leaf (Task `608`)

We benchmarked `river 0.26.1` (`HoeffdingTreeClassifier(leaf_prediction="nba")`, taken first as the oracle) against `rheon v2.1.0` across 40+ synthetic sparse/unbalanced streams (`80%–99.8%` zeros; `1%–15%` minority classes; binary indicators, Zipf one-hot, continuous bursts, Poisson counts, dense+sparse mixtures, 3-class and 5-class) plus 4 bundled `river` datasets (`Phishing`, `Shuttle`, `ImageSegments`, `Bananas`).

1. **Where `v2.1.0` already beats `river 0.26.1`:** Review 584's shared-term NB check (`M20-10`, preventing a 1-row rare class from winning on its prior alone) and non-permanent deactivation (`M20-3`) prevent `river`'s worst sparse/unbalanced collapses (e.g., on `1%` minority `S8`, `river` kills the root at `bal = 0.500` vs `v2.1.0` `0.797`; on 5-class mixed `[80/10/5/3/2]`, `river` gets `bal = 0.386, ll = 0.748` vs `v2.1.0` `0.582 / 0.361`; on `Shuttle`, `v2.1.0` gets `acc = 0.9939, ll = 0.0617` vs `river` `0.9905 / 0.0775`).
2. **Concrete `rheon`-only defect fixed immediately under `SCHEMA_VERSION = 72`:**
   - Under `merit_preprune = True`, `nb_log_score` sums `GaussianObs::log_pdf(xf)` over every feature where all seen classes have `var > 0`. When a sparse or near-constant feature has tiny positive variance (e.g., `1e-290` from rare `1e-145` values) and a row carries a spike (`1e10`, well inside `BOUND_X = 1e150`), `d^2 / (-2 v)` overflows to `-inf` for every class, wiping out all other informative features and causing `score_into` to emit `NaN` (`withheld_reason = "not_identified"`), whereas `river` skips `-inf` and returns finite probabilities (`0.9998 / 0.0002`).
   - **Schema-72 fix (zero extra state, zero hot-path overhead, zero moves on normal streams):** Keep the hot path unchanged; on the `#[cold]` `!mx.is_finite()` path, omit any feature whose `log_pdf(xf)` overflows to `-inf` for **every** seen class (preserving M20-10's shared-term invariant and matching `river` to `< 1e-11` on remaining features), and if cross-feature `-inf` still leaves no finite score, fall back to the leaf's majority-class shares (`nb_class` returning `None` so `nb_correct` is not falsely credited).
3. **Core statistical pathology shared by both `river 0.26.1` and `rheon v2.1.0`:**
   - **Heteroscedastic Gaussian $O(1 / p_0)$ variance-ratio explosion:** For a sparse feature with firing rate $p_c \ll 1$, $\mu_c \approx p_c$ and $\sigma_c^2 \approx p_c (1 - p_c) \approx p_c$. On any nonzero $x_f = 1$, Gaussian `log_pdf` gives log-likelihood ratio $\Delta\ell(1) = \tfrac{1}{2}(1/p_0 - 1/p_1) + \tfrac{1}{2}\ln(p_0 / p_1) = O(1 / p_0)$ instead of $\ln(p_1 / p_0)$. Under class imbalance ($N_0 \gg N_1$), even on a **100% pure-noise** sparse feature ($p_0 = p_1 = p$), the minority class conditioned on having seen $\ge 1$ nonzero (`var > 0`) has $\hat{\sigma}_1^2 \ge 1 / N_1 \gg p \approx \hat{\sigma}_0^2$, creating `+40` to `+150` nat false log-odds swings (`p_true = 8.3e-53` on a `y = 0` row!). Even on a true-signal Zipf one-hot feature (`p_0 = 0.0067, p_1 = 0.25`, true `P(y=0) = 0.40`), Gaussian NB emits `3.9e-29` (`+72.8` nats vs true `+3.62` nats).
   - **Double harm to `adaptive` (`nb_correct >= mc_correct`):** Either sparse-noise false positives push NB raw accuracy below majority's `90–98%`, collapsing `adaptive` to pure `majority` (`bal = 0.50`), OR when NB ties/beats majority on 0/1 accuracy, `adaptive` activates NB and incurs `2x–4x` worse log-loss than constant `majority`.
   - **M20-10 blind spot on sparse multiclass:** Requiring every seen class to have `var > 0` drops dense informative features whenever one rare class (e.g., `1%` class `c2` in `[90/9/1]`) is identically `0.0` on those features.
4. **Empirical oracle comparison (`10`-seed single-leaf means + full-tree real datasets) of Zero-Inflated Hurdle NB (`h64`, exact Welford `(nz_n, nz_mean, nz_s)` on `x != 0`, Empirical-Bayes Beta prior centered at leaf pooled rate `m = 2` + Empirical-Bayes nonzero variance shrinkage `nu_0 = 5` toward leaf pooled nonzero variance) vs compact algebraic recovery (`h48`, `nz_n` only) vs `v2.1.0` and `river 0.26.1`:**

| Benchmark (`acc / bal / ll`) | `mc` | `river 0.26.1` (`nba`) | `v2.1.0` (`nba`) | `h48` (`nz_n` only) | **`h64` Hurdle (`acc_ge`)** | **`h64` Hurdle (`brier`)** |
|---|---|---|---|---|---|---|
| `sparse_bin` (92/8, 10 seeds) | `0.919 / 0.500 / 0.282` | `0.896 / 0.534 / 0.352` (full) | `0.919 / 0.500 / 0.282` | `0.919 / 0.500 / 0.282` | **`0.954 / 0.735 / 0.151`** | **`0.954 / 0.735 / 0.151`** |
| `dense_plus_sparse` (92/8, 10 seeds) | `0.919 / 0.500 / 0.282` | `0.918 / 0.622 / 0.296` (full) | `0.941 / 0.743 / 0.739` | `0.978 / 0.922 / 0.090` | **`0.982 / 0.924 / 0.052`** | **`0.982 / 0.924 / 0.052`** |
| `sparse_burst` (95/5, 10 seeds) | `0.950 / 0.500 / 0.198` | `0.957 / 0.621 / 0.199` (full) | `0.950 / 0.525 / 0.243` | `0.950 / 0.500 / 0.198` | **`0.982 / 0.862 / 0.073`** | **`0.982 / 0.862 / 0.073`** |
| `zipf_onehot` (96/4, 10 seeds) | `0.957 / 0.500 / 0.178` | `0.966 / 0.535 / 0.153` (full) | `0.963 / 0.687 / 0.592` | `0.957 / 0.500 / 0.178` | **`0.965 / 0.717 / 0.133`** | **`0.965 / 0.723 / 0.132`** |
| `3class_zero_rare` (`[90/9/1]`, 10 seeds) | `0.904 / 0.333 / 0.349` | `0.926 / 0.462 / 0.309` (full) | `0.908 / 0.505 / 0.316` | `0.975 / 0.931 / 0.068` | **`0.975 / 0.931 / 0.068`** | **`0.975 / 0.931 / 0.068`** |
| `shifted_1e9` (`0` + `1e9`, 10 seeds) | `0.950 / 0.500 / 0.198` | — | `0.950 / 0.500 / 0.198` | `0.946 / 0.628 / 0.702` | **`0.980 / 0.828 / 0.094`** | **`0.980 / 0.828 / 0.094`** |
| Full tree `REAL: Phishing` | `0.686 / 0.652 / 0.593` | `0.893 / 0.891 / 0.397` | `0.893 / 0.891 / 0.373` | — | `0.890 / 0.889 / 0.325` | **`0.906 / 0.906 / 0.268`** |
| Full tree `REAL: Shuttle(5k)` | `0.920 / 0.500 / 0.278` | `0.992 / 0.966 / 0.113` | `0.992 / 0.971 / 0.090` | — | **`0.994 / 0.972 / 0.099`** | **`0.994 / 0.972 / 0.095`** |
| Full tree `REAL: ImageSegments` | `0.127 / 0.126 / 2.037` | `0.799 / 0.795 / 1.749` | `0.804 / 0.799 / 1.640` | — | **`0.818 / 0.814 / 1.146`** | **`0.818 / 0.814 / 1.146`** |
| Full tree `REAL: Bananas` (dense) | `0.553 / 0.502 / 0.691` | `0.677 / 0.662 / 0.645` | `0.665 / 0.642 / 0.655` | — | **`0.665 / 0.642 / 0.655`** | `0.663 / 0.637 / 0.647` |

   - **Why `h48` fails:** Recovering $S_+ = S - n_0 \mu \mu_+$ algebraically suffers catastrophic cancellation on binary `{0, 1}` and large-offset (`1e9`) sparse features, leaving tiny positive rounding noise that fires a degenerate Gaussian. Exact Welford `(nz_n, nz_mean, nz_s)` (`h64`, `+24` B/observer) has zero cancellation at any scale and reduces **bit-for-bit identically to `v2.1.0`** on every dense non-zero stream (`Bananas`, dense heteroscedastic `N(0, 1)` vs `N(0, 4)`, balanced Gaussian, and all `v72` fixtures).
   - **Adaptive switch rule (`acc_ge` vs `brier` vs `ll`):** Switching on raw log-loss (`nb_ll < mc_ll`) is unsafe (collapses `ImageSegments` from `80.4%` to `11.7%` accuracy and drops `Bananas` `66.5% -> 61.5%`). Bounded Brier score (`nb_brier < mc_brier`) never collapses on `ImageSegments` (`81.8%`) and beats `acc_ge` on `Phishing` (`90.6% / ll 0.268` vs `89.0% / ll 0.325`), `Shuttle`, and `zipf_onehot`, while `acc_ge` + `h64` preserves exact `v2.1.0` switching semantics on dense streams.
   - **Exact `v72 -> v73` layout & decisions needed (the 2026-12-06 delegation's rules, deleted; see §8):** Adding `(nz_n, nz_mean, nz_s)` to `GaussianObs` (`40 -> 64` B, or `72` B with Task `606`'s `w2`, shrinking max active leaves at `256 KiB` by `37.5%`) and choosing between automatic zero-inflated hurdle under `merit_preprune = True` vs opt-in flag, and between `acc_ge` vs `brier` adaptive switching, require user approval (state-cap / default change) and the coordinator's single `SCHEMA_VERSION 72 -> 73` `macos-aarch64` fixture freeze (`load_v72_task_608` initializing `nz_n = obs.n, nz_mean = obs.mean, nz_s = obs.s`, preserving dense `v72` states bit-for-bit).

---

## 4. Architectural Question 2: Ensemble size inside `max_state_bytes` (and `stream.rs` headroom)

### 4.1 Exact per-family byte accounting

Every tree and ensemble model keeps **strictly bounded per-group packed state** (`state_bytes() <= reserved_bytes() <= max_state_bytes`, default `262_144` B = 256 KiB, ceiling `67_108_864` B = 64 MiB), **gracefully stops growing / deactivates observers at cap without refusing rows (`HeldCap`)**, and **refuses at build time** if `min_state_bytes > max_state_bytes`.

First, bound `Adwin` cleanly: an `Adwin` with `max_buckets = M` (default `5`) and `max_width = W_max` (default `2048` in trees/ensembles, giving $\le 11$ levels, vs `u64::MAX` unbounded) holds at most `L_max = floor(log2(W_max)) + 1` levels $\times (M + 1)$ buckets $\times 32$ B (`total, variance, min, max` = 4 `f64`s) plus 64 B header:
$$
\text{adwin\_bytes}(M, W_{\max}) = 64 + 32 (M + 1)\bigl(\lfloor \log_2 W_{\max} \rfloor + 1\bigr).
$$
At $M = 5, W_{\max} = 2048$ (12 levels): `64 + 32 * 6 * 12 = 2,368` B worst case (and for `Fixed(1.0)` binary error where `min`/`max` are unused, `64 + 16 * 6 * 12 = 1,216` B).

| Model family | Exact packed bytes formula (`k` features, `C` classes, `T` targets, `M` ensemble members) | Minimum viable state (`min_state_bytes`) | At-cap graceful degradation |
|---|---|---|---|
| **621 Linear leaves (`hoeffding_tree_regressor`)** | Per leaf adds `leaf_model_bytes`: SGD-perceptron = `8 * (k + 1) + 24 * k` (weights + online feature mean/var for standardization) + `16` (`fmse_mean`, `fmse_model`) = `32*k + 24` B; online `EwRidge` = `4*(k+1)*(k+2) + 8*(k+1) + 16` B (packed upper triangle). | `T * (reg_struct(1,0) + leaf_model_bytes + reg_obs_reserve(k, max_slots))` | Same promise-ranked observer deactivation (`obs_reserve`); leaves keep their linear weights (no new splits once `struct_bytes` hits cap). |
| **615 ARF Classifier** | `M` active trees + up to `M` background trees (`B_bg <= M`) + `2 * M` bounded ADWINs (`adwin_bytes`). Active leaf observers only store the `m = max_features` sampled features (**`40 * m * C` B instead of `40 * k * C`!** — a $\sqrt{k}$ memory win!). | `M * (clf_struct(C, 1, 0) + 40*m*C + 2*adwin_bytes)` (with optional `bg_reserve` when warning detector enabled, or dynamic share `per_tree_cap / 2` while background tree is alive). | Divide `tree_budget = (cap - 2*M*adwin_bytes) / M`. When a tree has no background tree, active tree gets `tree_budget`; while a background tree exists, split `tree_budget` 50/50 (running `enforce_cap` on the active tree before spawning the background tree so worst-case bytes never exceed `cap`). |
| **615 ARF Regressor** | `T` targets $\times$ (`M` active + background trees + `2 * M` ADWINs), each leaf storing `m = max_features` QO observers (`m * (2 + 40 * max_slots)` B) + linear leaf if `adaptive`/`model`. | `T * M * (reg_struct(1,0) + leaf_model + m*(2 + 40*max_slots) + 2*adwin_bytes)` | Same `tree_budget = (cap / T - 2*M*adwin_bytes) / M`, 50/50 split while background tree is active. |
| **616 HAT Classifier / Regressor** | Main tree + live alternate subtrees (in the same arena or dedicated alternate arena) + one bounded `Adwin` per internal branch (`adwin_bytes`). | Same as single tree + 1 branch `adwin_bytes` + 1 alternate root leaf reserve. | Cap both total nodes (`main + alternates`) and per-branch ADWINs: stop splitting main/alternate leaves once `struct + adwins + 1 obs_reserve > cap`, and refuse spawning new alternate subtrees (or drop the lowest-gain alternate) when `cap` cannot hold an extra active root + ADWIN. |
| **617 AMF Classifier / Regressor** | Fixed per-node size: `node_bytes = 32` (parent/children/depth/time/split/weight/log_weight_tree) `+ 16*k` (`min[k]`, `max[k]`) `+ 8*C` (clf counts) or `+ 16` (reg `n, mean`). | `M * node_bytes` (1 root per tree; `T * M * node_bytes` for multi-target reg). | **Exact closed-form `max_nodes` derived automatically from `max_state_bytes`:** `effective_max_nodes = min(user_max_nodes, (cap / (M * T)) / node_bytes)`. Zero runtime eviction needed; once a tree reaches `effective_max_nodes`, splits stop cleanly while bounding boxes, counts/means, and CTW log-weights keep updating. |
| **619 SGT Classifier / Regressor** | Per leaf: `32` B header + `k * (2 + 64 * max_bins)` B (`GradHessStats` per bin: `n, g_mean, g_s, h_mean, h_s, gh_c, x_thr` = 56–64 B). | `T * (40 + 32 + k * (2 + 64 * max_bins))` | Same promise-ranked observer deactivation as `HoeffdingTreeRegressor` (promise = `total_weight * abs(loss_mean)` or `g_s`). |
| **620 AMRules** | Per rule: `32` B header + `16 * n_literals` + `leaf_model_bytes` + `24 * k` (per-feature anomaly `Mean`/`Var`) + `adwin_bytes` + `k * (2 + 40 * max_slots)` (active splitter). | `T * (default_rule_bytes)` | Hard-derive `max_rules` / active splitter count from `cap`: once `cap` is tight, drop expansion splitters on established rules (keeping their consequent + drift detector) and stop adding rules beyond budget; when drift deletes a rule, budget is immediately reclaimed. |
| **618 Bagging / Boosting Wrappers** | `M` cloned inner `OnlineModel`s + `M` bounded ADWINs (for ADWIN/Leveraging modes) + `16 * M` (`correct_weight, wrong_weight` for boosting). | `M * (inner_min_bytes + adwin_bytes)` | Set each inner model's `max_state_bytes = (cap - overhead) / M` at build time and propagate `set_state_cap` cleanly; inner models enforce their own caps! |

### 4.2 Sizing check against default `256 KiB` (`262,144` B)

Concrete minimum footprints (`min_state_bytes`) for `M = 10` models, `max_features = round(sqrt(k))`, `W_max = 2048` (`adwin = 1,216` B binary / `2,368` B continuous), `max_slots = 32` (QO = `1,282` B/feature):

| Workload (`M = 10`) | ARF Clf (`min_state_bytes`) | ARF Reg (`mean` leaves, `max_slots=32`) | AMF Clf (`nodes / tree` at 256 KiB) | Fits `256 KiB` default? |
|---|---|---|---|---|
| `k = 5, C = 2, T = 1` (`m = 2`) | `~26.9 KiB` (20 ADWINs + 10 roots) | `~73.5 KiB` | `~204` nodes/tree (`128` B/node) | **YES** (generous room) |
| `k = 10, C = 2, T = 1` (`m = 3`) | `~27.7 KiB` | `~86.3 KiB` | `~126` nodes/tree (`208` B/node) | **YES** |
| `k = 20, C = 5, T = 1` (`m = 4`) | `~33.1 KiB` | `~99.1 KiB` | `~66` nodes/tree (`392` B/node) | **YES** (emit `ReadinessWarning` on reg/AMF when headroom < 2 leaves/tree or < 32 nodes/tree) |
| `k = 50, C = 5, T = 1` (`m = 7`) | `~39.0 KiB` | `~137.5 KiB` | `~30` nodes/tree (`872` B/node) | **YES** (`ReadinessWarning` suggesting `max_state_bytes >= 1_048_576`) |
| `k = 50, C = 5, T = 5` (`m = 7`) | N/A (`T = 1`) | `~687.5 KiB` | `~6` nodes/tree | **Refused at build time** on reg (`687.5 KiB > 256 KiB`), message names exact minimum bytes |

Key takeaway: Because ARF only observes `max_features = sqrt(k)` features per leaf (and bounded ADWINs use `~1.2–2.4 KiB` each), **default `max_state_bytes = 262_144` (256 KiB) works comfortably for all realistic 10-tree ensembles without raising the global cap**, while emitting a `ReadinessWarning` when headroom is tight and refusing cleanly at spec build time when `min_state_bytes > max_state_bytes`.

### 4.3 `MAX_SOURCE_BYTES` extraction plan (prerequisite before adding new kinds)

`tests/test_repo_hygiene.py` enforces `MAX_SOURCE_BYTES = 260_000` (and `docs/EXTENDING.md` warns at `250_000` B). Current file sizes on `delegate/2026-12-06`:
- `crates/rheon-polars/src/stream.rs`: **`254,356` B** (`5.6 KB` left)
- `crates/rheon-polars/src/bank.rs`: **`253,614` B** (`6.4 KB` left)
- `crates/rheon-polars/src/spec.rs`: **`249,768` B** (`10.2 KB` left)
- `python/rheon/_spec.py`: **`245,648` B** (`14.4 KB` left)

**Mandatory refactor before wiring any new `ModelKind` in Wave 3B:**
1. Extract `AnyModel` enum + `dispatch!` + `restore` + `build_one` from `crates/rheon-polars/src/stream.rs` into `crates/rheon-polars/src/stream/any_model.rs` (frees ~35–50 KB in `stream.rs`).
2. Keep all new tree/ensemble `ModelKind` config structs and validation helpers in `crates/rheon-polars/src/spec/tree.rs` and `crates/rheon-polars/src/spec/ensemble.rs`, and their `*_cfg` builders in `crates/rheon-polars/src/stream/model_cfgs.rs` (or `stream/tree_cfgs.rs`).
3. Keep all new output/coef field layouts in `crates/rheon-polars/src/bank/fields.rs` (`bank.rs` untouched).
4. Place all new Python spec builders in `python/rheon/_spec_tree.py` (already exists or new dedicated family module) and `python/rheon/_spec_ensemble.py`, keeping `_spec.py` purely as re-exports.

---

## 5. Architectural Question 3: How random draws are tested

Every randomized tree/ensemble (`ARF`, `HAT`, `AMF`, `618` bagging/boosting) follows the exact Philox discipline established by `bandit` (`tests/test_bandit.py::TestPoliciesAndPhilox`) and `random_cut_forest`:

### 5.1 Deterministic Philox stream architecture

- **PRNG:** `rheon_core::philox::philox4x64` with `key = [seed, group_hash]`, `counter = [j, lane, n, slot]`, where `seed: Option<u64>` defaults to `None` (resolved to `0` or bank-assigned default matching `bandit`/`half_space_trees`/`random_cut_forest` per PLAN 589).
- **Frozen lane assignments (extending `crates/rheon-core/src/philox.rs`):**
  - `LANE_ARF_POISSON = 4` (per-row, per-tree Poisson($\lambda$) draws: `j = (tree_idx << 32) | block`, `n = rows_learned`)
  - `LANE_ARF_SUBSPACE = 5` (per-leaf feature subspace selection without replacement: `j = (tree_idx << 32) | leaf_creation_id`, `n = subspace_draw_seq`)
  - `LANE_HAT_BOOTSTRAP = 6` (per-row leaf Poisson(1) bootstrap draws)
  - `LANE_AMF_CUT = 7` (per-tree, per-node Mondrian exponential split times, coordinate selection, uniform cut thresholds: `j = (tree_idx << 32) | step_block`, `n = rows_learned`)
  - `LANE_ENSEMBLE_DRAW = 8` (618 bagging/boosting Poisson & resampling draws)
- **Cross-platform distributions in `philox.rs` (pure integer + `libm`):**
  - `poisson(rate, stream) -> u64`: exact Knuth algorithm (`exp(-rate)` product of `u01_open` draws) for `rate <= 30.0` (covers `lambda = 1` and `lambda = 6` in exact arithmetic via `libm::exp`), and Hormann's PTRS transformed-rejection algorithm (via `libm::log`, `libm::lgamma`) for `rate > 30.0`, capped cleanly to avoid runaway loops on extreme boosting `lambda`.
  - `exponential(rate, stream) -> f64`: `-libm::log(u01_open(w)) / rate`.
  - `sample_without_replacement(k, m, stream)`: partial Fisher-Yates using `philox::below`.
- **Invariants held by contract tests:**
  1. `predict` matches `step` to the bit on every row (random draws happen only on learning, never inside `predict`, or for prediction-time draws advance no state).
  2. Zero-weight rows (hard rule 9) do not advance `n` or touch any Philox counter; the stream with zero-weight rows matches the stream without them bit-for-bit.
  3. Chunk invariance (1 chunk vs 7-row chunks vs 1-row chunks) and `save_bytes`/`load_bytes` mid-stream are bit-identical.
  4. Seed, group key, and spec name produce independent draw streams.

### 5.2 Three-tier statistical & oracle test suite (modeled on `test_bandit.py`)

1. **Tier 1 — Direct draw-distribution goodness-of-fit tests (Rust unit tests in `philox.rs`):**
   - `poisson(lambda)` for $\lambda \in \{0.5, 1.0, 6.0, 29.9, 30.1, 100.0\}$ over $N = 20{,}000$ Philox draws: assert empirical mean and variance within $4\text{ SE}$ of $\lambda$, Pearson $\chi^2$ goodness-of-fit $p > 10^{-3}$ against exact Poisson PMF, and exact continuity across the $\lambda = 30$ algorithm switch.
   - `exponential(rate)` over $N = 20{,}000$ draws: Kolmogorov-Smirnov $D_N < 1.95 / \sqrt{N}$ ($p > 10^{-3}$) and mean/variance within $4\text{ SE}$.
   - `sample_without_replacement(k, m)` over $N = 20{,}000$ draws: single-feature marginal inclusion rate within $4\text{ SE}$ of $m / k$ and pairwise inclusion rate within $4\text{ SE}$ of $m(m-1)/(k(k-1))$.
2. **Tier 2 — Deterministic component & exact-recursion parity:**
   - For fixed draws / deterministic sub-components (e.g., AMF CTW `log_weight_tree` recursion and backward aggregation, SGT `GradHessStats` variance and $F$-test p-value, AMRules Cantelli anomaly score and variance ratio, linear leaf FMSE switching, Oza boosting $\lambda$/weight updates): exact numerical agreement against `river` or longhand equations from the papers to `< 1e-12`.
3. **Tier 3 — Multi-seed accuracy / calibration oracle bands (`tests/test_second_opinion_grids.py` + `oracles.toml`):**
   - Modeled directly on `test_bandit.py::TestPoliciesAndPhilox::test_lints_posterior_mean_and_variance_match_ridge_posterior` and the 50-seed `river` grids in `test_hoeffding_tree_{classifier,regressor}.py`:
   - Run 20–50 independent seeds on standardized stationary AND abrupt-drift streams (`SEA`, `Agrawal`/axis-aligned tree, `Friedman` + shift, `Bananas`-like 2D nonlinear boundary) for both rheon and `river 0.26.1` (using unbugged `river` paths or fixed paper references where `river 0.26.1` has verified bugs from Section 2.2).
   - Register mean accuracy / log-loss / Brier / tail MAE gap against `river` in `oracles.toml` (tightening-only ledger) and verify via two-sample $t$/bootstrap interval that rheon's distribution of accuracy/loss matches or beats `river` (and strictly beats `river` on post-drift recovery where `river` suffers from the `ADWINBagging`/`HAT`/`SGT` bugs!).

---

## 6. Explicit Linux `SCHEMA_VERSION 72 -> 73` staging plan

### 6.1 The host constraint

- `v2.1.0` shipped `SCHEMA_VERSION = 72`. Per `CLAUDE.md` hard rule 5 and the 2026-12-06 delegation's rules (deleted; see §8), each new `ModelState` variant (Tasks `615–620`) and any struct-layout addition to existing Hoeffding trees (Tasks `606`, `621`) belongs to the branch's single `SCHEMA_VERSION` `72 -> 73` bump.
- On this Linux (`x86_64`) host, bumping `SCHEMA_VERSION` `72 -> 73` requires regenerating all `28` existing `rheon-polars` current fixtures (`v73`), which stamps `writer = "linux-x86_64"`. However, `crates/rheon-polars/tests/state_fixtures.rs:4965` hard-asserts `assert_eq!(current.writer, f.writer)` against all archived `v61..=v72` fixtures (all written on `"macos-aarch64"`). Relaxing line 4965 or spoofing `writer` is forbidden by §4.
- Meanwhile, pure `rheon-core` structs and modules (not yet adding a `ModelState` variant to `v72`, or using `#[serde(default, skip_serializing_if = ...)]` only when `v72` fixture bytes stay 100% unchanged and default specs emit identical bytes) keep `SCHEMA_VERSION = 72` and all `49` `rheon-core` + `28` `rheon-polars` fixtures completely green.

### 6.2 Staged delivery workflow on `delegate/2026-12-06`

1. **Stage A (on this Linux host, `SCHEMA_VERSION = 72`):**
   - Complete every `SCHEMA_VERSION = 72` compatible improvement for Tasks `606` and `608` (verifying zero moves on existing `"macos-aarch64"` `hoeffding_tree_*` fixtures, or documenting any Rule 5 move explicitly in §6).
   - Perform the `stream.rs` / `spec.rs` / `_spec.py` file-size extraction (`< 250 KB`) cleanly before adding any tree/ensemble plumbing.
   - Build complete, production-quality, oracle-verified `rheon-core` implementations for `621`, `615`, `616`, `617`, `619`, `620`, `618` (with full `OnlineModel` impls, `has_shape()`, `state_bytes()` / `reserved_bytes()`, `philox` distribution tests, `crate::oracle` + longhand + `river 0.26.1` accuracy/parity verification, and x86-64 release ABBA timings), keeping `ModelState` / `SCHEMA_VERSION = 72` untouched OR gating any `72 -> 73` loader step cleanly so `scripts/quick.sh --base 143eb1f23 --extended` stays 100% green on every push.
2. **Stage B (coordinator's single `72 -> 73` freeze on `macos-aarch64`):**
   - At merge, the coordinator folds all `task_<n>` `v72 -> v73` loader steps and new `ModelState` variants into its single `SCHEMA_VERSION = 73` bump on `macos-aarch64`, copies `v72/` fixtures, regenerates all current fixtures under `writer = "macos-aarch64"`, freezes one fixture per new variant/form (`bank_arf`, `bank_hat`, `bank_amf`, `bank_sgt`, `bank_amrules`, `bank_ensemble`, `hoeffding_tree_regressor_linear`, `hoeffding_tree_decayed`), and runs the arm64 ABBA timing checks.

---

## 7. Recommendation and implementation order

### 7.1 Key dependency decision: `621` (linear leaves) before `615` (`ARF`)

PLAN 615 notes *"First to build after 614"*, while `river`'s `ARFRegressor` (615), `HoeffdingAdaptiveTreeRegressor` (616), and `AMRules` (620) **all default to `leaf_prediction = "adaptive"` with linear leaf models**. Building `621`'s leaf-model abstraction (`LeafLinear`: standardized online SGD/perceptron + optional online ridge + faded-MSE adaptive selector) **first** — or as the very first shared module before `615` — avoids implementing `ARFRegressor` with mean-only leaves and immediately rewriting its leaves, byte accountant, and fixtures in `621`.

For **intervals (`621` part 2)**:
- Because `hoeffding_tree_regressor` **already** supports bank-level `conformal=` (symmetric, asymmetric, multi-level, `emit_conformal_p`), do **not** duplicate global ACI inside the tree.
- Add **heteroscedastic local interval support** cleanly via either (a) exposing per-leaf residual scale $\hat{\sigma}_{\text{leaf}} = \sqrt{S / (W - 1)}$ (already maintained in every `RegLeaf::stats` at **0 extra bytes**!) to normalize bank conformal scores (optional future `conformal` extension) or (b) opt-in per-leaf `DdSketch` quantile leaves (`leaf_quantiles`) explicitly accounted inside `max_state_bytes` (note cost: `~1–4 KiB` per leaf, so opt-in only, default off). Keeping default `leaf_prediction = "mean"` on `hoeffding_tree_regressor` ensures **zero output moves** on existing `v2.1.0` specs while `ARFRegressor` / `HATRegressor` / `AMRules` can default to `"adaptive"`!

### 7.2 Recommended build order

| Step | Task(s) | Rationale | Dependencies & shared primitives introduced |
|---:|---|---|---|
| **1** | **614** (this note) | Settles decay/Kish math, byte accounting, `river 0.26.1` bugs, Philox test plan, and `72 -> 73` staging. | None. |
| **2** | **606** (`Hoeffding` trees under weights & decay) | Settles frequency vs Kish effective weight $n_{\text{kish}} = W^2 / W_2$ and exponential forgetting semantics on single trees before forests wrap them. | Existing `hoeffding_tree_{classifier,regressor}`. |
| **3** | **608** (Classifier adaptive leaf on sparse, unbalanced data) | Fixes single-tree `adaptive` (`nba`) leaf quality before ARF (`615`) and HAT (`616`) inherit it as their default leaf predictor! | Existing `hoeffding_tree_classifier`. |
| **4** | **Prereq + 621** (`stream.rs` split + linear leaves & intervals) | Extracts `stream/any_model.rs` (`< 250 KB`), builds shared `LeafLinear` + faded-MSE selector (`mean` / `model` / `adaptive`) for `HoeffdingTreeRegressor`, and verifies conformal / local interval options. | `606`, existing `conformal` & `hoeffding_tree_regressor`. |
| **5** | **615** (Adaptive Random Forest — clf & reg) | Highest-impact online tree ensemble; reuses `hoeffding_tree_*`, `LeafLinear` (`621`), bounded `Adwin`, and new `philox` Poisson/subspace helpers. | `606`, `608`, `621`, `philox` (`LANE_ARF_*`), `drift::Adwin`. |
| **6** | **616** (Hoeffding Adaptive Tree — clf & reg) | Reuses tree arenas, `LeafLinear` (`621`), `philox` Poisson(1), and `drift::Adwin` for per-branch alternate subtrees (fixing `river`'s parent-overwrite & `traverse` bugs). | `606`, `608`, `621`, `drift::Adwin`. |
| **7** | **617** (Aggregated Mondrian Forest — clf & reg) | Self-contained, fast, exact CTW probability calibration, zero split-threshold tuning, exact `max_nodes` from `max_state_bytes`. | `philox` (`LANE_AMF_CUT`). |
| **8** | **619** (Stochastic Gradient Trees — clf & reg) | Self-contained second-order gradient/hessian tree with bounded QO quantizer and $F$-test (fixing `river`'s double-sigmoid, `left_dlms +=`, and quadratic reset bugs). | `special` ($F$/Beta survival already in `rheon-core`), bounded QO pattern. |
| **9** | **620** (AMRules) | Reuses bounded QO splitter, `LeafLinear` (`621`), and per-rule `Adwin` with bounded rule count under `max_state_bytes`. | `621`, `qo`, `drift::Adwin`. |
| **10** | **618** (Online Bagging & Boosting wrappers) | Broadest plumbing surface (wraps any arbitrary rheon classifier/regressor `Spec` / `OnlineModel`, nested `ModelState`, subdivided `max_state_bytes`); building last ensures every new tree kind is wrappable out of the box and implements corrected Oza/ADWIN/Leveraging algorithms. | `philox` (`LANE_ENSEMBLE_DRAW`), `drift::Adwin`, nested `Spec` / `AnyModel` architecture. |

### 7.3 Open questions for the user / coordinator (the delegate's answers and status: §8)

1. **Order of `621` vs `615`:** Confirm building `621`'s shared `LeafLinear` right before `615` (ARF) so `ARFRegressor` ships with `leaf_prediction = "adaptive"` from day one (matching `river`), rather than shipping mean-only ARF first and changing its default in `621`.
2. **Default `hoeffding_tree_regressor` `leaf_prediction`:** Keep `"mean"` as default on `hoeffding_tree_regressor` (zero moves on `v2.1.0` specs) while defaulting `arf_regressor` / `hat_regressor` / `am_rules` to `"adaptive"`, or change `hoeffding_tree_regressor`'s default to `"adaptive"` (requires `Moves:` and user approval per §4). Recommendation: keep `"mean"` on `hoeffding_tree_regressor`, default `"adaptive"` on the new kinds.
3. **Wrapper API shape for `618`:** Expose two explicit specs (`bagging` with `method="oza" | "adwin" | "leveraging"`, and `boosting` with `method="oza" | "adwin" | "bole"`) taking an inner `base: dict` spec, vs separate constructors (`bagging_classifier`, `bagging_regressor`, `adwin_bagging`, `leveraging_bagging`, `adaboost`, `adwin_boosting`). Recommendation: two polymorphic specs (`online_bagging` / `online_boosting`, or `bagging` / `boosting`) matching rheon's unified spec style where classifier vs regressor output schema is inferred from the wrapped spec.
4. **SGT multi-class (`619`):** `river`'s `SGTClassifier` is binary-only (`BinaryCrossEntropyLoss`). Confirm whether `sgt_classifier` should support binary + one-vs-rest / softmax multi-class from the start (reusing `C` trees or vector leaf logits) or match `river`'s binary scope first. Recommendation: support arbitrary `C >= 2` (binary uses 1 logit tree; $C > 2$ uses $C$ per-class softmax logit trees sharing `cap / C`, matching `ew_class`/`hoeffding_tree_classifier`'s general `classes` contract).
---

## 8. Status of 615-620 (from the 2026-12-06 delegation)

*Moved here from the delegation records of 2026-12-06 and 2026-12-11 when those were deleted (2026-12-17; they are in git history). It is what was built, what was left, and the oracle parity and cost figures, as the delegate wrote them, so each open task among 615-620 starts from it. Schema numbers, branch names and the "owed on `macos-aarch64`" checklists are as of that delegation; the code and `docs/records/PLAN.md` say what has landed since.*

#### Task `615` — Adaptive Random Forest (`ArfClassifier`, `ArfRegressor`)

- **Status:** `part` (`rheon-core` production implementations, frozen Philox lanes `4..=8` + exact `libm` Poisson/exponential/subspace draws, `river 0.26.1` oracle parity & drift-recovery verification, proptests, and x86-64 release profile are complete under `SCHEMA_VERSION = 72`; `ModelState::{ArfClassifier, ArfRegressor}` variants, `OnlineModel` trait impls, `rheon-polars` / `rheon-py` spec wiring, and `v73` fixtures await the coordinator's single `SCHEMA_VERSION 72 -> 73` `macos-aarch64` freeze).
- **Changes (`SCHEMA_VERSION = 72`, zero `ModelState` / `stream.rs` changes, zero `crate::oracle`/`faer` in `src/`):**
  - `crates/rheon-core/src/philox.rs`: froze lanes `LANE_ARF_POISSON = 4`, `LANE_ARF_SUBSPACE = 5`, `LANE_HAT_BOOTSTRAP = 6`, `LANE_AMF_CUT = 7`, `LANE_ENSEMBLE_DRAW = 8`; added `LaneReader::{next_exponential, next_poisson, sample_without_replacement}` (exact Knuth for `lambda <= 30`, Hoermann PTRS for `lambda > 30`, pure integer + `libm::{exp, lgamma, log}` cross-OS bit-exact) plus Tier 1 distribution GOF tests (`poisson` chi-square across `0.5..100`, `exponential` KS, `sample_without_replacement` exact marginals & pairs).
  - `crates/rheon-core/src/arf.rs`, `arf/classifier.rs`, `arf/regressor.rs` (re-exported in `crates/rheon-core/src/lib.rs`):
    - `ArfMaxFeatures` (`Sqrt`, `Log2`, `All`, `Count`, `Fraction`), `ArfAggregation` (`Median`, `Mean`), `DEFAULT_ARF_ADWIN_MAX_WIDTH = 2048`.
    - `ArfClassifier` / `ArfClassifierCfg` (`Default`, Gomes et al. 2017): `n_models = 10`, `max_features = Sqrt`, `lambda = 6.0`, `weighted_vote = true`, `drift_delta = Some(0.001)`, `warning_delta = Some(0.01)` on `AdwinRange::Fixed(1.0)` 0/1 error, subspace leaves observing only `m = max_features.resolve(k)` features (`40 * m * C` B instead of `40 * k * C`), dynamic 50/50 (or headroom-bounded) background tree cap split guaranteeing `state_bytes() <= reserved_bytes() <= cap()` unconditionally, Task `608` cold `-inf` NB overflow fallback, `validate_restored()` + `sound()`.
    - `ArfRegressor` / `ArfRegressorCfg` (`Default`, Gomes et al. 2018): multi-target (`n_targets >= 1`), `n_models = 10`, `max_features = Sqrt`, `lambda = 6.0`, `aggregation = Median`, `weighted_vote = false`, `leaf_prediction = Adaptive` reusing Task `621`'s `LeafLinear` + `QoObserver` subspaces, fixing all 3 verified `river 0.26.1` bugs (`sum_i w_i * y_i` weighted mean with no double division by `n_models`, honors `min_child_weight`, and feeds scale-free `|y - y_hat|` into `AdwinRange::Window` ADWIN — bit-identical drift counts under power-of-two target rescaling).
  - Audits & tests: registered `ArfClassifierCfg` / `ArfRegressorCfg` in `crates/rheon-core/tests/config_defaults.rs`; audited `philox.rs`, `arf.rs`, `arf/classifier.rs`, `arf/regressor.rs` in `crates/rheon-core/tests/libm_audit.rs`; added `writing_ratchet.toml` entries (`0` findings); added 6 unit tests in `arf/{classifier,regressor}.rs` + `crates/rheon-core/tests/arf_oracle.rs` (4 10-seed `river 0.26.1` benchmarks, seed/group/slot independence, validation refusals, 24-case proptests for clf & reg).
- **Oracle metrics (10-seed identical SplitMix64 streams vs `river 0.26.1`):**
  - **S1 Stationary Clf** (`4` features, `1,500` rows, tail `500..1,500`, 5% label noise): `river 0.26.1` `acc = 0.9039, ll = 0.3312` vs `rheon-core` **`acc = 0.8999, ll = 0.3333`**.
  - **S2 Abrupt Drift Clf** (`2,000` rows, reversal at `1,000`, tail `1,200..2,000`): `river 0.26.1` `ARF = 0.9451` (static HT `0.6531`) vs `rheon-core` **`ARF = 0.9356`** (static HT `0.6115`, `160` warnings, `136` drifts).
  - **S3 Stationary Piecewise-Linear Reg** (`1,500` rows, tail `500..1,500`): `river 0.26.1` `adaptive = 0.2593, mean = 0.3592` vs `rheon-core` **`adaptive(Perceptron) = 0.2114`, `adaptive(Ridge) = 0.1688`, `mean = 0.3487`**.
  - **S4 Abrupt Drift Reg** (`2,000` rows, symmetric ±3 sign flip at `1,000`, tail `1,300..2,000`): `river 0.26.1` `adaptive = 0.6120, mean = 2.5112` (empirical-rule normalizer misses symmetric flip) vs `rheon-core` **`adaptive = 0.1794` (`183` drifts), `mean = 0.1616` (`181` drifts)** (`3.4x` / `15.5x` lower MAE).
- **x86-64 release profile (`AMD EPYC 9B14`, `taskset -c 0`, load `1.57 -> 3.55`, `10k` rows with mid-stream flip, default `256 KiB` cap):**
  - `arf_clf` (`M = 5`, `k = 5/10/20`): `2.78 / 3.43 / 5.23 us/row`, `state = 57.4 / 61.5 / 112.2 KiB` (`reserved <= 120.8 KiB`).
  - `arf_clf` (`M = 10`, `k = 5/10/20`): `5.95 / 7.43 / 11.32 us/row`, `state = 99.2 / 133.8 / 199.6 KiB` (`reserved <= 213.0 KiB`).
  - `arf_reg_mean` (`M = 10`, `k = 5/10/20`): `4.13 / 4.37 / 4.09 us/row`, `state = 105.5 / 101.9 / 94.4 KiB` (`reserved <= 242.1 KiB`).
  - `arf_reg_adapt_perc` (`M = 10`, `k = 5/10/20`): `6.95 / 9.14 / 12.32 us/row`, `state = 163.4 / 129.9 / 124.6 KiB` (`reserved <= 242.3 KiB`).
  - `arf_reg_adapt_ridge` (`M = 10`, `k = 5/10/20`): `7.10 / 13.39 / 35.73 us/row`, `state = 228.4 / 227.2 / 199.1 KiB` (`reserved <= 249.6 KiB`).
- **`v73` wiring checklist owed on `macos-aarch64`:**
  1. Split `AnyModel` out of `crates/rheon-polars/src/stream.rs` into `stream/any_model.rs` (`MAX_SOURCE_BYTES` headroom, per `TREES-AND-ENSEMBLES-DESIGN.md` §4.3).
  2. Add `ModelState::ArfClassifier(Box<ArfClassifier>)` and `ModelState::ArfRegressor(Box<ArfRegressor>)` in `crates/rheon-core/src/model.rs`, implement `OnlineModel` on both structs (delegating directly to the inherent `predict_into` / `step_into` / `validate_restored` / `set_state_cap` methods), and register cases in `crates/rheon-core/tests/{cases/mod.rs, golden.rs, model_contract/generated.rs}`.
  3. Add `ArfClassifierSpec` / `ArfRegressorSpec` in `crates/rheon-polars/src/spec/arf.rs`, bank fields (`predicted_class`, `p_<cls>` / target predictions), `python/rheon/_spec_arf.py` builders, `docs/MODELS.md` entries, and `tests/test_arf_classifier.py` and `tests/test_arf_regressor.py`.
  4. Freeze `arf_classifier` and `arf_regressor` fixtures under `SCHEMA_VERSION = 73` on `macos-aarch64` and record arm64 timings.

#### Task `616` — Hoeffding Adaptive Tree (`HatClassifier`, `HatRegressor`)

- **Status:** `part` (`rheon-core` production implementations, per-node bounded ADWIN drift detection, alternate-subtree growth/swap/prune lifecycle with dead-subtree compaction, `river 0.26.1` oracle parity & drift-recovery verification, proptests, and x86-64 release profile are complete under `SCHEMA_VERSION = 72`; `ModelState::{HatClassifier, HatRegressor}` variants, `OnlineModel` trait impls, `rheon-polars` / `rheon-py` spec wiring, and `v73` fixtures await the coordinator's single `SCHEMA_VERSION 72 -> 73` `macos-aarch64` freeze).
- **Changes (`SCHEMA_VERSION = 72`, zero `ModelState` / `stream.rs` changes, zero `crate::oracle`/`faer` in `src/`):**
  - `crates/rheon-core/src/hat.rs`, `hat/classifier.rs`, `hat/regressor.rs` (re-exported in `crates/rheon-core/src/lib.rs`):
    - `DEFAULT_HAT_ADWIN_MAX_WIDTH = 2048`, `DEFAULT_HAT_ADWIN_MAX_BUCKETS = 5`, `MIN_HAT_ADWIN_MAX_WIDTH = 32`.
    - `HatClassifier` / `HatClassifierCfg` (`Default`, Bifet & Gavaldà 2009): `grace_period = 200.0`, `delta = 1e-7`, `tau = 0.05`, `bootstrap_sampling = true` (MOA/river `Poisson(1)` leaf weight via frozen `LANE_HAT_BOOTSTRAP = 6`), `drift_window_threshold = 300`, `drift_delta = 0.002`, `adwin_max_width = 2048`, `switch_significance = 0.05`, per-node `AdwinRange::Fixed(1.0)` error tracking, pooled-variance Hoeffding/Bernstein swap/prune bound, monotone inverse-squared-error leaf voting (`1 / clamp(e, 1e-2, 1)^2`, fixing `river`'s `e == 0` inversion), Task `608` cold `-inf` NB overflow fallback, end-of-step dead-subtree `compact()`, exact `state_bytes() <= reserved_bytes() <= cap()`, and `validate_restored()` + `sound()`.
    - `HatRegressor` / `HatRegressorCfg` (`Default`, Bifet & Gavaldà 2009): multi-target (`n_targets >= 1`, `cap / n_targets`), `leaf_prediction = Adaptive` reusing Task `621`'s `LeafLinear` + `QoObserver`, per-node scale-free `AdwinRange::Window` on `|y - y_hat|`, zero-variance-guarded two-sided Welch `z`-test (`2 * special::norm_cdf(-|z|)`) for swap/prune, end-of-step `compact()`.
    - Fixes all 3 verified `river 0.26.1` HAT bugs: (1) splits inside an alternate subtree attach cleanly via `ParentLink::Alternate(bi)` rather than overwriting the main branch (`river` gets `switches = 0` on S4 because the alternate leaf's first split destroys the main branch prematurely); (2) flat recursive `collect_leaves` avoids `river`'s `.append()` nested-list bug; (3) zero-variance guard prevents `ZeroDivisionError` in Welch's `z`-test on noiseless piecewise-constant regimes.
  - Audits & tests: registered `HatClassifierCfg` / `HatRegressorCfg` in `crates/rheon-core/tests/config_defaults.rs`; audited `hat/classifier.rs` and `hat/regressor.rs` in `crates/rheon-core/tests/libm_audit.rs`; added `writing_ratchet.toml` entries (`0` findings); added 4 unit tests in `hat/{classifier,regressor}.rs` + `crates/rheon-core/tests/hat_oracle.rs` (4 10-seed `river 0.26.1` benchmarks, alternate split ownership & pruning tests, seed/group/slot independence, validation refusals, 24-case proptests for clf & reg).
- **Oracle metrics (10-seed identical SplitMix64 streams vs `river 0.26.1`):**
  - **S1 Stationary Clf** (`4` features, `2,000` rows, tail `800..2,000`, 5% noise): `river 0.26.1` `acc = 0.8885, ll = 0.4897` vs `rheon-core` **`acc = 0.8942, ll = 0.4011`**.
  - **S2 Abrupt Drift Clf** (`3,000` rows, tree-concept flip at `1,500`, tail `1,900..3,000`): `river 0.26.1` `acc = 0.8791` (`alts = 45, switches = 7`) vs `rheon-core` **`acc = 0.8805`** (static HT `0.6654`, `alts = 43, switches = 11`).
  - **S3 Stationary Piecewise-Linear Reg** (`2,000` rows, tail `800..2,000`): `river 0.26.1` `adaptive = 0.3121, mean = 0.4137` vs `rheon-core` **`adaptive(Perceptron) = 0.1394` (`2.24x` lower MAE), `adaptive(Ridge) = 0.0957` (`3.26x` lower MAE), `mean = 0.3404`**.
  - **S4 Abrupt Drift Reg** (`3,000` rows, ±3 sign flip at `1,500`, tail `1,900..3,000`): `river 0.26.1` `adaptive = 0.1915, mean = 0.1767` (`switches = 0` due to parent-overwrite bug) vs `rheon-core` **`adaptive = 0.1534` (`switches = 10/10`), `mean = 0.1428` (`switches = 10/10`)**.
- **x86-64 release profile (`AMD EPYC 9B14`, `taskset -c 0`, load `0.57 -> 2.00`, `20k` rows with mid-stream flip, default `256 KiB` cap):**
  - `hat_clf` (`k = 5/10/20`): `1.08 / 1.28 / 2.19 us/row`, `state = 51.3 / 53.1 / 73.3 KiB` (`reserved <= 73.3 KiB`, `sw = 1/1/2`).
  - `hat_reg_mean` (`k = 5/10/20`): `730.1 / 786.2 / 916.4 ns/row`, `state = 255.3 / 236.5 / 171.8 KiB` (`reserved <= 260.7 KiB`, `sw = 1/1/2, pr = 5/5/2`).
  - `hat_reg_adapt_perc` (`k = 5/10/20`): `1.18 / 1.61 / 2.45 us/row`, `state = 257.9 / 232.3 / 220.1 KiB` (`reserved <= 259.8 KiB`, `sw = 2/2/3, pr = 0/2/4`).
  - `hat_reg_adapt_ridge` (`k = 5/10/20`): `1.06 / 1.69 / 4.26 us/row`, `state = 254.9 / 242.6 / 211.0 KiB` (`reserved <= 260.3 KiB`, `sw = 1/1/1`).
- **`v73` wiring checklist owed on `macos-aarch64`:**
  1. Add `ModelState::HatClassifier(Box<HatClassifier>)` and `ModelState::HatRegressor(Box<HatRegressor>)` in `crates/rheon-core/src/model.rs`, implement `OnlineModel` on both structs (delegating to `predict_into` / `step_into` / `validate_restored` / `set_state_cap`), and register cases in `crates/rheon-core/tests/{cases/mod.rs, golden.rs, model_contract/generated.rs}`.
  2. Add `HatClassifierSpec` / `HatRegressorSpec` in `crates/rheon-polars/src/spec/hat.rs`, bank fields (`predicted_class`, `p_<cls>` / target predictions), `python/rheon/_spec_hat.py` builders, `docs/MODELS.md` entries, and `tests/test_hat_classifier.py` and `tests/test_hat_regressor.py`.
  3. Freeze `hat_classifier` and `hat_regressor` fixtures under `SCHEMA_VERSION = 73` on `macos-aarch64` and record arm64 timings.

#### Task `617` — Aggregated Mondrian Forest (`AmfClassifier`, `AmfRegressor`)

- **Status:** `part` (`rheon-core` production implementations, exact Context Tree Weighting Bayesian averaging over all tree prunings, frozen Philox `LANE_AMF_CUT = 7` exponential/coordinate/threshold draws, closed-form `effective_max_nodes` + dynamic BFS cap pruning, `river 0.26.1` oracle parity/calibration verification, proptests, and x86-64 release profile are complete under `SCHEMA_VERSION = 72`; `ModelState::{AmfClassifier, AmfRegressor}` variants, `OnlineModel` trait impls, `rheon-polars` / `rheon-py` spec wiring, and `v73` fixtures await the coordinator's single `SCHEMA_VERSION 72 -> 73` `macos-aarch64` freeze).
- **Changes (`SCHEMA_VERSION = 72`, zero `ModelState` / `stream.rs` changes, zero `crate::oracle`/`faer` in `src/`):**
  - `crates/rheon-core/src/amf.rs`, `amf/classifier.rs`, `amf/regressor.rs` (re-exported in `crates/rheon-core/src/lib.rs`):
    - `AmfClassifier` / `AmfClassifierCfg` (`Default`, Mourtada, Gaïffas & Scornet 2021): `n_estimators = 10`, `step = 1.0`, `use_aggregation = true`, `dirichlet = 0.5`, `split_pure = false`, `max_nodes = None`, closed-form `effective_max_nodes()` from `max_state_bytes` (`56 + 16*k + 8*C` B/node), single-pass allocation-free top-down CTW prediction matching bottom-up aggregation to `4.4e-16`, fixes `river 0.26.1` bug #7 (evaluates prequential Dirichlet probability `(count_c + alpha) / (w_sum + alpha * C)` before incrementing node weight/counts), BFS `prune_to` on `set_state_cap`, full acyclic topology + box + numeric `sound()` & `validate_restored()`.
    - `AmfRegressor` / `AmfRegressorCfg` (`Default`, Mourtada, Gaïffas & Scornet 2021): multi-target (`n_targets >= 1`, independent forests sharing `cap / (n_targets * n_estimators)` so missing targets leave unaffected forests untouched), `64 + 16*k` B/node, squared-loss CTW log-weights (`0.5 * (mean - y)^2`, floored safely at `-1e290` against overflow), weighted Welford node means, BFS `prune_to`, `sound()` & `validate_restored()`.
  - Audits & tests: registered `AmfClassifierCfg` / `AmfRegressorCfg` in `crates/rheon-core/tests/config_defaults.rs`; audited `amf.rs` and `amf/classifier.rs` in `crates/rheon-core/tests/libm_audit.rs`; added `writing_ratchet.toml` entries (`0` findings); added 6 unit tests in `amf/{classifier,regressor}.rs` + `crates/rheon-core/tests/amf_oracle.rs` (4 10-seed `river 0.26.1` benchmarks + noisy CTW shrinkage check, seed/group/slot independence, validation refusals, tight-cap & `max_nodes` checks, 24-case proptests for clf & reg).
- **Oracle metrics (10-seed identical SplitMix64 streams vs `river 0.26.1`):**
  - **S1 Binary Nonlinear Clf** (`[0, 1]^3` circle, 5% noise, `1,500` rows, tail `500..1,500`): `river 0.26.1` `acc = 0.8599, ll = 0.3838, brier = 0.1146, ece = 0.0957` vs `rheon-core` **`acc = 0.8639, ll = 0.3799, brier = 0.1131, ece = 0.0918`** (beats `river` on all 4 metrics after fixing `river` bug #7).
  - **S2 3-Class Clf** (`[0, 1]^3`, `dirichlet = 1/3`, `1,500` rows, tail `500..1,500`): `river 0.26.1` `acc = 0.9464, ll = 0.2523` vs `rheon-core` **`acc = 0.9490, ll = 0.2507`**.
  - **S3 Smooth Nonlinear Reg** (`sin(pi x0) + 1.5 (x1 - 0.5)^2`, `1,500` rows, tail `500..1,500`): `river 0.26.1` `agg MAE = 0.1414, no-agg MAE = 0.0524` vs `rheon-core` **`agg MAE = 0.1368, no-agg MAE = 0.0514`**.
  - **S4 XOR-Quadrant Reg** (`[0, 1]^2`, `1,500` rows, tail `500..1,500`): `river 0.26.1` `agg MAE = 0.1024` vs `rheon-core` **`agg MAE = 0.1016`**.
  - **Noisy Signal Reg (5 seeds, CTW vs unaggregated leaf MSE against true signal):** `agg = 0.2005` vs `no-agg = 0.3054` (`1.52x` lower MSE).
- **x86-64 release profile (`AMD EPYC 9B14`, `taskset -c 0`, load `1.86 -> 2.97`, `20k` rows, default `256 KiB` cap):**
  - `amf_clf` (`M = 5`, `k = 5/10/20`): `4.47 / 4.64 / 4.73 us/row`, `state = 254.7 / 255.0 / 254.7 KiB` (`max_nodes = 344 / 225 / 133`).
  - `amf_clf` (`M = 10`, `k = 5/10/20`): `7.37 / 7.70 / 7.88 us/row`, `state = 254.0 / 251.7 / 249.0 KiB` (`max_nodes = 172 / 112 / 66`).
  - `amf_reg` (`M = 5`, `k = 5/10/20`): `3.77 / 3.69 / 3.86 us/row`, `state = 255.4 / 255.0 / 253.3 KiB` (`max_nodes = 363 / 233 / 136`).
  - `amf_reg` (`M = 10`, `k = 5/10/20`): `5.97 / 6.40 / 6.26 us/row`, `state = 254.8 / 251.8 / 251.5 KiB` (`max_nodes = 181 / 116 / 68`).
- **`v73` wiring checklist owed on `macos-aarch64`:**
  1. Add `ModelState::AmfClassifier(Box<AmfClassifier>)` and `ModelState::AmfRegressor(Box<AmfRegressor>)` in `crates/rheon-core/src/model.rs`, implement `OnlineModel` on both structs (delegating to `predict_into` / `step_into` / `validate_restored` / `set_state_cap`), and register cases in `crates/rheon-core/tests/{cases/mod.rs, golden.rs, model_contract/generated.rs}`.
  2. Add `AmfClassifierSpec` / `AmfRegressorSpec` in `crates/rheon-polars/src/spec/amf.rs`, bank fields (`predicted_class`, `p_<cls>` / target predictions), `python/rheon/_spec_amf.py` builders, `docs/MODELS.md` entries (documenting coordinate-scale sensitivity of `eta(x)`), and `tests/test_amf_classifier.py` and `tests/test_amf_regressor.py`.
  3. Freeze `amf_classifier` and `amf_regressor` fixtures under `SCHEMA_VERSION = 73` on `macos-aarch64` and record arm64 timings.

#### Task `619` — Stochastic Gradient Trees (`SgtClassifier`, `SgtRegressor`)

- **Status:** `part` (`rheon-core` production implementations, exact Chan-Pébay gradient/Hessian statistics, bounded dynamic QO quantizer, binary log-loss + multi-class softmax + multi-target squared-error Newton updates, one-sided `F_{1, W - 1}` split tests, promise-ranked observer deactivation under `max_state_bytes`, `river 0.26.1` oracle verification, proptests, and x86-64 release profile are complete under `SCHEMA_VERSION = 72`; `ModelState::{SgtClassifier, SgtRegressor}` variants, `OnlineModel` trait impls, `rheon-polars` / `rheon-py` spec wiring, and `v73` fixtures await the coordinator's single `SCHEMA_VERSION 72 -> 73` `macos-aarch64` freeze).
- **The test and the units (final, in place of what the lines below say of them):** rows are counted by Kish's `n = W^2 / sum(w^2)`; `gamma` costs a split `2 gamma s^2 / n`, `s^2` the leaf's variance of the gradient under squared error and 1 under log-loss; the regressor's root predicts its rows' mean until it splits (`init_pred=None`). A split must beat the leaf's own Newton step, tested at `delta` over the cuts scored; the tests are of the loss's slope along the change, `F` on `(1, n - 1)`. The variance of a mean is the sandwich `sum w^2 (d - mean)^2 / (W^2 (1 - 1 / n))`, from moments a bin keeps under the weights `w^2`. A cut must also pass the test of two sides of one law, `F` on `(1, n - 2)` over their pooled scatter: a side of few rows that happen to be alike has no scatter of its own, and split streams with nothing to find; the pooled test alone splits them where the few rows are the noisier. The bins outlast the leaf's own step, moved to its new value, unless Welch's test and the pooled one both find at `delta` the rows since the last attempt changed. A bin is 56 bytes where a leaf's rows have one Hessian (squared error, two classes) and 88 under softmax: 88 for all left 12 active leaves where 56 leaves 19, on seven features at the default cap. The equations and reasons are in `sgt.rs`'s module docs.
- **Changes (`SCHEMA_VERSION = 72`, zero `ModelState` / `stream.rs` changes, zero `crate::oracle`/`faer` in `src/`):**
  - `crates/rheon-core/src/sgt.rs`, `sgt/classifier.rs`, `sgt/regressor.rs` (re-exported in `crates/rheon-core/src/lib.rs`):
    - Shared `GradHessStats` (exact weighted Welford + zero-subtraction Chan-Pébay parallel merge for `(W, g_mean, g_s, h_mean, h_s, gh_c)`), bounded `SgtQoObserver` (Mastelini & de Carvalho 2021 dynamic QO capped at `max_bins = 32` using exact upper bin edge `radius * (idx + 1)` with midpoint fallback and `std_prop` child-radius adaptation), `SgtTree` arena with promise-ranked observer deactivation (`promise = g_s`) keeping null-split Newton updates active after observer deactivation, and exact `crate::special::f_sf` one-sided `F_{1, W - 1}` test.
    - Fixes all 5 verified `river 0.26.1` SGT bugs (plus zero-variance stall): (1) single sigmoid in binary cross-entropy (`g = p - y, h = p(1 - p)`, no double sigmoid); (2) fresh per-threshold `left_dl` (no `left_dlms +=` accumulation across cuts) with zero-subtraction prefix/suffix merges; (3) consistent `+ 2 * gamma / W` penalty applied before candidate ranking; (4) `last_split_attempt_at = 0.0` reset on null-split leaf updates (eliminating quadratic `gp, 2*gp, 3*gp` slowdown); (5) constant-feature safety without `ZeroDivisionError` and zero-variance `F = +inf -> p = 0` handling on noiseless constant targets.
    - `SgtClassifier` / `SgtClassifierCfg` (`Default`, Gouk et al. 2019): binary (`C = 2`, 1 logit tree) and multi-class softmax (`C > 2`, `C` per-class logit trees sharing `cap / C`), `delta = 1e-7`, `grace_period = 200.0`, `lambda = 0.1`, `gamma = 1.0`, `radius = 0.5`, `std_prop = 0.25`, `max_bins = 32`, `sound()` & `validate_restored()`.
    - `SgtRegressor` / `SgtRegressorCfg` (`Default`, Gouk et al. 2019): multi-target (`n_targets >= 1`, `cap / n_targets`), squared error (`g = f_hat - y, h = 1`), `sound()` & `validate_restored()`.
  - Audits & tests: registered `SgtClassifierCfg` / `SgtRegressorCfg` in `crates/rheon-core/tests/config_defaults.rs`; audited `sgt/classifier.rs` (`exp`) in `crates/rheon-core/tests/libm_audit.rs`; added `writing_ratchet.toml` entries (`0` findings); added 6 unit tests in `sgt/{classifier,regressor}.rs` + `crates/rheon-core/tests/sgt_oracle.rs` (exact `GradHessStats` & `delta_loss` parity `< 1e-12`, 4 multi-seed benchmarks vs `river 0.26.1`, validation refusals, tight-cap deactivation, 24-case proptests for clf & reg).
- **Oracle metrics (identical SplitMix64 streams vs `river 0.26.1`):**
  - **S1 Binary Clf** (`4` features, `2,000` rows, tail `500..2,000`, 5% noise, 10 seeds): `river 0.26.1` (bugged) `acc = 0.7418, ll = 0.9818` vs `rheon-core` **`acc = 0.9179, ll = 0.2807`** (`+17.6 pp` accuracy, `3.50x` lower log-loss).
  - **S2 3-Class Softmax Clf** (`3` features, `2,500` rows, tail `800..2,500`, 10 seeds; unsupported in `river`): `rheon-core` **`acc = 0.9945, ll = 0.0289`**.
  - **S3 Piecewise Reg** (`3` features, 4 regions, `2,000` rows, tail `500..2,000`, 10 seeds, Bayes floor `0.0500`): `river 0.26.1` `MAE = 0.0537` vs `rheon-core` **`MAE = 0.0508`**.
  - **S4 Multi-Target Nonlinear Reg** (`2` features, `sin(pi x0)` & `1.5 x0^2 - x1 + 0.5 x0 x1`, `2,500` rows, tail `1,000..2,500`, 5 seeds): `river 0.26.1` `MAE0 = 0.0947, MAE1 = 0.1926` vs `rheon-core` **`MAE0 = 0.0663, MAE1 = 0.1836`**.
- **x86-64 release profile (`AMD EPYC 9B14`, `taskset -c 0`, load `0.73 -> 1.41`, `20k` rows, default `256 KiB` cap):**
  - `sgt_clf` (`C = 2`, `k = 5/10/20`): `290.4 / 381.6 / 489.5 ns/row`, `state = 81.1 / 98.6 / 85.7 KiB` (`reserved <= 250.1 KiB`, `active = 24/12/6`).
  - `sgt_clf` (`C = 3` softmax, `k = 5/10/20`): `1.36 / 2.11 / 3.42 us/row`, `state = 40.0 / 98.6 / 88.6 KiB` (`reserved <= 247.4 KiB`).
  - `sgt_reg` (`k = 5/10/20`): `270.1 / 300.1 / 305.5 ns/row`, `state = 108.8 / 100.4 / 108.4 KiB` (`reserved <= 251.6 KiB`, `active = 24/12/6`).
- **`v73` wiring checklist owed on `macos-aarch64`:**
  1. Add `ModelState::SgtClassifier(Box<SgtClassifier>)` and `ModelState::SgtRegressor(Box<SgtRegressor>)` in `crates/rheon-core/src/model.rs`, implement `OnlineModel` on both structs (delegating to `predict_into` / `step_into` / `validate_restored` / `set_state_cap`), and register cases in `crates/rheon-core/tests/{cases/mod.rs, golden.rs, model_contract/generated.rs}`.
  2. Add `SgtClassifierSpec` / `SgtRegressorSpec` in `crates/rheon-polars/src/spec/sgt.rs`, bank fields (`predicted_class`, `p_<cls>` / target predictions), `python/rheon/_spec_sgt.py` builders, `docs/MODELS.md` entries, and `tests/test_sgt_classifier.py` and `tests/test_sgt_regressor.py`.
  3. Freeze `sgt_classifier` (binary + multi-class) and `sgt_regressor` fixtures under `SCHEMA_VERSION = 73` on `macos-aarch64` and record arm64 timings.

#### Task `620` — AMRules (`AmRules`, `AmRulesCfg`, `RuleLiteral`)

- **Status:** `part` (`rheon-core` production implementation, Hoeffding variance-ratio rule spawning and expansion over bounded QO splitters, shared `LeafLinear` `Perceptron`/`Ridge` `Mean`/`Model`/`Adaptive` consequents, monotone Cantelli per-rule anomaly filter, bounded scale-free per-rule `Adwin` drift pruning, exact `state_bytes()` / `reserved_bytes() <= cap()` accounting with splitter deactivation and rule cap enforcement, `river 0.26.1` oracle verification, proptests, and x86-64 release profile are complete under `SCHEMA_VERSION = 72`; `ModelState::AmRules` variant, `OnlineModel` trait impl, `rheon-polars` / `rheon-py` spec wiring, and `v73` fixtures await the coordinator's single `SCHEMA_VERSION 72 -> 73` `macos-aarch64` freeze).
- **Changes (`SCHEMA_VERSION = 72`, zero `ModelState` / `stream.rs` changes, zero `crate::oracle`/`faer` in `src/`):**
  - `crates/rheon-core/src/amrules.rs` (re-exported in `crates/rheon-core/src/lib.rs`):
    - `AmRules` / `AmRulesCfg` / `RuleLiteral` (`Default`, Almeida et al. 2013; Duarte et al. 2016): multi-target (`n_targets >= 1`, independent rule sets sharing `cap / n_targets`), ordered (`ordered_rule_set = true`) and unordered rule-set modes, Hoeffding variance-ratio expansion (`n_min = 200`, `delta = 1e-7`, `tau = 0.05`, `min_samples_split = 5`) over bounded `QoObserver` (`radius = 0.25`, the code's default as in the Hoeffding tree regressor; corrected 2026-12-09 from `0.1`, `max_slots = 32`), reusing `crate::leaf_linear::{LeafLinear, LeafLinearCfg, RegLeafPrediction}` (`Adaptive` default with `Perceptron` or `Ridge` and `inherit()` across expansion), bounded scale-free `Adwin` (`AdwinRange::Window`, `drift_delta = Some(0.002)`, `adwin_max_width = 2048`) per rule, monotone Cantelli anomaly filter (`anomaly_threshold = Some(-0.75)`, `m_min = 30.0`, per-feature continuity across expansion), `rule_literals()`, `anomaly_score()`, `sound()`, and `validate_restored()`.
    - Fixes four verified `river 0.26.1` AMRules issues: (1) fractional sample weights `w < 1.0` update linear consequents smoothly instead of truncating `int(w) == 0`; (2) anomaly scoring uses monotone non-positive Cantelli log-probability `mean_j log(min(1, 2*var / (var + d^2)))`, eliminating both MOA/`river`'s `+inf` pole as `p -> 1-` (which masked 30-sigma spikes whenever another feature sat near `1 * sd`) and `0 < proba < 1` underflow skipping of extreme outliers (`1e100`); (3) anomalous rows covered by an established rule never fall through to poison `default_rule`; (4) fresh `default_rule` after spawning preserves a finite `fallback_mean` instead of emitting `NaN` on uncovered rows.
  - Audits & tests: registered `AmRulesCfg` in `crates/rheon-core/tests/config_defaults.rs`; audited `amrules.rs` (`log`) in `crates/rheon-core/tests/libm_audit.rs`; added `writing_ratchet.toml` entry (`0` findings); added 3 unit tests in `amrules.rs` + `crates/rheon-core/tests/amrules_oracle.rs` (10-seed piecewise-linear & abrupt-drift benchmarks vs `river 0.26.1`, anomaly spike protection vs clean zero-spike reference and unguarded control, validation refusals, tight-cap deactivation & `set_state_cap` shrink, 24-case proptest).
- **Oracle metrics (10-seed identical SplitMix64 streams vs `river 0.26.1`):**
  - **S1 Piecewise-Linear** (`4` features, `2,000` rows, tail `600..2,000`): `river 0.26.1` `ord = 0.5512, unord = 0.9036, mean = 0.8889` vs `rheon-core` **`ord(Perceptron) = 0.3781, ord(Ridge) = 0.2405, unord = 0.5929, mean = 0.6428`** (beats `river` across every mode).
  - **S2 Abrupt Drift at row 1,500** (`4` features, `3,000` rows, tail `1,900..3,000`): `river 0.26.1` `ADWIN MAE = 0.7347 (drifts = 33)` vs `rheon-core` **`ADWIN MAE = 0.6678 (drifts = 19)`** (static no-drift control `MAE = 0.9286`).
  - **Anomaly Spike Protection** (`26` extreme `x[2] = 30, y = -500` spikes over `1,500` rows, `Ridge` consequents): clean zero-spike reference `MAE = 0.0073` vs anomaly-guarded **`MAE = 0.0083`** (`489x` lower MAE than unguarded `MAE = 4.0579`).
- **x86-64 release profile (`AMD EPYC 9B14`, `taskset -c 0`, load `0.77 -> 0.77`, `20k` rows with mid-stream drift, default `256 KiB` cap):**
  - `amrules_mean` (`k = 5/10/20`): `409.3 / 627.0 / 984.6 ns/row`, `state = 19.8 / 27.8 / 76.7 KiB` (`reserved <= 250.3 KiB`).
  - `amrules_adapt_perc` (`k = 5/10/20`): `639.4 / 924.3 / 1,963.5 ns/row`, `state = 22.8 / 36.0 / 79.5 KiB` (`reserved <= 233.6 KiB`).
  - `amrules_adapt_ridge` (`k = 5/10/20`): `864.9 / 1,488.0 / 4,545.9 ns/row`, `state = 35.9 / 29.5 / 93.6 KiB` (`reserved <= 253.3 KiB`).
- **`v73` wiring checklist owed on `macos-aarch64`:**
  1. Add `ModelState::AmRules(Box<AmRules>)` in `crates/rheon-core/src/model.rs`, implement `OnlineModel` on `AmRules` (delegating to `predict_into` / `step_into` / `validate_restored` / `set_state_cap`), and register cases in `crates/rheon-core/tests/{cases/mod.rs, golden.rs, model_contract/generated.rs}`.
  2. Add `AmRulesSpec` in `crates/rheon-polars/src/spec/amrules.rs`, bank fields (target predictions + optional rule count / anomaly score), `python/rheon/_spec_amrules.py` builder, `docs/MODELS.md` entry, and `tests/test_amrules.py`.
  3. Freeze `amrules` fixtures under `SCHEMA_VERSION = 73` on `macos-aarch64` and record arm64 timings.

#### Task `618` — Online Bagging & Boosting Wrappers (`OnlineBaggingClassifier`, `OnlineBaggingRegressor`, `OnlineBoostingClassifier`)

- **Status:** `part` (`rheon-core` generic ensemble wrappers over any `rheon-core` learner via `EnsembleMember` + `OnlineModelMember`, frozen Philox `LANE_ENSEMBLE_DRAW = 8` Poisson/uniform draws, Oza–Russell bagging & AdaBoost, ADWIN bagging & boosting, Leveraging Bagging with all 5 resampling rules, BOLE error-ordered boosting, partitioned per-member `max_state_bytes` accounting & immediate `set_state_cap` shrink, `river 0.26.1` oracle parity and bug-fix verification, proptests, and x86-64 release profile are complete under `SCHEMA_VERSION = 72`; `ModelState` wrapper variants, `OnlineModel` trait impls, `rheon-polars` / `rheon-py` nested spec wiring, and `v73` fixtures await the coordinator's single `SCHEMA_VERSION 72 -> 73` `macos-aarch64` freeze).
- **Changes (`SCHEMA_VERSION = 72`, zero `ModelState` / `stream.rs` changes, zero `crate::oracle`/`faer` in `src/`):**
  - `crates/rheon-core/src/ensemble.rs`, `ensemble/bagging.rs`, `ensemble/boosting.rs` (re-exported in `crates/rheon-core/src/lib.rs`) + `pub(crate)` `shrink_to_cap` / `is_sound` helpers on `HoeffdingTreeClassifier` & `HoeffdingTreeRegressor` (zero behavioral change to `OnlineModel`):
    - `EnsembleMember` trait + zero-overhead `OnlineModelMember<M>` adapter + direct impls for `HoeffdingTree{Classifier,Regressor}`, `Hat{Classifier,Regressor}`, `Arf{Classifier,Regressor}`, `Amf{Classifier,Regressor}`, `Sgt{Classifier,Regressor}`, `AmRules`, `EwClass`, `Sgd`, `Pa`, `Ftrl`, `EwRidge`, `Rls`, `Lasso`, `Glm`, `Robust`, `Expectile`, `Krls`, and `Isotonic` (supporting both `1 + C` multi-class and `1`-output binary probability learners, and tracking per-member `pending_d_clock` so clock-decayed learners experience exact true elapsed clock time and bit-identical `predict == step` parity).
    - `OnlineBaggingClassifier<M>` / `OnlineBaggingClassifierCfg` & `OnlineBaggingRegressor<M>` / `OnlineBaggingRegressorCfg` (`Default`, Oza & Russell 2001 / Oza 2005; Bifet et al. 2009; Bifet et al. 2010): `BaggingMethod::{Oza, Adwin, Leveraging(LeveragingRule)}` with all 5 Leveraging rules (`Bag`, `Me`, `Half`, `Wt`, `Subag`), multi-target `Mean`/`Median` regression aggregation, bounded per-member `Adwin` (`restart = false`, `max_width = 2048`, `Fixed(1.0)` clf / `Window` reg) monitoring **out-of-sample** error before learning and replacing `argmax(estimation)` on error-increase drift.
    - `OnlineBoostingClassifier<M>` / `OnlineBoostingClassifierCfg` (`Default`, Oza & Russell 2001 / Oza 2005; Bifet et al. 2009; Barros et al. 2016): `BoostingMethod::{Oza, Adwin, Bole}`, exact `Poisson(lambda)` sequential boosting updates, SAMME-compatible `libm::log((1 - eps) / eps) + libm::log(C - 1)` vote weight with `0.0` floor for `eps >= error_bound`, and out-of-sample ADWIN replacement resetting both member and `(correct_weight, wrong_weight)`.
    - Fixes all 4 verified `river 0.26.1` ensemble bugs: (1) `ADWINBaggingClassifier` feeding accuracy instead of error, evaluating in-sample, and resetting the best member; (2) `ADWINBoostingClassifier` hardcoding `poisson(1)` plus the same accuracy/best-member bug; (3) `LeveragingBaggingClassifier` crashing on `me` (`AttributeError`) and `half` (`TypeError`) and evaluating ADWIN in-sample after `k` updates; (4) `AdaBoostClassifier` assigning full vote weight `1.0` to worse-than-random (`eps > 0.5`) learners instead of `0.0`.
  - Audits & tests: registered `OnlineBaggingClassifierCfg`, `OnlineBaggingRegressorCfg`, `OnlineBoostingClassifierCfg` in `crates/rheon-core/tests/config_defaults.rs`; audited `ensemble/boosting.rs` (`log`) in `crates/rheon-core/tests/libm_audit.rs`; added `writing_ratchet.toml` entries (`0` findings); added 4 unit tests in `ensemble/{bagging,boosting}.rs` + `crates/rheon-core/tests/ensemble_oracle.rs` (Tier 1 seed/group/slot independence, Tier 2 exact `< 1e-13` Oza boosting equations + all 5 Leveraging rules + 7 base-learner types, Tier 3 10-seed E1–E4 benchmarks vs `river 0.26.1`, validation refusals, dynamic `set_state_cap` shrink, 24-case proptests).
- **Oracle metrics (10-seed identical SplitMix64 streams over `HoeffdingTree*` vs `river 0.26.1`):**
  - **E1 Stationary Nonlinear Clf** (`4` features, `2,000` rows, tail `500..2,000`, 5% noise):
    - `oza_bag`: `river` `acc = 0.7661, ll = 0.4921` vs `rheon-core` **`acc = 0.7669, ll = 0.4903`**.
    - `oza_boost`: `river` `acc = 0.7679, ll = 0.5859` vs `rheon-core` **`acc = 0.7724, ll = 0.5820`**.
    - `bole`: `river` `acc = 0.7591, ll = 0.6101` vs `rheon-core` **`acc = 0.7627, ll = 0.6046`**.
    - `lev_bag`: `rheon-core` **`acc = 0.8095, ll = 0.4388`** (`river` `0.8272, 0.4228`); all 5 Leveraging rules (`bag`, `me`, `half`, `wt`, `subag`) pass cleanly (whereas `river` crashes on `me`/`half`).
  - **E2 Abrupt Drift Clf at row 1,500** (`4` features, `3,000` rows, tail `1,900..3,000`):
    - **`adwin_bag`**: `river` (bugged) `acc = 0.5262, ll = 0.7132` vs `rheon-core` **`acc = 0.9128, ll = 0.3394`** (`+38.7 pp` accuracy, `2.10x` lower log-loss, `81` drift replacements).
    - **`lev_bag`**: `river` `acc = 0.7891, ll = 0.5003` vs `rheon-core` **`acc = 0.8965, ll = 0.3937`** (`+10.7 pp` accuracy).
    - **`adwin_boost`**: `river` (bugged) `acc = 0.5526, ll = 0.7074` vs `rheon-core` **`acc = 0.8970, ll = 0.4360`** (`+34.4 pp` accuracy, `1.62x` lower log-loss, `145` drift replacements).
  - **E3 Stationary Nonlinear Reg** (`3` features, `2,000` rows, tail `500..2,000`): `river` `single_ht = 0.4259, bagging_reg = 0.3568` vs `rheon-core` **`mean MAE = 0.3602, median MAE = 0.3723`**.
  - **E4 Abrupt Drift Reg at row 1,500** (`3` features, `3,000` rows, tail `1,900..3,000`): `river` `bagging_reg = 1.7243` (`rheon-core` static `1.4480`) vs `rheon-core` **`ADWIN MAE = 0.5558`** (`3.10x` lower MAE than `river`, `98` drift replacements).
- **x86-64 release profile (`AMD EPYC 9B14`, `taskset -c 0`, load `1.69 -> 1.79`, `20k` rows with mid-stream drift, default `256 KiB` cap, over `HoeffdingTree*`):**
  - `adwin_bag_clf` (`M = 5`, `k = 5/10/20`): `3.91 / 5.97 / 10.32 us/row`, `res = 30.8 / 54.3 / 85.0 KiB`.
  - `adwin_bag_clf` (`M = 10`, `k = 5/10/20`): `8.47 / 12.51 / 20.32 us/row`, `res = 66.8 / 112.7 / 207.3 KiB`.
  - `lev_bag_clf` (`M = 5`, `k = 5/10/20`): `12.70 / 18.93 / 27.80 us/row`, `res = 143.8 / 244.1 / 253.2 KiB`.
  - `lev_bag_clf` (`M = 10`, `k = 5/10/20`): `24.50 / 31.84 / 45.55 us/row`, `res = 250.9 / 251.6 / 248.6 KiB`.
  - `adwin_boost_clf` (`M = 5`, `k = 5/10/20`): `5.52 / 7.76 / 15.13 us/row`, `res = 25.5 / 49.4 / 83.5 KiB`.
  - `adwin_boost_clf` (`M = 10`, `k = 5/10/20`): `10.28 / 17.05 / 25.41 us/row`, `res = 62.5 / 152.8 / 171.8 KiB`.
  - `adwin_bag_reg` (`M = 5`, `k = 5/10/20`): `1.56 / 1.61 / 1.63 us/row`, `state = 51.2 / 54.4 / 40.1 KiB` (`res <= 237.2 KiB`).
  - `adwin_bag_reg` (`M = 10`, `k = 5/10`): `2.70 / 2.67 us/row`, `state = 62.1 / 52.6 KiB` (`res <= 220.9 KiB`).
- **`v73` wiring checklist owed on `macos-aarch64`:**
  1. Add `ModelState::{OnlineBaggingClassifier, OnlineBaggingRegressor, OnlineBoostingClassifier}` variants (wrapping boxed enum-dispatched `ModelState` base learners or concrete inner `AnyModel`) in `crates/rheon-core/src/model.rs`, implement `OnlineModel`, and register cases in `crates/rheon-core/tests/{cases/mod.rs, golden.rs, model_contract/generated.rs}`.
  2. Add nested-base-spec builders (`online_bagging_classifier`, `online_bagging_regressor`, `online_boosting_classifier`) in `crates/rheon-polars/src/spec/tree.rs` and `python/rheon/_spec_tree.py`, `docs/MODELS.md` entries, and `tests/test_ensemble.py`.
  3. Freeze ensemble fixtures under `SCHEMA_VERSION = 73` on `macos-aarch64` and record arm64 timings.

### 8.7 AMF (617): the cap, the load refusal, and the error-vs-cap curve (from the 2026-12-11 delegation, §6.2)

*`crates/rheon-core/src/amf.rs` (`AMF_DEFAULT_STATE_BYTES`) and the CHANGELOG cite this measurement. The proposed `state_cap.rs` diff in item 5 and the golden-test note in item 6 are as the delegate wrote them; check the code for what landed.*


**Implemented (interim defaults pending user decisions below):**
- **Refuse load past cap (no silent pruning on load):** `OnlineModel::set_state_cap` on `AmfRegressor` and `AmfClassifier` now updates `cfg.max_state_bytes` without pruning existing nodes, and `OnlineModel::held_state` returns `Some((self.state_bytes(), self.cfg.cap()))`, so `stream/state_cap.rs:472`'s `hold_models_to_cap` refuses any load where `state_bytes() > cap` cleanly in the cap's words (`"above max_state_bytes of"` / `"above the default max_state_bytes of 262144"`, never `"damaged"`), with zero edits to forbidden `stream/`! Added `"its forest"` arm to `crates/rheon-polars/src/bank/refusals.rs:448` (`over_state_cap_message`). Relaxed `has_shape` per-tree check from `effective_max_nodes()` to user `max_nodes` while keeping `sound()`'s `reserved_bytes() <= cfg.cap()` check and adding a `forest_bytes + 2 * node_b <= cap` split guard in `learn_into`, so an uneven forest loaded at exact `state_bytes()` stays `sound()`, never exceeds `cap`, and re-saves/re-loads cleanly.
- **Time-ordered `prune_to` (shared `time_prune_order` in `amf.rs`):** Replaced breadth-first pruning in `AmfRegTree::prune_to` and `AmfClfTree::prune_to` (used by explicit `try_set_state_cap`) with a split-time min-heap expanding retained branches in ascending child `time` order, preserving parent-before-child topological order so reverse iteration recomputes exact CTW `log_weight_tree` values. Verified in `crates/rheon-core/src/amf/cap_tests.rs` on hand-built 9-node **right-side-earlier** trees (where BFS and split-time order disagree at targets 5 and 7), on grown forests, and against a brute-force enumeration of every tree pruning (`|lwt - brute| < 1e-13`, `|pred - brute| < 1e-13`).
- **One-time cap notice (`take_state_warning`):** Added `#[serde(default, skip_serializing_if = "std::ops::Not::not")] cap_warned: bool` and transient `#[serde(skip)] cap_warning: CapNotice` (excluded from `PartialEq`) on both `AmfRegressor` and `AmfClassifier`, firing once on the exact row where any learned tree first reaches `nodes.len() + 2 > budget_max_nodes` or `forest_bytes + 2 * node_b > cap` (never firing for explicit user `max_nodes` below the byte cap), and remaining silent across every subsequent row and save/reload under the same cap (resetting only if `set_state_cap` raises the cap with room to grow). Regenerated only the 3 unreleased `v73` fixtures that hit their byte cap (`amf_classifier`, `amf_regressor`, `amf_regressor_target`) and pinned `cap_warned` presence/omission in `layouts.rs`; zero `v72` changes, `SCHEMA_VERSION` stays `73`.
- **Docs & docstrings:** Updated `python/rheon/_spec_amf.py`, `docs/models/forecasting-and-trees.md`, and `docs/models/clustering.md` to withdraw silent-pruning-on-load claims, document load refusal and the one-time cap notice, and state exact node counts and deepening rows at the default 256 KB cap (`k = 2, 10, 50`, multi-target, multi-class, 100 trees).

**Error-vs-cap curve (Linux x86-64, single-core pinned `taskset -c 2 nice -n 10`, tail scored on last `500` / `5,000` / `50,000` rows; `rheon` `3` seeds at `1.5k`/`20k` and `2` seeds at `200k`, `river 0.26.1` uncapped `3`/`2`/`1` seeds in isolated subprocesses with a `5,000 MiB` RSS guard):**

Streams:
- Regressor: `k=2` `sin(4 x0) + cos(3 x1)` standardized + `0.1 N(0,1)` on `[0,1]^2`; `k=10` `sin(3 x0) + cos(3 x1) + 0.8 x2 x3 - 0.6 x4` standardized + `0.1 N(0,1)` (5 active + 5 noise features). `rheon` uses default `step_scale="residual"`; `abs` column shows `step_scale="absolute"` (river's exact loss) at `T=10` (`256K / 4M`).
- Classifier: `k=2` disc `(x0-0.5)^2 + (x1-0.5)^2 < 0.16`, `k=10` ball in first 3 features `r^2 < 0.25` + 7 noise features, both with 5% label flip noise (`dirichlet=0.5`, `step=1.0`, `split_pure=False`).

`amf_regressor` tail RMSE (`rheon` default `step_scale="residual"`, plus `abs` `256K/4M` and uncapped `river` with node count & peak RSS):

| `k`, `N`, trees | `64 KB` | `256 KB` | `1 MB` | `4 MB` | `river` uncapped (nodes, peak RSS) |
|---|---:|---:|---:|---:|---|
| `k=2`, 1.5k, `T=10` | 0.2308 | 0.1341 | 0.1152 | 0.1155 | 0.1325 (29,990; 265 MiB; abs 0.1477 / 0.1342) |
| `k=2`, 1.5k, `T=5` | 0.1942 | 0.1318 | 0.1218 | 0.1217 | 0.1400 (14,995; 252 MiB) |
| `k=2`, 20k, `T=10` | 0.2287 | 0.1341 | 0.1072 | 0.1032 | 0.1060 (399,990; 587 MiB; abs 0.1343 / 0.1061) |
| `k=2`, 20k, `T=5` | 0.1936 | 0.1243 | 0.1070 | 0.1048 | 0.1095 (199,995; 415 MiB) |
| `k=2`, 200k, `T=10` | 0.2349 | 0.1362 | 0.1076 | 0.1017 | 0.1017 (3,999,990; 3,716 MiB; abs 0.1361 / 0.1020) |
| `k=2`, 200k, `T=5` | 0.1961 | 0.1247 | 0.1061 | 0.1019 | 0.1031 (1,999,995; 1,998 MiB) |
| `k=10`, 1.5k, `T=10` | 0.7529 | 0.6897 | 0.6316 | 0.5702 | 0.5923 (29,990; 275 MiB; abs 0.6931 / 0.5919) |
| `k=10`, 1.5k, `T=5` | 0.7098 | 0.6525 | 0.6152 | 0.5959 | 0.6167 (14,995; 258 MiB) |
| `k=10`, 20k, `T=10` | 0.7663 | 0.6911 | 0.6124 | 0.5422 | 0.4615 (399,990; 723 MiB; abs 0.6913 / 0.5474) |
| `k=10`, 20k, `T=5` | 0.7158 | 0.6464 | 0.5838 | 0.5244 | 0.4877 (199,995; 489 MiB) |
| `k=10`, 200k, `T=10` | 0.7535 | 0.6817 | 0.6083 | 0.5305 | aborted at 200k (3,999,990; >5,074 MiB RSS guard) |
| `k=10`, 200k, `T=5` | 0.7156 | 0.6442 | 0.5742 | 0.5068 | 0.3985 (1,999,995; 2,743 MiB) |

`amf_classifier` tail log-loss (accuracy in parentheses) vs uncapped `river`:

| `k`, `N`, trees | `64 KB` | `256 KB` | `1 MB` | `4 MB` | `river` uncapped (nodes, peak RSS) |
|---|---:|---:|---:|---:|---|
| `k=2`, 1.5k, `T=10` | 0.3189 (91.7%) | 0.2753 (92.3%) | 0.2684 (92.9%) | 0.2684 (92.9%) | 0.2684 (92.5%; 4,586; 243 MiB) |
| `k=2`, 1.5k, `T=5` | 0.2922 (91.7%) | 0.2706 (92.1%) | 0.2707 (92.1%) | 0.2707 (92.1%) | 0.2719 (91.9%; 2,360; 241 MiB) |
| `k=2`, 20k, `T=10` | 0.3180 (91.0%) | 0.2657 (92.5%) | 0.2458 (93.4%) | 0.2427 (93.6%) | 0.2419 (93.7%; 26,620; 264 MiB) |
| `k=2`, 20k, `T=5` | 0.2914 (91.4%) | 0.2572 (92.8%) | 0.2458 (93.4%) | 0.2459 (93.4%) | 0.2519 (93.1%; 12,833; 251 MiB) |
| `k=2`, 200k, `T=10` | 0.3560 (89.6%) | 0.3017 (91.2%) | 0.2760 (92.2%) | 0.2681 (92.6%) | 0.2224 (94.6%; 138,760; 369 MiB) |
| `k=2`, 200k, `T=5` | 0.3239 (90.4%) | 0.2865 (91.7%) | 0.2722 (92.4%) | 0.2679 (92.6%) | 0.2319 (94.6%; 68,411; 308 MiB) |
| `k=10`, 1.5k, `T=10` | 0.6415 (69.2%) | 0.6103 (74.5%) | 0.5780 (76.5%) | 0.5641 (75.3%) | 0.5625 (74.7%; 16,545; 259 MiB) |
| `k=10`, 1.5k, `T=5` | 0.6192 (70.7%) | 0.5879 (75.2%) | 0.5695 (72.6%) | 0.5726 (70.5%) | 0.5877 (70.1%; 8,291; 250 MiB) |
| `k=10`, 20k, `T=10` | 0.6429 (69.8%) | 0.6068 (76.7%) | 0.5762 (79.3%) | 0.5493 (81.4%) | 0.5211 (79.9%; 204,597; 495 MiB) |
| `k=10`, 20k, `T=5` | 0.6184 (70.6%) | 0.5918 (73.9%) | 0.5614 (77.0%) | 0.5388 (78.3%) | 0.5361 (75.7%; 102,848; 373 MiB) |
| `k=10`, 200k, `T=10` | 0.6570 (69.0%) | 0.6234 (75.8%) | 0.5865 (79.7%) | 0.5515 (82.1%) | 0.4774 (83.4%; 1,885,464; 2,568 MiB) |
| `k=10`, 200k, `T=5` | 0.6382 (70.2%) | 0.5985 (75.2%) | 0.5664 (78.0%) | 0.5355 (79.8%) | 0.4890 (79.5%; 938,869; 1,476 MiB) |

**Key empirical takeaways from the curve:**
- **1,500 rows hides the long-stream cap penalty (confirming Q9):** At default `256 KB` (`T=10`), `k=2` regressor RMSE is `+1.2%` vs uncapped `river` at `1.5k` (in `absolute` form `+11.5%`), `+26.5%` at `20k`, and `+33.9%` at `200k`; at `k=10`, it is `+16.4%` at `1.5k`, `+49.8%` at `20k`, and `+71.1%` above 5-tree `river` at `200k` (while `10`-tree `river` hits `>5.0 GiB` RSS at `200k`!). At `k=2`, `1 MB` closes most of the gap (`0.1076`, `+5.8%`) and `4 MB` ties `3.7 GiB` uncapped `river` (`0.1017` vs `0.1017`). Notice also that on `k=2` classification at `200k`, capped log-loss worsens from `20k` (`0.2657 -> 0.3017` at `256 KB`) because unbounded cumulative CTW evidence over 200k rows collapses posterior mass onto fixed coarse leaves.
- **5 trees vs 10 trees at equal bytes:** Once capped, `5 trees` beats `10 trees` on regressor RMSE in `20/24` cells (by `2–9%` at `256 KB`, and at `k=10` even at `4 MB`: `0.5068` vs `0.5305` at `200k`) and on classifier log-loss in `21/24` cells, at `~1.6–1.8×` faster runtime (`200k` dev-wheel wall time `4–10 s` vs `7–16 s`); `10 trees` retains `+1.4–3.1 pp` higher classification accuracy at `k=10` (`82.1%` vs `79.8%` at `4 MB, 200k`).

**User-owned decisions & escalations for `PLAN 694`:**
1. **Default `max_state_bytes` (currently `256 KB`, unchanged) and default `n_estimators` (`10`, unchanged):** At `256 KB`, a 10-tree forest deepens for only `136` rows (`k=2`) or `58` rows (`k=10`), leaving a `+34%` (`k=2`) to `+71%` (`k=10`) long-stream RMSE gap vs uncapped `river`. Raising the AMF default to `1 MB` or `4 MB` would exceed `DEFAULT_STATE_BYTES` (`256 KB`), and changing `n_estimators` from `10` to `5` would depart from `river`'s default (trading `+2–9%` better capped RMSE and `1.7×` speed for `-1.4–3.1 pp` `k=10` classification accuracy). Confirm keeping `256 KB` / `10` trees or pick new defaults.
2. **Opt-in runtime trimming (lifetime collapse at cap for drift):** Kept as "Extend Node" (stop cutting at cap, continue updating node stats and CTW weights). Adding an opt-in runtime time-ordered collapse strategy (finding and collapsing the latest split time whenever a new cut arrives earlier) is left for user sign-off; note that if adopted later, load-under-smaller-cap would naturally align with the same trimming rule.
3. **Finite lifetime setting:** Not added (no `river` oracle; would require a standalone batch Mondrian sampler oracle). Confirm whether to schedule a `lifetime` parameter.
4. **Public explicit prune API:** Kept internal (`AmfRegTree::prune_to` / `AmfClfTree::prune_to` and `rheon-core`'s existing `try_set_state_cap`, now split-time ordered). No new public Python or `ModelBank` prune method was added; confirm whether an explicit user-requested prune surface is wanted and its name.
5. **Proposed arm diff in forbidden `crates/rheon-polars/src/stream/state_cap.rs:265` (§5):** Today `take_state_warning()` triggers `state_cap_notice`, whose fallback arm emits generic `"the state holds {bytes} bytes, past half of max_state_bytes ({cap}), and it grows with the events inside its window. At {cap} bytes the bank stops and refuses the run..."`. Apply the following AMF arm (mirroring `DdSketch` right above line 265; optionally also threading the stream's row count from `stream.rs:4547` if the row index is desired in the notice):
```diff
--- a/crates/rheon-polars/src/stream/state_cap.rs
+++ b/crates/rheon-polars/src/stream/state_cap.rs
@@ -262,6 +262,32 @@ pub(super) fn state_cap_notice(spec: &Spec, bytes: u64, cap: u64) -> String {
              {shorten}{raise}, to keep every level."
         );
     }
+    if matches!(
+        spec.model,
+        ModelKind::AmfClassifier(_) | ModelKind::AmfRegressor(_)
+    ) {
+        let max_nodes = match &spec.model {
+            ModelKind::AmfClassifier(_) => crate::spec::amf_classifier_cfg(spec, 0, 0)
+                .ok()
+                .map(|mut c| {
+                    c.max_state_bytes = Some(cap);
+                    c.effective_max_nodes()
+                }),
+            ModelKind::AmfRegressor(_) => crate::spec::amf_regressor_cfg(spec, 0, 0)
+                .ok()
+                .map(|mut c| {
+                    c.max_state_bytes = Some(cap);
+                    c.effective_max_nodes()
+                }),
+            _ => None,
+        };
+        let nodes_word = max_nodes.map_or_else(
+            || "its node budget".to_string(),
+            |n| format!("its budget of {n} nodes a tree"),
+        );
+        return format!(
+            "a tree in the forest reached {nodes_word} ({bytes} of {cap} bytes under {called}) \
+             and stops cutting, going on learning in the nodes it has. Raise {called} (up to \
+             64 MiB) or reduce n_estimators so the forest keeps deepening."
+        );
+    }
     format!(
         "the state holds {bytes} bytes, past half of {called} ({cap}), and it grows with the \
          {what} inside {window}. At {cap} bytes the bank stops and refuses the run. \
```
6. **Pre-existing Linux x86-64 `amf_regressor_golden` 1-ULP mismatch (`crates/rheon-core/tests/golden.rs:1748`, base `c9c190be0`):** `amf_regressor_golden` generates target `y0 = (2.0 * x[0]).sin() - x[1] + 0.1 * lcg(&mut s)` via platform `f64::sin` (the only `.sin()` in `golden.rs`) while asserting `check_bits` against macOS-generated `GOLDEN_AMF_REGRESSOR`. On Linux x86-64 glibc `sin`, row `109` (`2 * x[0] = 0.5274889713882667`) sits `0.4974` ULP from a midpoint, shifting `amf_regressor[8]` (`Target`, row `120`, target `0`) by 1 ULP (`4594865005625030524` vs `4594865005625030525`); all other `116/117` golden tests (including `amf_classifier_golden`) pass to the bit. Left untouched per §1/Rule 5; switching `golden.rs:1748` to `libm::sin(2.0 * x[0])` (or `check`) will make Linux CI green on `617`.
