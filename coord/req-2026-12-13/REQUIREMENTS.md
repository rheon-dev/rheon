# Requirements from the user, 2026-12-13 (pasted; "Add the following requirements to be researched")

## 2. Core Primitives

### 2.1 `KeyedPool` (Keyed Estimator Container with TTL & Eviction)
* **Purpose:** Manage high-cardinality, churning entity universes (e.g., prediction-market contracts, transit vehicles, IoT sensors) in Rust without per-tick Python dictionary/FFI overhead.
* **Functional Requirements:**
  * Generic container mapping `entity_id` (string/int) to any `rheon` estimator instance via a factory/config.
  * Support `update(key, timestamp, value)` with automatic lazy initialization on first sight.
  * Support explicit eviction via `evict(key)` (e.g., on contract resolution/settlement).
  * Support timestamp-driven TTL eviction (lazy eviction on access plus optional periodic sweep `evict_expired(current_ts, ttl)`).
  * Expose warm-up gating (e.g., `min_observations`) so newly created entities update internal state immediately but can be excluded from snapshots/aggregations until warmed up.
  * Expose zero-copy or lightweight snapshot export of active, warmed-up entity states as a Polars DataFrame.

### 2.2 Continuous-Time Arrival Intensity (Decaying Point-Process Rate)
* **Purpose:** Measure event cadence and burstiness on irregularly spaced streams.
* **Functional Requirements:**
  * Compute O(1) exponentially decaying intensity: lambda(t_i) = lambda(t_{i-1}) e^{-alpha (t_i - t_{i-1})} + 1, parameterized by half-life tau_1/2 (alpha = ln(2)/tau_1/2).
  * Support querying decayed intensity at an arbitrary query timestamp t >= t_last without mutating state.
  * Support a dual-horizon burstiness ratio (lambda_fast / lambda_slow) with configurable floor/epsilon to prevent division-by-zero on dormant streams.
  * Handle identical timestamps (dt = 0) safely and reject or flag out-of-order timestamps per library convention.

### 2.3 Incremental Cross-Sectional Aggregators
* **Purpose:** Track universe-wide macro regimes (e.g., mean volatility, dispersion, fraction of entities in alert) across active entities in a `KeyedPool` in O(1) per update, avoiding O(N) full-pool scans.
* **Functional Requirements:**
  * Maintain running cross-sectional count, mean, variance, and min/max (or streaming quantile sketch) over the current scalar outputs of active, warmed-up keys in a `KeyedPool`.
  * Update in O(1) whenever a key transitions x_old -> x_new, enters the warmed-up set, or is evicted.
  * Guard against floating-point cancellation/drift on long-running add/remove variance updates (e.g., compensated summation or periodic exact recalibration every M evictions).
  * Output a scalar stream that can be piped directly into a top-level `rheon` CUSUM or EWMA estimator.

### 2.4 Vectorized Multi-Anchor RLS (for O(N k) Factor Clustering)
* **Purpose:** Provide an O(N k) alternative to O(N^2) pairwise covariance by projecting churning entities onto k persistent external anchor streams.
* **Functional Requirements:**
  * Support regressing each entity in a `KeyedPool` against a shared vector of k persistent anchor values (e.g., k in [1, 20]) using exponentially weighted Recursive Least Squares (RLS) with forgetting factor lambda.
  * Handle asynchronous updates between anchors and target entities (using last-observed or time-decayed anchor states).
  * Emit each active entity's current factor-loading vector beta_i in R^k and residual variance on demand or in Polars snapshot exports.

### 2.5 Time-Decaying Online K-Means (Micro-Clusters)
* **Purpose:** Assign entities to behavioral clusters (e.g., dormant, steady discovery, shock) from fixed-length feature vectors in bounded memory.
* **Functional Requirements:**
  * Accept fixed-length numeric feature vectors x in R^d with timestamps.
  * Maintain k centroids with exponential forgetting on centroid weights so cluster centers adapt to non-stationary regimes.
  * Return (cluster_id, distance_to_centroid) on each update, allowing distance to serve as a multivariate anomaly score.
  * Support optional online feature standardization (running mean/variance per dimension) before distance calculation.
