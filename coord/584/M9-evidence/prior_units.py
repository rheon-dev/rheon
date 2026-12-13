"""M9: prior_weight under standardize=False is added as tau*I to W*S, so its pull on a slope
depends on the feature's units. Longhand of prior.rs's unstandardized system (the docstring's
'sum-scale normal equations'), one feature, an intercept, the intercept pooled."""
import numpy as np
rng = np.random.default_rng(1)
tau, n = 50.0, 1000
for sd in (1.0, 0.1, 0.01):
    x = sd * rng.standard_normal(n)
    b_child, b_parent = 2.0 / sd, 1.0 / sd          # the same two fits in the feature's own units
    y = 0.5 + b_child * x + 0.3 * rng.standard_normal(n)
    Z = np.column_stack([np.ones(n), x])
    H = Z.T @ Z + tau * np.eye(2)
    beta = np.linalg.solve(H, Z.T @ y + tau * np.array([0.5, b_parent]))
    # the standardized path's pooling (centred, scaled): tau on s*beta and on the level at the mean
    m, s = x.mean(), x.std()
    Zt = np.column_stack([np.ones(n), (x - m) / s])
    g = np.linalg.solve(Zt.T @ Zt + tau * np.eye(2), Zt.T @ y + tau * np.array([0.5 + m * b_parent, s * b_parent]))
    print(f"feature sd {sd:5.2f}: share of the way from the parent's slope to the child's after {n} rows, "
          f"standardize=False {(beta[1]-b_parent)/(b_child-b_parent):.3f}, standardize=True {(g[1]/s-b_parent)/(b_child-b_parent):.3f}"
          f"  (W/(W+tau) = {n/(n+tau):.3f})")
