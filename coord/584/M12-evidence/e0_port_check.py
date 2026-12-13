"""Port check: the transform against statsmodels' own, and the port's stream on
the repo's own test case (tests/test_sarima.py `arma11`, seed 0, 3,000 rows)
against SARIMAX.fit, which the repo's test holds within 0.0071."""

import sys
import warnings

import numpy as np

sys.path.insert(0, sys.argv[1])
import sarima_port as sp  # noqa: E402
from statsmodels.tsa.statespace.sarimax import SARIMAX  # noqa: E402
from statsmodels.tsa.statespace.tools import constrain_stationary_univariate  # noqa: E402

u = np.array([0.3, -1.2, 0.7])
ours, _ = sp.constrain(u, True)
print("transform gap", np.abs(ours - constrain_stationary_univariate(u)).max())

shape = sp.Shape(1, 1, 0, 0, 0)
for seed in range(3):
    y, _ = sp.simulate([0.5], [0.3], [], [], 0, 3000, seed)
    run, opened, tries, _ = sp.stream(shape, y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = SARIMAX(y, order=(1, 0, 1), trend="n").fit(disp=False)
    print(
        f"seed {seed}: opened {opened}, tries {[(n, why) for n, why, _ in tries]}",
        "ours", np.round(run.params(), 4), round(run.sigma2, 4),
        "sarimax", np.round(res.params, 4),
    )
