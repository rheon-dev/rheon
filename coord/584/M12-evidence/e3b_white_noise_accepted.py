"""What the gate accepts on white noise under order=(1,0,1) (e3 (a)): the
accepted parameters, their standard errors, and the one-step error after."""
import sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import sarima_port as sp
np.set_printoptions(precision=4, suppress=True)
for seed in range(5):
    y = np.random.default_rng(seed).standard_normal(14530)
    run, opened, tries, preds = sp.stream(sp.Shape(1, 1, 0, 0, 0), y)
    n, why, info = tries[-1]
    print(f"seed {seed}: opened {opened}: par {info['par']} se {np.round(info['se'],4)} rel {info['rel']:.3f}; "
          f"end par {run.params()}")
