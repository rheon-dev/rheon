"""How often a default one-feature bocpd passes its default 256 KiB run cap on
a stationary N(0,1) stream of 8,000 rows: 24 seeds, with the prior the first
three rows set. Uses bocpd_runs.run."""
import importlib.util, sys, numpy as np
spec = importlib.util.spec_from_file_location("b", sys.argv[1]); b = importlib.util.module_from_spec(spec)
sys.argv = sys.argv[:1]
src = open(spec.origin).read().split("\nfor d, rows in")[0]
exec(compile(src, spec.origin, "exec"), b.__dict__)
over = 0
for seed in range(24):
    X = np.random.default_rng(seed).standard_normal((3, 1))
    per_run, cap_runs, first_over, out = b.run(1, 8000, seed)
    over += first_over is not None
    print(f"seed {seed}: prior mean {X.mean():+.3f} var {X.var(ddof=1):.3f}; first row past the cap {first_over}; runs at 2000/5000/8000: {out[2000]}/{out[5000]}/{out[8000]}")
    sys.stdout.flush()
print(f"{over} of 24 streams pass the cap within 8,000 rows")
