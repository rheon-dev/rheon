import math, numpy as np
np.seterr(all="ignore")
src = open("/Users/hgilde/dev/polars-online/.claude/coord/584/M7-evidence/bandit_port.py").read().split("# Scenario")[0]
exec(src)
h = 25.0; lam = 0.5 ** (1 / h); root = math.sqrt(lam)
for alpha in (1.0, 2.0):
    rng = np.random.default_rng(0)
    arms = [Arm(2, 1.0), Arm(2, 1.0)]
    rec = {"300-999": [0, 0], "1000-51000": [0, 0], "51700-55999": [0, 0]}
    for t in range(56000):
        x = rng.standard_normal(); z = np.array([1.0, x])
        sc = linucb(arms, z, alpha)
        key = "300-999" if 300 <= t < 1000 else "1000-51000" if 1000 <= t <= 51000 else "51700-55999" if t >= 51700 else None
        if key and sc is not None:
            rec[key][0] += sc[1] > sc[0]; rec[key][1] += 1
        for a in arms: a.scale(root)
        arm = (t % 2) if t < 200 else 0
        r = (1.0 if arm == 0 else 0.5) + 0.1 * rng.standard_normal()
        arms[arm].fold(z, r); arms[arm].solve_beta()
    print(alpha, {k: f"{v[0]}/{v[1]}" for k, v in rec.items()})
