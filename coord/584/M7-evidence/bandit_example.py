import math, numpy as np
np.seterr(all="ignore")
src = open("/Users/hgilde/dev/polars-online/.claude/coord/584/M7-evidence/bandit_port.py").read().split("# Scenario")[0]
exec(src)
lam = 0.5 ** (1 / 50.0); root = math.sqrt(lam)
arms = [Arm(2, 1.0), Arm(2, 1.0)]
xs = [1.0, -1.0, 1.0, -1.0, 1.0, -1.0]; logged = [0, 1, 0, 1, 0, 1]
for t, (x, a) in enumerate(zip(xs, logged)):
    z = np.array([1.0, x]); sc = linucb(arms, z, 1.0)
    print(t, [repr(float(s)) for s in sc], "rec", "ab"[int(sc[1] > sc[0])], "diff", sc[1] - sc[0])
    if t > 0:
        for arm in arms: arm.scale(root)
    arms[a].fold(z, 1.0); arms[a].solve_beta()
