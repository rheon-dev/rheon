import math, numpy as np
np.seterr(all="ignore")
src = open("/Users/hgilde/dev/polars-online/.claude/coord/584/M7-evidence/bandit_port.py").read().split("# Scenario")[0]
exec(src)
h = 25.0; lam = 0.5 ** (1 / h); root = math.sqrt(lam)
for alpha in (1.0, 2.0):
    rng = np.random.default_rng(0)
    arms = [Arm(2, 1.0), Arm(2, 1.0)]
    nan_rows = []; rec_b = 0; zero_from = None
    for t in range(56000):
        x = rng.standard_normal(); z = np.array([1.0, x])
        sc = linucb(arms, z, alpha)
        if sc is None: nan_rows.append(t)
        elif t >= 300 and sc[1] > sc[0]: rec_b += 1
        if zero_from is None and arms[1].width(z) == 0.0: zero_from = t
        for a in arms: a.scale(root)
        arm = (t % 2) if t < 200 else 0
        r = (1.0 if arm == 0 else 0.5) + 0.1 * rng.standard_normal()
        arms[arm].fold(z, r); arms[arm].solve_beta()
    print(f"alpha {alpha}: null rows {len(nan_rows)} ({nan_rows[0]}..{nan_rows[-1]}); bonus exactly 0 from row {zero_from}; b recommended on {rec_b} of rows 300..{nan_rows[0]-1}; R_b00 at end {arms[1].R[0,0]!r}, beta_b {arms[1].beta}")
# one gap past the underflow: lam = 0
arms = [Arm(2, 1.0), Arm(2, 1.0)]
rng = np.random.default_rng(1)
for t in range(50):
    x = rng.standard_normal(); z = np.array([1.0, x]); a = t % 2
    for arm in arms: arm.scale(root)
    arms[a].fold(z, 1.0 + a + 0.1 * rng.standard_normal()); arms[a].solve_beta()
for arm in arms: arm.scale(0.0)
z = np.array([1.0, 0.3]); print("after a gap with lam=0: scores", linucb(arms, z, 1.0), "(a fresh model:", linucb([Arm(2,1.0),Arm(2,1.0)], z, 1.0), ")")
arms[0].fold(np.array([1.0, 2.0]), 5.0); arms[0].solve_beta()
for zq in ([1.0, 2.0], [1.0, -40.0]):
    zq = np.array(zq); print("  after one row on arm a at x=2, query x=%g: mean %.3f width %.3f" % (zq[1], arms[0].beta @ zq, arms[0].width(zq)))
