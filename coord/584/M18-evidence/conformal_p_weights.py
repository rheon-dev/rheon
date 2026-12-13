"""ConformalPRing::p_value_at (conformal_variants.rs @3d174eac1): p = (sum w_i 1{a_i >= a_t} + 1) / (sum w_i + 1).
The test row enters at weight 1 whatever the stream's weights are. On exchangeable scores with every row at
one weight c, the valid p-value is (#{a_i >= a_t} + 1)/(n + 1) for any c."""
import numpy as np
rng=np.random.default_rng(0)
def p_code(ring_a, ring_w, a_t): return (np.sum(ring_w*(ring_a>=a_t))+1.0)/(np.sum(ring_w)+1.0)
def p_own(ring_a, ring_w, a_t, w_t): return (np.sum(ring_w*(ring_a>=a_t))+w_t)/(np.sum(ring_w)+w_t)
n=200; reps=20000
for c in [0.01, 0.1, 1.0, 10.0, 100.0]:
    pc=np.empty(reps); po=np.empty(reps)
    for r in range(reps):
        a=np.abs(rng.standard_normal(n+1)); w=np.full(n,c)
        pc[r]=p_code(a[:n],w,a[n]); po[r]=p_own(a[:n],w,a[n],c)
    print(f"every weight {c:>6}: code  P(p<=0.05)={np.mean(pc<=0.05):.4f} P(p<=0.01)={np.mean(pc<=0.01):.4f} min p={pc.min():.5f} | test row at its own weight  P(p<=0.05)={np.mean(po<=0.05):.4f} P(p<=0.01)={np.mean(po<=0.01):.4f}")
# small window, heavy weights: the smallest p the ring can give
for (n,c) in [(1,100.0),(19,100.0),(19,0.01)]:
    print(f"n={n} rows at weight {c}: the code's smallest p = {1/(n*c+1):.5f}, reached with probability 1/(n+1) = {1/(n+1):.4f}; the valid smallest p = {1/(n+1):.4f}")
