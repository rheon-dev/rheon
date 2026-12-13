# kalman in units of the noise, one standardized slope, coef_half_life h: the steady-state gain and the
# clock a step in the truth takes to be half learned, at a constant row weight w (noise-free rows, so the
# response is the filter's own). EW-RLS at half-life h forgets at 2^(-1/h) a row whatever the weights' scale.
import numpy as np
def half_time(h, w, n=6000):
    q = (np.log(2)/h)**2; P = 1.0; b = 0.0
    rng = np.random.default_rng(0)
    # settle
    for t in range(n):
        z = rng.choice([-1.0, 1.0]); P += q; s = z*z*P + 1/w; K = P*z/s
        b += K*(1.0*z - z*b); P -= K*z*P
    gain = (P+q)/((P+q)+1/w)
    # step truth 1 -> 2
    for t in range(n):
        z = rng.choice([-1.0, 1.0]); P += q; s = z*z*P + 1/w; K = P*z/s
        b += K*(2.0*z - z*b); P -= K*z*P
        if b >= 1.5: return gain, t+1
for w in (0.01, 1.0, 4.0, 100.0):
    g, t = half_time(50.0, w)
    print(f"weight {w:6}: steady gain {g:.4f} (EW-RLS at h=50: {1-0.5**(1/50):.4f}), rows to half-learn a step: {t} (h = 50)")
