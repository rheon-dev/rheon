"""The coded softmax rule on a root-only model with every tree stepping at once (the population map):
z <- z - G/(h' + lambda), G = p - pi, h' = step_hessian(p(1-p), margin, lambda, trees=2).
Does the mean log-loss fall, and does z settle? Against the rule whose keep-condition is the joint one (h + lambda >= c)."""
import numpy as np
from scipy.special import logsumexp
def c(m):
    m = abs(m); return np.tanh(m/2)/(2*m) if m > 1e-9 else 0.25
def margins(z):
    return np.array([z[k]-logsumexp(np.delete(z, k)) for k in range(len(z))])
def step_h(h, m, lam, trees, keep):   # keep = 0.5 as coded; keep = trees/2 for the joint condition
    cm = c(m)
    if h+lam >= keep*cm: return h
    return trees*cm-lam
def run(pi, z0, lam, keep, n=400):
    z = np.array(z0, float); pi = np.array(pi, float)
    loss = lambda z: logsumexp(z)-pi@z
    hist = [loss(z)]; rises = 0; worst = 0.0
    for i in range(n):
        p = np.exp(z-logsumexp(z)); m = margins(z)
        h = np.array([step_h(p[k]*(1-p[k]), m[k], lam, 2.0, keep) for k in range(len(z))])
        v = -(p-pi)/(h+lam+5e-324)
        z = z+v; l = loss(z)
        if l > hist[-1]+1e-12: rises += 1; worst = max(worst, l-hist[-1])
        hist.append(l)
    opt = -(pi[pi > 0]@np.log(pi[pi > 0]))
    tail = np.array(hist[-40:])
    return hist[-1]-opt, rises, worst, tail.max()-tail.min()
if __name__ == "__main__":
    cases = [("two classes of three, even", [.5,.5,0], [0.3,-0.3,0]),
             ("two of three, even, start certain", [.5,.5,0], [40,0,0]),
             ("two of three, 70/30", [.7,.3,0], [1,0,0]),
             ("two of three, 70/30, start certain of the absent", [.7,.3,0], [0,0,40]),
             ("three, 50/30/20", [.5,.3,.2], [2,-1,0]),
             ("three, 90/9/1", [.9,.09,.01], [0,0,0]),
             ("three, 98/1/1", [.98,.01,.01], [0,0,0]),
             ("six, uneven", [.4,.3,.15,.1,.04,.01], [0,0,0,0,0,0]),
             ("three, pure, start certain of another", [1,0,0], [0,40,0]),
             ("three, 99.9/0.1/0", [.999,.001,0], [0,0,0])]
    for lam in (0.0, 1e-6, 0.01, 0.04, 0.05, 0.1):
        print(f"\nlambda_value {lam}:  excess loss at the end | attempts that raised the loss (largest rise) | swing of the last 40   [as coded]  ||  [keep while h+lambda >= c]")
        for name, pi, z0 in cases:
            a = run(pi, z0, lam, 0.5); b = run(pi, z0, lam, 1.0)
            f = lambda r: f"{r[0]:9.2e} | {r[1]:3d} ({r[2]:.1e}) | {r[3]:.1e}"
            print(f"  {name:48s} {f(a)}  ||  {f(b)}")
