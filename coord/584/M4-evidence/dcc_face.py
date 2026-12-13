import numpy as np, math
from scipy.optimize import minimize
CAP = 1-1e-4
def run(z, a, b, want_info=False):
    n = len(z)
    q11b = float(np.mean(z[:,0]**2)); q22b = float(np.mean(z[:,1]**2)); q12b = float(np.mean(z[:,0]*z[:,1]))
    q11,q12,q22 = q11b,q12b,q22b
    d = [[0.0]*3 for _ in range(2)]  # dq/da, dq/db for (11,12,22)
    f = 0.0; H = np.zeros((2,2)); J=np.zeros((2,2)); G=np.zeros(2)
    c0 = 1-a-b
    for t in range(n):
        z1,z2 = z[t]
        s = math.sqrt(q11*q22); rho = q12/s
        om = 1-rho*rho
        if not (om>0): return (-1e300,)*4 if want_info else -1e300
        f += -0.5*(math.log(om) + (z1*z1 - 2*rho*z1*z2 + z2*z2)/om)
        if want_info:
            dr = [dd[1]/s - 0.5*rho*(dd[0]/q11 + dd[2]/q22) for dd in d]
            # dl/drho = rho/om + (z1 z2)/om - rho (z1^2 -2 rho z1 z2 + z2^2)/om^2
            dl = rho/om + z1*z2/om - rho*(z1*z1 - 2*rho*z1*z2 + z2*z2)/om**2
            info = (1+rho*rho)/om**2
            g = np.array([dl*dr[0], dl*dr[1]])
            G += g; J += np.outer(g,g); H += info*np.outer(dr,dr)
            zz = (z1*z1, z1*z2, z2*z2); qb=(q11b,q12b,q22b); qq=(q11,q12,q22)
            d = [[zz[i]-qb[i]+b*d[0][i] for i in range(3)], [qq[i]-qb[i]+b*d[1][i] for i in range(3)]]
        q11,q12,q22 = c0*q11b + a*z1*z1 + b*q11, c0*q12b + a*z1*z2 + b*q12, c0*q22b + a*z2*z2 + b*q22
    return (f,G,H,J) if want_info else f
def fit(z):
    best=None
    for a in (0.01,0.03,0.06):
        for b in (0.85,0.93,0.97):
            if a+b>CAP: b=CAP-a
            v=run(z,a,b)
            if best is None or v>best[0]: best=(v,a,b)
    res = minimize(lambda th: -run(z,th[0],th[1]), [best[1],best[2]], method="SLSQP",
                   bounds=[(0,1),(0,1)], constraints=[{"type":"ineq","fun":lambda th: CAP-th[0]-th[1]}], options={"ftol":1e-12,"maxiter":300})
    return res.x
def report(name, z):
    a,b = fit(z)
    a=max(a,0.0); b=max(b,0.0)
    if a+b>CAP: b=CAP-a
    f,G,H,J = run(z,a,b,True)
    f0 = run(z,0.0,0.0)
    Hi = np.linalg.inv(H); c=np.ones(2)
    seP = math.sqrt(c@Hi@c); seS = math.sqrt(max(c@Hi@c, c@Hi@J@Hi@c))
    P=a+b
    print(f"{name}: n={len(z)} a={a:.4f} b={b:.4f} 1-P={1-P:.2e} LR={2*(f-f0):.1f} SE(P)={seP:.2e} "
          f"SE(P)/(1-P)={seP/(1-P):.1f} (cut 2) BW={seS/(1-P):.1f}  max SE={math.sqrt(max(Hi[0,0],Hi[1,1])):.3f}")
def corr_stream(rho_path, seed):
    rng=np.random.default_rng(seed); n=len(rho_path)
    x=rng.standard_normal(n); y=rng.standard_normal(n)
    return np.column_stack([x, rho_path*x+np.sqrt(1-rho_path**2)*y])
if __name__ == "__main__":
  for n in (2000, 4000, 8000):
      for seed in (1,2,3):
          # A: one level shift in correlation, 0.2 -> 0.7 at the midpoint
          rho = np.where(np.arange(n)<n//2, 0.2, 0.7)
          report(f"shift seed {seed}", corr_stream(rho, seed))
  for n in (4000, 8000):
      for seed in (1,2,3):
          # B: correlation a slow random walk in Fisher-z (integrated)
          rng=np.random.default_rng(100+seed)
          zf = np.cumsum(rng.standard_normal(n))*0.02 + 0.5
          report(f"rw seed {seed}", corr_stream(np.tanh(zf), seed))
