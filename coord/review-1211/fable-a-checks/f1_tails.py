"""F1 limit: a fresh row's leverage x'(X'X)^-1 x under heavy-tailed features, against k/(n-k-1)."""
import numpy as np
rng=np.random.default_rng(2)
k=10
for dist in ("gauss","t3","t5","lognormal"):
    for n in (21,31,61):
        out=[]
        for _ in range(4000):
            if dist=="gauss": X=rng.standard_normal((n+1,k))
            elif dist=="t3": X=rng.standard_t(3,(n+1,k))/np.sqrt(3)
            elif dist=="t5": X=rng.standard_t(5,(n+1,k))/np.sqrt(5/3)
            else: X=(np.exp(rng.standard_normal((n+1,k)))-np.exp(.5))/np.sqrt((np.e-1)*np.e)
            A=X[:n].T@X[:n]; x=X[n]; out.append(x@np.linalg.solve(A,x))
        out=np.array(out)
        print(f"{dist:9s} n={n}: mean {out.mean():.3f} median {np.median(out):.3f}  k/(n-k-1)={k/(n-k-1):.3f}  k/n={k/n:.3f}")
