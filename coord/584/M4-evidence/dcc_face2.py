import numpy as np, math, sys
sys.path.insert(0, '.')
from dcc_face import run, fit, corr_stream, CAP
tot=0; blocked=0
for seed in range(8):
    n=8184
    for shift_at in (1500, 3000):
        rho = np.where(np.arange(n)<shift_at, 0.2, 0.7)
        z = corr_stream(rho, 50+seed)
        line=[]
        for tries in (2048, 4096, 8184):
            zz = z[:tries]
            a,b = fit(zz); a=max(a,0.0); b=max(b,0.0)
            if a+b>CAP: b=CAP-a
            f,G,H,J = run(zz,a,b,True); f0=run(zz,0.0,0.0)
            Hi=np.linalg.inv(H); c=np.ones(2)
            seP=math.sqrt(c@Hi@c); P=a+b; lr=2*(f-f0)
            ratio=seP/(1-P); maxse=math.sqrt(max(Hi[0,0],Hi[1,1]))
            ok_other = lr>=13.8155 and maxse<=0.15195 and a>0
            tot+=1
            if ok_other and ratio>2: blocked+=1
            line.append(f"n={tries}: a+b={P:.5f} LR={lr:6.0f} ratio={ratio:5.1f}{' BLOCKED' if ok_other and ratio>2 else ''}")
        print(f"seed {seed} shift@{shift_at} | " + " | ".join(line))
print("tries blocked by the intercept gate alone:", blocked, "of", tot)
