import numpy as np
def sim_info(k, a, b, rho, n, seed, nu=None):
    rng = np.random.default_rng(seed)
    qbar = np.full((k,k), rho); np.fill_diagonal(qbar, 1.0)
    q = qbar.copy()
    dqa = np.zeros((k,k)); dqb = np.zeros((k,k))
    H = np.zeros((2,2)); J = np.zeros((2,2))
    for t in range(n+500):
        d = 1/np.sqrt(np.diag(q)); R = q*np.outer(d,d); np.fill_diagonal(R,1.0)
        L = np.linalg.cholesky(R)
        x = rng.standard_normal(k)
        if nu: x = x*np.sqrt((nu-2)/rng.chisquare(nu))
        z = L@x
        if t>=500:
            Rinv = np.linalg.inv(R); u = Rinv@z
            Xs=[]; g=[]
            for dq in (dqa,dqb):
                dR = dq*np.outer(d,d) - 0.5*R*(np.diag(dq)/np.diag(q))[:,None] - 0.5*R*(np.diag(dq)/np.diag(q))[None,:]
                np.fill_diagonal(dR,0.0)
                X = Rinv@dR; Xs.append(X); g.append(0.5*(u@dR@u - np.trace(X)))
            g=np.array(g)
            for i in range(2):
                for j in range(2):
                    H[i,j]+=0.5*np.trace(Xs[i]@Xs[j])
            J += np.outer(g,g)
        zz = np.outer(z,z)
        dqa, dqb = zz - qbar + b*dqa, q - qbar + b*dqb
        q = (1-a-b)*qbar + a*zz + b*q
    return H/n, J/n
c = np.array([1.0,1.0])
def cap_rows(k, margins=False):
    stage = 32*k*k+96
    rest = stage+32 + (168*k if margins else 0)
    return (262144-rest)//(8*(k+2))
print("k a b P | SE1(P) per sqrt-row | rows for SE(P)<=2(1-P) [Fisher] | rows for BW adaptive gates | cap rows (no margins / margins)")
for k in (2,3,10):
    for (a,b) in ((0.05,0.90),(0.04,0.95),(0.02,0.975),(0.01,0.988),(0.02,0.979)):
        for nu in (None, 5.0):
            Hb,Jb = sim_info(k,a,b,0.5, 6000 if k<10 else 3000, 7, nu)
            Hi = np.linalg.inv(Hb)
            P=a+b
            varF = c@Hi@c; varS = c@Hi@Jb@Hi@c
            n_f = varF/(2*(1-P))**2
            # adaptive: max(F,S) for: max_se<=0.076 ; SE(a)/a<=0.608 ; SE(P)/(1-P)<=2
            vmax = lambda v: max(v@Hi@v, v@Hi@Jb@Hi@v)
            e0=np.array([1.,0.]); e1=np.array([0.,1.])
            n_bw = max(vmax(c)/(2*(1-P))**2, vmax(e0)/(0.608*a)**2, max(vmax(e0),vmax(e1))/0.0759757**2)
            print(k,a,b,round(P,4),"t5" if nu else "N ", "| %.3f"%np.sqrt(varF), "| %7.0f"%n_f, "| %7.0f"%n_bw, "|", cap_rows(k), cap_rows(k,True))
