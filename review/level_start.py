"""The level's weight under a known start: how a start's past is read. numpy.
first: the step the start stands before row 0, in units where rows are 1 apart on average."""
import numpy as np, sys
sys.path.insert(0,"/home/user/rheon-work/review")
from models import matched, clocks
rng=np.random.default_rng(3); N,R=1200,400
NM=["2.2.0 (first step)","second step only","u, row 0 in","u, from row 0","true rate"]
def run(cn,hl,first,wn,miss=0.):
    r,ql,qb=matched(hl); a=1-.5**(1/hl); hb=4*hl; b=1-.5**(1/hb); rl=np.log(2)/hl
    S=np.stack([ (np.where(np.arange(N)%5==0,5.,0.) if cn=="five" else clocks(cn,N,rng)) for _ in range(R)],1); S[0]=first
    w=np.ones((N,R)) if wn=="unit" else (np.full((N,R),1000.) if wn=="x1000" else rng.lognormal(-.5,1,(N,R)))
    rv=r if wn!="x1000" else r*1000
    # steady covariance at step 1
    P=np.eye(2);T=np.array([[1,1],[0,1]]);Q=np.array([[ql+qb/3,qb/2],[qb/2,qb]])
    for _ in range(5000):
        M=T@P@T.T+Q;K=M[:,0]/(M[0,0]+r);P=M-np.outer(K,M[0])
    C=np.linalg.cholesky(P); st=C@rng.standard_normal((2,R)); L=st[0]+miss; B=st[1]   # truth about the start, which says 0
    k=len(NM); l=np.zeros((k,R));bb=np.zeros((k,R)); W=np.zeros((k,R)); V=None; u=np.zeros((2,R)); A=np.zeros((2,R))
    x0=np.zeros(R);x1=np.zeros(R);p00,p01,p11=[np.full(R,P[i]) for i in((0,0),(0,1),(1,1))]
    err=np.zeros((N,k+1))
    for t in range(N):
        s=S[t];wt=w[t]; ts=s if t else np.minimum(s,first)
        z=rng.standard_normal((4,R)); db=np.sqrt(qb*s)*z[0]
        L=L+B*s+s*db/2+np.sqrt(qb*s**3/12)*z[1]+np.sqrt(ql*s)*z[2]; B=B+db
        y=L+np.sqrt(rv/wt)*z[3]
        p=l+bb*s; err[t,:k]=((p-L)**2).mean(1)
        lam=np.exp2(-s/hl); lamb=np.exp2(-s/hb); a1=np.maximum(1-lam,1e-300)
        if t==0:
            sat=1/a1; W[:3]=lam*sat+wt; W[3]=wt/a1; W[4]=lam*(1/a)*w.mean()+wt
            A[0]=wt;u[0]=1-lam; W[2]=A[0]/u[0]; u[1]=0;A[1]=0
        else:
            W[0]=lam*W[0]+wt
            if t==1: W[1]=np.where(s>0,lam/a1+wt,W[1]+wt)
            else: W[1]=lam*W[1]+wt
            A[0]=lam*A[0]+wt;u[0]=1-lam*(1-u[0]);W[2]=A[0]/u[0]
            A[1]=lam*A[1]+wt*(1-lam*(1-u[1])>0);u[1]=1-lam*(1-u[1]); W[3]=np.where(u[1]>0,A[1]/np.maximum(u[1],1e-300),W[3]+wt)
            W[4]=lam*W[4]+wt
        g=wt/W; nl=p+g*(y-p)
        if V is None: V=np.where(s>0,s/np.maximum(1-lamb,1e-300),hb/np.log(2))
        V1=lamb*V+s; bb=(lamb*V*bb+nl-l)/V1; V=V1; l=nl
        q00=p00+2*s*p01+s*s*p11+ql*s+qb*s**3/3;q01=p01+s*p11+qb*s*s/2;q11=p11+qb*s
        err[t,k]=((x0+s*x1-L)**2).mean(); x0=x0+s*x1
        F=q00+rv/wt;e=y-x0;x0=x0+q00/F*e;x1=x1+q01/F*e;p00=q00*(1-q00/F);p01=q01*(1-q00/F);p11=q11-q01*q01/F
    f=lambda i,j: np.sqrt(err[i:j].mean(0))
    return [f(1,11),f(11,51),f(51,201),f(201,N)]
print("rms error of the level's forecast over the exact filter's; rows 1-10 | 11-50 | 51-200 | 201-1200"); print(" "*32+"".join(f"{n:>30s}" for n in NM))
for wn in ("unit","logn1","x1000"):
  for hl in (20.,50.):
    for cn,first in (("even",1.),("even",1/3600),("even",60.),("poisson",1.),("poisson",1/3600),("lognormal",1.),("bursty",1.),("five",1.),("five",1/3600)):
        o=run(cn,hl,first,wn)
        print(f"{wn:6s}{hl:4.0f} {cn:10s}{first:9.3g} "+"".join("  "+" ".join(f"{q[i]/q[-1]:6.3f}" for q in o) for i in range(len(NM))),flush=True)
