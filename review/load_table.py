"""Loaded from 2.2.0 against this build never stopped, 48 states a line: median / ninth decile / largest by clock since the load."""
import sys; sys.path.insert(0,"./sim")
import numpy as np; from models import *; from lib import call
hl=50.;r,ql,qb=matched(hl);n1=2000;N=n1+2600;K=8
print("clock weights | (0,200] | (200,600] | (600,1000] | >1000 | rms/kf (0,200]: 2.2.0 on, loaded, never | first |new-2.2.0| | null/nan")
for cn,wn in (("even","unit"),("even","logn1"),("even","logn2"),("uniform","unit"),("lognormal","unit"),("poisson","unit"),("poisson","logn1"),("poisson_int","unit"),("poisson_int","logn1")):
  D=[];rr=[];f0=0.;bad=0
  for seed in range(6):
    rng=np.random.default_rng([len(cn),len(wn),seed,21]);s=clocks(cn,N,rng)
    w=np.ones(N) if wn=="unit" else rng.lognormal(0,float(wn[-1]),N)
    l,b,y=llt_paths(s,K,r,ql,qb,rng,w=w);t=np.cumsum(s);kw={"half_life":hl};st=f"tmp/t{seed}.state"
    call("rel","run",t[:n1],y[:n1],w=w[:n1],kw=dict(kw),state_out=st)
    rel=call("rel","run",t[n1:],y[n1:],w=w[n1:],kw=dict(kw),state_in=st)["pred"]
    new=call("new","run",t[n1:],y[n1:],w=w[n1:],kw=dict(kw),state_in=st)["pred"]
    nev=call("new","run",t,y,w=w,kw=dict(kw))["pred"][n1:]
    f0=max(f0,abs(new[0]-rel[0]).max());bad+=int((~np.isfinite(new)).sum())
    tt=t[n1:]-t[n1-1];d=abs(new-nev)/np.sqrt(r)
    D.append([[d[(tt>a)&(tt<=b_)].max(0) if ((tt>a)&(tt<=b_)).any() else np.full(K,np.nan) for a,b_ in((0,200),(200,600),(600,1000),(1000,1e9))]])
    m=tt<=200;lv=l[n1:];kp=kf(s,y,r,ql,qb,w=w)[n1:]
    rr.append([np.sqrt(np.mean((p[m]-lv[m])**2)/np.mean((kp[m]-lv[m])**2)) for p in(rel,new,nev)])
  D=np.concatenate(D);q=lambda i:" / ".join(f"{v:.2g}" for v in(np.nanmedian(D[:,i]),np.nanquantile(D[:,i],.9),np.nanmax(D[:,i])))
  print(cn,wn,"|"," | ".join(q(i) for i in range(4)),"|",np.round(np.median(rr,0),2),"|",f0,"|",bad,flush=True)
