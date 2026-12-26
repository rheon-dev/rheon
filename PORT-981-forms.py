"""The two forms that never subtract a wild row, beside the port's: one feature, one target."""
import math, sys
from collections import deque
from port981 import EPS, HALFD, clamp, feat_subtract, rfloor
class Agg:
    """mean-form moments of (x, y): w, mx, my, vx, vy, c, rows; Welford with the port's compensated means."""
    __slots__=("w","mx","my","lx","ly","vx","vy","c","n")
    def __init__(s): s.w=s.mx=s.my=s.lx=s.ly=s.vx=s.vy=s.c=0.0; s.n=0
    def copy(s):
        o=Agg()
        for a in Agg.__slots__: setattr(o,a,getattr(s,a))
        return o
    def learn(s,x,y,w):
        wn=s.w+w; a,b=s.w/wn,w/wn; dx=(x-s.mx)-s.lx; dy=(y-s.my)-s.ly
        ab=a*b; s.vx=a*s.vx+ab*dx*dx; s.vy=a*s.vy+ab*dy*dy; s.c=a*s.c+ab*dx*dy
        if s.n==0: s.mx,s.my,s.lx,s.ly=x,y,0.0,0.0
        else:
            for m,l,d in (("mx","lx",dx),("my","ly",dy)):
                hi=getattr(s,m); lo=getattr(s,l)+b*d; t=hi+lo; setattr(s,m,t); setattr(s,l,lo-(t-hi) if abs(hi)>=abs(lo) else hi-(t-lo))
        s.w=wn; s.n+=1
    def pool(s,o):
        if o.n==0: return s.copy()
        if s.n==0: return o.copy()
        r=Agg(); r.w=s.w+o.w; a,b=s.w/r.w,o.w/r.w; dx=(o.mx-s.mx)+(o.lx-s.lx); dy=(o.my-s.my)+(o.ly-s.ly); ab=a*b
        r.vx=a*s.vx+b*o.vx+ab*dx*dx; r.vy=a*s.vy+b*o.vy+ab*dy*dy; r.c=a*s.c+b*o.c+ab*dx*dy
        r.mx=s.mx+(s.lx+b*dx); r.my=s.my+(s.ly+b*dy); r.n=s.n+o.n; return r
    def less(s,o):
        """the rows of s after the snapshot o of the same origin"""
        r=Agg()
        if o.n==0: return s.copy()
        w=s.w-o.w; r.n=s.n-o.n
        if r.n<=0 or w<=1e-12*s.w: r.n=0; return r
        ra,g=o.w/w,s.w/w; dx=(o.mx-s.mx)+(o.lx-s.lx); dy=(o.my-s.my)+(o.ly-s.ly)
        r.w=w; r.vx=clamp(g*s.vx-ra*o.vx-ra*g*dx*dx); r.vy=clamp(g*s.vy-ra*o.vy-ra*g*dy*dy); r.c=g*s.c-ra*o.c-ra*g*dx*dy
        if r.vx<=rfloor(g*s.vx+ra*o.vx): r.vx=0.0
        if r.vy<=rfloor(g*s.vy+ra*o.vy): r.vy=0.0
        if r.vx==0.0 or r.vy==0.0: r.c=0.0
        r.mx=s.mx-ra*dx; r.my=s.my-ra*dy; return r
class TwoStacks:
    """front: suffix sums, slot i the rows from i to the last flip; back: rows since it, and their sums."""
    name="two stacks"
    def __init__(s,n): s.n=n; s.front=deque(); s.rows=deque(); s.back=Agg(); s.flips=0; s.maxslots=0; s.maxrows=0; s.segs=0
    def step(s,x,y,w):
        while len(s.front)+len(s.rows)>=s.n:
            if not s.front:
                acc=Agg()
                for r in reversed(s.rows): acc.learn(*r); s.front.appendleft(acc.copy())
                s.rows.clear(); s.back=Agg(); s.flips+=1
            s.front.popleft()
        v=(s.front[0] if s.front else Agg()).pool(s.back)
        s.rows.append((x,y,w)); s.back.learn(x,y,w)
        s.maxslots=max(s.maxslots,len(s.front)); s.maxrows=max(s.maxrows,len(s.rows)); return v
class Segments:
    """a ring of snapshots over segments of their own origin. rule 'open': a segment opens at a row 2^13 deviations
    of the window off its mean (the review's words). 'apart': such a row, against the window's rows that are not such, stands alone."""
    def __init__(s,n,rule): s.n=n; s.rule=rule; s.name="segments, "+rule; s.ring=deque(); s.seg=[[Agg(),False]]; s.segs=1; s.flips=0
    def view(s,plain=False):
        out=Agg()
        if not s.ring: 
            for g,wild in s.seg:
                if not(plain and wild): out=out.pool(g)
            return out
        gi,snap=s.ring[0]
        for i in range(s.seg.index(gi),len(s.seg)):
            g,wild=s.seg[i]
            if plain and wild: continue
            out=out.pool(g.less(snap) if s.seg[i] is gi else g)
        return out
    def step(s,x,y,w):
        while len(s.ring)>=s.n: 
            s.ring.popleft()
            while s.ring and s.seg[0] is not s.ring[0][0]: s.seg.pop(0)
        v=s.view() if s.ring else Agg()
        ref=v if s.rule=="open" else s.view(True)
        if s.rule=="apart" and ref.n==0: ref=v
        wild=ref.n>=2 and ((x-ref.mx)**2>HALFD*ref.vx or (y-ref.my)**2>HALFD*ref.vy)
        if wild or (s.rule=="apart" and s.seg[-1][1]): s.seg.append([Agg(),wild and s.rule=="apart"])
        s.ring.append((s.seg[-1],s.seg[-1][0].copy())); s.seg[-1][0].learn(x,y,w); s.segs=max(s.segs,len(s.seg)); return v
