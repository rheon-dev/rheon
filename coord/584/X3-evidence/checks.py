M=1<<64
def wrap(x): return x % M
CAP=256*1024
# wraps (release build has no overflow-checks): spec passes when wrapped bytes <= cap
print("expectile window_rows n: 25n (k=1,m=1: 8(k+m+1)+m=25):", [ (n, wrap(25*n)) for n in (737869762948382065,)])
print("realized window_rows 2^61, 1 target: row bytes 16+56 =72 ->", wrap(72*(1<<61)))
print("isotonic window_rows 2^58, 1 target: row 16+8+40=64 ->", wrap(64*(1<<58)))
print("garch warm_rows 2^60 (q=0): 16*rows ->", wrap(16*(1<<60)))
print("dcc warm_rows 2^61, 2 targets: 8(p+2)=32 ->", wrap(32*(1<<61)))
print("power_variation window_rows 2^60, entry 32: 48*rows ->", wrap(48*(1<<60)))
print("stl 8w, w=2^61 ->", wrap(8*(1<<61)+24))
m=1<<62
start_rows = (5*m) % M  # usize wrap
print("holt m=2^62: start_rows wraps to", start_rows, "held bytes", wrap(start_rows*36), "16m", wrap(16*m))
# bocpd runs admitted by the default cap
for name,f in (("diag",lambda d:8*(3+3*d)),("full",lambda d:8*(3+2*d+d*d))):
    print("bocpd",name,{d: CAP//f(d) for d in (1,2,5,10,20,40,100,127,128)})
print("bocpd max_run 10000 diag bytes d=1,5,20:", [10000*8*(3+3*d) for d in (1,5,20)])
# ew_cov lags
k=100
print("ew_cov lags=[2^20] k=100 ring bytes:", (1<<20)*(8*k+24), "MiB", (1<<20)*(8*k+24)/2**20)
print("ew_cov 2^20 lags k=100 c bytes GiB:", (1<<20)*k*k*8/2**30)
# rcov strides
print("rcov noise_stride=iv_stride=2^20,k=100: GiB", 2*(3*(1<<20)*k*8+8*(1<<20))/2**30)
# hmm K=1024 d=50 full
K,d=1024,50
print("hmm K=1024,d=50: a+pi+joint MiB", 3*8*K*K/2**20, "states MiB", K*8*(d*(d+1)//2+2*d)/2**20)
# held rows: embargo 5d of 1s ticks, k=20, m=1, 1 instance
k,m=20,1
row = 2*32 + 3*8 + (8*k+24) + (16*m+24) + 8 + 24 + 8*m  # stamps, d_clock/d_fresh/w, xs, ys, flags, score_pred vec
print("held row bytes ~", row, "; 5 days of 1s ticks:", 5*86400*row/2**20, "MiB a group")
# with_windows ewm queue 104 B a row
print("ewm window queue rows at 256KiB:", CAP//104, CAP//152)
# cross default
for cols in (1,5,10,30): print("cross rows a stamp at",cols,"cols:", CAP//(8*(cols+1)))
T=1<<30
print("T/g =", T//CAP, "; ceiling/g =", (64<<20)//CAP, "; T/ceiling =", T//(64<<20))
for cols in (10,30): print("cross rows a stamp under T at",cols,"cols:", T//(8*(cols+1)))
# rcf default
print("rcf groups under T at 4 features:", T//1075688, " at 1:", T//578024)
# ljung-box scratch
print("ljung_box_lags 1e5 scratch GiB:", (1e5)**2*8/2**30)
# robust se lags 2^20 k=10
dd=11; L=1<<20
print("sandwich L=2^20 d=11 GiB:", 8*(2*dd*dd+L*(dd*dd+dd))/2**30)
# resid quantile sketch
print("EwQuantile max buckets ~130944 -> MiB", 130944*8/2**20)
