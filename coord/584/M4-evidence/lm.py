import numpy as np
from scipy import stats, special
rng = np.random.default_rng(1)
c = np.sqrt(2/np.pi)
def thresh(n, beta=0.99):
    g = np.sqrt(2*np.log(n))
    cn = g/c - (np.log(np.pi)+np.log(np.log(n)))/(2*c*g)
    sn = 1/(c*g)
    return cn + sn*(-np.log(-np.log(beta)))
# replicate realized default: no lm_window_rows, no decay, unit weights. At row i (0-based) there are i returns before;
# sigma^2 = mean of the i-1 products; n = i. flag if |r_i|/sigma > thresh(n)
reps, N = 200000, 400
r = rng.standard_normal((reps, N))
a = np.abs(r)
prod = a[:,1:]*a[:,:-1]           # prod[:,j] = a_{j+1} a_j, j=0..N-2
cs = np.cumsum(prod, axis=1)
rows = [2,3,4,5,8,10,20,30,50,100,200,399]
anyflag = np.zeros(reps, bool)
perrow = {}
for i in range(2, N):
    m = i-1                      # products before row i
    s2 = cs[:, m-1]/m
    L = a[:, i]/np.sqrt(s2)
    f = L > thresh(i)
    anyflag |= f
    if i in rows: perrow[i]=(f.mean(), 2*stats.norm.sf(c*thresh(i)))
for i in rows: print(i, "products", i-1, "flag rate %.5f"%perrow[i][0], "nominal per-row %.2e"%perrow[i][1], "thr c|L|>%.2f"%(c*thresh(i)))
print("P(any flag in rows 2..399 of a jump-free stream) =", anyflag.mean())
# excluding early rows
for start in [10, 30, 100]:
    af = np.zeros(reps,bool)
    for i in range(start, N):
        m=i-1; s2=cs[:,m-1]/m; af |= a[:,i]/np.sqrt(s2) > thresh(i)
    print("from row", start, ":", af.mean())
