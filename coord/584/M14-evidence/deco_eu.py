"""M14: deco's row estimate u. Exact E[u] under an equicorrelated Gaussian row
(and, since u is unchanged by a common scale on the row, under any elliptical
row with that correlation, a multivariate t included), against the numbers the
docstring and the Rust test state."""
import numpy as np
from scipy import integrate, stats

def eu(n, rho):
    # S1^2/n = lam1 * X, X ~ chi2_1 ; S2 - S1^2/n = (1-rho) * Y, Y ~ chi2_{n-1}
    # B = X/(X+Y) ~ Beta(1/2, (n-1)/2); u = n/(n-1) * a/(a+b) - 1/(n-1)
    lam1 = 1 + (n - 1) * rho
    f = lambda b: lam1 * b / (lam1 * b + (1 - rho) * (1 - b)) * stats.beta.pdf(b, 0.5, (n - 1) / 2)
    val, _ = integrate.quad(f, 0, 1, limit=400)
    return n / (n - 1) * val - 1 / (n - 1)

for n, rho, stated in [(2, .3, .1535), (2, .6, .3333), (5, .6, .3765), (5, .9, .6548), (20, .3, .2131), (20, .6, .4003)]:
    print(f"n={n:3d} rho={rho}: E[u]={eu(n, rho):.4f}  stated {stated}")
print("wide row, rho=0.6:", [round(eu(n, .6), 4) for n in (50, 200, 1000)], " (docstring: about 0.41)")
print("near zero: E[u]/rho at rho=0.01:", [round(eu(n, .01) / .01, 4) for n in (2, 5, 20)], " n/(n+2):", [round(n/(n+2), 4) for n in (2, 5, 20)])
