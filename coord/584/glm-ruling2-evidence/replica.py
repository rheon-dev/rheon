"""A numpy replica of glm's Gamma / inverse-link path at fix-584-B1 4179d40ac (crates/rheon-core/src/glm.rs):
the adaptive refit's checks (refit_fit, the leverage rules of run_refit, the installed fit), learn_scales,
and prox_learn in both forms (pull="pooled": fbc5dd27a; pull="quadratic": its parent). Default spec: R = 1,
fit_intercept, max_step off, the refit's cap 8,192 rows. Held to the wheels in e3_calibrate.py.
Hooks (all default off) carry the candidate changes this ruling studies."""
import numpy as np

H_CUT = 1.0 / 16.0

def refit_fit(X, y, v, R):
    """Penalized IRLS with halving from (1/ybar, 0, ...): the minimiser of sum v (y eta - ln eta) + sum P b^2/2,
    P = R * mean square of each feature over the buffer (0 on the intercept). None where it does not converge."""
    k = X.shape[1]
    sv = v.sum()
    msq = (v[:, None] * X[:, 1:] ** 2).sum(0) / sv
    pen = np.concatenate([[0.0], np.where(msq > 0, R * msq, R)])
    b = np.zeros(k); b[0] = 1.0 / ((v * y).sum() / sv)
    def F(b):
        eta = X @ b
        if eta.min() <= 0: return np.inf
        return float((v * (y * eta - 1 - np.log(y * eta))).sum() + 0.5 * (pen * b * b).sum())
    f = F(b)
    if not np.isfinite(f): return None
    for _ in range(200):
        eta = X @ b; mu = 1 / eta
        g = -(X.T @ (v * (y - mu))) - pen * b      # the score: minus the objective's gradient... see below
        # objective's gradient: sum v (y - mu) x + P b; the Fisher step d solves (H + P) d = -(gradient)
        grad = X.T @ (v * (y - mu)) + pen * b
        Hm = (X * (v * mu * mu)[:, None]).T @ X + np.diag(pen)
        try: d = np.linalg.solve(Hm, -grad)
        except np.linalg.LinAlgError: return None
        if np.max(np.abs(d)) <= 4 * np.finfo(float).eps * (1 + np.max(np.abs(b))):
            return b, pen
        t = 1.0; ok = False
        for _ in range(60):
            nb = b + t * d; fn = F(nb)
            if fn <= f: ok = True; break
            t *= 0.5
        if not ok:
            return (b, pen) if np.max(np.abs(d)) < 1e-9 * (1 + np.max(np.abs(b))) else None
        b, f = nb, fn
    return b, pen

class Glm:
    def __init__(self, nf, R=1.0, lam=1.0, pull="pooled", cap_rows=8192, hooks=None, reread=False, gate=H_CUT):
        self.reread = reread; self.gate = gate; self.nconj = 0; self.nprox = 0
        self.k = nf + 1; self.R = R; self.lam = lam; self.pull = pull; self.cap = cap_rows
        self.beta = np.zeros(self.k); self.G = np.zeros((self.k, self.k))
        self.xsq = np.zeros(nf); self.w_sum = 0.0
        self.rows = []; self.learned = 0; self.tried = 0; self.kept = 1.0; self.done = False
        self.hooks = hooks or {}
        self.log = []          # (row, event, detail)
        self.t = 0

    # --- the adaptive check (run_refit) ---
    def check(self):
        rows = np.array(self.rows); X = np.column_stack([np.ones(len(rows)), rows[:, :-2]]); y = rows[:, -2]; v = rows[:, -1]
        if self.learned >= self.cap:              # at_cap: the fit of the buffer, G at it, done
            fit = refit_fit(X, y, v, self.R)
            self.done = True; self.rows = []
            if fit is not None:
                b, pen = fit; mu = 1 / (X @ b)
                self.G = (X * (v * mu * mu)[:, None]).T @ X; self.beta = b.copy()
            self.log.append((self.t, "check", dict(n=len(rows), commit=True, installed=fit is not None, h_max=float("nan"), at_cap=True)))
            return
        plateau_kept = self.kept <= 0.075
        had_check = self.tried > 0
        self.tried = self.learned; self.kept = 1.0
        fit = refit_fit(X, y, v, self.R)
        if fit is None:
            self.log.append((self.t, "check_no_fit", None)); return
        b, pen = fit
        eta = X @ b; mu = 1 / eta; c = v * mu * mu
        G = (X * c[:, None]).T @ X
        try: L = np.linalg.cholesky(G + np.diag(pen))
        except np.linalg.LinAlgError: return
        Ainv = np.linalg.inv(G + np.diag(pen))
        share = max([pen[e] * Ainv[e, e] for e in range(self.k) if pen[e] > 0 and G[e, e] > 0], default=0.0)
        quad = np.einsum("ij,jk,ik->i", X, Ainv, X)
        h = np.minimum(c * quad, 1.0)
        keep = c > 0
        h_max = h[keep].max(); edf = h[keep].sum()
        hi = keep & (h > 0.5 * H_CUT)
        bulk = keep & ~hi
        Gb = (X[bulk] * c[bulk][:, None]).T @ X[bulk]
        n_kish = v.sum() ** 2 / (v * v).sum()
        determined = share <= H_CUT
        primary = determined and h_max <= H_CUT and n_kish >= 16 * edf
        try:
            Ab = np.linalg.inv(Gb + np.diag(pen)); np.linalg.cholesky(Gb + np.diag(pen))
            edf_alone = self.k - float((pen * np.diag(Ab)).sum())
        except np.linalg.LinAlgError:
            edf_alone = 0.0
        bulk_settled = determined and (20 * hi.sum() <= len(rows) and n_kish >= 16 * edf and 2 * edf_alone >= edf)
        commit = primary or bulk_settled or (had_check and plateau_kept)
        self.plateau = bool(had_check and plateau_kept)      # for a hook that lets the plateau's commit through
        info = dict(n=len(rows), h_max=float(h_max), edf=float(edf), edf_alone=float(edf_alone), hi=int(hi.sum()), share=float(share),
                    primary=bool(primary), bulk=bool(bulk_settled), b=b.copy())
        veto = self.hooks.get("commit_veto")
        if veto is not None:
            commit, install_ok, extra = veto(self, X, y, v, b, pen, G, h, commit, 2 * edf_alone >= edf)
            info.update(extra)
        else:
            install_ok = commit or 2 * edf_alone >= edf
        if install_ok:
            self.G = G; self.beta = b.copy()
        if commit:
            self.rows = []; self.done = True
        info.update(commit=bool(commit), installed=bool(install_ok))
        self.log.append((self.t, "check", info))

    # --- the exact step (prox_learn), Gamma: p1 = 1 ---
    # pull: "pooled" (as built, fbc5dd27a), "quadratic" (its parent),
    #   "determined": pooled where the rows' variance of ln(mean) at the row, (q - pen_part)/eta^2, is at
    #                 most gate (1/16: the library's ADAPTIVE_H_CUT), else quadratic
    #   "minmove":    the root of the two nearer eta
    # reread: after a pooled step, the rows' curvature along the step is read at the fit after it,
    #         G += (W(u)/W(eta) - 1) (G a)(G a)'/(a'G a), and the row enters at W(u)
    def prox(self, x, w, y, eta, mean, fitted):
        pen = np.concatenate([[self.R], np.where(self.xsq > 0, self.R * self.xsq, self.R)])
        try:
            np.linalg.cholesky(self.G + np.diag(pen))
        except np.linalg.LinAlgError:
            return
        d = np.linalg.solve(self.G + np.diag(pen), x)
        pen_part = float((pen * d * d).sum())
        q = float(x @ d)
        pull = self.pull
        rho = min(max((q - pen_part) / q, 0.0), 1.0) if (fitted and mean is not None and pull != "quadratic") else 0.0
        conj = False
        u_quad = gamma_root(eta, w * q, y)
        if mean is not None and rho > 0:
            n = rho * eta / (q * mean)
            # the gate in rows: the pull stands for at least 1/gate rows at the fit's mean, n >= 16 at the
            # library's line. Free of the target's units at every power (the variance of ln(mean) at unit
            # dispersion is not, off the Gamma). "determined_v" is the variance form, the Gamma's (q - pen)/eta^2.
            # "relative": against the row's own weight, n >= rel * w (free of the weights' scale as well)
            if (pull == "determined" and not (n * self.gate >= 1.0)) or (pull == "determined_v" and not ((q - pen_part) / (eta * eta) <= self.gate)) \
                    or (pull == "relative" and not (n >= self.gate * w)):
                u = u_quad
            else:
                pooled = (w * y + n * mean) / (w + n)
                u = gamma_root(eta, q * (w + n) / (1 - rho), pooled) if rho < 1.0 else 1.0 / pooled
                conj = True
                if pull == "minmove" and u_quad is not None and abs(u_quad - eta) < abs(u - eta):
                    u = u_quad; conj = False
        else:
            u = u_quad
        if u is None or not (u > 0 and np.isfinite(u)): return
        G = self.G
        if conj and self.reread:
            ga = x - pen * d                      # G a
            aGa = q - pen_part
            ratio = (eta / u) ** 2                # W(u)/W(eta), the Gamma's
            if self.reread == "down" and ratio > 1.0:
                ratio = 1.0                       # the smaller curvature only: the min rule the row itself takes
            if aGa > 0 and np.isfinite(ratio):
                G = G + (ratio - 1.0) * np.outer(ga, ga) / aGa
            if self.reread == "down" and eta > u:
                eta_w, mu = eta, mean
            else:
                eta_w, mu = u, 1 / u
        elif eta <= u: eta_w, mu = u, 1 / u
        else:
            if mean is None: return
            eta_w, mu = eta, mean
        cw = w * mu / eta_w
        Gn = G + cw * np.outer(x, x)
        scale = (u - eta) / q
        if not (np.all(np.isfinite(Gn)) and np.isfinite(scale)): return
        self.G = Gn
        self.beta = self.beta + scale * d
        self.nconj += conj; self.nprox += 1

    def step(self, xf, y, w=1.0):
        """One row; returns the prediction (nan where the fit gives none)."""
        lam = self.lam
        total = lam * self.w_sum + w
        if w > 0 and total > 0:
            self.xsq = self.xsq + (w / total) * (xf * xf - self.xsq)
        x = np.concatenate([[1.0], xf])
        eta = float(self.beta @ x)
        mean = 1 / eta if (eta > 0 and np.isfinite(1 / eta)) else None
        pred = mean if mean is not None else np.nan
        if lam != 1.0: self.G = self.G * lam
        teaching = w > 0 and y > 0 and np.isfinite(y)
        exact = self.done or (self.tried > 0 and mean is not None)
        if exact and teaching:
            self.prox(x, w, y, eta, mean, True)
        if not self.done:
            if lam != 1.0:
                for r in self.rows: r[-1] *= lam
                self.kept *= lam
            if teaching:
                self.rows.append(list(xf) + [y, w]); self.learned += 1
                due = max(2 * self.k, 16) if self.tried == 0 else self.tried * 2
                if self.learned >= min(due, self.cap):
                    self.check()
        self.w_sum = total
        self.t += 1
        return pred

def gamma_root(eta, c, y):
    if not (c > 0 and np.isfinite(c) and np.isfinite(y) and np.isfinite(eta)): return None
    a = eta - c * y
    r = np.sqrt(a * a + 4 * c)
    return 0.5 * (a + r) if a >= 0 else 2 * c / (r - a)

def run(X, y, w=None, **kw):
    m = Glm(X.shape[1] - 1, **kw)
    pred = np.empty(len(y))
    for i in range(len(y)):
        pred[i] = m.step(X[i, 1:], y[i], 1.0 if w is None else w[i])
    return m, pred
