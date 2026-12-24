# Answer: `E_share` under the probit and cloglog links (not for merging; delete with BRIEF.md)

Build this. One rule for every link; the logit stays the same to the bit. `se_gate="log_odds"` stays the default for every link.

**Why.** Through the cumulative log-odds, a class's gradient is
`grad ln p_c = [h_c F_c S_c e_c - h_{c-1} F_{c-1} S_{c-1} e_{c-1}] / p_c`, with `h_j = f/(F S)` at the row's cut value. `F S / p` is free of the
link and bounded. `h` carries the whole link: 1 for the logit, about |u| in the probit's tails, about e^u in the cloglog's upper one.
`E_row`'s weights `p_a p_b` bound `h^2`; `E_share`'s shares do not. Under cloglog `h` is large where the lowest class is nearly
certain (the soundest rows) and 1 where the classes mix, so the gate shut the best rows and kept the worst.

**Rule.** `E_share` reads `h` at the stream's cumulative shares, not at the row:

    P_j  = pi_0 + ... + pi_j                                (shares_into's pi)
    k_j  = link.uniform_density(P_j) / (P_j (1 - P_j))
    A~_c = k_{c-1} exp(lf[c-1] + ls[c-1] - logp[c])         (the row's Cats; the ends are 0)
    B~_c = k_c     exp(lf[c]   + ls[c]   - logp[c])
    s~2_ab  = log_odds_variance's form with A~, B~ in place of A, B; the same V_cut and u
    E_share = 1/2 sum pi_a pi_b s~2_ab <= max_se^2 / 8

`E_row` keeps `s2_ab`. For the logit `k = 1` and `F S = f`: branch on the link and pass `s2_ab` itself. `ClassRisk::add` takes two
variances; `multinomial` passes one twice. No state.

**Unit tests.**
- Two classes, pi = (.5, .5), cut 0, where `E_share = k^2 V / 8` at every row: probit `V_cut` 0.39 gives 0.124141 (serve), 0.40 gives
  0.127324 (withhold), the same at eta 0 and -3 (the present code at -3: 0.526885); cloglog 0.52 gives 0.124918, 0.53 gives 0.127320
  (present at -3: 26.2); logit 0.99 and 1.01 give 0.123750 and 0.126250, unchanged.
- `k` at P = .01, .5, .99: probit 2.692136, 1.595769, 2.692136; cloglog 1.005034, 1.386294, 4.651687.
- Four classes, thresholds (-1, .3, 1.6), pi = (.56, .24, .14, .06), `V_cut = .01 (I + 1 1')`, present then new: cloglog eta -2: 0.840006,
  0.011955; eta +2: 0.005333, 0.016772; probit eta -2: 0.020818, 0.009904; logit eta -2: 0.004743 both.
Check these yourself before you hold them: they come from a numpy prototype.

**Stream tests.** From a stand-in fit, not the one-pass fit, so hold with room (share served, cuts (-1, .3, 1.6), half-lives 20 / 50 / 200 / none):
cloglog 0.31 / 0.92 / 1.00 / 1.00; probit 0.69 / 0.99 / 1.00 / 1.00. The rows served must cost no more than every row does, within noise. Hold
the logit's outputs to the bit. Rerun your own table of 240d3c3a0 with the new rule and put it in the commit message.

**What gets worse, for the docs.** A tail class's own log-odds are then less sure than the gate reads, by `h/k` (cloglog at a cut standard error of
0.03: a class at 1e-16 is known to a factor of 3): say that `"log_odds"` holds the error on the link's scale. At a half-life of 20 it still
withholds confident far rows, as the logit's default does.

Measure the per-row cost for the non-logit links too.
