"""``hoeffding_tree_classifier``'s hurdle leaf against scikit-learn, over the
bank's Python surface (`tests/test_second_opinion.py`'s kind, in a file of
its own under the size cap)."""

from __future__ import annotations

import numpy as np
import polars as pl
from scipy import stats

from rheon import polars as rp

TIER = "essential"


class TestHoeffdingTreeClassifierHurdleLeaf:
    """The tree's naive Bayes leaf on a feature that mixes exact zeros with
    nonzero values (the hurdle, under ``merit_preprune``): each class's
    factor is the Bernoulli of ``x != 0`` at Laplace's rate ``(n_nz + 1) /
    (n + 2)`` times, for a nonzero value, the Gaussian of the class's nonzero
    values, its variance with 5 rows of the pooled nonzero variance added.
    scikit-learn computes both: ``BernoulliNB(alpha=1)`` on the indicators,
    which also holds the class prior, and ``GaussianNB`` on each feature's
    nonzero values. The variance's shrinkage is the definition written by
    hand, as data: two pseudo-rows of weight 2 at the class's nonzero mean
    plus and minus ``sqrt(5 vbar / 4)`` add ``5 vbar`` to its sum of squares
    and 4 to its weight, so ``GaussianNB``'s variance (no ``ddof``) is ``(S +
    5 vbar) / (n_nz - 1 + 5)``, the leaf's. A feature whose nonzero values are
    one constant (a 0/1 indicator) has no density, the Bernoulli alone. Each
    nonzero value is first held to the span of the nonzero values before it,
    their mean and sd over every class (:meth:`_kept`, numpy's), as the leaf
    learns it. A root that never splits keeps every row in one leaf."""

    N, CLASSES, NU0 = 600, ("a", "b", "c"), 5.0
    #: The Student-t quantile of a normal's 4 sd, in powers of ``1 / nu``.
    T_EXPANSION = (377.758984375, 181.34375, 64.125, 17.0, 4.0)

    @staticmethod
    def _kept(v: np.ndarray, y: np.ndarray) -> np.ndarray:
        """The nonzero values ``v`` of classes ``y`` as the leaf keeps them:
        each clipped to ``mean +- t sqrt(1 + 1/n) sd`` of the ``n`` kept before
        it, at most 8 sd, from ``n > 3`` rows of two classes or more on; ``t``
        the Student-t quantile of a normal's 4 sd at ``n - 1`` degrees, by its
        expansion in ``1 / (n - 1)`` to the fourth power."""
        kept = v.copy()
        for i in range(4, v.size):
            before = kept[:i]
            sd = np.std(before, ddof=1)
            if np.unique(y[:i]).size < 2 or sd == 0:
                continue
            t = np.polyval(TestHoeffdingTreeClassifierHurdleLeaf.T_EXPANSION, 1.0 / (i - 1))
            half = min(t * np.sqrt(1.0 + 1.0 / i), 8.0) * sd
            kept[i] = np.clip(v[i], before.mean() - half, before.mean() + half)
        return kept

    def _stream(self) -> tuple[pl.DataFrame, np.ndarray, np.ndarray]:
        rng = np.random.default_rng(608)
        y = rng.choice(3, self.N, p=[0.6, 0.3, 0.1])
        rate = np.array([[0.3, 0.5, 0.2], [0.6, 0.2, 0.4], [0.5, 0.5, 0.7]])[y]
        mu = np.array([[1.0, -2.0, 0.5], [3.0, 0.0, 2.0], [-1.0, 1.0, 4.0]])[y]
        x = np.where(rng.random((self.N, 3)) < rate, rng.normal(mu, 1.0 + 0.5 * y[:, None]), 0.0)
        ind = (rng.random(self.N) < np.array([0.2, 0.5, 0.7])[y]).astype(float)
        x = np.hstack([x, ind[:, None]])
        frame = pl.DataFrame(
            {**{f"x{f}": x[:, f] for f in range(4)}, "lab": [self.CLASSES[c] for c in y]}
        )
        return frame, x, y

    def _bank(self, frame: pl.DataFrame) -> np.ndarray:
        spec = rp.spec.hoeffding_tree_classifier(
            "m",
            features=[f"x{f}" for f in range(4)],
            label="lab",
            classes=list(self.CLASSES),
            grace_period=1e12,
            leaf_prediction="naive_bayes",
        )
        out = rp.ModelBank([spec]).fit_predict(frame)["m"]
        return np.column_stack([out.struct.field(f"p_{c}").to_numpy() for c in self.CLASSES])

    def _oracle(self, x: np.ndarray, y: np.ndarray, at: np.ndarray) -> np.ndarray:
        from sklearn.naive_bayes import BernoulliNB, GaussianNB

        z = (x != 0).astype(float)
        bnb = BernoulliNB(alpha=1.0, force_alpha=True, binarize=None).fit(z, y)
        joint = bnb.predict_joint_log_proba((at != 0).astype(float)[None, :])[0]
        for f in range(x.shape[1]):
            if at[f] == 0:
                continue
            nzm = x[:, f] != 0
            vals, cls = self._kept(x[nzm, f], y[nzm]), y[nzm]
            if np.all(vals == vals[0]):
                continue
            vbar = np.var(vals, ddof=1)
            delta = np.sqrt(self.NU0 * vbar / (self.NU0 - 1.0))
            px, py, pw = [vals], [cls], [np.ones(vals.size)]
            for c in range(3):
                mean = vals[cls == c].mean() if (cls == c).any() else vals.mean()
                px.append(np.array([mean - delta, mean + delta]))
                py.append(np.array([c, c]))
                pw.append(np.full(2, (self.NU0 - 1.0) / 2.0))
            g = GaussianNB(var_smoothing=0.0).fit(
                np.concatenate(px)[:, None], np.concatenate(py), sample_weight=np.concatenate(pw)
            )
            joint += g.predict_joint_log_proba(np.array([[at[f]]]))[0] - np.log(g.class_prior_)
        p = np.exp(joint - joint.max())
        return p / p.sum()

    def test_the_clips_expansion_is_scipys_t_quantile(self):
        """:meth:`_kept`'s polynomial against scipy's ``t.isf(norm.sf(4), nu)``
        over the counts this stream clips at under the 8 sd cap: it falls short
        by the expansion's next term, between 580 and 700 over ``nu**5``
        (585 in the limit; 1.7e-3 of ``t`` at 9 degrees, 6e-11 at 299)."""
        nu = np.arange(9.0, 300.0)
        t = stats.t.isf(stats.norm.sf(4.0), nu)
        remainder = (t - np.polyval(self.T_EXPANSION, 1.0 / nu)) * nu**5
        assert np.all((remainder > 580.0) & (remainder < 700.0)), remainder

    def test_its_naive_bayes_is_bernoulli_nb_times_gaussian_nb(self):
        frame, x, y = self._stream()
        got = self._bank(frame)
        held = [int(np.sum(self._kept(v[v != 0], y[v != 0]) != v[v != 0])) for v in x.T]
        assert sum(held) >= 1, "a value past the span, so the clip is read"
        # Every feature has mixed zeros and nonzeros in every class well
        # before these rows.
        for i in range(self.N - 60, self.N):
            want = self._oracle(x[:i], y[:i], x[i])
            np.testing.assert_allclose(got[i], want, rtol=1e-10, atol=1e-13, err_msg=f"row {i}")
