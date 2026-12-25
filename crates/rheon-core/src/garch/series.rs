//! One target's series: its start's buffer, then its parameters, their
//! information matrix and the filter's lags, stepped a row at a time.

use serde::{Deserialize, Serialize};

use super::dist;
use super::filter::Filter;
use super::fit::OMEGA_FLOOR_FRAC;
use super::fit::{StartFit, ab_set, backcast, clip_shape, fit, identified, mean_square, set_of};
use super::guard;
use super::linalg::{HalfSpaces, backward, chol_solve, cholesky, forward, tri, unpack};
use super::math;
use super::{GarchCfg, GarchDist, GarchVol, MAX_K};
use crate::Stamp;

/// The Huber cut of the variance-targeted score, in standard deviations:
/// `z²` is clipped at `c² = 4`.
const HUBER_C2: f64 = 4.0;
/// The ridge on the step's information matrix, relative to each diagonal
/// entry: it scales with each parameter's units.
const STEP_RIDGE: f64 = 1e-12;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(super) struct Series {
    /// The start's rows, `[e, weight]` in order, until it is fitted. At its
    /// bound, a ring whose oldest row is at `head`.
    pub buffer: Vec<[f64; 2]>,
    /// The ring's oldest row once the buffer is at its bound; 0 before, after
    /// each try, and once the ring grows again, each of which puts the rows
    /// back in order.
    #[serde(default)]
    pub head: usize,
    /// The stamp of the first row buffered, for a start of a clock span.
    pub first: Option<Stamp>,
    /// Whether the start has been fitted.
    pub started: bool,
    /// The tries of the start that did not start: a fit its rows did not
    /// identify, one short of its optimum, or none with a finite
    /// likelihood.
    pub refits: u32,
    /// The rows buffered in all at the last try, those the buffer let go
    /// at its bound included; 0 before one. The next try comes once as
    /// many more have come.
    #[serde(default)]
    pub tried: u64,
    /// The rows buffered since the last try; 0 before one.
    #[serde(default)]
    pub since: u64,
    /// The rows the buffer let go at its bound, oldest first.
    #[serde(default)]
    pub dropped: u64,
    /// Whether the fit the series stepped from was at its optimum: always,
    /// once started, since a fit short of it is never stepped from.
    pub sound: bool,
    /// The weight this target has learned, the start's rows the buffer
    /// holds included.
    pub w_sum: f64,
    /// The process's parameters, then the shape (`ν`, then `λ`). Before
    /// the start, the last fit withheld because its rows did not tell its
    /// process from a constant variance ([`Series::no_effect`]), or not a
    /// number while no fit has been.
    pub theta: Vec<f64>,
    /// The information matrix of the stepped coordinates, packed.
    pub h: Vec<f64>,
    pub filter: Filter,
    /// The weighted running mean of `e²`.
    pub mean_e2: f64,
    /// EGARCH's standardized residuals, weighted counts in the guard's bins
    /// ([`guard::BINS`]); empty for the other processes.
    pub zbins: Vec<f64>,
    /// The Huber score's running centring `E[min(z², c²)]` and slope
    /// `E[z² 1[z² < c²]]`, under variance targeting.
    pub kappa: f64,
    pub slope: f64,
    /// The power of two the series' residuals are read in after its start,
    /// `e·2^unit`: 0 at every scale where the information's `ω` entries,
    /// `(∂ ln s/∂ω)²` of order `1/v²`, and `v²` itself are normal numbers;
    /// otherwise the start brings the mean square `v` near 1, so a series at
    /// `10⁻⁸⁰` or `10⁸⁰` starts and steps as one at 1 does (review
    /// 2026-11-23, GARCH-4). The parameters, the lags and the running means
    /// are kept in those units; the reports and the coefficients are given
    /// in the returns' own. A power of two moves no bit of a residual.
    /// EGARCH, whose variance is an exponential, never needs it.
    #[serde(default)]
    pub unit: i32,
    /// GARCH-X: the inputs' weighted running mean `x̄` over the rows
    /// learned, the start's included, which the forecasts hold the inputs
    /// at past the row. Empty without inputs, and then not written.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub xbar: Vec<f64>,
    /// GARCH-X: the start's rows' inputs, `q` a row in the buffer's order,
    /// until it is fitted. Empty without inputs, and then not written.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub xbuf: Vec<f64>,
    /// Under a decay, once started: `V`, the decayed sum of the squared
    /// weights, whose ratio to `W²` is Kish's count ([`super::decay`]). 0
    /// without a decay, and then not written.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub w2_sum: f64,
    /// Under a decay, once started: the weighted running mean of `z⁴`, the
    /// running gate's kurtosis factor ([`super::decay`]). 0 without a decay,
    /// and then not written.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub mean_z4: f64,
    /// Under a decay, while starting: the forward scale `g`, the weight a
    /// buffered row of weight 1 is held at, `1 / Π d` over the steps since
    /// the buffer's weights were last scaled ([`super::decay`]). 1 without a
    /// decay, once started, and while the buffer is empty, and then not
    /// written.
    #[serde(default = "one", skip_serializing_if = "is_one")]
    pub forward: f64,
}

fn is_zero(v: &f64) -> bool {
    *v == 0.0
}

fn one() -> f64 {
    1.0
}

fn is_one(v: &f64) -> bool {
    *v == 1.0
}

impl Series {
    pub fn new(cfg: &GarchCfg) -> Self {
        let nf = cfg.n_free();
        Self {
            buffer: Vec::new(),
            head: 0,
            first: None,
            started: false,
            refits: 0,
            tried: 0,
            since: 0,
            dropped: 0,
            sound: false,
            w_sum: 0.0,
            theta: vec![f64::NAN; cfg.n_params()],
            h: vec![0.0; nf * (nf + 1) / 2],
            filter: Filter::empty(),
            mean_e2: 0.0,
            zbins: if cfg.vol == GarchVol::Egarch {
                vec![0.0; guard::BINS]
            } else {
                Vec::new()
            },
            kappa: 0.0,
            slope: 0.0,
            unit: 0,
            xbar: vec![0.0; cfg.q()],
            xbuf: Vec::new(),
            w2_sum: 0.0,
            mean_z4: 0.0,
            forward: 1.0,
        }
    }

    /// `2^unit`, the factor a residual is read at, and `2^(−2 unit)`, the
    /// factor that takes a variance back to the returns' units: each a power
    /// of two built from its exponent's bits, so exact.
    pub fn factors(&self) -> (f64, f64) {
        let pow2 = |e: i32| f64::from_bits(((1023 + e.clamp(-1022, 1023)) as u64) << 52);
        (pow2(self.unit), pow2(-2 * self.unit))
    }

    /// Whether the state has the shape `cfg` gives it.
    pub fn has_shape(&self, cfg: &GarchCfg) -> bool {
        let nf = cfg.n_free();
        let k = cfg.k();
        let lags = if !self.started {
            self.filter.sens.is_empty() && self.filter.ring.is_empty()
        } else if cfg.vol == GarchVol::Figarch {
            self.filter.ring.len() == cfg.truncation() && self.filter.head < cfg.truncation()
        } else {
            self.filter.sens.len() == k && self.filter.ring.is_empty()
        };
        let bins = if cfg.vol == GarchVol::Egarch {
            guard::BINS
        } else {
            0
        };
        self.theta.len() == cfg.n_params()
            && self.xbar.len() == cfg.q()
            && self.xbuf.len() == self.buffer.len() * cfg.q()
            && self.h.len() == nf * (nf + 1) / 2
            && self.zbins.len() == bins
            && lags
            && (!self.started || (self.buffer.is_empty() && self.tried == 0 && self.head == 0))
            && (self.head == 0 || self.head < self.buffer.len())
            && self.decay_shape(cfg)
            && if self.tried == 0 {
                // before a try; or a state of schema 71 that tried and kept
                // no count of it, under its rule of a buffer under four
                // times the start's rows (its next row tries again)
                let most = if self.refits > 0 {
                    cfg.warm_rows << 2
                } else {
                    cfg.warm_rows
                };
                self.since == 0 && (cfg.warm_span.is_some() || self.buffer.len() < most)
            } else {
                self.since < self.tried
                    && (cfg.warm_span.is_some() || self.buffer.len() as u64 <= bound(cfg))
            }
    }

    /// Whether the state's values are in their ranges, beside the shape
    /// [`Series::has_shape`] reads: every weight and running mean a number,
    /// the weights at 0 or above and each buffered row's above 0; and once
    /// started, the parameters in the process's set (to `10⁻⁹` of each
    /// bound's size: a projection meets them to `10⁻¹²`), a t's `ν` in
    /// `[2.05, 300]` and a skewed t's `|λ| ≤ 0.99`; a GARCH-X's inputs'
    /// running mean and its buffered rows' inputs are numbers too.
    pub fn has_values(&self, cfg: &GarchCfg) -> bool {
        let finite = |v: &[f64]| v.iter().all(|x| x.is_finite());
        let k = cfg.k();
        let decays = cfg.decays();
        let means = self.w_sum >= 0.0
            && self.w_sum.is_finite()
            && self.mean_e2 >= 0.0
            && self.mean_e2.is_finite()
            && self.kappa.is_finite()
            && self.slope.is_finite()
            && finite(&self.h)
            && finite(&self.xbar)
            && finite(&self.xbuf)
            && self.zbins.iter().all(|c| *c >= 0.0 && c.is_finite())
            && self.w2_sum >= 0.0
            && self.w2_sum.is_finite()
            && self.mean_z4 >= 0.0
            && self.mean_z4.is_finite()
            // under a decay a buffered row's forward weight may have gone
            // to 0 by the power of two its scaling took ([`super::decay`])
            && self.buffer.iter().all(|r| {
                r[0].is_finite() && (r[1] > 0.0 || (decays && r[1] == 0.0)) && r[1].is_finite()
            })
            && finite(&self.filter.lag)
            && finite(&self.filter.sens)
            && self.filter.ring.iter().all(|x| *x >= 0.0 && x.is_finite());
        if !means {
            return false;
        }
        if !self.started {
            return true;
        }
        let th = &self.theta;
        let shape = match cfg.dist {
            GarchDist::Normal => true,
            _ => {
                (dist::NU_LO..=dist::NU_HI).contains(&th[k])
                    && th.get(k + 1).is_none_or(|l| l.abs() <= dist::LAM_LIM)
            }
        };
        finite(th) && shape && set_of(cfg.vol, cfg.q(), 0.0).holds(&th[..k], 1e-9)
    }

    /// The variance of the row about to be read, whose inputs are `x`, and
    /// its sensitivity into `dl`; not a number before the start.
    pub fn read(&self, cfg: &GarchCfg, x: &[f64], dl: &mut [f64]) -> f64 {
        if !self.started {
            return f64::NAN;
        }
        self.filter
            .predict(cfg.vol, &self.theta[..cfg.k()], x, dl, self.mean_e2)
    }

    /// The variance of the row about to be read, without the sensitivity.
    pub fn variance(&self, cfg: &GarchCfg, x: &[f64]) -> f64 {
        if !self.started {
            return f64::NAN;
        }
        let k = cfg.k();
        self.filter
            .variance(cfg.vol, &self.theta[..k], x, k, self.mean_e2)
    }

    /// Whether the series waits because its last start's fit did not
    /// identify its process (LR under the cut, a parameter not localized,
    /// no shock feedback, or collinear inputs): not started, and holding
    /// that withheld fit.
    #[inline]
    pub fn no_effect(&self) -> bool {
        !self.started && self.theta.iter().all(|v| v.is_finite())
    }

    /// Whether the series waits because its last try's fit was not at its
    /// optimum (its decrement inside the set, or its null's, past
    /// [`super::fit::SOUND_DECREMENT`]), or none had a finite likelihood:
    /// tried, not started, and holding no withheld fit. More rows are what
    /// it waits for, as in the warm-up, but the cause is the fit's, so it is
    /// named apart (review 584, M3-10): an EGARCH whose optimum lies on the
    /// guard's boundary can wait so for the whole stream.
    pub fn not_converged(&self) -> bool {
        !self.started && self.refits > 0 && !self.no_effect()
    }

    /// Whether the series is buffering its start's rows before its first
    /// try, the model's own warm-up.
    pub fn warming(&self) -> bool {
        !self.started && self.refits == 0
    }

    /// Fit the buffered rows. A fit whose likelihood-ratio statistic
    /// against constant variance is under the form's cut
    /// ([`super::fit::identified`]), or whose inputs are collinear, is
    /// withheld and kept in `theta` to say why the series waits
    /// (`not_identified`); a fit not at its optimum by its Newton decrement
    /// inside the process's set (or its null's), or none with a finite
    /// likelihood, is not stepped from either, and leaves `theta` not a
    /// number (`not_converged`); an optimum whose parameters are not
    /// localized ([`super::fit::localized`]) is withheld in `theta` too.
    /// Any of these keeps its buffer, and the next try comes once as many
    /// new rows have come as this one held ([`Series::buffer_row`]).
    /// Otherwise the buffer is replayed at the fit: the filter from the
    /// backcast, the information matrix and the running means built as
    /// equal-weight means over it, the parameters held.
    pub fn start(&mut self, cfg: &GarchCfg) {
        // a ring's rows back in order, oldest first
        self.buffer.rotate_left(self.head);
        self.xbuf.rotate_left(self.head * cfg.q());
        self.head = 0;
        // FIGARCH's try reads at most the rows its work allows: the first
        // span of a clock may have buffered more, and its oldest go
        if cfg.vol == GarchVol::Figarch {
            let most = super::figarch_try_rows(cfg.truncation()) as usize;
            if self.buffer.len() > most {
                let gone = self.buffer.len() - most;
                // a buffered weight is held at the forward scale, 1 without a
                // decay ([`super::decay`])
                let w: f64 = self.buffer[..gone].iter().map(|r| r[1]).sum::<f64>() / self.forward;
                self.buffer.drain(..gone);
                self.w_sum = (self.w_sum - w).max(0.0);
                self.dropped += gone as u64;
            }
        }
        // the power of two the residuals are read at ([`Series::unit`])
        let v0 = mean_square(&self.buffer);
        let unit = unit_for(cfg.vol, v0);
        let pow2 = f64::from_bits(((1023 + unit) as u64) << 52);
        let scaled: Vec<[f64; 2]> = self.buffer.iter().map(|r| [r[0] * pow2, r[1]]).collect();
        let rows_in: &[[f64; 2]] = if unit == 0 { &self.buffer } else { &scaled };
        let bc = backcast(rows_in);
        let v = mean_square(rows_in);
        // EGARCH's first `ln s` lag is the backcast's logarithm, so a
        // backcast of 0 (the first 75 rows all 0) is read as the rows' mean
        // square, which no `ln` takes to `−∞` (review 2026-11-23, GARCH-5).
        let bc = if cfg.vol == GarchVol::Egarch && (bc.is_nan() || bc <= 0.0) {
            v
        } else {
            bc
        };
        let got = fit(
            cfg.vol,
            cfg.dist,
            cfg.variance_targeting,
            cfg.adaptive_cuts(),
            cfg.truncation(),
            rows_in,
            &self.xbuf,
            bc,
            v,
        );
        self.settle(cfg, got, bc, v, unit);
    }

    /// A try's outcome, `got` the fit of the buffer (in order) at backcast
    /// `bc` and mean square `v`: a wait by its cause, or the start
    /// [`Series::start`] describes.
    pub(super) fn settle(
        &mut self,
        cfg: &GarchCfg,
        got: Option<StartFit>,
        bc: f64,
        v: f64,
        unit: i32,
    ) {
        let got = got.filter(|f| f.theta.iter().all(|v| v.is_finite()));
        // a try that does not start: the buffer kept, the reason this
        // try's alone
        let wait = |series: &mut Self, withheld: Option<Vec<f64>>| {
            series.theta = withheld.unwrap_or_else(|| vec![f64::NAN; cfg.n_params()]);
            series.refits = series.refits.saturating_add(1);
            // the rows buffered in all, kept and let go: past the cap the
            // tries still come at each doubling of the rows seen, so a
            // stream that never starts pays a try's passes over the buffer
            // once a doubling, not once a buffer (review 584, M4-5)
            series.tried = series.buffer.len() as u64 + series.dropped;
            series.since = 0;
        };
        let got = match got {
            // Rows all 0: a constant variance of 0 says all they tell, and
            // no process, so the wait is `not_identified`, the withheld
            // "fit" that constant (review 2026-11-23, GARCH-11).
            None if v == 0.0 => return wait(self, Some(vec![0.0; cfg.n_params()])),
            // No fit with a finite likelihood.
            None => return wait(self, None),
            // No evidence of a variance process, or inputs the fit cannot tell
            // apart: withheld.
            // The level is spent over the tries: this one is the
            // `refits + 1`-th.
            Some(f)
                if !identified(cfg.vol, cfg.q(), f.lr, self.refits.saturating_add(1))
                    || f.collinear =>
            {
                return wait(self, Some(f.theta));
            }
            // Not at its optimum: never stepped from. Checked before the
            // Fisher-information SE gate because Fisher information is only
            // the asymptotic covariance at an optimum.
            Some(f) if !f.sound => return wait(self, None),
            // Dimensionless dynamics (or shape) not localized inside their
            // domain at `α = 0.001`, or no shock
            // feedback without inputs: withheld as `not_identified`.
            Some(f) if !f.se_ok => return wait(self, Some(f.theta)),
            Some(f) => f,
        };
        let rows = std::mem::take(&mut self.buffer);
        let xs = std::mem::take(&mut self.xbuf);
        let (k, q) = (cfg.k(), cfg.q());
        self.unit = unit;
        let (c, _) = self.factors();
        self.theta = got.theta;
        if !cfg.variance_targeting {
            exact(cfg.vol, &mut self.theta[..k], OMEGA_FLOOR_FRAC * v);
        }
        self.sound = true;
        self.started = true;
        self.tried = 0;
        self.since = 0;
        self.w_sum = 0.0;
        self.mean_e2 = 0.0;
        self.zbins.fill(0.0);
        self.kappa = 0.0;
        self.slope = 0.0;
        self.h.fill(0.0);
        self.xbar.fill(0.0);
        self.w2_sum = 0.0;
        self.mean_z4 = 0.0;
        self.filter = Filter::new(cfg.vol, k, cfg.truncation(), bc);
        let mut dl = [0.0; MAX_K];
        for (i, r) in rows.iter().enumerate() {
            let x = &xs[i * q..(i + 1) * q];
            let s = self.read(cfg, x, &mut dl[..k]);
            if r[1] > 0.0 {
                self.learn(cfg, r[0] * c, x, r[1], s, &dl[..k], true);
            } else {
                // under a decay, a row whose forward weight has gone to 0
                // is a lag of the filter and no evidence, as in the fit
                self.filter.push(cfg.vol, r[0] * c, s, &dl[..k]);
            }
        }
        if cfg.decays() {
            self.unscale_forward();
        }
        self.first = None;
    }

    /// Buffer a row of residual `e` and inputs `x` at weight `w > 0` for the
    /// start, `now` its stamp under a start of a span, and say whether a try
    /// is due. The first try comes at the start's rows or span; each later one once as
    /// many rows have come as the try before held. After a try the buffer
    /// grows while `grows` (the cap holds a row more, [`bound`] and the
    /// state's bytes), and from then on keeps the latest rows: the oldest
    /// leaves as each new one comes, its weight with it, and the wait goes
    /// on by name. Nothing is cleared, which could not cure a shortage of
    /// evidence, and no count of tries ends the wait.
    pub fn buffer_row(
        &mut self,
        cfg: &GarchCfg,
        e: f64,
        x: &[f64],
        w: f64,
        now: Option<Stamp>,
        grows: bool,
    ) -> bool {
        if self.buffer.is_empty() {
            self.first = now;
        }
        // the row at its forward weight, `w` without a decay
        // ([`super::decay`])
        let held = w * self.forward;
        if self.tried > 0 && !grows {
            let old = std::mem::replace(&mut self.buffer[self.head], [e, held]);
            let q = x.len();
            self.xbuf[self.head * q..(self.head + 1) * q].copy_from_slice(x);
            self.head = (self.head + 1) % self.buffer.len();
            self.dropped += 1;
            // a sum of what the buffer holds, never below 0 by rounding
            self.w_sum = (self.w_sum + w - old[1] / self.forward).max(0.0);
        } else {
            // A ring that grows again, once another target's buffer is freed
            // under the cap, is put back in order first: pushed with its
            // oldest row at `head`, the new row would sit between the ring's
            // newest rows and its oldest, and the next try would fit them out
            // of order (review 584, M3-4).
            if self.head != 0 {
                self.buffer.rotate_left(self.head);
                self.xbuf.rotate_left(self.head * x.len());
                self.head = 0;
            }
            self.buffer.push([e, held]);
            self.xbuf.extend_from_slice(x);
            self.w_sum += w;
        }
        if self.tried > 0 {
            self.since += 1;
            return self.since >= self.tried;
        }
        let rows = self.buffer.len();
        match (cfg.warm_span, now, self.first) {
            (Some(span), Some(now), Some(first)) => {
                crate::clock_span::span_reached(now, first, span)
            }
            _ => rows >= cfg.warm_rows,
        }
    }

    /// Learn a row of residual `e` and inputs `x` at weight `w > 0`, whose
    /// variance was `s` and sensitivity `dl`: the running means, the
    /// information matrix and, unless `replay`, the step; then the filter's
    /// lags.
    ///
    /// A row whose update a running mean cannot hold, a term past `f64`'s
    /// range, is not learned, as an absent residual is not: the next row
    /// reads the lags the last learned row left. Under variance targeting
    /// the score's direction in `α` is `∂ln s/∂α − v̄ ∂ln s/∂ω`, and a squared
    /// return at the input bound (`10²⁰⁰`) takes `v̄` to about `10¹⁹⁸`, whose
    /// square in the information matrix is past `10³⁰⁸`. Learned, that entry
    /// was `∞` for good: no step could be solved again, and the state was
    /// refused at its load.
    #[allow(clippy::too_many_arguments)]
    pub fn learn(
        &mut self,
        cfg: &GarchCfg,
        e: f64,
        x: &[f64],
        w: f64,
        s: f64,
        dl: &[f64],
        replay: bool,
    ) {
        if cfg.decays() {
            self.learn_as::<true>(cfg, e, x, w, s, dl, replay);
        } else {
            self.learn_as::<false>(cfg, e, x, w, s, dl, replay);
        }
    }

    /// [`Self::learn`] with `DECAY` the config's [`GarchCfg::decays`] given
    /// as a constant, so the undecayed row has none of the decay's work.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn learn_as<const DECAY: bool>(
        &mut self,
        cfg: &GarchCfg,
        e: f64,
        x: &[f64],
        w: f64,
        s: f64,
        dl: &[f64],
        replay: bool,
    ) {
        let (vol, k, nf) = (cfg.vol, cfg.k(), cfg.n_free());
        let w_sum = self.w_sum + w;
        let a = w / w_sum;
        let e2 = e * e;
        let mean_e2 = self.mean_e2 + a * (e2 - self.mean_e2);
        // under a decay, the squared weights for Kish's count and the mean
        // of `z⁴` for the running gate ([`super::decay`])
        let (w2_sum, mean_z4) = if DECAY {
            let z2 = e2 / s;
            (
                self.w2_sum + w * w,
                self.mean_z4 + a * (z2 * z2 - self.mean_z4),
            )
        } else {
            (0.0, 0.0)
        };
        let (mut kappa, mut slope) = (self.kappa, self.slope);
        // the information matrix's lower triangle after the row
        let mut h = [0.0; (MAX_K + 2) * (MAX_K + 3) / 2];
        let h = &mut h[..self.h.len()];
        let mut sc = [0.0; MAX_K + 2];
        if cfg.dist == GarchDist::Normal {
            let mut df = [0.0; MAX_K];
            let z2 = e2 / s;
            let resid = if cfg.variance_targeting {
                // the free (α, β) through ω = v̄ (1 − α − β), and the
                // Huber-clipped score centred on its own running mean,
                // whose level the target fixes
                let v = mean_e2;
                df[0] = dl[1] - v * dl[0];
                df[1] = dl[2] - v * dl[0];
                let clipped = z2.min(HUBER_C2);
                kappa += a * (clipped - kappa);
                slope += a * (if z2 < HUBER_C2 { z2 } else { 0.0 } - slope);
                if slope > 0.0 {
                    (clipped - kappa) / slope
                } else {
                    clipped - kappa
                }
            } else {
                df[..k].copy_from_slice(dl);
                z2 - 1.0
            };
            for i in 0..nf {
                sc[i] = 0.5 * resid * df[i];
                for j in 0..=i {
                    let t = tri(i, j);
                    h[t] = self.h[t] + a * (0.5 * df[i] * df[j] - self.h[t]);
                }
            }
        } else {
            let (nu, lam) = (self.theta[k], self.theta.get(k + 1).copied().unwrap_or(0.0));
            let skew = cfg.dist == GarchDist::Skewt;
            let (wt, s_nu, s_lam) = dist::scores(e / s.sqrt(), nu, lam, skew);
            for i in 0..k {
                sc[i] = 0.5 * wt * dl[i];
            }
            sc[k] = (nu - 2.0) * s_nu;
            if skew {
                sc[k + 1] = s_lam;
            }
            for i in 0..nf {
                for j in 0..=i {
                    let t = tri(i, j);
                    h[t] = self.h[t] + a * (sc[i] * sc[j] - self.h[t]);
                }
            }
        }
        if !(mean_e2.is_finite()
            && kappa.is_finite()
            && slope.is_finite()
            && (!DECAY || (w2_sum.is_finite() && mean_z4.is_finite()))
            && h.iter().all(|v| v.is_finite()))
        {
            return;
        }
        self.w_sum = w_sum;
        self.w2_sum = w2_sum;
        self.mean_z4 = mean_z4;
        self.mean_e2 = mean_e2;
        self.kappa = kappa;
        self.slope = slope;
        self.h.copy_from_slice(h);
        for (m, v) in self.xbar.iter_mut().zip(x) {
            *m += a * (v - *m);
        }
        if vol == GarchVol::Egarch {
            self.zbins[guard::bin(e / s.sqrt())] += w;
        }
        if !replay {
            self.step(cfg, a, &sc[..nf]);
        }
        self.filter.push(vol, e, s, dl);
    }

    /// The step `θ ← Proj(θ + a H⁻¹ g)` at gain `a`, projected in `H`'s
    /// metric onto the form's set (EGARCH's box, [`super::fit::egarch_set`],
    /// then cut back to keep its filter contracting, [`guard`]); none where
    /// `H` is not positive definite
    /// or the step would leave a parameter that is not a number. No step is
    /// refused on a running mean: such a mean holds each past row at the
    /// parameters of its time, so once it crosses its bound it refuses every
    /// step one way and takes every step the other, a ratchet driven by the
    /// score's noise.
    fn step(&mut self, cfg: &GarchCfg, a: f64, sc: &[f64]) {
        let (vol, k, nf) = (cfg.vol, cfg.k(), cfg.n_free());
        let mut hm = unpack(&self.h, nf);
        for i in 0..nf {
            hm[i * nf + i] += STEP_RIDGE * hm[i * nf + i].abs();
        }
        let Some(dir) = chol_solve(&hm, nf, sc) else {
            return;
        };
        let mv: Vec<f64> = dir.iter().map(|d| a * d).collect();
        let th = &self.theta;
        let new = if cfg.variance_targeting {
            let prop = [th[1] + mv[0], th[2] + mv[1]];
            let (y, _) = project(&ab_set(), &prop, &hm, 2);
            let (alpha, beta) = stationary(y[0], y[1]);
            vec![self.mean_e2 * (1.0 - alpha - beta), alpha, beta]
        } else {
            let floor = OMEGA_FLOOR_FRAC * self.mean_e2;
            let mut prop: Vec<f64> = th.iter().zip(&mv).map(|(t, m)| t + m).collect();
            let (mut y, shift) = project(&set_of(vol, cfg.q(), floor), &prop, &hm, k);
            exact(vol, &mut y, floor);
            if nf > k {
                // a t: the shape's step, ν − 2 ← (ν − 2) e^{Δs} (and λ), with
                // the move the projection gave it on top
                prop[k] = 2.0 + (th[k] - 2.0) * math::exp((mv[k] + shift[0]).min(700.0));
                if nf > k + 1 {
                    prop[k + 1] = th[k + 1] + mv[k + 1] + shift[1];
                }
                clip_shape(&mut prop[k..]);
            }
            prop[..k].copy_from_slice(&y);
            prop
        };
        if !new.iter().all(|v| v.is_finite()) {
            return;
        }
        // EGARCH: the step cut back to keep its filter contracting
        let new = if vol == GarchVol::Egarch {
            guard::cut(&self.theta, &new, &self.zbins)
        } else {
            new
        };
        self.theta = new;
    }

    /// The bytes this series holds: [`super::Garch::series_bytes`] at its
    /// buffer's length.
    pub fn bytes(&self, cfg: &GarchCfg) -> u64 {
        super::Garch::series_bytes(cfg, self.buffer.len())
    }
}

/// The first `kc` coordinates of `prop` onto `set` in the metric of the
/// step's `H` (`nf × nf`, row-major), and the move the rest -- a t's shape,
/// which no constraint binds -- takes from it. With the shape eliminated
/// the metric on the constrained part is the Schur complement `S = H₁₁ −
/// H₁₂ H₂₂⁻¹ H₂₁`, and the shape moves by `−H₂₂⁻¹ H₂₁ (y − prop)`. A point
/// inside is its own projection; one the metric leaves a hair outside by
/// rounding is pushed back in the Euclidean metric.
fn project(set: &HalfSpaces, prop: &[f64], hm: &[f64], kc: usize) -> (Vec<f64>, Vec<f64>) {
    let nf = (hm.len() as f64).sqrt().round() as usize;
    let m = nf - kc;
    let head = &prop[..kc];
    if set.holds(head, 1e-15) {
        return (head.to_vec(), vec![0.0; m]);
    }
    let fallback = || (set.project(head), vec![0.0; m]);
    // W = H₂₂⁻¹ H₂₁ (m × kc), column by column, and S
    let mut wm = vec![0.0; m * kc];
    if m > 0 {
        let h22: Vec<f64> = (0..m * m)
            .map(|q| hm[(kc + q / m) * nf + kc + q % m])
            .collect();
        let Some(l22) = cholesky(&h22, m) else {
            return fallback();
        };
        for c in 0..kc {
            let col: Vec<f64> = (0..m).map(|i| hm[(kc + i) * nf + c]).collect();
            let x = backward(&l22, m, &forward(&l22, m, &col));
            for i in 0..m {
                wm[i * kc + c] = x[i];
            }
        }
    }
    let mut schur = vec![0.0; kc * kc];
    for i in 0..kc {
        for j in 0..kc {
            let cross: f64 = (0..m).map(|q| hm[i * nf + kc + q] * wm[q * kc + j]).sum();
            schur[i * kc + j] = hm[i * nf + j] - cross;
        }
    }
    let Some(mut y) = set.project_metric(head, &schur) else {
        return fallback();
    };
    if !set.holds(&y, 1e-12) {
        y = set.project(&y);
    }
    let shift = (0..m)
        .map(|i| {
            -(0..kc)
                .map(|c| wm[i * kc + c] * (y[c] - head[c]))
                .sum::<f64>()
        })
        .collect();
    (y, shift)
}

/// The process's set made exact on a projected `θ`: the projection meets
/// it only to its tolerance (`10⁻¹²` of each constraint's size), and a
/// weight a hair below 0 times a squared return as large as the inputs
/// allow (`10²⁰⁰`) takes the variance below 0 (review 2026-11-23,
/// GARCH-12). `ω` at least its floor; GARCH's `α, β ≥ 0` and `α + β ≤ 1 −
/// 10⁻⁴`; GJR's `α ≥ 0`, `α + γ ≥ 0` (as `γ ≥ −α`, which rounds to an exact
/// 0 sum), `β ≥ 0` and `α + γ/2 + β ≤ 1 − 10⁻⁴`; FIGARCH's `φ ≥ 0`, `0 ≤ d
/// ≤ 1 − 10⁻⁴`, `2φ + d ≤ 1` and `0 ≤ β ≤ φ + d`, whose weights' own
/// rounding the filter takes care of ([`super::filter`]). EGARCH's
/// variance is an exponential; its box, `0 ≤ α ≤ 1`, `|γ| ≤ 1` and `0 ≤ β
/// ≤ 1 − 10⁻⁴`, is made exact too, as the guard reads it.
///
/// GARCH's and GJR's bound on the sum, which keeps the process stationary
/// with a margin of `10⁻⁴`, is held to the projection's own tolerance
/// rather than made exact: a sum a hair past it is no threat, and a point
/// the projection left inside its tolerance keeps its bits. A sum past it
/// by more is cut back to the bound: `β` first, then, where the news terms
/// alone are past it, `α` (and GJR's `γ` with it, scaled, which keeps `α +
/// γ ≥ 0`). The projection's tolerance is relative to its point's scale,
/// which in the step's metric `ω` sets: after a squared return at the input
/// bound `ω` is near `10¹⁹⁵`, and the projected `α` and `β` were its
/// rounding, `10¹⁶⁷` to `10¹⁸⁰`, outside the set and never brought back,
/// so the state was refused at its load.
pub(super) fn exact(vol: GarchVol, y: &mut [f64], floor: f64) {
    if !y.iter().all(|v| v.is_finite()) {
        return;
    }
    match vol {
        // inputs, after the process's parameters, are held at 0 or above
        // under GARCH and GJR (`π ≥ 0`), and free under EGARCH
        GarchVol::Garch => {
            y[0] = y[0].max(floor);
            (y[1], y[2]) = stationary(y[1], y[2]);
            y[3..].iter_mut().for_each(|p| *p = p.max(0.0));
        }
        GarchVol::Gjr => {
            y[0] = y[0].max(floor);
            y[1] = y[1].max(0.0);
            y[2] = y[2].max(-y[1]);
            y[3] = y[3].max(0.0);
            // `α + γ/2 ≥ α/2 ≥ 0` once `γ ≥ −α`
            let news = y[1] + 0.5 * y[2];
            let top = 1.0 - super::fit::MARGIN;
            if past(news + y[3], top) {
                if news > top {
                    let cut = top / news;
                    y[1] *= cut;
                    y[2] *= cut;
                    y[3] = 0.0;
                } else {
                    y[3] = top - news;
                }
            }
            y[4..].iter_mut().for_each(|p| *p = p.max(0.0));
        }
        GarchVol::Figarch => {
            y[0] = y[0].max(floor);
            y[2] = y[2].clamp(0.0, super::fit::D_MAX);
            y[1] = y[1].clamp(0.0, 0.5 * (1.0 - y[2]));
            y[3] = y[3].clamp(0.0, y[1] + y[2]);
        }
        GarchVol::Egarch => {
            // the box alone, which the guard reads: `0 ≤ α ≤ 1`, `|γ| ≤ 1`,
            // `0 ≤ β ≤ 1 − 10⁻⁴`
            y[1] = y[1].clamp(0.0, 1.0);
            y[2] = y[2].clamp(-1.0, 1.0);
            y[3] = y[3].clamp(0.0, 1.0 - super::fit::MARGIN);
        }
    }
}

/// GARCH's `(α, β)` on its set ([`exact`]): `α, β ≥ 0` exactly, `α + β ≤
/// 1 − 10⁻⁴` to the projection's tolerance. The variance-targeted form's
/// free pair too.
fn stationary(alpha: f64, beta: f64) -> (f64, f64) {
    let (alpha, beta) = (alpha.max(0.0), beta.max(0.0));
    let top = 1.0 - super::fit::MARGIN;
    if !past(alpha + beta, top) {
        return (alpha, beta);
    }
    let alpha = alpha.min(top);
    (alpha, top - alpha)
}

/// Whether a sum of parameters at 0 or above is past its bound `top` by
/// more than the projection meets a constraint to, `10⁻¹²` of its size
/// ([`HalfSpaces::holds`]).
fn past(sum: f64, top: f64) -> bool {
    sum - top > 1e-12 * (sum + top)
}

/// The power of two a series' residuals are read at from its start
/// ([`Series::unit`]), its rows' mean square `v` given: 0 where `v²` and
/// `1/v²` are both normal numbers, which every entry of the start's
/// information then is; else the exponent that brings `v` near 1. EGARCH's
/// information is in `ln s`, at any scale a number, so 0.
fn unit_for(vol: GarchVol, v: f64) -> i32 {
    let fits = (v * v).is_normal() && (1.0 / (v * v)).is_normal();
    if vol == GarchVol::Egarch || fits || !(v > 0.0 && v.is_finite()) {
        return 0;
    }
    // v = m·2^e with m in [1, 2): e from the bits (a subnormal's from its
    // value scaled up first), and the residuals' power −e/2
    let e = if v.is_normal() {
        ((v.to_bits() >> 52) & 0x7ff) as i32 - 1023
    } else {
        ((v * f64::from_bits(((1023 + 64) as u64) << 52)).to_bits() >> 52 & 0x7ff) as i32
            - 1023
            - 64
    };
    -e.div_euclid(2)
}

/// The rows a target's start may buffer: its share of what
/// `max_state_bytes` holds, the most at which every target's series and the
/// model's own bytes fit under it ([`super::Garch::state_bytes`]); and for
/// FIGARCH at most [`super::FIGARCH_TRY_WORK`] over its lags, the rows
/// whose likelihood one evaluation of its try reads.
pub(super) fn bound(cfg: &GarchCfg) -> u64 {
    let share = cfg.cap().saturating_sub(16) / cfg.n_targets as u64;
    let by_bytes = share
        .saturating_sub(super::Garch::series_bytes(cfg, 0) - 8 * cfg.truncation() as u64)
        / (16 + 8 * cfg.q() as u64);
    match cfg.vol {
        GarchVol::Figarch => by_bytes.min(super::figarch_try_rows(cfg.truncation())),
        _ => by_bytes,
    }
}

#[cfg(test)]
#[path = "series_tests_o.rs"]
mod tests_o;

#[cfg(test)]
#[path = "series_as_tests.rs"]
mod as_tests;
