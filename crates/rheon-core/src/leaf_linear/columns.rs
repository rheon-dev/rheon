//! The column form of a node array's linear models (`crate::tree_columns`).
//!
//! A node array that keeps an optional [`LeafLinear`] a node writes them all
//! at once here, a field a column, rather than a map a model that spells
//! every field's name.

use serde::{Deserialize, Serialize};

use super::{LeafLinear, LeafLinearInner, PerceptronLeaf, RidgeLeaf};
use crate::tree_columns::{Lists, VarCols, all_of_len};

/// A perceptron's code in [`LinearCols::kind`].
const PERCEPTRON: u8 = 0;
/// A ridge leaf's code in [`LinearCols::kind`].
const RIDGE: u8 = 1;

/// Optional linear models, one a node: each model's family (null where the
/// node keeps none, 0 a perceptron, 1 ridge regression), the fields every
/// model keeps, one a model, and each family's own fields, one a model of
/// that family. A field that holds a list writes the lengths and the values
/// end to end.
#[derive(Debug, Default, Serialize, Deserialize)]
pub(crate) struct LinearCols {
    kind: Vec<Option<u8>>,
    fmse_mean: Vec<f64>,
    fmse_model: Vec<f64>,
    resid: VarCols,
    resid_w2: Vec<f64>,
    perceptron: PerceptronCols,
    ridge: RidgeCols,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct PerceptronCols {
    w_sum: Vec<f64>,
    bias: Vec<f64>,
    weights_len: Vec<u32>,
    weights: Vec<f64>,
    x_mean_len: Vec<u32>,
    x_mean: Vec<f64>,
    x_s_len: Vec<u32>,
    x_s: Vec<f64>,
    y_mean: Vec<f64>,
    y_s: Vec<f64>,
    #[serde(default, skip_serializing_if = "crate::own_size::unit")]
    own_size: Vec<f64>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct RidgeCols {
    w_sum: Vec<f64>,
    y_mean: Vec<f64>,
    x_mean_len: Vec<u32>,
    x_mean: Vec<f64>,
    c_xx_len: Vec<u32>,
    c_xx: Vec<f64>,
    c_xy_len: Vec<u32>,
    c_xy: Vec<f64>,
    intercept: Vec<f64>,
    coef_len: Vec<u32>,
    coef: Vec<f64>,
    prior_coef_len: Vec<u32>,
    prior_coef: Vec<f64>,
    #[serde(default, skip_serializing_if = "crate::own_size::unit")]
    own_size: Vec<f64>,
}

fn put(v: &[f64], lens: &mut Vec<u32>, flat: &mut Vec<f64>) {
    lens.push(u32::try_from(v.len()).unwrap_or(u32::MAX));
    flat.extend_from_slice(v);
}

impl LinearCols {
    /// The number of nodes written.
    pub(crate) fn len(&self) -> usize {
        self.kind.len()
    }

    /// Appends a node's model, or its absence.
    pub(crate) fn push(&mut self, m: Option<&LeafLinear>) {
        let Some(m) = m else {
            self.kind.push(None);
            return;
        };
        self.fmse_mean.push(m.fmse_mean);
        self.fmse_model.push(m.fmse_model);
        self.resid.push(&m.resid_stats);
        self.resid_w2.push(m.resid_w2);
        match &m.inner {
            LeafLinearInner::Perceptron(p) => {
                self.kind.push(Some(PERCEPTRON));
                let c = &mut self.perceptron;
                c.w_sum.push(p.w_sum);
                c.bias.push(p.bias);
                put(&p.weights, &mut c.weights_len, &mut c.weights);
                put(&p.x_mean, &mut c.x_mean_len, &mut c.x_mean);
                put(&p.x_s, &mut c.x_s_len, &mut c.x_s);
                c.y_mean.push(p.y_mean);
                c.y_s.push(p.y_s);
                c.own_size.push(p.own_size);
            }
            LeafLinearInner::Ridge(r) => {
                self.kind.push(Some(RIDGE));
                let c = &mut self.ridge;
                c.w_sum.push(r.w_sum);
                c.y_mean.push(r.y_mean);
                put(&r.x_mean, &mut c.x_mean_len, &mut c.x_mean);
                put(&r.c_xx, &mut c.c_xx_len, &mut c.c_xx);
                put(&r.c_xy, &mut c.c_xy_len, &mut c.c_xy);
                c.intercept.push(r.intercept);
                put(&r.coef, &mut c.coef_len, &mut c.coef);
                put(&r.prior_coef, &mut c.prior_coef_len, &mut c.prior_coef);
                c.own_size.push(r.own_size);
            }
        }
    }

    /// The models, a node at a time, once the columns agree.
    pub(crate) fn read(&self) -> Result<Vec<Option<LeafLinear>>, String> {
        let bad = |what: &str| Err(format!("linear models: {what}"));
        let n_models = self.kind.iter().flatten().count();
        if !all_of_len(
            n_models,
            &[
                self.fmse_mean.len(),
                self.fmse_model.len(),
                self.resid.len("linear models")?,
                self.resid_w2.len(),
            ],
        ) {
            return bad("the columns differ in length");
        }
        let n_p = self.kind.iter().filter(|k| **k == Some(PERCEPTRON)).count();
        let n_r = self.kind.iter().filter(|k| **k == Some(RIDGE)).count();
        if n_p + n_r != n_models {
            return bad("a family code is unknown");
        }
        let p = &self.perceptron;
        if !all_of_len(
            n_p,
            &[
                p.w_sum.len(),
                p.bias.len(),
                p.weights_len.len(),
                p.x_mean_len.len(),
                p.x_s_len.len(),
                p.y_mean.len(),
                p.y_s.len(),
            ],
        ) || (!p.own_size.is_empty() && p.own_size.len() != n_p)
        {
            return bad("the perceptron columns differ in length");
        }
        let r = &self.ridge;
        if !all_of_len(
            n_r,
            &[
                r.w_sum.len(),
                r.y_mean.len(),
                r.x_mean_len.len(),
                r.c_xx_len.len(),
                r.c_xy_len.len(),
                r.intercept.len(),
                r.coef_len.len(),
                r.prior_coef_len.len(),
            ],
        ) || (!r.own_size.is_empty() && r.own_size.len() != n_r)
        {
            return bad("the ridge columns differ in length");
        }
        let mut p_weights = Lists::new(&p.weights_len, &p.weights, "perceptron weights")?;
        let mut p_x_mean = Lists::new(&p.x_mean_len, &p.x_mean, "perceptron means")?;
        let mut p_x_s = Lists::new(&p.x_s_len, &p.x_s, "perceptron spreads")?;
        let mut r_x_mean = Lists::new(&r.x_mean_len, &r.x_mean, "ridge means")?;
        let mut r_c_xx = Lists::new(&r.c_xx_len, &r.c_xx, "ridge covariances")?;
        let mut r_c_xy = Lists::new(&r.c_xy_len, &r.c_xy, "ridge cross covariances")?;
        let mut r_coef = Lists::new(&r.coef_len, &r.coef, "ridge coefficients")?;
        let mut r_prior = Lists::new(&r.prior_coef_len, &r.prior_coef, "ridge priors")?;
        let (mut m, mut ip, mut ir) = (0usize, 0usize, 0usize);
        let mut out = Vec::with_capacity(self.kind.len());
        for k in &self.kind {
            let Some(k) = *k else {
                out.push(None);
                continue;
            };
            let inner = if k == PERCEPTRON {
                let i = ip;
                ip += 1;
                LeafLinearInner::Perceptron(PerceptronLeaf {
                    w_sum: p.w_sum[i],
                    bias: p.bias[i],
                    weights: p_weights.take(p.weights_len[i])?.to_vec(),
                    x_mean: p_x_mean.take(p.x_mean_len[i])?.to_vec(),
                    x_s: p_x_s.take(p.x_s_len[i])?.to_vec(),
                    y_mean: p.y_mean[i],
                    y_s: p.y_s[i],
                    own_size: p.own_size.get(i).copied().unwrap_or(1.0),
                })
            } else {
                let i = ir;
                ir += 1;
                LeafLinearInner::Ridge(RidgeLeaf {
                    w_sum: r.w_sum[i],
                    y_mean: r.y_mean[i],
                    x_mean: r_x_mean.take(r.x_mean_len[i])?.to_vec(),
                    c_xx: r_c_xx.take(r.c_xx_len[i])?.to_vec(),
                    c_xy: r_c_xy.take(r.c_xy_len[i])?.to_vec(),
                    intercept: r.intercept[i],
                    coef: r_coef.take(r.coef_len[i])?.to_vec(),
                    prior_coef: r_prior.take(r.prior_coef_len[i])?.to_vec(),
                    own_size: r.own_size.get(i).copied().unwrap_or(1.0),
                })
            };
            out.push(Some(LeafLinear {
                inner,
                fmse_mean: self.fmse_mean[m],
                fmse_model: self.fmse_model[m],
                resid_stats: self.resid.get(m),
                resid_w2: self.resid_w2[m],
            }));
            m += 1;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{LeafLinearCfg, LeafLinearKind, RegLeafPrediction};
    use super::*;

    fn grown(kind: LeafLinearKind, standardize: bool) -> LeafLinear {
        let cfg = LeafLinearCfg {
            kind,
            standardize,
            ..LeafLinearCfg::default()
        };
        let mut m = LeafLinear::new(2, &cfg);
        for i in 0..20 {
            let x = [f64::from(i) * 0.1, f64::from(i % 3)];
            let y = 1.0 + 2.0 * x[0] - x[1];
            m.update(&x, y, 1.0, 0.5, i > 0, RegLeafPrediction::Adaptive, &cfg);
        }
        m
    }

    #[test]
    fn linear_models_read_back_and_refuse_a_mismatch() {
        let rows = [
            Some(grown(LeafLinearKind::Perceptron, true)),
            None,
            Some(grown(LeafLinearKind::Ridge, true)),
            Some(grown(LeafLinearKind::Perceptron, false)),
        ];
        let mut c = LinearCols::default();
        for r in &rows {
            c.push(r.as_ref());
        }
        assert_eq!(c.read().unwrap(), rows);
        let mut bad = LinearCols::default();
        bad.push(rows[2].as_ref());
        bad.ridge.coef.pop();
        assert!(bad.read().is_err());
        let mut bad = LinearCols::default();
        bad.push(rows[0].as_ref());
        bad.kind[0] = Some(2);
        assert!(bad.read().is_err());
    }
}

#[cfg(test)]
mod mutant_tests;
