//! The column form of a target's rules in a saved state
//! (`crate::tree_columns`): each field of the rules written once, a value a
//! rule, rather than a map a rule that spells every field's name. The
//! default rule is written the same way, as a list of one.

use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::{AmRule, RuleLiteral};
use crate::drift::Adwin;
use crate::leaf_linear::LinearCols;
use crate::tree_columns::{Lists, QoCols, VarCols, all_of_len};

/// [`AmRule`]'s fields, a column each. A rule's literals, feature statistics
/// and their squared weights are written as lengths and values end to end.
#[derive(Default, Serialize, Deserialize)]
struct RuleCols {
    literals_len: Vec<u32>,
    literal_feature: Vec<u32>,
    literal_threshold: Vec<f64>,
    literal_upper_bound: Vec<bool>,
    total_weight: Vec<f64>,
    total_w2: Vec<f64>,
    last_expansion_at: Vec<f64>,
    target_stats: VarCols,
    feat_stats_len: Vec<u32>,
    feat_stats: VarCols,
    feat_w2_len: Vec<u32>,
    feat_w2: Vec<f64>,
    linear: LinearCols,
    drift_detector: Vec<Option<Adwin>>,
    splitters: QoCols,
    active_splitter: Vec<bool>,
    last_expansion_w2: Vec<f64>,
}

impl RuleCols {
    fn of<'a>(rules: impl Iterator<Item = &'a AmRule>) -> Self {
        let mut c = Self::default();
        for r in rules {
            c.literals_len
                .push(u32::try_from(r.literals.len()).unwrap_or(u32::MAX));
            for l in &r.literals {
                c.literal_feature.push(l.feature);
                c.literal_threshold.push(l.threshold);
                c.literal_upper_bound.push(l.upper_bound);
            }
            c.total_weight.push(r.total_weight);
            c.total_w2.push(r.total_w2);
            c.last_expansion_at.push(r.last_expansion_at);
            c.target_stats.push(&r.target_stats);
            c.feat_stats_len
                .push(u32::try_from(r.feat_stats.len()).unwrap_or(u32::MAX));
            for v in &r.feat_stats {
                c.feat_stats.push(v);
            }
            c.feat_w2_len
                .push(u32::try_from(r.feat_w2.len()).unwrap_or(u32::MAX));
            c.feat_w2.extend_from_slice(&r.feat_w2);
            c.linear.push(r.linear.as_ref());
            c.drift_detector.push(r.drift_detector.clone());
            c.splitters.push(Some(&r.splitters));
            c.active_splitter.push(r.active_splitter);
            c.last_expansion_w2.push(r.last_expansion_w2);
        }
        c
    }

    fn read(self) -> Result<Vec<AmRule>, String> {
        let n = self.total_weight.len();
        if !all_of_len(
            n,
            &[
                self.literals_len.len(),
                self.total_w2.len(),
                self.last_expansion_at.len(),
                self.target_stats.len("rules")?,
                self.feat_stats_len.len(),
                self.feat_w2_len.len(),
                self.linear.len(),
                self.drift_detector.len(),
                self.splitters.per.len(),
                self.active_splitter.len(),
                self.last_expansion_w2.len(),
            ],
        ) {
            return Err(
                "rules: the columns differ in length. Load an undamaged copy of the file.".into(),
            );
        }
        let n_lit = self.literal_feature.len();
        if !all_of_len(
            n_lit,
            &[self.literal_threshold.len(), self.literal_upper_bound.len()],
        ) {
            return Err(
                "rules: the literal columns differ in length. Load an undamaged copy of the file."
                    .into(),
            );
        }
        let idx: Vec<u32> = (0..u32::try_from(n_lit).unwrap_or(u32::MAX)).collect();
        let mut literals = Lists::new(&self.literals_len, &idx, "rule literals")?;
        let n_feat = self.feat_stats.len("rule feature statistics")?;
        let fidx: Vec<u32> = (0..u32::try_from(n_feat).unwrap_or(u32::MAX)).collect();
        let mut feats = Lists::new(&self.feat_stats_len, &fidx, "rule feature statistics")?;
        let mut feat_w2 = Lists::new(&self.feat_w2_len, &self.feat_w2, "rule squared weights")?;
        let mut linear = self.linear.read()?.into_iter();
        let mut splitters = self.splitters.read()?.into_iter();
        let mut drift = self.drift_detector.into_iter();
        (0..n)
            .map(|i| {
                Ok(AmRule {
                    literals: literals
                        .take(self.literals_len[i])?
                        .iter()
                        .map(|&j| {
                            let j = j as usize;
                            RuleLiteral {
                                feature: self.literal_feature[j],
                                threshold: self.literal_threshold[j],
                                upper_bound: self.literal_upper_bound[j],
                            }
                        })
                        .collect(),
                    total_weight: self.total_weight[i],
                    total_w2: self.total_w2[i],
                    last_expansion_at: self.last_expansion_at[i],
                    target_stats: self.target_stats.get(i),
                    feat_stats: feats
                        .take(self.feat_stats_len[i])?
                        .iter()
                        .map(|&j| self.feat_stats.get(j as usize))
                        .collect(),
                    feat_w2: feat_w2.take(self.feat_w2_len[i])?.to_vec(),
                    linear: linear.next().flatten(),
                    drift_detector: drift.next().flatten(),
                    splitters: splitters.next().flatten().unwrap_or_default(),
                    active_splitter: self.active_splitter[i],
                    last_expansion_w2: self.last_expansion_w2[i],
                })
            })
            .collect()
    }
}

/// `#[serde(with)]` for a target's rules.
pub(super) mod rules {
    use super::*;

    pub(in crate::amrules) fn serialize<S: Serializer>(
        rules: &[AmRule],
        s: S,
    ) -> Result<S::Ok, S::Error> {
        RuleCols::of(rules.iter()).serialize(s)
    }

    pub(in crate::amrules) fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> Result<Vec<AmRule>, D::Error> {
        RuleCols::deserialize(d)?
            .read()
            .map_err(serde::de::Error::custom)
    }
}

/// `#[serde(with)]` for a target's default rule, written as a list of one.
pub(super) mod one_rule {
    use super::*;

    pub(in crate::amrules) fn serialize<S: Serializer>(
        rule: &AmRule,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        RuleCols::of(std::iter::once(rule)).serialize(s)
    }

    pub(in crate::amrules) fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> Result<AmRule, D::Error> {
        let mut rules = RuleCols::deserialize(d)?
            .read()
            .map_err(serde::de::Error::custom)?;
        if rules.len() != 1 {
            return Err(serde::de::Error::custom(
                "the default rule is written as a list of one rule",
            ));
        }
        Ok(rules.remove(0))
    }
}
