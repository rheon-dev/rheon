//! Column forms of a tree's nodes in a saved state.
//!
//! A tree keeps its nodes in arrays of structs, and serde writes each struct
//! as a map that spells every field's name. In a forest of a few thousand
//! leaves, the names were half the file (`arf_classifier`: 294 KB of names
//! in a 541 KB file at 100,000 rows). Here each field of a node array is
//! written once, as a column: one entry a node. A field that holds a list a
//! node is written as the lengths, one a node, and the values end to end.
//! An optional list writes a null length where the node holds none.
//!
//! Decoding checks that the columns agree in length and that each list of
//! lengths sums to its values, and refuses the state otherwise. Whether the
//! lengths fit the model's shape (a leaf's counts against its classes, a
//! link against the arrays) is left to the model's own soundness check,
//! which runs on every load.

use serde::{Deserialize, Serialize};

use crate::hoeffding_tree_classifier::observer::GaussianObs;
use crate::hoeffding_tree_regressor::qo::{QoAdaptive, QoObserver, QoSlot, TargetVar};

/// A link to a node, written as one integer: a leaf's index `i` as `i`, a
/// branch's index `i` as `-1 - i`.
pub(crate) fn link(leaf: bool, idx: u32) -> i64 {
    if leaf {
        i64::from(idx)
    } else {
        -1 - i64::from(idx)
    }
}

/// The node a link names: `(true, i)` for leaf `i`, `(false, i)` for branch `i`.
pub(crate) fn unlink(code: i64) -> Result<(bool, u32), String> {
    let (leaf, idx) = if code >= 0 {
        (true, code)
    } else {
        (false, -1 - code)
    };
    u32::try_from(idx).map(|i| (leaf, i)).map_err(|_| {
        format!("a node link {code} is out of range. Load an undamaged copy of the file.")
    })
}

/// The lengths of `rows` and their values end to end.
pub(crate) fn flatten<'a, T: Copy + 'a>(
    rows: impl Iterator<Item = &'a [T]>,
    lens: &mut Vec<u32>,
    flat: &mut Vec<T>,
) {
    for r in rows {
        lens.push(u32::try_from(r.len()).unwrap_or(u32::MAX));
        flat.extend_from_slice(r);
    }
}

/// Reads lists back from their lengths and values, in order.
pub(crate) struct Lists<'a, T> {
    flat: &'a [T],
    at: usize,
    what: &'static str,
}

impl<'a, T: Copy> Lists<'a, T> {
    /// Checks that `lens` sums to `flat`'s length.
    pub(crate) fn new(lens: &[u32], flat: &'a [T], what: &'static str) -> Result<Self, String> {
        let total: u64 = lens.iter().map(|&n| u64::from(n)).sum();
        if total != flat.len() as u64 {
            return Err(format!(
                "{what}: the lengths sum to {total} but {} values are written. Load an undamaged copy of the file.",
                flat.len()
            ));
        }
        Ok(Self { flat, at: 0, what })
    }

    /// The next list, of `n` values.
    pub(crate) fn take(&mut self, n: u32) -> Result<&'a [T], String> {
        let end = self.at + n as usize;
        let s = self.flat.get(self.at..end).ok_or_else(|| {
            format!(
                "{}: a list runs past its values. Load an undamaged copy of the file.",
                self.what
            )
        })?;
        self.at = end;
        Ok(s)
    }
}

/// Whether every one of `lens` equals `n`.
pub(crate) fn all_of_len(n: usize, lens: &[usize]) -> bool {
    lens.iter().all(|&l| l == n)
}

/// A node array's branches: a split feature, its threshold and two links.
#[derive(Debug, Default, Serialize, Deserialize)]
pub(crate) struct BranchCols {
    pub feature: Vec<u32>,
    pub threshold: Vec<f64>,
    pub left: Vec<i64>,
    pub right: Vec<i64>,
}

impl BranchCols {
    pub(crate) fn push(&mut self, feature: u32, threshold: f64, left: i64, right: i64) {
        self.feature.push(feature);
        self.threshold.push(threshold);
        self.left.push(left);
        self.right.push(right);
    }

    /// The number of branches, once the four columns agree.
    pub(crate) fn len(&self) -> Result<usize, String> {
        let n = self.feature.len();
        if all_of_len(
            n,
            &[self.threshold.len(), self.left.len(), self.right.len()],
        ) {
            Ok(n)
        } else {
            Err(
                "branches: the columns differ in length. Load an undamaged copy of the file."
                    .into(),
            )
        }
    }
}

/// Weighted mean and variance statistics ([`TargetVar`]), a column a field.
#[derive(Debug, Default, Serialize, Deserialize)]
pub(crate) struct VarCols {
    pub n: Vec<f64>,
    pub mean: Vec<f64>,
    pub s: Vec<f64>,
}

impl VarCols {
    pub(crate) fn push(&mut self, v: &TargetVar) {
        self.n.push(v.n);
        self.mean.push(v.mean);
        self.s.push(v.s);
    }

    pub(crate) fn len(&self, what: &str) -> Result<usize, String> {
        let n = self.n.len();
        if all_of_len(n, &[self.mean.len(), self.s.len()]) {
            Ok(n)
        } else {
            Err(format!(
                "{what}: the columns differ in length. Load an undamaged copy of the file."
            ))
        }
    }

    pub(crate) fn get(&self, i: usize) -> TargetVar {
        TargetVar {
            n: self.n[i],
            mean: self.mean[i],
            s: self.s[i],
        }
    }
}

/// Per-class Gaussian observers ([`GaussianObs`]) of the leaves that keep
/// them: how many each leaf keeps (null where it keeps none), and their
/// fields end to end.
#[derive(Debug, Default, Serialize, Deserialize)]
pub(crate) struct GaussCols {
    pub per: Vec<Option<u32>>,
    pub n: Vec<f64>,
    pub mean: Vec<f64>,
    pub s: Vec<f64>,
    pub min: Vec<f64>,
    pub max: Vec<f64>,
}

impl GaussCols {
    pub(crate) fn push(&mut self, obs: Option<&[GaussianObs]>) {
        self.per
            .push(obs.map(|o| u32::try_from(o.len()).unwrap_or(u32::MAX)));
        for o in obs.into_iter().flatten() {
            self.n.push(o.n);
            self.mean.push(o.mean);
            self.s.push(o.s);
            self.min.push(o.min);
            self.max.push(o.max);
        }
    }

    /// The observers, a leaf at a time, once the columns agree.
    pub(crate) fn read(&self) -> Result<Vec<Option<Vec<GaussianObs>>>, String> {
        let k = self.n.len();
        if !all_of_len(
            k,
            &[
                self.mean.len(),
                self.s.len(),
                self.min.len(),
                self.max.len(),
            ],
        ) {
            return Err(
                "observers: the columns differ in length. Load an undamaged copy of the file."
                    .into(),
            );
        }
        let total: u64 = self.per.iter().flatten().map(|&n| u64::from(n)).sum();
        if total != k as u64 {
            return Err(format!(
                "observers: the counts sum to {total} but {k} observers are written. Load an undamaged copy of the file."
            ));
        }
        let mut at = 0usize;
        Ok(self
            .per
            .iter()
            .map(|p| {
                p.map(|n| {
                    let out = (at..at + n as usize)
                        .map(|i| GaussianObs {
                            n: self.n[i],
                            mean: self.mean[i],
                            s: self.s[i],
                            min: self.min[i],
                            max: self.max[i],
                        })
                        .collect();
                    at += n as usize;
                    out
                })
            })
            .collect())
    }
}

/// Quantization observers ([`QoObserver`]) of the nodes that keep them: how
/// many a node keeps (null where it keeps none); a column an observer for
/// its slot count and adaptive radius (null under a fixed radius); whether
/// each adaptive radius is still provisional, one an adaptive observer; and
/// the slots' fields end to end.
#[derive(Debug, Default, Serialize, Deserialize)]
pub(crate) struct QoCols {
    pub per: Vec<Option<u32>>,
    pub slots: Vec<u32>,
    pub radius: Vec<Option<f64>>,
    pub provisional: Vec<bool>,
    pub idx: Vec<i64>,
    pub x_mean: Vec<f64>,
    pub y: VarCols,
    pub w2: Vec<f64>,
}

impl QoCols {
    pub(crate) fn push(&mut self, obs: Option<&[QoObserver]>) {
        self.per
            .push(obs.map(|o| u32::try_from(o.len()).unwrap_or(u32::MAX)));
        for o in obs.into_iter().flatten() {
            self.slots
                .push(u32::try_from(o.slots.len()).unwrap_or(u32::MAX));
            self.radius.push(o.adaptive.as_ref().map(|a| a.radius));
            if let Some(a) = &o.adaptive {
                self.provisional.push(a.provisional);
            }
            for s in &o.slots {
                self.idx.push(s.idx);
                self.x_mean.push(s.x_mean);
                self.y.push(&s.y_var);
                self.w2.push(s.w2);
            }
        }
    }

    /// The observers, a node at a time, once the columns agree.
    pub(crate) fn read(&self) -> Result<Vec<Option<Vec<QoObserver>>>, String> {
        let n_obs: u64 = self.per.iter().flatten().map(|&n| u64::from(n)).sum();
        if n_obs != self.slots.len() as u64 || self.slots.len() != self.radius.len() {
            return Err("observers: the counts and the observer columns disagree. Load an undamaged copy of the file.".into());
        }
        if self.radius.iter().filter(|r| r.is_some()).count() != self.provisional.len() {
            return Err("observers: the adaptive radii and their phases disagree. Load an undamaged copy of the file.".into());
        }
        let k = self.idx.len();
        if !all_of_len(
            k,
            &[self.x_mean.len(), self.w2.len(), self.y.len("observers")?],
        ) {
            return Err(
                "observers: the slot columns differ in length. Load an undamaged copy of the file."
                    .into(),
            );
        }
        let total: u64 = self.slots.iter().map(|&n| u64::from(n)).sum();
        if total != k as u64 {
            return Err(format!(
                "observers: the slot counts sum to {total} but {k} slots are written. Load an undamaged copy of the file."
            ));
        }
        let (mut o, mut prov, mut at) = (0usize, 0usize, 0usize);
        let mut node = |n: u32| -> Vec<QoObserver> {
            (0..n)
                .map(|_| {
                    let adaptive = self.radius[o].map(|radius| {
                        let a = QoAdaptive {
                            radius,
                            provisional: self.provisional[prov],
                        };
                        prov += 1;
                        a
                    });
                    let m = self.slots[o] as usize;
                    o += 1;
                    let slots = (at..at + m)
                        .map(|i| QoSlot {
                            idx: self.idx[i],
                            x_mean: self.x_mean[i],
                            y_var: self.y.get(i),
                            w2: self.w2[i],
                        })
                        .collect();
                    at += m;
                    QoObserver { slots, adaptive }
                })
                .collect()
        };
        Ok(self.per.iter().map(|p| p.map(&mut node)).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_link_reads_back_as_written() {
        for (leaf, i) in [
            (true, 0),
            (true, 7),
            (false, 0),
            (false, 7),
            (true, u32::MAX),
            (false, u32::MAX),
        ] {
            assert_eq!(unlink(link(leaf, i)), Ok((leaf, i)));
        }
        assert_eq!(link(true, 3), 3);
        assert_eq!(link(false, 3), -4);
        assert!(unlink(i64::from(u32::MAX) + 1).is_err());
        assert!(unlink(-2 - i64::from(u32::MAX)).is_err());
    }

    #[test]
    fn lists_read_back_and_refuse_a_wrong_total() {
        let rows: [&[f64]; 3] = [&[1.0, 2.0], &[], &[3.0]];
        let (mut lens, mut flat) = (Vec::new(), Vec::new());
        flatten(rows.iter().copied(), &mut lens, &mut flat);
        assert_eq!(lens, [2, 0, 1]);
        let mut l = Lists::new(&lens, &flat, "x").unwrap();
        for r in rows {
            assert_eq!(l.take(r.len() as u32).unwrap(), r);
        }
        assert!(Lists::new(&[2, 2], &flat, "x").is_err());
        assert!(Lists::new(&[1], &flat, "x").is_err());
    }

    #[test]
    fn gaussian_observers_read_back_and_refuse_a_mismatch() {
        let o = |n: f64| GaussianObs {
            n,
            mean: n + 0.5,
            s: 2.0 * n,
            min: -n,
            max: n,
        };
        let rows = [
            Some(vec![o(1.0), o(2.0)]),
            None,
            Some(vec![]),
            Some(vec![o(3.0)]),
        ];
        let mut c = GaussCols::default();
        for r in &rows {
            c.push(r.as_deref());
        }
        assert_eq!(c.read().unwrap(), rows);
        let mut short = GaussCols::default();
        short.push(Some(&[o(1.0)]));
        short.max.clear();
        assert!(short.read().is_err());
        let mut over = GaussCols::default();
        over.push(Some(&[o(1.0)]));
        over.per[0] = Some(2);
        assert!(over.read().is_err());
    }

    #[test]
    fn quantization_observers_read_back_and_refuse_a_mismatch() {
        let slot = |i: i64| QoSlot {
            idx: i,
            x_mean: i as f64 * 0.25,
            y_var: TargetVar {
                n: 1.0 + i as f64,
                mean: -1.0,
                s: 0.5,
            },
            w2: 1.0,
        };
        let fixed = QoObserver {
            slots: vec![slot(1), slot(2)],
            adaptive: None,
        };
        let adaptive = |provisional| QoObserver {
            slots: vec![slot(-3)],
            adaptive: Some(QoAdaptive {
                radius: 0.5,
                provisional,
            }),
        };
        let rows = [
            Some(vec![fixed.clone(), adaptive(true)]),
            None,
            Some(vec![
                adaptive(false),
                QoObserver {
                    slots: vec![],
                    adaptive: None,
                },
            ]),
        ];
        let mut c = QoCols::default();
        for r in &rows {
            c.push(r.as_deref());
        }
        assert_eq!(c.read().unwrap(), rows);
        let mut bad = QoCols::default();
        bad.push(Some(&[adaptive(true)]));
        bad.provisional.clear();
        assert!(bad.read().is_err());
        let mut bad = QoCols::default();
        bad.push(Some(&[fixed]));
        bad.slots[0] = 3;
        assert!(bad.read().is_err());
    }

    /// The observers' counts, their slot counts and their radii are one
    /// entry an observer: a state where any one disagrees is refused.
    #[test]
    fn observer_columns_of_unlike_length_are_refused() {
        let one = || {
            let mut c = QoCols::default();
            c.push(Some(&[QoObserver {
                slots: Vec::new(),
                adaptive: None,
            }]));
            c
        };
        assert!(one().read().is_ok());
        let mut counted = one();
        counted.per[0] = Some(2);
        let mut radii = one();
        radii.radius.push(None);
        for bad in [counted, radii] {
            assert!(bad.read().is_err(), "{bad:?}");
        }
    }
}
