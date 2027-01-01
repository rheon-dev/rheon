//! The sketches a robust fit's residual scale is read from: what each loss
//! keeps one of a target, and what a restored state's are held to.

#[cfg(doc)]
use super::RobustCfg;
use super::{HuberScale, NORMAL_Q3};

use crate::{EwQuantile, IQR_BAND_OCTAVES, SignedEwQuantile};

/// A target's MAD scale from its sketch of `|e|`: the median over
/// [`NORMAL_Q3`], once it is finite and above 0. `None` before any
/// residual, or while at least half the weight is on residuals of exactly
/// 0: no scale to judge an outlier against (the module docs).
pub(crate) fn mad_scale(q: &EwQuantile) -> Option<f64> {
    let s = q.get(0)? / NORMAL_Q3;
    (s > 0.0 && s.is_finite()).then_some(s)
}

/// The octaves a MAD sketch keeps either side of its median's bucket
/// ([`EwQuantile::bounded`]): 16 octaves in all, so a median that falls
/// from the start-up residuals to the noise's by up to a factor of 2^16
/// folds nothing it later reads (docs/PLAN.md task 271 (b)).
pub const MAD_BAND_OCTAVES: u32 = 8;

/// One signed residual sketch per target for `quantile` under [`HuberScale::Mad`],
/// none under [`HuberScale::Rms`].
pub(crate) fn iqr_sketches(scale: HuberScale, anchored: bool, n: usize) -> Vec<SignedEwQuantile> {
    match scale {
        HuberScale::Mad => vec![
            if anchored {
                SignedEwQuantile::anchored(IQR_BAND_OCTAVES)
            } else {
                SignedEwQuantile::bounded(IQR_BAND_OCTAVES)
            }
            .expect("IQR band in range");
            n
        ],
        HuberScale::Rms => Vec::new(),
    }
}

/// Whether a restored `quantile` state's signed residual sketches match its scale
/// and anchoring setting.
pub(crate) fn iqr_sketches_fit(
    scale: HuberScale,
    anchored: bool,
    n: usize,
    q: &[SignedEwQuantile],
) -> bool {
    match scale {
        HuberScale::Mad => {
            q.len() == n
                && q.iter()
                    .all(|s| s.has_shape() && s.is_anchored() == anchored)
        }
        HuberScale::Rms => q.is_empty(),
    }
}

/// One sketch of `|e|` per target under the MAD, none under the RMS;
/// anchored ([`EwQuantile::anchored`], the grid fixed at 1 until a refit
/// anchors it) where the cfg says so ([`RobustCfg::mad_anchor`]).
pub(crate) fn mad_sketches(scale: HuberScale, anchored: bool, n: usize) -> Vec<EwQuantile> {
    match scale {
        HuberScale::Mad => vec![
            if anchored {
                EwQuantile::anchored(&[0.5], MAD_BAND_OCTAVES)
            } else {
                EwQuantile::bounded(&[0.5], MAD_BAND_OCTAVES)
            }
            .expect("0.5 is in (0, 1) and the band in range");
            n
        ],
        HuberScale::Rms => Vec::new(),
    }
}

/// Whether a restored state's sketches are the ones its scale keeps: `n`
/// sketches at the level 0.5 under the MAD, each one a sketch that can be
/// read and added to and anchored exactly when the cfg says so, and none
/// under the RMS.
pub(crate) fn mad_sketches_fit(
    scale: HuberScale,
    anchored: bool,
    n: usize,
    q: &[EwQuantile],
) -> bool {
    match scale {
        HuberScale::Mad => {
            q.len() == n
                && q.iter().all(|s| {
                    s.levels() == [0.5] && s.has_shape() && s.anchor().is_some() == anchored
                })
        }
        HuberScale::Rms => q.is_empty(),
    }
}
