//! The settings rheon 2.0.0 held to a count, not to bytes: the lags of
//! `ew_cov` and `marginal`, `rcov`'s rings and strides, the diagnostics'
//! lags (`horizon_rows`, `ljung_box_lags`, `resid_autocorr_lag`), the
//! systems a ridge grid and feature sets solve, `lasso`'s penalty path and
//! `micro`'s clusters (review 584, X3-3). Each sizes a group's state before
//! its first row, so its bytes are known at the call; a setting whose
//! bytes pass the group's cap is said where the spec gives no
//! `max_state_bytes`, and refused where it does. A 2.0.0 spec that gives no
//! cap keeps building: its count ceilings stand, and the refusal at the
//! default waits for the next major version, since it would refuse specs
//! that 2.0.0 took.

use super::{ModelKind, Spec};

/// One setting's bytes in a group: what the spec asks for, and what the
/// setting's default asks for at the same width (none where it has none).
pub(crate) struct Part {
    pub(crate) setting: &'static str,
    pub(crate) bytes: u64,
    default: u64,
}

impl Spec {
    /// The slots a diagnostic keeps a state for in a group: an instance (a
    /// half-life), a target and a ridge or feature set each.
    fn diagnostic_slots(&self) -> u64 {
        (self.decays().map_or(1, |d| d.len()) as u64)
            .saturating_mul(self.m() as u64)
            .saturating_mul(crate::stream::combos(self).len() as u64)
    }

    /// Each count-held setting the spec gives, with its bytes in a group
    /// and its default's. Parts of the group's cap its settings size
    /// ([`Self::settings_parts`]), so a spec that gives `max_state_bytes`
    /// for them is held to it with the rest (review 2026-12-05, IMP-05).
    pub(crate) fn count_held_parts(&self) -> Vec<Part> {
        let mut parts = Vec::new();
        let instances = self.decays().map_or(1, |d| d.len()) as u64;
        let (k, m) = (self.k(), self.m());
        match &self.model {
            ModelKind::EwCov {
                lags: Some(lags), ..
            } => parts.push(Part {
                setting: "lags",
                bytes: rheon_core::EwLagCov::state_bytes(k, lags).saturating_mul(instances),
                default: 0,
            }),
            ModelKind::Marginal {
                lags: Some(lags),
                cross_lags,
                ..
            } => parts.push(Part {
                setting: "lags",
                bytes: rheon_core::marginal_lag_bytes(k, m, lags, cross_lags.as_deref())
                    .saturating_mul(instances),
                default: 0,
            }),
            ModelKind::Rcov {
                jitter,
                max_bandwidth,
                bandwidth,
                preavg_rows,
                noise_stride,
                iv_stride,
                ..
            } if [
                *jitter,
                *max_bandwidth,
                *bandwidth,
                *preavg_rows,
                *noise_stride,
                *iv_stride,
            ]
            .iter()
            .any(Option::is_some) =>
            {
                if let Ok(cfg) = crate::stream::rcov_cfg(self) {
                    let mut plain = self.clone();
                    if let ModelKind::Rcov {
                        jitter,
                        max_bandwidth,
                        bandwidth,
                        preavg_rows,
                        noise_stride,
                        iv_stride,
                        ..
                    } = &mut plain.model
                    {
                        (*jitter, *max_bandwidth, *bandwidth) = (None, None, None);
                        (*preavg_rows, *noise_stride, *iv_stride) = (None, None, None);
                    }
                    let default = crate::stream::rcov_cfg(&plain).map_or(0, |c| c.settings_bytes());
                    parts.push(Part {
                        setting: "rcov's rings and strides",
                        bytes: cfg.settings_bytes().saturating_mul(instances),
                        default: default.saturating_mul(instances),
                    });
                }
            }
            ModelKind::Lasso { penalties, .. } => parts.push(Part {
                setting: "penalties",
                // A coefficient vector a target and penalty, and its
                // selection error.
                bytes: (penalties.len() as u64)
                    .saturating_mul(m as u64)
                    .saturating_mul((k as u64).saturating_add(1))
                    .saturating_mul(8)
                    .saturating_mul(instances),
                default: 0,
            }),
            ModelKind::Micro {
                max_clusters: Some(c),
                ..
            } => {
                // A summary a cluster: its linear and square sums and a
                // header.
                let each = (k as u64).saturating_mul(16).saturating_add(100);
                parts.push(Part {
                    setting: "max_clusters",
                    bytes: (*c as u64).saturating_mul(each).saturating_mul(instances),
                    default: 200u64.saturating_mul(each).saturating_mul(instances),
                });
            }
            _ => {}
        }
        // A ridge grid or feature sets: two systems of `d^2` a combination.
        if matches!(self.model, ModelKind::EwRidge { .. }) {
            let combos = crate::stream::combos(self).len() as u64;
            if combos > 1 {
                let d = (k as u64).saturating_add(1);
                let one = d
                    .saturating_mul(d)
                    .saturating_mul(16)
                    .saturating_mul(instances);
                parts.push(Part {
                    setting: "ridge and feature_sets",
                    bytes: one.saturating_mul(combos),
                    default: one,
                });
            }
        }
        let slots = self.diagnostic_slots();
        if let Some(h) = self.horizon_rows
            && h > 0
        {
            // Newey and West's lags, twice the horizon: the calibration's
            // `8 (8 + 6 L)`, the breaks' `48 L` and the specification's
            // Breusch-Pagan sums of `(k + 1)^2` a lag, a slot each.
            let lags = self.nw_lags() as u64;
            let d = (k as u64).saturating_add(1);
            let mut each = 0u64;
            if self.emit_calibration {
                each =
                    each.saturating_add(lags.saturating_mul(6).saturating_add(8).saturating_mul(8));
            }
            if self.emit_breaks {
                each = each.saturating_add(lags.saturating_mul(48));
            }
            if self.emit_specification {
                each =
                    each.saturating_add(lags.saturating_mul(d.saturating_mul(d)).saturating_mul(8));
            }
            if each > 0 {
                parts.push(Part {
                    setting: "horizon_rows",
                    bytes: each.saturating_mul(slots),
                    default: 0,
                });
            }
        }
        if self.specification_clock().is_some() {
            // Breusch and Pagan's bucket sums on the clock: `M (k + 1)` and
            // their `(k + 1)^2` lag sum a slot, whatever the data.
            let d = k.saturating_add(1);
            parts.push(Part {
                setting: "horizon_span",
                bytes: rheon_core::ClockBuckets::bytes_for(d, rheon_core::CLOCK_HAC_BUCKETS)
                    .saturating_mul(slots),
                default: 0,
            });
        }
        if self.emit_specification && self.ljung_box_lags.is_some() {
            // The autocorrelations a slot keeps, and the `L^2` matrix a read
            // forms under a horizon.
            let bytes_at = |l: usize| {
                let l = (l + self.ljung_box_skip()) as u64;
                let matrix = if self.horizon() > 1 {
                    l.saturating_mul(l).saturating_mul(8)
                } else {
                    0
                };
                l.saturating_add(1)
                    .saturating_mul(16)
                    .saturating_mul(slots)
                    .saturating_add(matrix)
            };
            parts.push(Part {
                setting: "ljung_box_lags",
                bytes: bytes_at(self.ljung_box_lags_or_default()),
                default: bytes_at(10),
            });
        }
        if self.emit_autocorr && self.resid_autocorr_lag.is_some() {
            let bytes_at = |l: usize| {
                (l as u64)
                    .saturating_add(1)
                    .saturating_mul(8)
                    .saturating_mul(slots)
            };
            parts.push(Part {
                setting: "resid_autocorr_lag",
                bytes: bytes_at(self.resid_autocorr_lag_or_default()),
                default: bytes_at(1),
            });
        }
        parts
    }

    /// What a spec that gives no `max_state_bytes` is told of a count-held
    /// setting whose bytes pass the group's default, 256 KiB, and its own
    /// default's at this width: once a bank, as the other notices are.
    pub fn count_cap_notices(&self) -> Vec<String> {
        if self.state_cap_given().is_some() {
            return Vec::new();
        }
        let g = rheon_core::DEFAULT_STATE_BYTES;
        self.count_held_parts()
            .into_iter()
            .map(|mut p| {
                if p.setting == "lags" {
                    p.bytes = p.bytes.saturating_add(self.window_origin_bytes());
                }
                p
            })
            .filter(|p| p.bytes > p.default.max(g))
            .map(|p| {
                format!(
                    "{} sizes {} bytes of each group's state before its first row, past the {g} \
                     (256 KiB) a group's state is held to by default. It runs, as it did in \
                     rheon 2.0.0; give max_state_bytes to hold it to a cap, \
                     which then refuses a setting past it, or lower the setting.",
                    p.setting, p.bytes
                )
            })
            .collect()
    }

    /// The bytes a windowed `marginal`'s `lags` hold in a group beside the
    /// ones [`Self::count_held_parts`] counts: the origin its lagged moments
    /// are taken about ([`rheon_core::marginal_origin_bytes`]). 0 for every
    /// other spec. 2.2.0 left them out of the count: a new bank's other
    /// parts share what they leave of the cap ([`Self::settings_parts`]),
    /// and a state 2.2.0 saved goes on sharing what it did
    /// ([`Self::window_origin_uncounted`]).
    pub(crate) fn window_origin_bytes(&self) -> u64 {
        let ModelKind::Marginal {
            lags: Some(lags),
            cross_lags,
            window_size: Some(_),
            ..
        } = &self.model
        else {
            return 0;
        };
        let instances = self.decays().map_or(1, |d| d.len()) as u64;
        rheon_core::marginal_origin_bytes(self.k(), self.m(), lags, cross_lags.as_deref())
            .saturating_mul(instances)
    }

    /// The origin's bytes [`Self::settings_parts`] holds: all of them, or
    /// none in a bank that goes on as 2.2.0 left it.
    pub(crate) fn window_origin_counted(&self) -> u64 {
        if self.window_origin_uncounted() {
            0
        } else {
            self.window_origin_bytes()
        }
    }

    /// What a bank that goes on without its origin counted is told at each
    /// load, where its cap would hold the whole: one it would not is told a
    /// new bank's refusal ([`Self::window_origin_past_cap`]).
    pub(crate) fn window_origin_notice(&self) -> Option<String> {
        let cap = self.state_cap_given()?;
        if !self.window_origin_uncounted() || self.window_origin_past_cap().is_some() {
            return None;
        }
        Some(format!(
            "spec {:?}: max_state_bytes of {cap} leaves out {} bytes that lags keep under \
             window_size, as where this state was saved, so that nothing it holds stops \
             earlier: a group can hold that much more. A new bank counts them.",
            self.name,
            self.window_origin_bytes()
        ))
    }

    /// The refusal of a windowed `marginal` whose `lags`, their origin's
    /// bytes counted, take the parts its settings size past the
    /// `max_state_bytes` it gives (PLAN 1062). 2.2.0 took such a spec, so a
    /// new bank refuses it and a state saved with it loads
    /// (`bank::new_bank`).
    pub(crate) fn window_origin_past_cap(&self) -> Option<String> {
        let cap = self.state_cap_given()?;
        let origin = self.window_origin_bytes();
        let (mut lags, mut others) = (origin - self.window_origin_counted(), 0_u64);
        for (what, b) in self.settings_parts() {
            let to = if what == "lags" {
                &mut lags
            } else {
                &mut others
            };
            *to = to.saturating_add(b);
        }
        let total = lags.saturating_add(others);
        if origin == 0 || total <= cap {
            return None;
        }
        let beside = if others > 0 {
            format!(", beside the {others} bytes its other settings size")
        } else {
            String::new()
        };
        Some(format!(
            "spec {:?}: lags under window_size sizes {lags} bytes of each group's state before \
             its first row{beside}, past max_state_bytes of {cap}. Lower it, or {}.",
            self.name,
            rheon_core::cap_words::raise_at_least_clause(total)
        ))
    }

    /// A count-held setting whose bytes pass the `max_state_bytes` the spec
    /// gives is refused, naming the setting and its bytes.
    pub(super) fn check_count_caps(&self, no: &mut rheon_core::Refusals) {
        let Some(cap) = self.state_cap_given() else {
            return;
        };
        for p in self.count_held_parts() {
            if p.bytes > cap && p.bytes > p.default {
                no.refuse(format!(
                    "spec {:?}: {} sizes {} bytes of each group's state before its first row, \
                     past max_state_bytes of {cap}. Lower it, or {}.",
                    self.name,
                    p.setting,
                    p.bytes,
                    rheon_core::cap_words::raise_at_least_clause(p.bytes)
                ));
            }
        }
    }
}
