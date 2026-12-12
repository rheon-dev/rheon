//! PyO3 binding for the streaming Giacomini-White HAC runner (`GwRunner` from `rheon-core`).

use polars::prelude::{
    ChunkFullNull, DataType, Float64Chunked, IntoSeries, NewChunkedArray, PlSmallStr, Series,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_polars::PySeries;
use rheon_polars::rheon_core::GwRunner;

fn to_f64_series(s: &Series, name: &str) -> PyResult<Series> {
    if s.dtype() == &DataType::Float64 {
        return Ok(s.clone());
    }
    s.cast(&DataType::Float64).map_err(|e| {
        PyValueError::new_err(format!(
            "giacomini_white: {name} could not be cast to float64 ({e}). Cast {name} to Float64."
        ))
    })
}

fn to_u32_series(s: &Series, name: &str) -> PyResult<Series> {
    if s.dtype() == &DataType::UInt32 {
        return Ok(s.clone());
    }
    s.cast(&DataType::UInt32).map_err(|e| {
        PyValueError::new_err(format!(
            "giacomini_white: {name} could not be cast to uint32 ({e}). Cast {name} to UInt32."
        ))
    })
}

fn check_chunk_shapes(
    n: usize,
    n_exog: usize,
    exogs: &[PySeries],
    gids: Option<&PySeries>,
) -> PyResult<()> {
    if exogs.len() != n_exog {
        return Err(PyValueError::new_err(format!(
            "giacomini_white: expected {n_exog} exogenous instrument columns, got {}. Pass one column per declared instrument.",
            exogs.len()
        )));
    }
    for (idx, ex) in exogs.iter().enumerate() {
        if ex.0.len() != n {
            return Err(PyValueError::new_err(format!(
                "giacomini_white: exogs[{idx}] length ({}) does not match d length ({n}). Align all chunk columns to the same length.",
                ex.0.len()
            )));
        }
    }
    if let Some(g) = gids
        && g.0.len() != n
    {
        return Err(PyValueError::new_err(format!(
            "giacomini_white: gids length ({}) does not match d length ({n}). Align gids to the same length as d.",
            g.0.len()
        )));
    }
    Ok(())
}

/// Private streaming Giacomini-White multi-group runner backed by `rheon_core::GwRunner`.
#[pyclass(name = "GwRunner", module = "rheon._rheon")]
pub struct PyGwRunner {
    inner: GwRunner,
    n_exog: usize,
    exog_buf: Vec<f64>,
}

#[pymethods]
impl PyGwRunner {
    #[new]
    #[pyo3(signature = (n_exog, lags, instrument_lags, horizon, lam, max_state_bytes = None))]
    fn new(
        n_exog: usize,
        lags: usize,
        instrument_lags: usize,
        horizon: usize,
        lam: f64,
        max_state_bytes: Option<u64>,
    ) -> PyResult<Self> {
        let inner =
            GwRunner::with_cap(n_exog, lags, instrument_lags, horizon, lam, max_state_bytes)
                .map_err(PyValueError::new_err)?;
        Ok(Self {
            inner,
            n_exog,
            exog_buf: vec![0.0; n_exog],
        })
    }

    /// Advance all groups over one chunk and return the per-row Wald statistic Series.
    #[pyo3(signature = (d, exogs, min_samples, out_name, gids = None))]
    fn step_per_row(
        &mut self,
        d: PySeries,
        exogs: Vec<PySeries>,
        min_samples: usize,
        out_name: &str,
        gids: Option<PySeries>,
    ) -> PyResult<PySeries> {
        let n = d.0.len();
        check_chunk_shapes(n, self.n_exog, &exogs, gids.as_ref())?;

        if n == 0 {
            let empty = Float64Chunked::full_null(PlSmallStr::from_str(out_name), 0).into_series();
            return Ok(PySeries(empty));
        }

        let d_f64 = to_f64_series(&d.0, "d")?;
        let d_ca = d_f64
            .f64()
            .map_err(|e| PyValueError::new_err(format!("d: {e}")))?;

        let mut ex_f64: Vec<Series> = Vec::with_capacity(self.n_exog);
        for (idx, ex) in exogs.iter().enumerate() {
            ex_f64.push(to_f64_series(&ex.0, &format!("exogs[{idx}]"))?);
        }
        let mut ex_cas: Vec<&Float64Chunked> = Vec::with_capacity(self.n_exog);
        for s in &ex_f64 {
            ex_cas.push(
                s.f64()
                    .map_err(|e| PyValueError::new_err(format!("exog: {e}")))?,
            );
        }

        let gid_u32 = match gids {
            Some(ref g) => Some(to_u32_series(&g.0, "gids")?),
            None => None,
        };
        let gid_ca = match gid_u32 {
            Some(ref s) => Some(
                s.u32()
                    .map_err(|e| PyValueError::new_err(format!("gids: {e}")))?,
            ),
            None => None,
        };

        let mut out: Vec<Option<f64>> = Vec::with_capacity(n);
        let mut d_iter = d_ca.iter();
        let mut ex_iters: Vec<_> = ex_cas.iter().map(|ca| ca.iter()).collect();
        let mut gid_iter = gid_ca.map(|ca| ca.iter());

        for _ in 0..n {
            let d_opt = d_iter.next().flatten();
            let gid_opt = match gid_iter.as_mut() {
                Some(it) => it.next().flatten(),
                None => Some(0u32),
            };
            let mut ok = matches!(d_opt, Some(dv) if dv.is_finite()) && gid_opt.is_some();
            for (j, it) in ex_iters.iter_mut().enumerate() {
                match it.next().flatten() {
                    Some(v) if v.is_finite() => {
                        self.exog_buf[j] = v;
                    }
                    _ => {
                        ok = false;
                    }
                }
            }
            if !ok {
                out.push(None);
                continue;
            }
            let dv = d_opt.unwrap();
            let gid = gid_opt.unwrap();
            let val = self
                .inner
                .step_and_stat(gid, dv, &self.exog_buf, min_samples);
            out.push(val);
        }

        let series =
            Float64Chunked::from_iter_options(PlSmallStr::from_str(out_name), out.into_iter())
                .into_series();
        Ok(PySeries(series))
    }

    /// Advance all groups over one chunk without computing per-row statistics (summary mode).
    #[pyo3(signature = (d, exogs, gids = None))]
    fn step_summary(
        &mut self,
        d: PySeries,
        exogs: Vec<PySeries>,
        gids: Option<PySeries>,
    ) -> PyResult<()> {
        let n = d.0.len();
        check_chunk_shapes(n, self.n_exog, &exogs, gids.as_ref())?;
        if n == 0 {
            return Ok(());
        }

        let d_f64 = to_f64_series(&d.0, "d")?;
        let d_ca = d_f64
            .f64()
            .map_err(|e| PyValueError::new_err(format!("d: {e}")))?;

        let mut ex_f64: Vec<Series> = Vec::with_capacity(self.n_exog);
        for (idx, ex) in exogs.iter().enumerate() {
            ex_f64.push(to_f64_series(&ex.0, &format!("exogs[{idx}]"))?);
        }
        let mut ex_cas: Vec<&Float64Chunked> = Vec::with_capacity(self.n_exog);
        for s in &ex_f64 {
            ex_cas.push(
                s.f64()
                    .map_err(|e| PyValueError::new_err(format!("exog: {e}")))?,
            );
        }

        let gid_u32 = match gids {
            Some(ref g) => Some(to_u32_series(&g.0, "gids")?),
            None => None,
        };
        let gid_ca = match gid_u32 {
            Some(ref s) => Some(
                s.u32()
                    .map_err(|e| PyValueError::new_err(format!("gids: {e}")))?,
            ),
            None => None,
        };

        let mut d_iter = d_ca.iter();
        let mut ex_iters: Vec<_> = ex_cas.iter().map(|ca| ca.iter()).collect();
        let mut gid_iter = gid_ca.map(|ca| ca.iter());

        for _ in 0..n {
            let d_opt = d_iter.next().flatten();
            let gid_opt = match gid_iter.as_mut() {
                Some(it) => it.next().flatten(),
                None => Some(0u32),
            };
            let mut ok = matches!(d_opt, Some(dv) if dv.is_finite()) && gid_opt.is_some();
            for (j, it) in ex_iters.iter_mut().enumerate() {
                match it.next().flatten() {
                    Some(v) if v.is_finite() => {
                        self.exog_buf[j] = v;
                    }
                    _ => {
                        ok = false;
                    }
                }
            }
            if !ok {
                continue;
            }
            let dv = d_opt.unwrap();
            let gid = gid_opt.unwrap();
            self.inner.step_group(gid, dv, &self.exog_buf);
        }
        Ok(())
    }

    /// Return `(gid, count, stat)` per group that saw at least one valid row,
    /// in exact first-valid-row order.
    fn summary(&mut self, min_samples: usize) -> Vec<(u32, u64, Option<f64>)> {
        self.inner.summary(min_samples)
    }
}
