//! `ew_class`'s discrete naive Bayes likelihoods (PLAN 808, schema 76): a
//! part of `mod.rs`, kept apart to hold that file under the repository's
//! size cap for a source file. Each likelihood's options are frozen, and its
//! classes hold the slots it counts: the features (multinomial under fixed
//! priors, complement with `norm`), their indicators under a window
//! (Bernoulli), or one slot per category (categorical, under a written
//! `max_state_bytes`).

use super::*;

/// A model fed each row's features as the likelihood reads them: counts,
/// the stream's values made whole and non-negative, or codes, each value's
/// integer part modulo [`CATS`]. One row in eleven keeps a value below 0,
/// which the likelihood refuses, so the refusal is on the stream too.
struct Mapped {
    model: EwClass,
    map: fn(usize, &[f64]) -> Vec<f64>,
    row: usize,
}

/// Each feature's count of categories under `categorical`.
const CATS: usize = 3;

fn counts(row: usize, x: &[f64]) -> Vec<f64> {
    let sign = if row % 11 == 7 { -1.0 } else { 1.0 };
    x.iter()
        .enumerate()
        .map(|(j, v)| sign * ((3.0 * v.abs()).floor() + ((row + j) % 2) as f64))
        .collect()
}

fn codes(row: usize, x: &[f64]) -> Vec<f64> {
    let sign = if row % 11 == 7 { -1.0 } else { 1.0 };
    x.iter()
        .map(|v| sign * ((2.0 * v.abs()).floor() % CATS as f64))
        .collect()
}

fn raw(_: usize, x: &[f64]) -> Vec<f64> {
    x.to_vec()
}

impl Run for Mapped {
    fn step(&mut self, r: &Row) -> Out {
        let x = (self.map)(self.row, &r.x);
        self.row += 1;
        out_of(self.model.step(&x, &r.y, r.d, r.w))
    }

    fn state(&self) -> State {
        self.model.state()
    }
}

/// The restore of a case whose map is `map`. The continuation's row count
/// starts past the rows before the save, which are 40 in every case here.
fn restore_with(s: &State, map: fn(usize, &[f64]) -> Vec<f64>) -> Result<Box<dyn Run>, String> {
    let model = EwClass::restore(s).map_err(|e| e.to_string())?;
    Ok(Box::new(Mapped {
        model,
        map,
        row: 40,
    }))
}

fn restore_counts(s: &State) -> Result<Box<dyn Run>, String> {
    restore_with(s, counts)
}

fn restore_codes(s: &State) -> Result<Box<dyn Run>, String> {
    restore_with(s, codes)
}

fn restore_raw(s: &State) -> Result<Box<dyn Run>, String> {
    restore_with(s, raw)
}

fn nb_model(cfg: EwClassCfg, nb: NaiveBayes, priors: Option<Vec<f64>>) -> EwClass {
    EwClass::with_opts(
        EwClassCfg {
            covariance: Covariance::Diagonal,
            precision_prior: 0.0,
            ..cfg
        },
        EwClassOpts {
            priors,
            naive_bayes: Some(nb),
            ..EwClassOpts::default()
        },
    )
    .unwrap()
}

fn nb(likelihood: Likelihood) -> NaiveBayes {
    NaiveBayes {
        likelihood,
        alpha: 0.6,
        binarize: None,
        norm: false,
        n_categories: Vec::new(),
        max_state_bytes: None,
    }
}

macro_rules! mapped {
    ($name:literal, $build:expr, $map:expr, $restore:expr) => {
        Case {
            name: $name,
            variant: "EwClass",
            build: || {
                Box::new(Mapped {
                    model: $build,
                    map: $map,
                    row: 0,
                })
            },
            restore: $restore,
            n_features: K,
            targets: Targets::Class(3),
            before: 40,
        }
    };
}

pub(super) fn cases() -> Vec<Case> {
    vec![
        mapped!(
            "ew_class_nb_multinomial",
            nb_model(
                ew_class_cfg(),
                nb(Likelihood::Multinomial),
                Some(vec![0.2, 0.5, 0.3])
            ),
            counts,
            restore_counts
        ),
        mapped!(
            "ew_class_nb_bernoulli_window",
            nb_model(
                EwClassCfg {
                    window: WINDOW.0,
                    window_every: WINDOW.1,
                    max_rows_between_snapshots: WINDOW.2,
                    ..ew_class_cfg()
                },
                NaiveBayes {
                    binarize: Some(0.1),
                    ..nb(Likelihood::Bernoulli)
                },
                None
            ),
            raw,
            restore_raw
        ),
        // A block a row, over a window long enough to hold two classes at the
        // save.
        mapped!(
            "ew_class_nb_bernoulli_window_rows",
            nb_model(
                EwClassCfg {
                    window: Some(40.0),
                    window_every: None,
                    max_rows_between_snapshots: None,
                    ..ew_class_cfg()
                },
                NaiveBayes {
                    binarize: Some(0.1),
                    ..nb(Likelihood::Bernoulli)
                },
                None
            ),
            raw,
            restore_raw
        ),
        mapped!(
            "ew_class_nb_complement_norm",
            nb_model(
                ew_class_cfg(),
                NaiveBayes {
                    norm: true,
                    ..nb(Likelihood::Complement)
                },
                None
            ),
            counts,
            restore_counts
        ),
        mapped!(
            "ew_class_nb_categorical",
            nb_model(
                ew_class_cfg(),
                NaiveBayes {
                    n_categories: vec![CATS; K],
                    max_state_bytes: Some(1 << 20),
                    ..nb(Likelihood::Categorical)
                },
                None
            ),
            codes,
            restore_codes
        ),
    ]
}
