//! What `sgd` accepts, writes and reads back (mutation testing of
//! `SgdCfg::validate`, `Sgd`'s `Serialize` and `TryFrom<SgdV3>`, and
//! `Sgd::coefficient_row_into`).

use super::*;

fn plain() -> SgdCfg {
    SgdCfg {
        n_features: 2,
        n_targets: 2,
        fit_intercept: true,
        decay: Decay::Halflife(f64::INFINITY),
        loss: SgdLoss::Squared,
        learning_rate: 0.05,
        schedule: LearningRate::Constant,
        l2: 0.0,
        min_weight: 0.0,
        clip_gradient: 1e12,
        constraint: None,
        standardize: false,
        strict_binary: false,
        huber_scale: crate::HuberScale::Rms,
        huber_scale_decay: None,
        refit_rows: 0,
        min_weight_holds_learning: false,
        target_spread: false,
        mad_anchor: false,
        refit_clock: None,
        max_state_bytes: None,
        l1: 0.0,
        average: false,
        invariant: false,
        start_outlier_threshold: crate::SGD_START_OUTLIER_THRESHOLD,
        eps_outlier_threshold: crate::EPS_OUTLIER_THRESHOLD,
    }
}

/// The message `validate` refuses `c` with, or `None` where it accepts it.
fn refusal(c: &SgdCfg) -> Option<String> {
    c.validate().err()
}

#[test]
fn the_l1_penalty_must_be_finite_and_not_negative() {
    let with = |l1: f64| SgdCfg { l1, ..plain() };
    for l1 in [0.0, 0.5, 1e9] {
        assert_eq!(refusal(&with(l1)), None, "{l1}");
    }
    for l1 in [-1.0, f64::INFINITY, f64::NAN] {
        let why = refusal(&with(l1)).unwrap_or_else(|| panic!("{l1} accepted"));
        assert!(why.contains("sgd: l1 must be finite"), "{why}");
    }
}

/// `schedule="optimal"` derives its rate from `l1 + l2`, which must be
/// positive and finite: each penalty alone will do, and neither zero nor
/// infinity will.
#[test]
fn the_optimal_schedule_needs_a_positive_finite_penalty() {
    let with = |l1: f64, l2: f64| SgdCfg {
        schedule: LearningRate::Optimal,
        l1,
        l2,
        ..plain()
    };
    for (l1, l2) in [(0.1, 0.0), (0.0, 0.1), (0.01, 0.5)] {
        assert_eq!(refusal(&with(l1, l2)), None, "l1 {l1}, l2 {l2}");
    }
    for (l1, l2) in [(0.0, 0.0), (0.0, f64::INFINITY)] {
        let why = refusal(&with(l1, l2)).unwrap_or_else(|| panic!("l1 {l1}, l2 {l2} accepted"));
        assert!(why.contains("schedule=\"optimal\" needs"), "{why}");
    }
}

/// The invariant step is the squared loss's alone.
#[test]
fn the_invariant_step_is_refused_off_the_squared_loss() {
    let squared = SgdCfg {
        invariant: true,
        ..plain()
    };
    assert_eq!(refusal(&squared), None);
    for loss in [
        SgdLoss::Huber { delta: 1.0 },
        SgdLoss::Logistic,
        SgdLoss::Poisson,
    ] {
        let why = refusal(&SgdCfg {
            loss,
            ..squared.clone()
        })
        .unwrap_or_else(|| panic!("{loss:?} accepted"));
        assert!(why.contains("invariant=True applies only"), "{why}");
    }
}

/// Every state `Sgd` writes carries the optional fields it has set, each
/// read back, whichever of them are set: a sentinel after the model shows a
/// field count short of or past the fields written.
#[test]
fn a_state_writes_each_optional_field_it_holds() {
    for bits in 0..64u32 {
        let on = |b: u32| bits & (1 << b) != 0;
        let mut m = Sgd::new(SgdCfg {
            average: on(0),
            ..plain()
        })
        .unwrap();
        if on(1) {
            m.place = Some(Default::default());
        }
        if on(2) {
            m.over = Some(3);
        }
        if on(3) {
            m.warned = true;
        }
        if on(4) {
            m.set_min_weight_kish(true);
        }
        if on(5) {
            m.own_size = vec![2.0, 1.0];
        }
        let bytes = rmp_serde::to_vec_named(&(&m, 7u8)).unwrap();
        let (v, sentinel): (SgdV3, u8) =
            rmp_serde::from_slice(&bytes).unwrap_or_else(|e| panic!("{bits:06b}: {e}"));
        assert_eq!(sentinel, 7, "{bits:06b}");
        assert_eq!(v.extras.is_some(), m.extras.is_some(), "{bits:06b}");
        assert_eq!(v.place, m.place, "{bits:06b}");
        assert_eq!(v.over, m.over, "{bits:06b}");
        assert_eq!(v.warned, m.warned, "{bits:06b}");
        assert_eq!(v.kish.is_on(), m.kish.is_on(), "{bits:06b}");
        // Written only where a weight's size is not 1.
        let want: &[f64] = if on(5) { &m.own_size } else { &[] };
        assert_eq!(v.own_size, want, "{bits:06b}");
    }
}

fn rows(n: usize) -> Vec<([f64; 2], f64)> {
    (0..n)
        .map(|i| {
            let t = i as f64;
            let x = [(t * 0.7).sin() * 2.0 + 0.5, (t * 1.3).cos() - 0.25];
            (x, 1.5 * x[0] - x[1] + 0.3 + (t * 2.9).sin() * 0.1)
        })
        .collect()
}

fn run(m: &mut Sgd, rows: &[([f64; 2], f64)]) -> Vec<u64> {
    let mut out = Vec::new();
    for (x, y) in rows {
        let s = m.step(x, &[Some(*y), Some(-*y)], 1.0, 1.0);
        out.extend(s.pred.iter().map(|p| p.to_bits()));
    }
    out
}

/// The configurations that carry variant state, and one without.
fn variants() -> Vec<(&'static str, SgdCfg)> {
    vec![
        ("plain", plain()),
        (
            "average",
            SgdCfg {
                average: true,
                ..plain()
            },
        ),
        (
            "l1",
            SgdCfg {
                l1: 0.01,
                ..plain()
            },
        ),
        (
            "l1 adagrad",
            SgdCfg {
                l1: 0.01,
                schedule: LearningRate::AdaGrad,
                ..plain()
            },
        ),
        (
            "optimal",
            SgdCfg {
                schedule: LearningRate::Optimal,
                l2: 0.1,
                ..plain()
            },
        ),
        (
            "all",
            SgdCfg {
                schedule: LearningRate::Optimal,
                average: true,
                l1: 0.01,
                l2: 0.1,
                ..plain()
            },
        ),
    ]
}

/// A state with averaging, an L1 penalty or the optimal schedule loads and
/// goes on to the bit.
#[test]
fn a_state_with_variant_state_loads_and_goes_on_to_the_bit() {
    let data = rows(80);
    for (what, c) in variants() {
        let mut m = Sgd::new(c).unwrap();
        run(&mut m, &data[..50]);
        let bytes = rmp_serde::to_vec_named(&m).unwrap();
        let mut back: Sgd = rmp_serde::from_slice(&bytes).unwrap_or_else(|e| panic!("{what}: {e}"));
        assert_eq!(
            run(&mut back, &data[50..]),
            run(&mut m, &data[50..]),
            "{what}"
        );
    }
}

fn fitted(c: SgdCfg) -> Vec<u8> {
    let mut m = Sgd::new(c).unwrap();
    run(&mut m, &rows(30));
    rmp_serde::to_vec_named(&m).unwrap()
}

/// `bytes`, a state's map, edited.
fn edited(bytes: &[u8], edit: impl FnOnce(&mut Vec<(rmpv::Value, rmpv::Value)>)) -> Vec<u8> {
    let mut v = rmpv::decode::read_value(&mut &bytes[..]).unwrap();
    let rmpv::Value::Map(entries) = &mut v else {
        panic!("a map")
    };
    edit(entries);
    let mut out = Vec::new();
    rmpv::encode::write_value(&mut out, &v).unwrap();
    out
}

fn field<'a>(entries: &'a mut [(rmpv::Value, rmpv::Value)], name: &str) -> &'a mut rmpv::Value {
    &mut entries
        .iter_mut()
        .find(|(k, _)| k.as_str() == Some(name))
        .unwrap_or_else(|| panic!("no {name}"))
        .1
}

/// The map under `name`, itself a map.
fn sub<'a>(
    entries: &'a mut [(rmpv::Value, rmpv::Value)],
    name: &str,
) -> &'a mut Vec<(rmpv::Value, rmpv::Value)> {
    let rmpv::Value::Map(m) = field(entries, name) else {
        panic!("{name} is a map")
    };
    m
}

fn refused(bytes: &[u8], why: &str) {
    let err = rmp_serde::from_slice::<Sgd>(bytes)
        .map(|_| ())
        .expect_err(why)
        .to_string();
    assert!(err.contains(why), "{err}");
}

/// The variant state is exactly what the settings ask for: missing, extra or
/// misshapen, the state is refused.
#[test]
fn a_state_whose_variant_state_disagrees_with_its_settings_is_refused() {
    use rmpv::Value;
    let why = "its saved variant state does not match";
    let cfg_of = |name: &str| variants().into_iter().find(|v| v.0 == name).unwrap().1;

    // Settings that need variant state and a state without it.
    for name in ["average", "l1", "optimal", "all"] {
        let b = edited(&fitted(cfg_of(name)), |e| {
            e.retain(|(k, _)| k.as_str() != Some("extras"));
        });
        refused(&b, why);
    }
    // Settings that need none and a state with some.
    let from = fitted(cfg_of("average"));
    let mut extras = None;
    edited(&from, |e| extras = Some(field(e, "extras").clone()));
    let b = edited(&fitted(plain()), |e| {
        e.push((Value::from("extras"), extras.unwrap()));
    });
    refused(&b, why);
    // Each part of it, missing or misshapen.
    let nil = |name: &'static str, part: &'static str| {
        edited(&fitted(cfg_of(name)), |e| {
            *field(sub(e, "extras"), part) = Value::Nil;
        })
    };
    let short = |name: &'static str, part: &'static str, inner: &'static str| {
        edited(&fitted(cfg_of(name)), |e| {
            let Value::Map(p) = field(sub(e, "extras"), part) else {
                panic!("{part} is a map")
            };
            let Value::Array(a) = field(p, inner) else {
                panic!("{inner} is an array")
            };
            a.pop();
        })
    };
    refused(&nil("average", "avg"), why);
    refused(&nil("l1", "enet"), why);
    refused(&short("average", "avg", "beta"), why);
    refused(&short("l1", "enet", "q"), why);
    // An average and a penalty the settings do not ask for.
    let mut avg = None;
    edited(&fitted(cfg_of("average")), |e| {
        avg = Some(field(sub(e, "extras"), "avg").clone());
    });
    let b = edited(&fitted(cfg_of("l1")), |e| {
        *field(sub(e, "extras"), "avg") = avg.unwrap();
    });
    refused(&b, why);
    let mut enet = None;
    edited(&fitted(cfg_of("l1")), |e| {
        enet = Some(field(sub(e, "extras"), "enet").clone());
    });
    let b = edited(&fitted(cfg_of("average")), |e| {
        *field(sub(e, "extras"), "enet") = enet.unwrap();
    });
    refused(&b, why);
    // The step counts, one per target under the optimal schedule alone.
    for name in ["optimal", "average"] {
        let b = edited(&fitted(cfg_of(name)), |e| {
            let Value::Array(a) = field(sub(e, "extras"), "t_step") else {
                panic!("t_step is an array")
            };
            if a.is_empty() {
                a.push(Value::from(1u64));
            } else {
                a.pop();
            }
        });
        refused(&b, why);
    }
}

/// The level's sums are one per target under a configuration that keeps
/// them, and each at a scale the sums can take.
#[test]
fn a_state_whose_level_disagrees_with_its_settings_is_refused() {
    use rmpv::Value;
    let why = "part of its saved fit does not match its settings";
    let c = SgdCfg {
        target_spread: true,
        ..plain()
    };
    assert!(keeps_level(&c));
    let state = fitted(c);
    let b = edited(&state, |e| {
        let Value::Array(a) = field(e, "level") else {
            panic!("level is an array")
        };
        assert_eq!(a.len(), 2);
        a.pop();
    });
    refused(&b, why);
    let b = edited(&state, |e| {
        let Value::Array(a) = field(e, "level") else {
            panic!("level is an array")
        };
        let Value::Map(level) = &mut a[0] else {
            panic!("a level is a map")
        };
        // A settled level already writes its scale.
        level.retain(|(k, _)| k.as_str() != Some("w2_scale"));
        level.push((Value::from("w2_scale"), Value::from(100_000)));
    });
    refused(&b, why);
}

/// A state that says it was fitted under the current rules keeps no step
/// gains: one that carries both is damaged.
#[test]
fn a_state_with_both_rules_and_step_gains_is_refused() {
    use rmpv::Value;
    let state = fitted(plain());
    let gains = |n: usize| {
        let bytes = rmp_serde::to_vec_named(&vec![StepGain::default(); n]).unwrap();
        rmpv::decode::read_value(&mut bytes.as_slice()).unwrap()
    };
    // An empty list beside the rules is what a state may say.
    let b = edited(&state, |e| e.push((Value::from("gain"), gains(0))));
    rmp_serde::from_slice::<Sgd>(&b).unwrap();
    let b = edited(&state, |e| e.push((Value::from("gain"), gains(1))));
    refused(&b, "carries both the rules");
}

/// Row `j` of the coefficients, written into a slice: the same numbers as
/// `coefficients()`, before the scaler is warm, after it, and without one;
/// `false` and the slice untouched where there is no such row or length.
#[test]
fn a_coefficient_row_is_the_coefficients_row_to_the_bit() {
    let data = rows(400);
    for (standardize, average) in [(false, false), (true, false), (true, true)] {
        let mut m = Sgd::new(SgdCfg {
            standardize,
            average,
            ..plain()
        })
        .unwrap();
        let mut seen = [false, false];
        for (i, (x, y)) in data.iter().enumerate() {
            m.step(x, &[Some(*y), Some(-*y)], 1.0, 1.0);
            if i % 3 != 0 && i > 6 {
                continue;
            }
            seen[usize::from(m.warmup.switched())] = true;
            let all = m.coefficients();
            for (j, row) in all.iter().enumerate() {
                let mut dst = [f64::NAN; 3];
                assert!(m.coefficient_row_into(j, &mut dst), "{standardize} {i}");
                assert_eq!(
                    dst.map(f64::to_bits).to_vec(),
                    row.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                    "standardize {standardize} average {average} row {i} target {j}"
                );
            }
            let mut dst = [7.0; 3];
            assert!(!m.coefficient_row_into(2, &mut dst));
            let mut long = [7.0; 4];
            assert!(!m.coefficient_row_into(0, &mut long));
            let mut brief = [7.0; 2];
            assert!(!m.coefficient_row_into(0, &mut brief));
            assert_eq!((dst, long, brief), ([7.0; 3], [7.0; 4], [7.0; 2]));
        }
        if standardize {
            assert_eq!(seen, [true, true], "both phases are read");
        }
    }
}
