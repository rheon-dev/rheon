// The draws of a wrapper's members where the base draws numbers of its own
// (PLAN 825): the Hoeffding adaptive trees' leaf bootstrap.

fn drawing_hat(stream: u64, cap: Option<u64>) -> HatClassifier {
    HatClassifier::new(HatClassifierCfg {
        n_classes: 2,
        bootstrap_sampling: true,
        grace_period: 25.0,
        delta: 1e-2,
        drift_window_threshold: 60,
        min_weight: 0.0,
        seed: 8,
        group_hash: 4,
        slot: 6,
        stream,
        max_state_bytes: cap,
        ..hat_classifier_cfg()
    })
    .unwrap()
}

fn drawing_hat_reg() -> HatRegressor {
    HatRegressor::new(HatRegressorCfg {
        n_targets: 2,
        bootstrap_sampling: true,
        min_weight: 0.0,
        seed: 8,
        group_hash: 4,
        slot: 6,
        ..hat_regressor_cfg()
    })
    .unwrap()
}

fn drawing_bag(method: BaggingMethod) -> BaggingClassifierModel {
    BaggingClassifierModel::over(
        OnlineBaggingClassifierCfg {
            n_classes: 2,
            n_models: 4,
            method,
            adwin_delta: 0.05,
            seed: 8,
            group_id: 4,
            slot_id: 6,
            ..Default::default()
        },
        EnsembleBase::HatClassifier(Box::new(drawing_hat(0, None))),
    )
    .unwrap()
}

/// A linear boundary in the two features, 10% of labels flipped and the
/// classes swapped at `turn`, weights from 0.5 to 2.
fn turning_rows(n: usize, turn: usize) -> Vec<([f64; 2], f64, f64)> {
    let mut s = 0x5851_f42d_4c95_7f2du64;
    let mut u = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..n)
        .map(|i| {
            let x = [2.0 * u() - 1.0, 2.0 * u() - 1.0];
            let up = (x[0] + 0.5 * x[1] > 0.0) != (i >= turn);
            let c = f64::from(u8::from(up != (u() < 0.1)));
            (x, c, 0.5 + 1.5 * u())
        })
        .collect()
}

fn streams(members: &[EnsembleBase]) -> Vec<u64> {
    members.iter().map(|m| m.member_stream().unwrap()).collect()
}

/// The class a tree reads, `None` before its first row.
fn member_class(m: &HatClassifier, x: &[f64]) -> Option<usize> {
    let p = OnlineModel::predict(m, x, 1.0).pred;
    p[1].is_finite().then(|| usize::from(p[2] > p[1]))
}

/// Each member is the tree that draws from its own child stream, run alone:
/// four trees stepped apart on the counts the wrapper's lane gives, with
/// ADWIN's replacements by a tree on the next stream, are the wrapper's
/// members to the bit at every row. The trees on two streams part, so the
/// check tells one stream from another.
#[test]
fn a_member_that_draws_is_a_lone_tree_on_its_own_stream() {
    let mut bag = drawing_bag(BaggingMethod::Adwin);
    let EnsembleBase::HatClassifier(first) = &bag.inner().members()[0] else {
        panic!("a hat base")
    };
    let cap = first.cfg().max_state_bytes;
    let (nm, wide) = (4usize, bag.cfg().adwin_max_width);
    let mut alone: Vec<HatClassifier> =
        (0..nm).map(|i| drawing_hat(i as u64 + 1, cap)).collect();
    let mut det: Vec<Adwin> = (0..nm)
        .map(|_| {
            Adwin::new(AdwinCfg {
                delta: 0.05,
                clock: 32,
                max_buckets: bag.cfg().adwin_max_buckets,
                min_window_length: 5,
                grace_period: 10,
                max_width: wide,
                restart: false,
                range: AdwinRange::Fixed(1.0),
            })
        })
        .collect();
    let lane = DrawStream::new(8, 4, 6);
    let mut next = nm as u64 + 1;
    for (n, (x, c, w)) in turning_rows(1_600, 800).into_iter().enumerate() {
        let read: Vec<Option<usize>> = alone.iter().map(|m| member_class(m, &x)).collect();
        bag.step(&x, &[Some(c)], 1.0, w);
        let mut reader = lane.reader(LANE_ENSEMBLE_DRAW, n as u64, 0);
        let mut change = false;
        for i in 0..nm {
            let k = reader.next_poisson(1.0);
            if let Some(class) = read[i] {
                let before = det[i].estimation();
                let err = f64::from(u8::from(class as f64 != c));
                if det[i].update(err) && det[i].estimation() > before {
                    change = true;
                }
            }
            if k > 0 {
                alone[i].step(&x, &[Some(c)], 1.0, w * k as f64);
            }
        }
        if change {
            let mut worst = 0;
            for i in 1..nm {
                if det[i].estimation() > det[worst].estimation() {
                    worst = i;
                }
            }
            alone[worst] = drawing_hat(next, cap);
            det[worst].reset();
            next += 1;
        }
        for (i, (a, m)) in alone.iter().zip(bag.inner().members()).enumerate() {
            let EnsembleBase::HatClassifier(m) = m else {
                panic!("a hat base")
            };
            assert!(a == &**m, "row {n}: member {i}");
        }
    }
    assert!(bag.n_drifts_detected() > 1, "members replaced");
    assert_eq!(next, nm as u64 + 1 + bag.n_drifts_detected());
    // One tree on two streams, the same rows and weights, parts.
    let (mut a, mut b) = (drawing_hat(1, cap), drawing_hat(2, cap));
    let mut apart = false;
    for (x, c, w) in turning_rows(400, 400) {
        let (p, q) = (a.step(&x, &[Some(c)], 1.0, w), b.step(&x, &[Some(c)], 1.0, w));
        apart |= p.pred != q.pred;
    }
    assert!(apart);
}

/// No stream is handed out twice, whatever is replaced, under both
/// wrappers that replace; and a base that draws nothing keeps none.
#[test]
fn a_replaced_member_draws_from_a_stream_never_used() {
    let rows: Vec<_> = (0..4).flat_map(|_| turning_rows(1_200, 600)).collect();
    let base = || EnsembleBase::HatClassifier(Box::new(drawing_hat(0, None)));
    let mut bag = drawing_bag(BaggingMethod::Leveraging(LeveragingRule::Bag));
    let mut boost = BoostingClassifierModel::over(
        OnlineBoostingClassifierCfg {
            n_classes: 2,
            n_models: 4,
            method: BoostingMethod::Adwin,
            adwin_delta: Some(0.05),
            ..Default::default()
        },
        base(),
    )
    .unwrap();
    let mut held = [vec![0; 4], vec![0; 4]];
    let mut given = [Vec::new(), Vec::new()];
    for (x, c, w) in rows {
        bag.step(&x, &[Some(c)], 1.0, w);
        boost.step(&x, &[Some(c)], 1.0, w);
        let now = [streams(bag.inner().members()), streams(boost.inner().members())];
        for ((held, given), now) in held.iter_mut().zip(&mut given).zip(now) {
            for (h, s) in held.iter_mut().zip(now) {
                if *h != s {
                    given.push(s);
                    *h = s;
                }
            }
        }
    }
    for (given, drifts) in given.iter().zip([bag.n_drifts_detected(), boost.n_drifts_detected()]) {
        assert!(drifts > 1, "{drifts} members replaced");
        assert_eq!(*given, (1..=4 + drifts).collect::<Vec<u64>>());
    }
    // Off, the tree's settings and so its bytes stay the base's own.
    let still = HatClassifier::new(HatClassifierCfg {
        n_classes: 2,
        bootstrap_sampling: false,
        ..hat_classifier_cfg()
    })
    .unwrap();
    let bag = BaggingClassifierModel::over(
        OnlineBaggingClassifierCfg::default(),
        EnsembleBase::HatClassifier(Box::new(still)),
    )
    .unwrap();
    for m in bag.inner().members() {
        assert_eq!(m.member_stream(), None);
        let bytes = rmp_serde::to_vec_named(m).unwrap();
        assert!(!bytes.windows(7).any(|w| w == b"\xa6stream"));
    }
}

/// Two targets' trees draw from their own prefix of the member's stream:
/// each member is a lone tree on its stream there too.
#[test]
fn a_regressors_members_draw_apart_a_target_and_a_member() {
    let mut bag = BaggingRegressorModel::over(
        OnlineBaggingRegressorCfg {
            n_targets: 2,
            n_models: 3,
            seed: 8,
            group_id: 4,
            slot_id: 6,
            ..Default::default()
        },
        EnsembleBase::HatRegressor(Box::new(drawing_hat_reg())),
    )
    .unwrap();
    assert_eq!(streams(bag.inner().members()), [1, 2, 3]);
    let mut alone: Vec<HatRegressor> = bag
        .inner()
        .members()
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let EnsembleBase::HatRegressor(m) = m else {
                panic!("a hat base")
            };
            HatRegressor::new(HatRegressorCfg {
                stream: i as u64 + 1,
                max_state_bytes: m.cfg().max_state_bytes,
                ..drawing_hat_reg().cfg().clone()
            })
            .unwrap()
        })
        .collect();
    let lane = DrawStream::new(8, 4, 6);
    for (n, (x, c, w)) in turning_rows(500, 250).into_iter().enumerate() {
        let y = [Some(c + x[0]), (n % 5 != 2).then_some(3.0 * x[1] - c)];
        bag.step(&x, &y, 1.0, w);
        let mut reader = lane.reader(LANE_ENSEMBLE_DRAW, n as u64, 0);
        for (i, a) in alone.iter_mut().enumerate() {
            let k = reader.next_poisson(1.0);
            if k > 0 {
                a.step(&x, &y, 1.0, w * k as f64);
            }
            let EnsembleBase::HatRegressor(m) = &bag.inner().members()[i] else {
                panic!("a hat base")
            };
            assert!(a == &**m, "row {n}: member {i}");
        }
    }
}

/// A wrapper whose members draw saves their streams and goes on to the bit;
/// one whose streams are not those it hands out is refused as damaged.
#[test]
fn a_drawing_wrappers_streams_are_saved_and_checked() {
    let rows = turning_rows(1_600, 600);
    let mut bag = drawing_bag(BaggingMethod::Adwin);
    for (x, c, w) in &rows[..1_200] {
        bag.step(x, &[Some(*c)], 1.0, *w);
    }
    assert!(bag.n_drifts_detected() > 0, "a member replaced before the save");
    let saved = rmp_serde::to_vec_named(&bag.state()).unwrap();
    let load = |b: &[u8]| {
        rmp_serde::from_slice::<State>(b)
            .map_err(|e| e.to_string())
            .and_then(|s| BaggingClassifierModel::restore(&s).map_err(|e| e.to_string()))
    };
    let mut back = load(&saved).unwrap();
    assert_eq!(streams(back.inner().members()), streams(bag.inner().members()));
    for (x, c, w) in &rows[1_200..] {
        let (a, b) = (bag.step(x, &[Some(*c)], 1.0, *w), back.step(x, &[Some(*c)], 1.0, *w));
        assert_eq!(
            a.pred.iter().map(|p| p.to_bits()).collect::<Vec<_>>(),
            b.pred.iter().map(|p| p.to_bits()).collect::<Vec<_>>()
        );
    }
    // Member `at`'s stream set to `to`, in the saved bytes.
    let state = back.state();
    let with = |at: usize, to: u64| {
        let ModelState::OnlineBaggingClassifier(m) = &state.model else {
            panic!("a bag")
        };
        let mut v = rmp_serde::to_vec_named(&m).unwrap();
        // The streams are written as one-byte integers after the key, the
        // members in order; the template's 0 is left out.
        let key = b"\xa6stream";
        let found: Vec<usize> =
            (0..v.len() - 8).filter(|&i| v[i..].starts_with(key)).map(|i| i + 7).collect();
        assert_eq!(found.len(), 4);
        v[found[at]] = u8::try_from(to).unwrap();
        State::new(ModelState::OnlineBaggingClassifier(rmp_serde::from_slice(&v).unwrap()))
    };
    let own = streams(back.inner().members());
    let most = 4 + back.n_drifts_detected();
    assert!(BaggingClassifierModel::restore(&with(0, own[0])).is_ok());
    for (what, to) in [("another member's", own[1]), ("one not handed out", most + 1), ("the base's", 0)] {
        let e = BaggingClassifierModel::restore(&with(0, to)).unwrap_err().to_string();
        assert!(e.contains("damaged"), "{what}: {e}");
    }
}
