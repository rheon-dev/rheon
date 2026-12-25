use super::*;

/// Two states are equal where every number they keep is, and each one of
/// them counts: the settings, the fit, the sums, the start and its failures.
#[test]
fn states_differ_by_any_one_of_their_numbers() {
    let mut m = Ordinal::new(OrdinalCfg::default()).unwrap();
    for i in 0..80 {
        let x = [((i * 7) % 11) as f64 / 5.0 - 1.0];
        let y = (i % 3) as f64;
        m.step(&x, &[Some(y)], 1.0, 1.0);
    }
    assert!(m.start.installed && !m.step_at.is_empty());
    assert!(m == m.clone());
    type Change = fn(&mut Ordinal);
    let changes: [(&str, Change); 17] = [
        ("cfg", |m| m.cfg.ridge *= 2.0),
        ("params", |m| m.params[0] += 1.0),
        ("gram", |m| m.gram[0] += 1.0),
        ("w_sum", |m| m.w_sum += 1.0),
        ("w_label", |m| m.w_label += 1.0),
        ("class_w", |m| m.class_w[1] += 1.0),
        ("class_w2", |m| m.class_w2 += 1.0),
        ("w_d2", |m| m.w_d2 += 1.0),
        ("kish", |m| m.kish.set_on(true, &[m.w_label])),
        ("own_size", |m| m.own_size = vec![2.0]),
        ("mean", |m| m.mean[0] += 1.0),
        ("spread", |m| m.spread[0] += 1.0),
        ("pull", |m| m.pull += 0.25),
        ("ridge_age", |m| m.ridge_age += 0.25),
        ("step_at", |m| m.step_at[0] += 1.0),
        ("start", |m| m.start.learned += 1),
        ("solve_failures", |m| m.solve_failures += 1),
    ];
    for (what, change) in changes {
        let mut other = m.clone();
        change(&mut other);
        assert!(m != other, "{what}");
    }
}
