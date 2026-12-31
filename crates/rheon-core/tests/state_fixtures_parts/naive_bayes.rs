//! `ew_class`'s discrete naive Bayes forms (PLAN 808, schema 76): a part of
//! `state_fixtures.rs`, kept apart to hold that file under the repository's
//! size cap. Each likelihood's options are written, with the settings only
//! it reads, and its classes hold its slots, learned: the features, or one
//! per category.

use super::*;

#[test]
fn the_naive_bayes_forms_are_written() {
    if regenerating() {
        return;
    }
    let decoded = |name: &str| -> rmpv::Value {
        let f = frozen::ALL
            .iter()
            .find(|f| f.name == name)
            .unwrap_or_else(|| panic!("{name}: no fixture; add the case and regenerate"));
        rmpv::decode::read_value(&mut f.bytes().as_slice()).unwrap()
    };
    // name, likelihood, the option only it writes, slots a class keeps,
    // whether a window is kept.
    for (name, likelihood, own, width, windowed) in [
        ("ew_class_nb_multinomial", "multinomial", None, 2, false),
        (
            "ew_class_nb_bernoulli_window",
            "bernoulli",
            Some("binarize"),
            2,
            true,
        ),
        (
            "ew_class_nb_bernoulli_window_rows",
            "bernoulli",
            Some("binarize"),
            2,
            true,
        ),
        (
            "ew_class_nb_complement_norm",
            "complement",
            Some("norm"),
            2,
            false,
        ),
        (
            "ew_class_nb_categorical",
            "categorical",
            Some("n_categories"),
            6,
            false,
        ),
    ] {
        let v = decoded(name);
        let m = at(&v, &["model", "EwClass"]).unwrap_or_else(|| panic!("{name}"));
        let nb =
            at(m, &["opts", "naive_bayes"]).unwrap_or_else(|| panic!("{name}: no naive_bayes"));
        assert_eq!(
            at(nb, &["likelihood"]).and_then(rmpv::Value::as_str),
            Some(likelihood),
            "{name}"
        );
        assert!(
            at(nb, &["alpha"])
                .and_then(rmpv::Value::as_f64)
                .is_some_and(|a| a > 0.0),
            "{name}"
        );
        if let Some(key) = own {
            assert!(
                at(nb, &[key]).is_some_and(|o| !o.is_nil()),
                "{name}: {key} not written"
            );
        }
        for key in ["binarize", "norm", "n_categories"] {
            if Some(key) != own {
                assert!(at(nb, &[key]).is_none(), "{name}: {key} written");
            }
        }
        let classes = at(m, &["diag_classes"])
            .and_then(rmpv::Value::as_array)
            .unwrap_or_else(|| panic!("{name}: no classes"));
        assert_eq!(classes.len(), 3, "{name}");
        // Under a window a class's rows may all be in its older blocks: each
        // the sums of every class, or a row of the one it names.
        let ring = at(m, &["win", "snaps", "ring"]).and_then(rmpv::Value::as_array);
        let blocks: Vec<&rmpv::Value> = (ring.into_iter().flatten())
            .map(|e| &e.as_array().unwrap()[2])
            .collect();
        let older = |i: usize| {
            blocks.iter().any(|b| {
                let classes = at(b, &["diag_classes"]).unwrap().as_array().unwrap();
                let row = at(b, &["of", "class"]).and_then(rmpv::Value::as_u64);
                assert_eq!(classes.len(), if row.is_some() { 1 } else { 3 }, "{name}");
                let of = row.map_or(Some(i), |c| (c == i as u64).then_some(0));
                of.is_some_and(|i| held(at(&classes[i], &["m"]).unwrap()) >= 1)
            })
        };
        let mut learned = 0;
        for (i, c) in classes.iter().enumerate() {
            let means = at(c, &["m"]).and_then(rmpv::Value::as_array).unwrap();
            assert_eq!(means.len(), width, "{name}: slots");
            learned += usize::from(older(i) || held(at(c, &["m"]).unwrap()) >= 1);
            // Counts read no variance: none is stepped.
            assert_eq!(held(at(c, &["v"]).unwrap()), 0, "{name}: a variance");
        }
        // The stream's labels leave a class unseen in some cases: two
        // classes learned is a fit to score. The coarse window holds rows of
        // one alone at its save.
        let least = if name == "ew_class_nb_bernoulli_window" {
            1
        } else {
            2
        };
        assert!(learned >= least, "{name}: {learned} classes learned");
        let win = at(m, &["win"]);
        assert_eq!(win.is_some_and(|w| !w.is_nil()), windowed, "{name}: window");
    }
    let prior = decoded("ew_class_nb_multinomial");
    assert!(
        at(&prior, &["model", "EwClass", "opts", "priors"]).is_some_and(|p| held(p) == 3),
        "the fixed priors beside a likelihood"
    );
    let capped = decoded("ew_class_nb_categorical");
    assert!(
        at(
            &capped,
            &["model", "EwClass", "opts", "naive_bayes", "max_state_bytes"]
        )
        .and_then(rmpv::Value::as_u64)
        .is_some(),
        "a written max_state_bytes"
    );
}
