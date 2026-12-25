//! The kept systems' list, the kept spare and a pending solve written over
//! one.

use super::*;

fn system(scale: f64) -> System {
    System {
        a: crate::LowerTriangle::zeros(1),
        z: vec![0],
        s: vec![1.0],
        mean: vec![0.0],
        centred: false,
        scale,
        inv_diag: CachedInvDiag::default(),
        trace: CachedTrace::default(),
        intercept_weight: None,
        flat: Vec::new(),
        prior_tau: None,
    }
}

/// A list of `n` systems with a box of its own, or with none for `None`.
fn list(n: Option<usize>) -> Systems {
    Systems(n.map(|n| Box::new((0..n).map(|i| Some(system(i as f64 + 1.0))).collect())))
}

/// The list's box, to tell one allocation from another.
fn held(s: &Systems) -> Option<*const Vec<Option<System>>> {
    s.0.as_deref().map(std::ptr::from_ref)
}

/// No box, an emptied one, and one and two systems.
const SHAPES: [Option<usize>; 4] = [None, Some(0), Some(1), Some(2)];

#[test]
fn the_kept_systems_print_as_their_list() {
    for n in SHAPES {
        let s = list(n);
        assert_eq!(format!("{s:?}"), format!("{:?}", s.as_slice()), "{n:?}");
    }
}

/// A copy, made or written over another list, holds the source's systems,
/// and holds a box only where there is a system to put in it.
#[test]
fn a_copy_of_the_kept_systems_holds_a_box_only_for_a_system() {
    for from in SHAPES {
        let source = list(from);
        let some = from.is_some_and(|n| n > 0);
        let made = source.clone();
        assert_eq!(made, source, "{from:?}");
        assert_eq!(made.0.is_some(), some, "{from:?}");
        for onto in SHAPES {
            let mut copy = list(onto);
            copy.clone_from(&source);
            assert_eq!(copy, source, "{from:?} onto {onto:?}");
            assert_eq!(copy.0.is_some(), some, "{from:?} onto {onto:?}");
        }
    }
}

/// Writing over a list that holds systems keeps its box.
#[test]
fn a_copy_written_over_kept_systems_keeps_their_box() {
    for (onto, from) in [(1, 1), (2, 1), (1, 2)] {
        let mut copy = list(Some(onto));
        let before = held(&copy);
        copy.clone_from(&list(Some(from)));
        assert_eq!(held(&copy), before, "{from} onto {onto}");
    }
}

/// The spare is made on its first use and then kept, with what was put in it.
#[test]
fn a_kept_spare_is_the_same_one_every_time() {
    let mut kept = KeptSpare::default();
    assert!(!kept.is_some());
    kept.get().0.push(Arc::new(Pending::hollow()));
    assert!(kept.is_some());
    assert_eq!(kept.get().0.len(), 1);
}

/// The spare is no part of a model's state: a copy holds none, two models
/// are equal whatever theirs hold, and it prints as a name only.
#[test]
fn a_kept_spare_is_not_state() {
    let mut full = KeptSpare::default();
    full.get().0.push(Arc::new(Pending::hollow()));
    assert!(!full.clone().is_some());
    assert!(full == KeptSpare::default());
    assert_eq!(format!("{full:?}"), "Kept");
    assert_eq!(format!("{:?}", KeptSpare::default()), "Kept");
}

/// A pending solve's `numbers` says its shares are sure to be numbers: every
/// penalty is finite. It says so whether the solve was written over a kept
/// one or made afresh, the kept one being still held elsewhere.
#[test]
fn a_pending_solve_is_sure_of_numbers_only_with_finite_penalties() {
    let cases: [(f64, Option<f64>, &[f64], bool); 6] = [
        (0.1, None, &[], true),
        (0.1, Some(0.2), &[0.3, 0.4], true),
        (0.1, None, &[0.1, f64::INFINITY], false),
        (f64::NAN, None, &[0.1, 0.1], false),
        (f64::INFINITY, None, &[], false),
        (0.1, Some(f64::INFINITY), &[], false),
    ];
    for shared in [false, true] {
        for (lam, lam_intercept, lam_diag, numbers) in cases {
            let mut spare = Spare::default();
            let kept = Arc::new(Pending::hollow());
            let other = shared.then(|| Arc::clone(&kept));
            spare.0.push(kept);
            let factor = SpdFactor::of(&[2.0, 0.5, 0.5, 1.0], 2).unwrap();
            let p = spare.pending(
                factor,
                lam,
                lam_intercept,
                lam_diag.iter().copied(),
                [None, Some(1)].into_iter(),
                1.0,
                &[f64::NAN, 0.0],
                None,
                &mut Vec::new(),
            );
            assert_eq!(
                p.numbers, numbers,
                "shared {shared}: {lam} {lam_intercept:?} {lam_diag:?}"
            );
            assert_eq!(p.lam_diag, lam_diag);
            assert_eq!(p.to, [None, Some(1)]);
            drop(other);
        }
    }
}
