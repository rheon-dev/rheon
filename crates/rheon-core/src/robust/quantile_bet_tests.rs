//! The bet on the cells and the design effect, against their definitions
//! written out ([`super`]'s docs).

use std::cmp::Ordering::{self, Equal, Greater, Less};

use super::{Bet, Blocks, Row};
use crate::Stamp;

/// Uniform on `(0, 1)`.
fn lcg(s: &mut u64) -> f64 {
    *s = s
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    ((*s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
}

/// A row in one cell, and with three of them at no edge.
fn row(cell: Ordering, three: bool, u: f64, p0: f64) -> Row {
    let (side, far) = match (three, cell) {
        (false, _) => (cell, None),
        (true, Equal) => (Less, Some(Greater)),
        (true, _) => (cell, Some(cell)),
    };
    Row {
        side,
        far,
        u,
        p0,
        w: u,
    }
}

/// A bet on three cells that has seen no row: one on two starts over at the
/// first that has three, whatever it had come to.
fn on_three() -> Bet {
    Bet {
        over: Some(0.0),
        ..Bet::NEW
    }
}

/// On three cells the bet gains nothing in expectation at the chances of a
/// level that is right, whatever it has come to and at any stake.
#[test]
fn three_cells_are_fair_at_their_own_chances() {
    let mut s = 3;
    let mut at = on_three();
    for i in 0..2_000 {
        let p0 = 0.02 + 0.96 * lcg(&mut s);
        let q = p0.min(1.0 - p0);
        let u = lcg(&mut s);
        // A row starts the bet over under 1, so each outcome from a wealth
        // that no row takes there.
        at.wealth = 1e3;
        let after = |cell| {
            let mut b = at;
            b.row(row(cell, true, u, p0), 1.0);
            b.wealth
        };
        let fair = q * after(Less) + (1.0 - 2.0 * q) * after(Equal) + q * after(Greater);
        assert!((fair / 1e3 - 1.0).abs() < 1e-12, "row {i}: {fair}");
        let cell = [Less, Equal, Equal, Greater][i % 4];
        at.row(row(cell, true, u, p0), 1.0);
        assert!(at.has_shape());
    }
}

/// The sides of the prediction and of the mirrored point, over it where
/// `up`, that a row at an edge or between two may be on: the cells it touches,
/// under, middle and over.
fn edges(up: bool) -> Vec<((Ordering, Ordering), [bool; 3])> {
    let (near, far) = ([true, true, false], [false, true, true]);
    let turned = |o: (Ordering, Ordering)| if up { o } else { (o.1, o.0) };
    vec![
        (turned((Equal, Less)), near),
        (turned((Greater, Equal)), far),
        ((Equal, Equal), [true; 3]),
    ]
}

/// A row at an edge may be of either cell there, and of any of the three where
/// the two edges are one. It is paid the least of theirs, and counted in them
/// by their chances. So however many rows are at an edge, and however the
/// chances of the cells are shared between it and the rows beside it, the bet
/// gains nothing.
#[test]
fn rows_at_an_edge_gain_nothing_whatever_their_share() {
    let mut s = 13;
    let mut at = on_three();
    let mut least = f64::INFINITY;
    for i in 0..3_000 {
        let p0 = 0.02 + 0.96 * lcg(&mut s);
        let q = p0.min(1.0 - p0);
        let (u, p) = (lcg(&mut s), [q, 1.0 - 2.0 * q, q]);
        at.wealth = 1e3;
        let after = |side: Ordering, far: Ordering| {
            let far = Some(far);
            let mut b = at;
            b.row(
                Row {
                    side,
                    far,
                    u,
                    p0,
                    w: u,
                },
                1.0,
            );
            b
        };
        let inside = [(Less, Less), (Less, Greater), (Greater, Greater)];
        let pays = inside.map(|(a, b)| after(a, b).wealth);
        for ((side, far), cells) in edges(i % 2 == 0) {
            let tie = after(side, far);
            let of: f64 = (0..3).filter(|&c| cells[c]).map(|c| p[c]).sum();
            let paid = (0..3).filter(|&c| cells[c]).map(|c| pays[c]);
            assert_eq!(tie.wealth, paid.fold(f64::INFINITY, f64::min), "{i}");
            // Counted by their chances.
            let hit = |c: usize| if cells[c] { u * p[c] / of } else { 0.0 };
            assert!((tie.under - at.under - hit(0)).abs() < 1e-9, "{i}");
            let over = |b: &Bet| b.over.unwrap_or(0.0);
            assert!((over(&tie) - over(&at) - hit(2)).abs() < 1e-9, "{i}");
            // A share of each cell it touches is at the edge.
            let (mut fair, mut there) = (0.0, 0.0);
            for c in 0..3 {
                let away = if cells[c] { p[c] * lcg(&mut s) } else { p[c] };
                fair += away * pays[c];
                there += p[c] - away;
            }
            fair += there * tie.wealth;
            assert!(fair <= 1e3 * (1.0 + 1e-12), "{i}: {fair}");
            least = least.min(fair);
        }
        // Between the prediction and the mirrored point, whichever is over.
        assert_eq!(after(Greater, Less), after(Less, Greater));
        let cell = inside[[0, 1, 1, 2, 2][i % 5]];
        at.row(
            Row {
                side: cell.0,
                far: Some(cell.1),
                u,
                p0,
                w: u,
            },
            1.0,
        );
    }
    assert!(least < 990.0, "{least}");
}

/// The wealth of three cells is the product of the shares of the rows before
/// in the row's own cell over its chance, by a count of the cells kept here.
#[test]
fn three_cells_are_bet_on_at_the_rows_before() {
    let mut s = 7;
    let (mut bet, mut n) = (Bet::NEW, [0.0; 3]);
    let mut wealth = 1.0;
    for i in 0..500 {
        // Of the rows most are under, so the bet is won and goes on.
        let c = if lcg(&mut s) < 0.6 {
            0
        } else {
            1 + usize::from(lcg(&mut s) < 0.3)
        };
        let u = 0.5 + 0.5 * lcg(&mut s);
        let p = [0.1, 0.8, 0.1];
        let share = (n[c] + p[c]) / (n.iter().sum::<f64>() + 1.0);
        wealth *= 1.0 + u * (share / p[c] - 1.0);
        n[c] += u;
        if wealth < 1.0 {
            (wealth, n) = (1.0, [0.0; 3]);
        }
        bet.row(row([Less, Equal, Greater][c], true, u, 0.9), 1.0);
        assert!((bet.wealth / wealth - 1.0).abs() < 1e-9, "{i}: {bet:?}");
        assert!((bet.under - n[0]).abs() < 1e-9 && (bet.over.unwrap_or(0.0) - n[2]).abs() < 1e-9);
        wealth = wealth.min(1e200);
        bet.wealth = bet.wealth.min(1e200);
    }
    assert!(wealth > 1e100);
}

/// A step is raised to one over the design effect the bet began at, whatever it
/// has come to since, until the bet starts over; and at 1 it is the step.
#[test]
fn a_bet_keeps_the_design_effect_it_began_at() {
    let p0 = 0.5;
    let steps = |alike: &[f64]| {
        let mut b = Bet::NEW;
        for &d in alike {
            b.row(row(Greater, false, 1.0, p0), d);
        }
        b
    };
    let alone = steps(&[1.0; 6]);
    assert_eq!(
        alone.wealth,
        1.0 * 1.5 * (5.0 / 3.0) * 1.75 * 1.8 * (11.0 / 6.0)
    );
    for of in [
        [4.0, 4.0, 4.0, 4.0, 4.0, 4.0],
        [4.0, 1.0, 9.0, 1.0, 2.0, 1.0],
    ] {
        let b = steps(&of);
        assert_eq!(b.alike, 4.0);
        assert!((b.wealth / alone.wealth.powf(0.25) - 1.0).abs() < 1e-12);
        assert_eq!(
            (b.rows, b.held, b.under),
            (alone.rows, alone.held, alone.under)
        );
    }
    // Rows on both sides: started over, it takes the one of the row it starts
    // at.
    let mut b = steps(&[4.0; 3]);
    let mut over = 0;
    while b != Bet::NEW {
        b.row(row(Less, false, 1.0, p0), 2.0);
        over += 1;
        assert!(over < 50);
    }
    b.row(row(Less, false, 1.0, p0), 3.0);
    assert_eq!(b.alike, 3.0);
}

/// A bet on two cells says nothing of one on three, nor the other way round.
#[test]
fn a_change_of_cells_starts_the_bet_over() {
    for three in [false, true] {
        let mut b = Bet::NEW;
        (0..5).for_each(|_| b.row(row(Less, three, 1.0, 0.7), 2.0));
        let mut want = Bet::NEW;
        want.row(row(Less, !three, 1.0, 0.7), 5.0);
        b.row(row(Less, !three, 1.0, 0.7), 5.0);
        assert_eq!(b, want);
        assert_eq!((b.over.is_some(), b.rows, b.alike), (!three, 1.0, 5.0));
    }
}

/// The design effect against its definition: the rows put in blocks by hand
/// from their places, and each block's `(Σ z)² − Σ z²` and `Σ u² p₀ (1 − p₀)`
/// summed at the decay since it closed. A row at the prediction is in neither.
#[test]
fn the_design_effect_is_that_of_the_blocks() {
    let mut s = 11;
    let (mut blocks, mut above) = (Blocks::default(), 0);
    /// A block's rows, each `z` and `u² p₀ (1 − p₀)`, the decay since it
    /// closed, and where its first row was learned.
    struct Block {
        rows: Vec<(f64, f64)>,
        since: f64,
        until: i128,
    }
    let mut by_hand: Vec<Block> = vec![];
    let (mut at, mut side) = (0i128, Less);
    for i in 0..3_000 {
        // Rows ns apart, each learned 40 on and later by up to 9: a run of
        // them on one side as often as not.
        at += (lcg(&mut s) * 6.0) as i128;
        let learned = at + 40 + (lcg(&mut s) * 10.0) as i128;
        if lcg(&mut s) < 0.1 {
            side = [Less, Greater, Equal][(lcg(&mut s) * 3.0) as usize];
        }
        let (u, p0, lam) = (lcg(&mut s), 0.3 + 0.6 * lcg(&mut s), 0.99);
        blocks.age(lam);
        let n = by_hand.len();
        by_hand[..n.saturating_sub(1)]
            .iter_mut()
            .for_each(|b| b.since *= lam);
        if by_hand.last().is_none_or(|b| at >= b.until) {
            by_hand.push(Block {
                rows: vec![],
                since: 1.0,
                until: learned,
            });
        }
        let (mut over, mut of) = (0.0, 0.0);
        for Block { rows, since, .. } in &by_hand {
            let z: f64 = rows.iter().map(|r| r.0).sum();
            let zz: f64 = rows.iter().map(|r| r.0 * r.0).sum();
            over += since * (z * z - zz);
            of += since * rows.iter().map(|r| r.1).sum::<f64>();
        }
        let want = if of > 0.0 {
            f64::max(1.0, 1.0 + over / of)
        } else {
            1.0
        };
        let got = blocks.row(Some((Stamp::Ns(at), Stamp::Ns(learned))), side, u, p0);
        assert!((got / want - 1.0).abs() < 1e-9, "{i}: {got} {want}");
        above += usize::from(want > 2.0);
        assert!(blocks.has_shape());
        let hit = match side {
            Less => 1.0,
            Greater => 0.0,
            Equal => p0,
        };
        let rows = &mut by_hand.last_mut().expect("one is open").rows;
        let counts = if side == Equal { 0.0 } else { u * u };
        rows.push((u * (hit - p0), counts * p0 * (1.0 - p0)));
    }
    assert!(above > 1_000, "{above}");
}

/// Rows at the prediction say nothing of how the others hang together: a run of
/// ten under and thirty at it is a run of ten.
#[test]
fn rows_at_the_prediction_leave_the_design_effect() {
    let run = |tied: i32| {
        let mut b = Blocks::default();
        for i in 0..10 + tied {
            let side = if i < 10 { Less } else { Equal };
            b.row(Some((Stamp::Ns(0), Stamp::Ns(9))), side, 1.0, 0.5);
        }
        b.row(Some((Stamp::Ns(9), Stamp::Ns(18))), Less, 1.0, 0.5)
    };
    assert_eq!((run(0), run(30)), (10.0, 10.0));
    // Of nothing else, it is that of rows alone.
    let mut b = Blocks::default();
    for i in 0..5 {
        let places = Some((Stamp::Ns(i), Stamp::Ns(i + 2)));
        assert_eq!(b.row(places, Equal, 1.0, 0.5), 1.0);
    }
}

/// Rows learned from where they sit are blocks of one, at exactly 1, whether
/// or not the stream could have held them; one predicted while a row that
/// waited was in flight is of that row's block.
#[test]
fn a_row_learned_where_it_sits_is_a_block_of_its_own() {
    let mut s = 5;
    let (mut none, mut direct) = (Blocks::default(), Blocks::default());
    for i in 0..500 {
        let (u, p0) = (lcg(&mut s), lcg(&mut s));
        assert_eq!(none.row(None, Less, u, p0), 1.0);
        let here = Stamp::Ns(i);
        assert_eq!(direct.row(Some((here, here)), Less, u, p0), 1.0);
        direct.age(0.999);
        none.age(0.999);
    }
    assert_eq!(none, Blocks::default());
    assert_eq!(direct.across, 0.0);
    let mut b = Blocks::default();
    b.row(Some((Stamp::Ns(0), Stamp::Ns(10))), Less, 1.0, 0.5);
    let open = b;
    // At 9 it is of the block, at 10 it is not, though both are learned at
    // once.
    for (at, joins) in [(9, true), (10, false)] {
        let mut b = open;
        b.row(Some((Stamp::Ns(at), Stamp::Ns(at))), Less, 1.0, 0.5);
        let until = if joins { 10 } else { at };
        assert_eq!(b.until, Some(Stamp::Ns(until)));
        assert_eq!(b.z, if joins { 1.0 } else { 0.5 });
        assert_eq!(b.within, if joins { 0.0 } else { 0.25 });
    }
}

/// Sums a state holds are ones rows can have come to.
#[test]
fn damaged_sums_have_no_shape() {
    let mut good = Blocks::default();
    assert!(good.has_shape());
    for i in 0..9 {
        good.row(Some((Stamp::Ns(i), Stamp::Ns(i + 4))), Less, 1.0, 0.3);
    }
    assert!(good.has_shape());
    let mut less = good;
    less.across = -1.0;
    assert!(less.has_shape(), "blocks whose rows part");
    let damaged: [fn(&mut Blocks); 9] = [
        |b| b.z = f64::NAN,
        |b| b.zz = -1.0,
        |b| b.zz = f64::INFINITY,
        |b| b.alone = -1.0,
        |b| b.alone = f64::NAN,
        |b| b.within = -1.0,
        |b| b.within = f64::INFINITY,
        |b| b.across = f64::NAN,
        |b| b.until = Some(Stamp::Raw(f64::NAN, 0.0)),
    ];
    for (i, damage) in damaged.into_iter().enumerate() {
        let mut bad = good;
        damage(&mut bad);
        assert!(!bad.has_shape(), "{i}");
    }
    let mut bet = Bet::NEW;
    (0..5).for_each(|_| bet.row(row(Less, true, 1.0, 0.8), 2.0));
    assert!(bet.has_shape());
    let damaged: [fn(&mut Bet); 5] = [
        |b| b.over = Some(-1.0),
        |b| b.over = Some(1.0),
        |b| b.over = Some(f64::NAN),
        |b| b.alike = 0.99,
        |b| b.alike = f64::INFINITY,
    ];
    for (i, damage) in damaged.into_iter().enumerate() {
        let mut bad = bet;
        damage(&mut bad);
        assert!(!bad.has_shape(), "{i}");
    }
}
