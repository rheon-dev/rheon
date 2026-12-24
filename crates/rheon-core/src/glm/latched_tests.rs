//! Targets a long gap stopped for good under 2.2.0, started again once as
//! their states are loaded (the `latched` module).

use super::prox_tests::{gamma_draw, lcg, normal, poisson_draw, tweedie_draw};
use super::*;
use crate::SCHEMA_VERSION;

const LATCHED: [(&str, &str); 4] = [
    ("poisson", POISSON),
    ("gamma", GAMMA),
    ("binomial", BINOMIAL),
    ("tweedie", TWEEDIE),
];

/// One of the states below, as its file held it.
fn frozen(hex: &str) -> State {
    let bytes: Vec<u8> = hex
        .as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|c| u8::from_str_radix(std::str::from_utf8(c).unwrap(), 16).unwrap())
        .collect();
    let s: State = rmp_serde::from_slice(&bytes).unwrap();
    assert_eq!(s.schema_version, 75, "a state 2.2.0 wrote");
    s
}

fn at_schema(mut s: State, version: u32) -> State {
    s.schema_version = version;
    s
}

fn bytes(m: &Glm) -> Vec<u8> {
    rmp_serde::to_vec_named(&m.state()).unwrap()
}

fn draw(c: &GlmCfg, mu: f64, s: &mut u64) -> f64 {
    match c.family {
        GlmFamily::Binomial => f64::from(lcg(s) < mu),
        GlmFamily::Gamma => gamma_draw(s, 2.0, mu / 2.0),
        GlmFamily::Tweedie => tweedie_draw(s, mu, c.var_power),
        _ if mu < 300.0 => poisson_draw(s, mu),
        _ => (mu + mu.sqrt() * normal(s)).round(),
    }
}

/// Rows of the streams the frozen states were saved from: three normal
/// features of spread 0.4, `η = 0.5 x0 − 0.3 x1 + 0.4 x2`.
fn rows(c: &GlmCfg, n: usize, seed: u64) -> Vec<(Vec<f64>, f64, f64)> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x0915;
    (0..n)
        .map(|_| {
            let x: Vec<f64> = (0..3).map(|_| 0.4 * normal(&mut s)).collect();
            let eta = 0.5 * x[0] - 0.3 * x[1] + 0.4 * x[2];
            let mu = c.family().mean(eta).unwrap().1;
            let y = draw(c, mu, &mut s);
            (x, y, eta)
        })
        .collect()
}

/// **A latched state of 2.2.0 serves again.** Read as a state of this schema
/// each goes on as it was saved and serves none of 1,500 rows, or none near
/// the truth. Loaded as the schema-75 state it is, its target starts again:
/// from the 100th row at least 95% are served, none more than 3 off in `η`.
/// Saved again it is a state of this schema, which a reload leaves alone and
/// continues to the bit.
#[test]
fn a_latched_state_of_2_2_0_starts_again_once() {
    for (what, hex) in LATCHED {
        let old = frozen(hex);
        let held = Glm::restore(&at_schema(old.clone(), SCHEMA_VERSION)).unwrap();
        assert!(held.past_the_clip(0), "{what}");
        let mut m = Glm::restore(&old).unwrap();
        assert!(m.level_waits() && m.refit[0].over_budget, "{what}");
        assert_eq!((m.w_target[0], m.x_weight[0]), (0.0, 0.0), "{what}");
        assert!(m.beta[0].iter().chain(&m.gram[0]).all(|&v| v == 0.0));
        assert_eq!(m.w_sum, held.w_sum, "{what}: the shared weight goes on");
        assert!(!m.past_the_clip(0), "{what}");

        let mut stuck = held;
        let (mut near, mut served) = (0, 0);
        let all = rows(&m.cfg.clone(), 1500, 1);
        for (i, (x, y, eta)) in all.iter().enumerate() {
            let off = |m: &mut Glm| {
                let p = m.step(x, &[Some(*y)], 1.0, 1.0).pred[0];
                let at = match m.cfg.family {
                    GlmFamily::Binomial => (p / (1.0 - p)).ln(),
                    _ => p.ln(),
                };
                p.is_finite().then(|| (at - eta).abs())
            };
            near += usize::from(off(&mut stuck).is_some_and(|e| e < 3.0));
            if i == 20 || i == 700 {
                let s: State = rmp_serde::from_slice(&bytes(&m)).unwrap();
                assert_eq!(s.schema_version, SCHEMA_VERSION, "{what}");
                let mut again = Glm::restore(&s).unwrap();
                assert_eq!(bytes(&again), bytes(&m), "{what}");
                let mut on = m.clone();
                for (x, y, _) in &all[i..i + 50] {
                    let p = on.step(x, &[Some(*y)], 1.0, 1.0).pred[0].to_bits();
                    let q = again.step(x, &[Some(*y)], 1.0, 1.0).pred[0].to_bits();
                    assert_eq!(p, q, "{what}");
                }
                assert_eq!(bytes(&again), bytes(&on), "{what}");
            }
            let e = off(&mut m);
            assert!(e.is_none_or(|e| e < 3.0), "{what}: row {i} off by {e:?}");
            served += usize::from(i >= 100 && e.is_some());
        }
        assert_eq!(near, 0, "{what}: held, it served near the truth");
        assert!(served >= 1330, "{what}: served {served} of 1,400");
    }
}

fn cfg(family: GlmFamily, link: GlmLink, half: f64) -> GlmCfg {
    let State { model, .. } = frozen(POISSON);
    let ModelState::Glm(m) = model else { panic!() };
    GlmCfg {
        family,
        link,
        decay: Decay::Halflife(half),
        ..m.cfg.clone()
    }
}

/// A model that has learned 400 rows of weight `unit`.
fn trained(c: &GlmCfg, unit: f64) -> Glm {
    let mut m = Glm::new(c.clone()).unwrap();
    for (x, y, _) in rows(c, 400, 2) {
        m.step(&x, &[Some(y)], 1.0, unit);
    }
    assert!(!m.past_the_clip(0));
    m
}

/// **Both sides of the line**, `z = √(W/m − 1)`, past either end of each
/// link's clip and in the weights' own units; a fit of no slope past the clip
/// is past it whatever its weight, and one at it is not. A state of this
/// schema is never started again, nor one that keeps no feature means.
#[test]
fn a_target_starts_again_where_less_than_one_row_lies_inside_the_clip() {
    for (family, link) in [
        (GlmFamily::Poisson, GlmLink::Log),
        (GlmFamily::Binomial, GlmLink::Logit),
        (GlmFamily::Binomial, GlmLink::Probit),
        (GlmFamily::Binomial, GlmLink::CLogLog),
    ] {
        for unit in [1.0, 3.0] {
            let c = cfg(family, link, 50.0);
            let m = trained(&c, unit);
            let (lo, hi) = link.clip();
            let spread: f64 = (0..3)
                .map(|i| m.beta[0][i + 1].abs() * m.x_square[i].sqrt())
                .sum();
            let slopes: f64 = (0..3).map(|i| m.beta[0][i + 1] * m.x_mean[i]).sum();
            let z = (m.w_target[0] / unit - 1.0).sqrt();
            assert!(z > 7.0 && spread > 0.1, "{z} {spread}");
            for (end, sign) in [(hi, 1.0), (lo, -1.0)] {
                for (by, starts) in [(1.0 + 1e-6, true), (1.0 - 1e-6, false), (0.0, false)] {
                    let mut far = m.clone();
                    far.beta[0][0] = end + sign * by * z * spread - slopes;
                    let what = format!("{link:?}, unit {unit}, end {end}, {by}");
                    assert_eq!(far.past_the_clip(0), starts, "{what}");
                    if matches!(link, GlmLink::Log | GlmLink::Logit) {
                        let old = Glm::restore(&at_schema(far.state(), 75)).unwrap();
                        assert_eq!(old.level_waits(), starts, "{what}");
                        let new = Glm::restore(&far.state()).unwrap();
                        assert_eq!(bytes(&new), bytes(&far), "{what}");
                    }
                }
                let mut flat = m.clone();
                flat.beta[0][1..].fill(0.0);
                for (at, starts) in [(end, false), (end + sign * 1e-9, true)] {
                    flat.beta[0][0] = at;
                    assert_eq!(flat.past_the_clip(0), starts, "{link:?} {at}");
                }
            }
        }
    }
    let raw = GlmCfg {
        standardize: None,
        ..cfg(GlmFamily::Poisson, GlmLink::Log, 50.0)
    };
    let mut m = trained(&raw, 1.0);
    m.beta[0][0] = 1e9;
    assert!(!m.past_the_clip(0));
}

/// **The line is the most weight any rows of these moments leave inside the
/// clip.** Rows at two points, the features equal, a share `p` of them just
/// at the clip and the rest past it: the arrangement Cantelli's inequality is
/// an equality for. The rule reads the weight at the clip, `W p`, against one
/// row, both ways. With the features' correlation left out of the spread it
/// would read `z` too large by `√2` and start a target with rows inside.
#[test]
fn the_line_is_cantellis_at_rows_of_two_points() {
    let c = cfg(GlmFamily::Binomial, GlmLink::Logit, 50.0);
    let mut m = trained(&c, 1.0);
    let w = m.w_target[0];
    for (rows_inside, starts) in [(0.5, true), (0.999, true), (1.001, false), (1.5, false)] {
        let p = rows_inside / w;
        // x0 = x1 = 0 at the clip's rows and 1 at the others, x2 = 0; the
        // slopes 20 each.
        m.x_mean = vec![1.0 - p, 1.0 - p, 0.0];
        m.x_square = vec![p * (1.0 - p), p * (1.0 - p), 0.0];
        m.beta[0] = vec![crate::family::ETA_CLIP, 20.0, 20.0, 0.0];
        assert_eq!(m.past_the_clip(0), starts, "{rows_inside}");
    }
}

/// Two targets, one latched: it alone starts again, and the other goes on to
/// the bit as it does with neither started.
#[test]
fn the_other_target_goes_on_to_the_bit() {
    for family in [GlmFamily::Poisson, GlmFamily::Gamma] {
        let mut c = cfg(family, GlmLink::Log, 50.0);
        c.n_targets = 2;
        let (a, b) = (rows(&c, 900, 3), rows(&c, 900, 4));
        let mut m = Glm::new(c.clone()).unwrap();
        for ((x, y, _), (_, z, _)) in a.iter().zip(&b).take(400) {
            m.step(x, &[Some(*y), Some(*z)], 1.0, 1.0);
        }
        m.beta[1][0] = -1e11;
        let mut held = Glm::restore(&m.state()).unwrap();
        let mut old = Glm::restore(&at_schema(m.state(), 75)).unwrap();
        assert_eq!(old.beta[0], held.beta[0]);
        assert!(old.beta[1].iter().all(|&v| v == 0.0) && held.beta[1][0] == -1e11);
        assert!(!old.waits(0) && old.waits(1));
        let mut served = 0;
        for ((x, y, _), (_, z, _)) in a.iter().zip(&b).skip(400) {
            let p = old.step(x, &[Some(*y), Some(*z)], 1.0, 1.0).pred;
            let q = held.step(x, &[Some(*y), Some(*z)], 1.0, 1.0).pred;
            assert_eq!(p[0].to_bits(), q[0].to_bits(), "{family:?}");
            served += usize::from(p[1].is_finite());
        }
        assert_eq!(old.beta[0], held.beta[0], "{family:?}");
        assert_eq!(old.gram[0], held.gram[0], "{family:?}");
        assert!(served > 400, "{family:?}: {served} of 500");
    }
}

/// The features' law.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Law {
    Normal,
    /// Student's `t` on 2 degrees of freedom, of no variance.
    Heavy,
    /// Normal, each pair's correlation 0.95.
    Correlated,
}

fn features(law: Law, s: &mut u64) -> Vec<f64> {
    let shared = normal(s);
    (0..3)
        .map(|_| match law {
            Law::Normal => normal(s),
            Law::Heavy => normal(s) / (-lcg(s).max(1e-300).ln()).sqrt(),
            Law::Correlated => 0.95_f64.sqrt() * shared + 0.05_f64.sqrt() * normal(s),
        })
        .collect()
}

/// The rows of a stream before which the rule reads its target past the clip,
/// each held to a withheld prediction, and the rows served.
fn read_past(
    c: &GlmCfg,
    n: usize,
    law: Law,
    level: f64,
    slope: f64,
    last: Option<f64>,
) -> (usize, usize) {
    let mut s = 0x0915_u64 ^ (level.to_bits() >> 7);
    let mut m = Glm::new(c.clone()).unwrap();
    let (mut past, mut served) = (0, 0);
    for i in 0..n {
        let x = features(law, &mut s);
        let eta = level + slope * (0.8 * x[0] - 0.2 * x[1] + 0.6 * x[2]);
        // The mean by the link's own inverse, past the clip too.
        let mu = match c.link {
            GlmLink::Log => eta.exp(),
            _ => c.family().mean(eta).unwrap().1,
        };
        let y = match last {
            Some(v) if i >= 500 => v,
            _ => draw(c, mu, &mut s),
        };
        let at = m.past_the_clip(0);
        let p = m.step(&x, &[Some(y)], 1.0, 1.0).pred[0];
        assert!(
            !(at && p.is_finite()),
            "{:?} {:?} {law:?} at {level}, slope {slope}, row {i}: served {p}",
            c.family,
            c.link
        );
        past += usize::from(at);
        served += usize::from(p.is_finite());
    }
    (past, served)
}

/// **Wherever the rule holds, the row is withheld**, read before every row of
/// streams begun on this build, so a state it starts again at a load was
/// serving nothing. Steep fits whose mean `η` is past the clip while their
/// rows are not, of normal, heavy-tailed and correlated features: it never
/// holds.
#[test]
#[ignore = "extended: 36 streams of 1,500 rows"]
fn wherever_the_rule_holds_nothing_is_served() {
    let none = f64::INFINITY;
    for law in [Law::Normal, Law::Heavy, Law::Correlated] {
        for (link, level, slope) in [
            (GlmLink::Logit, 33.0, 30.0),
            (GlmLink::Probit, 8.0, 8.0),
            (GlmLink::CLogLog, 4.0, 4.0),
            (GlmLink::CLogLog, 6.0, 5.0),
        ] {
            for half in [200.0, 1000.0, none] {
                let c = cfg(GlmFamily::Binomial, link, half);
                let (past, served) = read_past(&c, 1500, law, level, slope, None);
                let what = format!("{link:?} {law:?} at {level}, {half}");
                assert_eq!(past, 0, "{what}");
                assert!(served > 250 || level == 6.0, "{what}: {served}");
            }
        }
    }
}

/// The same at true log-means near and past the clip, and through long runs
/// of one class, which carry a target past the clip with no gap at all: there
/// the rule does come to hold, and only where nothing is served.
#[test]
#[ignore = "extended: 30 streams of up to 3,000 rows"]
fn a_stream_with_no_gap_meets_the_rule_only_withheld() {
    let none = f64::INFINITY;
    for level in [-29.5, -30.05, -31.0] {
        for half in [50.0, 500.0, none] {
            let c = cfg(GlmFamily::Gamma, GlmLink::Log, half);
            let (past, _) = read_past(&c, 800, Law::Normal, level, 0.3, None);
            assert!(level < -30.0 || past == 0, "{level}, {half}: {past}");
        }
    }
    for (family, link) in [
        (GlmFamily::Binomial, GlmLink::Logit),
        (GlmFamily::Binomial, GlmLink::Probit),
        (GlmFamily::Binomial, GlmLink::CLogLog),
        (GlmFamily::Poisson, GlmLink::Log),
    ] {
        for last in [0.0, 1.0] {
            if family == GlmFamily::Poisson && last == 1.0 {
                continue;
            }
            for (half, n) in [(20.0, 3000), (50.0, 3000), (none, 800)] {
                let c = cfg(family, link, half);
                let (past, _) = read_past(&c, n, Law::Normal, 0.0, 0.4, Some(last));
                let what = format!("{family:?} {link:?}, all {last}, {half}");
                println!("half {what}: {past}");
                assert!(past == 0 || half < none, "{what}: {past}");
                assert!(past > 0 || half > 20.0, "{what}: never past");
            }
        }
    }
}

// The states 2.2.0 saved 600 rows after a gap, each the first of its family
// that serves none of the last 1,000 of 4,000 further rows: 1,000 rows of
// the streams of [`rows`] at a half-life of 50 rows and the default spec, a
// gap of 50 half-lives (20 for the binomial's), 600 rows. The bytes are the
// target's model as the bank's file held it.
const POISSON: &str = concat!(
    "82ae736368656d615f76657273696f6e4ba56d6f64656c81a3476c6d8da36366678daa6e5f666561747572657303",
    "a96e5f7461726765747301ad6669745f696e74657263657074c3a5646563617981a848616c666c696665cb404900",
    "0000000000a666616d696c79a7706f6973736f6ea46c696e6ba36c6f67a97661725f706f776572cb3ff800000000",
    "0000a57269646765cb3ff0000000000000aa6d696e5f776569676874cb4010000000000000aa72656669745f726f",
    "777300a86d61785f73746570cb7ff0000000000000ae61646170746976655f7265666974c3ab7374616e64617264",
    "697a65c3a5775f73756dcb40522790294df006a8775f74617267657491cb40522790294df006ab775f7461726765",
    "745f643291cb404248eb6a4e4a7ea46772616d919acb3d9de2e25d7c0a22cbbd5134b4fde1d43ecb3d7327b5e298",
    "15c6cb3d475513d53c37f8cbbd19fb7516828620cb3d70e63f237bcf73cbbd5d5fd1a574476ccb3d43ab027393c0",
    "97cb3d41c6aa74996334cb3d7195610c46e62da4626574619194cbc25b05f1ef0a4c34cb3fd9875e2f7cd97dcbbf",
    "dedf0a4841eee6cb3fd64fd7a371d7d5a572656669749187a4726f777390a76c6561726e6564cd0200a4646f6e65",
    "c3a670617373657306a66661696c6564c2ab6f7665725f627564676574c2a57472696564cd0200ae736f6c76655f",
    "6661696c7572657300a8785f73717561726593cb3fc4581a777411fdcb3fc204b828a30829cb3fc258171c8f613f",
    "a8785f776569676874cb40522790294df006a6785f6d65616e93cbbfa26c464be8ff87cb3f98fb955041a744cbbf",
    "af73afec9418a0aa6f62735f6576656e747391cb40503f8262d9581ea46b69736891cb404248eb6a4e4a7e",
);

const GAMMA: &str = concat!(
    "82ae736368656d615f76657273696f6e4ba56d6f64656c81a3476c6d8da36366678daa6e5f666561747572657303",
    "a96e5f7461726765747301ad6669745f696e74657263657074c3a5646563617981a848616c666c696665cb404900",
    "0000000000a666616d696c79a567616d6d61a46c696e6ba36c6f67a97661725f706f776572cb3ff8000000000000",
    "a57269646765cb3ff0000000000000aa6d696e5f776569676874cb4010000000000000aa72656669745f726f7773",
    "00a86d61785f73746570cb7ff0000000000000ae61646170746976655f7265666974c3ab7374616e64617264697a",
    "65c3a5775f73756dcb40522790294df006a8775f74617267657491cb40522790294df006ab775f7461726765745f",
    "643291cb404248eb6a4e4a7ea46772616d919acb40522790294df006cbc004e75cfec7042acb4027458f50ac461a",
    "cb3ffc58ce4efbaea1cbbfcf90d375ecc42ecb402487fe7f29d24fcbc011d7f5a4ac1ea5cb3ff7e516290978c2cb",
    "3ff598a54df5ad03cb40255cc3c1fc0bafa4626574619194cbc264dc6865ee65dacbc083378297e2d249cbc075bd",
    "e454171c0bcb405692085c0578fea572656669749187a4726f777390a76c6561726e6564cd0200a4646f6e65c3a6",
    "70617373657311a66661696c6564c2ab6f7665725f627564676574c2a57472696564cd0200ae736f6c76655f6661",
    "696c7572657300a8785f73717561726593cb3fc4581a777411fdcb3fc204b828a30829cb3fc258171c8f613fa878",
    "5f776569676874cb40522790294df006a6785f6d65616e93cbbfa26c464be8ff87cb3f98fb955041a744cbbfaf73",
    "afec9418a0aa64697370657273696f6e94cb3f2c0735db573a23cb3f2fe60dc470446ecb3f1cfb84831ef8f7cb3f",
    "30392d9352aee7a46b69736891cb404248eb6a4e4a7e",
);

const BINOMIAL: &str = concat!(
    "82ae736368656d615f76657273696f6e4ba56d6f64656c81a3476c6d8da36366678daa6e5f666561747572657303",
    "a96e5f7461726765747301ad6669745f696e74657263657074c3a5646563617981a848616c666c696665cb404900",
    "0000000000a666616d696c79a862696e6f6d69616ca46c696e6ba56c6f676974a97661725f706f776572cb3ff800",
    "0000000000a57269646765cb3ff0000000000000aa6d696e5f776569676874cb4010000000000000aa7265666974",
    "5f726f777300a86d61785f73746570cb7ff0000000000000ae61646170746976655f7265666974c3ab7374616e64",
    "617264697a65c3a5775f73756dcb40522790296018b5a8775f74617267657491cb40522790296018b5ab775f7461",
    "726765745f643291cb404248eb6a4e4a7ea46772616d919acb3e314f5b68f8b4f2cbbdb50f933339f641cb3e0591",
    "0d852a8ba3cbbd99df8a5fd2cd14cbbdc908e964938bbdcb3e02ecfb02bde5dacbbdafc5eb8b978a8ecb3dc18f4d",
    "80daa6eccb3dcc6ce20d11aacccb3e01fd742c16196ea4626574619194cbc19bbbe4a9a3efdacb40434a0362cbf5",
    "6dcbbfceeca9119ffc98cb4034389e20f4b211a572656669749187a4726f777390a76c6561726e6564cd0200a464",
    "6f6e65c3a670617373657305a66661696c6564c2ab6f7665725f627564676574c2a57472696564cd0200ae736f6c",
    "76655f6661696c7572657300a8785f73717561726593cb3fc4581a777407cacb3fc204b828a33bd3cb3fc258171c",
    "8eb3daa8785f776569676874cb40522790296018b5a6785f6d65616e93cbbfa26c464bd53b80cb3f98fb955022fc",
    "7dcbbfaf73afec784dd3aa6f62735f6576656e747391cb4040cad492e82240a46b69736891cb404248eb6a4e4a7e",
);

const TWEEDIE: &str = concat!(
    "82ae736368656d615f76657273696f6e4ba56d6f64656c81a3476c6d8ea36366678daa6e5f666561747572657303",
    "a96e5f7461726765747301ad6669745f696e74657263657074c3a5646563617981a848616c666c696665cb404900",
    "0000000000a666616d696c79a774776565646965a46c696e6ba36c6f67a97661725f706f776572cb3ff800000000",
    "0000a57269646765cb3ff0000000000000aa6d696e5f776569676874cb4010000000000000aa72656669745f726f",
    "777300a86d61785f73746570cb7ff0000000000000ae61646170746976655f7265666974c3ab7374616e64617264",
    "697a65c3a5775f73756dcb40522790294df006a8775f74617267657491cb40522790294df006ab775f7461726765",
    "745f643291cb404248eb6a4e4a7ea46772616d919acb3ef74b0b1f78ce43cb3e93ede60da9432ecb3ec81e314eb5",
    "da41cbbeac6ab6b81f01a2cb3e7d0fc585ac3c95cb3ece61f85b88829fcbbea8ef2cffd7799ecbbe8ba2c0d2edb9",
    "51cb3e8e8e998be9060ecb3eca688457acceb0a4626574619194cbc285215a905e3f43cb3ffc1bade8cc823fcbbf",
    "d9d1b91259c78bcb3ff215292f6215ada572656669749187a4726f777390a76c6561726e6564cd0200a4646f6e65",
    "c3a670617373657310a66661696c6564c2ab6f7665725f627564676574c2a57472696564cd0200ae736f6c76655f",
    "6661696c7572657300a8785f73717561726593cb3fc08b2e7e7e2de9cb3fc4af0ae34bb9b6cb3fc1ff1d54df6aa3",
    "a8785f776569676874cb40522790294df006a6785f6d65616e93cb3f8b60f6a602ec36cbbfa384fbae4b2e56cbbf",
    "a120967ed17a09aa64697370657273696f6e94cb3f48c8caed2f77accb3f2fdef74e3db320cb3f293b68f8502bbd",
    "cb3f30392d9352aea8ab747765656469655f706f7392cb40506399350c1b32cb40522790294df006a46b69736891",
    "cb404248eb6a4e4a7e",
);
