//! The mode search's edges: rows whose steps converge are not bracketed,
//! rows held at or past the clip end where the slope says, and every search
//! ends.

use super::*;
use std::time::Duration;

/// `f`'s answer, given within 20 seconds: a search that never ends fails here.
fn within_the_time<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
    let thread = std::thread::spawn(f);
    for _ in 0..2000 {
        if thread.is_finished() {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    assert!(thread.is_finished(), "the search does not end");
    thread.join().expect("the search does not panic")
}

fn obs(family: KalmanFamily, link: KalmanLink, var_power: Option<f64>) -> KalmanObs {
    KalmanObs {
        family,
        link,
        var_power,
        filter: KalmanFilter::Ekf,
        ..KalmanObs::default()
    }
}

fn poisson() -> KalmanObs {
    obs(KalmanFamily::Poisson, KalmanLink::Log, None)
}

/// A row: the prior `N(eta, v)`, its target, weight and scale.
#[derive(Clone)]
struct Case {
    obs: KalmanObs,
    eta: f64,
    v: f64,
    y: f64,
    w: f64,
    phi: f64,
}

impl Case {
    /// The row as the model meets it, its observation's dispersion the
    /// row's scale.
    fn new(obs: KalmanObs, eta: f64, v: f64, y: f64, w: f64, phi: f64) -> Self {
        let obs = KalmanObs {
            dispersion: phi,
            ..obs
        };
        Case {
            obs,
            eta,
            v,
            y,
            w,
            phi,
        }
    }

    fn row(&self) -> RowPosterior<'_> {
        RowPosterior {
            obs: &self.obs,
            eta: self.eta,
            v: self.v,
            y: self.y,
            weight: self.w,
            phi: self.phi,
        }
    }

    /// `f'` in the index `e`, from each family's score `w (y − μ) m / (φ V)`
    /// under the log link.
    fn slope(&self, e: f64) -> f64 {
        let p = match self.obs.family {
            KalmanFamily::Gaussian => 0.0,
            KalmanFamily::Poisson => 1.0,
            KalmanFamily::Gamma => 2.0,
            _ => self.obs.var_power.unwrap_or(1.5),
        };
        let score = self.y * (e * (1.0 - p)).exp() - (e * (2.0 - p)).exp();
        (e - self.eta) / self.v - self.w * score / self.phi
    }
}

/// The mode of `case` and the number of rows bracketed finding it.
fn mode_and_brackets(case: Case) -> (f64, bool, usize) {
    within_the_time(move || {
        BRACKETS.with(|c| c.set(0));
        let m = case.row().mode(None).expect("a mode");
        (
            case.eta + m.delta,
            m.flat,
            BRACKETS.with(std::cell::Cell::get),
        )
    })
}

/// Rows whose Newton steps reach the rounding floor of the index end there,
/// and none of them is bracketed: a step within a rounding of the index is
/// no step, however large the decrement it stands for.
#[test]
fn a_row_settled_to_the_index_rounding_is_not_bracketed() {
    let gaussian = obs(KalmanFamily::Gaussian, KalmanLink::Log, None);
    // A prior so tight that the step is half a rounding of 1, against a
    // scale so small that the step's decrement is past the cosmetic floor.
    let tight = Case::new(gaussian.clone(), 0.0, 1.1e-26, 1.0 + 1e-10, 1.0, 1e-20);
    // A mean of 1e12, whose rounding is a step of a few roundings of 27.6.
    let far = Case::new(gaussian, 13.8, 1e3, 27.6f64.exp(), 1.0, 1e-12);
    for case in [tight, far] {
        let (e, flat, n) = mode_and_brackets(case.clone());
        assert!(!flat, "{}", case.eta);
        assert_eq!(n, 0, "eta {} -> {e}", case.eta);
    }
}

/// A row whose objective falls all the way to the clip ends on it, saying
/// its far side is flat, and needs no bracket.
#[test]
fn a_mode_at_the_clip_is_reached_by_the_steps() {
    let gamma = obs(KalmanFamily::Gamma, KalmanLink::Log, None);
    for (case, bound) in [
        (Case::new(poisson(), 20.0, 100.0, 1e20, 1.0, 1.0), ETA_CLIP),
        (Case::new(poisson(), 29.0, 100.0, 1e20, 1.0, 1.0), ETA_CLIP),
        (Case::new(gamma, -20.0, 40.0, 1e-40, 3.0, 1.0), -ETA_CLIP),
    ] {
        let (e, flat, n) = mode_and_brackets(case.clone());
        assert!(flat && (e - bound).abs() < 1e-12, "{}: {e}", case.eta);
        assert_eq!(n, 0, "eta {}", case.eta);
    }
}

/// Rows whose first step overshoots the clip, and whose point on it is not
/// taken, so the search halves back inside: it ends at the slope's sign
/// change, with no bracket.
#[test]
fn a_step_past_the_clip_that_is_not_taken_is_halved_back_inside() {
    let of = Case::new;
    for case in [
        of(
            poisson(),
            -2.618_817_351_666_830_7,
            2_089.133_229_278_75,
            510.0,
            0.423_014_264_820_507_4,
            0.235_677_079_967_434_73,
        ),
        of(
            obs(KalmanFamily::Gamma, KalmanLink::Log, None),
            -3.908_930_099_514_94,
            370.036_503_064_575_47,
            1.337_940_150_240_579_7e-6,
            41.149_625_635_474_14,
            4.498_160_411_648_149,
        ),
        of(
            obs(KalmanFamily::Gaussian, KalmanLink::Log, None),
            0.231_729_757_955_960_74,
            0.980_367_823_834_744_2,
            1_750_343_532.007_606_5,
            0.599_914_111_535_386,
            0.120_674_819_207_782_74,
        ),
        of(
            obs(KalmanFamily::Tweedie, KalmanLink::Log, Some(2.5)),
            1.169_748_447_836_980_2,
            5.835_891_994_330_146,
            0.193_761_943_467_430_75,
            3.659_322_201_169_24,
            0.723_466_411_177_594_2,
        ),
    ] {
        let (e, flat, n) = mode_and_brackets(case.clone());
        assert!(!flat, "eta {}", case.eta);
        assert_eq!(n, 0, "eta {} -> {e}", case.eta);
        let h = 1e-6 * (1.0 + e.abs());
        assert!(
            case.slope(e - h) < 0.0 && case.slope(e + h) > 0.0,
            "eta {}: {e}",
            case.eta
        );
    }
}

/// The bracket alone, from an index of 0 exactly, where its first width may
/// not scale to nothing: it ends at the slope's sign change.
#[test]
fn the_bracket_from_an_index_of_zero_finds_the_sign_change() {
    let case = Case::new(poisson(), 0.0, 1.0, 5.0, 1.0, 1.0);
    let c = case.clone();
    let (delta, _, flat) = within_the_time(move || c.row().bracketed(0.0, 1.0).expect("a bracket"));
    let e = case.eta + delta;
    assert!(!flat, "{e}");
    assert!(
        case.slope(e - 1e-9) < 0.0 && case.slope(e + 1e-9) > 0.0,
        "{e}"
    );
}

/// The intercept after one row of target `y`, from the prior `N(eta, v)`.
fn after_one_row(filter: KalmanFilter, eta: f64, v: f64, y: f64) -> f64 {
    let cfg = KalmanCfg {
        n_features: 1,
        n_targets: 1,
        fit_intercept: true,
        decay: Decay::Halflife(200.0),
        half_life: Vec::new(),
        q: Some(vec![0.0; 2]),
        obs_var: None,
        p0: 1.0,
        share_p: false,
        min_weight: 0.0,
        revert_half_life: vec![f64::INFINITY],
        standardize: false,
        min_weight_holds_learning: false,
        noise_units: false,
        horizons: Vec::new(),
        obs: KalmanObs {
            filter,
            ..poisson()
        },
        coef_prior: None,
        emit_loglik: false,
        emit_mahal: false,
        calibrated_noise: false,
    };
    let mut m = Kalman::new(cfg).unwrap();
    m.beta[0] = vec![eta, 0.0];
    m.p[0].fill(0.0);
    m.p[0][0] = v;
    m.wj[0] = 1.0;
    crate::OnlineModel::step(&mut m, &[0.0], &[Some(y)], 0.0, 1.0);
    m.beta[0][0]
}

/// The unscented step is taken while its index stays inside the clip, and
/// past it the row takes the iterated step, which is held to the clip.
#[test]
fn an_unscented_step_past_the_clip_gives_way_to_the_iterated_one() {
    let both = |v: f64, y: f64| {
        (
            after_one_row(KalmanFilter::Ukf, 29.0, v, y),
            after_one_row(KalmanFilter::Ekf, 29.0, v, y),
        )
    };
    // A target far above the mean at 29: the unscented index passes 30.
    let (ukf, ekf) = both(0.01, 1e14);
    assert_eq!(ukf, ekf);
    assert!(ukf <= ETA_CLIP, "{ukf}");
    // A count of 0: the unscented step is short and inside, the iterated
    // one long, so the two are told apart.
    let (ukf, ekf) = both(1.0, 0.0);
    assert!(ukf > 27.0 && ukf < 29.0 && ekf < 5.0, "{ukf} {ekf}");
}

/// Rows whose Newton steps close on the mode quadratically end there without
/// a bracket, each found by a search over random rows: a step at the index's
/// rounding ends the search, and backtracking stops at that rounding too.
#[test]
fn a_row_whose_steps_converge_is_not_bracketed() {
    let of = Case::new;
    let gaussian = obs(KalmanFamily::Gaussian, KalmanLink::Log, None);
    for case in [
        of(
            gaussian.clone(),
            -16.617_590_856_912_68,
            0.014_830_329_057_217_36,
            101_284_690_284.207_93,
            0.668_462_387_590_385_8,
            0.053_067_431_339_686_61,
        ),
        of(
            gaussian.clone(),
            10.324_531_297_164_22,
            870.738_771_613_927_6,
            3_035_759_686_674.311_5,
            18.536_956_836_039_238,
            0.031_675_504_639_890_44,
        ),
        of(
            obs(KalmanFamily::Gamma, KalmanLink::Inverse, None),
            0.292_051_287_828_250_96,
            6.610_408_007_743_194,
            847_333_533_973.544_4,
            1.400_458_065_155_873_3,
            0.019_303_940_527_394_075,
        ),
        of(
            obs(KalmanFamily::Tweedie, KalmanLink::Log, Some(1.5)),
            -16.069_642_698_286_422,
            750.619_559_346_806_5,
            43_418_824.228_939_064,
            0.050_095_605_430_298_666,
            0.062_033_387_395_189_175,
        ),
        of(
            obs(KalmanFamily::Tweedie, KalmanLink::Power, Some(1.5)),
            0.211_371_005_220_654_22,
            0.103_537_410_411_426_06,
            238_042_907_843.224_5,
            33.722_556_754_623_56,
            0.028_443_217_768_217_04,
        ),
        of(
            obs(KalmanFamily::Gamma, KalmanLink::Inverse, None),
            45.885_827_814_277_49,
            544.790_272_290_822_4,
            1_863_905_847.243_35,
            18.777_322_057_087_64,
            0.955_332_642_382_619_7,
        ),
        of(
            poisson(),
            -16.549_470_869_011_28,
            0.126_299_649_036_521_77,
            950_962_487_626.0,
            35.280_960_506_324_87,
            0.363_884_151_376_716_8,
        ),
    ] {
        let (e, _, n) = mode_and_brackets(case.clone());
        assert_eq!(n, 0, "eta {} -> {e}", case.eta);
        // The score [`Case::slope`] writes out is the log link's.
        if case.obs.link == KalmanLink::Log {
            let h = 1e-6 * (1.0 + e.abs());
            assert!(
                case.slope(e - h) < 0.0 && case.slope(e + h) > 0.0,
                "eta {}: {e}",
                case.eta
            );
        }
    }
}

/// `e` is the first minimum downhill of the prior: the slope keeps its sign
/// from the prior to it, and changes there.
fn assert_first_minimum(case: &Case, e: f64) {
    let start = case.slope(case.eta).signum();
    let h = 1e-6 * (1.0 + e.abs());
    for i in 0..2000 {
        let t = case.eta + (e + h * start - case.eta) * f64::from(i) / 2000.0;
        assert_eq!(
            case.slope(t).signum(),
            start,
            "{}: {t} before {e}",
            case.eta
        );
    }
    assert!(case.slope(e + h * start).signum() == start, "{e}");
    assert!(case.slope(e - h * start).signum() == -start, "{e}");
}

/// Where an objective has two minima, the search ends at the one first
/// downhill of the prior on these rows, though the other lies far off and
/// lower.
#[test]
fn a_row_with_two_minima_ends_at_the_one_first_downhill() {
    let gaussian = obs(KalmanFamily::Gaussian, KalmanLink::Log, None);
    let of = Case::new;
    for case in [
        of(
            gaussian.clone(),
            2.101_048_788_762_005_5e-5,
            7.610_872_210_716_831e-17,
            9_778_267_307_469.727,
            25.137_081_192_246_296,
            0.052_163_610_133_936_92,
        ),
        of(
            obs(KalmanFamily::Tweedie, KalmanLink::Log, Some(2.5)),
            1.226_552_643_630_874_7,
            0.096_606_522_697_110_54,
            2.564_457_398_140_61e-12,
            11.827_051_332_445_256,
            0.935_316_717_040_510_8,
        ),
    ] {
        let (e, _, _) = mode_and_brackets(case.clone());
        assert_first_minimum(&case, e);
    }
    // Minima 0.43 and 6.79 above the prior, the bracket alone.
    let case = of(
        gaussian,
        -2.029_040_105_827_729_4,
        0.017_805_782_615_706_71,
        119.632_612_645_206_5,
        1.0,
        1.0,
    );
    let c = case.clone();
    let (delta, _, _) = within_the_time(move || {
        let mu = c.obs.mean_libm(c.eta).expect("a mean").1;
        c.row().bracketed(0.0, mu).expect("a bracket")
    });
    assert!(delta < 1.0, "{delta}");
    assert_first_minimum(&case, case.eta + delta);
}

/// Where the objective still falls at the clip, by however little, the mode
/// is on it and flat, so the row keeps the variance it has.
#[test]
fn a_mode_on_the_clip_by_a_little_slope_is_flat() {
    let gamma = obs(KalmanFamily::Gamma, KalmanLink::Log, None);
    let gaussian = obs(KalmanFamily::Gaussian, KalmanLink::Log, None);
    for case in [
        Case::new(
            gamma,
            8.0,
            1_685.003_592_547_624,
            11_976_459_654_182.332,
            1.0,
            9.200_868_699_614_76,
        ),
        Case::new(
            gaussian,
            29.0,
            211.0,
            85_495_836_538_594.92,
            1.0,
            1.682_776_990_399_864_8e29,
        ),
    ] {
        assert!(case.slope(ETA_CLIP) < 0.0, "{}", case.eta);
        let (e, flat, _) = mode_and_brackets(case.clone());
        assert!((e - ETA_CLIP).abs() < 1e-12, "{}: {e}", case.eta);
        assert!(flat, "{}", case.eta);
    }
}

/// A slope whose square is past the doubles is still a slope: the row's mode
/// is found, on the clip or inside it, as just below the overflow.
#[test]
fn a_slope_whose_square_overflows_still_finds_the_mode() {
    for w in [1e53, 1e55] {
        let (e, flat, _) = mode_and_brackets(Case::new(poisson(), 0.0, 1.0, 1e100, w, 1.0));
        assert!((e - ETA_CLIP).abs() < 1e-12 && flat, "{w}: {e} {flat}");
    }
    // The prior weighs nothing beside the row: the mode is ln y.
    for phi in [1e-57, 1e-60] {
        let (e, flat, _) = mode_and_brackets(Case::new(poisson(), 0.0, 1.0, 1e6, 1e90, phi));
        assert!((e - 1e6f64.ln()).abs() < 1e-9 && !flat, "{phi}: {e} {flat}");
    }
}
