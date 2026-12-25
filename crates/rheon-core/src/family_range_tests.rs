//! SCRATCH
use super::*;

#[test]
fn scratch_grid() {
    let s = std::fs::read_to_string("/tmp/claude-0/s/774003099758/scratchpad/ref.txt").unwrap();
    let mut o = String::new();
    for l in s.lines() {
        let v: Vec<f64> = l.split(' ').map(|t| t.parse().unwrap()).collect();
        let f = Family { family: GlmFamily::Tweedie, link: GlmLink::Log, power: v[0] };
        o += &format!("{l} {:e} {:e}\n", f.unit_deviance(v[1], v[2]), f.unit_deviance_with::<LibmMath>(v[1], v[2]));
    }
    std::fs::write(std::env::var("GRID_OUT").unwrap(), o).unwrap();
}
