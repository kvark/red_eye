//! The world under the code: the passthrough, graded a dark green.

/// The compositor's map from the passthrough's luminance to colour: dark
/// green, with nothing brighter than about a third, so the code over it
/// reads first and the room only as a glow behind it.
pub fn green_lut() -> [[f32; 4]; 256] {
    std::array::from_fn(|i| {
        let y = i as f32 / 255.0;
        let g = 0.02 + 0.3 * y.powf(1.4);
        [0.1 * g, g, 0.25 * g, 1.0]
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_world_is_dark_green_and_keeps_its_order() {
        let lut = green_lut();
        for pair in lut.windows(2) {
            assert!(pair[1][1] >= pair[0][1], "brighter in, brighter out");
        }
        for [r, g, b, a] in lut {
            assert!(g > r && g > b, "green over everything");
            assert!(g <= 0.33);
            assert_eq!(a, 1.0);
        }
    }
}
