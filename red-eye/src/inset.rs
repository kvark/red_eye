//! The acquisition inset (M4): when a target is matched, a freeze-frame of
//! it zooms into a panel, resolving from coarse blocks to sharp, under
//! "TARGET ACQUIRED", and holds there a while.
//!
//! The frame is the first camera frame after the match, frozen into a
//! texture of its own; the crop is the target's box with room around it.

use mar_core::perception::Rect;

/// Where the panel is, in the HUD's panels layer (normalised image
/// coordinates): bottom right, clear of the other panels. It is as wide as
/// it is tall there, which on the 4:3 image is a 4:3 panel.
pub const RECT: [f32; 4] = [0.70, 0.56, 0.92, 0.78];

/// Seconds the inset stays up.
pub const SHOWN: f32 = 6.0;

/// Mosaic cells across at each step of the resolve, a step every
/// [`STEP`] seconds, then the image itself.
const STEPS: [f32; 4] = [4.0, 8.0, 16.0, 32.0];
const STEP: f32 = 0.15;

/// Room around the target, a share of its box's size on each side.
const MARGIN: f32 = 0.25;

/// The part of the image the inset shows for a target boxed by `rect`:
/// the box with a margin, made square in normalised coordinates (so 4:3 in
/// pixels, as the panel is), and moved inside the image where it would
/// spill out.
pub fn crop(rect: &Rect) -> [f32; 4] {
    let [cx, cy] = rect.center();
    let side = (rect.width().max(rect.height()) * (1.0 + 2.0 * MARGIN)).min(1.0);
    let half = side * 0.5;
    let x0 = (cx - half).clamp(0.0, 1.0 - side);
    let y0 = (cy - half).clamp(0.0, 1.0 - side);
    [x0, y0, x0 + side, y0 + side]
}

/// The mosaic `t` seconds after the freeze, as cells across and down (the
/// panel is 4:3, so a quarter fewer down), or none once resolved.
pub fn mosaic(t: f32) -> [f32; 2] {
    let step = (t.max(0.0) / STEP) as usize;
    match STEPS.get(step) {
        Some(&across) => [across, across * 0.75],
        None => [0.0, 0.0],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_crop_frames_the_target_with_room_and_stays_in_the_image() {
        let tall = Rect::new(0.4, 0.3, 0.5, 0.7);
        let [x0, y0, x1, y1] = crop(&tall);
        // Square, a margin bigger than the box's longer side, around it.
        assert!(((x1 - x0) - (y1 - y0)).abs() < 1e-6);
        assert!((x1 - x0 - 0.4 * 1.5).abs() < 1e-5);
        assert!(x0 < 0.4 && x1 > 0.5 && y0 < 0.3 && y1 > 0.7);
        // At the edge: moved in, not cut.
        let corner = Rect::new(0.85, 0.0, 1.0, 0.2);
        let [x0, y0, x1, y1] = crop(&corner);
        assert!(x0 >= 0.0 && y0 >= 0.0 && x1 <= 1.0 + 1e-6 && y1 <= 1.0 + 1e-6);
        assert!((x1 - x0 - 0.3).abs() < 1e-5);
    }

    #[test]
    fn the_inset_resolves_from_coarse_blocks_to_sharp() {
        assert_eq!(mosaic(0.0), [4.0, 3.0]);
        assert_eq!(mosaic(0.2), [8.0, 6.0]);
        assert_eq!(mosaic(0.5), [32.0, 24.0]);
        assert_eq!(mosaic(0.7), [0.0, 0.0]);
    }
}
