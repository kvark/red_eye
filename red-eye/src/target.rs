//! The named target in the world: where it was last seen, how big it is,
//! and where that is from the head now.
//!
//! Detection only knows what the camera sees this moment. Once a target is
//! matched, RedEye remembers it in the world, so turning away, or the
//! detector missing it for a while, does not forget it: the HUD keeps a
//! marker on the spot it was last seen, or an arrow at the edge of view
//! towards it, with its bearing and range.

use mar_core::perception::track::TrackId;
use mar_core::projection::{CameraModel, Pose, Vec3};

/// What RedEye remembers of its target.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Memory {
    pub track: TrackId,
    /// Where it was last seen, in the XR base space.
    pub point: Vec3,
    /// When, in HUD seconds.
    pub seen: f32,
    /// Its width and height in metres, as last measured from its outline.
    pub size: Option<[f32; 2]>,
}

/// The remembered target as seen from the head now: what the HUD shows of
/// it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sighting {
    /// Where it shows in the camera image, when it is in view.
    pub uv: Option<[f32; 2]>,
    /// Its depth along the camera's axis, to place marks on it.
    pub depth: f32,
    /// Metres from the head.
    pub range: f32,
    /// Degrees to turn to face it, right positive, and to look up to it.
    pub bearing: f32,
    pub elevation: f32,
    /// Where an arrow at the edge of view points it out, in normalised
    /// image coordinates, and the direction it points, in radians in image
    /// axes (x right, y down).
    pub edge: [f32; 2],
    pub heading: f32,
    /// Seconds since it was last seen.
    pub since_seen: f32,
}

/// How far in from the image's edges something counts as in view, and an
/// edge arrow sits.
const VIEW_MARGIN: f32 = 0.06;
const EDGE_MARGIN: f32 = 0.12;

/// Where `memory`'s target is from a head at `head` with `camera`, at
/// `now` seconds.
pub fn sight(memory: &Memory, head: &Pose, camera: &CameraModel, now: f32) -> Sighting {
    // In the head's frame: x right, y up, -z ahead.
    let local = head.inverse_apply(memory.point);
    let range = local.iter().map(|v| v * v).sum::<f32>().sqrt();
    let level = (local[0] * local[0] + local[2] * local[2]).sqrt();
    let bearing = local[0].atan2(-local[2]).to_degrees();
    let elevation = local[1].atan2(level).to_degrees();
    let (uv, depth) = camera.locate(local);
    let inside = |v: f32| (VIEW_MARGIN..=1.0 - VIEW_MARGIN).contains(&v);
    let in_view = depth > 0.0 && inside(uv[0]) && inside(uv[1]);
    // Towards it from the middle of the view: along its image position
    // when ahead, else by the turn it takes, which also covers behind.
    let toward = if depth > 0.0 {
        [uv[0] - 0.5, uv[1] - 0.5]
    } else {
        [bearing.to_radians().sin(), -elevation.to_radians().sin()]
    };
    let (edge, heading) = edge_of_view(toward);
    Sighting {
        uv: in_view.then_some(uv),
        depth,
        range,
        bearing,
        elevation,
        edge,
        heading,
        since_seen: now - memory.seen,
    }
}

/// Where a ray from the middle of the image along `toward` (image axes)
/// meets a frame inset from its edges, and the ray's angle.
fn edge_of_view(toward: [f32; 2]) -> ([f32; 2], f32) {
    let length = (toward[0] * toward[0] + toward[1] * toward[1]).sqrt();
    let d = if length > 1e-6 {
        toward.map(|v| v / length)
    } else {
        [0.0, -1.0]
    };
    let half = 0.5 - EDGE_MARGIN;
    let reach = |v: f32| {
        if v.abs() > 1e-6 {
            half / v.abs()
        } else {
            f32::INFINITY
        }
    };
    let t = reach(d[0]).min(reach(d[1]));
    ([0.5 + d[0] * t, 0.5 + d[1] * t], d[1].atan2(d[0]))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A camera at the head looking ahead, 90 degrees across: Android axes
    /// (y down, z ahead) turned onto OpenXR's.
    fn camera() -> CameraModel {
        CameraModel {
            focal: [320.0, 320.0],
            principal: [320.0, 320.0],
            size: [640, 640],
            orientation: [1.0, 0.0, 0.0, 0.0],
            position: [0.0; 3],
        }
    }

    fn memory(point: Vec3) -> Memory {
        Memory {
            track: 1,
            point,
            seen: 1.0,
            size: None,
        }
    }

    #[test]
    fn a_target_ahead_is_in_view_at_its_depth() {
        let head = Pose {
            orientation: [0.0, 0.0, 0.0, 1.0],
            position: [0.0, 1.6, 0.0],
        };
        let s = sight(&memory([0.2, 1.6, -2.0]), &head, &camera(), 3.0);
        let uv = s.uv.expect("in view");
        assert!(uv[0] > 0.5 && (uv[1] - 0.5).abs() < 1e-4, "{uv:?}");
        assert!((s.depth - 2.0).abs() < 1e-4);
        assert!((s.range - 2.0f32.hypot(0.2)).abs() < 1e-4);
        assert!(s.bearing > 0.0 && s.bearing < 10.0, "{}", s.bearing);
        assert!(s.elevation.abs() < 1e-3);
        assert_eq!(s.since_seen, 2.0);
    }

    #[test]
    fn a_target_out_of_view_gets_an_arrow_on_its_side() {
        let head = Pose::IDENTITY;
        // To the right and a little behind.
        let s = sight(&memory([3.0, 0.0, 1.0]), &head, &camera(), 1.0);
        assert_eq!(s.uv, None);
        assert!(s.bearing > 90.0, "{}", s.bearing);
        assert!(
            (s.edge[0] - (1.0 - EDGE_MARGIN)).abs() < 1e-4,
            "{:?}",
            s.edge
        );
        assert!(s.heading.abs() < 0.1, "points right: {}", s.heading);
        // Above, ahead: the arrow is at the top, pointing up.
        let s = sight(&memory([0.0, 5.0, -1.0]), &head, &camera(), 1.0);
        assert_eq!(s.uv, None);
        assert!((s.edge[1] - EDGE_MARGIN).abs() < 1e-4, "{:?}", s.edge);
        assert!(
            (s.heading + std::f32::consts::FRAC_PI_2).abs() < 0.1,
            "{}",
            s.heading
        );
        // Straight behind: turn either way, but the arrow stays on the frame.
        let s = sight(&memory([0.0, 0.0, 2.0]), &head, &camera(), 1.0);
        assert_eq!(s.uv, None);
        let on_frame =
            |v: f32| (v - EDGE_MARGIN).abs() < 1e-4 || (v - 1.0 + EDGE_MARGIN).abs() < 1e-4;
        assert!(on_frame(s.edge[0]) || on_frame(s.edge[1]), "{:?}", s.edge);
    }

    #[test]
    fn turning_the_head_moves_the_target_across_the_view() {
        // Head turned 30 degrees left (about +y): a target ahead in the
        // world is now to the right.
        let half = 15f32.to_radians();
        let head = Pose {
            orientation: [0.0, half.sin(), 0.0, half.cos()],
            position: [0.0; 3],
        };
        let s = sight(&memory([0.0, 0.0, -2.0]), &head, &camera(), 1.0);
        assert!((s.bearing - 30.0).abs() < 0.1, "{}", s.bearing);
        assert!(s.uv.expect("in view")[0] > 0.7);
    }
}
