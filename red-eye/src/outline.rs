//! Cutting the outlined object out of the headset's depth, on a thread of
//! its own.
//!
//! The headset senses depth for each eye in metres, every frame, from both
//! of its depth cameras. The object is the sensed surface inside its box,
//! as the detector saw it, near the depth the box is ranged at, and of
//! that the largest piece joined up without a step in depth: what else is
//! in the box at about its depth (the table under a mug, a wall's edge) is
//! mostly cut off from it by one. Each eye gets a mesh of it from its own
//! depth, in the world, with a grid fixed to it there.

use mar_core::perception::Rect;
use mar_core::perception::environment::{self, EnvironmentDepth};
use mar_core::perception::slices::{self, Anchor};
use mar_core::perception::track::TrackId;
use mar_core::projection::{CameraModel, Pose, Vec3};

/// How far nearer or farther than the depth its box is ranged at a surface
/// may be and still be the object: a share of the object's width, things
/// being about as deep as they are wide, and metres more for the depth's
/// noise. What is well behind the object, past it in its box, is left
/// out.
const BAND: f32 = 0.6;
const BAND_MARGIN: f32 = 0.1;

/// Neighbouring depth pixels further apart than this ratio are not one
/// surface: an object's edge against what is behind it, or a fold of its
/// own.
const GAP: f32 = 1.12;

/// Fewer depth pixels than this on the object in an eye is no outline: the
/// depth is too coarse for it there.
const SMALLEST: usize = 6;

/// How many slices span an object before its grid's spacing is set again:
/// fixed spacing holds the grid still, but an object that has grown or
/// shrunk far enough (walked up to, walked away from) needs a new one.
const SLICES_SPAN: std::ops::RangeInclusive<f32> = 6.0..=24.0;

/// The placement plane's limits: the depth sensor's useful range.
pub const PLACEMENT_RANGE: std::ops::RangeInclusive<f32> = 0.3..=6.0;

/// An outlined object's grid, fixed in the world while it stays outlined.
#[derive(Clone, Copy, Debug)]
pub struct GridLock {
    pub track: TrackId,
    pub anchor: Anchor,
    pub spacing: f32,
}

/// Everything a cut needs, copied off the display thread's state.
#[derive(Clone, Debug)]
pub struct Job {
    pub track: TrackId,
    /// The object's box, in the camera image the detector found it in, and
    /// the head's pose when that image was taken.
    pub rect: Rect,
    pub seen: Pose,
    pub camera: CameraModel,
    /// The headset's newest depth, placed in the world by its own views.
    pub environment: EnvironmentDepth,
    /// The object's grid, if it already has one.
    pub grid: Option<GridLock>,
}

/// A cut object.
#[derive(Debug)]
pub struct Outline {
    pub track: TrackId,
    /// Its surface in the world as each eye's depth senses it, in OpenXR's
    /// view order, as `render::MeshPass` draws it: a triangle list of
    /// positions with coverage, 1 on the object. Empty for an eye that
    /// sees too little of it.
    pub meshes: [Vec<[f32; 4]>; 2],
    /// Its width across the view it was seen from and its height, in
    /// metres.
    pub size: [f32; 2],
    /// Its depth along the camera's axis, from where it was seen, and the
    /// point of its surface that depth is the median at.
    pub ranged: (f32, Vec3),
    /// The nearest and farthest of its surface ahead of the eye its size
    /// was measured in, for the log.
    pub span: (f32, f32),
    pub grid: GridLock,
}

/// One eye's depth pixels: the sensed surface at each, with its distance
/// ahead of the eye, and which are on the object.
struct Cut {
    points: Vec<Option<(Vec3, f32)>>,
    on: Vec<bool>,
    count: usize,
}

/// Cut `job`'s object out of the headset's depth: each eye's mesh of it,
/// its range and size, and its grid. `None` when the depth does not range
/// its box, or neither eye sees enough of it.
pub fn cut(job: &Job) -> Option<Outline> {
    let (depth, camera, seen, rect) = (&job.environment, &job.camera, &job.seen, job.rect);
    let (s, _) = environment::object_depth(depth, camera, seen, rect)?;
    let width = rect.width() * camera.size[0] as f32 / camera.focal[0] * s;
    let reach = BAND * width + BAND_MARGIN;
    // In the box, near its depth, as the camera saw it.
    let candidate = |p: Vec3| {
        let (uv, along) = camera.locate(seen.inverse_apply(p));
        (along - s).abs() <= reach
            && (rect.min[0]..=rect.max[0]).contains(&uv[0])
            && (rect.min[1]..=rect.max[1]).contains(&uv[1])
    };
    let cuts = [0, 1].map(|layer| cut_layer(depth, layer, candidate));
    // Ranged and sized in the eye that sees more of it.
    let measured = if cuts[0].count >= cuts[1].count {
        &cuts[0]
    } else {
        &cuts[1]
    };
    if measured.count < SMALLEST {
        return None;
    }
    let on_object = || {
        (measured.points.iter().zip(&measured.on))
            .filter(|(_, on)| **on)
            .filter_map(|(p, _)| *p)
    };
    // The median of its surface's depths from where it was seen.
    let mut along: Vec<(f32, Vec3)> = on_object()
        .map(|(p, _)| (camera.locate(seen.inverse_apply(p)).1, p))
        .collect();
    along.sort_by(|a, b| a.0.total_cmp(&b.0));
    let ranged = along[along.len() / 2];
    let span = on_object().fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), (_, z)| {
        (lo.min(z), hi.max(z))
    });

    // The world's grid, at a spacing for this object's size, kept while
    // its size calls for about as many slices.
    let mut grid = match job.grid {
        Some(grid) if grid.track == job.track => grid,
        _ => GridLock {
            track: job.track,
            anchor: Anchor::WORLD,
            spacing: 0.0,
        },
    };
    // Its size across the view it was seen from, and up.
    let across = Anchor::facing(seen, ranged.1).right;
    let offsets = on_object().map(|(p, _)| (p[1], p[0] * across[0] + p[2] * across[2]));
    let (low, high, left, right) = offsets.fold(
        (
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ),
        |(lo, hi, le, ri), (y, x)| (lo.min(y), hi.max(y), le.min(x), ri.max(x)),
    );
    let extent = (high - low).max(right - left);
    if grid.spacing <= 0.0 || !SLICES_SPAN.contains(&(extent / grid.spacing)) {
        grid.spacing = slices::spacing(extent);
    }
    let meshes = [0, 1].map(|layer| {
        let cut = &cuts[layer];
        if cut.count < SMALLEST {
            Vec::new()
        } else {
            mesh(depth, layer, cut)
        }
    });
    Some(Outline {
        track: job.track,
        meshes,
        size: [right - left, high - low],
        ranged,
        span,
        grid,
    })
}

/// View `layer`'s depth pixels on the object: of the sensed surfaces
/// `candidate` takes for it, the largest piece joined up without a step.
fn cut_layer(depth: &EnvironmentDepth, layer: usize, candidate: impl Fn(Vec3) -> bool) -> Cut {
    let [w, h] = depth.size.map(|v| v as usize);
    let points: Vec<Option<(Vec3, f32)>> = (0..w * h)
        .map(|i| depth.point(layer, (i % w) as u32, (i / w) as u32))
        .collect();
    let candidates: Vec<bool> = points
        .iter()
        .map(|p| p.is_some_and(|(p, _)| candidate(p)))
        .collect();
    // Label each joined-up piece by where it was found from, and keep the
    // largest.
    let mut piece = vec![usize::MAX; w * h];
    let (mut largest, mut largest_size) = (usize::MAX, 0);
    let mut stack = Vec::new();
    for start in 0..w * h {
        if !candidates[start] || piece[start] != usize::MAX {
            continue;
        }
        piece[start] = start;
        stack.push(start);
        let mut size = 0;
        while let Some(i) = stack.pop() {
            size += 1;
            let (x, y) = (i % w, i / w);
            let z = points[i].map_or(0.0, |(_, z)| z);
            let neighbours = [
                (x > 0).then(|| i - 1),
                (x + 1 < w).then(|| i + 1),
                (y > 0).then(|| i - w),
                (y + 1 < h).then(|| i + w),
            ];
            for j in neighbours.into_iter().flatten() {
                if candidates[j]
                    && piece[j] == usize::MAX
                    && points[j].is_some_and(|(_, other)| joined(z, other))
                {
                    piece[j] = start;
                    stack.push(j);
                }
            }
        }
        if size > largest_size {
            (largest, largest_size) = (start, size);
        }
    }
    let on = piece.iter().map(|&p| p == largest).collect();
    Cut {
        points,
        on,
        count: largest_size,
    }
}

/// Whether two depths are of one surface.
fn joined(a: f32, b: f32) -> bool {
    a.max(b) <= GAP * a.min(b)
}

/// View `layer`'s mesh of the object, for `render::MeshPass`: a vertex at
/// each depth pixel over the object's bounds and one beyond, at the sensed
/// surface on the object (coverage 1) and on its own ray at the object's
/// middle depth around it (coverage 0). The outline, where coverage
/// crosses one half, falls between, and the edge does not stretch back to
/// what is behind. Cells across a step in depth are left out.
fn mesh(depth: &EnvironmentDepth, layer: usize, cut: &Cut) -> Vec<[f32; 4]> {
    let [w, h] = depth.size.map(|v| v as usize);
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0, 0);
    let mut depths = Vec::with_capacity(cut.count);
    for (i, _) in cut.on.iter().enumerate().filter(|(_, on)| **on) {
        let (x, y) = (i % w, i / w);
        (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
        depths.extend(cut.points[i].map(|(_, z)| z));
    }
    if depths.is_empty() {
        return Vec::new();
    }
    depths.sort_by(f32::total_cmp);
    let middle = depths[depths.len() / 2];
    let (x0, y0) = (x0.saturating_sub(1), y0.saturating_sub(1));
    let (x1, y1) = ((x1 + 1).min(w - 1), (y1 + 1).min(h - 1));
    let vertex = |x: usize, y: usize| {
        let i = y * w + x;
        match cut.points[i] {
            Some((p, z)) if cut.on[i] => ([p[0], p[1], p[2], 1.0], Some(z)),
            _ => {
                let p = depth.at(layer, x as u32, y as u32, middle);
                ([p[0], p[1], p[2], 0.0], None)
            }
        }
    };
    let mut triangles = Vec::new();
    for y in y0..y1 {
        for x in x0..x1 {
            let quad = [
                vertex(x, y),
                vertex(x + 1, y),
                vertex(x, y + 1),
                vertex(x + 1, y + 1),
            ];
            let (near, far) = quad
                .iter()
                .filter_map(|(_, z)| *z)
                .fold((f32::INFINITY, 0.0f32), |(n, f), z| (n.min(z), f.max(z)));
            // Off the object, or across a step in it.
            if near > far || far > GAP * near {
                continue;
            }
            let [a, b, c, d] = quad.map(|(v, _)| v);
            triangles.extend_from_slice(&[a, b, c, c, b, d]);
        }
    }
    triangles
}

#[cfg(test)]
mod tests {
    use super::*;
    use mar_core::perception::environment::DepthView;

    /// The head at eye height looking down -z, the camera with it.
    fn head() -> Pose {
        Pose {
            orientation: [0.0, 0.0, 0.0, 1.0],
            position: [0.0, 1.6, 0.0],
        }
    }

    fn camera() -> CameraModel {
        CameraModel {
            focal: [500.0, 500.0],
            principal: [320.0, 240.0],
            size: [640, 480],
            orientation: [1.0, 0.0, 0.0, 0.0],
            position: [0.0; 3],
        }
    }

    /// The headset's depth for both eyes, 32 mm either side of the head,
    /// 90 degrees across: what each sees at `tx, ty` (tangents across and
    /// up from its axis) is `distance(tx, ty)` metres ahead of it.
    fn depth(distance: impl Fn(f32, f32) -> f32) -> EnvironmentDepth {
        let (w, h) = (96usize, 96usize);
        let raw = (0..2 * w * h)
            .map(|i| {
                let (x, y) = (i % w, i / w % h);
                let tx = 2.0 * (x as f32 + 0.5) / w as f32 - 1.0;
                let ty = 1.0 - 2.0 * (y as f32 + 0.5) / h as f32;
                1.0 - 0.1 / distance(tx, ty)
            })
            .collect();
        let quarter = std::f32::consts::FRAC_PI_4;
        let view = |x: f32| DepthView {
            pose: Pose {
                position: [x, 1.6, 0.0],
                ..head()
            },
            fov: [-quarter, quarter, quarter, -quarter],
        };
        EnvironmentDepth {
            size: [w as u32, h as u32],
            raw,
            views: [view(-0.032), view(0.032)],
            near: 0.1,
            far: f32::INFINITY,
        }
    }

    fn job(environment: EnvironmentDepth, rect: Rect) -> Job {
        Job {
            track: 3,
            rect,
            seen: head(),
            camera: camera(),
            environment,
            grid: None,
        }
    }

    /// Where a vertex is across the view from the head: x over distance.
    fn across(v: &[f32; 4]) -> f32 {
        let p = head().inverse_apply([v[0], v[1], v[2]]);
        p[0] / -p[2]
    }

    fn covered(mesh: &[[f32; 4]]) -> impl Iterator<Item = &[f32; 4]> {
        mesh.iter().filter(|v| v[3] == 1.0)
    }

    /// An object 0.4 m wide and 0.6 m tall a metre off, over the left of
    /// the view's middle, and a wall at 3 m everywhere else.
    fn object_before_a_wall(tx: f32, ty: f32) -> f32 {
        if (-0.3..0.1).contains(&tx) && (-0.3..0.3).contains(&ty) {
            1.0
        } else {
            3.0
        }
    }

    #[test]
    fn a_cut_keeps_the_object_and_not_what_is_behind_it() {
        // Its box takes in the wall to its right.
        let rect = Rect::new(0.25, 0.15, 0.75, 0.85);
        let outline = cut(&job(depth(object_before_a_wall), rect)).expect("a cut");
        for mesh in &outline.meshes {
            assert!(covered(mesh).count() > 100);
            // On the object only: a metre off, and left of its right edge
            // (0.1 across, give or take each eye's offset).
            for v in covered(mesh) {
                assert!((-v[2] - 1.0).abs() < 0.05, "off the object: {v:?}");
                assert!(across(v) < 0.15, "the wall is in the outline: {v:?}");
            }
        }
        assert!(
            (outline.ranged.0 - 1.0).abs() < 0.05,
            "{:?}",
            outline.ranged
        );
        assert!((outline.size[0] - 0.4).abs() < 0.06, "{:?}", outline.size);
        assert!((outline.size[1] - 0.6).abs() < 0.06, "{:?}", outline.size);
        assert!(
            outline.span.0 > 0.95 && outline.span.1 < 1.05,
            "{:?}",
            outline.span
        );
        // The same object keeps its grid's anchor on the next cut.
        let again = cut(&Job {
            grid: Some(outline.grid),
            ..job(
                depth(object_before_a_wall),
                Rect::new(0.26, 0.15, 0.75, 0.86),
            )
        })
        .unwrap();
        assert_eq!(again.grid.anchor, outline.grid.anchor);
    }

    #[test]
    fn a_cut_keeps_the_largest_piece_near_the_objects_depth() {
        // In a corner of the box, something else at about the object's
        // depth, the wall between them.
        let environment = depth(|tx, ty| {
            if (0.2..0.3).contains(&tx) && (0.15..0.25).contains(&ty) {
                1.05
            } else {
                object_before_a_wall(tx, ty)
            }
        });
        let rect = Rect::new(0.15, 0.15, 0.85, 0.85);
        let outline = cut(&job(environment, rect)).expect("a cut");
        for mesh in &outline.meshes {
            assert!(covered(mesh).count() > 100);
            assert!(
                covered(mesh).all(|v| across(v) < 0.15),
                "the other piece is in the outline"
            );
        }
    }

    #[test]
    fn a_step_in_depth_is_not_bridged() {
        // Two surfaces in the box at a metre and 1.3 m, side by side: one
        // is kept, and no triangle spans both.
        let environment = depth(|tx, ty| {
            if (-0.3..0.3).contains(&tx) && (-0.3..0.3).contains(&ty) {
                if tx < 0.0 { 1.0 } else { 1.3 }
            } else {
                4.0
            }
        });
        let outline = cut(&job(environment, Rect::new(0.15, 0.15, 0.85, 0.85))).expect("a cut");
        for mesh in &outline.meshes {
            let depths: Vec<f32> = covered(mesh).map(|v| -v[2]).collect();
            let near = depths.iter().copied().fold(f32::INFINITY, f32::min);
            let far = depths.iter().copied().fold(0.0, f32::max);
            assert!(far <= GAP * near, "both surfaces: {near} to {far}");
        }
    }

    #[test]
    fn nothing_sensed_is_no_cut() {
        let environment = depth(|_, _| 0.05);
        assert!(cut(&job(environment, Rect::new(0.2, 0.2, 0.8, 0.8))).is_none());
    }
}
