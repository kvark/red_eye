//! Cutting the outlined object out of a depth frame, on a thread of its own.
//!
//! The cut (a watershed over the depth and the image, ranging over the
//! silhouette, the fit to metres, a mesh of the object's surface in the
//! world) takes about 16 ms on a Quest 3S: a dropped frame each time on the
//! display thread. Here it is a pure function of a [`Job`], which the app
//! hands to a background worker with the depth frame's data, and whose
//! [`Outline`] it applies when done.

use mar_core::perception::Rect;
use mar_core::perception::dense::{self, DepthMap, Mask};
use mar_core::perception::environment::{self, EnvironmentDepth};
use mar_core::perception::slices::{self, Anchor, InverseFit};
use mar_core::perception::track::TrackId;
use mar_core::projection::{self, CameraModel, Pose, Vec3, rotate};

/// Headset depth samples over the silhouette, which range the object.
const SILHOUETTE_SAMPLES: usize = 64;

/// Pixels around each that Depth Anything's depth is averaged over, within
/// the object, before slicing: its noise from frame to frame would
/// otherwise wiggle every line.
const SMOOTHING_RADIUS: u32 = 2;

/// How many slices span an object before its grid's spacing is set again:
/// fixed spacing holds the grid still, but an object that has grown or
/// shrunk far enough (walked up to, walked away from) needs a new one.
const SLICES_SPAN: std::ops::RangeInclusive<f32> = 6.0..=24.0;

/// How much farther than the object (a share of its depth, and metres more)
/// the headset must sense a pixel's surface for it to be behind the object:
/// enough to clear the object's own depth and the depth's coarse edges.
const BEHIND: f32 = 0.3;
const BEHIND_MARGIN: f32 = 0.15;

/// Mask pixels between the mesh's vertices: every other one is plenty at
/// the depth's resolution, and keeps the mesh to a few thousand triangles.
const MESH_STRIDE: u32 = 2;

/// The grid of headset depth samples a fit of the whole image to metres is
/// made over.
const FIT_GRID: [u32; 2] = [16, 12];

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
    pub label: String,
    /// The object's box, carried into the depth frame.
    pub rect: Rect,
    pub relative: DepthMap,
    pub image: Option<DepthMap>,
    /// The headset's depth, with the head's pose when it was acquired. The
    /// depth is placed by its own views; rays through `rect`, `relative`
    /// and `image` start from `head`, where their frame was taken.
    pub environment: Option<(EnvironmentDepth, Pose)>,
    pub camera: CameraModel,
    /// The head's pose when the depth's frame was taken.
    pub head: Pose,
    /// The whole-image fit to metres in use, and whether to fit afresh.
    pub fit: Option<InverseFit>,
    pub refit: bool,
    /// The placement plane's depth: where the object is, until ranged.
    pub distance: f32,
    /// The object's grid, if it already has one.
    pub grid: Option<GridLock>,
    /// Log the scene for `mar-core/examples/silhouette.rs`.
    pub dump: bool,
}

/// A cut object.
#[derive(Debug)]
pub struct Outline {
    pub track: TrackId,
    /// Its surface in the world, as `render::MeshPass` draws it: a triangle
    /// list of positions with coverage, 1 on the object.
    pub mesh: Vec<[f32; 4]>,
    /// Its width along the grid's level axis and its height, in metres,
    /// over the mesh.
    pub size: [f32; 2],
    /// Its camera depth and nearest point, ranged over the silhouette.
    pub ranged: Option<(f32, Vec3)>,
    /// A fresh whole-image fit, when one was asked for and succeeded.
    pub refit: Option<InverseFit>,
    /// The depth span the slices took it to cover, for the log.
    pub sliced_depth: Option<(f32, f32)>,
    pub grid: GridLock,
    /// The head's pose when the depth was taken.
    pub head: Pose,
}

/// Cut `job`'s object out: its silhouette, by a watershed over the depth
/// and the image; its range over that; and its surface as a mesh in the
/// world, with a grid fixed to it there. `None` without a silhouette.
pub fn cut(job: &Job) -> Option<Outline> {
    let (relative, camera, head, rect) = (&job.relative, &job.camera, &job.head, job.rect);
    // What the headset's depth puts well behind the object, as ranged over
    // its box, is background before the cut starts.
    let boxed = job.environment.as_ref().and_then(|(environment, _)| {
        environment::object_depth(environment, camera, head, rect).map(|(s, _)| (environment, s))
    });
    let behind = boxed.map(|(environment, s)| {
        let origin = head.apply(camera.position);
        move |_: u8, u: f32, v: f32| {
            let ray = rotate(head.orientation, camera.ray([u, v]));
            let at = [0, 1, 2].map(|k| origin[k] + s * ray[k]);
            environment
                .sample(0, at)
                .is_some_and(|(sensed, ahead)| sensed > ahead * (1.0 + BEHIND) + BEHIND_MARGIN)
        }
    });
    let mask = dense::silhouettes(
        &[(1, rect)],
        relative,
        job.image.as_ref(),
        behind.as_ref().map(|b| b as &dyn Fn(u8, f32, f32) -> bool),
        relative.width,
        relative.height,
    );
    if job.dump {
        dump(job, &mask);
    }
    // Range the object over its silhouette: its box's middle takes in the
    // background beside a near object.
    let ranged = job.environment.as_ref().and_then(|(environment, _)| {
        environment::mask_depth(environment, camera, head, &mask, 1, SILHOUETTE_SAMPLES)
    });
    let refit = if job.refit {
        job.environment.as_ref().and_then(|(environment, _)| {
            slices::calibrate(
                environment,
                camera,
                head,
                relative,
                FIT_GRID[0],
                FIT_GRID[1],
            )
        })
    } else {
        None
    };
    let distance = ranged.map_or(job.distance, |(s, _)| {
        s.clamp(*PLACEMENT_RANGE.start(), *PLACEMENT_RANGE.end())
    });

    // The object's depth in metres: the whole-image fit, reined in by its
    // size, at the distance it was ranged at.
    let smooth = dense::smooth_within(relative, &mask, SMOOTHING_RADIUS);
    let fit = dense::masked_range(&mask, &smooth)
        .zip(dense::masked_median(&mask, &smooth))
        .map(|((low, high), median)| {
            let span = (rect.max[0] - rect.min[0]) * camera.size[0] as f32 / camera.focal[0];
            slices::object_fit(job.fit, low, high, median, distance, span * distance)
        });
    let depth = |r: f32| match fit {
        Some(fit) => fit.depth(r),
        None => Some(distance),
    };

    // The grid is fixed to the object in the world when it is first
    // outlined: at the point the headset ranged on its silhouette (or at
    // the placement plane through its box's centre), across the view.
    let mut grid = match job.grid {
        Some(grid) if grid.track == job.track => grid,
        _ => {
            let origin = ranged.map(|(_, point)| point).unwrap_or_else(|| {
                let centre = [
                    0.5 * (rect.min[0] + rect.max[0]),
                    0.5 * (rect.min[1] + rect.max[1]),
                ];
                let from = head.apply(camera.position);
                let ray = projection::rotate(head.orientation, camera.ray(centre));
                [0, 1, 2].map(|i| from[i] + distance * ray[i])
            });
            GridLock {
                track: job.track,
                anchor: Anchor::facing(head, origin),
                spacing: 0.0,
            }
        }
    };
    // Around the object, the mesh sits at its middle depth, so its edge
    // does not stretch back to the background.
    let fill = fit
        .zip(dense::masked_median(&mask, &smooth))
        .and_then(|(fit, median)| fit.depth(median))
        .unwrap_or(distance);
    let mesh = slices::mesh(camera, head, &smooth, depth, fill, &mask, 1, MESH_STRIDE);
    // One spacing both ways, so the slices make a square grid; kept while
    // the object's size calls for about as many slices.
    let covered = mesh.iter().filter(|v| v[3] == 1.0);
    let offsets = covered.map(|v| {
        let d = [0, 1, 2].map(|k| v[k] - grid.anchor.origin[k]);
        (
            d[1],
            d[0] * grid.anchor.right[0] + d[2] * grid.anchor.right[2],
        )
    });
    let (low, high, left, right) = offsets.fold(
        (
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ),
        |(lo, hi, le, ri), (y, x)| (lo.min(y), hi.max(y), le.min(x), ri.max(x)),
    );
    if !low.is_finite() {
        return None;
    }
    let extent = (high - low).max(right - left);
    if grid.spacing <= 0.0 || !SLICES_SPAN.contains(&(extent / grid.spacing)) {
        grid.spacing = slices::spacing(extent);
    }
    let sliced_depth = dense::masked_range(&mask, relative)
        .and_then(|(near, far)| Some((depth(far)?, depth(near)?)));
    Some(Outline {
        track: job.track,
        mesh,
        size: [right - left, high - low],
        ranged,
        refit,
        sliced_depth,
        grid,
        head: *head,
    })
}

/// Log the scene the outline was cut from: the depth (16-bit hex, scaled to
/// its range), the camera image it was made from (8-bit hex), the box as
/// carried into the depth's frame, and the mask (one digit a pixel).
fn dump(job: &Job, mask: &Mask) {
    let relative = &job.relative;
    let (lo, hi) = relative
        .values
        .iter()
        .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &v| {
            (lo.min(v), hi.max(v))
        });
    let r = |r: Rect| format!("{} {} {} {}", r.min[0], r.min[1], r.max[0], r.max[1]);
    log::info!(
        "scenedump begin depth {} {} {lo} {hi} mask {} {} rect {} box {} label {}",
        relative.width,
        relative.height,
        mask.width,
        mask.height,
        r(job.rect),
        r(job.rect),
        job.label.replace(' ', "_"),
    );
    for (y, row) in relative.values.chunks(relative.width as usize).enumerate() {
        let hex: String = row
            .iter()
            .map(|&v| {
                format!(
                    "{:04x}",
                    (((v - lo) / (hi - lo).max(1e-9)) * 65535.0) as u16
                )
            })
            .collect();
        log::info!("scenedump depth {y} {hex}");
    }
    if let Some(ref image) = job.image {
        for (y, row) in image.values.chunks(image.width as usize).enumerate() {
            let hex: String = row
                .iter()
                .map(|&v| format!("{:02x}", (v.clamp(0.0, 1.0) * 255.0) as u8))
                .collect();
            log::info!("scenedump image {y} {hex}");
        }
    }
    for (y, row) in mask.ids.chunks(mask.width as usize).enumerate() {
        let digits: String = row.iter().map(|&id| char::from(b'0' + id.min(9))).collect();
        log::info!("scenedump mask {y} {digits}");
    }
    log::info!("scenedump end");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cut_finds_the_object_and_fixes_its_grid() {
        // A dome in front of a flat background, seen by a level camera at
        // eye height; no headset depth, so the placement plane stands in.
        let mut relative = DepthMap::new(64, 48);
        relative.fill(|u, v| {
            let d = ((u - 0.5).powi(2) + (v - 0.5).powi(2)).sqrt();
            if d < 0.2 { 3.0 + (0.2 - d) * 5.0 } else { 1.0 }
        });
        let job = Job {
            track: 7,
            label: "teddy bear".into(),
            rect: Rect::new(0.25, 0.25, 0.75, 0.75),
            relative,
            image: None,
            environment: None,
            camera: CameraModel {
                focal: [500.0, 500.0],
                principal: [320.0, 240.0],
                size: [640, 480],
                orientation: [1.0, 0.0, 0.0, 0.0],
                position: [0.0; 3],
            },
            head: Pose {
                orientation: [0.0, 0.0, 0.0, 1.0],
                position: [0.0, 1.6, 0.0],
            },
            fit: None,
            refit: false,
            distance: 1.0,
            grid: None,
            dump: false,
        };
        let outline = cut(&job).expect("an outline");
        assert_eq!(outline.track, 7);
        // The dome is a disc of radius 0.2 of the image, 0.2 m across at
        // 1 m: its mesh's covered vertices span about that.
        let xs: Vec<f32> = outline
            .mesh
            .iter()
            .filter(|v| v[3] == 1.0)
            .map(|v| v[0])
            .collect();
        let span = xs.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b))
            - xs.iter().fold(f32::INFINITY, |a, &b| a.min(b));
        assert!((span - 0.5).abs() < 0.15, "{span}");
        assert!((outline.size[0] - span).abs() < 0.1, "{:?}", outline.size);
        assert!(outline.grid.spacing > 0.0);
        // The same object keeps its grid's anchor on the next cut.
        let again = cut(&Job {
            grid: Some(outline.grid),
            ..job
        })
        .unwrap();
        assert_eq!(again.grid.anchor, outline.grid.anchor);
    }

    #[test]
    fn a_loose_box_keeps_what_the_headset_puts_behind_out() {
        use mar_core::perception::environment::DepthView;
        // The head at eye height looking down -z, the camera with it.
        let head = Pose {
            orientation: [0.0, 0.0, 0.0, 1.0],
            position: [0.0, 1.6, 0.0],
        };
        let camera = CameraModel {
            focal: [500.0, 500.0],
            principal: [320.0, 240.0],
            size: [640, 480],
            orientation: [1.0, 0.0, 0.0, 0.0],
            position: [0.0; 3],
        };
        // The headset's depth: an object a metre off over the left of the
        // view's middle, a wall at 3 m everywhere else, seen 90 degrees
        // across from the head.
        let (w, h) = (96usize, 96usize);
        let raw = (0..2 * w * h)
            .map(|i| {
                let (x, y) = (i % w, i / w % h);
                let tx = 2.0 * (x as f32 + 0.5) / w as f32 - 1.0;
                let ty = 1.0 - 2.0 * (y as f32 + 0.5) / h as f32;
                let near = (-0.3..0.1).contains(&tx) && (-0.3..0.3).contains(&ty);
                1.0 - 0.1 / if near { 1.0 } else { 3.0 }
            })
            .collect();
        let quarter = std::f32::consts::FRAC_PI_4;
        let view = DepthView {
            pose: head,
            fov: [-quarter, quarter, quarter, -quarter],
        };
        let environment = EnvironmentDepth {
            size: [w as u32, h as u32],
            raw,
            views: [view; 2],
            near: 0.1,
            far: f32::INFINITY,
        };
        // A box over the object and the wall to its right; relative depth
        // that cannot tell them apart.
        let mut relative = DepthMap::new(64, 48);
        relative.fill(|_, _| 1.0);
        // The headset's depth was acquired with the head where the frame
        // was taken, or turned well away since: it is placed by its own
        // views, so the cut is the same.
        let turned = Pose {
            orientation: [0.0, 0.2588, 0.0, 0.9659],
            ..head
        };
        for acquired in [head, turned] {
            let job = Job {
                track: 3,
                label: "teddy bear".into(),
                rect: Rect::new(0.25, 0.25, 0.75, 0.75),
                relative: relative.clone(),
                image: None,
                environment: Some((environment.clone(), acquired)),
                camera,
                head,
                fit: None,
                refit: false,
                distance: 1.0,
                grid: None,
                dump: false,
            };
            let outline = cut(&job).expect("an outline");
            // The wall is 0.1 m right of the head's line at a metre off and
            // beyond, which on the camera is right of 0.1 * 500 / 640 of
            // the image past its middle; the object's mesh stays left of it.
            let world = |v: &[f32; 4]| head.inverse_apply([v[0], v[1], v[2]]);
            let rightmost = outline
                .mesh
                .iter()
                .filter(|v| v[3] == 1.0)
                .map(|v| {
                    let p = world(v);
                    p[0] / -p[2]
                })
                .fold(f32::NEG_INFINITY, f32::max);
            assert!(rightmost.is_finite(), "no object");
            assert!(
                rightmost < 0.15,
                "the wall is in the outline, acquired at {acquired:?}: {rightmost}"
            );
        }
    }
}
