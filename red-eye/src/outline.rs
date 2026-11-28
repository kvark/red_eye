//! Cutting the outlined object out of a depth frame, on a thread of its own.
//!
//! The cut (a watershed over the depth and the image, ranging over the
//! silhouette, the fit to metres, the slices' fields) takes about 16 ms on a
//! Quest 3S: a dropped frame each time on the display thread. Here it is a
//! pure function of a [`Job`], which the app hands to a background worker
//! with the depth frame's data, and whose [`Outline`] it applies when done.

use mar_core::perception::Rect;
use mar_core::perception::dense::{self, DepthMap, Mask};
use mar_core::perception::environment::{self, EnvironmentDepth};
use mar_core::perception::slices::{self, Anchor, Fields, InverseFit};
use mar_core::perception::track::TrackId;
use mar_core::projection::{self, CameraModel, Pose, Vec3};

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
    /// The headset's depth, with the head pose it was taken at.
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
    pub mask: Mask,
    pub fields: Fields,
    /// Its camera depth and nearest point, ranged over the silhouette.
    pub ranged: Option<(f32, Vec3)>,
    /// A fresh whole-image fit, when one was asked for and succeeded.
    pub refit: Option<InverseFit>,
    /// The depth span the slices took it to cover, for the log.
    pub sliced_depth: Option<(f32, f32)>,
    pub grid: GridLock,
    /// The head's pose the outline is drawn from.
    pub head: Pose,
}

/// Cut `job`'s object out: its silhouette, by a watershed over the depth
/// and the image; its range over that; and the fields its slices are lines
/// of, on a grid fixed to it in the world. `None` without a silhouette.
pub fn cut(job: &Job) -> Option<Outline> {
    let (relative, camera, head, rect) = (&job.relative, &job.camera, &job.head, job.rect);
    let mask = dense::silhouettes(
        &[(1, rect)],
        relative,
        job.image.as_ref(),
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
        job.environment.as_ref().and_then(|(environment, at)| {
            slices::calibrate(environment, camera, at, relative, FIT_GRID[0], FIT_GRID[1])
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
    let fields = slices::fields(
        camera,
        head,
        &smooth,
        depth,
        &grid.anchor,
        rect,
        relative.width,
        relative.height,
    );
    let (low, high) = dense::masked_range(&mask, &fields.height)?;
    let (left, right) = dense::masked_range(&mask, &fields.side)?;
    // One spacing both ways, so the slices make a square grid; kept while
    // the object's size calls for about as many slices.
    let extent = (high - low).max(right - left);
    if grid.spacing <= 0.0 || !SLICES_SPAN.contains(&(extent / grid.spacing)) {
        grid.spacing = slices::spacing(extent);
    }
    let sliced_depth = dense::masked_range(&mask, relative)
        .and_then(|(near, far)| Some((depth(far)?, depth(near)?)));
    Some(Outline {
        track: job.track,
        mask,
        fields,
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
        let marked = outline.mask.ids.iter().filter(|&&id| id == 1).count();
        // The dome is a disc of radius 0.2: about 0.126 of the image.
        let share = marked as f32 / outline.mask.ids.len() as f32;
        assert!((share - 0.126).abs() < 0.03, "{share}");
        assert!(outline.grid.spacing > 0.0);
        // The same object keeps its grid's anchor on the next cut.
        let again = cut(&Job {
            grid: Some(outline.grid),
            ..job
        })
        .unwrap();
        assert_eq!(again.grid.anchor, outline.grid.anchor);
    }
}
