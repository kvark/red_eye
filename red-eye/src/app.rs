//! RedEye in the MAR shell: the red grade, the T-800 HUD, targeting by
//! voice, and the object in focus outlined and sliced, ranged and placed at
//! its depth.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use blade_graphics as gpu;
use log::warn;
use mar_core::grade::Grade;
use mar_core::hud::canvas::Canvas;
use mar_core::perception::Label;
use mar_core::perception::dense::{self, DepthMap, Mask};
use mar_core::perception::environment;
use mar_core::perception::slices;
use mar_core::perception::track::{FocusLock, Track};
use mar_core::projection::{self, Pose};
use mar_core::render::{BoxInstance, BoxPass, GradePass, WireframePass, WireframeStyle};
use mar_core::voice::Command;
use mar_shell::{CAPTURE_SIZE, Config, EyeView, Senses, Vision};

use crate::hud::targeting::Phase;
use crate::hud::{Hud, Telemetry};

const DATA_DIR: &str = "/data/local/tmp/red_eye";

/// Where overlays are placed until the headset's depth ranges the outlined
/// object: the plane the camera image is put on, in metres along the
/// camera's axis. Things nearer or farther are off by the parallax between
/// camera and eye, a degree or two for the right eye at arm's length.
const PLACEMENT_DISTANCE: f32 = 1.5;

/// The placement plane's limits: the depth sensor's useful range.
const PLACEMENT_RANGE: std::ops::RangeInclusive<f32> = 0.3..=6.0;

/// Share of a new measurement in each smoothed distance: the depth is
/// noisy at object edges, and a plane that jumps shakes every overlay.
const RANGE_SMOOTHING: f32 = 0.3;

/// The grid of headset depth samples the slices' metric depth is fitted
/// to, over the whole camera image, and how far each new fit moves the one
/// in use.
const FIT_GRID: [u32; 2] = [16, 12];

/// Headset depth samples over the outlined object's silhouette, which
/// range it and set the placement plane.
const SILHOUETTE_SAMPLES: usize = 64;

/// With this file in the data directory, touching it logs the scene the
/// outline was cut from: the depth, the camera image, the box and the
/// mask, for `mar-core/examples/silhouette.rs` to replay on the host.
const DUMP_SCENE_FILE: &str = "dump_scene";
const FIT_SMOOTHING: f32 = 0.5;

/// How often the camera's brightness is checked for exposure, how much of
/// a change each check makes, and the change worth a new colour map.
const EXPOSURE_INTERVAL: Duration = Duration::from_millis(500);
const EXPOSURE_SMOOTHING: f32 = 0.3;
const EXPOSURE_STEP: f32 = 0.05;

/// Frames a track must be seen in before it is outlined.
const CONFIRM_HITS: u32 = 2;

/// Outline thickness in eye-buffer pixels.
const BOX_THICKNESS: f32 = 3.0;

/// The class to look for, by COCO name, beside voice commands:
///
/// ```text
/// adb shell "echo motorcycle > /data/local/tmp/red_eye/target"
/// adb shell rm /data/local/tmp/red_eye/target       # stand down
/// ```
///
/// With a target, the HUD brackets the match and the debug boxes go away.
const TARGET_FILE: &str = "target";
const TARGET_POLL: Duration = Duration::from_secs(1);

/// The target file's contents, when they differ from `last`: the file is
/// a fallback beside voice, so it only names a target when it changes, and
/// does not undo what was said since.
fn read_target(path: &Path, last: &mut Option<String>) -> Option<Option<Label>> {
    let name = std::fs::read_to_string(path).unwrap_or_default();
    if last.as_deref() == Some(name.as_str()) {
        return None;
    }
    let label = Label::from_name(&name);
    if label.is_none() && !name.trim().is_empty() {
        warn!("{}: {:?} is not a COCO class", path.display(), name.trim());
    }
    *last = Some(name);
    Some(label)
}

pub struct RedEye {
    grade: Grade,
    grade_pass: GradePass,
    box_pass: BoxPass,
    wireframe: WireframePass,
    /// The wireframe's style for the mask last uploaded; `None` until both
    /// depth and something to outline exist.
    wireframe_style: Option<WireframeStyle>,
    hud_canvas: Canvas,
    hud: Hud,
    /// Camera depth of the plane overlays are placed on, following the
    /// outlined object.
    placement_distance: f32,
    target_path: PathBuf,
    /// What the target file last said.
    target_file: Option<String>,
    last_target_poll: Instant,
    /// The HUD's clock, as of the last update.
    time: f32,
    /// Which object the wearer attends to, held steady.
    focus: FocusLock,
    /// Depth Anything's relative depth scaled to metres over the outlined
    /// object, as last fitted to the headset's depth.
    fit: Option<slices::InverseFit>,
    /// The input gain the passthrough colour map was last made with, the
    /// gain it is heading for, and when the camera was last checked.
    exposure: f32,
    exposure_target: f32,
    last_exposure: Instant,
    restyle: bool,
    /// The outlined object's metric depth range as last sliced, for the
    /// log.
    sliced_depth: Option<(f32, f32)>,
    /// The head's pose when the frames behind the boxes and the outline
    /// were taken: each is drawn from where it was seen, not where the
    /// head has carried the camera since.
    tracks_head: Option<Pose>,
    wire_head: Option<Pose>,
    /// The track the outline was last cut for. The mask is cut at the
    /// depth's own resolution: finer than the depth adds nothing, and the
    /// wireframe smooths its edge.
    wire_track: Option<mar_core::perception::track::TrackId>,
    /// The outlined object's range over its silhouette, which the HUD
    /// shows for it rather than its box's.
    outlined_range: Option<(mar_core::perception::track::TrackId, f32)>,
    /// When the scene was last dumped: the dump flag's modification time.
    dumped_scene: Option<std::time::SystemTime>,
}

impl RedEye {
    /// The object the HUD is about: the matched target when there is one,
    /// else the one the wearer attends to.
    fn outlined<'a>(&self, senses: &Senses<'a>) -> Option<&'a Track> {
        let tracks = senses.tracks;
        if let Phase::Match { track, .. } = self.hud.targeting.phase()
            && let Some(target) = tracks.iter().find(|t| t.id == track)
        {
            return Some(target);
        }
        let current = self.focus.current()?;
        tracks.iter().find(|t| t.id == current)
    }

    /// The grade as the room's light wants it.
    fn exposed_grade(&self) -> Grade {
        self.grade.exposed(self.exposure)
    }

    /// Brighten or darken the grade with the room: in a dim one the
    /// passthrough's input sits under the grade's black point, and the
    /// world goes black. The camera's image stands in for the passthrough's,
    /// which the app cannot see.
    fn update_exposure(&mut self, senses: &Senses) {
        let Some(frame) = senses.frame else {
            return;
        };
        if self.last_exposure.elapsed() < EXPOSURE_INTERVAL {
            return;
        }
        self.last_exposure = Instant::now();
        let wanted = self.grade.exposure_gain(frame.luma());
        self.exposure_target += EXPOSURE_SMOOTHING * (wanted - self.exposure_target);
        if (self.exposure_target / self.exposure - 1.0).abs() > EXPOSURE_STEP {
            self.exposure = self.exposure_target;
            self.restyle = true;
        }
    }

    /// Range every confirmed track through the headset's depth, and move
    /// the placement plane to the outlined object.
    fn update_ranges(&mut self, senses: &Senses) {
        let (Some((depth, head)), Some(camera)) = (senses.environment, senses.camera) else {
            return;
        };
        let mut ranges = HashMap::new();
        let outlined = self.outlined(senses).map(|t| t.id);
        for t in senses
            .tracks
            .iter()
            .filter(|t| t.is_confirmed(CONFIRM_HITS))
        {
            let Some((_, point)) = environment::object_depth(depth, camera, head, t.rect) else {
                continue;
            };
            let offset = [0, 1, 2].map(|i| point[i] - head.position[i]);
            let range = offset.iter().map(|v| v * v).sum::<f32>().sqrt();
            let smoothed = match self.hud.ranges.get(&t.id) {
                Some(&old) => old + RANGE_SMOOTHING * (range - old),
                None => range,
            };
            ranges.insert(t.id, smoothed);
        }
        // The outlined object's own range, over its silhouette.
        if let Some((id, range)) = self.outlined_range
            && Some(id) == outlined
        {
            ranges.insert(id, range);
        }
        self.hud.ranges = ranges;
    }

    /// Log the scene the outline is cut from, once each time the dump
    /// flag is touched: the depth (16-bit hex, scaled to its range), the
    /// camera image it was made from (8-bit hex), the box as detected and
    /// as carried into the depth's frame, and the mask (one digit a pixel).
    fn dump_scene(
        &mut self,
        senses: &Senses,
        relative: &DepthMap,
        rect: mar_core::perception::Rect,
        outlined: &Track,
        mask: &Mask,
    ) {
        let flag = Path::new(DATA_DIR).join(DUMP_SCENE_FILE);
        let Ok(stamp) = std::fs::metadata(&flag).and_then(|m| m.modified()) else {
            return;
        };
        if self.dumped_scene == Some(stamp) {
            return;
        }
        self.dumped_scene = Some(stamp);
        let (lo, hi) = relative
            .values
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &v| {
                (lo.min(v), hi.max(v))
            });
        let r = |r: mar_core::perception::Rect| {
            format!("{} {} {} {}", r.min[0], r.min[1], r.max[0], r.max[1])
        };
        log::info!(
            "scenedump begin depth {} {} {lo} {hi} mask {} {} rect {} box {} label {}",
            relative.width,
            relative.height,
            mask.width,
            mask.height,
            r(rect),
            r(outlined.rect),
            outlined.label.name().replace(' ', "_"),
        );
        let w = relative.width as usize;
        for (y, row) in relative.values.chunks(w).enumerate() {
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
        if let Some(image) = senses.depth_image {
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

    /// Trace one object: the matched target when there is one, else the
    /// one the wearer attends to. Its outline, and the edges of horizontal
    /// slices through it ([`slices`]): the films' traced objects. Its
    /// silhouette is cut from its box by depth; the slices are lines of
    /// equal height in the world, from Depth Anything's shape scaled to
    /// metres by the headset's depth.
    fn update_wireframe(
        &mut self,
        context: &gpu::Context,
        encoder: &mut gpu::CommandEncoder,
        senses: &Senses,
    ) {
        let (Some(relative), Some(camera)) = (senses.depth, senses.camera) else {
            return;
        };
        let Some(outlined) = self.outlined(senses) else {
            self.wireframe_style = None;
            return;
        };
        // The box is from the newest frame, the depth from an older one:
        // carry the box to where its object was in the depth's frame.
        let rect = match (senses.tracks_head, senses.depth_head) {
            (Some(from), Some(to)) => projection::reproject_rect(
                camera,
                &from,
                &to,
                outlined.rect,
                self.placement_distance,
            ),
            _ => outlined.rect,
        };
        let mask: Mask = dense::silhouettes(
            &[(1, rect)],
            relative,
            senses.depth_image,
            relative.width,
            relative.height,
        );
        let depth_head = senses.depth_head.unwrap_or(senses.head);
        self.dump_scene(senses, relative, rect, outlined, &mask);
        // Range the object over its silhouette: its box's middle takes in
        // the background beside a near object. The placement plane follows.
        if let Some((environment, _)) = senses.environment
            && let Some((s, point)) = environment::mask_depth(
                environment,
                camera,
                &depth_head,
                &mask,
                1,
                SILHOUETTE_SAMPLES,
            )
        {
            let target = s.clamp(*PLACEMENT_RANGE.start(), *PLACEMENT_RANGE.end());
            self.placement_distance += RANGE_SMOOTHING * (target - self.placement_distance);
            let offset = [0, 1, 2].map(|i| point[i] - depth_head.position[i]);
            let range = offset.iter().map(|v| v * v).sum::<f32>().sqrt();
            let smoothed = match self.outlined_range {
                Some((id, old)) if id == outlined.id => old + RANGE_SMOOTHING * (range - old),
                _ => range,
            };
            self.outlined_range = Some((outlined.id, smoothed));
        }
        // A new depth frame gets a new fit to metres, smoothed into the last.
        if senses.depth_changed
            && let Some((environment, depth_head)) = senses.environment
            && let Some(fit) = slices::calibrate(
                environment,
                camera,
                depth_head,
                relative,
                FIT_GRID[0],
                FIT_GRID[1],
            )
        {
            self.fit = Some(match self.fit {
                Some(old) => old.blend(&fit, FIT_SMOOTHING),
                None => fit,
            });
        }
        // Without the headset's depth, a flat object at the placement
        // plane: level lines still, if straight.
        let flat = self.placement_distance;
        // The fit's shape, at the distance the headset ranges the object
        // at (the placement plane follows it).
        let fit = self
            .fit
            .zip(dense::masked_median(&mask, relative))
            .map(|(fit, r)| {
                if senses.environment.is_some() {
                    fit.anchored(r, self.placement_distance)
                } else {
                    fit
                }
            });
        let depth = |r: f32| match fit {
            Some(fit) => fit.depth(r),
            None => Some(flat),
        };
        let fields = slices::fields(
            camera,
            &depth_head,
            relative,
            depth,
            rect,
            relative.width,
            relative.height,
        );
        self.sliced_depth = dense::masked_range(&mask, relative)
            .and_then(|(near, far)| Some((depth(far)?, depth(near)?)));
        let (Some((low, high)), Some((left, right))) = (
            dense::masked_range(&mask, &fields.height),
            dense::masked_range(&mask, &fields.side),
        ) else {
            self.wireframe_style = None;
            return;
        };
        self.wireframe
            .upload_fields(context, encoder, &mask, &fields.height, Some(&fields.side));
        self.wire_head = senses.depth_head;
        // One spacing both ways, so the slices make a square grid.
        let spacing = slices::spacing((high - low).max(right - left));
        self.wireframe_style = Some(WireframeStyle {
            spacing,
            cross_spacing: spacing,
            // The horizontal slices rise slowly through the object, as a
            // scan would; the vertical ones hold still.
            phase: -(senses.time * 0.15).fract(),
            highlight: 1,
            ..WireframeStyle::default()
        });
    }
}

impl Vision for RedEye {
    fn config() -> Config {
        Config {
            name: "RedEye",
            log_tag: "red_eye",
            package: "rust.red_eye_xr",
            data_dir: DATA_DIR,
        }
    }

    fn new(context: &Arc<gpu::Context>, format: gpu::TextureFormat) -> Self {
        Self {
            grade: Grade::passthrough(),
            grade_pass: GradePass::new(context, format, CAPTURE_SIZE),
            box_pass: BoxPass::new(context, format),
            wireframe: WireframePass::new(context, format),
            wireframe_style: None,
            // The HUD canvas covers the camera image at its own resolution,
            // laid out at one pixel per point.
            hud_canvas: Canvas::new(context, CAPTURE_SIZE, 1.0, format),
            hud: Hud::default(),
            placement_distance: PLACEMENT_DISTANCE,
            target_path: Path::new(DATA_DIR).join(TARGET_FILE),
            target_file: None,
            last_target_poll: Instant::now() - TARGET_POLL,
            time: 0.0,
            focus: FocusLock::default(),
            fit: None,
            exposure: 1.0,
            exposure_target: 1.0,
            last_exposure: Instant::now(),
            restyle: false,
            sliced_depth: None,
            tracks_head: None,
            wire_head: None,
            wire_track: None,
            outlined_range: None,
            dumped_scene: None,
        }
    }

    /// The world graded red by the compositor, through the grade's
    /// mono-to-RGBA map.
    fn passthrough_style(&self) -> gpu::xr::PassthroughStyle {
        gpu::xr::PassthroughStyle {
            opacity: 1.0,
            edge_color: [0.0; 4],
            color_map: gpu::xr::PassthroughColorMap::MonoToRgba(Box::new(
                self.exposed_grade().mono_to_rgba_lut(),
            )),
        }
    }

    fn update(
        &mut self,
        context: &gpu::Context,
        encoder: &mut gpu::CommandEncoder,
        senses: &Senses,
    ) {
        let time = senses.time;
        self.time = time;
        // Without the compositor's passthrough, RedEye draws the camera.
        if !senses.passthrough
            && let Some(frame) = senses.frame
        {
            self.grade_pass.upload(context, encoder, frame);
        }
        self.update_exposure(senses);
        if senses.tracks_changed {
            self.tracks_head = senses.tracks_head;
            // Without eye tracking, the wearer's focus is where the head
            // points.
            let focus = senses
                .camera
                .and_then(|camera| camera.focus(self.placement_distance))
                .unwrap_or([0.5, 0.5]);
            self.focus.update(senses.tracks, focus, CONFIRM_HITS);
            // Debug boxes only while scanning everything; a named target
            // gets the HUD's brackets instead.
            let boxes: Vec<_> = if self.hud.targeting.target().is_some() {
                Vec::new()
            } else {
                senses
                    .tracks
                    .iter()
                    .filter(|t| t.is_confirmed(CONFIRM_HITS))
                    .map(|t| {
                        BoxInstance::new(&t.rect, crate::hud::outline_color(t.label.category()))
                    })
                    .collect()
            };
            self.box_pass.set_boxes(context, &boxes);
        }
        if senses.tracks_changed || senses.environment_changed {
            self.update_ranges(senses);
        }
        // The outline is cut from the depth, so it changes with the depth
        // (twice a second) or with what is outlined; cutting it is too
        // costly to repeat with every detection.
        let outlined = self.outlined(senses).map(|t| t.id);
        if senses.depth_changed || outlined != self.wire_track {
            self.wire_track = outlined;
            self.update_wireframe(context, encoder, senses);
        }

        if self.last_target_poll.elapsed() >= TARGET_POLL {
            self.last_target_poll = Instant::now();
            if let Some(target) = read_target(&self.target_path, &mut self.target_file) {
                self.hud.set_target(target, time);
            }
        }
        self.hud.voice.speaking = senses.speaking;
        if let Some(ref heard) = senses.heard {
            if heard.accepted {
                match heard.recognition.command {
                    Command::Track(label) => self.hud.set_target(Some(label), time),
                    Command::Cancel => self.hud.set_target(None, time),
                }
            }
            self.hud.voice.heard = Some((heard.recognition.phrase.clone(), heard.accepted, time));
        }

        // Lay out the HUD once; each eye composites it.
        let rates = senses.rates;
        let telemetry = Telemetry {
            render_hz: rates.render_hz,
            detect_hz: rates.detect_hz,
            latency_ms: rates.detect_latency_ms,
        };
        let (hud, tracks) = (&mut self.hud, senses.tracks);
        self.hud_canvas.render(context, encoder, time as f64, |ui| {
            hud.draw(ui, time, tracks, &telemetry)
        });
    }

    fn placement_distance(&self) -> f32 {
        self.placement_distance
    }

    fn draw(&mut self, pass: &mut gpu::RenderCommandEncoder, eye: &EyeView) {
        if !eye.passthrough {
            let grade = self.exposed_grade();
            self.grade_pass
                .draw(pass, &grade, eye.placement, self.time, eye.linear_target);
        }
        // Boxes and the outline where their frames saw their objects.
        let boxes = eye.place(self.tracks_head.as_ref());
        self.box_pass.draw(pass, boxes, eye.extent, BOX_THICKNESS);
        if let Some(ref style) = self.wireframe_style {
            let outline = eye.place(self.wire_head.as_ref());
            self.wireframe.draw(pass, outline, style, eye.linear_target);
        }
        // The HUD as of now: its panels hold still with the head, rather
        // than jumping with each detection. Its labels and brackets trail
        // their objects by a detection's latency.
        self.hud_canvas
            .composite(pass, eye.placement, eye.linear_target, 1.0);
    }

    fn restyle_passthrough(&mut self) -> Option<gpu::xr::PassthroughStyle> {
        std::mem::take(&mut self.restyle).then(|| self.passthrough_style())
    }

    fn after_submit(&mut self, sync: &gpu::SyncPoint) {
        self.hud_canvas.after_submit(sync);
    }

    fn status(&self) -> String {
        format!(
            "exposure {:.2}, fit {:.3?}, sliced depth {:.2?} m, plane {:.2} m, ranges {:.1?} | {:?}",
            self.exposure,
            self.fit.map(|f| (f.scale, f.offset)),
            self.sliced_depth,
            self.placement_distance,
            self.hud.ranges.values().collect::<Vec<_>>(),
            self.hud.targeting.phase()
        )
    }

    fn destroy(self, context: &gpu::Context) {
        self.grade_pass.destroy(context);
        self.box_pass.destroy(context);
        self.wireframe.destroy(context);
        self.hud_canvas.destroy(context);
    }
}

#[ndk_glue::main]
pub fn main() {
    mar_shell::run::<RedEye>();
}
