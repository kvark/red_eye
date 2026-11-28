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
use mar_core::perception::environment;
use mar_core::perception::slices;
use mar_core::perception::track::{FocusLock, Track, TrackId};
use mar_core::perception::worker::Background;
use mar_core::projection::{self, Pose};
use mar_core::render::{BoxInstance, BoxPass, GradePass, WireframePass, WireframeStyle};
use mar_core::voice::Command;
use mar_shell::{CAPTURE_SIZE, Config, EyeView, Senses, Vision};

use crate::hud::targeting::Phase;
use crate::hud::{Hud, Telemetry};
use crate::outline::{self, GridLock, Job, Outline, PLACEMENT_RANGE};

const DATA_DIR: &str = "/data/local/tmp/red_eye";

/// Where overlays are placed until the headset's depth ranges the outlined
/// object: the plane the camera image is put on, in metres along the
/// camera's axis. Things nearer or farther are off by the parallax between
/// camera and eye, a degree or two for the right eye at arm's length.
const PLACEMENT_DISTANCE: f32 = 1.5;

/// Share of a new measurement in each smoothed distance: the depth is
/// noisy at object edges, and a plane that jumps shakes every overlay.
const RANGE_SMOOTHING: f32 = 0.3;

/// With this file in the data directory, touching it logs the scene the
/// outline was cut from: the depth, the camera image, the box and the
/// mask, for `mar-core/examples/silhouette.rs` to replay on the host.
const DUMP_SCENE_FILE: &str = "dump_scene";

/// How far each fresh whole-image fit to metres moves the one in use.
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
    /// The track being outlined, and its grid.
    wire_track: Option<TrackId>,
    grid: Option<GridLock>,
    /// The outlined object's range over its silhouette, which the HUD
    /// shows for it rather than its box's.
    outlined_range: Option<(TrackId, f32)>,
    /// When the scene was last dumped: the dump flag's modification time.
    dumped_scene: Option<std::time::SystemTime>,
    /// Cutting the outline, off the display thread: whether a cut is due
    /// (new depth, or a new object), whether it should refit the depth to
    /// metres, and the last result applied.
    outline_worker: Background<Option<Arc<Outline>>, Arc<Job>>,
    outline_due: bool,
    refit_due: bool,
    outline_generation: u64,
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

    /// Hand the outlined object's cut to the worker, when one is due and
    /// the worker is free, with the depth frame it is cut from.
    fn request_outline(&mut self, senses: &Senses) {
        if !self.outline_due || !self.outline_worker.ready() {
            return;
        }
        let (Some(relative), Some(camera)) = (senses.depth, senses.camera) else {
            return;
        };
        let Some(outlined) = self.outlined(senses) else {
            self.wireframe_style = None;
            self.outline_due = false;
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
        // A touch of the dump flag logs this cut's scene.
        let flag = Path::new(DATA_DIR).join(DUMP_SCENE_FILE);
        let stamp = std::fs::metadata(&flag).and_then(|m| m.modified()).ok();
        let dump = stamp.is_some() && stamp != self.dumped_scene;
        let job = Arc::new(Job {
            track: outlined.id,
            label: outlined.label.name().to_owned(),
            rect,
            relative: relative.clone(),
            image: senses.depth_image.cloned(),
            environment: senses.environment.cloned(),
            camera: *camera,
            head: senses.depth_head.unwrap_or(senses.head),
            fit: self.fit,
            refit: self.refit_due,
            distance: self.placement_distance,
            grid: self.grid,
            dump,
        });
        if self.outline_worker.submit(&job) {
            self.outline_due = false;
            self.refit_due = false;
            if dump {
                self.dumped_scene = stamp;
            }
        }
    }

    /// Apply a finished cut: range the object and move the placement plane
    /// to it, smooth in a fresh fit to metres, keep its grid, and upload
    /// its mask and fields. A cut of an object no longer outlined is
    /// dropped. The previous frame's GPU work is done, so the wireframe's
    /// staging buffers are free.
    fn apply_outline(&mut self, context: &gpu::Context, encoder: &mut gpu::CommandEncoder) {
        let generation = self.outline_worker.generation();
        if generation == self.outline_generation {
            return;
        }
        self.outline_generation = generation;
        let Some(Some(outline)) = self.outline_worker.latest() else {
            self.wireframe_style = None;
            return;
        };
        if Some(outline.track) != self.wire_track {
            return;
        }
        if let Some((s, point)) = outline.ranged {
            let target = s.clamp(*PLACEMENT_RANGE.start(), *PLACEMENT_RANGE.end());
            self.placement_distance += RANGE_SMOOTHING * (target - self.placement_distance);
            let offset = [0, 1, 2].map(|i| point[i] - outline.head.position[i]);
            let range = offset.iter().map(|v| v * v).sum::<f32>().sqrt();
            let smoothed = match self.outlined_range {
                Some((id, old)) if id == outline.track => old + RANGE_SMOOTHING * (range - old),
                _ => range,
            };
            self.outlined_range = Some((outline.track, smoothed));
        }
        if let Some(refit) = outline.refit {
            self.fit = Some(match self.fit {
                Some(old) => old.blend(&refit, FIT_SMOOTHING),
                None => refit,
            });
        }
        self.grid = Some(outline.grid);
        self.sliced_depth = outline.sliced_depth;
        self.wireframe.upload_fields(
            context,
            encoder,
            &outline.mask,
            &outline.fields.height,
            Some(&outline.fields.side),
        );
        self.wire_head = Some(outline.head);
        self.wireframe_style = Some(WireframeStyle {
            spacing: outline.grid.spacing,
            cross_spacing: outline.grid.spacing,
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
            grid: None,
            outlined_range: None,
            dumped_scene: None,
            outline_worker: Background::spawn("outline", || {
                Ok(|job: &Arc<Job>| outline::cut(job).map(Arc::new))
            }),
            outline_due: false,
            refit_due: false,
            outline_generation: 0,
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
        // The outline is cut from the depth, so it is cut again with the
        // depth (twice a second) or for a new object, on its own thread.
        let outlined = self.outlined(senses).map(|t| t.id);
        if senses.depth_changed || outlined != self.wire_track {
            self.outline_due = true;
            self.refit_due |= senses.depth_changed;
            if outlined.is_none() {
                self.wireframe_style = None;
            }
            self.wire_track = outlined;
        }
        self.request_outline(senses);
        self.apply_outline(context, encoder);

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
