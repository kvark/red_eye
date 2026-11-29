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
use mar_core::render::{BoxPass, EffectPass, GradePass, MeshPass, MeshStyle};
use mar_core::voice::Command;
use mar_shell::{CAPTURE_SIZE, Config, EyeView, Senses, Vision};

use crate::effects::{Effect, Effects, Jolt, Look};
use crate::hud::targeting::Phase;
use crate::hud::{self, Hud, Telemetry};
use crate::inset;
use crate::outline::{self, GridLock, Job, Outline, PLACEMENT_RANGE};
use crate::target::{self, Memory};

const DATA_DIR: &str = "/data/local/tmp/red_eye";

/// Where overlays are placed until the headset's depth ranges the outlined
/// object: the plane the camera image is put on, in metres along the
/// camera's axis. Things nearer or farther are off by the parallax between
/// camera and eye, a degree or two for the right eye at arm's length.
const PLACEMENT_DISTANCE: f32 = 1.5;

/// Where the HUD's panels sit, in metres: fixed, so the eyes need not
/// refocus on them as the objects come and go, at about the distance the
/// headset's lenses focus at.
const PANEL_DISTANCE: f32 = 1.5;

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

/// Milliseconds between frames offered to the detector; see
/// `Vision::detect_interval`.
const DETECT_EVERY_MS: u64 = 200;

/// Frames a track must be seen in before it is outlined.
const CONFIRM_HITS: u32 = 2;

/// Outline thickness in eye-buffer pixels.
const BOX_THICKNESS: f32 = 3.0;

/// How strongly a lost target's mesh still shows, where it was last seen.
const LOST_OPACITY: f32 = 0.35;

/// Seconds a fix on the target from its silhouette is preferred over one
/// from its box: the box's middle mixes in what is behind, and the two
/// disagree by a few degrees.
const PRECISE_FIX: f32 = 1.5;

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

/// An effect to play, by name, whenever the file is written:
///
/// ```text
/// adb shell "echo wobble > /data/local/tmp/red_eye/effect"   # or boot, shutdown
/// ```
const EFFECT_FILE: &str = "effect";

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
    /// The camera's latest image, for the torn picture, and the head's
    /// pose when it was taken.
    grade_pass: GradePass,
    camera_head: Option<Pose>,
    box_pass: BoxPass,
    /// The outlined object's surface and grid, in the world.
    mesh: MeshPass,
    /// Booting, damage and shutting down, and how the view looks for them
    /// this frame.
    effects: Effects,
    look: Look,
    effect_pass: EffectPass,
    /// When the effect file was last acted on, and whether the first boot
    /// has started.
    effect_stamp: Option<std::time::SystemTime>,
    booted: bool,
    /// Damage when the head is jolted.
    jolt: Jolt,
    /// The acquisition inset: the camera frame frozen when a target was
    /// matched, the part of it shown and when it froze; the match it is
    /// for, and whether a frame is still to be frozen for it.
    frozen: GradePass,
    inset: Option<([f32; 4], f32)>,
    inset_for: Option<f32>,
    freeze: bool,
    hud_canvas: Canvas,
    hud: Hud,
    /// Camera depth of the plane overlays are placed on, following the
    /// outlined object.
    placement_distance: f32,
    /// Each ranged track's depth along the camera's axis, smoothed: its box
    /// and labels are drawn on a plane that deep.
    depths: HashMap<TrackId, f32>,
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
    /// The track being outlined, and its grid.
    wire_track: Option<TrackId>,
    grid: Option<GridLock>,
    /// The outlined object's range and depth over its silhouette, which
    /// the HUD shows and places it at rather than its box's.
    outlined_range: Option<(TrackId, f32, f32)>,
    /// When the scene was last dumped: the dump flag's modification time.
    dumped_scene: Option<std::time::SystemTime>,
    /// Cutting the outline, off the display thread: whether a cut is due
    /// (new depth, or a new object), whether it should refit the depth to
    /// metres, and the last result applied.
    outline_worker: Background<Option<Arc<Outline>>, Arc<Job>>,
    outline_due: bool,
    refit_due: bool,
    outline_generation: u64,
    /// The named target in the world, once matched, and the target it is
    /// of: naming another forgets it. When it was last fixed from its
    /// silhouette.
    memory: Option<Memory>,
    memory_of: Option<Label>,
    precise_fix: f32,
}

impl RedEye {
    /// The object the HUD is about: with a target named, the match, if
    /// any; else the one the wearer attends to.
    fn outlined<'a>(&self, senses: &Senses<'a>) -> Option<&'a Track> {
        let tracks = senses.tracks;
        if self.hud.targeting.target().is_some() {
            let Phase::Match { track, .. } = self.hud.targeting.phase() else {
                return None;
            };
            return tracks.iter().find(|t| t.id == track);
        }
        let current = self.focus.current()?;
        tracks.iter().find(|t| t.id == current)
    }

    /// Seconds since the last boot began, while its log is up.
    fn effects_boot_age(&self, now: f32) -> Option<f32> {
        let age = now - self.effects.last_boot()?;
        (age < hud::BOOT_LOG_TIME).then_some(age)
    }

    /// The matched target's track, if any.
    fn matched(&self) -> Option<TrackId> {
        match self.hud.targeting.phase() {
            Phase::Match { track, .. } => Some(track),
            _ => None,
        }
    }

    /// Remember the target seen at `point` in the world now, with its
    /// size when measured.
    fn remember(&mut self, track: TrackId, point: [f32; 3], size: Option<[f32; 2]>) {
        let size = size.or(self.memory.and_then(|m| m.size));
        self.memory = Some(Memory {
            track,
            point,
            seen: self.time,
            size,
        });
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
        // The boxes are in the image the tracks were found in: rays through
        // them start from where the head was then.
        let found = senses.tracks_head.as_ref().unwrap_or(head);
        let mut ranges = HashMap::new();
        let mut depths = HashMap::new();
        let outlined = self.outlined(senses).map(|t| t.id);
        let smooth = |old: Option<&f32>, new: f32| match old {
            Some(&old) => old + RANGE_SMOOTHING * (new - old),
            None => new,
        };
        for t in senses
            .tracks
            .iter()
            .filter(|t| t.is_confirmed(CONFIRM_HITS))
        {
            let Some((s, point)) = environment::object_depth(depth, camera, found, t.rect) else {
                continue;
            };
            let offset = [0, 1, 2].map(|i| point[i] - head.position[i]);
            let range = offset.iter().map(|v| v * v).sum::<f32>().sqrt();
            ranges.insert(t.id, smooth(self.hud.ranges.get(&t.id), range));
            let s = s.clamp(*PLACEMENT_RANGE.start(), *PLACEMENT_RANGE.end());
            depths.insert(t.id, smooth(self.depths.get(&t.id), s));
            if Some(t.id) == self.matched() && self.time - self.precise_fix > PRECISE_FIX {
                self.remember(t.id, point, None);
            }
        }
        // The outlined object's own range and depth, over its silhouette.
        if let Some((id, range, s)) = self.outlined_range
            && Some(id) == outlined
        {
            ranges.insert(id, range);
            depths.insert(id, s);
        }
        self.hud.ranges = ranges;
        self.depths = depths;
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
            // A lost target's mesh stays where it was last seen.
            if self.memory.is_none() {
                self.mesh.clear();
            }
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
    /// to it, smooth in a fresh fit to metres, keep its grid, and hand its
    /// mesh to the mesh pass, which fades it in over the last. A cut of an
    /// object no longer outlined is dropped. The previous frame's GPU work
    /// is done, so the mesh pass's buffers are free.
    fn apply_outline(&mut self, context: &gpu::Context) {
        let generation = self.outline_worker.generation();
        if generation == self.outline_generation {
            return;
        }
        self.outline_generation = generation;
        let Some(Some(outline)) = self.outline_worker.latest() else {
            self.mesh.clear();
            return;
        };
        if Some(outline.track) != self.wire_track {
            return;
        }
        if let Some((s, point)) = outline.ranged {
            // The silhouette's middle is a better fix on a target than its
            // box's.
            if Some(outline.track) == self.matched() {
                self.remember(outline.track, point, Some(outline.size));
                self.precise_fix = self.time;
            }
            let target = s.clamp(*PLACEMENT_RANGE.start(), *PLACEMENT_RANGE.end());
            self.placement_distance += RANGE_SMOOTHING * (target - self.placement_distance);
            let offset = [0, 1, 2].map(|i| point[i] - outline.head.position[i]);
            let range = offset.iter().map(|v| v * v).sum::<f32>().sqrt();
            self.outlined_range = Some(match self.outlined_range {
                Some((id, old_range, old_depth)) if id == outline.track => (
                    id,
                    old_range + RANGE_SMOOTHING * (range - old_range),
                    old_depth + RANGE_SMOOTHING * (target - old_depth),
                ),
                _ => (outline.track, range, target),
            });
        }
        if let Some(refit) = outline.refit {
            self.fit = Some(match self.fit {
                Some(old) => old.blend(&refit, FIT_SMOOTHING),
                None => refit,
            });
        }
        self.grid = Some(outline.grid);
        self.sliced_depth = outline.sliced_depth;
        let style = MeshStyle {
            anchor: outline.grid.anchor.origin,
            right: outline.grid.anchor.right,
            spacing: outline.grid.spacing,
            ..MeshStyle::default()
        };
        self.mesh.upload(context, &outline.mesh, style, self.time);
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
            camera_head: None,
            box_pass: BoxPass::new(context, format),
            mesh: MeshPass::new(context, format),
            effects: Effects::default(),
            look: Look::CLEAR,
            effect_pass: EffectPass::new(context, format),
            effect_stamp: None,
            booted: false,
            jolt: Jolt::default(),
            frozen: GradePass::new(context, format, CAPTURE_SIZE),
            inset: None,
            inset_for: None,
            freeze: false,
            // The HUD canvas's layers each cover the camera image at its own
            // resolution, laid out at one pixel per point.
            hud_canvas: Canvas::new(context, hud::canvas_size(CAPTURE_SIZE), 1.0, format),
            hud: Hud::default(),
            placement_distance: PLACEMENT_DISTANCE,
            depths: HashMap::new(),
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
            memory: None,
            memory_of: None,
            precise_fix: f32::NEG_INFINITY,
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
        // A new target starts with nothing remembered.
        if self.hud.targeting.target() != self.memory_of {
            self.memory = None;
            self.memory_of = self.hud.targeting.target();
        }
        // The view comes up with the first frame.
        if !self.booted {
            self.booted = true;
            self.effects.start(Effect::Boot, time);
        }
        if self.jolt.update(&senses.head, time) {
            self.effects.start(Effect::Damage, time);
        }
        self.look = self.effects.look(time);
        // Without the compositor's passthrough, RedEye draws the camera; and
        // while an effect plays, as it may tear the picture.
        if (!senses.passthrough || self.effects.playing())
            && let Some(frame) = senses.frame
        {
            self.grade_pass.upload(context, encoder, frame);
            self.camera_head = senses.frame_head;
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
            if outlined.is_none() && self.memory.is_none() {
                self.mesh.clear();
            }
            self.wire_track = outlined;
        }
        self.request_outline(senses);
        self.apply_outline(context);

        if self.last_target_poll.elapsed() >= TARGET_POLL {
            self.last_target_poll = Instant::now();
            if let Some(target) = read_target(&self.target_path, &mut self.target_file) {
                self.hud.set_target(target, time);
            }
            let path = Path::new(DATA_DIR).join(EFFECT_FILE);
            let stamp = std::fs::metadata(&path).and_then(|m| m.modified()).ok();
            if stamp.is_some() && stamp != self.effect_stamp {
                // The file as it was at start names nothing new.
                if self.effect_stamp.is_some() || self.time > 1.0 {
                    let name = std::fs::read_to_string(&path).unwrap_or_default();
                    match Effect::from_name(&name) {
                        Some(effect) => self.effects.start(effect, time),
                        None => warn!("{}: no effect {:?}", path.display(), name.trim()),
                    }
                }
                self.effect_stamp = stamp;
            }
        }
        self.hud.voice.speaking = senses.speaking;
        if let Some(ref heard) = senses.heard {
            if heard.accepted {
                match heard.recognition.command {
                    Command::Track(label) => self.hud.set_target(Some(label), time),
                    Command::Cancel => self.hud.set_target(None, time),
                    Command::Effect(effect) => self.effects.start(effect.into(), time),
                }
            }
            self.hud.voice.heard = Some((heard.recognition.phrase.clone(), heard.accepted, time));
        }

        // A new lock freezes the next camera frame into the inset, framed on
        // the target; it shows for a while, resolving as it comes.
        if let Phase::Match { since, .. } = self.hud.targeting.phase()
            && self.inset_for != Some(since)
        {
            self.inset_for = Some(since);
            self.freeze = true;
        }
        if self.freeze
            && let Some(frame) = senses.frame
            && let Some(track) = self
                .matched()
                .and_then(|id| senses.tracks.iter().find(|t| t.id == id))
        {
            self.frozen.upload(context, encoder, frame);
            self.inset = Some((inset::crop(&track.rect), time));
            self.freeze = false;
        }
        if let Some((_, at)) = self.inset
            && time - at > inset::SHOWN
        {
            self.inset = None;
        }
        self.hud.inset = self.inset.map(|(_, at)| time - at);
        self.hud.heading = Some(crate::hud::view::heading(&senses.head));

        // The target, where it is from the head now; its mesh faint while
        // it is lost.
        self.hud.sighting = match (self.memory, senses.camera) {
            (Some(memory), Some(camera)) => {
                Some(target::sight(&memory, &senses.head, camera, time))
            }
            _ => None,
        };
        self.hud.target_size = self.memory.and_then(|m| m.size);
        let lost = self.memory.is_some() && self.matched().is_none();
        let opacity = if lost { LOST_OPACITY } else { 1.0 };
        self.mesh.set_opacity(opacity * self.look.hud);
        // The boot log, with what came up.
        let up = [
            senses.camera.is_some(),
            senses.environment.is_some(),
            senses.rates.detect_hz > 0.0,
        ];
        self.hud.boot = self.effects_boot_age(time).map(|age| (age, up));

        // Lay out the HUD once; each eye composites it, and draws the boxes
        // and brackets of the objects it marks.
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
        self.box_pass
            .set_boxes(context, &hud::outlines(&self.hud.annotations));
    }

    fn placement_distance(&self) -> f32 {
        self.placement_distance
    }

    /// Five times a second. D-FINE takes about 74 ms of GPU time a frame on
    /// a Quest 3S, so at ten it held three quarters of the GPU and the view
    /// ran at 26 Hz; at five it runs at about 51. Boxes are placed from
    /// where their frame was taken, so they stay on their objects between
    /// detections, and tracks coast through the gaps.
    fn detect_interval(&self) -> Duration {
        Duration::from_millis(DETECT_EVERY_MS)
    }

    fn draw(&mut self, pass: &mut gpu::RenderCommandEncoder, eye: &EyeView) {
        let look = self.look;
        // The camera's picture: always without passthrough, and over it
        // while torn.
        if !eye.passthrough || look.tear > 0.0 {
            let grade = self.exposed_grade();
            self.grade_pass.draw_torn(
                pass,
                &grade,
                eye.place(self.camera_head.as_ref()),
                self.time,
                eye.linear_target,
                look.tear,
            );
        }
        // The outlined object's mesh where it is in the world, from this
        // eye.
        self.mesh
            .draw(pass, &eye.eye, eye.fov, self.time, eye.linear_target);
        // Each marked object's box or brackets and labels on a plane at its
        // depth, from where its frame saw it: on it in both eyes, and still
        // in the world as the head turns until the next detection.
        let annotations = if look.hud > 0.0 {
            &self.hud.annotations[..]
        } else {
            &[]
        };
        for (i, a) in annotations.iter().enumerate() {
            let placement = match a.fixed {
                // A remembered spot, laid out from the head now.
                Some(depth) => {
                    let depth = depth.clamp(*PLACEMENT_RANGE.start(), *PLACEMENT_RANGE.end());
                    eye.place_at(None, depth)
                }
                None => {
                    let depth = (self.depths.get(&a.track))
                        .copied()
                        .unwrap_or(self.placement_distance);
                    eye.place_at(self.tracks_head.as_ref(), depth)
                }
            };
            let i = i as u32;
            self.box_pass
                .draw_range(pass, i..i + 1, placement, eye.extent, BOX_THICKNESS);
            self.hud_canvas.composite_region(
                pass,
                placement,
                eye.linear_target,
                look.hud,
                hud::LABELS,
                a.clip,
            );
        }
        // The panels as of now, holding still with the head rather than
        // jumping with each detection; the acquisition inset among them.
        let panels = eye.place_at(None, PANEL_DISTANCE).shifted(look.shake);
        if let Some((crop, at)) = self.inset
            && look.hud > 0.0
        {
            self.frozen.draw_inset(
                pass,
                &self.exposed_grade(),
                panels.within(inset::RECT),
                crop,
                inset::mosaic(self.time - at),
                self.time,
                eye.linear_target,
            );
        }
        self.hud_canvas.composite_region(
            pass,
            panels,
            eye.linear_target,
            look.hud,
            hud::PANELS,
            Canvas::WHOLE,
        );
        // The effect over everything, closing on the point the panels are
        // seen at.
        self.effect_pass.draw(
            pass,
            &look.curtain,
            eye.ahead(PANEL_DISTANCE),
            eye.extent,
            self.time,
            eye.linear_target,
        );
    }

    fn restyle_passthrough(&mut self) -> Option<gpu::xr::PassthroughStyle> {
        std::mem::take(&mut self.restyle).then(|| self.passthrough_style())
    }

    fn after_submit(&mut self, sync: &gpu::SyncPoint) {
        self.hud_canvas.after_submit(sync);
    }

    fn status(&self) -> String {
        format!(
            "exposure {:.2}, fit {:.3?}, sliced depth {:.2?} m, plane {:.2} m, ranges {:.1?} | {:?}, sighting {:.1?}, fastest turn {:.0} deg/s",
            self.exposure,
            self.fit.map(|f| (f.scale, f.offset)),
            self.sliced_depth,
            self.placement_distance,
            self.hud.ranges.values().collect::<Vec<_>>(),
            self.hud.targeting.phase(),
            self.hud
                .sighting
                .map(|s| (s.range, s.bearing, s.uv.is_some(), s.since_seen)),
            self.jolt.peak(),
        )
    }

    fn destroy(self, context: &gpu::Context) {
        self.grade_pass.destroy(context);
        self.box_pass.destroy(context);
        self.mesh.destroy(context);
        self.effect_pass.destroy(context);
        self.frozen.destroy(context);
        self.hud_canvas.destroy(context);
    }
}

#[ndk_glue::main]
pub fn main() {
    mar_shell::run::<RedEye>();
}
