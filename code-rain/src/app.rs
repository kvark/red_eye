//! CodeRain in the MAR shell: the green world, and the code raining over
//! it, read from the camera.

use std::sync::Arc;
use std::time::Duration;

use blade_graphics as gpu;
use mar_core::perception::environment;
use mar_core::projection::Pose;
use mar_core::render::{Curtain, EffectPass, GradePass};
use mar_shell::{CAPTURE_SIZE, Config, EyeView, Senses, Vision};

use crate::boot::{self, Start};
use crate::look;
use crate::objects::{self, Mark};
use crate::rain::{RainPass, Style};
use crate::surface::SurfacePass;

pub struct CodeRain {
    /// Holds the camera's latest image, which the code is read from, and
    /// the head's pose when it was taken.
    camera: GradePass,
    camera_head: Option<Pose>,
    /// The code on one plane, until the headset's depth arrives; then on
    /// the room's surfaces.
    rain: RainPass,
    surface: SurfacePass,
    style: Style,
    /// The tracked objects shown as code, and the head's pose when the
    /// frame they were found in was taken.
    marks: Vec<Mark>,
    detected: Option<Pose>,
    /// The start: black, the code raining in, then the room under it. When
    /// it began, and how the view looks this frame.
    started: Option<f32>,
    start: Start,
    curtain: EffectPass,
    time: f32,
    /// Whether a camera image has arrived yet: before one, there is no
    /// scene to read.
    seen: bool,
}

impl Vision for CodeRain {
    fn config() -> Config {
        Config {
            name: "CodeRain",
            log_tag: "code_rain",
            package: "rust.code_rain_xr",
            data_dir: "/data/local/tmp/code_rain",
        }
    }

    fn new(context: &Arc<gpu::Context>, format: gpu::TextureFormat) -> Self {
        Self {
            camera: GradePass::new(context, format, CAPTURE_SIZE),
            camera_head: None,
            rain: RainPass::new(context, format),
            surface: SurfacePass::new(context, format),
            style: Style::default(),
            marks: Vec::new(),
            detected: None,
            started: None,
            start: boot::start(0.0),
            curtain: EffectPass::new(context, format),
            time: 0.0,
            seen: false,
        }
    }

    fn passthrough_style(&self) -> gpu::xr::PassthroughStyle {
        gpu::xr::PassthroughStyle {
            opacity: 1.0,
            edge_color: [0.0; 4],
            color_map: gpu::xr::PassthroughColorMap::MonoToRgba(Box::new(look::green_lut())),
        }
    }

    fn update(
        &mut self,
        context: &gpu::Context,
        encoder: &mut gpu::CommandEncoder,
        senses: &Senses,
    ) {
        self.time = senses.time;
        let started = *self.started.get_or_insert(senses.time);
        self.start = boot::start(senses.time - started);
        if let Some(frame) = senses.frame {
            self.camera.upload(context, encoder, frame);
            self.camera_head = senses.frame_head;
            self.seen = true;
        }
        // The room's surfaces: the GPU meshes each eye's own depth.
        if senses.environment_changed
            && let Some((depth, _)) = senses.environment
        {
            self.surface.upload(context, depth);
        }
        // People and things as code, each at its depth, ranged through the
        // headset's depth over its box, along rays from where it was found.
        if (senses.tracks_changed || senses.environment_changed)
            && let (Some((depth, head)), Some(camera)) = (senses.environment, senses.camera)
        {
            let found = senses.tracks_head.as_ref().unwrap_or(head);
            self.marks = objects::marks(senses.tracks, |t| {
                environment::object_depth(depth, camera, found, t.rect).map(|(s, _)| s)
            });
            self.detected = senses.tracks_head;
        }
    }

    fn draw(&mut self, pass: &mut gpu::RenderCommandEncoder, eye: &EyeView) {
        // The room hidden under black while it comes up, under the code.
        let dark = Curtain {
            dim: self.start.dark,
            ..Curtain::OPEN
        };
        self.curtain.draw(
            pass,
            &dark,
            eye.ahead(1.5),
            eye.extent,
            self.time,
            eye.linear_target,
        );
        if !self.seen {
            return;
        }
        let style = Style {
            opacity: self.style.opacity * self.start.code,
            ..self.style
        };
        if self.surface.ready()
            && let Some(ref camera) = eye.camera
        {
            self.surface.draw(
                pass,
                self.camera.luma(),
                eye.index,
                &eye.eye,
                eye.fov,
                &eye.head,
                camera,
                self.camera_head.as_ref().unwrap_or(&eye.head),
                &self.marks,
                self.detected.as_ref().unwrap_or(&eye.head),
                &style,
                self.time,
                eye.linear_target,
            );
            return;
        }
        self.rain.draw(
            pass,
            self.camera.luma(),
            eye.place(self.camera_head.as_ref()),
            CAPTURE_SIZE,
            &style,
            self.time,
            eye.linear_target,
        );
    }

    /// Ten times a second: the marked objects only need to keep up with
    /// people moving, and each detection takes the display's GPU time.
    fn detect_interval(&self) -> Duration {
        Duration::from_millis(100)
    }

    fn status(&self) -> String {
        format!("{} marked", self.marks.len())
    }

    fn destroy(self, context: &gpu::Context) {
        self.camera.destroy(context);
        self.rain.destroy(context);
        self.surface.destroy(context);
        self.curtain.destroy(context);
    }
}

#[ndk_glue::main]
pub fn main() {
    mar_shell::run::<CodeRain>();
}
