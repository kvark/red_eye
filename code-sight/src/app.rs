//! CodeSight in the MAR shell: the green world, and the code raining over
//! it, read from the camera.

use std::sync::Arc;

use blade_graphics as gpu;
use mar_core::render::GradePass;
use mar_shell::{CAPTURE_SIZE, Config, EyeView, Senses, Vision};

use crate::look;
use crate::rain::{RainPass, Style};
use crate::surface::{self, SurfacePass};

pub struct CodeSight {
    /// Holds the camera's latest image, which the code is read from.
    camera: GradePass,
    /// The code on one plane, until the headset's depth arrives; then on
    /// the room's surfaces.
    rain: RainPass,
    surface: SurfacePass,
    style: Style,
    time: f32,
    /// Whether a camera image has arrived yet: before one, there is no
    /// scene to read.
    seen: bool,
}

impl Vision for CodeSight {
    fn config() -> Config {
        Config {
            name: "CodeSight",
            log_tag: "code_sight",
            package: "rust.code_sight_xr",
            data_dir: "/data/local/tmp/code_sight",
        }
    }

    fn new(context: &Arc<gpu::Context>, format: gpu::TextureFormat) -> Self {
        Self {
            camera: GradePass::new(context, format, CAPTURE_SIZE),
            rain: RainPass::new(context, format),
            surface: SurfacePass::new(context, format),
            style: Style::default(),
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
        if let Some(frame) = senses.frame {
            self.camera.upload(context, encoder, frame);
            self.seen = true;
        }
        // The room's surfaces, from the left eye's depth: it and the
        // right's see nearly the same.
        if senses.environment_changed
            && let Some((depth, _)) = senses.environment
        {
            let (points, size) = surface::grid(depth, 0, surface::STEP);
            self.surface.upload(context, &points, size);
        }
    }

    fn draw(&mut self, pass: &mut gpu::RenderCommandEncoder, eye: &EyeView) {
        if !self.seen {
            return;
        }
        if self.surface.ready()
            && let Some(ref camera) = eye.camera
        {
            self.surface.draw(
                pass,
                self.camera.luma(),
                &eye.eye,
                eye.fov,
                camera.image_from_world(&eye.head),
                CAPTURE_SIZE,
                &self.style,
                self.time,
                eye.linear_target,
            );
            return;
        }
        self.rain.draw(
            pass,
            self.camera.luma(),
            eye.placement,
            CAPTURE_SIZE,
            &self.style,
            self.time,
            eye.linear_target,
        );
    }

    fn destroy(self, context: &gpu::Context) {
        self.camera.destroy(context);
        self.rain.destroy(context);
        self.surface.destroy(context);
    }
}

#[ndk_glue::main]
pub fn main() {
    mar_shell::run::<CodeSight>();
}
