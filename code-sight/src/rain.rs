//! The falling code on one plane (`shaders/rain.wgsl`): over the camera
//! image's place in each eye, read from the camera image itself. CodeSight
//! draws it until the headset's depth puts the code on the room's surfaces
//! ([`crate::surface`]).

/// A pass's shader: its own entry points, with the code every pass shares
/// (`shaders/code.wgsl`) after them.
pub fn shader_source(entry: &str) -> String {
    format!(
        "{entry}
{}",
        include_str!("shaders/code.wgsl")
    )
}

use blade_graphics as gpu;
use mar_core::render::Placement;

/// How the code looks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Style {
    /// Glyph columns across the camera image; rows follow from the image's
    /// shape and [`Style::aspect`].
    pub columns: u32,
    /// A glyph cell's width over its height.
    pub aspect: f32,
    /// A drop's head and trail colours, display-referred.
    pub head: [f32; 3],
    pub trail: [f32; 3],
    /// How strongly the scene's edges stand as code of their own, between
    /// drops.
    pub standing: f32,
    pub opacity: f32,
}

impl Default for Style {
    fn default() -> Self {
        Self {
            columns: 110,
            aspect: 0.7,
            head: [0.85, 1.0, 0.85],
            trail: [0.15, 0.95, 0.35],
            standing: 0.45,
            opacity: 1.0,
        }
    }
}

impl Style {
    /// The angle a cell's height spans, in radians, when the camera image
    /// of `camera` is covered by [`Style::grid`]'s cells: what sizes them
    /// on surfaces at any distance.
    pub fn cell_angle(&self, camera: &mar_core::projection::CameraModel) -> f32 {
        let [_, rows] = self.grid(camera.size);
        camera.size[1] as f32 / rows as f32 / camera.focal[1]
    }

    /// Columns and rows over an image of `size` pixels.
    pub fn grid(&self, size: [u32; 2]) -> [u32; 2] {
        let cell = size[0] as f32 / self.columns as f32;
        let rows = (size[1] as f32 / (cell / self.aspect)).round().max(1.0);
        [self.columns, rows as u32]
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    placement: [[f32; 4]; 3],
    grid: [f32; 4],
    head: [f32; 4],
    trail: [f32; 4],
}

#[derive(blade_macros::ShaderData)]
struct Data {
    params: Params,
    luma_texture: gpu::TextureView,
    luma_sampler: gpu::Sampler,
}

pub struct RainPass {
    pipeline: gpu::RenderPipeline,
}

impl RainPass {
    pub fn new(context: &gpu::Context, color_format: gpu::TextureFormat) -> Self {
        let source = shader_source(include_str!("shaders/rain.wgsl"));
        let shader = context.create_shader(gpu::ShaderDesc {
            source: &source,
            naga_module: None,
        });
        let layout = <Data as gpu::ShaderData>::layout();
        let pipeline = context.create_render_pipeline(gpu::RenderPipelineDesc {
            name: "rain",
            data_layouts: &[&layout],
            vertex: shader.at("vs_main"),
            vertex_fetches: &[],
            primitive: gpu::PrimitiveState::default(),
            depth_stencil: None,
            fragment: Some(shader.at("fs_main")),
            color_targets: &[gpu::ColorTargetState {
                format: color_format,
                blend: Some(gpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                write_mask: gpu::ColorWrites::ALL,
            }],
            multisample_state: gpu::MultisampleState::default(),
        });
        Self { pipeline }
    }

    /// Draw the code over an image of `image_size` pixels placed by
    /// `placement`, reading the scene from `luma` (the camera image, as
    /// `GradePass::luma` holds it), at `time` seconds.
    pub fn draw(
        &self,
        pass: &mut gpu::RenderCommandEncoder,
        luma: (gpu::TextureView, gpu::Sampler),
        placement: Placement,
        image_size: [u32; 2],
        style: &Style,
        time: f32,
        linear_target: bool,
    ) {
        let [columns, rows] = style.grid(image_size);
        let mut pc = pass.with(&self.pipeline);
        pc.bind(
            0,
            &Data {
                params: Params {
                    placement: placement.rows,
                    grid: [
                        columns as f32,
                        rows as f32,
                        time,
                        if linear_target { 1.0 } else { 0.0 },
                    ],
                    head: [style.head[0], style.head[1], style.head[2], style.standing],
                    trail: [
                        style.trail[0],
                        style.trail[1],
                        style.trail[2],
                        style.opacity,
                    ],
                },
                luma_texture: luma.0,
                luma_sampler: luma.1,
            },
        );
        pc.draw(0, 3, 0, 1);
    }

    pub fn destroy(mut self, context: &gpu::Context) {
        context.destroy_render_pipeline(&mut self.pipeline);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cells_keep_their_shape_on_any_image() {
        let style = Style::default();
        let [columns, rows] = style.grid([1280, 960]);
        assert_eq!(columns, 110);
        let cell = [1280.0 / columns as f32, 960.0 / rows as f32];
        assert!((cell[0] / cell[1] - style.aspect).abs() < 0.02, "{cell:?}");
        // On a camera 1000 px across its focal length, a cell 960 / rows
        // pixels tall spans that over 1000 radians.
        let camera = mar_core::projection::CameraModel {
            focal: [1000.0, 1000.0],
            principal: [640.0, 480.0],
            size: [1280, 960],
            orientation: [0.0, 0.0, 0.0, 1.0],
            position: [0.0; 3],
        };
        let angle = style.cell_angle(&camera);
        assert!((angle - 960.0 / rows as f32 / 1000.0).abs() < 1e-6);
    }
}
