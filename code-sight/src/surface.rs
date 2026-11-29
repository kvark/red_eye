//! The code on the room's surfaces (`shaders/surface.wgsl`): a mesh of the
//! headset's depth, drawn for each eye from its own pose.
//!
//! The mesh holds still in the world between depth frames, and every glyph
//! lies on the surface behind it, at its depth in both eyes, fixed to it in
//! the world. Each eye has a
//! mesh of its own, from the depth the headset sensed for that eye: it
//! covers that eye's whole view, and around an object it opens where that
//! eye sees past it, which the other eye's depth cannot show.
//!
//! Each surface carries a grid of glyph cells on the plane of the world's
//! axes it faces most: walls' columns run down, floors' and tables' towards
//! the wearer ([`floor_flow`]). Cells are as big as a glyph's share of the
//! view at their distance, in steps of two with a fade between, so the code
//! keeps about one density on screen near or far, as the user asked, while
//! it holds still in the world and foreshortens with the surface. Which glyph
//! goes where is set in screen space: each spot of the mesh is projected
//! into the camera's view from the head now, and the code's grid is that
//! view's. So the code keeps one density on screen, near or far, flows down
//! the view, and wraps over whatever it lands on, foreshortened as the
//! surface turns away.

use blade_graphics as gpu;
use mar_core::perception::environment::EnvironmentDepth;
use mar_core::projection::{CameraModel, Pose, rotate, world_to_view};

use crate::rain::{Style, shader_source};

/// Depth pixels between the mesh's points: every other one of the 160²
/// grid is detail enough under glyphs, and keeps the mesh small.
pub const STEP: u32 = 2;

/// The most two corners of a triangle may differ in depth, as a ratio,
/// before it is a gap between things: an object's edge against what is
/// behind it, left open rather than skinned over.
pub const GAP: f32 = 1.15;

/// The smallest glyph cell, in metres tall: cells double from it with
/// distance.
const SMALLEST_CELL: f32 = 0.005;

/// Which way floors' and tables' code runs, as a level direction `[x, z]`:
/// towards the wearer, along whichever of the world's level axes is
/// nearest the way the head faces. Snapped to an axis, it stays put until
/// the wearer turns past halfway to the next.
pub fn floor_flow(head: &Pose) -> [f32; 2] {
    let ahead = rotate(head.orientation, [0.0, 0.0, -1.0]);
    if ahead[0].abs() > ahead[2].abs() {
        [-ahead[0].signum(), 0.0]
    } else {
        [0.0, -ahead[2].signum()]
    }
}

/// The headset's depth as grids of points for [`SurfacePass`], one per eye
/// (left, then right): every `step`th pixel of each layer, its place in the
/// world and its depth ahead of the view, all zero where nothing was
/// sensed. Returns the points layer by layer and row by row, and each
/// grid's columns and rows.
pub fn grid(depth: &EnvironmentDepth, step: u32) -> (Vec<[f32; 4]>, [u32; 2]) {
    let step = step.max(1);
    let [w, h] = depth.size;
    let columns = w.div_ceil(step);
    let rows = h.div_ceil(step);
    let layers = depth.views.len();
    let mut points = Vec::with_capacity((columns * rows) as usize * layers);
    for layer in 0..layers {
        for y in (0..h).step_by(step as usize) {
            for x in (0..w).step_by(step as usize) {
                points.push(match depth.point(layer, x, y) {
                    Some((p, z)) => [p[0], p[1], p[2], z],
                    None => [0.0; 4],
                });
            }
        }
    }
    (points, [columns, rows])
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    view: [[f32; 4]; 3],
    fov: [f32; 4],
    image: [[f32; 4]; 3],
    origin: [f32; 4],
    flow: [f32; 4],
    grid: [f32; 4],
    head: [f32; 4],
    trail: [f32; 4],
    mesh: [f32; 4],
}

#[derive(blade_macros::ShaderData)]
struct Data {
    params: Params,
    points: gpu::BufferPiece,
    luma_texture: gpu::TextureView,
    luma_sampler: gpu::Sampler,
}

pub struct SurfacePass {
    pipeline: gpu::RenderPipeline,
    buffer: gpu::Buffer,
    /// Points the buffer has room for; each grid it holds, and how many.
    capacity: usize,
    size: [u32; 2],
    layers: usize,
}

impl SurfacePass {
    pub fn new(context: &gpu::Context, color_format: gpu::TextureFormat) -> Self {
        let source = shader_source(include_str!("shaders/surface.wgsl"));
        let shader = context.create_shader(gpu::ShaderDesc {
            source: &source,
            naga_module: None,
        });
        let layout = <Data as gpu::ShaderData>::layout();
        let pipeline = context.create_render_pipeline(gpu::RenderPipelineDesc {
            name: "surface-code",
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
        Self {
            pipeline,
            buffer: Self::create_buffer(context, 1),
            capacity: 1,
            size: [0, 0],
            layers: 0,
        }
    }

    fn create_buffer(context: &gpu::Context, points: usize) -> gpu::Buffer {
        context.create_buffer(gpu::BufferDesc {
            name: "surface-code",
            size: (points * std::mem::size_of::<[f32; 4]>()) as u64,
            memory: gpu::Memory::Shared,
        })
    }

    /// Whether there is a mesh to draw.
    pub fn ready(&self) -> bool {
        self.size[0] >= 2 && self.size[1] >= 2 && self.layers > 0
    }

    /// Take new grids of points, one or more of `size` each, as [`grid`]
    /// makes them. Call once the previous submission that read the buffer
    /// is done.
    pub fn upload(&mut self, context: &gpu::Context, points: &[[f32; 4]], size: [u32; 2]) {
        let per_grid = (size[0] * size[1]) as usize;
        assert!(per_grid > 0 && points.len().is_multiple_of(per_grid));
        self.layers = points.len() / per_grid;
        if points.len() > self.capacity {
            context.destroy_buffer(self.buffer);
            self.capacity = points.len().next_power_of_two();
            self.buffer = Self::create_buffer(context, self.capacity);
        }
        let bytes: &[u8] = bytemuck::cast_slice(points);
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.buffer.data(), bytes.len());
        }
        context.sync_buffer(
            self.buffer.into(),
            bytes.len().max(1) as u64,
            gpu::BufferTarget::Data,
        );
        self.size = size;
    }

    /// Draw for eye `index` (its grid, or the last one there is) at `eye`
    /// with the frustum `fov` (`[left, right, up, down]` angles in radians),
    /// the head at `head`. `luma` is the latest image of `camera`, which the
    /// code reads the scene from.
    pub fn draw(
        &self,
        pass: &mut gpu::RenderCommandEncoder,
        luma: (gpu::TextureView, gpu::Sampler),
        index: usize,
        eye: &Pose,
        fov: [f32; 4],
        head: &Pose,
        camera: &CameraModel,
        style: &Style,
        time: f32,
        linear_target: bool,
    ) {
        if !self.ready() {
            return;
        }
        let [columns, rows] = style.grid(camera.size);
        let [fx, fz] = floor_flow(head);
        let at = head.position;
        let layer = index.min(self.layers - 1);
        let first = layer as u32 * self.size[0] * self.size[1];
        let mut pc = pass.with(&self.pipeline);
        pc.bind(
            0,
            &Data {
                params: Params {
                    view: world_to_view(eye),
                    fov: fov.map(f32::tan),
                    image: camera.image_from_world(head),
                    origin: [at[0], at[1], at[2], style.cell_angle(camera)],
                    flow: [fx, fz, style.aspect, SMALLEST_CELL],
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
                    mesh: [self.size[0] as f32, self.size[1] as f32, GAP, first as f32],
                },
                points: self.buffer.into(),
                luma_texture: luma.0,
                luma_sampler: luma.1,
            },
        );
        let cells = (self.size[0] - 1) * (self.size[1] - 1);
        pc.draw(0, cells * 6, 0, 1);
    }

    pub fn destroy(self, context: &gpu::Context) {
        let mut pipeline = self.pipeline;
        context.destroy_render_pipeline(&mut pipeline);
        context.destroy_buffer(self.buffer);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mar_core::perception::environment::DepthView;
    use std::f32::consts::FRAC_PI_4;

    #[test]
    fn floors_flow_towards_the_wearer_along_an_axis() {
        let facing = |degrees: f32| {
            let half = degrees.to_radians() * 0.5;
            Pose {
                orientation: [0.0, half.sin(), 0.0, half.cos()],
                position: [0.0, 1.6, 0.0],
            }
        };
        // Facing -z: the floor's code runs towards +z, back at the wearer.
        assert_eq!(floor_flow(&facing(0.0)), [0.0, 1.0]);
        // Turned a little: still the same axis.
        assert_eq!(floor_flow(&facing(30.0)), [0.0, 1.0]);
        // Turned left past halfway (to face -x): along +x.
        assert_eq!(floor_flow(&facing(60.0)), [1.0, 0.0]);
        assert_eq!(floor_flow(&facing(180.0)), [0.0, -1.0]);
    }

    /// The stored value of a surface `z` metres ahead, near plane 0.1,
    /// infinite far plane.
    fn store(z: f32) -> f32 {
        0.5 * (2.0 - 0.2 / z)
    }

    #[test]
    fn the_grid_puts_points_on_the_sensed_surface() {
        let view = DepthView {
            pose: Pose {
                orientation: [0.0, 0.0, 0.0, 1.0],
                position: [0.0, 1.6, 0.0],
            },
            fov: [-FRAC_PI_4, FRAC_PI_4, FRAC_PI_4, -FRAC_PI_4],
        };
        // A wall 3 m ahead, with nothing sensed in the left eye's first row,
        // and the right eye's view 6 cm to the right.
        let mut raw = vec![store(3.0); 2 * 16 * 16];
        raw[..16].fill(1.0);
        let right = DepthView {
            pose: Pose {
                position: [0.06, 1.6, 0.0],
                ..view.pose
            },
            ..view
        };
        let depth = EnvironmentDepth {
            size: [16, 16],
            raw,
            views: [view, right],
            near: 0.1,
            far: f32::INFINITY,
        };
        let (points, size) = grid(&depth, 2);
        assert_eq!(size, [8, 8]);
        assert_eq!(points.len(), 2 * 64);
        assert!(points[..8].iter().all(|p| *p == [0.0; 4]), "unsensed");
        for p in &points[8..] {
            assert!(
                (p[2] + 3.0).abs() < 1e-3 && (p[3] - 3.0).abs() < 1e-3,
                "{p:?}"
            );
        }
        // Each eye's grid is from its own view: the same pixel, 6 cm over.
        let (left, right) = (points[64 - 1], points[2 * 64 - 1]);
        assert!(
            (right[0] - left[0] - 0.06).abs() < 1e-3,
            "{left:?} {right:?}"
        );
    }
}
