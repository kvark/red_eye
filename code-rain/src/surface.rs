//! The code on the room's surfaces (`shaders/surface.wgsl`): a mesh of the
//! headset's depth, drawn for each eye from its own pose.
//!
//! The mesh holds still in the world between depth frames, and every glyph
//! lies on the surface behind it, at its depth in both eyes. Each eye has a
//! mesh of its own, from the depth the headset sensed for that eye: it
//! covers that eye's whole view, and around an object it opens where that
//! eye sees past it, which the other eye's depth cannot show. The GPU makes
//! the mesh from the depth as stored, a point for every depth pixel, so
//! none of it costs the display thread.
//!
//! Each surface carries a grid of glyph cells on the plane of the world's
//! axes it faces most: walls' columns run down, floors' and tables' towards
//! the wearer ([`floor_flow`]). Cells are as big as a glyph's share of the
//! view at their distance, in steps of two with a fade between, so the code
//! keeps about one density on screen near or far, while it holds still in
//! the world and foreshortens with the surface.

use blade_graphics as gpu;
use mar_core::perception::environment::EnvironmentDepth;
use mar_core::projection::{CameraModel, Pose, rotate, view_to_world, world_to_view};

use crate::objects::{MAX_MARKS, Mark};
use crate::rain::{Style, shader_source};

/// Depth pixels between the mesh's points: all of the 160² grid, which
/// costs the GPU little and keeps objects' edges as sharp as the depth.
pub const STEP: u32 = 1;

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
    depth_view: [[f32; 4]; 3],
    depth_fov: [f32; 4],
    depth_size: [f32; 4],
    mesh: [f32; 4],
    counts: [u32; 4],
    detect: [[f32; 4]; 3],
    marks: [[f32; 4]; MAX_MARKS],
    bands: [[f32; 4]; MAX_MARKS],
}

#[derive(blade_macros::ShaderData)]
struct Data {
    params: Params,
    depth: gpu::BufferPiece,
    luma_texture: gpu::TextureView,
    luma_sampler: gpu::Sampler,
}

/// What is known of the depth uploaded: its size, views and planes.
#[derive(Clone, Debug)]
struct Uploaded {
    size: [u32; 2],
    views: Vec<mar_core::perception::environment::DepthView>,
    near: f32,
    far: f32,
}

pub struct SurfacePass {
    pipeline: gpu::RenderPipeline,
    buffer: gpu::Buffer,
    /// Values the buffer has room for.
    capacity: usize,
    uploaded: Option<Uploaded>,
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
            uploaded: None,
        }
    }

    fn create_buffer(context: &gpu::Context, values: usize) -> gpu::Buffer {
        context.create_buffer(gpu::BufferDesc {
            name: "surface-depth",
            size: (values * std::mem::size_of::<f32>()) as u64,
            memory: gpu::Memory::Shared,
        })
    }

    /// Whether there is a mesh to draw.
    pub fn ready(&self) -> bool {
        self.uploaded.is_some()
    }

    /// Take a new frame of the headset's depth, as it stores it: the mesh is
    /// made from it on the GPU. Call once the previous submission that read
    /// the buffer is done.
    pub fn upload(&mut self, context: &gpu::Context, depth: &EnvironmentDepth) {
        let [w, h] = depth.size;
        if w < 2 || h < 2 || depth.raw.is_empty() {
            return;
        }
        if depth.raw.len() > self.capacity {
            context.destroy_buffer(self.buffer);
            self.capacity = depth.raw.len().next_power_of_two();
            self.buffer = Self::create_buffer(context, self.capacity);
        }
        let bytes: &[u8] = bytemuck::cast_slice(&depth.raw);
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.buffer.data(), bytes.len());
        }
        context.sync_buffer(
            self.buffer.into(),
            bytes.len() as u64,
            gpu::BufferTarget::Data,
        );
        self.uploaded = Some(Uploaded {
            size: depth.size,
            views: depth.views.to_vec(),
            near: depth.near,
            far: depth.far,
        });
    }

    /// Draw for eye `index` (its depth layer, or the last one there is) at
    /// `eye` with the frustum `fov` (`[left, right, up, down]` angles in
    /// radians), the head at `head`. `luma` is the latest image of
    /// `camera`, which the code reads the scene from, taken with the head
    /// at `captured`: the surfaces are where they are in the world, and
    /// read through that pose, each shows what the camera saw of it. `marks`
    /// are the objects to show as code, as detected with the head at
    /// `detected`.
    pub fn draw(
        &self,
        pass: &mut gpu::RenderCommandEncoder,
        luma: (gpu::TextureView, gpu::Sampler),
        index: usize,
        eye: &Pose,
        fov: [f32; 4],
        head: &Pose,
        camera: &CameraModel,
        captured: &Pose,
        marks: &[Mark],
        detected: &Pose,
        style: &Style,
        time: f32,
        linear_target: bool,
    ) {
        let Some(ref depth) = self.uploaded else {
            return;
        };
        let layer = index.min(depth.views.len() - 1);
        let view = &depth.views[layer];
        let [w, h] = depth.size;
        let columns = (w - 1) / STEP + 1;
        let rows = (h - 1) / STEP + 1;
        let [grid_columns, grid_rows] = style.grid(camera.size);
        let [fx, fz] = floor_flow(head);
        let at = head.position;
        let far = if depth.far.is_finite() {
            depth.far
        } else {
            0.0
        };
        let marks = &marks[..marks.len().min(MAX_MARKS)];
        let mut rects = [[0.0; 4]; MAX_MARKS];
        let mut bands = [[0.0; 4]; MAX_MARKS];
        for (i, m) in marks.iter().enumerate() {
            rects[i] = m.rect;
            bands[i] = [m.near, m.far, m.strength, 0.0];
        }
        let mut pc = pass.with(&self.pipeline);
        pc.bind(
            0,
            &Data {
                params: Params {
                    view: world_to_view(eye),
                    fov: fov.map(f32::tan),
                    image: camera.image_from_world(captured),
                    origin: [at[0], at[1], at[2], style.cell_angle(camera)],
                    flow: [fx, fz, style.aspect, SMALLEST_CELL],
                    grid: [
                        grid_columns as f32,
                        grid_rows as f32,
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
                    depth_view: view_to_world(&view.pose),
                    depth_fov: view.fov.map(f32::tan),
                    depth_size: [w as f32, h as f32, depth.near, far],
                    mesh: [columns as f32, rows as f32, STEP as f32, GAP],
                    counts: [layer as u32 * w * h, marks.len() as u32, 0, 0],
                    detect: camera.image_from_world(detected),
                    marks: rects,
                    bands,
                },
                depth: self.buffer.into(),
                luma_texture: luma.0,
                luma_sampler: luma.1,
            },
        );
        pc.draw(0, (columns - 1) * (rows - 1) * 6, 0, 1);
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
}
