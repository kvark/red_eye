//! Blade rendering: the graded camera view.
//!
//! [`GradePass`] owns a single-channel texture holding the latest camera
//! luminance and draws it through the red grade. Only the Y plane is
//! uploaded: the grade is defined over luminance, and Camera2 delivers
//! YUV420, so the plane can be copied as-is with no colour conversion on
//! the CPU.
//!
//! On the headset this is the fallback world view. The preferred one is
//! the compositor's own passthrough with the grade baked into its colour
//! map (see [`crate::grade`]), which leaves this pass unused and our layer
//! carrying only the HUD.

use blade_graphics as gpu;

use crate::frame::Frame;
use crate::grade::{Grade, GradeUniforms};

/// `Placement` in `shaders/grade.wgsl`: clip-space scale (xy) and offset
/// (zw) of the camera quad.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Placement {
    /// Rows of a 3×3 projective map from the camera quad's local space
    /// (x right, y up, -1..1) to clip space `(x, y, w)`; each row's fourth
    /// value is unused. Projective, so an image can be placed through the
    /// camera's pose and a plane in front of it, not only scaled.
    pub rows: [[f32; 4]; 3],
}

impl Placement {
    /// The quad fills the target exactly.
    pub const FULLSCREEN: Self = Self::affine([1.0, 1.0, 0.0, 0.0]);

    /// Scale (`x, y`) and offset (`z, w`) the quad in clip space.
    pub const fn affine(transform: [f32; 4]) -> Self {
        let [sx, sy, ox, oy] = transform;
        Self {
            rows: [[sx, 0.0, ox, 0.0], [0.0, sy, oy, 0.0], [0.0, 0.0, 1.0, 0.0]],
        }
    }

    /// The placement of a quad over `rect` (`[min x, min y, max x, max y]`,
    /// normalised, y down) of the area this one places: a panel within a
    /// layer.
    pub fn within(self, rect: [f32; 4]) -> Self {
        let [u0, v0, u1, v1] = rect;
        // The quad's local space onto the outer quad's: scaled and moved.
        let (hx, hy) = (u1 - u0, v1 - v0);
        let (cx, cy) = (u0 + u1 - 1.0, 1.0 - (v0 + v1));
        let row = |r: [f32; 4]| [r[0] * hx, r[1] * hy, r[0] * cx + r[1] * cy + r[2], 0.0];
        Self {
            rows: self.rows.map(row),
        }
    }

    /// The same placement moved by `offset` in normalised device
    /// coordinates (2 is the target's width or height), after projection:
    /// a shake of whatever it places, straight across the view.
    pub fn shifted(self, offset: [f32; 2]) -> Self {
        let [x, y, w] = self.rows;
        let shift = |row: [f32; 4], by: f32| [0, 1, 2, 3].map(|i| row[i] + by * w[i]);
        Self {
            rows: [shift(x, offset[0]), shift(y, offset[1]), w],
        }
    }

    /// Letterbox an image of `image_aspect` (width / height) into a target
    /// of `target_aspect`, preserving its shape.
    pub fn fit(image_aspect: f32, target_aspect: f32) -> Self {
        let (sx, sy) = if image_aspect > target_aspect {
            (1.0, target_aspect / image_aspect)
        } else {
            (image_aspect / target_aspect, 1.0)
        };
        Self::affine([sx, sy, 0.0, 0.0])
    }

    /// Where a point of the quad's local space lands, in normalised device
    /// coordinates (divided through).
    pub fn map(&self, local: [f32; 2]) -> [f32; 2] {
        let [x, y, w] = self.rows.map(|r| r[0] * local[0] + r[1] * local[1] + r[2]);
        [x / w, y / w]
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct Crop {
    rect: [f32; 4],
    style: [f32; 4],
}

impl Crop {
    /// The whole image, over the whole view.
    const WHOLE: Self = Self {
        rect: [0.0, 0.0, 1.0, 1.0],
        style: [0.0; 4],
    };
}

#[derive(blade_macros::ShaderData)]
struct GradeData {
    params: GradeUniforms,
    placement: Placement,
    crop: Crop,
    luma_texture: gpu::TextureView,
    luma_sampler: gpu::Sampler,
}

/// Draws camera luminance through the grade.
pub struct GradePass {
    pipeline: gpu::RenderPipeline,
    sampler: gpu::Sampler,
    texture: gpu::Texture,
    view: gpu::TextureView,
    staging: gpu::Buffer,
    size: [u32; 2],
    initialized: bool,
}

impl GradePass {
    /// `color_format` must match the render target; on an XR surface,
    /// `XrSurface::format()`. `size` is the camera frame size.
    pub fn new(context: &gpu::Context, color_format: gpu::TextureFormat, size: [u32; 2]) -> Self {
        let shader = context.create_shader(gpu::ShaderDesc {
            source: include_str!("shaders/grade.wgsl"),
            naga_module: None,
        });
        let layout = <GradeData as gpu::ShaderData>::layout();
        let pipeline = context.create_render_pipeline(gpu::RenderPipelineDesc {
            name: "grade",
            data_layouts: &[&layout],
            vertex: shader.at("vs_main"),
            vertex_fetches: &[],
            primitive: gpu::PrimitiveState::default(),
            depth_stencil: None,
            fragment: Some(shader.at("fs_main")),
            color_targets: &[gpu::ColorTargetState::from(color_format)],
            multisample_state: gpu::MultisampleState::default(),
        });
        let sampler = context.create_sampler(gpu::SamplerDesc {
            name: "grade",
            mag_filter: gpu::FilterMode::Linear,
            min_filter: gpu::FilterMode::Linear,
            ..Default::default()
        });
        let (texture, view, staging) = Self::create_storage(context, size);
        Self {
            pipeline,
            sampler,
            texture,
            view,
            staging,
            size,
            initialized: false,
        }
    }

    fn create_storage(
        context: &gpu::Context,
        size: [u32; 2],
    ) -> (gpu::Texture, gpu::TextureView, gpu::Buffer) {
        let format = gpu::TextureFormat::R8Unorm;
        let extent = gpu::Extent {
            width: size[0],
            height: size[1],
            depth: 1,
        };
        let texture = context.create_texture(gpu::TextureDesc {
            name: "camera-luma",
            format,
            size: extent,
            dimension: gpu::TextureDimension::D2,
            array_layer_count: 1,
            mip_level_count: 1,
            usage: gpu::TextureUsage::COPY | gpu::TextureUsage::RESOURCE,
            sample_count: 1,
            external: None,
        });
        let view = context.create_texture_view(
            texture,
            gpu::TextureViewDesc {
                name: "camera-luma",
                format,
                dimension: gpu::ViewDimension::D2,
                subresources: &Default::default(),
            },
        );
        let staging = context.create_buffer(gpu::BufferDesc {
            name: "camera-luma-staging",
            size: size[0] as u64 * size[1] as u64,
            memory: gpu::Memory::Upload,
        });
        (texture, view, staging)
    }

    /// Record the upload of `frame`'s luminance into `encoder`.
    ///
    /// The staging buffer is reused, so at most one upload may be in flight:
    /// call once per submitted frame, after the previous submission that
    /// read the staging buffer has been waited on.
    pub fn upload(
        &mut self,
        context: &gpu::Context,
        encoder: &mut gpu::CommandEncoder,
        frame: &Frame,
    ) {
        let size = [frame.width, frame.height];
        if size != self.size {
            context.destroy_buffer(self.staging);
            context.destroy_texture_view(self.view);
            context.destroy_texture(self.texture);
            (self.texture, self.view, self.staging) = Self::create_storage(context, size);
            self.size = size;
            self.initialized = false;
        }
        let bytes = frame.luma();
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.staging.data(), bytes.len());
        }
        context.sync_buffer(
            self.staging.into(),
            bytes.len() as u64,
            gpu::BufferTarget::Data,
        );
        if !self.initialized {
            encoder.init_texture(self.texture);
            self.initialized = true;
        }
        let mut transfer = encoder.transfer("camera-luma");
        transfer.copy_buffer_to_texture(
            self.staging.at(0),
            frame.width,
            self.texture.into(),
            gpu::Extent {
                width: frame.width,
                height: frame.height,
                depth: 1,
            },
        );
    }

    /// Draw into a render pass. `linear_target` is set when the target
    /// format encodes sRGB itself, as XR swapchains usually do.
    pub fn draw(
        &self,
        pass: &mut gpu::RenderCommandEncoder,
        grade: &Grade,
        placement: Placement,
        time: f32,
        linear_target: bool,
    ) {
        self.draw_torn(pass, grade, placement, time, linear_target, 0.0);
    }

    /// The last uploaded camera image's luminance and its sampler, for
    /// other passes that read the scene.
    pub fn luma(&self) -> (gpu::TextureView, gpu::Sampler) {
        (self.view, self.sampler)
    }

    /// [`GradePass::draw`] with the picture torn, `tear` strong (0 for
    /// none), as a failing signal shows: only bands of rows thrown
    /// sideways, with a wave through them, are drawn, so over passthrough
    /// the rest of the view stays the compositor's. Only where the image is
    /// read moves, so the grade itself is the same.
    pub fn draw_torn(
        &self,
        pass: &mut gpu::RenderCommandEncoder,
        grade: &Grade,
        placement: Placement,
        time: f32,
        linear_target: bool,
        tear: f32,
    ) {
        let mut params = grade.uniforms(time, linear_target);
        params.frame[2] = tear;
        self.bind_and_draw(pass, params, placement, Crop::WHOLE);
    }

    /// Draw `rect` (`[min u, min v, max u, max v]`) of the image as an inset
    /// over the quad `placement` places, and nothing outside it: a
    /// freeze-frame zoom. With `mosaic` (cells across and down) above zero,
    /// it shows in blocks, as an image resolving.
    pub fn draw_inset(
        &self,
        pass: &mut gpu::RenderCommandEncoder,
        grade: &Grade,
        placement: Placement,
        rect: [f32; 4],
        mosaic: [f32; 2],
        time: f32,
        linear_target: bool,
    ) {
        let params = grade.uniforms(time, linear_target);
        let crop = Crop {
            rect,
            style: [mosaic[0], mosaic[1], 1.0, 0.0],
        };
        self.bind_and_draw(pass, params, placement, crop);
    }

    fn bind_and_draw(
        &self,
        pass: &mut gpu::RenderCommandEncoder,
        params: GradeUniforms,
        placement: Placement,
        crop: Crop,
    ) {
        let mut pc = pass.with(&self.pipeline);
        pc.bind(
            0,
            &GradeData {
                params,
                placement,
                crop,
                luma_texture: self.view,
                luma_sampler: self.sampler,
            },
        );
        pc.draw(0, 3, 0, 1);
    }

    pub fn destroy(mut self, context: &gpu::Context) {
        context.destroy_render_pipeline(&mut self.pipeline);
        context.destroy_sampler(self.sampler);
        context.destroy_buffer(self.staging);
        context.destroy_texture_view(self.view);
        context.destroy_texture(self.texture);
    }
}

/// How the wireframe looks; see [`WireframePass`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WireframeStyle {
    /// Display-referred colour and overall opacity.
    pub color: [f32; 4],
    /// Field units between lines of the first field.
    pub spacing: f32,
    /// Units between lines of the second field, 0 for none; and their
    /// offset in fractions of it.
    pub cross_spacing: f32,
    pub cross_phase: f32,
    /// Contour line width, in target pixels.
    pub line_px: f32,
    /// Offset of the contours, in fractions of `spacing`; animate it for a
    /// scanning drift.
    pub phase: f32,
    /// Instance drawn at full strength, 0 for none.
    pub highlight: u8,
    /// Alpha of the fill inside masks.
    pub fill: f32,
    /// How much fainter instances other than `highlight` are.
    pub dim: f32,
}

impl Default for WireframeStyle {
    fn default() -> Self {
        Self {
            color: [1.0, 1.0, 1.0, 0.85],
            spacing: 0.1,
            cross_spacing: 0.0,
            cross_phase: 0.0,
            line_px: 1.5,
            phase: 0.0,
            highlight: 0,
            fill: 0.06,
            dim: 0.35,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct WireframeParams {
    placement: [[f32; 4]; 3],
    color: [f32; 4],
    contour: [f32; 4],
    cross: [f32; 4],
    style: [f32; 4],
}

#[derive(blade_macros::ShaderData)]
struct WireframeData {
    params: WireframeParams,
    mask_texture: gpu::TextureView,
    depth_texture: gpu::TextureView,
}

/// A texture filled from the CPU through its own staging buffer.
struct Plane {
    texture: gpu::Texture,
    view: gpu::TextureView,
    staging: gpu::Buffer,
    size: [u32; 2],
    format: gpu::TextureFormat,
    texel_bytes: u32,
    initialized: bool,
}

impl Plane {
    fn new(context: &gpu::Context, name: &str, format: gpu::TextureFormat, size: [u32; 2]) -> Self {
        let texel_bytes = format.block_info().size as u32;
        let texture = context.create_texture(gpu::TextureDesc {
            name,
            format,
            size: gpu::Extent {
                width: size[0],
                height: size[1],
                depth: 1,
            },
            dimension: gpu::TextureDimension::D2,
            array_layer_count: 1,
            mip_level_count: 1,
            usage: gpu::TextureUsage::COPY | gpu::TextureUsage::RESOURCE,
            sample_count: 1,
            external: None,
        });
        let view = context.create_texture_view(
            texture,
            gpu::TextureViewDesc {
                name,
                format,
                dimension: gpu::ViewDimension::D2,
                subresources: &Default::default(),
            },
        );
        let staging = context.create_buffer(gpu::BufferDesc {
            name,
            size: (size[0] * size[1] * texel_bytes) as u64,
            memory: gpu::Memory::Upload,
        });
        Self {
            texture,
            view,
            staging,
            size,
            format,
            texel_bytes,
            initialized: false,
        }
    }

    /// Record an upload of `bytes`, a `size` grid, recreating the texture
    /// when the size changes. One upload may be in flight at a time.
    fn upload(
        &mut self,
        context: &gpu::Context,
        encoder: &mut gpu::CommandEncoder,
        name: &str,
        size: [u32; 2],
        bytes: &[u8],
    ) {
        if size != self.size {
            let fresh = Self::new(context, name, self.format, size);
            std::mem::replace(self, fresh).destroy(context);
        }
        assert_eq!(bytes.len(), (size[0] * size[1] * self.texel_bytes) as usize);
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.staging.data(), bytes.len());
        }
        context.sync_buffer(
            self.staging.into(),
            bytes.len() as u64,
            gpu::BufferTarget::Data,
        );
        if !self.initialized {
            encoder.init_texture(self.texture);
            self.initialized = true;
        }
        let mut transfer = encoder.transfer(name);
        transfer.copy_buffer_to_texture(
            self.staging.at(0),
            size[0] * self.texel_bytes,
            self.texture.into(),
            gpu::Extent {
                width: size[0],
                height: size[1],
                depth: 1,
            },
        );
    }

    fn destroy(self, context: &gpu::Context) {
        context.destroy_buffer(self.staging);
        context.destroy_texture_view(self.view);
        context.destroy_texture(self.texture);
    }
}

/// The HUD's wireframe: lines of constant depth inside segmentation masks,
/// with each mask's outline and a faint fill. Masks and depth are
/// [`crate::perception::dense`] grids spanning the camera image, so this is
/// placed exactly like [`GradePass`]. Contours come from interpolated depth,
/// so coarse depth still draws smooth lines that wrap around the shape.
pub struct WireframePass {
    pipeline: gpu::RenderPipeline,
    mask: Plane,
    depth: Plane,
}

impl WireframePass {
    pub fn new(context: &gpu::Context, color_format: gpu::TextureFormat) -> Self {
        let shader = context.create_shader(gpu::ShaderDesc {
            source: include_str!("shaders/wireframe.wgsl"),
            naga_module: None,
        });
        let layout = <WireframeData as gpu::ShaderData>::layout();
        let pipeline = context.create_render_pipeline(gpu::RenderPipelineDesc {
            name: "wireframe",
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
            mask: Plane::new(
                context,
                "wireframe-mask",
                gpu::TextureFormat::R8Unorm,
                [1, 1],
            ),
            depth: Plane::new(
                context,
                "wireframe-depth",
                gpu::TextureFormat::Rg32Float,
                [1, 1],
            ),
        }
    }

    /// Record uploads of the latest mask and field, lines of which are
    /// drawn. The staging buffers are reused, so call once the previous
    /// submission that read them is done.
    pub fn upload(
        &mut self,
        context: &gpu::Context,
        encoder: &mut gpu::CommandEncoder,
        mask: &crate::perception::dense::Mask,
        depth: &crate::perception::dense::DepthMap,
    ) {
        self.upload_fields(context, encoder, mask, depth, None);
    }

    /// [`WireframePass::upload`] with a second field, of the first's size,
    /// whose lines are drawn too when the style spaces them.
    pub fn upload_fields(
        &mut self,
        context: &gpu::Context,
        encoder: &mut gpu::CommandEncoder,
        mask: &crate::perception::dense::Mask,
        first: &crate::perception::dense::DepthMap,
        second: Option<&crate::perception::dense::DepthMap>,
    ) {
        self.mask.upload(
            context,
            encoder,
            "wireframe-mask",
            [mask.width, mask.height],
            &mask.ids,
        );
        if let Some(second) = second {
            assert_eq!(
                (first.width, first.height),
                (second.width, second.height),
                "wireframe fields of different sizes"
            );
        }
        let pairs: Vec<[f32; 2]> = (0..first.values.len())
            .map(|i| [first.values[i], second.map_or(0.0, |s| s.values[i])])
            .collect();
        self.depth.upload(
            context,
            encoder,
            "wireframe-depth",
            [first.width, first.height],
            bytemuck::cast_slice(&pairs),
        );
    }

    pub fn draw(
        &self,
        pass: &mut gpu::RenderCommandEncoder,
        placement: Placement,
        style: &WireframeStyle,
        linear_target: bool,
    ) {
        let mut pc = pass.with(&self.pipeline);
        pc.bind(
            0,
            &WireframeData {
                params: WireframeParams {
                    placement: placement.rows,
                    color: style.color,
                    contour: [
                        style.spacing.max(1e-6),
                        style.line_px,
                        style.phase,
                        f32::from(style.highlight),
                    ],
                    cross: [
                        style.cross_spacing.max(1e-6),
                        style.cross_phase,
                        if style.cross_spacing > 0.0 { 1.0 } else { 0.0 },
                        0.0,
                    ],
                    style: [
                        style.fill,
                        style.dim,
                        if linear_target { 1.0 } else { 0.0 },
                        0.0,
                    ],
                },
                mask_texture: self.mask.view,
                depth_texture: self.depth.view,
            },
        );
        pc.draw(0, 3, 0, 1);
    }

    pub fn destroy(mut self, context: &gpu::Context) {
        context.destroy_render_pipeline(&mut self.pipeline);
        self.mask.destroy(context);
        self.depth.destroy(context);
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MeshParams {
    view: [[f32; 4]; 3],
    fov: [f32; 4],
    anchor: [f32; 4],
    right: [f32; 4],
    color: [f32; 4],
    style: [f32; 4],
}

#[derive(blade_macros::ShaderData)]
struct MeshData {
    params: MeshParams,
    vertices: gpu::BufferPiece,
}

/// How an object's mesh is drawn: its grid, fixed in the world, and its
/// look.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshStyle {
    /// Display-referred colour and overall opacity.
    pub color: [f32; 4],
    /// The grid's origin and one of its level axes in the world, and its
    /// spacing in metres. Lines are of equal height, and of equal distance
    /// along both level axes, this one and the one across it.
    pub anchor: [f32; 3],
    pub right: [f32; 3],
    pub spacing: f32,
    /// Line width in target pixels.
    pub line_px: f32,
    /// Alpha of the fill over the object.
    pub fill: f32,
}

impl Default for MeshStyle {
    fn default() -> Self {
        Self {
            color: [1.0, 1.0, 1.0, 0.85],
            anchor: [0.0; 3],
            right: [1.0, 0.0, 0.0],
            spacing: 0.1,
            line_px: 1.5,
            fill: 0.06,
        }
    }
}

/// One uploaded mesh.
struct MeshSlot {
    buffer: gpu::Buffer,
    /// Vertices the buffer holds room for, and holds.
    capacity: usize,
    count: u32,
    style: MeshStyle,
}

/// An object's outline and slices as a mesh in the world
/// (`shaders/outline_mesh.wgsl`), drawn for each eye from its own pose: it
/// holds still in the world as the head moves, and is right in stereo. A
/// new mesh fades in over the one before it, so a fresh cut does not jump.
pub struct MeshPass {
    pipeline: gpu::RenderPipeline,
    slots: [MeshSlot; 2],
    /// The slot holding the newest mesh, when it arrived, and how long it
    /// takes to fade in over the last.
    current: usize,
    arrived: f32,
    fade: f32,
    /// Over everything: a mesh of something remembered rather than seen
    /// draws fainter.
    opacity: f32,
}

impl MeshPass {
    /// Seconds a new object's mesh takes to fade in over the last: a
    /// moment's drawing in.
    pub const FADE: f32 = 0.3;

    pub fn new(context: &gpu::Context, color_format: gpu::TextureFormat) -> Self {
        let shader = context.create_shader(gpu::ShaderDesc {
            source: include_str!("shaders/outline_mesh.wgsl"),
            naga_module: None,
        });
        let layout = <MeshData as gpu::ShaderData>::layout();
        let pipeline = context.create_render_pipeline(gpu::RenderPipelineDesc {
            name: "outline-mesh",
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
        let slot = || MeshSlot {
            buffer: Self::create_buffer(context, 1),
            capacity: 1,
            count: 0,
            style: MeshStyle::default(),
        };
        Self {
            pipeline,
            slots: [slot(), slot()],
            current: 0,
            arrived: f32::NEG_INFINITY,
            fade: Self::FADE,
            opacity: 1.0,
        }
    }

    fn create_buffer(context: &gpu::Context, vertices: usize) -> gpu::Buffer {
        context.create_buffer(gpu::BufferDesc {
            name: "outline-mesh",
            size: (vertices * std::mem::size_of::<[f32; 4]>()) as u64,
            memory: gpu::Memory::Shared,
        })
    }

    /// Take a new mesh, a triangle list of world positions with coverage
    /// (1 on the object), at `now` seconds; the last one fades out under
    /// it over `fade` seconds: [`MeshPass::FADE`] for a new object, and
    /// about the time between them for the same one sensed afresh. Call
    /// once the previous submission that read the buffers is done.
    pub fn upload(
        &mut self,
        context: &gpu::Context,
        vertices: &[[f32; 4]],
        style: MeshStyle,
        now: f32,
        fade: f32,
    ) {
        let next = 1 - self.current;
        let slot = &mut self.slots[next];
        if vertices.len() > slot.capacity {
            context.destroy_buffer(slot.buffer);
            slot.capacity = vertices.len().next_power_of_two();
            slot.buffer = Self::create_buffer(context, slot.capacity);
        }
        let bytes: &[u8] = bytemuck::cast_slice(vertices);
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), slot.buffer.data(), bytes.len());
        }
        context.sync_buffer(
            slot.buffer.into(),
            bytes.len().max(1) as u64,
            gpu::BufferTarget::Data,
        );
        slot.count = vertices.len() as u32;
        slot.style = style;
        self.current = next;
        self.arrived = now;
        self.fade = fade;
    }

    /// Draw at `opacity` from now on, 1 being as styled.
    pub fn set_opacity(&mut self, opacity: f32) {
        self.opacity = opacity;
    }

    /// Draw nothing more until the next upload.
    pub fn clear(&mut self) {
        for slot in &mut self.slots {
            slot.count = 0;
        }
    }

    /// Draw for an eye at `eye` (in the space the mesh is in) with the
    /// frustum `fov` (`[left, right, up, down]` angles in radians), at `now`
    /// seconds.
    pub fn draw(
        &self,
        pass: &mut gpu::RenderCommandEncoder,
        eye: &crate::projection::Pose,
        fov: [f32; 4],
        now: f32,
        linear_target: bool,
    ) {
        let view = crate::projection::world_to_view(eye);
        let fade = ((now - self.arrived) / self.fade.max(1e-3)).clamp(0.0, 1.0);
        let previous = 1 - self.current;
        for (slot, alpha) in [(previous, 1.0 - fade), (self.current, fade)] {
            let alpha = alpha * self.opacity;
            let slot = &self.slots[slot];
            if slot.count == 0 || alpha <= 0.0 {
                continue;
            }
            let style = &slot.style;
            let mut pc = pass.with(&self.pipeline);
            pc.bind(
                0,
                &MeshData {
                    params: MeshParams {
                        view,
                        fov: fov.map(f32::tan),
                        anchor: [
                            style.anchor[0],
                            style.anchor[1],
                            style.anchor[2],
                            style.spacing,
                        ],
                        right: [
                            style.right[0],
                            style.right[1],
                            style.right[2],
                            style.line_px,
                        ],
                        color: style.color,
                        style: [
                            style.fill,
                            if linear_target { 1.0 } else { 0.0 },
                            alpha,
                            0.0,
                        ],
                    },
                    vertices: slot.buffer.into(),
                },
            );
            pc.draw(0, slot.count, 0, 1);
        }
    }

    pub fn destroy(mut self, context: &gpu::Context) {
        context.destroy_render_pipeline(&mut self.pipeline);
        for slot in &self.slots {
            context.destroy_buffer(slot.buffer);
        }
    }
}

/// A whole-view effect, as a picture tube shows turning on and off
/// (`shaders/effect.wgsl`): black outside an open band, a glow along its
/// edge, dimming and static. [`Curtain::OPEN`] changes nothing.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Curtain {
    /// Half the open band's width and height, in shares of the view.
    pub open: [f32; 2],
    /// Glow along the band's edge, and its colour (display-referred).
    pub glow: f32,
    pub glow_color: [f32; 3],
    /// How much what shows through the band is darkened, 0..1.
    pub dim: f32,
    /// Static over the band, 0..1.
    pub noise: f32,
}

impl Curtain {
    pub const OPEN: Self = Self {
        open: [1.0, 1.0],
        glow: 0.0,
        glow_color: [1.0, 1.0, 1.0],
        dim: 0.0,
        noise: 0.0,
    };

    /// All black: the view off.
    pub const CLOSED: Self = Self {
        open: [0.0, 0.0],
        ..Self::OPEN
    };

    /// Whether drawing it would change anything.
    pub fn is_open(&self) -> bool {
        self.open[0] >= 1.0
            && self.open[1] >= 1.0
            && self.glow <= 0.0
            && self.dim <= 0.0
            && self.noise <= 0.0
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct EffectParams {
    curtain: [f32; 4],
    glow: [f32; 4],
    frame: [f32; 4],
    centre: [f32; 4],
}

#[derive(blade_macros::ShaderData)]
struct EffectData {
    params: EffectParams,
}

/// Draws a [`Curtain`] over a whole target.
pub struct EffectPass {
    pipeline: gpu::RenderPipeline,
}

impl EffectPass {
    pub fn new(context: &gpu::Context, color_format: gpu::TextureFormat) -> Self {
        let shader = context.create_shader(gpu::ShaderDesc {
            source: include_str!("shaders/effect.wgsl"),
            naga_module: None,
        });
        let layout = <EffectData as gpu::ShaderData>::layout();
        let pipeline = context.create_render_pipeline(gpu::RenderPipelineDesc {
            name: "effect",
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

    /// Draw `curtain` over a target of `target_size` pixels at `time`
    /// seconds; nothing when it is open. Its band is about `centre`, -1..1
    /// across the view, x right and y up: give each eye the same point in
    /// the world as it sees it, and the eyes see one band closing to one
    /// dot rather than two.
    pub fn draw(
        &self,
        pass: &mut gpu::RenderCommandEncoder,
        curtain: &Curtain,
        centre: [f32; 2],
        target_size: [u32; 2],
        time: f32,
        linear_target: bool,
    ) {
        if curtain.is_open() {
            return;
        }
        let c = curtain;
        let mut pc = pass.with(&self.pipeline);
        pc.bind(
            0,
            &EffectData {
                params: EffectParams {
                    curtain: [c.open[0], c.open[1], c.glow, c.dim],
                    glow: [c.glow_color[0], c.glow_color[1], c.glow_color[2], c.noise],
                    frame: [
                        target_size[0] as f32,
                        target_size[1] as f32,
                        time,
                        if linear_target { 1.0 } else { 0.0 },
                    ],
                    centre: [centre[0], centre[1], 0.0, 0.0],
                },
            },
        );
        pc.draw(0, 3, 0, 1);
    }

    pub fn destroy(mut self, context: &gpu::Context) {
        context.destroy_render_pipeline(&mut self.pipeline);
    }
}

/// One box outline: `rect` is `[min x, min y, max x, max y]` in normalised
/// image coordinates (y down), as perception reports them.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct BoxInstance {
    pub rect: [f32; 4],
    pub color: [f32; 4],
    /// Bracket arm length as a share of the box's shorter side; 0 draws the
    /// whole box. The rest is padding to a `vec4`.
    pub style: [f32; 4],
}

impl BoxInstance {
    /// A whole box around `rect`.
    pub fn new(rect: &crate::perception::Rect, color: [f32; 4]) -> Self {
        Self::brackets(rect, color, 0.0)
    }

    /// Corner brackets around `rect`, each arm `arm` of its shorter side
    /// long (and at least a few pixels); 0 draws the whole box.
    pub fn brackets(rect: &crate::perception::Rect, color: [f32; 4], arm: f32) -> Self {
        Self {
            rect: [rect.min[0], rect.min[1], rect.max[0], rect.max[1]],
            color,
            style: [arm, 0.0, 0.0, 0.0],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct BoxParams {
    placement: [[f32; 4]; 3],
    viewport: [f32; 4],
}

#[derive(blade_macros::ShaderData)]
struct BoxData {
    params: BoxParams,
    boxes: gpu::BufferPiece,
}

/// Draws box outlines in camera-image coordinates, with the same
/// [`Placement`] as [`GradePass`] so they sit on what the camera saw. A
/// debugging view until the HUD draws targets properly.
pub struct BoxPass {
    pipeline: gpu::RenderPipeline,
    buffer: gpu::Buffer,
    count: u32,
}

impl BoxPass {
    /// Boxes beyond this are not drawn.
    pub const CAPACITY: usize = 128;

    pub fn new(context: &gpu::Context, color_format: gpu::TextureFormat) -> Self {
        let shader = context.create_shader(gpu::ShaderDesc {
            source: include_str!("shaders/boxes.wgsl"),
            naga_module: None,
        });
        let layout = <BoxData as gpu::ShaderData>::layout();
        let pipeline = context.create_render_pipeline(gpu::RenderPipelineDesc {
            name: "boxes",
            data_layouts: &[&layout],
            vertex: shader.at("vs_main"),
            vertex_fetches: &[],
            primitive: gpu::PrimitiveState::default(),
            depth_stencil: None,
            fragment: Some(shader.at("fs_main")),
            color_targets: &[gpu::ColorTargetState {
                format: color_format,
                blend: Some(gpu::BlendState::ALPHA_BLENDING),
                write_mask: gpu::ColorWrites::ALL,
            }],
            multisample_state: gpu::MultisampleState::default(),
        });
        let buffer = context.create_buffer(gpu::BufferDesc {
            name: "boxes",
            size: (Self::CAPACITY * std::mem::size_of::<BoxInstance>()) as u64,
            memory: gpu::Memory::Shared,
        });
        Self {
            pipeline,
            buffer,
            count: 0,
        }
    }

    /// Replace the boxes. The buffer is shared with in-flight draws, so call
    /// only once the previous frame's submission has completed.
    pub fn set_boxes(&mut self, context: &gpu::Context, boxes: &[BoxInstance]) {
        let boxes = &boxes[..boxes.len().min(Self::CAPACITY)];
        let bytes: &[u8] = bytemuck::cast_slice(boxes);
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.buffer.data(), bytes.len());
        }
        context.sync_buffer(
            self.buffer.into(),
            bytes.len().max(1) as u64,
            gpu::BufferTarget::Data,
        );
        self.count = boxes.len() as u32;
    }

    pub fn draw(
        &self,
        pass: &mut gpu::RenderCommandEncoder,
        placement: Placement,
        target_size: [u32; 2],
        thickness: f32,
    ) {
        self.draw_range(pass, 0..self.count, placement, target_size, thickness);
    }

    /// Draw the boxes in `range` of those set, with a placement of their
    /// own: things at different depths, each placed at its own.
    pub fn draw_range(
        &self,
        pass: &mut gpu::RenderCommandEncoder,
        range: std::ops::Range<u32>,
        placement: Placement,
        target_size: [u32; 2],
        thickness: f32,
    ) {
        let range = range.start.min(self.count)..range.end.min(self.count);
        if range.is_empty() {
            return;
        }
        let mut pc = pass.with(&self.pipeline);
        pc.bind(
            0,
            &BoxData {
                params: BoxParams {
                    placement: placement.rows,
                    viewport: [
                        target_size[0] as f32,
                        target_size[1] as f32,
                        thickness,
                        range.start as f32,
                    ],
                },
                boxes: self.buffer.into(),
            },
        );
        // Four edges a box, two segments of six vertices an edge.
        pc.draw(0, 12, 0, range.len() as u32 * 4);
    }

    pub fn destroy(mut self, context: &gpu::Context) {
        context.destroy_render_pipeline(&mut self.pipeline);
        context.destroy_buffer(self.buffer);
    }
}

/// Grade one frame offscreen at its own resolution, draw `boxes` over it,
/// and read back RGBA8.
///
/// Headless and synchronous: for previews, tests and dataset tooling, never
/// for the display path.
pub fn render_graded(
    context: &gpu::Context,
    frame: &Frame,
    grade: &Grade,
    time: f32,
    boxes: &[BoxInstance],
) -> Vec<u8> {
    render_offscreen(context, frame, grade, time, boxes, &mut [])
}

/// Something drawn over the graded frame, such as the HUD, which records
/// work of its own before the frame's pass.
pub trait Overlay {
    /// Record anything that must precede the pass, such as rendering into
    /// an offscreen texture.
    fn prepare(&mut self, context: &gpu::Context, encoder: &mut gpu::CommandEncoder);
    /// Draw into the frame's pass, over the grade and boxes.
    fn draw(&self, pass: &mut gpu::RenderCommandEncoder, placement: Placement, linear_target: bool);
    /// The frame was submitted at `sync_point`.
    fn submitted(&mut self, sync_point: &gpu::SyncPoint);
}

/// [`render_graded`] with [`Overlay`]s drawn over it, in order.
pub fn render_offscreen(
    context: &gpu::Context,
    frame: &Frame,
    grade: &Grade,
    time: f32,
    boxes: &[BoxInstance],
    overlays: &mut [&mut dyn Overlay],
) -> Vec<u8> {
    let size = gpu::Extent {
        width: frame.width,
        height: frame.height,
        depth: 1,
    };
    let format = gpu::TextureFormat::Rgba8Unorm;
    let target = context.create_texture(gpu::TextureDesc {
        name: "offscreen",
        format,
        size,
        dimension: gpu::TextureDimension::D2,
        array_layer_count: 1,
        mip_level_count: 1,
        usage: gpu::TextureUsage::TARGET | gpu::TextureUsage::COPY,
        sample_count: 1,
        external: None,
    });
    let view = context.create_texture_view(
        target,
        gpu::TextureViewDesc {
            name: "offscreen",
            format,
            dimension: gpu::ViewDimension::D2,
            subresources: &Default::default(),
        },
    );
    let byte_count = (size.width * size.height * 4) as usize;
    let readback = context.create_buffer(gpu::BufferDesc {
        name: "offscreen-readback",
        size: byte_count as u64,
        memory: gpu::Memory::Shared,
    });

    let mut pass = GradePass::new(context, format, [frame.width, frame.height]);
    let mut box_pass = BoxPass::new(context, format);
    box_pass.set_boxes(context, boxes);
    let mut encoder = context.create_command_encoder(gpu::CommandEncoderDesc {
        name: "offscreen",
        buffer_count: 1,
        manual_barriers: false,
    });
    encoder.start();
    encoder.init_texture(target);
    pass.upload(context, &mut encoder, frame);
    for overlay in overlays.iter_mut() {
        overlay.prepare(context, &mut encoder);
    }
    {
        let mut rp = encoder.render(
            "grade",
            gpu::RenderTargetSet {
                colors: &[gpu::RenderTarget {
                    view,
                    init_op: gpu::InitOp::Clear(gpu::TextureColor::OpaqueBlack),
                    finish_op: gpu::FinishOp::Store,
                }],
                depth_stencil: None,
            },
        );
        pass.draw(&mut rp, grade, Placement::FULLSCREEN, time, false);
        // Lines scale with the image so they read the same at any size.
        let thickness = (size.width.max(size.height) as f32 / 400.0).max(1.0);
        box_pass.draw(
            &mut rp,
            Placement::FULLSCREEN,
            [size.width, size.height],
            thickness,
        );
        for overlay in overlays.iter() {
            overlay.draw(&mut rp, Placement::FULLSCREEN, false);
        }
    }
    {
        let mut transfer = encoder.transfer("readback");
        transfer.copy_texture_to_buffer(target.into(), readback.into(), size.width * 4, size);
    }
    let sync = context.submit(&mut encoder);
    for overlay in overlays.iter_mut() {
        overlay.submitted(&sync);
    }
    let finished = context.wait_for(&sync, 30_000).unwrap_or(false);
    let mut pixels = vec![0u8; byte_count];
    if finished {
        unsafe {
            std::ptr::copy_nonoverlapping(readback.data(), pixels.as_mut_ptr(), byte_count);
        }
    } else {
        log::error!("offscreen render timed out");
    }

    pass.destroy(context);
    box_pass.destroy(context);
    context.destroy_command_encoder(&mut encoder);
    context.destroy_buffer(readback);
    context.destroy_texture_view(view);
    context.destroy_texture(target);
    pixels
}

/// One wireframe frame as an [`Overlay`]: uploads `mask` and `depth`, then
/// draws them.
pub struct WireframeOverlay<'a> {
    pub pass: &'a mut WireframePass,
    pub mask: &'a crate::perception::dense::Mask,
    pub depth: &'a crate::perception::dense::DepthMap,
    /// A second field, drawn when the style spaces its lines.
    pub cross: Option<&'a crate::perception::dense::DepthMap>,
    pub style: WireframeStyle,
}

impl Overlay for WireframeOverlay<'_> {
    fn prepare(&mut self, context: &gpu::Context, encoder: &mut gpu::CommandEncoder) {
        self.pass
            .upload_fields(context, encoder, self.mask, self.depth, self.cross);
    }

    fn draw(
        &self,
        pass: &mut gpu::RenderCommandEncoder,
        placement: Placement,
        linear_target: bool,
    ) {
        self.pass.draw(pass, placement, &self.style, linear_target);
    }

    fn submitted(&mut self, _sync_point: &gpu::SyncPoint) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Apply a placement to a point of the quad's local space, divided
    /// through.
    fn apply(p: &Placement, local: [f32; 2]) -> [f32; 2] {
        let v = [local[0], local[1], 1.0];
        let row = |r: [f32; 4]| r[0] * v[0] + r[1] * v[1] + r[2] * v[2];
        let w = row(p.rows[2]);
        [row(p.rows[0]) / w, row(p.rows[1]) / w]
    }

    #[test]
    fn a_placement_within_puts_the_quad_over_its_rect() {
        let p = Placement {
            rows: [
                [0.8, 0.1, 0.0, 0.0],
                [0.0, 0.9, 0.1, 0.0],
                [0.1, 0.0, 1.0, 0.0],
            ],
        };
        let rect = [0.25, 0.5, 0.75, 1.0];
        let inner = p.within(rect);
        // The inner quad's corners land where the rect's corners do in the
        // outer quad: local x right, y up; the rect's v runs down.
        for (local, uv) in [([-1.0, 1.0], [0.25, 0.5]), ([1.0, -1.0], [0.75, 1.0])] {
            let outer = [2.0 * uv[0] - 1.0, 1.0 - 2.0 * uv[1]];
            let (a, b) = (apply(&inner, local), apply(&p, outer));
            assert!(
                (a[0] - b[0]).abs() < 1e-5 && (a[1] - b[1]).abs() < 1e-5,
                "{a:?} {b:?}"
            );
        }
    }

    #[test]
    fn a_shifted_placement_moves_everything_alike_after_projection() {
        // A projective placement: w varies over the quad.
        let p = Placement {
            rows: [
                [0.8, 0.1, 0.0, 0.0],
                [0.0, 0.9, 0.1, 0.0],
                [0.1, 0.0, 1.0, 0.0],
            ],
        };
        let shifted = p.shifted([0.2, -0.1]);
        for local in [[-1.0, -1.0], [1.0, 0.5], [0.3, 0.9]] {
            let (a, b) = (apply(&p, local), apply(&shifted, local));
            assert!(
                (b[0] - a[0] - 0.2).abs() < 1e-5 && (b[1] - a[1] + 0.1).abs() < 1e-5,
                "{a:?} {b:?}"
            );
        }
    }
}
