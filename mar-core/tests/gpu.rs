//! GPU tests. They need a Vulkan device; lavapipe is enough:
//!
//! ```text
//! cargo test -- --include-ignored
//! ```

use mar_core::frame::{Eye, Frame};
use mar_core::grade::Grade;

/// The WGSL grade and `Grade::map` must agree, or the passthrough colour map
/// and the self-rendered fallback would show two different looks.
#[test]
#[ignore = "requires a working GPU context"]
fn shader_grade_matches_reference() {
    let context = mar_core::init_context(None).expect("no GPU");
    // One row per luminance level, two pixels wide so that 4:2:0 is happy
    // and linear filtering at the texel centre returns the exact value.
    let (width, height) = (2u32, 256u32);
    let mut frame = Frame::new(width, height, Eye::Left);
    for (y, row) in frame.luma_mut().chunks_mut(width as usize).enumerate() {
        row.fill(y as u8);
    }
    let grade = Grade::default().tone_only();
    let pixels = mar_core::render::render_graded(&context, &frame, &grade, 0.0, &[]);

    let mut worst = 0.0f32;
    for y in 0..height as usize {
        let expected = grade.map(y as f32 / 255.0);
        let got = &pixels[y * width as usize * 4..][..3];
        for c in 0..3 {
            worst = worst.max((got[c] as f32 / 255.0 - expected[c]).abs());
        }
    }
    assert!(
        worst <= 1.5 / 255.0,
        "shader deviates from reference by {worst}"
    );
}

/// The GPU preprocessing must produce exactly what the CPU reference does,
/// on a frame with real chroma, for every input the detectors use:
/// YOLOX's letterboxed BGR Focus layout in both letterbox directions, and
/// D-FINE's stretched RGB in `0..=1`.
#[test]
#[ignore = "requires a working GPU context"]
fn preprocess_matches_reference() {
    use blade_graphics as gpu;
    use mar_core::perception::preprocess::{self, GpuPreprocess};
    use mar_core::perception::{dfine, yolox};

    let context = mar_core::init_context(None).expect("no GPU");
    let (width, height) = (320u32, 240u32);
    let rgb: Vec<u8> = (0..height)
        .flat_map(|y| {
            (0..width).flat_map(move |x| {
                [
                    (x * 255 / width) as u8,
                    (y * 255 / height) as u8,
                    ((x ^ y) & 0xff) as u8,
                ]
            })
        })
        .collect();
    let frame = Frame::from_rgb8(width, height, &rgb, Eye::Left);

    let specs = [
        yolox::Config::nano().at_input(416, 320).input_spec(),
        yolox::Config::nano().input_spec(),
        dfine::input_spec([640, 480]),
    ];
    for spec in specs {
        let mut expected = Vec::new();
        let cpu_fit = preprocess::preprocess(&frame, &spec, &mut expected);

        let output = context.create_buffer(gpu::BufferDesc {
            name: "preprocess-output",
            size: (spec.len() * 4) as u64,
            memory: gpu::Memory::Shared,
        });
        let mut pre = GpuPreprocess::new(&context);
        let gpu_fit = pre.run(&context, &frame, &spec, output.into());
        pre.destroy(&context);
        assert_eq!(gpu_fit, cpu_fit);
        let got: &[f32] =
            unsafe { std::slice::from_raw_parts(output.data() as *const f32, spec.len()) };
        let worst = got
            .iter()
            .zip(&expected)
            .map(|(g, e)| (g - e).abs())
            .fold(0.0f32, f32::max);
        context.destroy_buffer(output);
        // A twentieth of one 0..=255 step, in the spec's own units.
        let bound = 0.05 * spec.value_scale;
        assert!(
            worst < bound,
            "{spec:?}: GPU preprocessing deviates by {worst}"
        );
    }
}

/// Box outlines land on the image coordinates they were given.
#[test]
#[ignore = "requires a working GPU context"]
fn boxes_outline_their_rect() {
    use mar_core::perception::Rect;
    use mar_core::render::BoxInstance;

    let context = mar_core::init_context(None).expect("no GPU");
    // Black frame; at 800 px the offscreen helper draws 2 px lines.
    let frame = Frame::new(800, 800, Eye::Left);
    let rect = Rect::new(0.25, 0.25, 0.75, 0.75);
    let boxes = [BoxInstance::new(&rect, [1.0, 1.0, 1.0, 1.0])];
    let pixels = mar_core::render::render_graded(&context, &frame, &Grade::t1(), 0.0, &boxes);
    let at = |x: usize, y: usize| &pixels[(y * 800 + x) * 4..][..3];
    assert_eq!(at(200, 400), [255, 255, 255], "left edge");
    assert_eq!(at(400, 600), [255, 255, 255], "bottom edge");
    assert!(
        at(400, 400).iter().all(|&c| c < 10),
        "inside stays graded black"
    );
    assert!(
        at(100, 100).iter().all(|&c| c < 10),
        "outside stays graded black"
    );
}

/// Depth contours stay inside the mask and wrap the shape: a dome of depth
/// inside a disc mask draws rings, with gaps between them, an outline at
/// the disc's edge, and nothing outside it.
#[test]
#[ignore = "requires a working GPU context"]
fn wireframe_draws_contours_inside_the_mask() {
    use mar_core::perception::dense::{DepthMap, Mask};
    use mar_core::render::{WireframeOverlay, WireframePass, WireframeStyle};

    let context = mar_core::init_context(None).expect("no GPU");
    let (w, h) = (320u32, 320u32);
    let frame = Frame::new(w, h, Eye::Left);
    let inside = |u: f32, v: f32| (u - 0.5).powi(2) + (v - 0.5).powi(2) < 0.3f32.powi(2);
    // Mask and depth at their own, coarser resolutions, as models give them.
    let mut mask = Mask::new(80, 80);
    mask.paint(1, inside);
    let mut depth = DepthMap::new(40, 40);
    depth.fill(|u, v| {
        let r2 = (u - 0.5).powi(2) + (v - 0.5).powi(2);
        2.0 - (0.35f32.powi(2) - r2).max(0.0).sqrt()
    });
    let mut pass = WireframePass::new(&context, blade_graphics::TextureFormat::Rgba8Unorm);
    let mut overlay = WireframeOverlay {
        pass: &mut pass,
        mask: &mask,
        depth: &depth,
        cross: None,
        style: WireframeStyle {
            spacing: 0.02,
            ..Default::default()
        },
    };
    let pixels = mar_core::render::render_offscreen(
        &context,
        &frame,
        &Grade::t1(),
        0.0,
        &[],
        &mut [&mut overlay],
    );
    pass.destroy(&context);

    let (mut lit, mut dark, mut outside_lit, mut edge_lit) = (0, 0, 0, 0);
    for y in 0..h {
        for x in 0..w {
            let (u, v) = ((x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32);
            let value = pixels[((y * w + x) * 4) as usize];
            let r = ((u - 0.5).powi(2) + (v - 0.5).powi(2)).sqrt();
            if r > 0.32 {
                outside_lit += (value > 30) as u32;
            } else if r < 0.27 {
                lit += (value > 150) as u32;
                dark += (value < 40) as u32;
            } else if (0.295..0.30).contains(&r) {
                edge_lit += (value > 150) as u32;
            }
        }
    }
    assert_eq!(outside_lit, 0, "the wireframe leaks outside the mask");
    assert!(lit > 500, "no contour lines inside: {lit}");
    // Rings bunch up towards the dome's edge, so a fair share of the disc
    // is lit; a fill would light all of it.
    let lit_share = lit as f32 / (lit + dark) as f32;
    assert!(
        lit_share < 0.4,
        "contours should be lines, not a fill: {lit_share}"
    );
    assert!(edge_lit > 20, "no outline: {edge_lit}");
    // Separate rings: dark-to-lit crossings along the row through the centre.
    let row = h / 2;
    let at = |x: u32| pixels[((row * w + x) * 4) as usize];
    let crossings = (1..w).filter(|&x| at(x - 1) < 100 && at(x) >= 100).count();
    assert!(crossings >= 6, "too few rings crossed: {crossings}");
}

/// The environment depth resample reads both layers of a depth texture
/// onto its grid by nearest texel, turning the runtime's bottom-up rows
/// top-down. The Quest's is 16-bit; the shader reads any depth format
/// alike, and 32-bit float is the one every Blade has.
#[test]
#[ignore = "requires a working GPU context"]
fn environment_depth_resamples_both_layers() {
    use blade_graphics as gpu;
    use mar_core::perception::environment::{DepthView, GRID, Resample};
    use mar_core::projection::Pose;

    let context = mar_core::init_context(None).expect("no GPU");
    let (width, height) = (64u32, 48u32);
    // Each texel holds its own coordinates and layer, so any misplaced
    // read shows.
    let value = |x: u32, y: u32, layer: u32| (layer * 20000 + y * 300 + x * 3) as f32 / 65535.0;
    let format = gpu::TextureFormat::Depth32Float;
    let texture = context.create_texture(gpu::TextureDesc {
        name: "environment-depth",
        format,
        size: gpu::Extent {
            width,
            height,
            depth: 1,
        },
        dimension: gpu::TextureDimension::D2,
        array_layer_count: 2,
        mip_level_count: 1,
        usage: gpu::TextureUsage::COPY | gpu::TextureUsage::RESOURCE,
        sample_count: 1,
        external: None,
    });
    let view = context.create_texture_view(
        texture,
        gpu::TextureViewDesc {
            name: "environment-depth",
            format,
            dimension: gpu::ViewDimension::D2Array,
            subresources: &Default::default(),
        },
    );
    let layer_bytes = (width * height * 4) as u64;
    let staging = context.create_buffer(gpu::BufferDesc {
        name: "environment-depth-staging",
        size: 2 * layer_bytes,
        memory: gpu::Memory::Shared,
    });
    let texels: Vec<f32> = (0..2)
        .flat_map(|l| (0..height).flat_map(move |y| (0..width).map(move |x| value(x, y, l))))
        .collect();
    unsafe {
        std::ptr::copy_nonoverlapping(
            texels.as_ptr() as *const u8,
            staging.data(),
            texels.len() * 4,
        );
    }

    let mut encoder = context.create_command_encoder(gpu::CommandEncoderDesc {
        name: "environment-depth",
        buffer_count: 1,
        manual_barriers: false,
    });
    encoder.start();
    encoder.init_texture(texture);
    {
        let mut transfer = encoder.transfer("upload");
        for layer in 0..2 {
            transfer.copy_buffer_to_texture(
                staging.at(layer as u64 * layer_bytes),
                width * 4,
                gpu::TexturePiece {
                    texture,
                    mip_level: 0,
                    array_layer: layer,
                    origin: [0; 3],
                },
                gpu::Extent {
                    width,
                    height,
                    depth: 1,
                },
            );
        }
    }
    let view_of = DepthView {
        pose: Pose::IDENTITY,
        fov: [-0.5, 0.5, 0.5, -0.5],
    };
    let mut resample = Resample::new(&context);
    resample.record(&mut encoder, view, [view_of; 2], 0.1, f32::INFINITY);
    let sync = context.submit(&mut encoder);
    let _ = context.wait_for(&sync, !0);
    let depth = resample.read().expect("a recorded resample");
    assert!(resample.read().is_none(), "read twice");

    let [gw, gh] = GRID;
    let mut worst = 0.0f32;
    for layer in 0..2 {
        for gy in 0..gh {
            for gx in 0..gw {
                let x = ((gx as f32 + 0.5) * width as f32 / gw as f32) as u32;
                let y = ((gy as f32 + 0.5) * height as f32 / gh as f32) as u32;
                // Stored bottom row first, as the runtime does.
                let expected = value(x, height - 1 - y, layer);
                let got = depth.raw[((layer * gh + gy) * gw + gx) as usize];
                worst = worst.max((got - expected).abs());
            }
        }
    }
    resample.destroy(&context);
    context.destroy_command_encoder(&mut encoder);
    context.destroy_buffer(staging);
    context.destroy_texture_view(view);
    context.destroy_texture(texture);
    assert!(worst < 1e-6, "resampled depth deviates by {worst}");
}

/// An object's mesh, drawn for an eye in the world: both families of slices
/// inside its outline, the outline itself, and nothing beyond it.
#[test]
#[ignore = "requires a working GPU context"]
fn mesh_draws_a_world_grid_inside_its_outline() {
    use mar_core::perception::dense::{DepthMap, Mask};
    use mar_core::perception::slices;
    use mar_core::projection::{CameraModel, Pose};
    use mar_core::render::{MeshPass, MeshStyle, Overlay, Placement};

    struct MeshOverlay<'a> {
        pass: &'a mut MeshPass,
        vertices: Vec<[f32; 4]>,
        style: MeshStyle,
    }
    impl Overlay for MeshOverlay<'_> {
        fn prepare(
            &mut self,
            context: &blade_graphics::Context,
            _: &mut blade_graphics::CommandEncoder,
        ) {
            self.pass
                .upload(context, &self.vertices, self.style, 0.0, MeshPass::FADE);
        }
        fn draw(
            &self,
            pass: &mut blade_graphics::RenderCommandEncoder,
            _: Placement,
            linear_target: bool,
        ) {
            // An eye at the origin looking down -z, 90 degrees square, well
            // after the fade.
            let fov = [
                -45f32.to_radians(),
                45f32.to_radians(),
                45f32.to_radians(),
                -45f32.to_radians(),
            ];
            self.pass
                .draw(pass, &Pose::IDENTITY, fov, 1.0, linear_target);
        }
        fn submitted(&mut self, _: &blade_graphics::SyncPoint) {}
    }

    let context = mar_core::init_context(None).expect("no GPU");
    let (w, h) = (256u32, 256u32);
    let frame = Frame::new(w, h, Eye::Left);
    // A disc 2 m ahead, seen by a camera at the eye.
    let camera = CameraModel {
        focal: [64.0, 64.0],
        principal: [64.0, 64.0],
        size: [128, 128],
        orientation: [1.0, 0.0, 0.0, 0.0],
        position: [0.0; 3],
    };
    let inside = |u: f32, v: f32| (u - 0.5).powi(2) + (v - 0.5).powi(2) < 0.3f32.powi(2);
    let mut mask = Mask::new(64, 64);
    mask.paint(1, inside);
    let relative = DepthMap::new(64, 64);
    let vertices = slices::mesh(
        &camera,
        &Pose::IDENTITY,
        &relative,
        |_| Some(2.0),
        2.0,
        &mask,
        1,
        1,
    );
    let mut pass = MeshPass::new(&context, blade_graphics::TextureFormat::Rgba8Unorm);
    let mut overlay = MeshOverlay {
        pass: &mut pass,
        vertices,
        style: MeshStyle {
            // Half a spacing off the disc's depth: on one of the grid's
            // planes across the view, all of it would be one line.
            anchor: [0.0, 0.0, -2.125],
            right: [1.0, 0.0, 0.0],
            spacing: 0.25,
            fill: 0.0,
            ..MeshStyle::default()
        },
    };
    let pixels = mar_core::render::render_offscreen(
        &context,
        &frame,
        &Grade::t1(),
        0.0,
        &[],
        &mut [&mut overlay],
    );
    pass.destroy(&context);

    let at = |x: u32, y: u32| pixels[((y * w + x) * 4) as usize];
    // The disc spans the middle 60% of the view (the eye and camera have
    // the same 90 degree frustum); nothing lit beyond it.
    let mut outside_lit = 0;
    for y in 0..h {
        for x in 0..w {
            let (u, v) = ((x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32);
            if (u - 0.5).powi(2) + (v - 0.5).powi(2) > 0.33f32.powi(2) {
                outside_lit += (at(x, y) > 30) as u32;
            }
        }
    }
    assert_eq!(outside_lit, 0, "the mesh draws beyond its outline");
    // Vertical slices crossed along the middle row, horizontal ones along
    // the middle column: a 0.25 m grid over a disc 2.4 m across at 2 m.
    let crossings = |values: Vec<u8>| {
        values
            .windows(2)
            .filter(|p| p[0] < 100 && p[1] >= 100)
            .count()
    };
    // Off the middle: the middle row lies along the slice through the
    // anchor's height.
    let row = crossings((0..w).map(|x| at(x, h / 2 + 3)).collect());
    let column = crossings((0..h).map(|y| at(w / 2 + 3, y)).collect());
    assert!(row >= 6, "too few vertical slices: {row}");
    assert!(column >= 6, "too few horizontal slices: {column}");
}

/// Brackets draw a box's corners and leave the middles of its edges; a
/// range of the boxes draws only those, with its own placement.
#[test]
#[ignore = "requires a working GPU context"]
fn brackets_draw_corners_and_ranges_draw_their_own() {
    use mar_core::perception::Rect;
    use mar_core::render::{BoxInstance, BoxPass, Overlay, Placement};

    let context = mar_core::init_context(None).expect("no GPU");
    let frame = Frame::new(800, 800, Eye::Left);
    let white = [1.0; 4];
    // Arms a quarter of the 400 px side: 100 px.
    let brackets = [BoxInstance::brackets(
        &Rect::new(0.25, 0.25, 0.75, 0.75),
        white,
        0.25,
    )];
    let pixels = mar_core::render::render_graded(&context, &frame, &Grade::t1(), 0.0, &brackets);
    let at = |pixels: &[u8], x: usize, y: usize| pixels[(y * 800 + x) * 4];
    assert_eq!(at(&pixels, 250, 200), 255, "top edge by its left corner");
    assert_eq!(at(&pixels, 200, 250), 255, "left edge by its top corner");
    assert_eq!(
        at(&pixels, 600, 550),
        255,
        "right edge by its bottom corner"
    );
    assert!(
        at(&pixels, 400, 200) < 10,
        "the top edge's middle is left out"
    );
    assert!(
        at(&pixels, 200, 400) < 10,
        "the left edge's middle is left out"
    );

    struct Second<'a>(&'a mut BoxPass);
    impl Overlay for Second<'_> {
        fn prepare(
            &mut self,
            context: &blade_graphics::Context,
            _: &mut blade_graphics::CommandEncoder,
        ) {
            let boxes = [
                BoxInstance::new(&Rect::new(0.1, 0.1, 0.3, 0.3), [1.0; 4]),
                BoxInstance::new(&Rect::new(0.6, 0.6, 0.9, 0.9), [1.0; 4]),
            ];
            self.0.set_boxes(context, &boxes);
        }
        fn draw(&self, pass: &mut blade_graphics::RenderCommandEncoder, _: Placement, _: bool) {
            self.0
                .draw_range(pass, 1..2, Placement::FULLSCREEN, [800, 800], 2.0);
        }
        fn submitted(&mut self, _: &blade_graphics::SyncPoint) {}
    }
    let mut pass = BoxPass::new(&context, blade_graphics::TextureFormat::Rgba8Unorm);
    let pixels = mar_core::render::render_offscreen(
        &context,
        &frame,
        &Grade::t1(),
        0.0,
        &[],
        &mut [&mut Second(&mut pass)],
    );
    pass.destroy(&context);
    assert!(
        at(&pixels, 80, 160) < 10,
        "the first box is not in the range"
    );
    assert_eq!(at(&pixels, 480, 600), 255, "the second box is");
}

/// The curtain hides the view when closed, and as a thin open band lights
/// a line across the middle and keeps the rest black. Closing about a
/// point off the middle, it closes there.
#[test]
#[ignore = "requires a working GPU context"]
fn the_curtain_closes_to_black_and_opens_from_a_line() {
    use mar_core::render::{Curtain, EffectPass, Overlay, Placement};

    struct Over<'a>(&'a EffectPass, Curtain, [f32; 2]);
    impl Overlay for Over<'_> {
        fn prepare(&mut self, _: &blade_graphics::Context, _: &mut blade_graphics::CommandEncoder) {
        }
        fn draw(
            &self,
            pass: &mut blade_graphics::RenderCommandEncoder,
            _: Placement,
            linear: bool,
        ) {
            self.0.draw(pass, &self.1, self.2, [200, 200], 0.0, linear);
        }
        fn submitted(&mut self, _: &blade_graphics::SyncPoint) {}
    }

    let context = mar_core::init_context(None).expect("no GPU");
    // A grey frame: the T1 grade shows it as a mid red, never black.
    let mut frame = Frame::new(200, 200, Eye::Left);
    frame.luma_mut().fill(150);
    let pass = EffectPass::new(&context, blade_graphics::TextureFormat::Rgba8Unorm);
    let render_about = |curtain: Curtain, centre: [f32; 2]| {
        mar_core::render::render_offscreen(
            &context,
            &frame,
            &Grade::t1(),
            0.0,
            &[],
            &mut [&mut Over(&pass, curtain, centre)],
        )
    };
    let render = |curtain: Curtain| render_about(curtain, [0.0, 0.0]);
    let red = |pixels: &[u8], x: usize, y: usize| pixels[(y * 200 + x) * 4];
    let open = render(Curtain::OPEN);
    assert!(red(&open, 100, 30) > 40, "the open curtain hides the frame");
    let closed = render(Curtain::CLOSED);
    assert!(
        closed.chunks(4).all(|p| p[..3].iter().all(|&c| c < 3)),
        "light through a closed curtain"
    );
    let line = render(Curtain {
        open: [1.0, 0.005],
        glow: 1.0,
        ..Curtain::CLOSED
    });
    assert!(
        line[(100 * 200 + 100) * 4 + 1] > 200,
        "no line across the middle"
    );
    assert!(red(&line, 100, 30) < 3, "light above the line");
    // About a point right of and above the middle: a short line through it
    // lights there, and not the middle.
    let dot = render_about(
        Curtain {
            open: [0.05, 0.005],
            glow: 1.0,
            ..Curtain::CLOSED
        },
        [0.5, 0.5],
    );
    let green = |pixels: &[u8], x: usize, y: usize| pixels[(y * 200 + x) * 4 + 1];
    assert!(green(&dot, 150, 50) > 200, "no dot at the point");
    assert!(green(&dot, 100, 100) < 3, "light at the middle");
    // A band about that point dims all of the view, the far corner too.
    let dimmed = render_about(
        Curtain {
            dim: 0.5,
            ..Curtain::OPEN
        },
        [0.5, 0.5],
    );
    assert!(red(&dimmed, 2, 197) > 10, "the far corner is black");
    pass.destroy(&context);
}

/// An inset shows its crop of the image over its quad and nothing outside
/// it, and a mosaic shows it in flat blocks.
#[test]
#[ignore = "requires a working GPU context"]
fn an_inset_draws_its_crop_in_its_quad_only() {
    use mar_core::render::{GradePass, Overlay, Placement};

    // The grade without grain, vignette or scanlines, which vary from
    // pixel to pixel.
    fn plain() -> Grade {
        let mut grade = Grade::t1();
        grade.grain = 0.0;
        grade.vignette = 0.0;
        grade.scanline_depth = 0.0;
        grade
    }

    struct Inset<'a> {
        pass: &'a mut GradePass,
        frame: &'a Frame,
        rect: [f32; 4],
        mosaic: [f32; 2],
    }
    impl Overlay for Inset<'_> {
        fn prepare(
            &mut self,
            context: &blade_graphics::Context,
            encoder: &mut blade_graphics::CommandEncoder,
        ) {
            self.pass.upload(context, encoder, self.frame);
        }
        fn draw(
            &self,
            pass: &mut blade_graphics::RenderCommandEncoder,
            _: Placement,
            linear: bool,
        ) {
            let quad = Placement::FULLSCREEN.within([0.25, 0.25, 0.75, 0.75]);
            self.pass
                .draw_inset(pass, &plain(), quad, self.rect, self.mosaic, 0.0, linear);
        }
        fn submitted(&mut self, _: &blade_graphics::SyncPoint) {}
    }

    let context = mar_core::init_context(None).expect("no GPU");
    let w = 200u32;
    // Bright on the left half, dark on the right; a gradient down the
    // left for the mosaic.
    let mut frame = Frame::new(w, w, Eye::Left);
    for y in 0..w {
        for x in 0..w {
            frame.luma_mut()[(y * w + x) as usize] = if x < w / 2 {
                120 + (y * 120 / w) as u8
            } else {
                10
            };
        }
    }
    let format = blade_graphics::TextureFormat::Rgba8Unorm;
    let mut pass = GradePass::new(&context, format, [w, w]);
    let mut render = |rect: [f32; 4], mosaic: [f32; 2]| {
        let mut inset = Inset {
            pass: &mut pass,
            frame: &frame,
            rect,
            mosaic,
        };
        mar_core::render::render_offscreen(&context, &frame, &plain(), 0.0, &[], &mut [&mut inset])
    };
    let red = |pixels: &[u8], x: u32, y: u32| pixels[((y * w + x) * 4) as usize];
    // The dark half, inset over the middle.
    let dark = render([0.5, 0.0, 1.0, 1.0], [0.0, 0.0]);
    assert!(
        red(&dark, 60, 100) < 40,
        "the inset shows the dark half: {}",
        red(&dark, 60, 100)
    );
    assert!(
        red(&dark, 20, 100) > 100,
        "outside the inset, the frame as it was"
    );
    // The bright half in 2x2 blocks: flat within each.
    let blocks = render([0.0, 0.0, 0.5, 1.0], [2.0, 2.0]);
    assert!(red(&blocks, 60, 60) > 100);
    assert_eq!(red(&blocks, 60, 60), red(&blocks, 90, 90), "one block");
    assert_ne!(
        red(&blocks, 60, 60),
        red(&blocks, 60, 140),
        "two blocks down a gradient"
    );
    pass.destroy(&context);
}
