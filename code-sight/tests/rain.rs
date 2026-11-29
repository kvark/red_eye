//! The code on the GPU. It needs a Vulkan device; lavapipe is enough:
//!
//! ```text
//! cargo test -p code-sight -- --include-ignored
//! ```

use blade_graphics as gpu;
use code_sight::rain::{RainPass, Style};
use mar_core::frame::{Eye, Frame};
use mar_core::grade::Grade;
use mar_core::render::{GradePass, Overlay, Placement};

/// The rain over a frame, as the app draws it: the frame uploaded for the
/// code to read, then the code over the whole image.
pub struct Rain<'a> {
    pub pass: &'a RainPass,
    pub camera: &'a mut GradePass,
    pub frame: &'a Frame,
    pub style: Style,
    pub time: f32,
}

impl Overlay for Rain<'_> {
    fn prepare(&mut self, context: &gpu::Context, encoder: &mut gpu::CommandEncoder) {
        self.camera.upload(context, encoder, self.frame);
    }
    fn draw(&self, pass: &mut gpu::RenderCommandEncoder, placement: Placement, linear: bool) {
        let size = [self.frame.width, self.frame.height];
        let luma = self.camera.luma();
        self.pass
            .draw(pass, luma, placement, size, &self.style, self.time, linear);
    }
    fn submitted(&mut self, _: &gpu::SyncPoint) {}
}

/// Code is green, and shows the scene: more of it lights up along a bright
/// square's edges than over the flat dark around it.
#[test]
#[ignore = "requires a working GPU context"]
fn the_code_is_green_and_follows_the_scene() {
    let context = mar_core::init_context(None).expect("no GPU");
    let (w, h) = (440u32, 330u32);
    let mut frame = Frame::new(w, h, Eye::Left);
    // A bright square in the middle third of a dark frame.
    for y in h / 3..2 * h / 3 {
        for x in w / 3..2 * w / 3 {
            frame.luma_mut()[(y * w + x) as usize] = 230;
        }
    }
    let format = gpu::TextureFormat::Rgba8Unorm;
    let pass = RainPass::new(&context, format);
    let mut camera = GradePass::new(&context, format, [w, h]);
    // A black grade under the code, so only the code lights anything.
    let mut black = Grade::t1();
    black.lift = 0.0;
    black.black = 1.0;
    black.white = 1.0;
    let (mut edge_lit, mut flat_lit, mut edge_n, mut flat_n) = (0u32, 0u32, 0u32, 0u32);
    for time in [0.3f32, 1.1, 2.7, 4.2] {
        let mut overlay = Rain {
            pass: &pass,
            camera: &mut camera,
            frame: &frame,
            style: Style {
                columns: 40,
                ..Style::default()
            },
            time,
        };
        let pixels = mar_core::render::render_offscreen(
            &context,
            &frame,
            &black,
            0.0,
            &[],
            &mut [&mut overlay],
        );
        for y in 0..h {
            for x in 0..w {
                let p = &pixels[((y * w + x) * 4) as usize..][..3];
                let lit = p[1] > 60;
                if lit {
                    assert!(p[1] >= p[0] && p[1] >= p[2], "not green: {p:?}");
                }
                // Within a cell of the square's left or right edge, or
                // well away from it in the dark.
                let near = |v: u32, at: u32, reach: u32| v.abs_diff(at) < reach;
                let cell = w / 40 + 1;
                let on_edge = (near(x, w / 3, cell) || near(x, 2 * w / 3, cell))
                    && (h / 3..2 * h / 3).contains(&y);
                let flat = x < w / 6 || x > 5 * w / 6;
                if on_edge {
                    edge_n += 1;
                    edge_lit += lit as u32;
                } else if flat {
                    flat_n += 1;
                    flat_lit += lit as u32;
                }
            }
        }
    }
    let (edge, flat) = (
        edge_lit as f32 / edge_n as f32,
        flat_lit as f32 / flat_n as f32,
    );
    assert!(edge > 0.05, "too little code on the edges: {edge}");
    assert!(
        edge > 3.0 * flat,
        "the scene does not show: edges {edge}, flat {flat}"
    );
    camera.destroy(&context);
    pass.destroy(&context);
}

/// The code on a surface: drawn on a plane two metres ahead where the
/// headset sensed it, and nowhere it sensed nothing; each eye from its own
/// grid.
#[test]
#[ignore = "requires a working GPU context"]
fn the_code_lies_on_sensed_surfaces() {
    use code_sight::surface::SurfacePass;
    use mar_core::projection::{CameraModel, Pose};

    struct Surface<'a> {
        pass: &'a mut SurfacePass,
        camera: &'a mut GradePass,
        frame: &'a Frame,
        model: CameraModel,
        points: Vec<[f32; 4]>,
        size: [u32; 2],
        index: usize,
        time: f32,
    }
    impl Overlay for Surface<'_> {
        fn prepare(&mut self, context: &gpu::Context, encoder: &mut gpu::CommandEncoder) {
            self.camera.upload(context, encoder, self.frame);
            self.pass.upload(context, &self.points, self.size);
        }
        fn draw(&self, pass: &mut gpu::RenderCommandEncoder, _: Placement, linear: bool) {
            let quarter = std::f32::consts::FRAC_PI_4;
            let image = self.model.image_from_world(&Pose::IDENTITY);
            let size = [self.frame.width, self.frame.height];
            let style = Style {
                columns: 40,
                ..Style::default()
            };
            self.pass.draw(
                pass,
                self.camera.luma(),
                self.index,
                &Pose::IDENTITY,
                [-quarter, quarter, quarter, -quarter],
                image,
                size,
                &style,
                self.time,
                linear,
            );
        }
        fn submitted(&mut self, _: &gpu::SyncPoint) {}
    }

    let context = mar_core::init_context(None).expect("no GPU");
    let (w, h) = (320u32, 320u32);
    let mut frame = Frame::new(w, h, Eye::Left);
    frame.luma_mut().fill(200);
    // The eye and the camera at the head, 90 degrees across, looking ahead.
    let model = CameraModel {
        focal: [w as f32 / 2.0; 2],
        principal: [w as f32 / 2.0; 2],
        size: [w, h],
        orientation: [1.0, 0.0, 0.0, 0.0],
        position: [0.0; 3],
    };
    // A plane 2 m ahead, 6 m across. The left eye's grid has it sensed left
    // of x = 1 m only, three quarters of the way across the view; the
    // right eye's, right of x = -1 m only.
    let size = [32u32, 32];
    let plane = |sensed: fn(f32) -> bool| {
        (0..size[1])
            .flat_map(|j| (0..size[0]).map(move |i| (i, j)))
            .map(move |(i, j)| {
                let x = -3.0 + 6.0 * i as f32 / 31.0;
                let y = 3.0 - 6.0 * j as f32 / 31.0;
                if sensed(x) {
                    [x, y, -2.0, 2.0]
                } else {
                    [0.0; 4]
                }
            })
            .collect::<Vec<_>>()
    };
    let mut points = plane(|x| x <= 1.0);
    points.extend(plane(|x| x >= -1.0));
    let format = gpu::TextureFormat::Rgba8Unorm;
    let mut pass = SurfacePass::new(&context, format);
    let mut camera = GradePass::new(&context, format, [w, h]);
    let mut black = Grade::t1();
    black.lift = 0.0;
    black.black = 1.0;
    black.white = 1.0;
    for index in [0, 1] {
        let (mut sensed, mut unsensed) = (0u32, 0u32);
        for time in [0.3f32, 1.7, 3.1] {
            let mut overlay = Surface {
                pass: &mut pass,
                camera: &mut camera,
                frame: &frame,
                model,
                points: points.clone(),
                size,
                index,
                time,
            };
            let pixels = mar_core::render::render_offscreen(
                &context,
                &frame,
                &black,
                0.0,
                &[],
                &mut [&mut overlay],
            );
            for y in 0..h {
                for x in 0..w {
                    let p = &pixels[((y * w + x) * 4) as usize..][..3];
                    let lit = p[1] > 60;
                    if lit {
                        assert!(p[1] >= p[0] && p[1] >= p[2], "not green: {p:?}");
                    }
                    // Mirrored for the right eye.
                    let x = if index == 0 { x } else { w - 1 - x };
                    if x < w * 6 / 10 {
                        sensed += lit as u32;
                    } else if x > w * 8 / 10 {
                        unsensed += lit as u32;
                    }
                }
            }
        }
        assert!(sensed > 1000, "eye {index}: too little code: {sensed}");
        assert_eq!(unsensed, 0, "eye {index}: code where nothing was sensed");
    }
    camera.destroy(&context);
    pass.destroy(&context);
}
