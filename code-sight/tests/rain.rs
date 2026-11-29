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
                &Pose::IDENTITY,
                &self.model,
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

/// A wall `depth` metres ahead of the origin, facing it, as the headset's
/// depth would give it: a grid of points wide enough to fill a 90 degree
/// view from near the origin.
fn wall(depth: f32) -> (Vec<[f32; 4]>, [u32; 2]) {
    let size = [48u32, 48];
    let reach = 1.5 * depth;
    let points = (0..size[1])
        .flat_map(|j| (0..size[0]).map(move |i| (i, j)))
        .map(|(i, j)| {
            let x = -reach + 2.0 * reach * i as f32 / 47.0;
            let y = reach - 2.0 * reach * j as f32 / 47.0;
            [x, y, -depth, depth]
        })
        .collect();
    (points, size)
}

/// The code on a wall `depth` metres ahead, seen by an eye and a camera at
/// `head` looking down -z, 90 degrees across, at `time`: the green channel.
fn render_wall(depth: f32, head: mar_core::projection::Pose, time: f32) -> (Vec<u8>, u32) {
    use code_sight::surface::SurfacePass;
    use mar_core::projection::{CameraModel, Pose};

    struct Wall<'a> {
        pass: &'a mut SurfacePass,
        camera: &'a mut GradePass,
        frame: &'a Frame,
        model: CameraModel,
        points: Vec<[f32; 4]>,
        size: [u32; 2],
        head: Pose,
        time: f32,
    }
    impl Overlay for Wall<'_> {
        fn prepare(&mut self, context: &gpu::Context, encoder: &mut gpu::CommandEncoder) {
            self.camera.upload(context, encoder, self.frame);
            self.pass.upload(context, &self.points, self.size);
        }
        fn draw(&self, pass: &mut gpu::RenderCommandEncoder, _: Placement, linear: bool) {
            let quarter = std::f32::consts::FRAC_PI_4;
            let style = Style {
                columns: 40,
                ..Style::default()
            };
            let fov = [-quarter, quarter, quarter, -quarter];
            self.pass.draw(
                pass,
                self.camera.luma(),
                0,
                &self.head,
                fov,
                &self.head,
                &self.model,
                &style,
                self.time,
                linear,
            );
        }
        fn submitted(&mut self, _: &gpu::SyncPoint) {}
    }

    let context = mar_core::init_context(None).expect("no GPU");
    let w = 320u32;
    let mut frame = Frame::new(w, w, Eye::Left);
    frame.luma_mut().fill(200);
    let model = CameraModel {
        focal: [w as f32 / 2.0; 2],
        principal: [w as f32 / 2.0; 2],
        size: [w, w],
        orientation: [1.0, 0.0, 0.0, 0.0],
        position: [0.0; 3],
    };
    let format = gpu::TextureFormat::Rgba8Unorm;
    let mut pass = SurfacePass::new(&context, format);
    let mut camera = GradePass::new(&context, format, [w, w]);
    let mut black = Grade::t1();
    black.lift = 0.0;
    black.black = 1.0;
    black.white = 1.0;
    let (points, size) = wall(depth);
    let mut overlay = Wall {
        pass: &mut pass,
        camera: &mut camera,
        frame: &frame,
        model,
        points,
        size,
        head,
        time,
    };
    let pixels =
        mar_core::render::render_offscreen(&context, &frame, &black, 0.0, &[], &mut [&mut overlay]);
    camera.destroy(&context);
    pass.destroy(&context);
    (pixels.chunks(4).map(|p| p[1]).collect(), w)
}

/// The glyphs are fixed to the surface: moving the head sideways moves the
/// code on screen by the wall's parallax, not with the head.
#[test]
#[ignore = "requires a working GPU context"]
fn the_code_holds_still_on_the_surface_as_the_head_moves() {
    use mar_core::projection::Pose;
    let (before, w) = render_wall(2.0, Pose::IDENTITY, 1.3);
    // Five centimetres to the right: a wall 2 m off moves 4 px left on a
    // 320 px, 90 degree view.
    let moved = Pose {
        position: [0.05, 0.0, 0.0],
        ..Pose::IDENTITY
    };
    let (after, _) = render_wall(2.0, moved, 1.3);
    let difference = |shift: i32| {
        let mut sum = 0u64;
        for y in 40..w as i32 - 40 {
            for x in 40..w as i32 - 40 {
                let a = before[(y * w as i32 + x) as usize] as i64;
                let b = after[(y * w as i32 + x - shift) as usize] as i64;
                sum += (a - b).unsigned_abs();
            }
        }
        sum
    };
    let (still, parallax) = (difference(0), difference(4));
    assert!(
        before.iter().filter(|&&g| g > 60).count() > 500,
        "no code drawn"
    );
    assert!(
        parallax * 3 < still,
        "the code moved with the head: {parallax} vs {still}"
    );
}

/// Near or far, the code keeps about one density on screen: a wall at 1 m
/// and one at 4 m differ by no more than one step of cell sizes, where
/// paint fixed in size would differ fourfold.
#[test]
#[ignore = "requires a working GPU context"]
fn the_code_keeps_its_density_on_screen() {
    use mar_core::projection::Pose;
    // How finely the code alternates along rows: lit-unlit changes per
    // lit pixel, over a few moments.
    let fineness = |depth: f32| {
        let (mut changes, mut lit) = (0u32, 0u32);
        for time in [0.4f32, 1.9, 3.3, 4.8] {
            let (green, w) = render_wall(depth, Pose::IDENTITY, time);
            for row in green.chunks(w as usize) {
                for pair in row.windows(2) {
                    changes += ((pair[0] > 60) != (pair[1] > 60)) as u32;
                }
                lit += row.iter().filter(|&&g| g > 60).count() as u32;
            }
        }
        changes as f32 / lit.max(1) as f32
    };
    let (near, far) = (fineness(1.0), fineness(4.0));
    let ratio = near / far;
    assert!((0.5..=2.0).contains(&ratio), "near {near}, far {far}");
}
