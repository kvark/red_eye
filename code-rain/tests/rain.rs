//! The code on the GPU. It needs a Vulkan device; lavapipe is enough:
//!
//! ```text
//! cargo test -p code-rain -- --include-ignored
//! ```

use blade_graphics as gpu;
use code_rain::objects::Mark;
use code_rain::rain::{RainPass, Style};
use code_rain::surface::SurfacePass;
use mar_core::frame::{Eye, Frame};
use mar_core::grade::Grade;
use mar_core::perception::environment::{DepthView, EnvironmentDepth};
use mar_core::projection::{CameraModel, Pose};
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

/// A grade that shows the frame as black, so only the code lights anything.
fn black() -> Grade {
    let mut black = Grade::t1();
    black.lift = 0.0;
    black.black = 1.0;
    black.white = 1.0;
    black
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
    let black = black();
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

/// The headset's depth for both eyes from the origin, looking down -z, 90
/// degrees across: in layer `l` at `u, v` (across and down the image), the
/// distance ahead `distance(l, u, v)` gives, or nothing sensed.
fn depth_image(distance: impl Fn(usize, f32, f32) -> Option<f32>) -> EnvironmentDepth {
    let quarter = std::f32::consts::FRAC_PI_4;
    let view = DepthView {
        pose: Pose::IDENTITY,
        fov: [-quarter, quarter, quarter, -quarter],
    };
    let (w, h) = (64usize, 64usize);
    let raw = (0..2 * w * h)
        .map(|i| {
            let (layer, y, x) = (i / (w * h), i / w % h, i % w);
            let u = (x as f32 + 0.5) / w as f32;
            let v = (y as f32 + 0.5) / h as f32;
            // Stored as an OpenGL depth buffer with near 0.1 and no far
            // plane.
            distance(layer, u, v).map_or(1.0, |z| 1.0 - 0.1 / z)
        })
        .collect();
    EnvironmentDepth {
        size: [w as u32, h as u32],
        raw,
        views: [view; 2],
        near: 0.1,
        far: f32::INFINITY,
    }
}

/// A wall `distance` metres ahead of the origin, facing it, sensed in
/// layer `l` only where `sensed(l, u)` says, `u` across the image.
fn wall_depth(distance: f32, sensed: impl Fn(usize, f32) -> bool) -> EnvironmentDepth {
    depth_image(|layer, u, _| sensed(layer, u).then_some(distance))
}

/// The surfaces' code as the app draws it for one eye.
struct Surfaces<'a> {
    pass: &'a mut SurfacePass,
    camera: &'a mut GradePass,
    frame: &'a Frame,
    model: CameraModel,
    depth: &'a EnvironmentDepth,
    marks: &'a [Mark],
    index: usize,
    head: Pose,
    /// Where the head was when the camera took `frame`.
    captured: Pose,
    time: f32,
}

impl Overlay for Surfaces<'_> {
    fn prepare(&mut self, context: &gpu::Context, encoder: &mut gpu::CommandEncoder) {
        self.camera.upload(context, encoder, self.frame);
        self.pass.upload(context, self.depth);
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
            self.index,
            &self.head,
            fov,
            &self.head,
            &self.model,
            &self.captured,
            self.marks,
            &self.head,
            &style,
            self.time,
            linear,
        );
    }
    fn submitted(&mut self, _: &gpu::SyncPoint) {}
}

/// The code on the surfaces of `depth`, seen by eye `index` and a camera,
/// both at `head` looking down -z, 90 degrees across, at `time`, over an
/// even grey scene: the rendered pixels and their width.
fn render_surfaces(
    depth: &EnvironmentDepth,
    index: usize,
    head: Pose,
    time: f32,
) -> (Vec<u8>, u32) {
    render_marked(depth, &[], index, head, time)
}

/// [`render_surfaces`] with objects marked.
fn render_marked(
    depth: &EnvironmentDepth,
    marks: &[Mark],
    index: usize,
    head: Pose,
    time: f32,
) -> (Vec<u8>, u32) {
    render_scene(depth, marks, index, head, head, |_, _| 200, time)
}

/// [`render_marked`] over a scene of `luma(x, y)` the camera took with the
/// head at `captured`, the eye at `head`.
fn render_scene(
    depth: &EnvironmentDepth,
    marks: &[Mark],
    index: usize,
    head: Pose,
    captured: Pose,
    luma: impl Fn(u32, u32) -> u8,
    time: f32,
) -> (Vec<u8>, u32) {
    let context = mar_core::init_context(None).expect("no GPU");
    let w = 320u32;
    let mut frame = Frame::new(w, w, Eye::Left);
    for (i, value) in frame.luma_mut().iter_mut().enumerate() {
        *value = luma(i as u32 % w, i as u32 / w);
    }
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
    let mut overlay = Surfaces {
        pass: &mut pass,
        camera: &mut camera,
        frame: &frame,
        model,
        depth,
        marks,
        index,
        head,
        captured,
        time,
    };
    let pixels = mar_core::render::render_offscreen(
        &context,
        &frame,
        &black(),
        0.0,
        &[],
        &mut [&mut overlay],
    );
    camera.destroy(&context);
    pass.destroy(&context);
    (pixels, w)
}

/// The green of each pixel of a render.
fn green(pixels: &[u8]) -> Vec<u8> {
    pixels.chunks(4).map(|p| p[1]).collect()
}

/// The code on a surface: drawn on a wall two metres ahead where the
/// headset sensed it, and nowhere it sensed nothing; each eye from its own
/// layer of the depth.
#[test]
#[ignore = "requires a working GPU context"]
fn the_code_lies_on_sensed_surfaces() {
    // The left eye's layer sensed over the left three quarters, the
    // right's over the right three quarters.
    let depth = wall_depth(
        2.0,
        |layer, u| {
            if layer == 0 { u <= 0.75 } else { u >= 0.25 }
        },
    );
    for index in [0, 1] {
        let (mut sensed, mut unsensed) = (0u32, 0u32);
        for time in [0.3f32, 1.7, 3.1] {
            let (pixels, w) = render_surfaces(&depth, index, Pose::IDENTITY, time);
            for y in 0..w {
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
}

/// The code shows what the camera saw where it saw it: an edge the camera
/// took dead ahead stays on the wall where it is after the head has turned
/// right since, so it shows left of the view's middle, and not in the
/// middle, as reading the image through the head's pose now would put it.
#[test]
#[ignore = "requires a working GPU context"]
fn the_code_reads_the_scene_where_the_camera_saw_it() {
    let depth = wall_depth(2.0, |_, _| true);
    // Taken looking straight ahead: bright on the left, dark on the right,
    // the edge down the middle of the image.
    let edge = |x: u32, _: u32| if x < 160 { 220 } else { 20 };
    let ahead = Pose::IDENTITY;
    // Shown with the head turned 15 degrees right.
    let (s, c) = (7.5f32.to_radians().sin(), 7.5f32.to_radians().cos());
    let turned = Pose {
        orientation: [0.0, -s, 0.0, c],
        position: [0.0; 3],
    };
    // The edge is 2 tan 15 degrees left of the line of sight now: 43 px
    // left of the middle of 320 across 90 degrees.
    let lit_near = |pixels: &[u8], w: u32, at: u32| {
        let g = green(pixels);
        let near = (0..w * w).filter(|&i| (i % w).abs_diff(at) <= 6 && (i / w).abs_diff(160) < 100);
        let (lit, n) = near.fold((0, 0), |(l, n), i| (l + (g[i as usize] > 60) as u32, n + 1));
        lit as f32 / n as f32
    };
    let (mut at_edge, mut at_middle) = (0.0, 0.0);
    for time in [0.3f32, 1.1, 2.7, 4.2] {
        let (pixels, w) = render_scene(&depth, &[], 0, turned, ahead, edge, time);
        at_edge += lit_near(&pixels, w, 117);
        at_middle += lit_near(&pixels, w, 160);
    }
    assert!(at_edge > 0.2, "too little code on the edge: {at_edge}");
    assert!(
        at_edge > 3.0 * at_middle,
        "the edge shows where the head points now: on it {at_edge}, middle {at_middle}"
    );
}

/// The glyphs are fixed to the surface: moving the head sideways moves the
/// code on screen by the wall's parallax, not with the head.
#[test]
#[ignore = "requires a working GPU context"]
fn the_code_holds_still_on_the_surface_as_the_head_moves() {
    let depth = wall_depth(2.0, |_, _| true);
    let (before, w) = render_surfaces(&depth, 0, Pose::IDENTITY, 1.3);
    // Five centimetres to the right: a wall 2 m off moves 4 px left on a
    // 320 px, 90 degree view.
    let moved = Pose {
        position: [0.05, 0.0, 0.0],
        ..Pose::IDENTITY
    };
    let (after, _) = render_surfaces(&depth, 0, moved, 1.3);
    let (before, after) = (green(&before), green(&after));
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
    // How finely the code alternates along rows: lit-unlit changes per
    // lit pixel, over a few moments.
    let fineness = |distance: f32| {
        let depth = wall_depth(distance, |_, _| true);
        let (mut changes, mut lit) = (0u32, 0u32);
        for time in [0.4f32, 1.9, 3.3, 4.8] {
            let (pixels, w) = render_surfaces(&depth, 0, Pose::IDENTITY, time);
            for row in green(&pixels).chunks(w as usize) {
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

/// A marked object is code all over: a box a metre off in front of a wall
/// at 2.5 m, marked at its depth, lights up far more of its cells than the
/// wall does, even the wall seen past it inside its mark.
#[test]
#[ignore = "requires a working GPU context"]
fn marked_objects_are_code_all_over() {
    // The box over the middle fifth of the view.
    let inside = |u: f32, v: f32| (0.4..0.6).contains(&u) && (0.4..0.6).contains(&v);
    let depth = depth_image(|_, u, v| Some(if inside(u, v) { 1.0 } else { 2.5 }));
    // Marked over a wider area, at the box's depth only.
    let marks = [Mark {
        rect: [0.3, 0.3, 0.7, 0.7],
        near: 0.7,
        far: 1.3,
        strength: 1.0,
    }];
    let (mut object, mut object_n, mut past, mut past_n, mut room, mut room_n) = (0, 0, 0, 0, 0, 0);
    for time in [0.4f32, 1.9, 3.3] {
        let (pixels, w) = render_marked(&depth, &marks, 0, Pose::IDENTITY, time);
        for (i, g) in green(&pixels).into_iter().enumerate() {
            let (u, v) = (
                (i as u32 % w) as f32 / w as f32,
                (i as u32 / w) as f32 / w as f32,
            );
            let lit = (g > 60) as u32;
            // Away from the box's edges, where cells straddle both.
            let inner = (0.43..0.57).contains(&u) && (0.43..0.57).contains(&v);
            let in_mark = (0.32..0.68).contains(&u) && (0.32..0.68).contains(&v);
            let clear = !(0.37..0.63).contains(&u) || !(0.37..0.63).contains(&v);
            if inner {
                object += lit;
                object_n += 1;
            } else if in_mark && clear {
                past += lit;
                past_n += 1;
            } else if !in_mark {
                room += lit;
                room_n += 1;
            }
        }
    }
    let share = |lit: u32, n: u32| lit as f32 / n.max(1) as f32;
    let (object, past, room) = (
        share(object, object_n),
        share(past, past_n),
        share(room, room_n),
    );
    assert!(object > 3.0 * past, "object {object}, wall past it {past}");
    assert!(
        past < 2.0 * room + 0.02,
        "the wall past it is marked: {past} vs {room}"
    );
}

/// A marked object's outline is traced in the palest, brightest glyphs:
/// they gather along the box's border, not inside it.
#[test]
#[ignore = "requires a working GPU context"]
fn a_marked_objects_outline_is_traced() {
    let inside = |u: f32, v: f32| (0.4..0.6).contains(&u) && (0.4..0.6).contains(&v);
    let depth = depth_image(|_, u, v| Some(if inside(u, v) { 1.0 } else { 2.5 }));
    let marks = [Mark {
        rect: [0.3, 0.3, 0.7, 0.7],
        near: 0.7,
        far: 1.3,
        strength: 1.0,
    }];
    let (mut border, mut border_n, mut middle, mut middle_n) = (0u32, 0u32, 0u32, 0u32);
    for time in [0.4f32, 1.9, 3.3] {
        let (pixels, w) = render_marked(&depth, &marks, 0, Pose::IDENTITY, time);
        for (i, p) in pixels.chunks(4).enumerate() {
            let (u, v) = (
                (i as u32 % w) as f32 / w as f32,
                (i as u32 / w) as f32 / w as f32,
            );
            // Pale: red as well as green, as only the brightest glyphs are.
            let pale = (p[0] > 150 && p[1] > 150) as u32;
            let near_edge = |t: f32| (0.39..0.45).contains(&t) || (0.55..0.61).contains(&t);
            let within = |t: f32| (0.39..0.61).contains(&t);
            if within(u) && within(v) && (near_edge(u) || near_edge(v)) {
                border += pale;
                border_n += 1;
            } else if (0.46..0.54).contains(&u) && (0.46..0.54).contains(&v) {
                middle += pale;
                middle_n += 1;
            }
        }
    }
    let (border, middle) = (
        border as f32 / border_n as f32,
        middle as f32 / middle_n as f32,
    );
    assert!(border > 0.02, "no outline traced: {border}");
    assert!(border > 3.0 * middle, "border {border}, middle {middle}");
}
