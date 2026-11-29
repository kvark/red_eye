//! An outlined object's slices, cut and drawn as RedEye does them, seen
//! from three places: where it was outlined (above it, looking down), a
//! step to the side, and level with it. One PNG, the views side by side.
//!
//! The object is a bear's shape from spheres, so its depth is exact: what
//! the lines do here is the geometry of the world's grid, not the depth's
//! error. Its origin and axes are the base space's, the view from where
//! the object was outlined looking down its -z.
//!
//! cargo run --release -p mar-core --example slice_views -- out/slices.png

use mar_core::frame::{Eye, Frame};
use mar_core::grade::Grade;
use mar_core::perception::dense::{DepthMap, Mask};
use mar_core::perception::slices::{self, Anchor};
use mar_core::projection::{CameraModel, Pose, Quat, Vec3, rotate};
use mar_core::render::{MeshPass, MeshStyle, Overlay, Placement};

/// Body, head and snout: centre and radius, in metres, on a table below
/// the eyes.
const SPHERES: [(Vec3, f32); 3] = [
    ([0.0, 0.88, -0.80], 0.14),
    ([0.0, 1.10, -0.84], 0.09),
    ([0.0, 1.09, -0.75], 0.04),
];

const SIZE: u32 = 480;
const MASK: u32 = 192;

fn sub(a: Vec3, b: Vec3) -> Vec3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot(a: Vec3, b: Vec3) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: Vec3, b: Vec3) -> Vec3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn normalize(a: Vec3) -> Vec3 {
    let l = dot(a, a).sqrt();
    a.map(|v| v / l)
}

/// A pose at `from` looking at `to`, level (OpenXR axes: -z ahead, y up).
fn look_at(from: Vec3, to: Vec3) -> Pose {
    let z = normalize(sub(from, to));
    let x = normalize(cross([0.0, 1.0, 0.0], z));
    let y = cross(z, x);
    let m = [[x[0], y[0], z[0]], [x[1], y[1], z[1]], [x[2], y[2], z[2]]];
    let trace = m[0][0] + m[1][1] + m[2][2];
    assert!(
        trace > -0.5,
        "a view this far round needs the other branches"
    );
    let s = (trace + 1.0).sqrt() * 2.0;
    let orientation: Quat = [
        (m[2][1] - m[1][2]) / s,
        (m[0][2] - m[2][0]) / s,
        (m[1][0] - m[0][1]) / s,
        0.25 * s,
    ];
    Pose {
        orientation,
        position: from,
    }
}

/// The object cut out as the app cuts it from a head at `head`: its mask
/// and camera depth, then its surface as a mesh in the world.
fn cut(head: &Pose) -> Vec<[f32; 4]> {
    let camera = CameraModel {
        focal: [400.0, 400.0],
        principal: [256.0, 256.0],
        size: [512, 512],
        // Android camera axes onto OpenXR's.
        orientation: [1.0, 0.0, 0.0, 0.0],
        position: [0.0; 3],
    };
    let origin = head.apply(camera.position);
    let hit = |u: f32, v: f32| {
        let d = rotate(head.orientation, camera.ray([u, v]));
        SPHERES
            .iter()
            .filter_map(|&(c, r)| {
                let o = sub(origin, c);
                let (a, b, k) = (dot(d, d), 2.0 * dot(d, o), dot(o, o) - r * r);
                let disc = b * b - 4.0 * a * k;
                (disc >= 0.0).then(|| (-b - disc.sqrt()) / (2.0 * a))
            })
            .filter(|&s| s > 0.0)
            .min_by(f32::total_cmp)
    };
    let mut mask = Mask::new(MASK, MASK);
    mask.paint(1, |u, v| hit(u, v).is_some());
    let mut depth = DepthMap::new(MASK, MASK);
    depth.fill(|u, v| hit(u, v).unwrap_or(0.0));
    let fill = dot(sub(SPHERES[0].0, origin), sub(SPHERES[0].0, origin)).sqrt();
    slices::mesh(&camera, head, &depth, Some, fill, &mask, 1, 2)
}

struct View<'a> {
    pass: &'a mut MeshPass,
    vertices: Vec<[f32; 4]>,
    style: MeshStyle,
    eye: Pose,
}

impl Overlay for View<'_> {
    fn prepare(
        &mut self,
        context: &blade_graphics::Context,
        _: &mut blade_graphics::CommandEncoder,
    ) {
        self.pass
            .upload(context, &self.vertices, self.style, 0.0, MeshPass::FADE);
    }
    fn draw(&self, pass: &mut blade_graphics::RenderCommandEncoder, _: Placement, linear: bool) {
        let half = 17f32.to_radians();
        self.pass
            .draw(pass, &self.eye, [-half, half, half, -half], 1.0, linear);
    }
    fn submitted(&mut self, _: &blade_graphics::SyncPoint) {}
}

fn main() {
    let out = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "out/slices.png".into());
    let target = [0.0, 0.95, -0.80];
    // Where it was outlined: standing, 0.7 m above it and 0.8 m back.
    let outlined = look_at([0.0, 1.6, 0.0], target);
    // The world's grid, as the app draws it.
    let anchor = Anchor::WORLD;
    let views = [
        outlined,
        // A step to the right and forward, still looking at it.
        look_at([0.6, 1.35, -0.45], target),
        // Crouched level with it.
        look_at([0.0, 0.97, -0.05], target),
    ];
    let context = mar_core::init_context(None).expect("no GPU");
    let mut frame = Frame::new(SIZE, SIZE, Eye::Left);
    frame.luma_mut().fill(0);
    let mut image = image::RgbaImage::new(SIZE * views.len() as u32, SIZE);
    for (i, eye) in views.iter().enumerate() {
        let mut pass = MeshPass::new(&context, blade_graphics::TextureFormat::Rgba8Unorm);
        let mut view = View {
            pass: &mut pass,
            // Cut again from where the eye is, as the app does every depth
            // frame; the grid stays where it was fixed.
            vertices: cut(eye),
            style: MeshStyle {
                anchor: anchor.origin,
                right: anchor.right,
                spacing: 0.04,
                line_px: 2.0,
                fill: 0.06,
                ..MeshStyle::default()
            },
            eye: *eye,
        };
        let pixels = mar_core::render::render_offscreen(
            &context,
            &frame,
            &Grade::t1(),
            0.0,
            &[],
            &mut [&mut view],
        );
        pass.destroy(&context);
        let rendered = image::RgbaImage::from_raw(SIZE, SIZE, pixels).expect("size");
        image::imageops::replace(&mut image, &rendered, (i as u32 * SIZE) as i64, 0);
    }
    image.save(&out).expect("png");
    println!("{out}");
}
