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
