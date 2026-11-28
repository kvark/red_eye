//! CodeSight over a photo, as PNGs at a few moments: the photo graded
//! through the passthrough's green map, with the code over it.
//!
//! ```text
//! cargo run --release -p code-sight --example preview -- ref/dog.jpg out
//! ```

use std::path::Path;

use blade_graphics as gpu;
use code_sight::look;
use code_sight::rain::{RainPass, Style};
use mar_core::frame::{Eye, Frame};
use mar_core::grade::Grade;
use mar_core::render::{GradePass, Overlay, Placement};

struct Rain<'a> {
    pass: &'a RainPass,
    camera: &'a mut GradePass,
    frame: &'a Frame,
    style: Style,
    time: f32,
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

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let image = args.first().map_or("ref/dog.jpg", String::as_str);
    let out = Path::new(args.get(1).map_or("out", String::as_str));
    std::fs::create_dir_all(out).unwrap();
    let rgb = image::open(image).expect("an image").to_rgb8();
    let (w, h) = rgb.dimensions();
    let frame = Frame::from_rgb8(w, h, rgb.as_raw(), Eye::Left);

    let context = mar_core::init_context(None).expect("no GPU");
    let format = gpu::TextureFormat::Rgba8Unorm;
    let pass = RainPass::new(&context, format);
    let mut camera = GradePass::new(&context, format, [w, h]);
    // A black grade under the code: the green world is laid under it here.
    let mut black = Grade::t1();
    black.lift = 0.0;
    black.black = 1.0;
    black.white = 1.0;
    let lut = look::green_lut();
    // As many columns as on the headset's 1280-wide camera image.
    let style = Style::default();
    for time in [1.0f32, 2.5, 4.0] {
        let mut overlay = Rain {
            pass: &pass,
            camera: &mut camera,
            frame: &frame,
            style,
            time,
        };
        let code = mar_core::render::render_offscreen(
            &context,
            &frame,
            &black,
            0.0,
            &[],
            &mut [&mut overlay],
        );
        // The code over the green world, near enough: what the code covers
        // hides the world in proportion.
        let mut pixels = code.clone();
        for (i, p) in pixels.chunks_mut(4).enumerate() {
            let world = lut[frame.luma()[i] as usize];
            let cover = (p[1] as f32 / 242.0).min(1.0);
            for c in 0..3 {
                let under = world[c] * 255.0 * (1.0 - cover);
                p[c] = (p[c] as f32 + under).min(255.0) as u8;
            }
            p[3] = 255;
        }
        let path = out.join(format!("code-{time:.1}.png"));
        image::RgbaImage::from_raw(w, h, pixels)
            .unwrap()
            .save(&path)
            .unwrap();
        println!("wrote {}", path.display());
    }
    camera.destroy(&context);
    pass.destroy(&context);
}
