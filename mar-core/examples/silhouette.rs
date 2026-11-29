//! Replay scenes dumped by the headset and cut their silhouettes again,
//! for tuning `perception::dense::silhouettes` on real depth.
//!
//! ```text
//! adb shell touch /data/local/tmp/red_eye/dump_scene     # with RedEye running
//! adb logcat -d -v raw -s red_eye:I > scenes.txt
//! cargo run --release --example silhouette -- scenes.txt out/
//! ```
//!
//! For each dump, writes `<out>/scene-N.png`: the camera image with the
//! app's mask, the same with the mask cut again here, the depth (near is
//! bright), and the image's edges, each with the box carried into the
//! depth's frame.

use std::path::Path;

use mar_core::perception::Rect;
use mar_core::perception::dense::{self, DepthMap, Mask};

/// One dumped scene.
struct Scene {
    depth: DepthMap,
    image: Option<DepthMap>,
    mask: Mask,
    rect: Rect,
    label: String,
}

fn parse(text: &str) -> Vec<Scene> {
    let mut scenes = Vec::new();
    let mut current: Option<Scene> = None;
    let mut range = (0.0f32, 1.0f32);
    for line in text.lines() {
        let Some(at) = line.find("scenedump ") else {
            continue;
        };
        let fields: Vec<&str> = line[at + "scenedump ".len()..].split_whitespace().collect();
        let number = |i: usize| fields[i].parse::<f32>().unwrap_or(0.0);
        match fields.first().copied() {
            Some("begin") => {
                // begin depth W H lo hi mask W H rect x0 y0 x1 y1 box x0 y0 x1 y1 label NAME
                let (w, h) = (number(2) as u32, number(3) as u32);
                range = (number(4), number(5));
                let (mw, mh) = (number(7) as u32, number(8) as u32);
                current = Some(Scene {
                    depth: DepthMap::new(w, h),
                    image: None,
                    mask: Mask::new(mw, mh),
                    rect: Rect::new(number(10), number(11), number(12), number(13)),
                    label: fields.get(20).unwrap_or(&"?").to_string(),
                });
            }
            Some("depth") => {
                if let Some(ref mut scene) = current {
                    let y = number(1) as usize;
                    let w = scene.depth.width as usize;
                    for (x, chunk) in fields[2].as_bytes().chunks(4).enumerate().take(w) {
                        let v =
                            u16::from_str_radix(std::str::from_utf8(chunk).unwrap(), 16).unwrap();
                        scene.depth.values[y * w + x] =
                            range.0 + v as f32 / 65535.0 * (range.1 - range.0);
                    }
                }
            }
            Some("image") => {
                if let Some(ref mut scene) = current {
                    let (w, h) = (scene.depth.width, scene.depth.height);
                    let image = scene.image.get_or_insert_with(|| DepthMap::new(w, h));
                    let y = number(1) as usize;
                    for (x, chunk) in fields[2].as_bytes().chunks(2).enumerate().take(w as usize) {
                        let v =
                            u8::from_str_radix(std::str::from_utf8(chunk).unwrap(), 16).unwrap();
                        image.values[y * w as usize + x] = v as f32 / 255.0;
                    }
                }
            }
            Some("mask") => {
                if let Some(ref mut scene) = current {
                    let y = number(1) as usize;
                    let w = scene.mask.width as usize;
                    for (x, digit) in fields[2].bytes().enumerate().take(w) {
                        scene.mask.ids[y * w + x] = digit - b'0';
                    }
                }
            }
            Some("end") => scenes.extend(current.take()),
            _ => {}
        }
    }
    scenes
}

/// Image gradient magnitude, `0..`, by Sobel: the edges the image shows.
fn edges(image: &DepthMap) -> DepthMap {
    let (w, h) = (image.width as i32, image.height as i32);
    let at = |x: i32, y: i32| image.values[(y.clamp(0, h - 1) * w + x.clamp(0, w - 1)) as usize];
    let mut out = DepthMap::new(image.width, image.height);
    for y in 0..h {
        for x in 0..w {
            let gx = at(x + 1, y - 1) + 2.0 * at(x + 1, y) + at(x + 1, y + 1)
                - at(x - 1, y - 1)
                - 2.0 * at(x - 1, y)
                - at(x - 1, y + 1);
            let gy = at(x - 1, y + 1) + 2.0 * at(x, y + 1) + at(x + 1, y + 1)
                - at(x - 1, y - 1)
                - 2.0 * at(x, y - 1)
                - at(x + 1, y - 1);
            out.values[(y * w + x) as usize] = (gx * gx + gy * gy).sqrt();
        }
    }
    out
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let (input, out) = match args.as_slice() {
        [input, out, ..] => (input, Path::new(out)),
        _ => {
            eprintln!("usage: silhouette DUMP.txt OUT_DIR");
            std::process::exit(2);
        }
    };
    let text = std::fs::read_to_string(input).expect("dump");
    std::fs::create_dir_all(out).expect("out dir");
    let scenes = parse(&text);
    println!("{} scenes", scenes.len());
    for (n, scene) in scenes.iter().enumerate() {
        let (mw, mh) = (scene.mask.width, scene.mask.height);
        let again = dense::silhouettes(
            &[(1, scene.rect)],
            &scene.depth,
            scene.image.as_ref(),
            None,
            mw,
            mh,
        );
        let image = scene.image.clone().unwrap_or_else(|| DepthMap::new(mw, mh));
        let edge = edges(&image);
        let (lo, hi) = scene
            .depth
            .values
            .iter()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &v| {
                (lo.min(v), hi.max(v))
            });
        // Four panels across, each at the mask's resolution.
        let mut png = image::RgbImage::new(mw * 4, mh);
        let in_rect = |u: f32, v: f32| scene.rect.contains([u, v]);
        for y in 0..mh {
            for x in 0..mw {
                let (u, v) = ((x as f32 + 0.5) / mw as f32, (y as f32 + 0.5) / mh as f32);
                let gray = (image.sample(u, v) * 255.0) as u8;
                let i = (y * mw + x) as usize;
                let tint = |marked: bool| {
                    if marked {
                        image::Rgb([gray / 2 + 120, gray / 2, gray / 2])
                    } else {
                        image::Rgb([gray, gray, gray])
                    }
                };
                png.put_pixel(x, y, tint(scene.mask.ids[i] != 0));
                png.put_pixel(mw + x, y, tint(again.ids[i] != 0));
                let d = ((scene.depth.sample(u, v) - lo) / (hi - lo).max(1e-6) * 255.0) as u8;
                png.put_pixel(2 * mw + x, y, image::Rgb([d, d, d]));
                let e = (edge.sample(u, v) * 255.0).min(255.0) as u8;
                png.put_pixel(3 * mw + x, y, image::Rgb([e, e, e]));
                // The box, in every panel.
                let border = in_rect(u, v)
                    && !(in_rect(u - 1.5 / mw as f32, v)
                        && in_rect(u + 1.5 / mw as f32, v)
                        && in_rect(u, v - 1.5 / mh as f32)
                        && in_rect(u, v + 1.5 / mh as f32));
                if border {
                    for panel in 0..4 {
                        png.put_pixel(panel * mw + x, y, image::Rgb([60, 200, 255]));
                    }
                }
            }
        }
        let path = out.join(format!("scene-{n}.png"));
        png.save(&path).expect("png");
        let count = |m: &Mask| m.ids.iter().filter(|&&id| id != 0).count();
        println!(
            "{}: {} ({}): app mask {} px, again {} px",
            path.display(),
            scene.label,
            if scene.image.is_some() {
                "with image"
            } else {
                "no image"
            },
            count(&scene.mask),
            count(&again)
        );
    }
}
