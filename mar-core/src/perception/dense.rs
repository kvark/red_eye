//! Per-pixel perception: instance masks and depth, in camera-image
//! coordinates.
//!
//! Both are plain row-major grids at whatever resolution their model
//! produces, spanning the whole camera image, so the HUD can sample them with
//! the same normalised coordinates it uses for boxes. A model that works on a
//! crop pastes its result into the full-image grid.

/// Instance ids per pixel: 0 is background; 1..=255 name instances.
#[derive(Clone, Debug, PartialEq)]
pub struct Mask {
    pub width: u32,
    pub height: u32,
    pub ids: Vec<u8>,
}

impl Mask {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            ids: vec![0; (width * height) as usize],
        }
    }

    /// Mark every pixel whose centre `inside` accepts, in normalised image
    /// coordinates, with `id`.
    pub fn paint(&mut self, id: u8, mut inside: impl FnMut(f32, f32) -> bool) {
        for y in 0..self.height {
            for x in 0..self.width {
                let u = (x as f32 + 0.5) / self.width as f32;
                let v = (y as f32 + 0.5) / self.height as f32;
                if inside(u, v) {
                    self.ids[(y * self.width + x) as usize] = id;
                }
            }
        }
    }
}

/// Depth per pixel, in whatever unit the source gives: metres from the
/// Depth API, relative inverse depth from a monocular model. Contours only
/// need it to be smooth and monotonic within an object.
#[derive(Clone, Debug, PartialEq)]
pub struct DepthMap {
    pub width: u32,
    pub height: u32,
    pub values: Vec<f32>,
}

impl DepthMap {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            values: vec![0.0; (width * height) as usize],
        }
    }

    /// Fill from a function of normalised image coordinates.
    pub fn fill(&mut self, mut depth: impl FnMut(f32, f32) -> f32) {
        for y in 0..self.height {
            for x in 0..self.width {
                let u = (x as f32 + 0.5) / self.width as f32;
                let v = (y as f32 + 0.5) / self.height as f32;
                self.values[(y * self.width + x) as usize] = depth(u, v);
            }
        }
    }
}

impl DepthMap {
    /// The value at normalised image coordinates, from the nearest pixel.
    pub fn sample(&self, u: f32, v: f32) -> f32 {
        let x = ((u * self.width as f32) as u32).min(self.width - 1);
        let y = ((v * self.height as f32) as u32).min(self.height - 1);
        self.values[(y * self.width + x) as usize]
    }
}

/// Silhouettes of boxed objects, cut out by depth and by the image.
///
/// A detector gives boxes, which hold background as well as the object.
/// Each silhouette is a seeded watershed: the object floods out from the
/// box's centre, where the detector puts it, and its surroundings flood in
/// from a ring just outside the box and from anything far behind it. Each
/// pixel goes to whichever it can reach across the smallest boundary (the
/// shortest-path forest of the largest step on the way), so they meet at
/// the strongest boundary between them: the object's edge, wherever it
/// touches its box and whatever texture it carries inside. What is seen
/// through a gap in the object, far behind it, is background.
///
/// A boundary is a step in `depth` (relative to the box's spread of it)
/// and, given the camera's `image` (luminance at any resolution), an edge
/// in the image. Depth tells object from background; at the resolution
/// and in the light a headset gets, it is soft, and the image's edges are
/// sharp.
///
/// Boxes are painted largest first, so a small object in front of a large
/// one keeps its own id. Ids are each box's `id`.
///
/// `behind`, given a box's id and a pixel (normalised image coordinates),
/// says whether what the pixel sees is well behind that box's object, by
/// a measure of its own: the headset's metric depth, say. Such pixels in
/// the box are background from the start. A loose box holds a good deal of
/// what is behind its object, and relative depth alone can let the object
/// flood into it where the two meet softly.
pub fn silhouettes(
    boxes: &[(u8, super::Rect)],
    depth: &DepthMap,
    image: Option<&DepthMap>,
    behind: Option<&dyn Fn(u8, f32, f32) -> bool>,
    width: u32,
    height: u32,
) -> Mask {
    let mut mask = Mask::new(width, height);
    let mut order: Vec<&(u8, super::Rect)> = boxes.iter().collect();
    let area = |r: &super::Rect| (r.max[0] - r.min[0]) * (r.max[1] - r.min[1]);
    order.sort_by(|a, b| area(&b.1).total_cmp(&area(&a.1)));
    for &&(id, rect) in &order {
        let behind = behind.map(|behind| move |u: f32, v: f32| behind(id, u, v));
        let behind = behind.as_ref().map(|b| b as &dyn Fn(f32, f32) -> bool);
        for index in silhouette(rect, depth, image, behind, width, height) {
            mask.ids[index] = id;
        }
    }
    mask
}

/// How much a step in depth, as a share of the box's spread per pixel,
/// counts against one in the image's luminance, per pixel. Depth's steps
/// are the surer sign of an object's edge.
const DEPTH_WEIGHT: f32 = 4.0;

/// How far past the box its surroundings are seeded, as a share of its
/// size: detectors draw boxes tight, so the box's own border lies on the
/// object.
const MARGIN: f32 = 0.1;

/// How far past its seeds toward its surroundings (the box's border) an
/// object may reach, as a share of the way: a surface leaning back, but
/// not the floor it stands on running off behind it.
const REACH: f32 = 0.6;

/// How far in front of its surroundings, as a share of the box's spread
/// of depth, an object must stand for what is behind it to count as
/// background by depth alone. On a smooth slope there is no in front.
const SEPARATION: f32 = 0.25;

/// A little cost for flooding past the box, so that with no boundaries to
/// go by, an object is its box.
const OUTSIDE_COST: f32 = 0.02;

/// One box's object, as indices into a `width` × `height` grid; see
/// [`silhouettes`].
fn silhouette(
    rect: super::Rect,
    depth: &DepthMap,
    image: Option<&DepthMap>,
    behind: Option<&dyn Fn(f32, f32) -> bool>,
    width: u32,
    height: u32,
) -> Vec<usize> {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;

    // The box and the margin around it, on the grid, by pixel centres.
    let span = |min: f32, max: f32, n: u32| {
        let first = (min * n as f32 - 0.5).ceil().clamp(0.0, n as f32) as usize;
        let end = (max * n as f32 - 0.5).ceil().clamp(0.0, n as f32) as usize;
        (first, end.max(first))
    };
    let (mx, my) = (
        MARGIN * (rect.max[0] - rect.min[0]),
        MARGIN * (rect.max[1] - rect.min[1]),
    );
    let outer = super::Rect {
        min: [rect.min[0] - mx, rect.min[1] - my],
        max: [rect.max[0] + mx, rect.max[1] + my],
    };
    let (x0, x1) = span(outer.min[0], outer.max[0], width);
    let (y0, y1) = span(outer.min[1], outer.max[1], height);
    let (w, h) = (x1 - x0, y1 - y0);
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let uv = |i: usize| {
        (
            ((x0 + i % w) as f32 + 0.5) / width as f32,
            ((y0 + i / w) as f32 + 0.5) / height as f32,
        )
    };
    let values: Vec<f32> = (0..w * h)
        .map(|i| {
            let (u, v) = uv(i);
            depth.sample(u, v)
        })
        .collect();
    let in_box: Vec<bool> = (0..w * h)
        .map(|i| {
            let (u, v) = uv(i);
            rect.contains([u, v])
        })
        .collect();

    // The box's spread of depth, to measure steps against.
    let quantile = |sorted: &[f32], q: f32| sorted[((sorted.len() - 1) as f32 * q) as usize];
    let mut inside: Vec<f32> = (0..w * h)
        .filter(|&i| in_box[i])
        .map(|i| values[i])
        .collect();
    if inside.is_empty() {
        return Vec::new();
    }
    inside.sort_by(f32::total_cmp);
    let spread = (quantile(&inside, 0.95) - quantile(&inside, 0.05)).max(1e-6);

    // The boundary between neighbours: the step in depth, against the
    // box's spread of it, and in the image; a little more into the margin
    // outside the box.
    let luma: Option<Vec<f32>> = image.map(|image| {
        (0..w * h)
            .map(|i| {
                let (u, v) = uv(i);
                image.sample(u, v)
            })
            .collect()
    });
    let step = |a: usize, b: usize| {
        let depth_step = DEPTH_WEIGHT * (values[b] - values[a]).abs() / spread;
        let image_step = luma.as_ref().map_or(0.0, |luma| (luma[b] - luma[a]).abs());
        depth_step + image_step + if in_box[b] { 0.0 } else { OUTSIDE_COST }
    };

    // Seeds. The object: the nearer half of the box's middle third, since
    // objects stand in front of what is behind them and a see-through one
    // (a bicycle) shows background at its centre.
    const OBJECT: u8 = 1;
    const AROUND: u8 = 2;
    let mut label = vec![0u8; w * h];
    let (bx0, bx1) = span(rect.min[0], rect.max[0], width);
    let (by0, by1) = span(rect.min[1], rect.max[1], height);
    let third = |a: usize, b: usize| {
        (
            a + (b - a) / 3,
            (a + (2 * (b - a)).div_ceil(3)).max(a + (b - a) / 3 + 1),
        )
    };
    let ((cx0, cx1), (cy0, cy1)) = (third(bx0, bx1), third(by0, by1));
    let mut central: Vec<(usize, f32)> = (cy0..cy1.min(y1))
        .flat_map(|y| (cx0..cx1.min(x1)).map(move |x| (y - y0) * w + (x - x0)))
        .map(|i| (i, values[i]))
        .collect();
    if central.is_empty() {
        return Vec::new();
    }
    central.sort_by(|a, b| a.1.total_cmp(&b.1));
    let seeds = &central[central.len() / 2..];
    let seed_level = seeds[seeds.len() / 2].1;
    // The surroundings: the ring just outside the box, where it lies in the
    // image (a side cut off by the image's edge is not seeded: the object
    // may run on past it), and whatever is too far behind the object to be
    // part of it.
    let ring: Vec<usize> = (0..w * h)
        .filter(|&i| {
            let (x, y) = (i % w, i / w);
            (x == 0 && outer.min[0] > 0.0)
                || (y == 0 && outer.min[1] > 0.0)
                || (x + 1 == w && outer.max[0] < 1.0)
                || (y + 1 == h && outer.max[1] < 1.0)
        })
        .collect();
    let mut border: Vec<f32> = ring.iter().map(|&i| values[i]).collect();
    border.sort_by(f32::total_cmp);
    let surroundings = if border.is_empty() {
        quantile(&inside, 0.05)
    } else {
        quantile(&border, 0.5).min(seed_level)
    };
    let floor = seed_level - REACH * (seed_level - surroundings);

    // Seeds cost nothing; every other pixel costs the largest step on its
    // cheapest path from a seed, and takes that seed's side.
    let mut cost = vec![f32::INFINITY; w * h];
    let mut queue = BinaryHeap::new();
    let mut seed = |i: usize, which: u8, queue: &mut BinaryHeap<_>| {
        if label[i] == 0 {
            label[i] = which;
            cost[i] = 0.0;
            queue.push((Reverse(0u32), i));
        }
    };
    // What is known to be behind the object is background before anything
    // else, so none of it seeds the object either.
    if let Some(behind) = behind {
        for i in (0..w * h).filter(|&i| in_box[i]) {
            let (u, v) = uv(i);
            if behind(u, v) {
                seed(i, AROUND, &mut queue);
            }
        }
    }
    for &(i, _) in seeds {
        seed(i, OBJECT, &mut queue);
    }
    for &i in &ring {
        seed(i, AROUND, &mut queue);
    }
    if seed_level - surroundings > SEPARATION * spread {
        for (i, &value) in values.iter().enumerate() {
            if value < floor {
                seed(i, AROUND, &mut queue);
            }
        }
    }
    // Costs are non-negative, so their bits order like their values.
    let mut done = vec![false; w * h];
    while let Some((_, i)) = queue.pop() {
        if std::mem::replace(&mut done[i], true) {
            continue;
        }
        let (x, y) = (i % w, i / w);
        let neighbours = [
            (x > 0).then(|| i - 1),
            (x + 1 < w).then(|| i + 1),
            (y > 0).then(|| i - w),
            (y + 1 < h).then(|| i + w),
        ];
        for n in neighbours.into_iter().flatten() {
            if done[n] {
                continue;
            }
            let through = cost[i].max(step(i, n));
            if through < cost[n] {
                cost[n] = through;
                label[n] = label[i];
                queue.push((Reverse(through.to_bits()), n));
            }
        }
    }
    (0..w * h)
        .filter(|&i| label[i] == OBJECT)
        .map(|i| (y0 + i / w) * width as usize + x0 + i % w)
        .collect()
}

/// `depth` averaged over a box of `radius` pixels around each pixel that
/// `mask` (of the same size) marks, from marked pixels only: an object's
/// surface smoothed without its background bleeding in at the edges.
/// Unmarked pixels keep their values.
pub fn smooth_within(depth: &DepthMap, mask: &Mask, radius: u32) -> DepthMap {
    assert_eq!(
        (depth.width, depth.height),
        (mask.width, mask.height),
        "smoothing needs the mask at the depth's size"
    );
    let (w, h) = (depth.width as usize, depth.height as usize);
    // Summed-area tables of the marked values and of the marks.
    let mut sum = vec![0.0f64; (w + 1) * (h + 1)];
    let mut count = vec![0u32; (w + 1) * (h + 1)];
    for y in 0..h {
        for x in 0..w {
            let marked = mask.ids[y * w + x] != 0;
            let i = (y + 1) * (w + 1) + x + 1;
            sum[i] = sum[i - 1] + sum[i - (w + 1)] - sum[i - (w + 1) - 1]
                + if marked {
                    f64::from(depth.values[y * w + x])
                } else {
                    0.0
                };
            count[i] = count[i - 1] + count[i - (w + 1)] - count[i - (w + 1) - 1] + marked as u32;
        }
    }
    let r = radius as usize;
    let mut out = depth.clone();
    for y in 0..h {
        for x in 0..w {
            if mask.ids[y * w + x] == 0 {
                continue;
            }
            let (x0, x1) = (x.saturating_sub(r), (x + r + 1).min(w));
            let (y0, y1) = (y.saturating_sub(r), (y + r + 1).min(h));
            let area = |t: &dyn Fn(usize) -> f64| {
                t(y1 * (w + 1) + x1) - t(y0 * (w + 1) + x1) - t(y1 * (w + 1) + x0)
                    + t(y0 * (w + 1) + x0)
            };
            let n = area(&|i| f64::from(count[i]));
            if n > 0.0 {
                out.values[y * w + x] = (area(&|i| sum[i]) / n) as f32;
            }
        }
    }
    out
}

/// `frame`'s luminance, `0..=1`, averaged down to `width` × `height`: the
/// image a depth map was made from, at its resolution, to read beside it.
pub fn luma_map(frame: &crate::frame::Frame, width: u32, height: u32) -> DepthMap {
    let mut map = DepthMap::new(width, height);
    let luma = frame.luma();
    let (fw, fh) = (frame.width as usize, frame.height as usize);
    for y in 0..height as usize {
        let (sy0, sy1) = (
            y * fh / height as usize,
            ((y + 1) * fh / height as usize).max(y * fh / height as usize + 1),
        );
        for x in 0..width as usize {
            let (sx0, sx1) = (
                x * fw / width as usize,
                ((x + 1) * fw / width as usize).max(x * fw / width as usize + 1),
            );
            let mut sum = 0u32;
            for sy in sy0..sy1 {
                for sx in sx0..sx1 {
                    sum += u32::from(luma[sy * fw + sx]);
                }
            }
            let n = ((sy1 - sy0) * (sx1 - sx0)) as f32;
            map.values[y * width as usize + x] = sum as f32 / n / 255.0;
        }
    }
    map
}

/// The median of `depth` over the pixels `mask` marks, or `None` where it
/// marks none: an object's typical value, unmoved by its edges.
pub fn masked_median(mask: &Mask, depth: &DepthMap) -> Option<f32> {
    let mut values: Vec<f32> = (0..mask.ids.len())
        .filter(|&i| mask.ids[i] != 0)
        .map(|i| {
            let (x, y) = (i as u32 % mask.width, i as u32 / mask.width);
            depth.sample(
                (x as f32 + 0.5) / mask.width as f32,
                (y as f32 + 0.5) / mask.height as f32,
            )
        })
        .collect();
    if values.is_empty() {
        return None;
    }
    let middle = values.len() / 2;
    Some(*values.select_nth_unstable_by(middle, f32::total_cmp).1)
}

/// The range of `depth` over the pixels `mask` marks, or `None` where it
/// marks none: the span the wireframe's lines divide.
pub fn masked_range(mask: &Mask, depth: &DepthMap) -> Option<(f32, f32)> {
    let mut range: Option<(f32, f32)> = None;
    for y in 0..mask.height {
        for x in 0..mask.width {
            if mask.ids[(y * mask.width + x) as usize] == 0 {
                continue;
            }
            let u = (x as f32 + 0.5) / mask.width as f32;
            let v = (y as f32 + 0.5) / mask.height as f32;
            let d = depth.sample(u, v);
            range = Some(range.map_or((d, d), |(lo, hi)| (lo.min(d), hi.max(d))));
        }
    }
    range
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::perception::Rect;

    #[test]
    fn silhouettes_keep_the_near_part_of_each_box() {
        // Background at depth 1; a nearer object (depth 5) in the left half
        // of the image, which the box over the whole width half covers.
        let mut depth = DepthMap::new(8, 8);
        depth.fill(|u, v| if u < 0.5 && v > 0.25 { 5.0 } else { 1.0 });
        let mask = silhouettes(
            &[(7, Rect::new(0.0, 0.25, 1.0, 1.0))],
            &depth,
            None,
            None,
            8,
            8,
        );
        for y in 0..8 {
            for x in 0..8 {
                let expected = if x < 4 && y >= 2 { 7 } else { 0 };
                assert_eq!(mask.ids[y * 8 + x], expected, "pixel {x},{y}");
            }
        }
        assert_eq!(masked_range(&mask, &depth), Some((5.0, 5.0)));
    }

    /// A dome of an object filling most of its box, against a far
    /// background, with a nearer bar at the box's side that is not part of
    /// it: what a toy in a tray looks like.
    fn toy_in_a_tray(u: f32, v: f32) -> f32 {
        let d = ((u - 0.5).powi(2) + (v - 0.5).powi(2)).sqrt();
        if d < 0.35 {
            // 5 at the middle, 3 at the rim: its far half is far from the
            // box's median.
            3.0 + 2.0 * (1.0 - (d / 0.35).powi(2))
        } else if (0.1..0.14).contains(&u) {
            6.0
        } else {
            1.0
        }
    }

    #[test]
    fn a_silhouette_is_the_whole_object_and_nothing_beside_it() {
        let mut depth = DepthMap::new(96, 96);
        depth.fill(toy_in_a_tray);
        let mask = silhouettes(
            &[(1, Rect::new(0.08, 0.1, 0.9, 0.9))],
            &depth,
            None,
            None,
            96,
            96,
        );
        let (mut object, mut found, mut stray) = (0, 0, 0);
        for y in 0..96 {
            for x in 0..96 {
                let (u, v) = ((x as f32 + 0.5) / 96.0, (y as f32 + 0.5) / 96.0);
                let inside = ((u - 0.5).powi(2) + (v - 0.5).powi(2)).sqrt() < 0.35;
                let marked = mask.ids[y * 96 + x] == 1;
                object += inside as u32;
                found += (inside && marked) as u32;
                stray += (!inside && marked) as u32;
            }
        }
        // Bilinear sampling softens the rim by a pixel or so.
        assert!(found as f32 > 0.97 * object as f32, "{found} of {object}");
        assert!(
            (stray as f32) < 0.03 * object as f32,
            "{stray} stray pixels"
        );
    }

    #[test]
    fn what_is_seen_through_an_object_is_background_and_a_dimple_is_not() {
        // A ring of near depth around a far centre: a frame, say.
        let mut depth = DepthMap::new(64, 64);
        depth.fill(|u, v| {
            let d = ((u - 0.5).powi(2) + (v - 0.5).powi(2)).sqrt();
            if (0.1..0.3).contains(&d) { 4.0 } else { 1.0 }
        });
        let mask = silhouettes(
            &[(1, Rect::new(0.1, 0.1, 0.9, 0.9))],
            &depth,
            None,
            None,
            64,
            64,
        );
        assert_eq!(mask.ids[32 * 64 + 32], 0, "the far wall seen through it");
        assert_eq!(mask.ids[32 * 64 + 45], 1, "the ring itself");
        assert_eq!(mask.ids[8 * 64 + 8], 0, "outside the ring");
        // The same ring with a shallow dimple for a centre: all object.
        depth.fill(|u, v| {
            let d = ((u - 0.5).powi(2) + (v - 0.5).powi(2)).sqrt();
            if d < 0.1 {
                3.5
            } else if d < 0.3 {
                4.0
            } else {
                1.0
            }
        });
        let mask = silhouettes(
            &[(1, Rect::new(0.1, 0.1, 0.9, 0.9))],
            &depth,
            None,
            None,
            64,
            64,
        );
        assert_eq!(mask.ids[32 * 64 + 32], 1, "the dimple is part of it");
    }

    #[test]
    fn image_edges_cut_where_depth_is_soft() {
        // Depth rises gently across the box with no step at all, as Depth
        // Anything's does in dim light; the image shows a dark object on a
        // light ground. The image's edge is the outline.
        let mut depth = DepthMap::new(64, 64);
        depth.fill(|u, _| 1.0 + u);
        let mut image = DepthMap::new(64, 64);
        let object = |u: f32, v: f32| (u - 0.5).abs() < 0.2 && (v - 0.5).abs() < 0.25;
        image.fill(|u, v| if object(u, v) { 0.15 } else { 0.8 });
        let rect = Rect::new(0.2, 0.2, 0.8, 0.8);
        let mask = silhouettes(&[(1, rect)], &depth, Some(&image), None, 64, 64);
        let (mut wrong, mut total) = (0, 0);
        for y in 0..64 {
            for x in 0..64 {
                let (u, v) = ((x as f32 + 0.5) / 64.0, (y as f32 + 0.5) / 64.0);
                if rect.contains([u, v]) {
                    total += 1;
                    wrong += ((mask.ids[y * 64 + x] == 1) != object(u, v)) as u32;
                }
            }
        }
        assert!(
            (wrong as f32) < 0.03 * total as f32,
            "{wrong} of {total} wrong"
        );
    }

    #[test]
    fn smoothing_stays_inside_the_mask() {
        // A noisy object at about 5 on a background of 1.
        let mut depth = DepthMap::new(16, 16);
        depth.fill(|u, v| {
            if (0.25..0.75).contains(&u) && (0.25..0.75).contains(&v) {
                5.0 + if ((u * 16.0) as u32 + (v * 16.0) as u32).is_multiple_of(2) {
                    0.4
                } else {
                    -0.4
                }
            } else {
                1.0
            }
        });
        let mut mask = Mask::new(16, 16);
        mask.paint(1, |u, v| {
            (0.25..0.75).contains(&u) && (0.25..0.75).contains(&v)
        });
        let smooth = smooth_within(&depth, &mask, 1);
        for y in 0..16 {
            for x in 0..16 {
                let i = y * 16 + x;
                if mask.ids[i] == 0 {
                    assert_eq!(smooth.values[i], depth.values[i], "outside moved");
                } else {
                    // The checkerboard averages out, and the background
                    // does not pull the edge down.
                    assert!(
                        (smooth.values[i] - 5.0).abs() < 0.25,
                        "{x},{y}: {}",
                        smooth.values[i]
                    );
                }
            }
        }
    }

    #[test]
    fn what_is_known_to_be_behind_stays_background() {
        // A loose box over an object on its left half, and on its right
        // something behind it at a depth the relative depth cannot tell
        // apart: with nothing else to go on, the object floods into it.
        let mut depth = DepthMap::new(64, 64);
        depth.fill(|_, _| 1.0);
        let rect = Rect::new(0.1, 0.2, 0.9, 0.8);
        let right = |mask: &Mask| {
            (0..64 * 64)
                .filter(|&i| mask.ids[i] == 1 && (i % 64) as f32 / 64.0 > 0.6)
                .count()
        };
        let blind = silhouettes(&[(1, rect)], &depth, None, None, 64, 64);
        assert!(right(&blind) > 100, "{}", right(&blind));
        // Told what is behind, the right half stays background. (Where
        // the object's flood and the background's meet on the left is a
        // tie, with depth this even and no image.)
        let behind = |_: u8, u: f32, _: f32| u > 0.55;
        let told = silhouettes(&[(1, rect)], &depth, None, Some(&behind), 64, 64);
        assert_eq!(right(&told), 0);
        assert!(told.ids.contains(&1), "the object is gone");
    }

    #[test]
    fn smaller_boxes_paint_over_larger_ones() {
        let mut depth = DepthMap::new(4, 4);
        depth.fill(|_, _| 2.0);
        let mask = silhouettes(
            &[
                (1, Rect::new(0.5, 0.5, 1.0, 1.0)),
                (2, Rect::new(0.0, 0.0, 1.0, 1.0)),
            ],
            &depth,
            None,
            None,
            4,
            4,
        );
        assert_eq!(mask.ids[0], 2);
        assert_eq!(mask.ids[15], 1);
        assert_eq!(masked_range(&Mask::new(2, 2), &depth), None);
    }

    #[test]
    fn paint_and_fill_use_pixel_centres() {
        let mut mask = Mask::new(4, 2);
        mask.paint(3, |u, _| u > 0.5);
        assert_eq!(mask.ids, [0, 0, 3, 3, 0, 0, 3, 3]);
        let mut depth = DepthMap::new(2, 2);
        depth.fill(|u, v| u + 10.0 * v);
        // Pixel centres sit at 0.25 and 0.75 on each axis.
        assert_eq!(depth.values, [2.75, 3.25, 7.75, 8.25]);
    }
}
