// What every CodeSight pass shares: the glyphs, and the code at a spot of
// the camera image's grid. A pass includes this after its own `Params`,
// which must have `grid`, `head` and `trail` as `rain.wgsl` describes them.
//
// The glyphs are our own: each is a few strokes picked from a dozen in its
// cell, so no font or film's glyph set is involved.

var luma_texture: texture_2d<f32>;
var luma_sampler: sampler;

fn hash_u(p: vec3<u32>) -> u32 {
    var h = p.x * 1664525u + p.y * 1013904223u + p.z * 2654435761u;
    h = (h ^ (h >> 16u)) * 2246822519u;
    h = (h ^ (h >> 13u)) * 3266489917u;
    return h ^ (h >> 16u);
}

fn hash(p: vec3<u32>) -> f32 {
    return f32(hash_u(p) & 0xffffu) / 65535.0;
}

fn segment(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let ab = b - a;
    let t = clamp(dot(p - a, ab) / dot(ab, ab), 0.0, 1.0);
    return length(p - a - ab * t);
}

// How much of a glyph's ink covers `local` (0..1 across its cell). The
// glyph is the strokes whose bits `id` sets: three bars, six half-height
// uprights, and three slants.
fn glyph(local: vec2<f32>, id: u32) -> f32 {
    var mask = id & 0xfffu;
    let count = countOneBits(mask);
    if count < 3u {
        mask = mask | (0x105u << ((id >> 12u) % 3u));
    } else if count > 6u {
        mask = mask & (id >> 16u);
    }
    let l = 0.2;
    let r = 0.8;
    let t = 0.12;
    let m = 0.5;
    let b = 0.88;
    let a = array<vec2<f32>, 12>(
        vec2<f32>(l, t), vec2<f32>(l, m), vec2<f32>(l, b),
        vec2<f32>(l, t), vec2<f32>(l, m), vec2<f32>(0.5, t),
        vec2<f32>(0.5, m), vec2<f32>(r, t), vec2<f32>(r, m),
        vec2<f32>(l, t), vec2<f32>(r, t), vec2<f32>(0.5, m),
    );
    let z = array<vec2<f32>, 12>(
        vec2<f32>(r, t), vec2<f32>(r, m), vec2<f32>(r, b),
        vec2<f32>(l, m), vec2<f32>(l, b), vec2<f32>(0.5, m),
        vec2<f32>(0.5, b), vec2<f32>(r, m), vec2<f32>(r, b),
        vec2<f32>(r, m), vec2<f32>(l, m), vec2<f32>(r, b),
    );
    var d = 1e3;
    for (var i = 0u; i < 12u; i = i + 1u) {
        if ((mask >> i) & 1u) != 0u {
            d = min(d, segment(local, a[i], z[i]));
        }
    }
    return 1.0 - smoothstep(0.05, 0.1, d);
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let low = c / 12.92;
    let high = pow((c + 0.055) / 1.055, vec3<f32>(2.4));
    return select(high, low, c <= vec3<f32>(0.04045));
}

// The scene around `centre`, a spot in the camera image's normalised
// coordinates, read `step` apart: how strong an edge it is on, and how
// light it is. Nothing past the image's edges.
fn scene_at(centre: vec2<f32>, step: vec2<f32>) -> vec2<f32> {
    if any(centre < vec2<f32>(0.0)) || any(centre > vec2<f32>(1.0)) {
        return vec2<f32>(0.0);
    }
    let c = textureSampleLevel(luma_texture, luma_sampler, centre, 0.0).r;
    let dx = textureSampleLevel(luma_texture, luma_sampler, centre + vec2<f32>(step.x, 0.0), 0.0).r
        - textureSampleLevel(luma_texture, luma_sampler, centre - vec2<f32>(step.x, 0.0), 0.0).r;
    let dy = textureSampleLevel(luma_texture, luma_sampler, centre + vec2<f32>(0.0, step.y), 0.0).r
        - textureSampleLevel(luma_texture, luma_sampler, centre - vec2<f32>(0.0, step.y), 0.0).r;
    return vec2<f32>(smoothstep(0.04, 0.25, length(vec2<f32>(dx, dy))), smoothstep(0.1, 0.8, c));
}

// The code at `at`, a spot in a grid of cells (one unit a cell, rows
// counting down the flow), in display-referred premultiplied colour.
// `seed` sets one grid apart from another; drops come round again every
// so many rows, so a grid can run on without end; `scene` is the edge and
// light under the cell, as `scene_at` reads them; how much the cell is
// part of a marked object, which is code all over, brighter and paler; and
// whether it is on such an object's outline, which is traced in the
// brightest glyphs.
fn code_cells(at: vec2<f32>, seed: u32, scene: vec4<f32>) -> vec4<f32> {
    let t = params.grid.z;
    let whole = vec2<i32>(floor(at));
    // Signed cells, hashed by their bits, with the grid's seed mixed in.
    let cell = bitcast<vec2<u32>>(whole) ^ vec2<u32>(seed * 0x9e3779b9u, seed * 0x85ebca6bu);
    let local = fract(at);
    let row = f32(whole.y);

    // Two drops a column, each with its speed (rows a second), trail and
    // gap, coming round every `period` rows.
    var trail = 0.0;
    var head = 0.0;
    for (var k = 0u; k < 2u; k = k + 1u) {
        let speed = 5.0 + 13.0 * hash(vec3<u32>(cell.x, k, 1u));
        let length = 6.0 + 18.0 * hash(vec3<u32>(cell.x, k, 2u));
        let period = 60.0 + length + 60.0 * hash(vec3<u32>(cell.x, k, 3u));
        let front = fract(t * speed / period + hash(vec3<u32>(cell.x, k, 4u))) * period;
        var behind = front - (row - floor(row / period) * period);
        if behind < 0.0 {
            behind = behind + period;
        }
        if behind < length {
            trail = max(trail, 1.0 - behind / length);
        }
        if behind < 1.0 {
            head = 1.0;
        }
    }

    // Rain shows the scene: faint over flat dark, full over edges and
    // light. Edges also stand as code of their own, flickering slowly.
    let object = scene.z;
    let edge = max(scene.x, object);
    let light = max(scene.y, object);
    let rain = trail * (0.12 + 0.88 * max(edge, 0.6 * light));
    let flicker = 0.5 + 0.5 * hash(vec3<u32>(cell, u32(t * 3.0)));
    let standing = max(params.head.a * edge, 0.75 * object) * flicker;
    let strength = max(rain, standing);
    let lead = max(head * (0.4 + 0.6 * max(edge, light)), scene.w * (0.7 + 0.3 * flicker));
    // Most cells show nothing at any moment: skip their strokes, the
    // dearest part.
    if strength + lead <= 0.0 {
        return vec4<f32>(0.0);
    }

    // Each cell's glyph changes at its own pace.
    let flips = 1.0 + 6.0 * hash(vec3<u32>(cell, 5u));
    let id = hash_u(vec3<u32>(cell, u32(t * flips)));
    let ink = glyph(local, id);

    let body = ink * strength;
    let tip = ink * lead;
    let rgb = mix(params.trail.rgb, params.head.rgb, 0.35 * object) * body + params.head.rgb * tip;
    return vec4<f32>(rgb, clamp(body + tip, 0.0, 1.0));
}

// Code as `code_cells` makes it, ready for the target: encoded for it,
// and at the style's opacity.
fn finish(code: vec4<f32>) -> vec4<f32> {
    var rgb = code.rgb;
    if params.grid.w > 0.5 {
        rgb = srgb_to_linear(rgb);
    }
    return vec4<f32>(rgb, code.a) * params.trail.a;
}

// The code at `uv`, a spot in the camera image's normalised coordinates
// (past its edges too), on the image's own grid: cells keep their size on
// screen wherever the spot is.
fn code_at(uv: vec2<f32>) -> vec4<f32> {
    let size = params.grid.xy;
    let at = uv * size;
    let scene = scene_at((floor(at) + 0.5) / size, 1.0 / size);
    return finish(code_cells(at, 0u, vec4<f32>(scene, 0.0, 0.0)));
}
