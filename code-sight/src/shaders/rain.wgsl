// The world as falling code: columns of glyphs raining down at their own
// speeds over the whole view, brighter and denser where the camera sees
// edges and light. The grid is the camera image's, carried on past its
// edges, where there is no scene to read and the rain falls faint. The glyphs are our own:
// each is a few strokes picked from a dozen in its cell, so no font or
// film's glyph set is involved.

struct Params {
    // The image-to-clip map's rows, as the grade pass places the image.
    place_x: vec4<f32>,
    place_y: vec4<f32>,
    place_w: vec4<f32>,
    // Columns, rows, time (s), linear-target flag.
    grid: vec4<f32>,
    // A drop's head colour (rgb, display-referred), and how strongly the
    // scene's edges show as standing code (a).
    head: vec4<f32>,
    // The trail's colour (rgb), and overall opacity (a).
    trail: vec4<f32>,
}
var<uniform> params: Params;

var luma_texture: texture_2d<f32>;
var luma_sampler: sampler;

fn place(local: vec2<f32>) -> vec4<f32> {
    let p = vec3<f32>(local, 1.0);
    return vec4<f32>(dot(params.place_x.xyz, p), dot(params.place_y.xyz, p), 0.0, dot(params.place_w.xyz, p));
}

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

// One triangle over three times the image each way: the camera sees less
// than the eye, and the rain carries on to the edges of the view.
@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VertexOutput {
    let local = vec2<f32>(12.0 * f32(vi & 1u) - 3.0, 12.0 * f32(vi >> 1u) - 3.0);
    var out: VertexOutput;
    out.position = place(local);
    out.uv = vec2<f32>(0.5 * local.x + 0.5, 0.5 - 0.5 * local.y);
    return out;
}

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

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let uv = in.uv;
    let seen = all(uv >= vec2<f32>(0.0)) && all(uv <= vec2<f32>(1.0));
    let size = params.grid.xy;
    let t = params.grid.z;
    let at = uv * size;
    // Signed cells, hashed by their bits: the grid runs past the image.
    let cell = bitcast<vec2<u32>>(vec2<i32>(floor(at)));
    let local = fract(at);
    // Rows counted from half an image above it, over twice its height.
    let row = floor(at.y) + 0.5 * size.y;
    let rows = 2.0 * size.y;

    // Two drops a column, each with its speed (rows a second), trail and
    // gap.
    var trail = 0.0;
    var head = 0.0;
    for (var k = 0u; k < 2u; k = k + 1u) {
        let speed = 5.0 + 13.0 * hash(vec3<u32>(cell.x, k, 1u));
        let length = 6.0 + 18.0 * hash(vec3<u32>(cell.x, k, 2u));
        let period = rows + length + rows * hash(vec3<u32>(cell.x, k, 3u));
        let front = fract(t * speed / period + hash(vec3<u32>(cell.x, k, 4u))) * period;
        let behind = front - row;
        if behind >= 0.0 && behind < length {
            trail = max(trail, 1.0 - behind / length);
        }
        if behind >= 0.0 && behind < 1.0 {
            head = 1.0;
        }
    }

    // The scene at the cell's scale, where the camera sees it: its light,
    // and its edges.
    var edge = 0.0;
    var light = 0.0;
    if seen {
        let step = 1.0 / size;
        let centre = (floor(at) + 0.5) * step;
        let c = textureSampleLevel(luma_texture, luma_sampler, centre, 0.0).r;
        let dx = textureSampleLevel(luma_texture, luma_sampler, centre + vec2<f32>(step.x, 0.0), 0.0).r
            - textureSampleLevel(luma_texture, luma_sampler, centre - vec2<f32>(step.x, 0.0), 0.0).r;
        let dy = textureSampleLevel(luma_texture, luma_sampler, centre + vec2<f32>(0.0, step.y), 0.0).r
            - textureSampleLevel(luma_texture, luma_sampler, centre - vec2<f32>(0.0, step.y), 0.0).r;
        edge = smoothstep(0.04, 0.25, length(vec2<f32>(dx, dy)));
        light = smoothstep(0.1, 0.8, c);
    }

    // Rain shows the scene: faint over flat dark, full over edges and
    // light. Edges also stand as code of their own, flickering slowly.
    let rain = trail * (0.12 + 0.88 * max(edge, 0.6 * light));
    let standing = params.head.a * edge * (0.5 + 0.5 * hash(vec3<u32>(cell, u32(t * 3.0))));

    // Each cell's glyph changes at its own pace.
    let flips = 1.0 + 6.0 * hash(vec3<u32>(cell, 5u));
    let id = hash_u(vec3<u32>(cell, u32(t * flips)));
    let ink = glyph(local, id);

    let body = ink * max(rain, standing);
    let tip = ink * head * (0.4 + 0.6 * max(edge, light));
    var rgb = params.trail.rgb * body + params.head.rgb * tip;
    if params.grid.w > 0.5 {
        rgb = srgb_to_linear(rgb);
    }
    let alpha = clamp(body + tip, 0.0, 1.0) * params.trail.a;
    return vec4<f32>(rgb * params.trail.a, alpha);
}
