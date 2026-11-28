// The wireframe over an object's mask: lines of constant value of two
// fields inside the mask (RedEye's horizontal and vertical slices, the
// lines of equal height and of equal sideways position in the world), an
// outline at the mask's edge, and a faint fill. Drawn over the camera
// image with the grade pass's placement, premultiplied alpha.
//
// The mask is coarse, so it is smoothed by hand into coverage, and the
// outline follows where coverage crosses one half: a smooth curve rather
// than the mask's staircase.

struct Params {
    // The image-to-clip map's rows, as the grade pass places quads.
    place_x: vec4<f32>,
    place_y: vec4<f32>,
    place_w: vec4<f32>,
    // display-referred colour (rgb), opacity (a)
    color: vec4<f32>,
    // field units per line, line width (px), phase (lines), highlight id
    contour: vec4<f32>,
    // the second field: units per line, phase, drawn (> 0.5), unused
    cross: vec4<f32>,
    // fill alpha, dim factor for non-highlighted instances, linear-target flag, unused
    style: vec4<f32>,
}
var<uniform> params: Params;

// Instance ids as 0..255 / 255, and the two fields (rg), both spanning the
// camera image.
var mask_texture: texture_2d<f32>;
var depth_texture: texture_2d<f32>;

// The placement: a projective map from the camera quad's local space
// (x right, y up, -1..1) to clip space, as three rows of a 3x3 matrix
// (w unused). An affine placement has a last row of (0, 0, 1).
fn place(local: vec2<f32>) -> vec4<f32> {
    let p = vec3<f32>(local, 1.0);
    return vec4<f32>(dot(params.place_x.xyz, p), dot(params.place_y.xyz, p), 0.0, dot(params.place_w.xyz, p));
}

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VertexOutput {
    let local = vec2<f32>(4.0 * f32(vi & 1u) - 1.0, 4.0 * f32(vi >> 1u) - 1.0);
    var out: VertexOutput;
    out.position = place(local);
    out.uv = vec2<f32>(0.5 * local.x + 0.5, 0.5 - 0.5 * local.y);
    return out;
}

fn instance_at(texel: vec2<i32>) -> u32 {
    let size = vec2<i32>(textureDimensions(mask_texture));
    let t = clamp(texel, vec2<i32>(0), size - vec2<i32>(1));
    return u32(round(textureLoad(mask_texture, t, 0).r * 255.0));
}

// Bilinear fields by hand: float textures need not be filterable.
fn fields_at(uv: vec2<f32>) -> vec2<f32> {
    let size = vec2<i32>(textureDimensions(depth_texture));
    let p = uv * vec2<f32>(size) - 0.5;
    let base = vec2<i32>(floor(p));
    let f = p - floor(p);
    let hi = size - vec2<i32>(1);
    let d00 = textureLoad(depth_texture, clamp(base, vec2<i32>(0), hi), 0).rg;
    let d10 = textureLoad(depth_texture, clamp(base + vec2<i32>(1, 0), vec2<i32>(0), hi), 0).rg;
    let d01 = textureLoad(depth_texture, clamp(base + vec2<i32>(0, 1), vec2<i32>(0), hi), 0).rg;
    let d11 = textureLoad(depth_texture, clamp(base + vec2<i32>(1, 1), vec2<i32>(0), hi), 0).rg;
    return mix(mix(d00, d10, f.x), mix(d01, d11, f.x), f.y);
}

// How much of the mask is object here, bilinear over its texels, and the
// strongest id among them.
fn coverage_at(uv: vec2<f32>) -> vec2<f32> {
    let size = vec2<i32>(textureDimensions(mask_texture));
    let p = uv * vec2<f32>(size) - 0.5;
    let base = vec2<i32>(floor(p));
    let f = p - floor(p);
    let i00 = instance_at(base);
    let i10 = instance_at(base + vec2<i32>(1, 0));
    let i01 = instance_at(base + vec2<i32>(0, 1));
    let i11 = instance_at(base + vec2<i32>(1, 1));
    let c = vec4<f32>(vec4<u32>(i00, i10, i01, i11) != vec4<u32>(0u));
    let cover = mix(mix(c.x, c.y, f.x), mix(c.z, c.w, f.x), f.y);
    return vec2<f32>(cover, f32(max(max(i00, i10), max(i01, i11))));
}

// Strength of a line of `width_px` pixels at a field's integer levels.
// Where lines fall closer than a couple of pixels apart (a surface seen
// edge-on), they fade rather than merge into a fill.
fn line(level: f32, width_px: f32) -> f32 {
    let per_pixel = max(fwidth(level), 1e-6);
    let distance = abs(fract(level + 0.5) - 0.5) / per_pixel;
    let strength = 1.0 - smoothstep(0.5 * width_px - 0.5, 0.5 * width_px + 0.5, distance);
    return strength * (1.0 - smoothstep(0.25, 0.5, per_pixel));
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let low = c / 12.92;
    let high = pow((c + 0.055) / 1.055, vec3<f32>(2.4));
    return select(high, low, c <= vec3<f32>(0.04045));
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    // Derivatives first, in uniform control flow.
    let fields = fields_at(in.uv);
    let first = line(fields.x / params.contour.x + params.contour.z, params.contour.y);
    let second = line(fields.y / params.cross.x + params.cross.y, params.contour.y);
    let coverage = coverage_at(in.uv);
    let cover = coverage.x;
    let cover_px = max(fwidth(cover), 1e-6);

    if any(in.uv < vec2<f32>(0.0)) || any(in.uv > vec2<f32>(1.0)) || cover < 0.5 {
        discard;
    }
    // Outline: within a line's width of where coverage crosses one half.
    let inside_px = (cover - 0.5) / cover_px;
    let edge = 1.0 - smoothstep(params.contour.y - 0.5, params.contour.y + 0.5, inside_px);
    var lines = first;
    if params.cross.z > 0.5 {
        lines = max(lines, second);
    }
    var alpha = max(max(lines, edge), params.style.x);
    let id = u32(coverage.y);
    let highlight = u32(params.contour.w);
    if highlight != 0u && id != highlight {
        alpha *= params.style.y;
    }
    alpha *= params.color.a;

    var rgb = params.color.rgb;
    if params.style.z > 0.5 {
        rgb = srgb_to_linear(rgb);
    }
    return vec4<f32>(rgb * alpha, alpha);
}
