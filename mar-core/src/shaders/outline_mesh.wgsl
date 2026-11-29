// An object's outline and slices as a mesh in the world, drawn for each eye
// from that eye's own pose and frustum: it holds still in the world as the
// head moves, and sits at the object's depth in both eyes. The slices are
// lines of equal height above the grid's anchor and of equal distance
// along its level axis, worked out from each fragment's place in the world;
// the outline is where the mesh's coverage crosses one half.

struct Params {
    // World to eye: the rows of a rigid 3x4 transform.
    view_x: vec4<f32>,
    view_y: vec4<f32>,
    view_z: vec4<f32>,
    // Tangents of the eye's frustum: left, right, up, down.
    fov: vec4<f32>,
    // The grid's anchor (xyz) and spacing in metres (w).
    anchor: vec4<f32>,
    // The grid's level axis (xyz) and the line width in pixels (w).
    right: vec4<f32>,
    // Display-referred colour (rgb) and opacity (a).
    color: vec4<f32>,
    // Fill alpha, linear-target flag, this mesh's fade, unused.
    style: vec4<f32>,
}
var<uniform> params: Params;

// Triangle list: world position (xyz) and coverage (w), 1 on the object.
var<storage, read> vertices: array<vec4<f32>>;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) coverage: f32,
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VertexOutput {
    let v = vertices[vi];
    let p = vec4<f32>(v.xyz, 1.0);
    let e = vec3<f32>(dot(params.view_x, p), dot(params.view_y, p), dot(params.view_z, p));
    let l = params.fov.x;
    let r = params.fov.y;
    let u = params.fov.z;
    let d = params.fov.w;
    // As `projection::placement` projects: the frustum spans -1..1, w = -z.
    let x = (2.0 * e.x + (r + l) * e.z) / (r - l);
    let y = (2.0 * e.y + (u + d) * e.z) / (u - d);
    var out: VertexOutput;
    out.position = vec4<f32>(x, y, 0.0, -e.z);
    out.world = v.xyz;
    out.coverage = v.w;
    return out;
}

// Strength of a line of `width_px` pixels at a field's integer levels,
// fading where lines crowd closer than a couple of pixels apart.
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
    let offset = in.world - params.anchor.xyz;
    let spacing = max(params.anchor.w, 1e-4);
    let width_px = params.right.w;
    let horizontal = line(offset.y / spacing, width_px);
    // Upright planes along both level axes: whichever way the eye looks,
    // the planes of one of them are not edge on to it.
    let right = params.right.xyz;
    let across = vec3<f32>(right.z, 0.0, -right.x);
    let vertical = max(
        line(dot(offset, right) / spacing, width_px),
        line(dot(offset, across) / spacing, width_px),
    );
    let cover = in.coverage;
    let cover_px = max(fwidth(cover), 1e-6);
    if cover < 0.5 {
        discard;
    }
    let inside_px = (cover - 0.5) / cover_px;
    let edge = 1.0 - smoothstep(width_px - 0.5, width_px + 0.5, inside_px);
    let alpha = max(max(max(horizontal, vertical), edge), params.style.x)
        * params.color.a * params.style.z;
    var rgb = params.color.rgb;
    if params.style.y > 0.5 {
        rgb = srgb_to_linear(rgb);
    }
    return vec4<f32>(rgb * alpha, alpha);
}
