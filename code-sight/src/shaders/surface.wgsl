// The code on the room's surfaces: a mesh of the headset's depth, drawn for
// each eye from its own pose, so every glyph lies on the surface behind it
// in stereo. Each eye's mesh is from its own depth layer, sensed from its
// own side: it covers that eye's whole view, and opens around objects
// where that eye sees past them.
//
// Where a glyph falls on the mesh is set from the camera's view with the
// head where it is now: cells keep their size on screen, near or far, both
// eyes agree on them, and the code reads as painted on whatever it lands
// on. `code.wgsl` makes the code.

struct Params {
    // World to eye: the rows of a rigid 3x4 transform.
    view_x: vec4<f32>,
    view_y: vec4<f32>,
    view_z: vec4<f32>,
    // Tangents of the eye's frustum: left, right, up, down.
    fov: vec4<f32>,
    // World to the camera image: rows giving [u s, v s, s], s the depth
    // along the camera's axis.
    image_x: vec4<f32>,
    image_y: vec4<f32>,
    image_z: vec4<f32>,
    // Columns, rows, time (s), linear-target flag.
    grid: vec4<f32>,
    // A drop's head colour (rgb), how strongly edges stand as code (a).
    head: vec4<f32>,
    // The trail's colour (rgb), and overall opacity (a).
    trail: vec4<f32>,
    // The mesh's columns and rows of points; the most two corners of a
    // triangle may differ in depth (as a ratio) before it is a gap between
    // things rather than a surface; and where this eye's points start.
    mesh: vec4<f32>,
}
var<uniform> params: Params;

// The meshes' points, layer by layer and row by row: position in the world
// (xyz) and depth ahead of the view it was sensed from (w), 0 where nothing
// was sensed.
var<storage, read> points: array<vec4<f32>>;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) world: vec3<f32>,
}

fn point_at(i: u32, j: u32) -> vec4<f32> {
    return points[u32(params.mesh.w) + j * u32(params.mesh.x) + i];
}

// Two triangles a cell of the grid of points, made here from the vertex's
// index. A triangle with a corner unsensed, or spanning a jump in depth, is
// collapsed off screen.
@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VertexOutput {
    let columns = u32(params.mesh.x);
    let triangle = vi / 3u;
    let quad = triangle / 2u;
    let i = quad % (columns - 1u);
    let j = quad / (columns - 1u);
    // Corners (0,0) (1,0) (0,1), then (0,1) (1,0) (1,1).
    let ox = array<u32, 6>(0u, 1u, 0u, 0u, 1u, 1u);
    let oy = array<u32, 6>(0u, 0u, 1u, 1u, 0u, 1u);
    let first = (triangle % 2u) * 3u;
    let a = point_at(i + ox[first], j + oy[first]);
    let b = point_at(i + ox[first + 1u], j + oy[first + 1u]);
    let c = point_at(i + ox[first + 2u], j + oy[first + 2u]);
    let near = min(a.w, min(b.w, c.w));
    let far = max(a.w, max(b.w, c.w));
    var out: VertexOutput;
    if near <= 0.0 || far > params.mesh.z * near {
        out.position = vec4<f32>(2.0, 2.0, 2.0, 1.0);
        out.world = vec3<f32>(0.0);
        return out;
    }
    let corner = vi % 3u;
    let v = point_at(i + ox[first + corner], j + oy[first + corner]);
    let p = vec4<f32>(v.xyz, 1.0);
    let e = vec3<f32>(dot(params.view_x, p), dot(params.view_y, p), dot(params.view_z, p));
    let l = params.fov.x;
    let r = params.fov.y;
    let u = params.fov.z;
    let d = params.fov.w;
    // As `projection::placement` projects: the frustum spans -1..1, w = -z.
    let x = (2.0 * e.x + (r + l) * e.z) / (r - l);
    let y = (2.0 * e.y + (u + d) * e.z) / (u - d);
    out.position = vec4<f32>(x, y, 0.0, -e.z);
    out.world = v.xyz;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let p = vec4<f32>(in.world, 1.0);
    let s = dot(params.image_z, p);
    if s <= 0.0 {
        discard;
    }
    let uv = vec2<f32>(dot(params.image_x, p), dot(params.image_y, p)) / s;
    return code_at(uv);
}
