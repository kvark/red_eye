// The code on the room's surfaces: a mesh of the headset's depth, drawn for
// each eye from its own pose, so every glyph lies on the surface behind it
// in stereo. Each eye's mesh is from its own depth layer, sensed from its
// own side: it covers that eye's whole view, and opens around objects
// where that eye sees past them.
//
// The glyphs are fixed to the surfaces: each surface carries a grid of
// cells in the world, on the plane of the world's axes it faces most.
// Walls' columns run down; floors' and tables' run towards the wearer. The
// cells are as big as a glyph's share of the view at their distance, in
// steps of two, faded across from one step to the next: glyphs keep about
// one size on screen near or far, both eyes see the same ones, they hold
// still in the world as the head turns, and they foreshorten as a surface
// turns away, as if painted on it. `code.wgsl` makes the code.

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
    // The head's position (xyz), which sizes the cells; and the angle a
    // cell's height spans on screen (w, radians).
    origin: vec4<f32>,
    // The way floors' code flows, a level direction (xz in the world), and
    // the cells' width over their height (z), and the smallest cell, in
    // metres (w).
    flow: vec4<f32>,
    // Columns, rows, time (s), linear-target flag.
    grid: vec4<f32>,
    // A drop's head colour (rgb), how strongly edges stand as code (a).
    head: vec4<f32>,
    // The trail's colour (rgb), and overall opacity (a).
    trail: vec4<f32>,
    // This eye's depth view to the world: the rows of a rigid 3x4
    // transform.
    depth_x: vec4<f32>,
    depth_y: vec4<f32>,
    depth_z: vec4<f32>,
    // Tangents of the depth view's frustum: left, right, up, down.
    depth_fov: vec4<f32>,
    // The depth image's width and height, its near plane, and its far
    // plane (0 for infinitely far).
    depth_size: vec4<f32>,
    // The mesh's columns and rows of points, and depth pixels between
    // them; the most two corners of a triangle may differ in depth (as a
    // ratio) before it is a gap between things rather than a surface.
    mesh: vec4<f32>,
    // Where this eye's layer starts in `depth`, in values; and how many
    // marks there are.
    counts: vec4<u32>,
    // World to the camera image as it was when the marked objects were
    // detected: rows giving [u s, v s, s].
    detect_x: vec4<f32>,
    detect_y: vec4<f32>,
    detect_z: vec4<f32>,
    // The marked objects: their boxes in that image, and the depths they
    // span along the camera's axis with how strongly they show (near,
    // far, strength, unused).
    marks: array<vec4<f32>, 8>,
    bands: array<vec4<f32>, 8>,
}
var<uniform> params: Params;

// The headset's depth as it stores it, 0..1 a pixel, layer by layer and
// row by row (top first); 1 or more where nothing was sensed.
var<storage, read> depth: array<f32>;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) world: vec3<f32>,
}

// The mesh's point `i, j`: where its depth pixel's surface is in the world
// (xyz), and how far ahead of the depth view (w); all 0 where nothing was
// sensed. As `EnvironmentDepth::point` finds it.
fn point_at(i: u32, j: u32) -> vec4<f32> {
    let size = params.depth_size.xy;
    let step = u32(params.mesh.z);
    let x = min(i * step, u32(size.x) - 1u);
    let y = min(j * step, u32(size.y) - 1u);
    let raw = depth[params.counts.x + y * u32(size.x) + x];
    if raw < 0.0 || raw >= 1.0 {
        return vec4<f32>(0.0);
    }
    // Stored like an OpenGL depth buffer, between the near and far planes.
    let ndc = 2.0 * raw - 1.0;
    let near = params.depth_size.z;
    let far = params.depth_size.w;
    var z = 2.0 * near / (1.0 - ndc);
    if far > 0.0 {
        z = 2.0 * far * near / ((far + near) - ndc * (far - near));
    }
    let uv = (vec2<f32>(f32(x), f32(y)) + 0.5) / size;
    let l = params.depth_fov.x;
    let r = params.depth_fov.y;
    let u = params.depth_fov.z;
    let d = params.depth_fov.w;
    let local = vec4<f32>((l + uv.x * (r - l)) * z, (u - uv.y * (u - d)) * z, -z, 1.0);
    let world = vec3<f32>(dot(params.depth_x, local), dot(params.depth_y, local), dot(params.depth_z, local));
    return vec4<f32>(world, z);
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
    if near <= 0.0 || far > params.mesh.w * near {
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

// Where a point of the world shows in the camera image.
fn image_uv(world: vec3<f32>) -> vec2<f32> {
    let p = vec4<f32>(world, 1.0);
    let s = max(dot(params.image_z, p), 1e-4);
    return vec2<f32>(dot(params.image_x, p), dot(params.image_y, p)) / s;
}

// The headset's sensed surface in the direction of `world` from this eye's
// depth view: where the ray through it meets what was sensed, or `world`
// itself where nothing was.
fn sensed_toward(world: vec3<f32>) -> vec3<f32> {
    // Into the depth view: the rows of its rigid transform, inverted.
    let d = world - vec3<f32>(params.depth_x.w, params.depth_y.w, params.depth_z.w);
    let local = params.depth_x.xyz * d.x + params.depth_y.xyz * d.y + params.depth_z.xyz * d.z;
    if local.z >= -1e-4 {
        return world;
    }
    let t = local.xy / -local.z;
    let l = params.depth_fov.x;
    let r = params.depth_fov.y;
    let u = params.depth_fov.z;
    let dn = params.depth_fov.w;
    let uv = vec2<f32>((t.x - l) / (r - l), (u - t.y) / (u - dn));
    if any(uv < vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0)) {
        return world;
    }
    let size = params.depth_size.xy;
    let pixel = vec2<u32>(uv * size);
    let raw = depth[params.counts.x + pixel.y * u32(size.x) + pixel.x];
    if raw < 0.0 || raw >= 1.0 {
        return world;
    }
    let ndc = 2.0 * raw - 1.0;
    let near = params.depth_size.z;
    let far = params.depth_size.w;
    var z = 2.0 * near / (1.0 - ndc);
    if far > 0.0 {
        z = 2.0 * far * near / ((far + near) - ndc * (far - near));
    }
    let sensed = vec4<f32>(local * (z / -local.z), 1.0);
    return vec3<f32>(dot(params.depth_x, sensed), dot(params.depth_y, sensed), dot(params.depth_z, sensed));
}

// How much a point of the world is part of a marked object: in its box as
// the camera saw it, at its depth.
fn object_at(world: vec3<f32>) -> f32 {
    let p = vec4<f32>(world, 1.0);
    let s = dot(params.detect_z, p);
    if s <= 0.0 {
        return 0.0;
    }
    let uv = vec2<f32>(dot(params.detect_x, p), dot(params.detect_y, p)) / s;
    var strength = 0.0;
    for (var i = 0u; i < params.counts.y; i = i + 1u) {
        let rect = params.marks[i];
        let band = params.bands[i];
        let inside = all(uv >= rect.xy) && all(uv <= rect.zw) && s >= band.x && s <= band.y;
        strength = max(strength, select(0.0, band.z, inside));
    }
    return strength;
}

// The code on one step of cell sizes: cells `size` metres tall, on the
// plane whose coordinates at the fragment are `plane`, along its axes
// `axis_u` and `axis_v` in the world, which run `crowd` metres a pixel.
fn code_on(world: vec3<f32>, plane: vec2<f32>, axis_u: vec3<f32>, axis_v: vec3<f32>, seed: u32, size: f32, crowd: vec2<f32>) -> vec4<f32> {
    let cell = vec2<f32>(size * params.flow.z, size);
    let at = plane / cell;
    // The scene under the cell's middle, as the camera sees it.
    let middle = (floor(at) + 0.5) * cell - plane;
    let centre = world + axis_u * middle.x + axis_v * middle.y;
    let object = object_at(centre);
    // On an object's outline when the surface a cell away is not part of
    // it: a neighbour is the sensed surface in its direction, which past
    // the object's edge is what is behind. Looked at only inside objects,
    // so the room costs nothing more.
    var outline = 0.0;
    if object > 0.0 {
        let across = axis_u * cell.x;
        let down = axis_v * cell.y;
        let inside = min(
            min(object_at(sensed_toward(centre + across)), object_at(sensed_toward(centre - across))),
            min(object_at(sensed_toward(centre + down)), object_at(sensed_toward(centre - down))),
        );
        outline = select(0.0, object, inside <= 0.0);
    }
    let scene = vec4<f32>(scene_at(image_uv(centre), 1.0 / params.grid.xy), object, outline);
    // Where a cell would be under a few pixels across, it fades out: a
    // surface seen edge on, or a seam between planes.
    let pixels = cell / max(crowd, vec2<f32>(1e-6));
    let legible = smoothstep(3.0, 6.0, min(pixels.x, pixels.y));
    return code_cells(at, seed, scene) * legible;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let p = in.world;
    // The surface's facing, from how the position changes across pixels,
    // and so the plane its grid lies on: derivatives first, in uniform
    // control flow.
    let dx = dpdx(p);
    let dy = dpdy(p);
    let n = abs(cross(dx, dy));
    let flow = vec3<f32>(params.flow.x, 0.0, params.flow.y);
    let side = vec3<f32>(params.flow.y, 0.0, -params.flow.x);
    let lying = n.y >= n.x && n.y >= n.z;
    let facing_x = !lying && n.x >= n.z;
    // Each plane's axes in the world: across, and down the flow.
    let axis_u = select(select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), facing_x), side, lying);
    let axis_v = select(vec3<f32>(0.0, -1.0, 0.0), flow, lying);
    let seed = select(select(3u, 2u, facing_x), 1u, lying);
    let plane = vec2<f32>(dot(p, axis_u), dot(p, axis_v));
    // Metres a pixel along the plane's axes.
    let crowd = vec2<f32>(
        max(abs(dot(dx, axis_u)), abs(dot(dy, axis_u))),
        max(abs(dot(dx, axis_v)), abs(dot(dy, axis_v))),
    );
    // A cell spans the same angle at any distance, in steps of two.
    let distance = max(length(p - params.origin.xyz), 0.1);
    let steps = log2(distance * params.origin.w / params.flow.w);
    let low = floor(steps);
    let mixing = smoothstep(0.3, 0.7, steps - low);
    let size = params.flow.w * exp2(low);
    // Each step only where it shows: both only across the fade between.
    var code = vec4<f32>(0.0);
    if mixing < 1.0 {
        let near = code_on(p, plane, axis_u, axis_v, seed + 4u * u32(low + 32.0), size, crowd);
        code = code + near * (1.0 - mixing);
    }
    if mixing > 0.0 {
        let far = code_on(p, plane, axis_u, axis_v, seed + 4u * u32(low + 33.0), 2.0 * size, crowd);
        code = code + far * mixing;
    }
    return finish(code);
}
