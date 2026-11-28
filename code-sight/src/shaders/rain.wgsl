// The code on one plane: the camera image's place in the view, carried on
// past its edges, as the grade pass places the image. What CodeSight draws
// before the headset's depth arrives; `code.wgsl` makes the code.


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

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    return code_at(in.uv);
}
