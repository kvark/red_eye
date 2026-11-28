// Box outlines over the camera image, placed with the same image-to-clip
// transform the grade pass uses, so a box drawn in normalised image
// coordinates lands on what the camera saw. Each edge is two thin quads,
// one from each of its corners: whole edges for a box, short arms for
// corner brackets.

struct Params {
    // Same as the grade pass: the image-to-clip map's rows.
    place_x: vec4<f32>,
    place_y: vec4<f32>,
    place_w: vec4<f32>,
    // viewport width, viewport height, line thickness (px), first box: a
    // draw of some of the boxes counts instances from 0 on every backend.
    viewport: vec4<f32>,
}
var<uniform> params: Params;

struct Box {
    // min x, min y, max x, max y in normalised image coordinates, y down
    rect: vec4<f32>,
    color: vec4<f32>,
    // Bracket arm length as a share of the box's shorter side in pixels;
    // 0 draws whole edges. Unused, unused, unused.
    style: vec4<f32>,
}
var<storage, read> boxes: array<Box>;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec4<f32>,
}


// The placement: a projective map from the camera quad's local space
// (x right, y up, -1..1) to clip space, as three rows of a 3x3 matrix
// (w unused). An affine placement has a last row of (0, 0, 1).
fn place(local: vec2<f32>) -> vec4<f32> {
    let p = vec3<f32>(local, 1.0);
    return vec4<f32>(dot(params.place_x.xyz, p), dot(params.place_y.xyz, p), 0.0, dot(params.place_w.xyz, p));
}

// Divided through, so the outline's thickness is added in clip units and
// its edges stay straight: a projective map keeps lines lines.
fn to_clip(uv: vec2<f32>) -> vec2<f32> {
    let local = vec2<f32>(2.0 * uv.x - 1.0, 1.0 - 2.0 * uv.y);
    let clip = place(local);
    return clip.xy / clip.w;
}

@vertex
fn vs_main(
    @builtin(vertex_index) vi: u32,
    @builtin(instance_index) ii: u32,
) -> VertexOutput {
    let b = boxes[u32(params.viewport.w) + ii / 4u];
    let edge = ii % 4u;
    let lo = to_clip(b.rect.xw); // left, bottom
    let hi = to_clip(b.rect.zy); // right, top
    // Half the line thickness in clip units: a pixel is 2 / target wide.
    let half = vec2<f32>(params.viewport.z) / params.viewport.xy;
    // How far each segment runs from its corner, in clip units: half the
    // edge for a whole box, else the arm, the same length in pixels both
    // ways.
    let span = abs(hi - lo);
    var reach = 0.5 * span;
    if b.style.x > 0.0 {
        let pixels = span * 0.5 * params.viewport.xy;
        let arm = max(b.style.x * min(pixels.x, pixels.y), 4.0);
        reach = min(reach, arm * 2.0 / params.viewport.xy);
    }
    // The first six vertices run from the edge's start, the next six from
    // its end.
    let from_end = vi >= 6u;
    var a: vec2<f32>;
    var c: vec2<f32>;
    switch edge {
        case 0u, 1u: { // top, bottom
            let y = select(hi.y, lo.y, edge == 1u);
            let x0 = select(lo.x, hi.x - reach.x, from_end);
            let x1 = select(lo.x + reach.x, hi.x, from_end);
            a = vec2<f32>(x0 - half.x, y - half.y);
            c = vec2<f32>(x1 + half.x, y + half.y);
        }
        default: { // left, right
            let x = select(lo.x, hi.x, edge == 3u);
            let y0 = select(lo.y, hi.y - reach.y, from_end);
            let y1 = select(lo.y + reach.y, hi.y, from_end);
            a = vec2<f32>(x - half.x, y0 - half.y);
            c = vec2<f32>(x + half.x, y1 + half.y);
        }
    }
    // Two triangles: corners (0,0) (1,0) (0,1) / (0,1) (1,0) (1,1).
    let corner_x = array<f32, 6>(0.0, 1.0, 0.0, 0.0, 1.0, 1.0);
    let corner_y = array<f32, 6>(0.0, 0.0, 1.0, 1.0, 0.0, 1.0);
    let t = vec2<f32>(corner_x[vi % 6u], corner_y[vi % 6u]);
    var out: VertexOutput;
    out.position = vec4<f32>(mix(a, c, t), 0.0, 1.0);
    out.color = b.color;
    return out;
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    return in.color;
}
