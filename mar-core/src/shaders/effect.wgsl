// A whole-view effect over everything else, as a picture tube shows it
// turning on and off: black outside an opening band, a glowing line along
// the band's edges, dimming and static. Drawn per eye in the eye's own
// coordinates, so it stays with the view like a screen. The band is about
// a point given per eye, one point ahead of the head as each eye sees it,
// so that the two eyes' bands, lines and final dot are seen as one.

struct Params {
    // Half the open band's width and height, in shares of the view (1 is
    // all of it); glow along its edge; dimming of what shows through it.
    curtain: vec4<f32>,
    // Glow colour (rgb, display-referred) and static's strength (a).
    glow: vec4<f32>,
    // Viewport width and height in pixels, time (s), linear-target flag.
    frame: vec4<f32>,
    // The band's middle, -1..1 across the view (x right, y up); unused.
    centre: vec4<f32>,
}
var<uniform> params: Params;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
}

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VertexOutput {
    let local = vec2<f32>(4.0 * f32(vi & 1u) - 1.0, 4.0 * f32(vi >> 1u) - 1.0);
    var out: VertexOutput;
    out.position = vec4<f32>(local, 0.0, 1.0);
    return out;
}

fn hash(p: vec3<u32>) -> f32 {
    var h = p.x * 1664525u + p.y * 1013904223u + p.z * 2654435761u;
    h = (h ^ (h >> 16u)) * 2246822519u;
    h = h ^ (h >> 13u);
    return f32(h & 0xffffu) / 65535.0;
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let low = c / 12.92;
    let high = pow((c + 0.055) / 1.055, vec3<f32>(2.4));
    return select(high, low, c <= vec3<f32>(0.04045));
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let size = params.frame.xy;
    // -1..1 across the view (y up), then the distance from the band's
    // middle, scaled so an open band reaches the view's farthest edge
    // from it. The scale is the same on both sides, so the band spans the
    // same angles either side of the middle, and the same in both eyes,
    // whose frustums mirror each other.
    let q = (in.position.xy / size * 2.0 - 1.0) * vec2<f32>(1.0, -1.0);
    let centre = params.centre.xy;
    let scale = 1.0 + abs(centre);
    let p = abs(q - centre) / scale;
    let pixel = 2.0 / size / scale;
    let open = params.curtain.xy;
    // Coverage of the band, softened over a pixel so its edges do not
    // crawl; a band thinner than a pixel still shows as a line.
    let inside_x = clamp((open.x - p.x) / pixel.x + 0.5, 0.0, 1.0);
    let inside_y = clamp((open.y - p.y) / pixel.y + 0.5, 0.0, 1.0);
    let inside = inside_x * inside_y;
    // The glow: brightest on the band's edge, falling off over a few
    // pixels, and only beside the band.
    let reach = 6.0 * pixel.y;
    let edge = exp(-max(p.y - open.y, 0.0) / reach) * select(0.0, 1.0, p.y >= open.y - pixel.y);
    let glow = params.curtain.z * edge * inside_x + params.curtain.z * inside * smoothstep(0.02, 0.0, open.y);
    // Static, at 30 Hz.
    let tick = u32(params.frame.z * 30.0);
    let grain = hash(vec3<u32>(vec2<u32>(in.position.xy) / 2u, tick));
    let noise = params.glow.a * grain * inside;
    // Black outside the band, and dimmed inside it.
    let black = 1.0 - inside * (1.0 - params.curtain.w);
    var rgb = params.glow.rgb * clamp(glow + noise, 0.0, 1.0);
    if params.frame.w > 0.5 {
        rgb = srgb_to_linear(rgb);
    }
    // Premultiplied: the light added over the black.
    let alpha = clamp(black + glow + noise, 0.0, 1.0);
    return vec4<f32>(rgb, alpha);
}
