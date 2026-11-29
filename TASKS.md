# RedEye: what to explore

A living backlog of the ideas we mean to try, with where each stands. The
why and how in depth live in [docs/concept.md](docs/concept.md) (mechanics
M1–M14) and [docs/technology.md](docs/technology.md) (architecture, models,
upstream work); this file says what is next. Update an entry's status when
it moves.

Status: **done** (verified on the host), **ready** (unblocked, not started),
**blocked** (on the named dependency), **idea** (worth trying, not yet
designed). Owner: RedEye unless marked Blade or Meganeura, which are ours too
but other sessions are working on them.

## 1. Passthrough overlay: the compositor draws the red world

**Status: done** (Blade #428). The app shows the system's passthrough
graded by the colour map, with our layer alpha-blended over it, and falls
back to drawing the camera itself without `XR_FB_passthrough`. Worn, a dark
room came out almost black: the T1 grade's black point (12% luminance)
swallowed a dim room whole. Two changes made the same room clearly visible
in a capture:
- the passthrough has its own preset (`Grade::passthrough`): T1's red and
  hot highlights, with a low black point, shadows lifted (gamma 0.9) and a
  faint red floor;
- the grade follows the room's light (`Grade::exposure_gain`): the
  camera's median sets an input gain of up to 4×, applied by lowering the
  levels, and the colour map is resent when the gain moves by 5%. The
  median, because a lamp held the bright end up. The camera is
  auto-exposed, so it understates the dark (about 1.9× in that room); the
  log's `exposure` shows the gain.

Still to judge with someone wearing it: the look in a lit room, and whether
the colour map wants linear or sRGB values
(`/data/local/tmp/red_eye/lut_linear` switches).

The system's own passthrough, graded by the 256-entry colour map that
`Grade::mono_to_rgba_lut` already produces, is stereo-correct, at display
rate and costs our GPU nothing. Our layer then carries only the HUD, alpha
over it. Today the app draws the left camera itself through `GradePass`:
mono, narrower than passthrough, and competing with inference for the GPU.

- Blade: submit an `XR_FB_passthrough` layer under ours, set its colour
  map and edge colour, and mark our projection layer alpha-blended
  (technology.md, Blade work items 1–2).
- RedEye: switch the world view, keep `GradePass` as the fallback, and
  check on device whether the colour map is linear or sRGB-encoded.
- The HUD canvas is already a single texture, so it can become a
  compositor quad layer, body-locked with lazy follow.

## 2. Object detection: the rectangles

**Status: done** on the host. D-FINE-N (42.8 AP, ONNX import) is preferred,
YOLOX-Nano (25.8 AP, hand-built graph) is the fallback. Both are COCO-80
and Apache-2.0, and both match onnxruntime.

Worn, the view flickered between objects. Three causes, three fixes in
`perception::track`:
- a track was dropped when the detector changed its mind about the class;
  now it matches across classes at a closer overlap, and its label follows
  a decaying vote;
- one missed frame unconfirmed a track; now confirmed tracks coast through
  three;
- the outlined object was re-chosen every frame; now `FocusLock` switches
  only after another object has held the focus for three detections, or
  at once when the current one is lost or the focus leaves it.

Measured on a Quest 3S (technology.md, Frame budget): YOLOX-Nano runs at
18–20 Hz with the display at 68–71 Hz. D-FINE-N takes 123 ms of GPU time
per inference and drags the display to 17–19 Hz; 61% of that is
convolution and 18% matmul, while all its TopK and other data-movement
dispatches together take 10 ms.

Register-blocked convolution and matmul kernels in Meganeura (PRs #394,
#395, #396) cut D-FINE to 55 ms of GPU time: the display holds about
60 Hz with detection at 11 Hz and about 80 ms latency. A single-dispatch
TopK (PR #397) then takes it to 757 dispatches and 49.6 ms (measured
natively; the XR app's frame rates with it are still to record).

Next:
- Meganeura: convolutions are half of what is left (25 of 50 ms);
  per-shape tuning of the register blocks, and f16 arithmetic.
- About 560 data-movement and pointwise dispatches take 14 ms: fusion.
- Meanwhile, ship YOLOX-Nano on the device, or cap D-FINE's rate.
- Meganeura: a single-dispatch TopK kernel, after the convolutions.
- A capture mode, as DinoVision has, and a fine-tune of the detector on
  egocentric, low-light, near-greyscale passthrough frames.
- D-FINE-S (48.5 AP) if the budget allows; Objects365 weights for more
  class names than COCO's 80.

## 3. Voice control: "track the motorcycle"

**Status: done** on the Quest's model side, and wired into the app
(`mar_core::voice`, `mar-shell/src/listen.rs`); not yet heard through the headset's
own microphone. Meganeura PR #400 (integer inputs, InstanceNormalization)
is pinned by commit until it merges.

On the Quest, from synthesised speech (two Windows voices):
- every one of 20 commands was right and accepted, at confidence −0.08 to −0.72;
- "hello there" and "what time is it" were rejected, at −6.1 to −9.3;
- each utterance took 42–95 ms, the encoder and up to 6 decoder steps.

`voice::MIN_CONFIDENCE` (−1.5) sits in that gap. Still to check with a
wearer: real voices, room noise, the detector's thresholds, and whether
the HUD's "VOICE INPUT" line reads well.

Moonshine-tiny (MIT) takes 2 s of raw 16 kHz audio, about 38 ms per
utterance on the Quest (estimated). Decoding is constrained to the command
grammar, "track / target / find / lock on" + "the / a" + a COCO class, or
"cancel". On synthetic speech that scores 8–10 of 10, against 5 of 10 for
free decoding.

RedEye side:
- Microphone through AAudio, with a `RECORD_AUDIO` runtime grant. Listen
  only while the app is focused, and never store audio.
- An energy-based voice activity detector to cut utterances.
- A tool that turns the grammar into a token trie using the tokenizer, and
  the trie-constrained greedy decoder in Rust.
- A synonym table ("bike" → bicycle, "guy" → person, "phone" → cell phone).
- Commands drive `hud::Targeting`, replacing the adb target file. The
  transcript types out in the HUD ("VOICE INPUT: …").

## 4. Segmentation: silhouettes and masks

**Status: evaluated; blocked** (Meganeura: three importer additions).

Uses: T2's traced outlines around the subject (M6), the wireframe (item 6),
and size assessment (M5). The wireframe shows whatever masks the network
produces, so instance masks for everything and a mask only for the target
both work.

Evaluated through the importer on the YOLOX demo photo. Numbers are from
lavapipe; Quest times are estimated at 0.1 GMAC/ms. Scripts are in
`tools/experiments/segdepth/`.

| Model | Licence | Cost | Masks | Importer gaps |
|---|---|---|---|---|
| **RF-DETR-Seg-Nano** at 312² (first choice) | Apache-2.0 | 22.7 GMAC, ~227 ms | Boxes and instance masks for all of COCO in one model, 78×78. Bicycle 0.95, dog 0.94, truck 0.82; masks right but coarse | runtime `Sin`/`Cos` (×4 each), `Where` on runtime data (×1), `Einsum` `bchw,bnc->bnhw` (×1). With those rewritten: matches onnxruntime (1.7e-3 on mask logits), 1342 dispatches |
| EdgeTAM, box-prompted (sharper, one target) | Apache-2.0 | encoder 19.4 GMAC at 1024² (~194 ms) + decoder 1.8 GMAC | 256×256, IoU 0.97 on dog and truck | encoder: `ReduceMean` over [2,3] (×10, is `GlobalAveragePool`); prompt path: runtime `Sin`/`Cos`, `ScatterND`, an INT64 input (or encode prompts on the CPU) |
| MobileSAM, EfficientViT-SAM-L0 | Apache-2.0 | 35–39 GMAC | — | `ReduceMean` over axis 1 (LayerNorm2d). Too heavy |
| DeepLabV3-MobileNetV2 (VOC) | Apache-2.0 | 8.8 GMAC | Semantic only, no instances | dilated depthwise `Conv`, `AveragePool`, `ArgMax`, UINT8 input |

Excluded: YOLO-seg and FastSAM (AGPL). The only RF-DETR-Seg ONNX found is a
third-party export with its output names swapped. Re-export from
`Roboflow/rf-detr-seg-nano` before relying on it. RF-DETR-Seg could also
replace D-FINE as the detector, since it outputs boxes too.

Next: once Meganeura has the three ops, add a `perception::rfdetr` like
`dfine.rs`, producing detections and a `dense::Mask`. Run it on a staggered
cadence, or on the target's crop.

## 5. Depth

**Status: done** on the host and the Quest for the monocular model
(`perception::depth`, Depth Anything V2 Small). The Quest Depth API is
wired (`perception::environment`), and the app is waiting on the Blade pin
bump (Meganeura #399) to land.

- **Depth Anything V2 Small** (Apache-2.0, `onnx-community/depth-anything-v2-small`)
  imports through Meganeura **with no gaps**:
  - at 266², 11.9 GMAC (~119 ms on the Quest), 432 dispatches, matching
    onnxruntime to 5.4e-5;
  - at 224², ~82 ms;
  - at 364×476, 33 GMAC.

  It outputs relative inverse depth at the input resolution. It is
  plausible on the demo photo: near porch and dog, far street and truck,
  crisp wheel edges. Run it on the target's crop, pixel-aligned with the
  camera image and the mask. Its contours are of disparity, so they are
  spaced unevenly in depth, which is fine for the look.
- **Depth Anything 3 Small** (Apache-2.0) outputs depth (up to scale), so its
  contours are evenly spaced. Same cost at 266². One gap: a `ScatterND`
  writing a constant row into a runtime tensor. Rewritten as Slice and
  Concat, it matches onnxruntime to 7.8e-6.
- **The Quest Depth API** (`XR_META_environment_depth`) costs our GPU
  nothing. It is low resolution with soft edges, and it comes from
  different sensors than the camera. `perception::environment` finds where
  each camera ray meets the sensed surface, iterating between the two
  viewpoints. Each confirmed track gets the median over the middle of its
  box, shown as its range in the HUD. The plane that camera-image overlays
  are placed on follows the outlined object, which removes the
  camera-to-eye parallax for it.
  Next:
  - encoding: confirmed; row order: bottom row first, found by checking
    against the camera's depth after off-centre objects ranged wrong;
  - use the head pose at capture time (`Context::xr_time_ago`) rather than
    at display time, since the head moves in the ~75 ms between;
  - scale Depth Anything's contours to metres with it.

Done: `perception::depth` runs DA-V2-S on the whole camera frame into a
`dense::DepthMap`, on its own thread (`worker::Background`) at most every
250 ms. `tools/fetch_depth.sh` folds the ImageNet normalisation into the
patch embedding, so the model takes the same 0..1 RGB as D-FINE. On the
Quest, 224×168 takes about 85 ms and 336×252 about 180 ms; both match
onnxruntime to 5e-5 (`tests/depth.rs`). Bringing it up found an Adreno
miscompile in Meganeura's register convolution, fixed in PR #394.

Next: the Depth API for metric scale and world positions; DA-V2 on the
target's crop if whole-frame depth is too coarse.

Uses: size assessment (M5), world-space targets and lock prediction (M3),
and the wireframe.

## 6. Wireframe: horizontal slices inside masks

**Status: from the headset's depth, on the world's grid; not yet seen
worn.** The outlined object is cut out of the headset's own depth
(`red-eye/src/outline.rs`), which is metric, comes for each eye every
frame and costs our GPU nothing:
- the object is the sensed surface inside its box, as the detector saw it,
  within a band around the depth the box is ranged at (60% of its width
  and 10 cm either way), and of that the largest piece joined up without a
  step of more than 12% in depth: what is behind it, and what else is in
  the box at its depth, fall away;
- each eye gets a mesh of it from its own depth layer, a vertex a depth
  pixel, cut again ten times a second on a worker; cells across a step in
  depth are left out, and around the object the mesh sits at its middle
  depth so the outline does not stretch back;
- the lines are the world's grid: planes of equal height, and upright
  planes along both of the base space's level axes, at 2, 4, 8 or 16 cm.
  Each object's lines lie on one grid wherever and whenever it is
  outlined, and whichever way the wearer looks, one family of upright
  planes is not edge on: its lines bend with the surface. Lines fixed to
  the first view instead ran along the line of sight and looked straight
  however the surface curved (`mar-core/examples/slice_views.rs` shows it).

Before, Depth Anything gave the shape over one camera's image, twice a
second, fitted to metres against the headset's depth. It cost about 10 Hz
of the display, was half a second stale, and the fit swung so that its
scale was held near a prior of objects half as deep as wide: much of the
shape it showed was that prior. Its edges did follow the camera image more
closely than the headset's depth does; if outlines read too soft worn,
the camera image can sharpen them without a network. What follows is the
history.

Worn, depth contours did not read as the films' traced objects. What they show is an
outline with the edges of horizontal cuts across the object, as if it were
sliced and you looked at each slice's outer line. Those edges are lines of
equal height in the world, so the wireframe now contours height instead of
depth (`perception::slices`):
- each pixel's height comes from its camera ray and its depth, with the
  head's pose keeping the slices level with gravity;
- Depth Anything gives the shape, scaled to metres by a fit to the
  headset's depth: inverse depth, least squares, outliers dropped. The fit
  is made over the whole image, because a fit over one object swung its
  scale tenfold between frames. It is smoothed across depth frames, and
  anchored to the headset's range for the object itself;
- without the headset's depth, the object is taken as flat at the
  placement plane, which gives straight level lines;
- about a dozen slices span the object, 2 to 15 cm apart, drifting slowly
  upward.

Masks still come
from the detector's boxes cut by depth (`dense::silhouettes`): within each
box, the pixels nearer than its median. That follows the object's outline
where it stands in front of its background, but takes in whatever stands
in front of it too (the dog, in the bicycle's box). Item 4's instance masks
replace it when they land.

Earlier decision, superseded by the slices above: lines of constant depth
inside every mask the segmentation network produces, plus the mask
outline. There is no
split into body parts and no lifted 3D mesh. The films trace subject
outlines, and T2 draws a triangulated mesh in the smile analysis. Contours
that wrap around a shape read the same way, and they tolerate coarse depth,
because the lines come from interpolated values.

- `render::WireframePass`, implemented as one fragment pass over the camera
  image's placement:
  - An instance-id mask and a float depth map, both in camera-image
    coordinates at any resolution.
  - Contour lines from `fract(depth / spacing)`, antialiased with screen-space
    derivatives.
  - The outline where the instance id changes, and a faint fill.
  - One highlighted instance (the locked target) brighter than the rest.
  - A phase that makes the contours drift, for a scanning look.
- In the app: the matched target is outlined alone; with no target named,
  every confirmed track is. Contours divide the depth range inside the
  outlines into eight and drift slowly.
- Next: see it on the headset; RF-DETR-Seg-Nano masks (item 4).
- A loose box takes in what is behind its object, and where relative
  depth meets it softly the cut flooded into it (the bear's outline took in
  part of the bed). The headset's depth now seeds such pixels as background
  before the cut: a pixel is behind when the sensed surface where its ray
  reaches the object's depth (ranged over the box) is 30% and 15 cm
  farther. Test: a box over an object and the wall beside it, with flat
  relative depth, cuts out the object only (without the seeds, the wall
  too).

## 7. HUD mechanics

**Status: ready**, unless noted.

- Data scroll with code-listing text (M2): **done**. Made-up instructions
  of a made-up machine, from a hash of the line number, scroll up under
  the analysis block four lines a second, the newest typing out.
- Boot, damage and shutdown (M12, M13): **first take done**
  (`red-eye/src/effects.rs`, `render::EffectPass`). A boot opens the view
  from a dot to a line to the whole view, as a picture tube turns on, with
  static and flicker. A log types in at the top centre, with the camera,
  the headset's depth and the detector reported as they come up. Damage
  tears the picture: the app draws bands of the camera's own picture over
  passthrough, thrown sideways, and shakes the HUD. Shutdown collapses the
  view to a line, then a dot, then black, until the next boot. The band
  closes about the point 1.5 m straight ahead as each eye sees it, not
  each eye's middle: the frustums are wider on the outer side, so the
  middles look apart and worn the dot was two. The app
  boots on start. Voice plays any of them: "power up", "reboot", "glitch",
  "malfunction", "wobble", "power down", "shut down", "go dark" and a few
  more (`EFFECTS` in `tools/prepare_moonshine.py`). So does naming one in
  `/data/local/tmp/red_eye/effect` (`boot`, `wobble`, `shutdown`). Damage
  also plays when the head is jolted (`effects::Jolt`): turned faster than
  200 degrees a second, or moved faster than 2 m/s, for two frames
  running, then resting 2.5 s. The log's "fastest turn" reports the peak
  over each line's period, to tune the limit by. Next:
  - tune the jolt limits worn: quick glances must not trip it;
  - damage on a punch (hand tracking);
  - the torn bands are brighter than passthrough, since the app's grade of
    the camera image does not match the compositor's map of passthrough
    brightness: match them, or tear only the HUD;
  - real self-tests in the log: model load times, GPU timing.
- Heading tape from head yaw (M11): **done**. Top centre, ten degrees a
  tick across forty either way, every thirtieth labelled, from the way the
  head faced when the session began (the headset knows no north).
- Acquisition inset (M4): **done** (`inset.rs`, `GradePass::draw_inset`).
  On a new lock, the next camera frame is frozen, cropped to the target
  with room around it, and shown in a framed panel bottom right under
  "TARGET ACQUIRED", resolving from blocks of 4 to 32 across in 0.6 s, for
  6 s. Next: the head region for people, once pose finds it.
- Size assessment (M5): needs depth (item 5); pose refines it.
- Threat assessment (M7): people counts and trajectories, never labelling a
  real person a threat.
- Move the Starcom grid into `blade-egui` (Blade), shared with Starcom.

## 8. Platform

- **First run: done** on a Quest 3S. The graded camera, detection and HUD
  all work, and the device facts are in technology.md (f16 yes, coopmat
  no). `tools/quest_setup.sh` prepares a connected headset for unattended
  runs. Still to look at with someone wearing it: HUD legibility, colours,
  and how the camera image lines up with the world.
- Meganeura's calibration benchmark (ms/GMAC per kernel archetype), now
  that GPU timing works on Adreno (Blade branch
  `timing-without-calibration`).
- Camera intrinsics and extrinsics: **done**. Camera2 reports them, and
  overlays are projected into each eye through a plane 1.5 m ahead
  (`src/projection.rs`). Off that plane they are off by the camera-to-eye
  parallax, a degree or two at arm's length in the right eye; metric depth
  per object (item 9) removes it.
- World-space targets: detections placed through depth and the head pose at
  capture time, so locks stay on people as the head moves.
- Thermals: log them with timings, as DinoVision does.

## 9. Stereo HUD: object overlays at the object's depth

**Status: done.** The outlined object's surface is a mesh in the world
per eye (`render::MeshPass`), from that eye's layer of the headset's depth
(item 6), drawn from that eye's pose. It sits at the object's depth in
both eyes and holds still in the world between cuts. Its grid is the
world's, worked out per fragment. A new object's mesh fades in over 0.3 s;
the same object cut again replaces its last in 0.1 s.

Boxes, brackets and labels go on a plane at each object's own depth along
the camera's axis (from the headset's depth over its box, or over its
silhouette for the outlined one), placed from where its frame was taken.
The HUD canvas has a layer for them below the panels' layer, and each
object's labels are composited from it with that object's placement and a
clip of their own. Text keeps its size in view, since it is laid out in
camera pixels with each detection. The panels hold at 1.5 m. On the Quest,
brackets around a bear at 0.8 m show about 49 px of disparity against the
panels' 29 px.

The plan, as it was:

- Split the HUD in two. Readouts (corner blocks, status stack, state word)
  stay on the body-locked canvas 1.5–2 m away (concept.md, Comfort).
  Object marks become world-space geometry, rendered with each eye's own
  view and projection.
- Placing an object: the ray through its box centre from the camera's
  intrinsics and extrinsics (item 8), at a distance from the Quest Depth
  API's median inside the box (or the mask), or failing that a class size
  prior (a person is about 1.7 m tall). Monocular depth (DA-V2) gives shape,
  not scale, so it rides on that distance.
- The box becomes a quad facing the viewer at the object's distance, sized
  from the box's angular extent; its label sits on the quad's edge in the
  same plane, so text and object share one vergence.
- The wireframe becomes a mesh: the contour pass's grid displaced by the
  depth map, scaled to the object's distance, drawn per eye. The contours
  then wrap around the object in depth, not only on the image.
- Anchor marks in world space with the head pose at capture time, so they
  stay on the object between detections and through capture latency
  (technology.md, risk 4).
- Why: placing marks at the object's depth avoids a vergence conflict
  between them and the object, which is less tiring and reads as part of the
  world instead of a sticker on the visor. Stereo marks over today's mono
  camera image would disagree with the image itself, so measure with
  compositor passthrough (item 1).
- Check on the device: how stable the depth is frame to frame (jitter reads
  as marks swimming), and whether placement error over a few metres is
  tolerable.

## 10. CodeRain: the world seen as code

**Status: first prototype, running on the Quest at 72 Hz.** A second app,
`code-rain`, on the same shell and core:
- The compositor's passthrough is graded a dark green (`look::green_lut`).
- Code rains in columns of glyphs, two drops a column at their own
  speeds (`shaders/code.wgsl`). The camera image modulates it: brighter
  and denser along edges and over light, faint over flat dark, and edges
  also show as code between drops.
- The code lies on the room's surfaces (`surface.rs`,
  `shaders/surface.wgsl`). The headset's depth becomes a mesh in the
  world, a point for every depth pixel, made on the GPU from the depth as
  stored, and drawn for each eye from its own pose, so
  each glyph sits at the depth of the surface behind it. Each eye has its
  own mesh, from the depth layer sensed for that eye. It covers that eye's
  whole view, and opens around objects where that eye sees past them. Triangles that
  span a jump in depth (over 15%) are left open, so objects stand apart
  from what is behind them.
- The glyphs are fixed to the surfaces. Each surface carries a grid of
  cells on the plane of the world's axes it faces most: walls' columns run
  down, floors' and tables' towards the wearer (snapped to an axis). Cells
  are as big as a glyph's share of the view at their distance, in steps of
  two with a fade between, so the code keeps one density on screen near or
  far (GPU test: 0.82 vs 0.84 fineness at 1 m and 4 m). It holds still in
  the world as the head moves (GPU test: shifts by the wall's parallax
  exactly), and foreshortens as a surface turns away. Cells under a few
  pixels across fade out. Until depth arrives, the code is drawn on one
  plane (`rain.rs`). 72 Hz on the Quest: the second step of cell sizes is
  drawn only across the fade, and empty cells skip their strokes.
- The glyphs are our own: each is three to six strokes picked from a dozen
  in its cell (bars, half-height uprights, slants), changing at their own
  pace. No font, glyph set or footage from the film.
- `examples/preview.rs` renders it over a photo; `tests/rain.rs` checks
  that it is green and follows the scene.

Next:
- See it worn: whether the code reads as on the surfaces; the seams where
  a curved object's facing crosses from one axis to the next; floors'
  flow snapping when the wearer turns past 45 degrees.
- People and objects as code: **first take done** (`objects.rs`). With a
  detector in `/data/local/tmp/code_rain` (YOLOX-Nano: light enough to
  keep 72 Hz at 10 Hz detection), each confirmed track is ranged through
  the headset's depth over its box. A glyph cell is part of an object when
  its middle falls in the box, as the camera saw it at detection, and
  within a band around the object's depth. People are marked first and
  strongest. Marked cells are code all over: standing code, drops at full
  strength, paler. The wall seen past an object, inside its box, stays the
  room's (GPU test: 32% of the object's cells lit, 3.6% of the wall past
  it). Outlines are traced in the brightest, palest glyphs: a cell of an
  object is on its outline when the sensed surface a cell away, looked up
  in the headset's depth, is not part of it (GPU test: 14.5% of the
  border's pixels pale, none of the middle's). Next: silhouettes from
  RedEye's outline cut rather than box and depth band.
- A start of its own: **done** (`boot.rs`). Black, the code raining in over
  the black, and the room coming up under it after 2.4 s.
- Tune on the headset: glyph size, density, how dark the world is, and the
  cost (each cell samples the camera five times).
