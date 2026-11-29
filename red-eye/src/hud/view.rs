//! The HUD's look: Terminator 2's layout, drawn on the [`mar_core::hud::canvas`].
//!
//! - Labelled number blocks in the top corners: filler digits that churn,
//!   as in the films, interleaved with real telemetry.
//! - A status stack mid-right: scan mode, the named target, status, typed
//!   out line by line whenever it changes.
//! - One large state word bottom-centre with a block cursor: "MATCH" once
//!   the target is found, "SCANNING" while it is not.
//! - Corner brackets around the matched object, with its class name,
//!   closing in on it as it matches, and an assessment block bottom-left:
//!   its class, range, measured height and width, and bearing.
//! - A lost target's last known place: a marker on it when in view, else an
//!   arrow at the edge of view towards it, with its bearing and range.
//! - With no target named, each confirmed track's class and confidence
//!   above its outline.
//!
//! The canvas holds two layers, each covering exactly the camera image, so
//! normalised track rectangles map straight onto them: the panels on top
//! ([`PANELS`]), which hold still with the head, and below them the labels
//! ([`LABELS`]), which go with their objects. Each object's labels, with its
//! box or brackets, are an [`Annotation`] the app places at the object's
//! own depth, from where its frame was taken: they sit on it in both eyes,
//! and stay on it in the world as the head turns. Positions and sizes are
//! fractions of a layer, so the layout holds at any resolution.

use egui::{Color32, Pos2, Rect, Vec2, pos2, vec2};

use super::targeting::{Phase, Targeting};
use mar_core::hud::grid;
use mar_core::hud::text::Typewriter;
use mar_core::perception::track::{Track, TrackId};
use mar_core::render::BoxInstance;

/// The canvas's layers, as regions of its texture (`[min u, min v, max u,
/// max v]`) for `Canvas::composite_region`: the panels above, the labels
/// below.
pub const PANELS: [f32; 4] = [0.0, 0.0, 1.0, 0.5];
pub const LABELS: [f32; 4] = [0.0, 0.5, 1.0, 1.0];

/// The canvas for a camera image of `size` pixels: one layer above the
/// other.
pub fn canvas_size(size: [u32; 2]) -> [u32; 2] {
    [size[0], size[1] * 2]
}

/// What the HUD marks on one object, to be drawn at its depth.
#[derive(Clone, Copy, Debug)]
pub struct Annotation {
    pub track: TrackId,
    /// Its box or brackets, in normalised image coordinates.
    pub outline: BoxInstance,
    /// The part of the image its labels take in the [`LABELS`] layer.
    pub clip: [f32; 4],
    /// Placed as of now at this depth along the camera's axis, rather than
    /// from the track's frame at the track's depth: a remembered spot,
    /// laid out where it is from the head now.
    pub fixed: Option<f32>,
}

/// Bracket arms, as a share of the bracketed box's shorter side.
const BRACKET_ARM: f32 = 0.25;

/// Seconds the brackets take to close in on a new match, and how far out
/// (a share of the image) they start.
const LOCK_TIME: f32 = 0.45;
const LOCK_REACH: f32 = 0.35;

/// Half the size of a lost target's marker, a share of the image.
const MARKER: f32 = 0.035;

/// Quieter white, for what is remembered rather than seen.
const REMEMBERED: [f32; 4] = [0.75, 0.75, 0.75, 0.75];

/// Seconds into a boot that its log starts typing, as the view opens.
const BOOT_LOG_START: f32 = 0.9;

/// Seconds the boot log stays up.
pub const BOOT_LOG_TIME: f32 = 4.5;

/// Telemetry the number blocks report alongside their filler.
#[derive(Clone, Copy, Debug, Default)]
pub struct Telemetry {
    /// Display frames per second, as rendered.
    pub render_hz: f32,
    pub detect_hz: f32,
    pub latency_ms: f32,
}

const TEXT: Color32 = Color32::WHITE;
/// Filler and rules: present, but quieter than what matters.
const DIM: Color32 = Color32::from_rgba_premultiplied(190, 190, 190, 190);
/// A dark offset copy under everything: passthrough puts bright scenes
/// behind the HUD, where white text alone washes out.
const SHADOW: Color32 = Color32::from_rgba_premultiplied(0, 0, 0, 150);

/// The HUD's state across frames: targeting plus a glyph cache per text
/// size (a cache restarts whenever its font changes).
#[derive(Default)]
pub struct Hud {
    pub targeting: Targeting,
    /// Metres to each track that the headset's depth reaches, as the app
    /// measured them last; tracks without one show no range.
    pub ranges: std::collections::HashMap<TrackId, f32>,
    pub voice: Voice,
    /// Each marked object's outline and labels, as of the last layout.
    pub annotations: Vec<Annotation>,
    /// Where the target is remembered from the head now, while there is
    /// one, and its measured width and height.
    pub sighting: Option<crate::target::Sighting>,
    pub target_size: Option<[f32; 2]>,
    /// While booting: seconds since the boot began, and whether the
    /// camera, the headset's depth and the detector are up.
    pub boot: Option<(f32, [bool; 3])>,
    /// Where the head faces, degrees from the session's start, for the
    /// heading tape; `None` hides it.
    pub heading: Option<f32>,
    /// Seconds since the acquisition inset froze, while it is up: the app
    /// draws the image in [`crate::inset::RECT`], the HUD its frame and
    /// caption.
    pub inset: Option<f32>,
    small: grid::Glyphs,
    large: grid::Glyphs,
}

/// What the HUD shows of voice commands.
#[derive(Clone, Debug, Default)]
pub struct Voice {
    /// Someone is speaking now.
    pub speaking: bool,
    /// The last phrase heard, whether it was acted on, and when (HUD time).
    pub heard: Option<(String, bool, f32)>,
}

/// How long a heard phrase stays up.
const VOICE_SHOWN: f32 = 4.0;

/// Lays text into monospace cells through one grid batch.
struct Writer<'g> {
    builder: grid::Builder<'g>,
    cell: Vec2,
    canvas: Rect,
    shadow: Vec2,
}

impl<'g> Writer<'g> {
    fn new(ui: &egui::Ui, glyphs: &'g mut grid::Glyphs, size: f32) -> Self {
        let font = egui::FontId::monospace(size);
        let cell = ui.fonts_mut(|f| vec2(f.glyph_width(&font, 'M'), f.row_height(&font)));
        let canvas = ui.max_rect();
        let offset = (cell.y * 0.06).max(1.0);
        Self {
            builder: grid::Builder::new(ui, glyphs, font, canvas),
            cell,
            canvas,
            shadow: vec2(offset, offset),
        }
    }

    /// Write `text` with its first cell at `origin`; returns the end.
    fn write(&mut self, ui: &egui::Ui, origin: Pos2, text: &str, color: Color32) -> Pos2 {
        let mut buf = [0u8; 4];
        let mut x = origin.x;
        for c in text.chars() {
            if c != ' ' {
                let cell = Rect::from_min_size(pos2(x, origin.y), self.cell);
                let style = grid::Style::default();
                let glyph = c.encode_utf8(&mut buf);
                let shadow = cell.translate(self.shadow);
                self.builder
                    .text(ui, glyph, shadow, self.canvas, style, SHADOW);
                self.builder
                    .text(ui, glyph, cell, self.canvas, style, color);
            }
            x += self.cell.x;
        }
        pos2(x, origin.y)
    }

    /// The solid block cursor that ends the films' state lines.
    fn cursor(&mut self, at: Pos2, color: Color32) {
        let inset = vec2(self.cell.x * 0.1, self.cell.y * 0.2);
        let rect = Rect::from_min_size(at + inset, self.cell - 2.0 * inset);
        self.builder.fill(rect.translate(self.shadow), SHADOW);
        self.builder.fill(rect, color);
    }

    fn line(&mut self, from: Pos2, to: Pos2, width: f32, color: Color32) {
        let (sf, st) = (from + self.shadow, to + self.shadow);
        self.builder.line(sf, st, egui::Stroke::new(width, SHADOW));
        self.builder.line(from, to, egui::Stroke::new(width, color));
    }

    fn finish(self, ui: &egui::Ui) {
        if let Some(shape) = self.builder.finish() {
            ui.painter().add(shape);
        }
    }
}

/// Deterministic churn: a pseudo-random digit for a slot at a tick.
fn digit(row: u32, column: u32, tick: u32) -> char {
    let mut h = row.wrapping_mul(0x9E37_79B9)
        ^ column.wrapping_mul(0x85EB_CA6B)
        ^ tick.wrapping_mul(0xC2B2_AE35);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    char::from(b'0' + (h % 10) as u8)
}

/// Where the head faces, in degrees clockwise seen from above, 0..360,
/// from the way it faced when the session began (OpenXR's -z): the
/// headset knows no north.
pub fn heading(head: &mar_core::projection::Pose) -> f32 {
    let ahead = mar_core::projection::rotate(head.orientation, [0.0, 0.0, -1.0]);
    ahead[0].atan2(-ahead[2]).to_degrees().rem_euclid(360.0)
}

/// Line `n` of the data scroll: a made-up instruction of a made-up
/// machine, its address and its operands, the same every time.
fn listing(n: u32) -> String {
    const OPS: [&str; 16] = [
        "MOV", "ADD", "SUB", "CMP", "JMP", "JNZ", "LDR", "STR", "XOR", "AND", "ORR", "SHL", "SHR",
        "CALL", "PUSH", "POP",
    ];
    let mut h = n.wrapping_mul(0x9E37_79B9) ^ 0x5bd1_e995;
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    let op = OPS[(h & 15) as usize];
    let (a, b) = ((h >> 4) & 7, (h >> 7) & 7);
    let value = (h >> 10) & 0xFFF;
    let operands = match op {
        "JMP" | "JNZ" | "CALL" => format!("{:04X}", value),
        "PUSH" | "POP" => format!("R{a}"),
        _ if h & (1 << 30) != 0 => format!("R{a}, #{:03X}", value),
        _ => format!("R{a}, R{b}"),
    };
    format!("{:04X}  {op:<4} {operands}", (n * 4) & 0xFFFF)
}

fn digits(row: u32, groups: u32, tick: u32) -> String {
    (0..groups)
        .map(|g| {
            (0..4)
                .map(|c| digit(row, g * 4 + c, tick))
                .collect::<String>()
        })
        .collect::<Vec<_>>()
        .join(" ")
}

impl Hud {
    pub fn set_target(&mut self, target: Option<mar_core::perception::Label>, now: f32) {
        self.targeting.set_target(target, now);
    }

    /// Follow the latest tracks, then lay out the whole HUD into `ui`, a
    /// canvas of [`canvas_size`]: the panels, and each marked object's
    /// labels, which [`Hud::annotations`] lists.
    pub fn draw(&mut self, ui: &mut egui::Ui, now: f32, tracks: &[Track], telemetry: &Telemetry) {
        let phase = self.targeting.update(tracks, now);
        let whole = ui.max_rect();
        let (w, h) = (whole.width(), whole.height() * 0.5);
        let canvas = Rect::from_min_size(whole.min, vec2(w, h));
        let labels = canvas.translate(vec2(0.0, h));
        let at = |x: f32, y: f32| canvas.min + vec2(x * w, y * h);
        // A spot on an object in the labels layer, `above` it and kept
        // inside the layer: a label over an object at the image's top edge
        // would otherwise spill into the panels.
        let label_at = |x: f32, y: f32, above: f32| {
            let p = labels.min + vec2(x * w, y * h);
            pos2(p.x, (p.y - above).max(labels.min.y))
        };
        // The part of the image some labels take, padded for their shadow.
        let clip = |area: Rect| {
            let area = area.expand(h * 0.01);
            [
                ((area.min.x - labels.min.x) / w).clamp(0.0, 1.0),
                ((area.min.y - labels.min.y) / h).clamp(0.0, 1.0),
                ((area.max.x - labels.min.x) / w).clamp(0.0, 1.0),
                ((area.max.y - labels.min.y) / h).clamp(0.0, 1.0),
            ]
        };
        self.annotations.clear();
        let small = h * 0.024;
        let tick = (now * 8.0) as u32;

        let mut text = Writer::new(ui, &mut self.small, small);
        let row = text.cell.y;

        // Top left: analysis block, churning filler around real telemetry.
        let origin = at(0.04, 0.05);
        text.write(ui, origin, "ANALYSIS:", TEXT);
        let rule_y = origin.y + row * 1.15;
        text.line(
            pos2(origin.x, rule_y),
            pos2(origin.x + text.cell.x * 19.0, rule_y),
            1.0,
            DIM,
        );
        let lines = [
            format!(
                "FPS {:05.1} HZ  {}",
                telemetry.render_hz,
                digits(1, 1, tick)
            ),
            format!(
                "DET {:05.1} HZ  {}",
                telemetry.detect_hz,
                digits(2, 1, tick)
            ),
            format!(
                "LAT {:05.1} MS  {}",
                telemetry.latency_ms,
                digits(3, 1, tick)
            ),
            digits(4, 4, tick),
        ];
        for (i, l) in lines.iter().enumerate() {
            text.write(ui, origin + vec2(0.0, row * (1.4 + i as f32)), l, DIM);
        }

        // Top right: what is being tracked, by identity.
        let origin = at(0.70, 0.05);
        text.write(ui, origin, "TRACKING:", TEXT);
        let rule_y = origin.y + row * 1.15;
        text.line(
            pos2(origin.x, rule_y),
            pos2(origin.x + text.cell.x * 19.0, rule_y),
            1.0,
            DIM,
        );
        let mut listed: Vec<&Track> = tracks.iter().filter(|t| t.is_confirmed(2)).collect();
        listed.sort_by_key(|t| t.id);
        for i in 0..4 {
            let l = match listed.get(i) {
                Some(t) => format!("{:04} {}", t.id, t.label.name().to_uppercase()),
                None => digits(10 + i as u32, 2, tick / 2),
            };
            text.write(ui, origin + vec2(0.0, row * (1.4 + i as f32)), &l, DIM);
        }

        // Mid right: the status stack, typed whenever targeting changes.
        let since = match phase {
            Phase::Idle => 0.0,
            Phase::Searching { since } | Phase::Match { since, .. } => since,
        };
        let target = self.targeting.target();
        let matched = match phase {
            Phase::Match { track, .. } => tracks.iter().find(|t| t.id == track),
            _ => None,
        };
        // Searching with a remembered target: it was seen, and is lost.
        let lost = match phase {
            Phase::Searching { .. } => self.sighting,
            _ => None,
        };
        let stack = [
            format!("SCAN MODE {}", digits(20, 1, 0)),
            format!(
                "TARGET: {}",
                target.map_or("NONE".to_owned(), |l| l.name().to_uppercase())
            ),
            match phase {
                Phase::Idle => "STATUS: STANDBY".to_owned(),
                Phase::Searching { .. } if lost.is_some() => "STATUS: TARGET LOST".to_owned(),
                Phase::Searching { .. } => "STATUS: SEARCHING".to_owned(),
                Phase::Match { .. } => "STATUS: LOCKED".to_owned(),
            },
            match (matched, lost) {
                (Some(t), _) => format!("PROBABILITY {:.4}", t.score),
                (None, Some(s)) => format!("LAST SEEN {:03.0} S", s.since_seen),
                (None, None) => String::new(),
            },
        ];
        let origin = at(0.62, 0.40);
        let mut elapsed = now - since;
        for (i, l) in stack.iter().enumerate() {
            let typed = Typewriter::new(l.as_str());
            text.write(
                ui,
                origin + vec2(0.0, row * 1.2 * i as f32),
                typed.visible(elapsed),
                TEXT,
            );
            // Each line starts once the one above has finished.
            elapsed -= l.chars().count() as f32 / typed.chars_per_second;
        }

        // Under it, voice: a cue while someone speaks, then what was heard.
        let voice_at = origin + vec2(0.0, row * 1.2 * (stack.len() as f32 + 0.5));
        match self.voice.heard {
            _ if self.voice.speaking => {
                let dots = ".".repeat(1 + (now * 3.0) as usize % 3);
                text.write(ui, voice_at, &format!("VOICE INPUT{dots}"), DIM);
            }
            Some((ref phrase, accepted, at)) if now - at < VOICE_SHOWN => {
                let line = if accepted {
                    format!("VOICE INPUT: {}", phrase.to_uppercase())
                } else {
                    "VOICE INPUT: NO MATCH".to_owned()
                };
                let typed = Typewriter::new(&line);
                text.write(ui, voice_at, typed.visible(now - at), TEXT);
            }
            _ => {}
        }

        // Scanning everything: box each confirmed track and name it over
        // its box.
        if target.is_none() {
            for t in &listed {
                let mut label = format!("{} {:.2}", t.label.name().to_uppercase(), t.score);
                if let Some(range) = self.ranges.get(&t.id) {
                    label += &format!(" {range:.1}M");
                }
                let origin = label_at(t.rect.min[0], t.rect.min[1], row * 1.1);
                let end = text.write(ui, origin, &label, TEXT);
                let color = super::outline_color(t.label.category());
                self.annotations.push(Annotation {
                    track: t.id,
                    outline: BoxInstance::new(&t.rect, color),
                    clip: clip(Rect::from_min_max(origin, end + vec2(0.0, row))),
                    fixed: None,
                });
            }
        }

        // Brackets and a name around the matched object, and its range. The
        // brackets close in on it from further out as it matches.
        if let (Some(t), Phase::Match { since, .. }) = (matched, phase) {
            let k = ((now - since) / LOCK_TIME).clamp(0.0, 1.0);
            let reach = LOCK_REACH * (1.0 - k).powi(3);
            let closing = mar_core::perception::Rect::new(
                t.rect.min[0] - reach,
                t.rect.min[1] - reach,
                t.rect.max[0] + reach,
                t.rect.max[1] + reach,
            );
            let label = t.label.name().to_uppercase();
            let origin = label_at(t.rect.min[0], t.rect.min[1], row * 1.2);
            let end = text.write(ui, origin, &label, TEXT);
            let mut area = Rect::from_min_max(origin, end + vec2(0.0, row));
            if let Some(range) = self.ranges.get(&t.id) {
                let range = format!("RANGE {range:04.1} M");
                let origin = label_at(t.rect.min[0], t.rect.max[1], -row * 0.3);
                let end = text.write(ui, origin, &range, TEXT);
                area = area.union(Rect::from_min_max(origin, end + vec2(0.0, row)));
            }
            self.annotations.push(Annotation {
                track: t.id,
                outline: BoxInstance::brackets(&closing, [1.0; 4], BRACKET_ARM),
                clip: clip(area),
                fixed: None,
            });

            // Bottom left: the assessment, typed out as it matches.
            let origin = at(0.04, 0.58);
            text.write(ui, origin, "ASSESSMENT:", TEXT);
            let rule_y = origin.y + row * 1.15;
            text.line(
                pos2(origin.x, rule_y),
                pos2(origin.x + text.cell.x * 19.0, rule_y),
                1.0,
                DIM,
            );
            let mut lines = vec![format!("CLASS   {label}")];
            if let Some(range) = self.ranges.get(&t.id) {
                lines.push(format!("RANGE   {range:05.2} M"));
            }
            if let Some([width, height]) = self.target_size {
                lines.push(format!("HEIGHT  {height:05.2} M"));
                lines.push(format!("WIDTH   {width:05.2} M"));
            }
            if let Some(s) = self.sighting {
                lines.push(format!("BEARING {:+04.0} DEG", s.bearing));
            }
            let mut elapsed = now - since - LOCK_TIME;
            for (i, l) in lines.iter().enumerate() {
                let typed = Typewriter::new(l.as_str());
                let at = origin + vec2(0.0, row * (1.4 + i as f32));
                text.write(ui, at, typed.visible(elapsed), TEXT);
                elapsed -= l.chars().count() as f32 / typed.chars_per_second;
            }
        }

        // A lost target: a marker on its last known place when in view,
        // else an arrow at the edge of view towards it.
        if let Some(s) = lost {
            match s.uv {
                Some(uv) => {
                    let spot = mar_core::perception::Rect::new(
                        uv[0] - MARKER,
                        uv[1] - MARKER * w / h,
                        uv[0] + MARKER,
                        uv[1] + MARKER * w / h,
                    );
                    let label = format!("LAST KNOWN {:.1} M", s.range);
                    let origin = label_at(spot.min[0], spot.min[1], row * 1.2);
                    let end = text.write(ui, origin, &label, DIM);
                    self.annotations.push(Annotation {
                        track: 0,
                        outline: BoxInstance::brackets(&spot, REMEMBERED, 0.3),
                        clip: clip(Rect::from_min_max(origin, end + vec2(0.0, row))),
                        fixed: Some(s.depth),
                    });
                }
                // Blinking, to be noticed at the edge of view.
                None if (now * 2.0).fract() < 0.7 => {
                    let tip = at(s.edge[0], s.edge[1]);
                    // From the middle out, in pixels: the image is not square.
                    let out = tip - canvas.center();
                    let d = out / out.length().max(1.0);
                    let side = vec2(-d.y, d.x);
                    let size = row * 1.2;
                    for back in [0.0, 0.6] {
                        let point = tip - d * (size * back);
                        let wing = point - d * size;
                        text.line(point, wing + side * size * 0.7, 2.0, TEXT);
                        text.line(point, wing - side * size * 0.7, 2.0, TEXT);
                    }
                    let label = format!("TARGET {:+04.0} DEG {:.1} M", s.bearing, s.range);
                    let width = text.cell.x * label.chars().count() as f32;
                    let middle = tip - d * (size * 3.5);
                    let origin = pos2(
                        (middle.x - width * 0.5).clamp(canvas.min.x, canvas.max.x - width),
                        middle.y - row * 0.5,
                    );
                    text.write(ui, origin, &label, TEXT);
                }
                None => {}
            }
        }
        text.finish(ui);

        // Booting: a log of what came up, typed out as the view opens.
        if let Some((elapsed, up)) = self.boot {
            let mut log = Writer::new(ui, &mut self.small, small);
            // Top centre, between the corner blocks: clear of whatever is
            // in view.
            let origin = at(0.37, 0.05);
            let status = |up: bool| if up { "ONLINE" } else { "OFFLINE" };
            let lines = [
                "MAR VISUAL CORE 0.1".to_owned(),
                String::new(),
                format!("OPTICS ......... {}", status(up[0])),
                format!("DEPTH .......... {}", status(up[1])),
                format!("TARGETING ...... {}", status(up[2])),
                String::new(),
                "READY".to_owned(),
            ];
            let mut elapsed = elapsed - BOOT_LOG_START;
            for (i, l) in lines.iter().enumerate() {
                let typed = Typewriter::new(l.as_str());
                let at = origin + vec2(0.0, row * 1.2 * i as f32);
                log.write(ui, at, typed.visible(elapsed), TEXT);
                elapsed -= (l.chars().count() as f32 / typed.chars_per_second).max(0.15);
            }
            log.finish(ui);
        }

        // Top centre: the heading tape, ten degrees a tick across forty
        // either way, every thirtieth labelled, a caret on the heading.
        if let Some(heading) = self.heading {
            let mut tape = Writer::new(ui, &mut self.small, small);
            let (centre, y) = (at(0.5, 0.0), at(0.0, 0.03).y);
            let reach = 40.0;
            let half = w * 0.15;
            let first = ((heading - reach) / 10.0).ceil() as i32 * 10;
            for mark in (first..=(heading + reach) as i32).step_by(10) {
                let x = centre.x + (mark as f32 - heading) / reach * half;
                let long = mark.rem_euclid(30) == 0;
                let tick = if long { row * 0.6 } else { row * 0.3 };
                tape.line(pos2(x, y), pos2(x, y + tick), 1.0, DIM);
                if long {
                    let label = format!("{:03}", mark.rem_euclid(360));
                    let width = tape.cell.x * 3.0;
                    tape.write(ui, pos2(x - width * 0.5, y + row * 0.7), &label, DIM);
                }
            }
            let caret = pos2(centre.x, y - row * 0.15);
            tape.line(caret, caret + vec2(-row * 0.3, -row * 0.35), 1.5, TEXT);
            tape.line(caret, caret + vec2(row * 0.3, -row * 0.35), 1.5, TEXT);
            tape.finish(ui);
        }

        // Left, under the analysis: a listing scrolling up, four lines a
        // second, the newest typing out.
        {
            let mut scroll = Writer::new(ui, &mut self.small, small);
            let origin = at(0.04, 0.24);
            let lines = 8;
            let rate = 4.0;
            let newest = (now * rate) as u32;
            let typing = (now * rate).fract() / rate;
            for i in 0..lines {
                let n = (newest + i).saturating_sub(lines - 1);
                let l = listing(n);
                let at = origin + vec2(0.0, row * i as f32);
                if i == lines - 1 {
                    let typed = Typewriter::new(l.as_str());
                    scroll.write(ui, at, typed.visible(typing * 4.0), DIM);
                } else {
                    scroll.write(ui, at, &l, DIM);
                }
            }
            scroll.finish(ui);
        }

        // The acquisition inset's frame, brackets at its corners, and its
        // caption typed out under it.
        if let Some(elapsed) = self.inset {
            let [x0, y0, x1, y1] = crate::inset::RECT;
            let r = Rect::from_min_max(at(x0, y0), at(x1, y1));
            let mut frame = Writer::new(ui, &mut self.small, small);
            frame.line(r.left_top(), r.right_top(), 1.0, DIM);
            frame.line(r.left_bottom(), r.right_bottom(), 1.0, DIM);
            frame.line(r.left_top(), r.left_bottom(), 1.0, DIM);
            frame.line(r.right_top(), r.right_bottom(), 1.0, DIM);
            let arm = r.width() * 0.12;
            for (corner, dx, dy) in [
                (r.left_top(), 1.0, 1.0),
                (r.right_top(), -1.0, 1.0),
                (r.left_bottom(), 1.0, -1.0),
                (r.right_bottom(), -1.0, -1.0),
            ] {
                frame.line(corner, corner + vec2(dx * arm, 0.0), 2.0, TEXT);
                frame.line(corner, corner + vec2(0.0, dy * arm), 2.0, TEXT);
            }
            let caption = Typewriter::new("TARGET ACQUIRED");
            let below = r.left_bottom() + vec2(0.0, frame.cell.y * 0.4);
            frame.write(ui, below, caption.visible(elapsed), TEXT);
            frame.finish(ui);
        }

        // Bottom centre: the state word.
        let word = match phase {
            Phase::Idle => None,
            Phase::Searching { since } => Some(("SCANNING", since)),
            Phase::Match { since, .. } => Some(("MATCH", since)),
        };
        if let Some((word, since)) = word {
            let mut large = Writer::new(ui, &mut self.large, h * 0.075);
            let typed = Typewriter::new(word);
            let elapsed = now - since;
            // Centre the full word plus its cursor, so typing grows rightward.
            let width = large.cell.x * (word.chars().count() + 2) as f32;
            let origin = pos2(canvas.center().x - width * 0.5, canvas.min.y + h * 0.82);
            let end = large.write(ui, origin, typed.visible(elapsed), TEXT);
            if typed.cursor_on(elapsed) {
                large.cursor(end + vec2(large.cell.x * 0.5, 0.0), TEXT);
            }
            large.finish(ui);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_heading_turns_clockwise_from_where_the_session_began() {
        use mar_core::projection::Pose;
        // Turned about +y by `degrees`, which is to the left.
        let turned = |degrees: f32| {
            let half = degrees.to_radians() * 0.5;
            Pose {
                orientation: [0.0, half.sin(), 0.0, half.cos()],
                position: [0.0; 3],
            }
        };
        assert!(heading(&turned(0.0)).abs() < 1e-3);
        assert!(
            (heading(&turned(-90.0)) - 90.0).abs() < 1e-3,
            "right is 090"
        );
        assert!((heading(&turned(90.0)) - 270.0).abs() < 1e-3, "left is 270");
        assert!((heading(&turned(180.0)) - 180.0).abs() < 1e-3);
    }

    #[test]
    fn the_listing_is_made_up_and_the_same_every_time() {
        assert_eq!(listing(7), listing(7));
        assert_ne!(listing(7), listing(8));
        // An address, then an instruction.
        let line = listing(12);
        assert!(line.starts_with("0030  "), "{line}");
        assert!(line.len() > 10 && line.is_ascii(), "{line}");
    }

    #[test]
    fn churn_is_deterministic_and_changes_with_time() {
        assert_eq!(digits(1, 4, 7), digits(1, 4, 7));
        assert_ne!(digits(1, 4, 7), digits(1, 4, 8));
        assert_eq!(digits(1, 2, 0).len(), 9);
        assert!(
            digits(3, 3, 5)
                .chars()
                .all(|c| c.is_ascii_digit() || c == ' ')
        );
    }
}
