//! Turning on, taking damage and shutting down, as time-driven looks.
//!
//! - **Boot** (M12): black, then a dot that stretches into a line across
//!   the middle, which opens into the view with a flash and static; the
//!   view flickers a moment, and the HUD comes up after it.
//! - **Damage** (M13): the picture tears, bands of it thrown sideways and a
//!   wave running through, with static and dropouts; the HUD shakes.
//!   Passthrough is the compositor's and cannot be torn, so the app draws
//!   the camera's picture itself, torn, over it while this lasts.
//! - **Shutdown**: the view collapses to a line, the line to a dot, the dot
//!   fades, and it stays black until the next boot.
//!
//! Damage plays when the head is jolted ([`Jolt`]), and any of them when
//! asked by voice.
//!
//! Everything here is a function of the time since the effect began, so it
//! is tested without a GPU, and replays the same way every time.

use mar_core::projection::{Pose, conjugate, multiply};
use mar_core::render::Curtain;

/// What the view looks like at one moment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Look {
    pub curtain: Curtain,
    /// How torn the camera's picture is, 0 for not at all; while above 0
    /// the app draws the picture itself over passthrough.
    pub tear: f32,
    /// The HUD's opacity, and how far it is shaken off its place, in
    /// normalised device coordinates.
    pub hud: f32,
    pub shake: [f32; 2],
}

impl Look {
    pub const CLEAR: Self = Self {
        curtain: Curtain::OPEN,
        tear: 0.0,
        hud: 1.0,
        shake: [0.0, 0.0],
    };

    const OFF: Self = Self {
        curtain: Curtain::CLOSED,
        tear: 0.0,
        hud: 0.0,
        shake: [0.0, 0.0],
    };
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Effect {
    Boot,
    Damage,
    Shutdown,
}

impl From<mar_core::voice::Effect> for Effect {
    fn from(effect: mar_core::voice::Effect) -> Self {
        use mar_core::voice::Effect as Said;
        match effect {
            Said::Boot => Self::Boot,
            Said::Damage => Self::Damage,
            Said::Shutdown => Self::Shutdown,
        }
    }
}

impl Effect {
    /// From its name in the trigger file.
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "boot" | "on" | "power on" => Some(Self::Boot),
            "damage" | "wobble" | "glitch" => Some(Self::Damage),
            "shutdown" | "off" | "power off" => Some(Self::Shutdown),
            _ => None,
        }
    }

    /// Seconds it lasts; after a shutdown the view stays off.
    pub fn duration(self) -> f32 {
        match self {
            Self::Boot => 1.8,
            Self::Damage => 1.6,
            Self::Shutdown => 1.2,
        }
    }
}

/// The effect playing, if any, and whether the view is off.
#[derive(Clone, Copy, Debug)]
pub struct Effects {
    playing: Option<(Effect, f32)>,
    off: bool,
    /// When the last boot began.
    last_boot: Option<f32>,
}

impl Default for Effects {
    /// Off, until booted.
    fn default() -> Self {
        Self {
            playing: None,
            off: true,
            last_boot: None,
        }
    }
}

/// The red of the films' tube, for the glow and static.
const GLOW: [f32; 3] = [1.0, 0.55, 0.45];

/// A band's half-height thin enough to read as a line.
const LINE: f32 = 0.004;

fn ease_out(t: f32) -> f32 {
    1.0 - (1.0 - t.clamp(0.0, 1.0)).powi(3)
}

/// 0..1 across `from..to`.
fn span(t: f32, from: f32, to: f32) -> f32 {
    ((t - from) / (to - from)).clamp(0.0, 1.0)
}

/// A pseudo-random 0..1 per tick and stream, the same every replay.
fn noise(tick: u32, stream: u32) -> f32 {
    let mut h = tick.wrapping_mul(0x9E37_79B9) ^ stream.wrapping_mul(0x85EB_CA6B);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    (h & 0xffff) as f32 / 65535.0
}

impl Effects {
    /// Start `effect` at `now`. Damage plays only while the view is on; a
    /// boot while on replays it.
    pub fn start(&mut self, effect: Effect, now: f32) {
        if effect == Effect::Damage && self.off {
            return;
        }
        self.playing = Some((effect, now));
        self.off = false;
        if effect == Effect::Boot {
            self.last_boot = Some(now);
        }
    }

    /// When the last boot began, if the view has booted.
    pub fn last_boot(&self) -> Option<f32> {
        self.last_boot
    }

    /// Whether anything is playing, or the view is off.
    pub fn active(&self) -> bool {
        self.playing.is_some() || self.off
    }

    /// Whether an effect is playing.
    pub fn playing(&self) -> bool {
        self.playing.is_some()
    }

    /// The look at `now`, retiring a finished effect.
    pub fn look(&mut self, now: f32) -> Look {
        let Some((effect, since)) = self.playing else {
            return if self.off { Look::OFF } else { Look::CLEAR };
        };
        let t = now - since;
        if t >= effect.duration() {
            self.playing = None;
            self.off = effect == Effect::Shutdown;
            return self.look(now);
        }
        match effect {
            Effect::Boot => boot(t),
            Effect::Damage => damage(t),
            Effect::Shutdown => shutdown(t),
        }
    }
}

fn boot(t: f32) -> Look {
    let mut look = Look::OFF;
    look.curtain.glow_color = GLOW;
    if t < 0.15 {
        return look;
    }
    // A dot stretching into a line.
    let stretch = ease_out(span(t, 0.15, 0.35));
    // The line opening into the view.
    let opening = ease_out(span(t, 0.35, 0.75));
    look.curtain.open = [stretch.max(0.01), LINE + (1.0 - LINE) * opening];
    look.curtain.glow = 1.0 - 0.8 * opening;
    look.curtain.noise = 0.5 * (1.0 - span(t, 0.5, 1.4));
    // Flicker while it settles: dropouts at 15 Hz.
    if (0.75..1.5).contains(&t) {
        let tick = (t * 15.0) as u32;
        look.curtain.dim = if noise(tick, 1) > 0.6 { 0.45 } else { 0.0 };
    }
    if opening >= 1.0 {
        look.curtain.glow = 0.0;
    }
    look.hud = span(t, 1.0, 1.5);
    look
}

fn damage(t: f32) -> Look {
    let duration = Effect::Damage.duration();
    // Strong at once, easing off.
    let envelope = (1.0 - t / duration).powi(2);
    let tick = (t * 20.0) as u32;
    let mut look = Look::CLEAR;
    look.curtain.glow_color = GLOW;
    look.curtain.noise = 0.35 * envelope;
    look.curtain.dim = if noise(tick, 2) > 0.75 {
        0.6 * envelope
    } else {
        0.0
    };
    // Bursts of tearing over a steady wobble.
    let burst = if noise(tick, 3) > 0.5 { 1.0 } else { 0.4 };
    look.tear = envelope * burst;
    look.shake = [
        (noise(tick, 4) - 0.5) * 0.06 * envelope,
        (noise(tick, 5) - 0.5) * 0.04 * envelope,
    ];
    look.hud = 1.0 - 0.5 * envelope * noise(tick, 6);
    look
}

fn shutdown(t: f32) -> Look {
    let mut look = Look::OFF;
    look.curtain.glow_color = GLOW;
    // A flash, then the view collapsing to a line.
    let collapse = ease_out(span(t, 0.1, 0.45));
    // The line shrinking to a dot, and the dot fading.
    let shrink = ease_out(span(t, 0.45, 0.75));
    let fade = span(t, 0.75, 1.2);
    look.curtain.open = [1.0 - 0.99 * shrink, 1.0 - (1.0 - LINE) * collapse];
    look.curtain.glow = if t < 0.1 {
        0.0
    } else {
        collapse * (1.0 - fade)
    };
    look.curtain.dim = if t < 0.1 { 0.0 } else { 0.3 * collapse };
    look.curtain.noise = if t < 0.1 { 0.6 } else { 0.0 };
    look.hud = 1.0 - span(t, 0.0, 0.1);
    look
}

/// Notices the head jolted: turned or moved faster than people do when
/// they only look around, as when the headset is knocked or shaken. Damage
/// plays on it.
///
/// Speeds come from the head's pose frame to frame. A tracking hiccup can
/// jump the pose in one frame, so the speed must hold for
/// [`JOLT_FRAMES`]; and a pause between frames is no motion at all.
#[derive(Clone, Copy, Debug, Default)]
pub struct Jolt {
    last: Option<(Pose, f32)>,
    /// Frames in a row over the limits.
    over: u32,
    /// When it last fired.
    fired: Option<f32>,
    /// The fastest turn in the current window of [`PEAK_WINDOW`], degrees
    /// a second, and when the window began: to tune the limit by.
    peak: f32,
    window: f32,
}

/// Seconds the fastest turn is kept over, about a log line's period.
const PEAK_WINDOW: f32 = 5.0;

/// Degrees a second of turning, and metres a second of moving, that count
/// as a jolt.
pub const JOLT_TURN: f32 = 200.0;
pub const JOLT_SPEED: f32 = 2.0;
/// Frames in a row a jolt must hold for.
pub const JOLT_FRAMES: u32 = 2;
/// Seconds after one jolt before another can fire.
pub const JOLT_REST: f32 = 2.5;
/// A gap between frames longer than this is a pause, not motion.
const JOLT_GAP: f32 = 0.2;

impl Jolt {
    /// Follow the head to `head` at `now`; whether a jolt starts.
    pub fn update(&mut self, head: &Pose, now: f32) -> bool {
        let Some((last, then)) = self.last.replace((*head, now)) else {
            return false;
        };
        let dt = now - then;
        if dt <= 0.0 || dt > JOLT_GAP {
            self.over = 0;
            return false;
        }
        let turn = multiply(conjugate(last.orientation), head.orientation);
        let angle = 2.0 * turn[3].abs().min(1.0).acos();
        let turning = angle.to_degrees() / dt;
        let moved = (0..3)
            .map(|i| (head.position[i] - last.position[i]).powi(2))
            .sum::<f32>();
        let moving = moved.sqrt() / dt;
        if now - self.window >= PEAK_WINDOW {
            self.window = now;
            self.peak = 0.0;
        }
        self.peak = self.peak.max(turning);
        if turning < JOLT_TURN && moving < JOLT_SPEED {
            self.over = 0;
            return false;
        }
        self.over += 1;
        let rested = self.fired.is_none_or(|at| now - at >= JOLT_REST);
        if self.over >= JOLT_FRAMES && rested {
            self.fired = Some(now);
            return true;
        }
        false
    }

    /// The fastest turn of late, degrees a second.
    pub fn peak(&self) -> f32 {
        self.peak
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The head turned `degrees` about the vertical, at `x` metres.
    fn head(degrees: f32, x: f32) -> Pose {
        let half = degrees.to_radians() * 0.5;
        Pose {
            orientation: [0.0, half.sin(), 0.0, half.cos()],
            position: [x, 1.6, 0.0],
        }
    }

    #[test]
    fn a_fast_turn_jolts_and_looking_around_does_not() {
        let mut jolt = Jolt::default();
        let dt = 1.0 / 72.0;
        // Looking around at 90 degrees a second: nothing.
        for i in 0..72 {
            assert!(!jolt.update(&head(90.0 * i as f32 * dt, 0.0), i as f32 * dt));
        }
        assert!((jolt.peak() - 90.0).abs() < 1.0);
        // A whip of the head at 400 degrees a second: once, on its second
        // frame, then not again while it rests.
        let start = 2.0;
        let fired: Vec<bool> = (0..20)
            .map(|i| jolt.update(&head(400.0 * i as f32 * dt, 0.0), start + i as f32 * dt))
            .collect();
        assert_eq!(fired.iter().filter(|&&f| f).count(), 1);
        assert!(fired[2], "{fired:?}");
        // After its rest, another jolt fires again.
        let later = start + JOLT_REST + 1.0;
        jolt.update(&head(0.0, 0.0), later);
        jolt.update(&head(10.0, 0.0), later + dt);
        assert!(jolt.update(&head(20.0, 0.0), later + 2.0 * dt));
    }

    #[test]
    fn a_tracking_jump_or_a_pause_is_not_a_jolt() {
        let mut jolt = Jolt::default();
        let dt = 1.0 / 72.0;
        jolt.update(&head(0.0, 0.0), 0.0);
        // One frame's jump of the pose, then still.
        assert!(!jolt.update(&head(40.0, 0.5), dt));
        assert!(!jolt.update(&head(40.0, 0.5), 2.0 * dt));
        // A second's pause, with the head somewhere else after it.
        assert!(!jolt.update(&head(120.0, 1.0), 1.5));
        assert!(!jolt.update(&head(120.0, 1.0), 1.5 + dt));
    }

    #[test]
    fn being_knocked_sideways_jolts() {
        let mut jolt = Jolt::default();
        let dt = 1.0 / 72.0;
        // Three metres a second sideways.
        let fired = (0..4).any(|i| jolt.update(&head(0.0, 3.0 * i as f32 * dt), i as f32 * dt));
        assert!(fired);
    }

    #[test]
    fn it_starts_off_boots_open_and_shuts_down_to_black() {
        let mut e = Effects::default();
        assert_eq!(e.look(0.0), Look::OFF);
        // Damage cannot play while off.
        e.start(Effect::Damage, 0.0);
        assert_eq!(e.look(0.1), Look::OFF);
        e.start(Effect::Boot, 1.0);
        let early = e.look(1.05);
        assert_eq!(early.curtain.open, [0.0, 0.0], "black at first");
        let line = e.look(1.34);
        assert!(
            line.curtain.open[1] < 0.05 && line.curtain.open[0] > 0.9,
            "{line:?}"
        );
        assert!(line.curtain.glow > 0.5, "the line glows");
        assert_eq!(e.look(3.0), Look::CLEAR);
        assert!(!e.active());

        e.start(Effect::Shutdown, 4.0);
        let line = e.look(4.5);
        assert!(line.curtain.open[1] < 0.01, "collapsed to a line: {line:?}");
        let dot = e.look(4.8);
        assert!(dot.curtain.open[0] < 0.05, "shrunk to a dot: {dot:?}");
        assert_eq!(e.look(5.5), Look::OFF);
        assert_eq!(e.look(60.0), Look::OFF, "stays off");
        assert!(e.active());
    }

    #[test]
    fn damage_tears_then_clears() {
        let mut e = Effects::default();
        e.start(Effect::Boot, 0.0);
        e.look(5.0);
        e.start(Effect::Damage, 5.0);
        let hit = e.look(5.05);
        assert!(hit.tear > 0.3, "{hit:?}");
        assert!(hit.curtain.noise > 0.2);
        // Over its course it shakes, and its tearing weakens.
        let late = e.look(6.4);
        assert!(late.tear < hit.tear);
        assert_eq!(e.look(7.0), Look::CLEAR);
        // The same moment looks the same every time.
        e.start(Effect::Damage, 10.0);
        let again = e.look(10.05);
        assert_eq!(again, hit);
    }

    #[test]
    fn effects_are_named_in_the_trigger_file() {
        assert_eq!(Effect::from_name("boot\n"), Some(Effect::Boot));
        assert_eq!(Effect::from_name("Wobble"), Some(Effect::Damage));
        assert_eq!(Effect::from_name(" shutdown "), Some(Effect::Shutdown));
        assert_eq!(Effect::from_name("dance"), None);
    }
}
