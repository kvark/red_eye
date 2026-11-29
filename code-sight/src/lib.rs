//! CodeSight: the world seen as falling green code, a MAR app.
//!
//! An original take on a "seeing the code" look: the passthrough dimmed to
//! a dark green, and over it columns of glyphs raining down, brighter and
//! denser where the camera sees edges and light, so the room shows through
//! the code as shapes of code. The code lies on the room's surfaces, from
//! the headset's depth, in stereo, at one density on screen. The glyphs are
//! made up from strokes; no film's glyph set, font or footage is used. The
//! XR app around it is `mar-shell`; the camera, placement and passes are
//! `mar-core`'s.
//!
//! ```text
//! cargo apk run --manifest-path code-sight/Cargo.toml --release --lib --no-logcat
//! adb shell pm grant rust.code_sight_xr horizonos.permission.HEADSET_CAMERA
//! ```

pub mod boot;
pub mod look;
pub mod objects;
pub mod rain;
pub mod surface;

#[cfg(target_os = "android")]
mod app;
