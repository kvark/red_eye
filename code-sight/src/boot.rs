//! How CodeSight comes up: black, then the code raining in over the black,
//! and only then the room appearing under it, as if seen through the code.

/// How the view looks at a moment of the start.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Start {
    /// How much of the room is hidden under black, 0..1.
    pub dark: f32,
    /// The code's opacity, 0..1.
    pub code: f32,
}

impl Start {
    pub const DONE: Self = Self {
        dark: 0.0,
        code: 1.0,
    };
}

/// Seconds of black before the code, the code's fade in, and when the room
/// starts to show and how long it takes.
const BLACK: f32 = 0.4;
const CODE_IN: f32 = 1.2;
const ROOM_AT: f32 = 2.4;
const ROOM_IN: f32 = 1.2;

/// Seconds the start takes.
pub const DURATION: f32 = ROOM_AT + ROOM_IN;

fn ease(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The view `t` seconds into the start.
pub fn start(t: f32) -> Start {
    if t >= DURATION {
        return Start::DONE;
    }
    Start {
        dark: 1.0 - ease((t - ROOM_AT) / ROOM_IN),
        code: ease((t - BLACK) / CODE_IN),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn black_then_code_then_the_room() {
        assert_eq!(
            start(0.0),
            Start {
                dark: 1.0,
                code: 0.0
            }
        );
        // The code, still over black.
        let code = start(2.0);
        assert_eq!(code.dark, 1.0);
        assert!(code.code > 0.99);
        // The room coming through.
        let room = start(3.0);
        assert!(room.dark > 0.0 && room.dark < 1.0);
        assert_eq!(start(DURATION), Start::DONE);
        assert_eq!(start(100.0), Start::DONE);
    }
}
