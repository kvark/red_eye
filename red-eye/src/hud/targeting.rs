//! What the T-800 is looking for, and whether it has found it.
//!
//! The wearer names a class ("track the motorcycle"); every confirmed track
//! of that class is a candidate, and one becomes the match. The match
//! sticks to its track while the track lives, so the lock does not hop
//! between two motorcycles from frame to frame.
//!
//! The tracker loses objects and finds them again as new tracks, often
//! within a few frames. A match outlives its track by [`HANDOVER`]: held
//! while nothing replaces it, and handed to a new track of the class
//! without starting over, so the lock does not replay its animation each
//! time.

use mar_core::perception::track::{Track, TrackId};
use mar_core::perception::{Label, Rect};

/// Seconds a match is held after its track is lost, and within which a new
/// track of the class takes it over as the same lock.
pub const HANDOVER: f32 = 1.0;

/// Where targeting is, with the time (seconds) it got there, which drives
/// the HUD's typing animations.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Phase {
    /// No target named.
    Idle,
    /// A target is named but nothing matching is in view.
    Searching { since: f32 },
    /// A confirmed track of the target class.
    Match { track: TrackId, since: f32 },
}

#[derive(Clone, Debug)]
pub struct Targeting {
    target: Option<Label>,
    /// Frames a track must be seen in before it can match.
    pub confirm_hits: u32,
    phase: Phase,
    /// Where the match was last seen, and when: a lost match is held, and
    /// handed over, from these.
    last_rect: Option<Rect>,
    last_seen: f32,
    /// When the lock began, kept through handovers.
    locked_since: f32,
}

impl Default for Targeting {
    fn default() -> Self {
        Self {
            target: None,
            confirm_hits: 2,
            phase: Phase::Idle,
            last_rect: None,
            last_seen: f32::NEG_INFINITY,
            locked_since: 0.0,
        }
    }
}

impl Targeting {
    pub fn target(&self) -> Option<Label> {
        self.target
    }

    pub fn phase(&self) -> Phase {
        self.phase
    }

    /// Name a new target, or clear it with `None`. Naming the current
    /// target again changes nothing.
    pub fn set_target(&mut self, target: Option<Label>, now: f32) {
        if target == self.target {
            return;
        }
        self.target = target;
        self.last_rect = None;
        self.last_seen = f32::NEG_INFINITY;
        self.phase = match target {
            Some(_) => Phase::Searching { since: now },
            None => Phase::Idle,
        };
    }

    /// Follow the latest tracks.
    pub fn update(&mut self, tracks: &[Track], now: f32) -> Phase {
        let Some(target) = self.target else {
            self.phase = Phase::Idle;
            return self.phase;
        };
        let candidates = || {
            tracks
                .iter()
                .filter(|t| t.label == target && t.is_confirmed(self.confirm_hits))
        };
        // Keep the matched track while it lives, even through a few
        // unconfirmed frames: the tracker already drops it once lost.
        if let Phase::Match { track, .. } = self.phase
            && let Some(t) = tracks.iter().find(|t| t.id == track)
        {
            self.last_rect = Some(t.rect);
            self.last_seen = now;
            return self.phase;
        }
        let recent = now - self.last_seen < HANDOVER;
        // The candidate over where the match was, when it was just lost;
        // else the largest: the nearest, most likely.
        let overlap = |t: &&Track| match self.last_rect {
            Some(ref r) if recent => t.rect.iou(r),
            _ => 0.0,
        };
        let best = candidates().max_by(|a, b| {
            (overlap(a), a.rect.area())
                .partial_cmp(&(overlap(b), b.rect.area()))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        self.phase = match (best, self.phase) {
            (Some(best), _) => {
                if !recent {
                    self.locked_since = now;
                }
                self.last_rect = Some(best.rect);
                self.last_seen = now;
                Phase::Match {
                    track: best.id,
                    since: self.locked_since,
                }
            }
            // Lost a moment ago: hold the lock.
            (None, Phase::Match { track, since }) if recent => Phase::Match { track, since },
            (None, Phase::Searching { since }) => Phase::Searching { since },
            (None, _) => Phase::Searching { since: now },
        };
        self.phase
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mar_core::perception::Rect;

    fn track(id: TrackId, label: u16, hits: u32, size: f32) -> Track {
        Track {
            id,
            label: Label(label),
            rect: Rect::new(0.1, 0.1, 0.1 + size, 0.1 + size),
            score: 0.9,
            hits,
            misses: 0,
            age: hits,
        }
    }

    const MOTORCYCLE: Label = Label(3);

    #[test]
    fn idle_without_a_target() {
        let mut t = Targeting::default();
        assert_eq!(t.update(&[track(1, 3, 5, 0.2)], 0.0), Phase::Idle);
    }

    #[test]
    fn searches_then_matches_the_largest_confirmed_candidate() {
        let mut t = Targeting::default();
        t.set_target(Some(MOTORCYCLE), 1.0);
        assert_eq!(t.update(&[], 1.5), Phase::Searching { since: 1.0 });
        // Unconfirmed, and wrong class: still searching.
        let tracks = [track(1, 3, 1, 0.3), track(2, 0, 9, 0.5)];
        assert_eq!(t.update(&tracks, 2.0), Phase::Searching { since: 1.0 });
        let tracks = [track(1, 3, 3, 0.1), track(3, 3, 3, 0.3)];
        assert_eq!(
            t.update(&tracks, 2.5),
            Phase::Match {
                track: 3,
                since: 2.5
            }
        );
    }

    #[test]
    fn the_match_sticks_to_its_track() {
        let mut t = Targeting::default();
        t.set_target(Some(MOTORCYCLE), 0.0);
        t.update(&[track(1, 3, 3, 0.1)], 1.0);
        // A bigger motorcycle appears: the lock stays.
        let tracks = [track(1, 3, 4, 0.1), track(2, 3, 3, 0.4)];
        assert_eq!(
            t.update(&tracks, 2.0),
            Phase::Match {
                track: 1,
                since: 1.0
            }
        );
        // The matched track is gone: the next candidate takes over, as the
        // same lock.
        assert_eq!(
            t.update(&[track(2, 3, 4, 0.4)], 2.5),
            Phase::Match {
                track: 2,
                since: 1.0
            }
        );
        // Lost with nothing to take over: held a moment, then searching.
        assert_eq!(
            t.update(&[], 3.0),
            Phase::Match {
                track: 2,
                since: 1.0
            }
        );
        assert_eq!(t.update(&[], 4.0), Phase::Searching { since: 4.0 });
        // Found again long after: a new lock.
        assert_eq!(
            t.update(&[track(5, 3, 3, 0.2)], 6.0),
            Phase::Match {
                track: 5,
                since: 6.0
            }
        );
    }

    #[test]
    fn a_handover_prefers_the_track_where_the_match_was() {
        let mut t = Targeting::default();
        t.set_target(Some(MOTORCYCLE), 0.0);
        // Matched at the top left.
        t.update(&[track(1, 3, 3, 0.2)], 1.0);
        // Lost; a bigger one elsewhere, and a new track over the old spot.
        let mut elsewhere = track(2, 3, 3, 0.3);
        elsewhere.rect = Rect::new(0.6, 0.6, 0.9, 0.9);
        let again = track(3, 3, 3, 0.19);
        assert_eq!(
            t.update(&[elsewhere, again], 1.3),
            Phase::Match {
                track: 3,
                since: 1.0
            }
        );
    }

    #[test]
    fn retargeting_restarts_the_search_and_clearing_idles() {
        let mut t = Targeting::default();
        t.set_target(Some(MOTORCYCLE), 0.0);
        t.update(&[track(1, 3, 3, 0.1)], 1.0);
        t.set_target(Some(MOTORCYCLE), 2.0);
        assert!(
            matches!(t.phase(), Phase::Match { .. }),
            "same target is a no-op"
        );
        t.set_target(Some(Label(0)), 2.0);
        assert_eq!(t.phase(), Phase::Searching { since: 2.0 });
        t.set_target(None, 3.0);
        assert_eq!(t.phase(), Phase::Idle);
    }
}
