//! People and things as code: the tracked objects the surfaces' code
//! marks, bright and dense against the sparse code of the room.
//!
//! A glyph cell belongs to an object when its middle falls in the object's
//! box, as the camera saw it when the box was detected, and at the
//! object's depth: so the wall seen past a person inside their box stays
//! the room's, and the object stands out as a shape made of glyphs.

use mar_core::perception::Category;
use mar_core::perception::track::Track;

/// Marks the shader takes at most.
pub const MAX_MARKS: usize = 8;

/// Frames a track must be seen in before it is marked.
const CONFIRM_HITS: u32 = 2;

/// A tracked object as the code marks it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mark {
    /// Its box in the camera image, `[min x, min y, max x, max y]`,
    /// normalised, as detected.
    pub rect: [f32; 4],
    /// The depths along the camera's axis it spans, in metres.
    pub near: f32,
    pub far: f32,
    /// How strongly it shows, 0..1: people most.
    pub strength: f32,
}

/// The objects to mark among `tracks`, given each one's depth along the
/// camera's axis where the headset's depth reaches it: confirmed tracks
/// with a depth, people first and then the largest, at most
/// [`MAX_MARKS`]. Each spans a band around its depth as thick as a person,
/// or a sixth of its depth when farther, as the depth grows coarser.
pub fn marks(tracks: &[Track], depth_of: impl Fn(&Track) -> Option<f32>) -> Vec<Mark> {
    let mut chosen: Vec<(bool, f32, Mark)> = tracks
        .iter()
        .filter(|t| t.is_confirmed(CONFIRM_HITS))
        .filter_map(|t| {
            let s = depth_of(t)?;
            let person = t.label.category() == Category::Person;
            let half = (s / 6.0).max(0.3);
            let mark = Mark {
                rect: [t.rect.min[0], t.rect.min[1], t.rect.max[0], t.rect.max[1]],
                near: (s - half).max(0.05),
                far: s + half,
                strength: if person { 1.0 } else { 0.7 },
            };
            Some((person, t.rect.area(), mark))
        })
        .collect();
    chosen.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.total_cmp(&a.1)));
    chosen.truncate(MAX_MARKS);
    chosen.into_iter().map(|(_, _, mark)| mark).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use mar_core::perception::{Label, Rect};

    fn track(id: u32, label: &str, hits: u32, size: f32) -> Track {
        Track {
            id,
            label: Label::from_name(label).unwrap(),
            rect: Rect::new(0.1, 0.1, 0.1 + size, 0.1 + size),
            score: 0.9,
            hits,
            misses: 0,
            age: hits,
        }
    }

    #[test]
    fn people_first_then_the_largest_with_a_depth() {
        let tracks = [
            track(1, "chair", 5, 0.5),
            track(2, "person", 5, 0.2),
            // Seen once: not yet.
            track(3, "person", 1, 0.4),
            // No depth for it.
            track(4, "cup", 5, 0.6),
            track(5, "teddy bear", 5, 0.3),
        ];
        let depth = |t: &Track| (t.label != Label::from_name("cup").unwrap()).then_some(2.4);
        let marks = marks(&tracks, depth);
        assert_eq!(marks.len(), 3);
        assert_eq!(marks[0].strength, 1.0, "the person first");
        assert!(marks[0].rect[2] - marks[0].rect[0] < 0.25);
        assert!(marks[1].rect[2] - marks[1].rect[0] > 0.45, "then the chair");
        for m in &marks {
            assert!(
                m.near < 2.4 && m.far > 2.4 && m.far - m.near >= 0.6,
                "{m:?}"
            );
        }
    }

    #[test]
    fn no_more_marks_than_the_shader_takes() {
        let tracks: Vec<Track> = (0..20).map(|i| track(i, "person", 3, 0.1)).collect();
        assert_eq!(marks(&tracks, |_| Some(1.0)).len(), MAX_MARKS);
    }
}
