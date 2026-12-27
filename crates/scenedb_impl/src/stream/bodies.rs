//! What moves, and the solid chunks around it.
//!
//! Most bodies lie still or go where they were going, so what a body needs is looked up again only once it went
//! another way or for a while.

use super::frames::Frames;
use super::space::{dot, grown, is_finite, sub, Path, V3};
use super::tiles::NONE;
use super::{Body, Box3, Channels, Node};

/// The seconds of a body's motion for which its ground is brought in ahead. A guess at what reading a chunk takes at
/// worst.
pub(super) const AHEAD_SECONDS: f64 = 2.0;
/// The seconds for which it comes before everything else. A guess: a few steps of a host that is slow.
const NOW_SECONDS: f64 = 0.5;
/// This much further around a body is looked at, for what pushes it all of a sudden. A guess, in the frame's units.
const AROUND: f64 = 4.0;
/// A body may be this far off the way it was going before its chunks are looked for again. A guess: more makes
/// looks fewer and brings in more around each body.
const SLACK: f64 = 2.0;
/// The seconds it may go on that way before they are. A guess, as for [`SLACK`].
const GOES_ON_SECONDS: f64 = 0.25;
/// Its multiples are spread evenly between whole numbers.
const GOLDEN: f64 = 0.618_033_988_749_895;
/// A body lets go of a chunk this share of a smallest cell further off, so one at the edge does not come and go.
/// The share is a guess.
const LEAVE_BEYOND: f64 = 0.25;

/// How much a chunk is needed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Need {
    /// It comes before everything else.
    Now,
    Soon,
    /// It is wanted by nobody in particular: a fixed chunk.
    Always,
    /// It stays if it is there.
    Stay,
}

/// A body as it was when its chunks were looked for.
#[derive(Default)]
pub(super) struct Known {
    given: Option<Body>,
    /// It in each frame it could reach something solid in.
    seen: Vec<(u32, V3, V3)>,
    pub needs: Vec<(u32, Need)>,
}

/// Whether what moved so before still goes that way.
fn goes_on((was, old): (V3, V3), (at, velocity): (V3, V3), share: f64) -> bool {
    let moved = sub(at, was);
    let speed = dot(old, old);
    let seconds = if speed > 0.0 {
        (dot(moved, old) / speed).max(0.0)
    } else {
        0.0
    };
    seconds <= GOES_ON_SECONDS * share
        && (0..3).all(|i| {
            (moved[i] - old[i] * seconds).abs() + (velocity[i] - old[i]).abs() * AHEAD_SECONDS
                <= SLACK
        })
}

/// Each body has a time of its own, so they do not all look at once.
pub(super) fn share(number: usize) -> f64 {
    0.5 + (number as f64 * GOLDEN).fract() * 0.5
}

fn margin(body: &Body) -> f64 {
    body.radius.max(0.0) + AROUND + SLACK
}

/// `each(frame, at, velocity)` for the frames with something solid that `body` could reach.
pub(super) fn carry(
    frames: &Frames,
    body: &Body,
    seconds: f64,
    margin: f64,
    each: &mut dyn FnMut(u32, V3, V3) -> bool,
) -> bool {
    let sound = is_finite(&body.position) && is_finite(&body.velocity) && body.radius.is_finite();
    let Some(frame) = frames.find_live(body.frame).filter(|_| sound) else {
        return true;
    };
    frames.carry(
        frame,
        (body.position, body.velocity),
        seconds,
        margin,
        &mut |frame, at, velocity| {
            frames.list[frame as usize].solids == 0 || each(frame, at, velocity)
        },
    )
}

impl Known {
    /// Look again whether or not it moved.
    pub fn forget_place(&mut self) {
        self.given = None;
    }

    /// Whether what it needed holds for `body`; `moved` says that frames did.
    pub fn holds(&self, frames: &Frames, body: &Body, share: f64, moved: bool) -> bool {
        let Some(was) = &self.given else { return false };
        if was.frame != body.frame || was.radius != body.radius {
            return false;
        }
        if !moved {
            // A number that is not finite is never equal nor near, and needs nothing each time.
            return was == body
                || goes_on(
                    (was.position, was.velocity),
                    (body.position, body.velocity),
                    share,
                );
        }
        let mut same = 0;
        let ahead = AHEAD_SECONDS + GOES_ON_SECONDS;
        carry(
            frames,
            body,
            ahead,
            margin(body),
            &mut |frame, at, velocity| {
                let before = self.seen.iter().find(|(seen, ..)| *seen == frame);
                let goes =
                    before.is_some_and(|&(_, was, old)| goes_on((was, old), (at, velocity), share));
                same += usize::from(goes);
                goes
            },
        ) && same == self.seen.len()
    }

    /// Look for its chunks.
    pub fn look(&mut self, ground: &Ground, body: &Body) {
        self.given = Some(*body);
        self.seen.clear();
        self.needs.clear();
        let ahead = AHEAD_SECONDS + GOES_ON_SECONDS;
        let seen = &mut self.seen;
        carry(
            ground.frames,
            body,
            ahead,
            margin(body),
            &mut |frame, at, velocity| {
                seen.push((frame, at, velocity));
                true
            },
        );
        for &(frame, at, velocity) in &self.seen {
            let path = Path {
                at,
                velocity,
                seconds: ahead,
            };
            ground.near(
                frame,
                &path,
                |channel| {
                    margin(body) + ground.channels.get(channel).config.cell_size * LEAVE_BEYOND
                },
                |chunk, bounds, stay| {
                    let need = if path.passes(NOW_SECONDS + GOES_ON_SECONDS, margin(body), bounds) {
                        Need::Now
                    } else if path.passes(ahead, margin(body), bounds) {
                        Need::Soon
                    } else if path.passes(ahead, stay, bounds) {
                        Need::Stay
                    } else {
                        return;
                    };
                    self.needs.push((chunk, need));
                },
            );
        }
    }
}

/// What it takes to find solid chunks.
pub(super) struct Ground<'a> {
    pub frames: &'a Frames,
    pub nodes: &'a [Node],
    pub solids: &'a [Box3],
    pub channels: &'a Channels,
}

impl Ground<'_> {
    /// Every solid chunk of `frame` near `path`: `each(chunk, its solid box, the margin)`.
    pub fn near(
        &self,
        frame: u32,
        path: &Path,
        margin: impl Fn(u8) -> f64,
        mut each: impl FnMut(u32, &Box3, f64),
    ) {
        for layer in &self.frames.list[frame as usize].layers {
            let margin = margin(layer.channel);
            let within = grown(&path.bounds(), margin);
            for level in layer.levels.iter().filter(|level| level.solids > 0) {
                let side = self.channels.side(layer.channel, level.size);
                level.visit(side, &within, |mut chunk| {
                    while chunk != NONE {
                        let node = &self.nodes[chunk as usize];
                        if let Some(bounds) = self.solids.get(node.solid as usize) {
                            each(chunk, bounds, margin);
                        }
                        chunk = node.next;
                    }
                });
            }
        }
    }
}
