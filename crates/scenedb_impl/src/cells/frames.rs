//! Which segments are where: the cells of each frame, and where each frame is in the world.
//!
//! The cells of a frame are kept in the tiles of the streaming grid ([`crate::stream::tiles`]), so what a player
//! sees takes a few hash lookups. The segments of a cell are a linked list through an array.

use ahash::AHashMap;
use pulsar_scenedb::stream::{Box3, FrameKey};

use super::{Anchor, Cell};
use crate::stream::tiles::{self, Level, NONE};

type V3 = [f64; 3];

/// An anchor that is not where the world is, with the way back.
#[derive(Clone, Copy)]
struct Placed {
    anchor: Anchor,
    /// The rows of the inverse of the axes.
    back: [V3; 3],
}

fn dot(a: V3, b: V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: V3, b: V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

impl Placed {
    /// `None`: not finite, or the axes are flat.
    fn new(anchor: Anchor) -> Option<Self> {
        let [x, y, z] = anchor.axes;
        let size = dot(x, cross(y, z));
        let finite = anchor.origin.iter().chain(anchor.axes.iter().flatten()).all(|v| v.is_finite());
        if !finite || !(size.is_finite() && size.abs() > 1e-12) {
            return None;
        }
        let back = [cross(y, z), cross(z, x), cross(x, y)].map(|row| row.map(|v| v / size));
        Some(Self { anchor, back })
    }

    fn local(&self, point: V3) -> V3 {
        let from = [0, 1, 2].map(|i| point[i] - self.anchor.origin[i]);
        self.back.map(|row| dot(row, from))
    }

    /// How long a way in the frame is in the world, squared.
    fn length2(&self, way: V3) -> f64 {
        let axes = &self.anchor.axes;
        let world = [0, 1, 2].map(|i| axes[0][i] * way[0] + axes[1][i] * way[1] + axes[2][i] * way[2]);
        dot(world, world)
    }
}

struct Frame {
    key: FrameKey,
    placed: Option<Placed>,
    cells: Level,
    segments: usize,
}

pub(super) struct Frames {
    side: f64,
    /// How far an object may be out of its cell.
    overhang: f64,
    /// The world is the first. One that is empty and not anchored is used again.
    frames: Vec<Frame>,
    index: AHashMap<FrameKey, u32>,
    free: Vec<u32>,
    /// The next segment of the same cell.
    next: Vec<u32>,
    pub segments: usize,
}

fn place(cell: Cell) -> [i64; 3] {
    cell.0.map(i64::from)
}

fn frame(key: FrameKey, side: f64, overhang: f64) -> Frame {
    let mut cells = Level::new(0);
    cells.overhang = overhang;
    Frame { key, placed: None, cells, segments: 0 }
}

impl Frames {
    pub fn new(side: f64, overhang: f64) -> Self {
        let world = FrameKey::default();
        Self {
            side,
            overhang,
            frames: vec![frame(world, side, overhang)],
            index: std::iter::once((world, 0)).collect(),
            free: Vec::new(),
            next: Vec::new(),
            segments: 0,
        }
    }

    fn number(&mut self, key: FrameKey) -> u32 {
        if let Some(&number) = self.index.get(&key) {
            return number;
        }
        let new = frame(key, self.side, self.overhang);
        let number = match self.free.pop() {
            Some(number) => {
                self.frames[number as usize] = new;
                number
            }
            None => {
                self.frames.push(new);
                self.frames.len() as u32 - 1
            }
        };
        self.index.insert(key, number);
        number
    }

    fn drop_unused(&mut self, number: u32) {
        let frame = &self.frames[number as usize];
        if number != 0 && frame.segments == 0 && frame.placed.is_none() && self.index.remove(&frame.key).is_some() {
            self.free.push(number);
        }
    }

    pub fn set_anchor(&mut self, key: FrameKey, anchor: Option<Anchor>) {
        if key == FrameKey::default() {
            return;
        }
        let number = self.number(key);
        self.frames[number as usize].placed = anchor.and_then(Placed::new);
        self.drop_unused(number);
    }

    /// The number of the frame, which the segment keeps.
    pub fn insert(&mut self, key: FrameKey, cell: Cell, segment: u32) -> u32 {
        let number = self.number(key);
        if self.next.len() <= segment as usize {
            self.next.resize(segment as usize + 1, NONE);
        }
        let (at, side, overhang) = (place(cell), self.side, self.overhang);
        let frame = &mut self.frames[number as usize];
        let cube = tiles::cell(at, side);
        self.next[segment as usize] = frame.cells.put_first(at, segment);
        frame.cells.cover(at, &Box3 { min: cube.min.map(|v| v - overhang), max: cube.max.map(|v| v + overhang) });
        // `Level` looks at nothing while this is 0.
        frame.cells.chunks += 1;
        frame.segments += 1;
        self.segments += 1;
        number
    }

    pub fn remove(&mut self, number: u32, cell: Cell, segment: u32) {
        let at = place(cell);
        let Some(frame) = self.frames.get_mut(number as usize) else { return };
        let first = frame.cells.first(at);
        if first == NONE {
            return;
        }
        let after = self.next[segment as usize];
        if first == segment {
            if after == NONE {
                frame.cells.clear(at);
            } else {
                frame.cells.put_first(at, after);
            }
        } else {
            let mut before = first;
            while before != NONE && self.next[before as usize] != segment {
                before = self.next[before as usize];
            }
            if before == NONE {
                return;
            }
            self.next[before as usize] = after;
        }
        frame.cells.chunks -= 1;
        frame.segments -= 1;
        self.segments -= 1;
        self.drop_unused(number);
    }

    /// Every segment of a cell that may be within `radius` of `point`, and maybe a few more.
    pub fn visit(&self, point: V3, radius: f64, mut each: impl FnMut(u32)) {
        for frame in self.frames.iter().filter(|frame| frame.segments != 0) {
            let (centre, half) = match &frame.placed {
                None => (point, [radius; 3]),
                // Around the ball of `radius`, as it is in the frame.
                Some(placed) => (placed.local(point), placed.back.map(|row| radius * dot(row, row).sqrt())),
            };
            let within = Box3 {
                min: [0, 1, 2].map(|i| centre[i] - half[i]),
                max: [0, 1, 2].map(|i| centre[i] + half[i]),
            };
            frame.cells.visit(self.side, &within, |first| {
                let mut segment = first;
                while segment != NONE {
                    each(segment);
                    segment = self.next[segment as usize];
                }
            });
        }
    }

    /// How far `point`, in the world, is from the nearest place an object of `cell` of this frame can be, squared.
    #[inline]
    pub fn distance2(&self, point: V3, number: u32, cell: Cell) -> f64 {
        let placed = self.frames.get(number as usize).and_then(|frame| frame.placed.as_ref());
        let point = placed.map_or(point, |placed| placed.local(point));
        let (size, out) = (self.side, self.overhang);
        let off = [0, 1, 2].map(|i| {
            let low = f64::from(cell.0[i]) * size - out;
            let past = point[i] - (low + size + 2.0 * out);
            // Which way the nearest place is, for axes that are not at right angles.
            if point[i] < low { low - point[i] } else if past > 0.0 { -past } else { 0.0 }
        });
        match placed {
            None => dot(off, off),
            Some(placed) => placed.length2(off),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, Rng, SeedableRng};
    use std::collections::BTreeSet;

    #[test]
    #[cfg_attr(miri, ignore = "too slow under Miri")]
    fn a_visit_finds_the_segments_near_in_the_world() {
        let mut rng = StdRng::seed_from_u64(3);
        let (mut frames, mut at) = (Frames::new(10.0, 1.0), vec![None; 500]);
        // Turned a quarter about y, twice as large, and far away.
        let anchor = Anchor { origin: [1e6, 0.0, 0.0], axes: [[0.0, 0.0, -2.0], [0.0, 2.0, 0.0], [2.0, 0.0, 0.0]] };
        frames.set_anchor(FrameKey(7), Some(anchor));
        for round in 0..5_000 {
            let segment = rng.gen_range(0..at.len());
            match at[segment].take() {
                Some((number, cell, _)) => frames.remove(number, cell, segment as u32),
                None => {
                    let cell = Cell([0; 3].map(|_| rng.gen_range(-20..20)));
                    let key = FrameKey(if rng.gen_range(0..2) == 0 { 0 } else { 7 });
                    at[segment] = Some((frames.insert(key, cell, segment as u32), cell, key));
                }
            }
            if round % 100 != 0 {
                continue;
            }
            let near_anchor = if round % 200 == 0 { 1e6 } else { 0.0 };
            let point = [near_anchor + rng.gen_range(-200.0..200.0), 0.0, rng.gen_range(-200.0..200.0)];
            let mut found = BTreeSet::new();
            frames.visit(point, 100.0, |segment| assert!(found.insert(segment)));
            for (segment, there) in at.iter().enumerate() {
                let Some((number, cell, _)) = there else { continue };
                if frames.distance2(point, *number, *cell) <= 100.0 * 100.0 {
                    assert!(found.contains(&(segment as u32)), "{segment} is missing");
                }
            }
            assert_eq!(frames.segments, at.iter().flatten().count());
        }
    }
}
