//! Which chunks are in which place.
//!
//! The chunks of one size are kept in tiles of 8 by 8 by 8 places. A tile has a bit for each place that has a
//! chunk and lists only those, so an empty place costs a bit and a search skips it without looking.

use ahash::AHashMap;

use super::space::{is_box, touches, union, V3};
use super::Box3;

const BITS: u32 = 3;
const SIDE: i64 = 1 << BITS;
pub(crate) const NONE: u32 = u32::MAX;

struct Tile {
    place: [i64; 3],
    /// Bit `x + 8 * y` of word `z`.
    taken: [u64; 8],
    /// The first chunk of each taken place, in the order of their bits.
    first: Vec<u32>,
    /// Around the bounds of all of them. It does not shrink before the tile is empty.
    bounds: Box3,
}

impl Tile {
    fn rank(&self, z: usize, bit: u32) -> usize {
        let before: u32 = self.taken[..z].iter().map(|word| word.count_ones()).sum();
        (before + (self.taken[z] & ((1 << bit) - 1)).count_ones()) as usize
    }
}

fn split(place: [i64; 3]) -> ([i64; 3], usize, u32) {
    let [x, y, z] = place.map(|n| n & (SIDE - 1));
    (place.map(|n| n >> BITS), z as usize, (y << BITS | x) as u32)
}

/// The chunks of one size.
pub(crate) struct Level {
    pub size: i8,
    index: AHashMap<[i64; 3], u32>,
    tiles: Vec<Tile>,
    free: Vec<u32>,
    /// How far what a chunk holds sticks out of its cell at most.
    pub overhang: f64,
    pub chunks: u32,
    /// How many of them have something solid.
    pub solids: u32,
}

impl Level {
    pub fn new(size: i8) -> Self {
        Level {
            size,
            index: AHashMap::new(),
            tiles: Vec::new(),
            free: Vec::new(),
            overhang: 0.0,
            chunks: 0,
            solids: 0,
        }
    }

    /// The first chunk of a place; the others of the same place are linked from it.
    pub fn first(&self, place: [i64; 3]) -> u32 {
        let (tile, z, bit) = split(place);
        let Some(&tile) = self.index.get(&tile) else {
            return NONE;
        };
        let tile = &self.tiles[tile as usize];
        if tile.taken[z] >> bit & 1 == 0 {
            return NONE;
        }
        tile.first[tile.rank(z, bit)]
    }

    /// Make `chunk` the first of its place, and give the one that was.
    pub fn put_first(&mut self, place: [i64; 3], chunk: u32) -> u32 {
        let (at, z, bit) = split(place);
        let tile = *self.index.entry(at).or_insert_with(|| {
            let tile = Tile {
                place: at,
                taken: [0; 8],
                first: Vec::new(),
                bounds: NOWHERE,
            };
            match self.free.pop() {
                Some(free) => {
                    self.tiles[free as usize] = tile;
                    free
                }
                None => {
                    self.tiles.push(tile);
                    self.tiles.len() as u32 - 1
                }
            }
        });
        let tile = &mut self.tiles[tile as usize];
        let rank = tile.rank(z, bit);
        if tile.taken[z] >> bit & 1 == 0 {
            tile.taken[z] |= 1 << bit;
            tile.first.insert(rank, chunk);
            return NONE;
        }
        std::mem::replace(&mut tile.first[rank], chunk)
    }

    /// Nothing is in this place any more.
    pub fn clear(&mut self, place: [i64; 3]) {
        let (at, z, bit) = split(place);
        let Some(&index) = self.index.get(&at) else {
            return;
        };
        let tile = &mut self.tiles[index as usize];
        if tile.taken[z] >> bit & 1 == 0 {
            return;
        }
        let rank = tile.rank(z, bit);
        tile.first.remove(rank);
        tile.taken[z] &= !(1 << bit);
        if tile.first.is_empty() {
            self.index.remove(&at);
            self.free.push(index);
        }
    }

    /// A chunk in `place` has these bounds.
    pub fn cover(&mut self, place: [i64; 3], bounds: &Box3) {
        if let Some(&tile) = self.index.get(&split(place).0) {
            let of = &mut self.tiles[tile as usize].bounds;
            *of = if is_box(of) {
                union(of, bounds)
            } else {
                *bounds
            };
        }
    }

    /// The first chunk of every place.
    pub fn all(&self, mut each: impl FnMut(u32)) {
        for &tile in self.index.values() {
            self.tiles[tile as usize]
                .first
                .iter()
                .for_each(|&chunk| each(chunk));
        }
    }

    /// The first chunk of each place whose bounds could touch `within`; `side` is that of a cell.
    pub fn visit(&self, side: f64, within: &Box3, mut each: impl FnMut(u32)) {
        if self.chunks == 0 || !(0..3).all(|i| within.min[i] <= within.max[i]) {
            return;
        }
        if self.size == super::ChunkId::FIXED {
            // Its places say nothing about where it is.
            return self.all(each);
        }
        // A little more, against rounding far from the origin.
        let more = self.overhang + side * 1e-3;
        let from = within.min.map(|n| ((n - more) / side).floor() as i64);
        let to = within.max.map(|n| ((n + more) / side).floor() as i64);
        let (first, last) = (from.map(|n| n >> BITS), to.map(|n| n >> BITS));
        let mut look = |tile: &Tile| {
            if !touches(&tile.bounds, within) {
                return;
            }
            let part = |i: usize| {
                let start = tile.place[i] << BITS;
                let low = from[i].max(start) - start;
                let high = to[i].min(start + (SIDE - 1)) - start;
                (low, high)
            };
            let [(x0, x1), (y0, y1), (z0, z1)] = [part(0), part(1), part(2)];
            if x0 > x1 || y0 > y1 || z0 > z1 {
                return;
            }
            let row = (0xff_u64 >> (SIDE - 1 - (x1 - x0))) << x0;
            let mask = (y0..=y1).fold(0, |mask, y| mask | row << (y << BITS));
            for z in z0 as usize..=z1 as usize {
                let mut found = tile.taken[z] & mask;
                if found == 0 {
                    continue;
                }
                let start = tile.rank(z, 0);
                while found != 0 {
                    let bit = found.trailing_zeros();
                    found &= found - 1;
                    each(
                        tile.first
                            [start + (tile.taken[z] & ((1 << bit) - 1)).count_ones() as usize],
                    );
                }
            }
        };
        let many = (0..3)
            .map(|i| last[i] as f64 - first[i] as f64 + 1.0)
            .product::<f64>();
        // Without this a wide search over few chunks would look up mostly empty places.
        if many > self.index.len() as f64 {
            self.index
                .values()
                .for_each(|&tile| look(&self.tiles[tile as usize]));
            return;
        }
        for z in first[2]..=last[2] {
            for y in first[1]..=last[1] {
                for x in first[0]..=last[0] {
                    if let Some(&tile) = self.index.get(&[x, y, z]) {
                        look(&self.tiles[tile as usize]);
                    }
                }
            }
        }
    }
}

const NOWHERE: Box3 = Box3 {
    min: [f64::INFINITY; 3],
    max: [f64::NEG_INFINITY; 3],
};

pub(crate) fn cell(place: [i64; 3], side: f64) -> Box3 {
    Box3 {
        min: place.map(|n| n as f64 * side),
        max: place.map(|n| (n as f64 + 1.0) * side),
    }
}

/// How far `bounds` sticks out of the cell.
pub(super) fn overhang(place: [i64; 3], side: f64, bounds: &Box3) -> f64 {
    let cell = cell(place, side);
    let out: V3 = [0, 1, 2].map(|i| (cell.min[i] - bounds.min[i]).max(bounds.max[i] - cell.max[i]));
    out.into_iter().fold(0.0, f64::max)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, Rng, SeedableRng};
    use std::collections::{BTreeMap, BTreeSet};

    #[test]
    #[cfg_attr(miri, ignore = "too slow under Miri")]
    fn a_visit_finds_what_is_there_and_nothing_twice() {
        let mut rng = StdRng::seed_from_u64(5);
        let (mut level, mut there) = (Level::new(0), BTreeMap::new());
        for round in 0..20_000_u32 {
            let place = [0; 3].map(|_| rng.gen_range(-20..20_i64));
            if there.remove(&place).is_some() {
                level.clear(place);
                level.chunks -= 1;
                assert_eq!(level.first(place), NONE);
            } else {
                assert_eq!(level.put_first(place, round), NONE);
                level.cover(place, &cell(place, 4.0));
                level.chunks += 1;
                there.insert(place, round);
                assert_eq!(level.first(place), round);
            }
            if round % 100 != 0 {
                continue;
            }
            let min = [0; 3].map(|_| rng.gen_range(-100.0..100.0));
            let within = Box3 {
                min,
                max: min.map(|n| n + rng.gen_range(0.0..90.0)),
            };
            let mut found = BTreeSet::new();
            level.visit(4.0, &within, |chunk| assert!(found.insert(chunk)));
            // It may give a few whose cell is next to the box, never fewer.
            let inside = there
                .iter()
                .filter(|(place, _)| touches(&cell(**place, 4.0), &within));
            for (place, chunk) in inside {
                assert!(found.contains(chunk), "{place:?} is missing");
            }
            for (place, chunk) in &there {
                let near = touches(
                    &cell(*place, 4.0),
                    &super::super::space::grown(&within, 0.1),
                );
                assert!(near || !found.contains(chunk), "{place:?} is far away");
            }
        }
    }
}
