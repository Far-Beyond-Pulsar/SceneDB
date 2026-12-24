//! Which segments are in which column of cells.
//!
//! Columns are kept in tiles of 32 by 32, so what a player sees takes a few hash lookups, not one for each
//! column. The segments of a column are a linked list through an array, so a tile is plain numbers.

use ahash::AHashMap;

const BITS: u32 = 5;
const SIDE: i32 = 1 << BITS;
const NONE: u32 = u32::MAX;

struct Tile {
    first: Box<[u32]>,
    segments: u32,
}

#[derive(Default)]
pub(super) struct Grid {
    tiles: AHashMap<[i32; 2], Tile>,
    /// The next segment of the same column.
    next: Vec<u32>,
    pub segments: usize,
}

fn split(column: [i32; 2]) -> ([i32; 2], usize) {
    let [x, z] = column.map(|v| (v & SIDE - 1) as usize);
    (column.map(|v| v >> BITS), z << BITS | x)
}

impl Grid {
    pub fn insert(&mut self, column: [i32; 2], segment: u32) {
        let (tile, at) = split(column);
        let empty = || Tile { first: vec![NONE; (SIDE * SIDE) as usize].into(), segments: 0 };
        let tile = self.tiles.entry(tile).or_insert_with(empty);
        if self.next.len() <= segment as usize {
            self.next.resize(segment as usize + 1, NONE);
        }
        self.next[segment as usize] = std::mem::replace(&mut tile.first[at], segment);
        tile.segments += 1;
        self.segments += 1;
    }

    pub fn remove(&mut self, column: [i32; 2], segment: u32) {
        let (place, at) = split(column);
        let Some(tile) = self.tiles.get_mut(&place) else { return };
        let after = self.next[segment as usize];
        if tile.first[at] == segment {
            tile.first[at] = after;
        } else {
            let mut before = tile.first[at];
            while before != NONE && self.next[before as usize] != segment {
                before = self.next[before as usize];
            }
            if before == NONE {
                return;
            }
            self.next[before as usize] = after;
        }
        tile.segments -= 1;
        self.segments -= 1;
        if tile.segments == 0 {
            self.tiles.remove(&place);
        }
    }

    /// Every segment whose column is in the ranges, both ends included: `each(column, segment)`.
    pub fn visit(&self, x: (i32, i32), z: (i32, i32), mut each: impl FnMut([i32; 2], u32)) {
        let tiles = |(from, to): (i32, i32)| (from >> BITS, to >> BITS);
        let ((x0, x1), (z0, z1)) = (tiles(x), tiles(z));
        let side = |from: i32, to: i32| i64::from(to) - i64::from(from) + 1;
        let mut look = |place: [i32; 2], tile: &Tile| {
            let part = |range: (i32, i32), place: i32| {
                let start = place << BITS;
                (range.0.max(start), range.1.min(start + (SIDE - 1)))
            };
            let ((x0, x1), (z0, z1)) = (part(x, place[0]), part(z, place[1]));
            for z in z0..=z1 {
                let (_, row) = split([x0, z]);
                let row = &tile.first[row..=row + (x1 - x0) as usize];
                for (x, &first) in (x0..).zip(row) {
                    let mut segment = first;
                    while segment != NONE {
                        each([x, z], segment);
                        segment = self.next[segment as usize];
                    }
                }
            }
        };
        if side(x0, x1).saturating_mul(side(z0, z1)) > self.tiles.len() as i64 {
            let within = |place: &[i32; 2]| (x0..=x1).contains(&place[0]) && (z0..=z1).contains(&place[1]);
            self.tiles.iter().filter(|(place, _)| within(place)).for_each(|(place, tile)| look(*place, tile));
            return;
        }
        for z in z0..=z1 {
            for x in x0..=x1 {
                if let Some(tile) = self.tiles.get(&[x, z]) {
                    look([x, z], tile);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, Rng, SeedableRng};
    use std::collections::BTreeSet;

    #[test]
    fn a_visit_finds_what_is_in_the_ranges() {
        let mut rng = StdRng::seed_from_u64(3);
        let (mut grid, mut at) = (Grid::default(), vec![None; 500]);
        for round in 0..5_000 {
            let segment = rng.gen_range(0..at.len());
            match at[segment].take() {
                Some(column) => grid.remove(column, segment as u32),
                None => {
                    let column = [rng.gen_range(-70..70), rng.gen_range(-70..70)];
                    grid.insert(column, segment as u32);
                    at[segment] = Some(column);
                }
            }
            if round % 50 != 0 {
                continue;
            }
            let mut range = || {
                let from = rng.gen_range(-90..90);
                (from, from + rng.gen_range(0..60))
            };
            let far = (i32::MIN, i32::MAX);
            let (x, z) = if round % 500 == 0 { (far, far) } else { (range(), range()) };
            let mut found = BTreeSet::new();
            grid.visit(x, z, |column, segment| assert!(found.insert((column, segment))));
            let within = |[cx, cz]: [i32; 2]| (x.0..=x.1).contains(&cx) && (z.0..=z.1).contains(&cz);
            let there = at.iter().enumerate().filter_map(|(segment, column)| Some(((*column)?, segment as u32)));
            assert_eq!(found, there.filter(|(column, _)| within(*column)).collect());
            assert_eq!(grid.segments, at.iter().flatten().count());
        }
    }
}
