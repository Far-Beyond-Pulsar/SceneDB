//! What play changed of each chunk, and whose it is to change.

use ahash::AHashMap;

use super::space::{centre, contains, is_box, V3, ZERO};
use super::{tiles, Box3, ChunkId, ChunkRecord, FrameKey, NotMine};

#[derive(Default)]
pub(super) struct Records {
    /// By id, whether or not the chunk is known: a frame's chunks may not be listed while its records are held.
    records: AHashMap<ChunkId, ChunkRecord>,
    /// The regions of each frame, the latest last.
    regions: AHashMap<FrameKey, Vec<(Box3, bool)>>,
}

impl Records {
    pub fn set_authority(&mut self, frame: FrameKey, within: Box3, mine: bool) {
        // An unbounded box is a sensible way to say everywhere.
        if (0..3).any(|i| {
            within.min[i].is_nan() || within.max[i].is_nan() || within.min[i] > within.max[i]
        }) {
            return;
        }
        let regions = self.regions.entry(frame).or_default();
        // Nobody can see those under it any more, so the list does not grow with every hand-over.
        regions.retain(|(region, _)| !contains(&within, region));
        regions.push((within, mine));
    }

    /// `side` is that of the chunk's cell.
    pub fn is_mine(&self, chunk: &ChunkId, side: f64) -> bool {
        let Some(regions) = self.regions.get(&chunk.frame) else {
            return true;
        };
        let at: V3 = if chunk.size == ChunkId::FIXED {
            ZERO
        } else {
            centre(&tiles::cell(chunk.place, side))
        };
        let holds = |region: &Box3| (0..3).all(|i| region.min[i] <= at[i] && at[i] < region.max[i]);
        regions
            .iter()
            .rev()
            .find(|(region, _)| holds(region))
            .is_none_or(|(_, mine)| *mine)
    }

    pub fn put(
        &mut self,
        chunk: ChunkId,
        mut record: ChunkRecord,
        mine: bool,
    ) -> Result<(), NotMine> {
        if !mine {
            return Err(NotMine);
        }
        if let Some(before) = self.records.get(&chunk) {
            record.version = record.version.max(before.version.saturating_add(1));
        }
        self.records.insert(chunk, record);
        Ok(())
    }

    pub fn receive(&mut self, chunk: ChunkId, record: ChunkRecord) {
        if self
            .records
            .get(&chunk)
            .is_none_or(|before| record.version > before.version)
        {
            self.records.insert(chunk, record);
        }
    }

    pub fn take(&mut self, chunk: &ChunkId) -> Option<ChunkRecord> {
        self.records.remove(chunk)
    }

    pub fn get(&self, chunk: &ChunkId) -> Option<&ChunkRecord> {
        self.records.get(chunk)
    }

    pub fn drop_tag(&mut self, tag: super::Tag) {
        self.records.retain(|chunk, _| chunk.tag != tag);
    }
}

/// The box a chunk is given by, or its cell when that is not one.
pub(super) fn sound(bounds: &Box3, cell: Box3) -> Box3 {
    if is_box(bounds) {
        *bounds
    } else {
        cell
    }
}
