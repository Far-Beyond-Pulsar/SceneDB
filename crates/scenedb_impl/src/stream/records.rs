//! What play changed of each chunk, and whose it is to change.

use ahash::AHashMap;

use super::space::{centre, contains, is_box, V3, ZERO};
use super::{tiles, Box3, ChunkId, ChunkRecord, FrameKey, RecordRefused};

pub(super) struct Records {
    /// By id, whether or not the chunk is known: a frame's chunks may not be listed while its records are held.
    records: AHashMap<ChunkId, ChunkRecord>,
    /// What they take, as [`size_of_record`] counts it.
    bytes: u64,
    limit: u64,
    /// The regions of each frame, the latest last.
    regions: AHashMap<FrameKey, Vec<(Box3, bool)>>,
}

impl Default for Records {
    fn default() -> Self {
        Records {
            records: AHashMap::new(),
            bytes: 0,
            limit: u64::MAX,
            regions: AHashMap::new(),
        }
    }
}

/// A record without content takes memory too, so that a limit bounds their number.
fn size_of_record(record: &ChunkRecord) -> u64 {
    (std::mem::size_of::<(ChunkId, ChunkRecord)>() + record.bytes.len()) as u64
}

/// An unbounded box is a sensible way to say everywhere.
fn is_region(within: &Box3) -> bool {
    // False for what is not a number.
    (0..3).all(|i| within.min[i] <= within.max[i])
}

/// `side` is that of the chunk's cell.
fn holds(region: &Box3, chunk: &ChunkId, side: f64) -> bool {
    let at: V3 = if chunk.size == ChunkId::FIXED {
        ZERO
    } else {
        centre(&tiles::cell(chunk.place, side))
    };
    (0..3).all(|i| region.min[i] <= at[i] && at[i] < region.max[i])
}

impl Records {
    pub fn set_authority(&mut self, frame: FrameKey, within: Box3, mine: bool) {
        if !is_region(&within) {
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
        regions
            .iter()
            .rev()
            .find(|(region, _)| holds(region, chunk, side))
            .is_none_or(|(_, mine)| *mine)
    }

    pub fn put(
        &mut self,
        chunk: ChunkId,
        mut record: ChunkRecord,
        mine: bool,
    ) -> Result<(), RecordRefused> {
        if !mine {
            return Err(RecordRefused::NotMine);
        }
        if let Some(before) = self.records.get(&chunk) {
            record.version = record.version.max(before.version.saturating_add(1));
        }
        self.keep(chunk, record)
    }

    pub fn receive(&mut self, chunk: ChunkId, record: ChunkRecord) -> Result<(), RecordRefused> {
        let before = self.records.get(&chunk);
        if before.is_some_and(|before| record.version <= before.version) {
            return Err(RecordRefused::NotNewer);
        }
        self.keep(chunk, record)
    }

    /// In place of the one that is there, unless it takes more than there is room for.
    fn keep(&mut self, chunk: ChunkId, record: ChunkRecord) -> Result<(), RecordRefused> {
        let others = self.bytes - self.records.get(&chunk).map_or(0, size_of_record);
        let bytes = others + size_of_record(&record);
        if bytes > self.limit && bytes > self.bytes {
            return Err(RecordRefused::Full);
        }
        self.records.insert(chunk, record);
        self.bytes = bytes;
        Ok(())
    }

    pub fn take(&mut self, chunk: &ChunkId) -> Option<ChunkRecord> {
        let record = self.records.remove(chunk)?;
        self.bytes -= size_of_record(&record);
        Some(record)
    }

    pub fn visit(&self, each: &mut dyn FnMut(ChunkId, &ChunkRecord)) {
        for (chunk, record) in &self.records {
            each(*chunk, record);
        }
    }

    /// `side` gives that of a chunk's cell.
    pub fn visit_in(
        &self,
        frame: FrameKey,
        within: &Box3,
        side: impl Fn(&ChunkId) -> f64,
        each: &mut dyn FnMut(ChunkId, &ChunkRecord),
    ) {
        for (chunk, record) in &self.records {
            if chunk.frame == frame && holds(within, chunk, side(chunk)) {
                each(*chunk, record);
            }
        }
    }

    /// As [`Self::visit_in`]. Gives how many went.
    pub fn drop_in(
        &mut self,
        frame: FrameKey,
        within: &Box3,
        side: impl Fn(&ChunkId) -> f64,
    ) -> usize {
        self.drop_if(|chunk| chunk.frame == frame && holds(within, chunk, side(chunk)))
    }

    fn drop_if(&mut self, goes: impl Fn(&ChunkId) -> bool) -> usize {
        let before = self.records.len();
        let bytes = &mut self.bytes;
        self.records.retain(|chunk, record| {
            let goes = goes(chunk);
            if goes {
                *bytes -= size_of_record(record);
            }
            !goes
        });
        before - self.records.len()
    }

    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    pub fn set_limit(&mut self, bytes: u64) {
        self.limit = bytes;
    }

    pub fn get(&self, chunk: &ChunkId) -> Option<&ChunkRecord> {
        self.records.get(chunk)
    }

    pub fn drop_tag(&mut self, tag: super::Tag) {
        self.drop_if(|chunk| chunk.tag == tag);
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
