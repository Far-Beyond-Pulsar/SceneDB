//! The client's side: the blocks it was sent.

use std::collections::VecDeque;

use ahash::AHashMap;

use super::block::{Block, Head, OwnBlock, Spot};
use super::plan::Plan;
use super::values::read_values;
use super::wire::Reader;
use super::{Ack, MirrorOps, NetId, ReadError, Said, Seen, HISTORY, SHARED, VALUES};

/// Most segments a client holds. A server's limit on the objects of one player keeps far below it.
const MOST_SEGMENTS: usize = 1 << 14;

struct Segment {
    spot: Spot,
    /// When it was last heard of.
    tick: u32,
    /// The versions a diff may build on, oldest first, by the low byte of their number. The last is the newest.
    versions: VecDeque<(u8, OwnBlock)>,
}

/// See [`Mirror`](super::Mirror).
pub(super) struct MirrorState {
    plan: Plan,
    segments: AHashMap<u32, Segment>,
    ack: Ack,
    /// Datagrams from before this tick are about another world.
    since: u32,
    /// Blocks that nothing builds on any more, for their memory.
    spare: Vec<OwnBlock>,
    numbers: Vec<f64>,
}

fn say(values: &[u8], tick: u32, lasting: bool, said: &mut dyn FnMut(Said<'_>)) -> Result<(), ReadError> {
    read_values(values, |object, field, bytes| said(Said { object, field, tick, lasting, bytes }))
}

impl MirrorState {
    pub fn new(plan: Plan) -> Self {
        Self {
            plan,
            segments: AHashMap::new(),
            ack: Ack::default(),
            since: 0,
            spare: Vec::new(),
            numbers: Vec::new(),
        }
    }

    /// Read the diff of a block. Nothing here changes unless all of it is right.
    fn read_block(&mut self, id: u32, from: &mut Reader<'_>, tick: u32, seen: &mut dyn FnMut(Seen<'_>)) -> Result<(), ReadError> {
        let (head, mut body) = Head::read(&self.plan, from)?;
        let mut now = self.spare.pop().unwrap_or_default();
        now.ids.clear();
        now.bytes.clear();
        let mut fresh = None;
        let segment = if head.age == 0 {
            if !head.fits(Block::EMPTY) {
                return Err(ReadError::Invalid);
            }
            if self.segments.len() >= MOST_SEGMENTS && !self.segments.contains_key(&id) {
                return Err(ReadError::Invalid);
            }
            fresh.insert(Segment { spot: head.spot, tick, versions: VecDeque::new() })
        } else {
            let segment = self.segments.get_mut(&id).ok_or(ReadError::Unknown)?;
            let base = head.version.wrapping_sub(head.age);
            let known = segment.versions.iter().position(|(version, _)| *version == base);
            let known = known.ok_or(ReadError::Unknown)?;
            let old = segment.versions[known].1.view();
            if !head.fits(old) {
                return Err(ReadError::Invalid);
            }
            now.ids.extend_from_slice(old.ids);
            now.bytes.extend_from_slice(old.bytes);
            // The server builds on ever newer versions.
            self.spare.extend(segment.versions.drain(..known).map(|(_, block)| block));
            segment
        };
        head.apply(&self.plan, &mut body, &mut now)?;
        segment.tick = tick;
        for (slot, &object) in now.ids.iter().enumerate().filter(|(_, id)| !id.is_none()) {
            let state = self.plan.state(segment.spot.cell, now.view().record(slot, &self.plan), &mut self.numbers);
            seen(Seen { object, tick, frame: segment.spot.frame, state });
        }
        if let Some(at) = segment.versions.iter().position(|(version, _)| *version == head.version) {
            segment.versions.remove(at);
        }
        if segment.versions.len() == HISTORY as usize {
            self.spare.extend(segment.versions.pop_front().map(|(_, block)| block));
        }
        segment.versions.push_back((head.version, now));
        self.spare.truncate(HISTORY as usize);
        if let Some(mut fresh) = fresh {
            // What was known of it still counts, unless the segment is another cell's now.
            if let Some(old) = self.segments.remove(&id).filter(|old| old.spot == fresh.spot) {
                let newest = fresh.versions.pop_back();
                fresh.versions = old.versions;
                fresh.versions.retain(|(version, _)| *version != head.version);
                if fresh.versions.len() == HISTORY as usize {
                    fresh.versions.pop_front();
                }
                fresh.versions.extend(newest);
            }
            self.segments.insert(id, fresh);
        }
        Ok(())
    }
}

impl MirrorOps for MirrorState {
    fn read(&mut self, datagram: &[u8], seen: &mut dyn FnMut(Seen<'_>), said: &mut dyn FnMut(Said<'_>)) -> Result<(), ReadError> {
        let mut from = Reader::new(datagram);
        let (tick, number) = (from.u32()?, from.u32()?);
        if tick < self.since {
            return Ok(());
        }
        while !from.is_done() {
            let id = from.u32()?;
            if id < VALUES {
                self.read_block(id, &mut from, tick, seen)?;
            } else {
                let length = usize::try_from(from.varint()?).map_err(|_| ReadError::Short)?;
                say(from.take(length)?, tick, id >= SHARED, said)?;
            }
        }
        let ahead = number.wrapping_sub(self.ack.newest);
        if ahead < 1 << 31 {
            self.ack.received = self.ack.received.checked_shl(ahead).unwrap_or(0) | 1;
            self.ack.newest = number;
        }
        Ok(())
    }

    fn read_values(&self, tick: u32, lasting: bool, bytes: &[u8], said: &mut dyn FnMut(Said<'_>)) -> Result<(), ReadError> {
        if tick < self.since {
            return Ok(());
        }
        say(bytes, tick, lasting, said)
    }

    fn ack(&self) -> Option<Ack> {
        (self.ack.received != 0).then_some(self.ack)
    }

    fn find(&mut self, object: NetId) -> Option<Seen<'_>> {
        let holds = |segment: &Segment| {
            let slot = segment.versions.back()?.1.ids.iter().position(|id| *id == object)?;
            Some((segment.tick, slot))
        };
        let found = self.segments.values().filter_map(|segment| Some((segment, holds(segment)?)));
        let (segment, (tick, slot)) = found.max_by_key(|(_, (tick, _))| *tick)?;
        let record = segment.versions.back()?.1.view().record(slot, &self.plan);
        let state = self.plan.state(segment.spot.cell, record, &mut self.numbers);
        Some(Seen { object, tick, frame: segment.spot.frame, state })
    }

    fn forget(&mut self, tick: u32, segments: &[u32]) {
        for id in segments {
            if self.segments.get(id).is_some_and(|segment| segment.tick < tick) {
                self.segments.remove(id);
            }
        }
    }

    fn forget_before(&mut self, tick: u32) {
        self.since = tick;
        self.segments.retain(|_, segment| segment.tick >= tick);
    }

    fn segments(&self) -> usize {
        self.segments.len()
    }
}
