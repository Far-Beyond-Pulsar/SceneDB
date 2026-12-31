//! The writing side: which segment and slot each object has.

use std::sync::Arc;

use ahash::AHashMap;

use super::plan::Plan;
use super::{Cell, Frame, NetId, Part, Place, PublisherOps, State, MAX_SEGMENTS};
use pulsar_scenedb::stream::FrameKey;

/// Frames that may be on their way to the reader. After that the changes wait.
const MOST_FRAMES: usize = 4;

/// A segment as it will be published next.
struct Draft {
    cell: Cell,
    frame: FrameKey,
    /// Its slots up to the last one that holds an object.
    used: u8,
    changed: bool,
    /// The reader has it.
    open: bool,
}

/// Everything a set reads and writes of an object is at a place that follows from its [`Place`]: objects come in
/// no order of place, so each step from one address to the next would be another wait for memory.
pub(super) struct PublisherState {
    plan: Plan,
    segments: Vec<Draft>,
    /// The slots of all segments one after another, `plan.slots` of each. An empty one is `NONE`.
    ids: Vec<NetId>,
    /// Their records.
    bytes: Vec<u8>,
    cells: AHashMap<(FrameKey, Cell), Vec<u32>>,
    free: Vec<u32>,
    changed: Vec<u32>,
    record: Vec<u8>,
    /// Every frame that was not taken yet has a clone.
    token: Arc<()>,
}

impl PublisherState {
    pub fn new(plan: Plan) -> Self {
        Self {
            record: plan.rest.clone(),
            plan,
            segments: Vec::new(),
            ids: Vec::new(),
            bytes: Vec::new(),
            cells: AHashMap::new(),
            free: Vec::new(),
            changed: Vec::new(),
            token: Arc::new(()),
        }
    }

    #[inline]
    fn touch(&mut self, segment: u32) {
        let draft = &mut self.segments[segment as usize];
        if !draft.changed {
            draft.changed = true;
            self.changed.push(segment);
        }
    }

    /// The place of `segment`'s first slot.
    #[inline]
    fn first(&self, segment: u32) -> usize {
        segment as usize * self.plan.slots
    }

    fn take_slot(&mut self, frame: FrameKey, cell: Cell, object: NetId) -> Option<Place> {
        let slots = self.plan.slots;
        let known = self.cells.entry((frame, cell)).or_default();
        for &segment in known.iter() {
            let ids = &mut self.ids[segment as usize * slots..][..slots];
            if let Some(slot) = ids.iter().position(|id| id.is_none()) {
                ids[slot] = object;
                let used = &mut self.segments[segment as usize].used;
                *used = (*used).max(slot as u8 + 1);
                return Some(Place { segment, slot: slot as u8, cell, frame });
            }
        }
        let new = Draft { cell, frame, used: 1, changed: false, open: false };
        let segment = match self.free.pop() {
            Some(segment) => {
                self.segments[segment as usize] = new;
                segment
            }
            None if self.segments.len() == MAX_SEGMENTS => {
                if known.is_empty() {
                    self.cells.remove(&(frame, cell));
                }
                return None;
            }
            None => {
                self.segments.push(new);
                self.ids.resize(self.segments.len() * slots, NetId::NONE);
                self.bytes.resize(self.segments.len() * slots * self.plan.stride, 0);
                self.segments.len() as u32 - 1
            }
        };
        known.push(segment);
        self.ids[segment as usize * slots] = object;
        Some(Place { segment, slot: 0, cell, frame })
    }

    /// The segment is empty: it belongs to no cell.
    fn release(&mut self, segment: u32) {
        let Draft { cell, frame, .. } = self.segments[segment as usize];
        if let Some(known) = self.cells.get_mut(&(frame, cell)) {
            known.retain(|&other| other != segment);
            if known.is_empty() {
                self.cells.remove(&(frame, cell));
            }
        }
        self.free.push(segment);
    }
}

impl PublisherOps for PublisherState {
    fn set(&mut self, frame: FrameKey, object: NetId, place: &mut Option<Place>, state: State<'_>) -> bool {
        debug_assert!(!object.is_none(), "it is the mark of an empty slot");
        // Another frame's cells mean nothing here.
        let home = place.filter(|place| place.frame == frame).map(|place| place.cell);
        let cell = self.plan.place(state, home, &mut self.record);
        let moves = home != Some(cell);
        if moves {
            if let Some(place) = place.take() {
                self.remove(place);
            }
            *place = self.take_slot(frame, cell, object);
        }
        let Some(Place { segment, slot, .. }) = *place else { return false };
        let at = (self.first(segment) + usize::from(slot)) * self.plan.stride;
        let kept = &mut self.bytes[at..at + self.plan.stride];
        if moves || kept != self.record.as_slice() {
            kept.copy_from_slice(&self.record);
            self.touch(segment);
        }
        true
    }

    fn remove(&mut self, place: Place) {
        let first = self.first(place.segment);
        let ids = &mut self.ids[first..first + self.plan.slots];
        let bytes = (first + usize::from(place.slot)) * self.plan.stride;
        ids[usize::from(place.slot)] = NetId::NONE;
        // What an empty slot holds is the same for everyone who compares two versions.
        self.bytes[bytes..bytes + self.plan.stride].fill(0);
        let used = ids.iter().rposition(|id| !id.is_none()).map_or(0, |last| last + 1);
        self.segments[place.segment as usize].used = used as u8;
        self.touch(place.segment);
    }

    fn publish(&mut self) -> Frame {
        let mut frame = Frame::default();
        if Arc::strong_count(&self.token) > MOST_FRAMES {
            return frame;
        }
        frame.token = self.token.clone();
        let changed = std::mem::take(&mut self.changed);
        let slots: usize = changed.iter().map(|&segment| usize::from(self.segments[segment as usize].used)).sum();
        frame.parts.reserve(changed.len());
        frame.ids.reserve(slots);
        frame.bytes.reserve(slots * self.plan.stride);
        for &segment in &changed {
            let first = self.first(segment);
            let draft = &mut self.segments[segment as usize];
            draft.changed = false;
            let (used, stride) = (usize::from(draft.used), self.plan.stride);
            if used == 0 {
                if std::mem::take(&mut draft.open) {
                    frame.closed.push(segment);
                }
                self.release(segment);
                continue;
            }
            frame.parts.push(Part {
                segment,
                cell: draft.cell,
                frame: draft.frame,
                opened: !std::mem::replace(&mut draft.open, true),
                from: frame.ids.len() as u32,
                slots: used as u32,
            });
            frame.ids.extend_from_slice(&self.ids[first..first + used]);
            frame.bytes.extend_from_slice(&self.bytes[first * stride..(first + used) * stride]);
        }
        self.changed = changed;
        self.changed.clear();
        frame
    }

    fn segments(&self) -> usize {
        self.segments.len() - self.free.len()
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Layout, Number, Publisher};
    use super::*;

    fn publisher() -> (Publisher, usize) {
        let layout = Layout::new(50.0, &[Number::steps(0.01); 3], 20, &[]);
        (Publisher::new(&layout), layout.slots())
    }

    fn set(world: &mut Publisher, id: u64, place: &mut Option<Place>, x: f64) {
        assert!(world.set(NetId::new(0, id), place, State { numbers: &[x, 0.0, 0.0], bytes: &[0; 20] }));
    }

    #[test]
    fn an_object_changes_segment_with_its_cell() {
        let (mut world, _) = publisher();
        let mut place = None;
        set(&mut world, 5, &mut place, 1.0);
        let first = place.unwrap();
        let frame = world.publish();
        assert_eq!((frame.parts.len(), frame.closed.len()), (1, 0));
        assert!(frame.parts[0].opened && frame.parts[0].cell == Cell([0, 0, 0]));
        // Moving within the cell, or not at all, changes no segment.
        set(&mut world, 5, &mut place, 2.0);
        assert_eq!(place, Some(first));
        let frame = world.publish();
        assert!(frame.parts.len() == 1 && !frame.parts[0].opened);
        set(&mut world, 5, &mut place, 2.0);
        assert!(world.publish().is_empty());
        set(&mut world, 5, &mut place, 120.0);
        assert_ne!(place, Some(first));
        let frame = world.publish();
        assert_eq!(frame.closed, [first.segment]);
        assert!(frame.parts[0].opened && frame.parts[0].cell == Cell([2, 0, 0]));
        assert_eq!(world.segments(), 1);
    }

    #[test]
    fn a_crowded_cell_takes_as_many_segments_as_it_needs() {
        let (mut world, slots) = publisher();
        let mut places = vec![None; slots * 3 + 1];
        for (id, place) in (1..).zip(&mut places) {
            set(&mut world, id, place, id as f64 * 0.1);
        }
        assert_eq!(world.publish().parts.len(), 4);
        // A free slot is used again before a new segment is.
        world.remove(places[3].take().unwrap());
        set(&mut world, 999, &mut places[3], 1.0);
        assert_eq!(world.segments(), 4);
    }

    #[test]
    fn a_reader_that_stands_still_gets_the_newest_state_later() {
        let (mut world, _) = publisher();
        let mut place = None;
        let mut frames = Vec::new();
        for tick in 0..100 {
            set(&mut world, 5, &mut place, f64::from(tick) * 0.1);
            frames.push(world.publish());
        }
        assert_eq!(frames.iter().filter(|frame| !frame.is_empty()).count(), MOST_FRAMES);
        frames.clear();
        let frame = world.publish();
        assert_eq!(frame.parts.len(), 1);
        assert!(!frame.parts[0].opened);
        // From the corner that its cell's overhang makes: a sixteenth of 5,000 steps below the cell's.
        assert_eq!(u16::from_le_bytes([frame.bytes[0], frame.bytes[1]]), 990 + 5_000 / 16);
    }
}
