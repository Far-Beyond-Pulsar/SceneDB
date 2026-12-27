//! The latest events, for any number of readers.

use std::collections::VecDeque;

use super::{ChangeRead, ChunkEvent, ChunkEventKind, ChunkId, EventCursor, EVENT_CAPACITY};

pub(super) struct Events {
    /// Unique in the process, so that a cursor is never read against another grid's events.
    grid: u64,
    /// The number of the oldest event that is kept.
    first: u64,
    ring: VecDeque<ChunkEvent>,
}

impl Events {
    pub fn new() -> Self {
        Events {
            grid: (crate::runtime::runtime().next_journals_id)(),
            first: 0,
            ring: VecDeque::new(),
        }
    }

    pub fn say(&mut self, chunk: ChunkId, kind: ChunkEventKind) {
        if self.ring.len() == EVENT_CAPACITY {
            self.ring.pop_front();
            self.first += 1;
        }
        self.ring.push_back(ChunkEvent { chunk, kind });
    }

    pub fn open(&self) -> EventCursor {
        EventCursor {
            grid: self.grid,
            next: self.first + self.ring.len() as u64,
        }
    }

    pub fn read(&self, cursor: &mut EventCursor, out: &mut Vec<ChunkEvent>) -> ChangeRead {
        let now = self.open();
        let from = std::mem::replace(cursor, now);
        if from.grid != self.grid || from.next < self.first || from.next > now.next {
            return ChangeRead::Overflowed;
        }
        out.extend(self.ring.range((from.next - self.first) as usize..));
        ChangeRead::Complete
    }
}
