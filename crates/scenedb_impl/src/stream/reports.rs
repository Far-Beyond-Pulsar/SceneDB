//! How it stands with each chunk, and who it is for.

use super::*;

impl Grid {
    pub(super) fn report_all(&self, each: &mut dyn FnMut(ChunkReport)) {
        let mut held: AHashMap<u32, (Holder, f64)> = AHashMap::new();
        for near in self.known.iter().flat_map(|known| &known.needs) {
            held.insert(near.0, (Holder::Body, 0.0));
        }
        for &chunk in &self.fixed {
            held.entry(chunk).or_insert((Holder::Fixed, 0.0));
        }
        for source in &self.sources {
            for near in source.views.iter().flat_map(|view| &view.near) {
                let node = &self.nodes[near.chunk as usize];
                // Until it is in range it only stays if it is here.
                let is_wanted = near.distance <= self.channels.get(node.channel).wants(node);
                if node.state == ChunkState::Out && !node.has(OPEN) && !is_wanted {
                    continue;
                }
                let by = (Holder::Source(source.key), near.distance);
                let first = held.entry(near.chunk).or_insert(by);
                if matches!(first.0, Holder::Source(_)) && near.distance < first.1 {
                    *first = by;
                }
            }
        }
        for (&chunk, &(holder, _)) in &held {
            let node = &self.nodes[chunk as usize];
            let is_kept_out = self.limit(node) == ChunkState::Out;
            if node.state != ChunkState::Out || node.has(OPEN) || !is_kept_out {
                each(self.report_of(chunk, holder));
            }
        }
        for &chunk in self.loaded.iter().filter(|chunk| !held.contains_key(chunk)) {
            each(self.report_of(chunk, Holder::Nobody));
        }
    }

    fn report_of(&self, chunk: u32, holder: Holder) -> ChunkReport {
        let node = &self.nodes[chunk as usize];
        let is_out = node.state == ChunkState::Out;
        ChunkReport {
            chunk: self.id(chunk),
            state: node.state,
            holder,
            ordered: node.has(OPEN),
            failed: node.has(FAILED),
            bytes: if is_out { 0 } else { node.bytes },
            since: Duration::from_nanos(self.now.saturating_sub(node.since)),
        }
    }
}
