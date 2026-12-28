//! The memory limit of a channel.
//!
//! Over it, ready chunks that nothing wants to activate go first, the oldest of them first. Then the range of the
//! loose chunks (nothing solid, not fixed) is cut until the furthest leave. The range grows back a little a step
//! while there is clearly room. What did not fit is not tried again before something moves, leaves, stays after all
//! or was read, so a grid at rest settles.

use super::*;

/// The range grows back while less than this share of the memory is used. A guess: some has to stay free, or the
/// range would be cut again at once.
const GROWS_BELOW: f64 = 7.0 / 8.0;
/// By how much, a step. A guess: from [`LEAST`] to the whole range in about thirty steps.
const GROWS_BY: f64 = 1.1;
/// The least it grows back to, because nothing times [`GROWS_BY`] stays nothing. The value is a guess.
const LEAST: f64 = 0.05;
/// Just inside or outside.
const UNDER: f64 = 1.0 - 1e-9;

impl Grid {
    /// The bytes a chunk will take, as far as one can tell. One of unknown size is never expected to take more
    /// than the limit: it is tried when it is alone, and its size is known then.
    pub(super) fn expected(&self, chunk: u32) -> u64 {
        let node = &self.nodes[chunk as usize];
        let channel = self.channels.get(node.channel);
        match node.bytes {
            0 => (channel.typical as u64).min(channel.config.memory),
            bytes => bytes,
        }
    }

    pub(super) fn set_bytes(&mut self, chunk: u32, before: u64, now: u64) {
        let node = &mut self.nodes[chunk as usize];
        node.bytes = now;
        let took = &mut self.took[node.loaded_at as usize];
        *took = now.max(*took);
        let channel = node.channel;
        let of = self.channels.at(channel);
        of.used = of.used - before + now;
        if now < before {
            of.waits = false;
        }
        if now > before {
            self.press(channel);
        }
    }

    /// Make room in a channel that holds more than it may.
    pub(super) fn press(&mut self, channel: u8) {
        if self.channels.get(channel).used > self.channels.get(channel).config.memory {
            self.make_room(channel, 0, None);
        }
    }

    /// Before the grid rests: what was to leave for memory may have stayed since, because a source wants it again,
    /// and what had an open order was passed over. Whether more leaves for it now.
    pub(super) fn press_again(&mut self) -> bool {
        let leaving = |grid: &Self| grid.stays.len() + grid.release.len();
        let before = leaving(self);
        for channel in 0..self.channels.0.len() {
            self.press(channel as u8);
        }
        leaving(self) > before
    }

    /// Whether `chunk`, that a source wants at `distance`, can be prepared now. If not, either something is
    /// leaving to make room, or the range was cut so that it is no longer wanted.
    pub(super) fn has_room(&mut self, chunk: u32, distance: f64) -> bool {
        let node = &self.nodes[chunk as usize];
        let (channel, is_loose) = (node.channel, node.is_loose());
        let of = self.channels.get(channel);
        if !is_loose || of.config.memory == u64::MAX {
            return true;
        }
        let bytes = self.expected(chunk);
        if of.used.saturating_add(of.reserved).saturating_add(bytes) <= of.config.memory {
            return true;
        }
        let fits = self.make_room(channel, bytes, Some(distance));
        let of = self.channels.at(channel);
        // No range is short enough to leave out what a source is in. Any other that does not fit is out of the range
        // by now, and a nearer one of another source may still find room.
        let is_inside = distance == 0.0;
        (of.waits, of.stuck) = (fits || is_inside, !fits && is_inside);
        false
    }

    /// Let loose chunks leave until `more` bytes fit, but none that is about as near as `distance`. If they still
    /// do not, the range ends before `distance`. Whether they fit once all that leaves has left.
    fn make_room(&mut self, channel: u8, more: u64, distance: Option<f64>) -> bool {
        let of = self.channels.get(channel);
        let (scale, leave_at) = (of.scale, of.config.leave_at);
        let mut over = i128::from(of.used) + i128::from(of.reserved) + i128::from(more)
            - i128::from(of.config.memory);

        // How near each chunk is to the source nearest to it.
        let mut nearest = std::mem::take(&mut self.scratch.distance);
        nearest.clear();
        nearest.resize(self.loaded.len(), f64::INFINITY);
        for near in self
            .sources
            .iter()
            .flat_map(|of| &of.views)
            .flat_map(|view| &view.near)
        {
            if let Some(nearest) =
                nearest.get_mut(self.nodes[near.chunk as usize].loaded_at as usize)
            {
                *nearest = nearest.min(near.distance);
            }
        }
        let mut order = std::mem::take(&mut self.scratch.order);
        order.clear();
        let mut furthest = std::mem::take(&mut self.scratch.furthest);
        furthest.clear();
        for (&chunk, &distance) in self.loaded.iter().zip(&nearest) {
            let node = &self.nodes[chunk as usize];
            if node.channel != channel {
                continue;
            }
            // What nobody wants leaves in time, though not for memory if it is solid, nor before its order is done.
            let leaves = node.has(OPEN) && self.open[&chunk].takes_out()
                || node.holders == 0 && (node.has(OPEN) || !node.is_loose());
            if leaves || matches!(node.stage, Stage::Leaving | Stage::Release) {
                // What is being prepared takes no memory yet, but room is kept for it.
                let bytes = if node.state == ChunkState::Out {
                    self.open.get(&chunk).map_or(0, |open| open.reserved)
                } else {
                    node.bytes
                };
                over -= i128::from(bytes);
            } else if node.is_loose() && !node.has(OPEN) {
                if node.holders == 0 {
                    // Nobody wants it: it leaves now instead of when it stayed long enough.
                    furthest.push((f64::INFINITY, chunk));
                } else if node.state == ChunkState::Ready && distance > scale {
                    order.push((node.since as f64, chunk));
                } else {
                    furthest.push((distance, chunk));
                }
            }
        }

        order.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        for &(_, chunk) in &order {
            if over <= 0 {
                break;
            }
            over -= self.evict(chunk);
        }
        furthest.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
        let mut cut = None;
        for &(at, chunk) in &furthest {
            if over <= 0 {
                break;
            }
            if distance.is_none() && at == 0.0 || at == f64::INFINITY {
                // No range is short enough to leave out what a source is in.
                over -= self.evict(chunk);
                continue;
            }
            if distance.is_some_and(|distance| at <= distance * leave_at) {
                break;
            }
            over -= i128::from(self.nodes[chunk as usize].bytes);
            cut = Some(at / leave_at * UNDER);
        }
        self.scratch.distance = nearest;
        self.scratch.order = order;
        self.scratch.furthest = furthest;

        if let (true, Some(distance)) = (over > 0, distance) {
            cut = Some(cut.unwrap_or(f64::INFINITY).min(distance * UNDER));
        }
        if let Some(cut) = cut {
            let of = self.channels.at(channel);
            of.scale = of.scale.min(cut);
            of.full = true;
            self.cut_range(channel);
        }
        over <= 0
    }

    /// Send one chunk out for memory, and give its bytes.
    fn evict(&mut self, chunk: u32) -> i128 {
        self.nodes[chunk as usize].flags |= EVICTED;
        self.settle(chunk);
        i128::from(self.nodes[chunk as usize].bytes)
    }

    /// The range of the loose chunks of a channel got shorter: let go of what is outside.
    fn cut_range(&mut self, channel: u8) {
        let of = self.channels.get(channel);
        let (wants, leaves) = (of.scale, of.scale * of.config.leave_at);
        for source in 0..self.sources.len() {
            for view in 0..self.sources[source].views.len() {
                let mut near = std::mem::take(&mut self.sources[source].views[view].near);
                near.retain(|near| {
                    let node = &self.nodes[near.chunk as usize];
                    if node.channel != channel || !node.is_loose() || near.distance <= leaves {
                        return true;
                    }
                    if node.holders == 1 && node.state != ChunkState::Out {
                        self.nodes[near.chunk as usize].flags |= EVICTED;
                    }
                    self.let_go(near.chunk);
                    false
                });
                self.sources[source].views[view].near = near;
                let nodes = &self.nodes;
                self.sources[source].views[view].wanted.retain(|near| {
                    let node = &nodes[near.chunk as usize];
                    node.channel != channel || !node.is_loose() || near.distance <= wants
                });
            }
        }
    }

    /// Let ranges that memory cut grow back, once a step. Whether one did and has to be searched.
    pub(super) fn grow(&mut self) -> bool {
        let mut grew = false;
        for of in &mut self.channels.0 {
            if of.scale >= 1.0 || of.full {
                continue;
            }
            if (of.used + of.reserved) as f64 > of.config.memory as f64 * GROWS_BELOW {
                continue;
            }
            self.again = true;
            if of.grew != self.step {
                of.grew = self.step;
                of.scale = (of.scale * GROWS_BY).clamp(LEAST, 1.0);
                grew = true;
            }
        }
        if grew {
            self.sources
                .iter_mut()
                .flat_map(|of| &mut of.views)
                .for_each(|view| view.dirty = true);
            self.any_dirty = true;
        }
        grew
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What is solid is over the limit by itself, so nothing can be done about it.
    #[test]
    fn a_grid_at_rest_does_not_go_through_what_is_loaded() {
        let mut grid = Grid::new();
        let bounds = Box3 {
            min: [0.0; 3],
            max: [1.0; 3],
        };
        let config = ChannelConfig {
            memory: 1,
            ..Default::default()
        };
        grid.set_channel(Channel(0), config);
        grid.add_chunks(&[Chunk {
            id: ChunkId {
                frame: FrameKey(1),
                channel: Channel(0),
                tag: Tag(0),
                size: ChunkId::FIXED,
                place: [0; 3],
            },
            bounds,
            solid: Some(bounds),
            baseline: 0,
        }]);
        let now = Duration::from_secs(1);
        while let Some(order) = grid.next(now) {
            grid.report(order, Outcome::Done { bytes: 10 }, Duration::ZERO);
        }
        assert_eq!(grid.memory(Channel(0)), 10);
        // Going through them clears this list.
        grid.scratch.distance = vec![0.5; 3];
        assert_eq!(grid.next(now), None);
        assert_eq!(grid.scratch.distance, [0.5; 3]);
        // It looks again once something changed.
        let more = ChannelConfig {
            memory: 2,
            ..config
        };
        grid.set_channel(Channel(0), more);
        assert_eq!(grid.scratch.distance.len(), 1);
    }
}
