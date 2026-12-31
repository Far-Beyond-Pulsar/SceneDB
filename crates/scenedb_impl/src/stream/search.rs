//! What each source wants, frame by frame.

use super::frames::Frames;
use super::space::{grown, length, sub, touches, Path, V3};
use super::*;
use std::cmp::Ordering;

/// The seconds of a source's motion for which chunks are brought in ahead.
const AHEAD_SECONDS: f64 = 2.0;

/// A chunk within leaving distance of a source. The distance is in units of the chunk's own range.
#[derive(Clone, Copy)]
pub(super) struct Near {
    pub distance: f64,
    pub chunk: u32,
}

/// A source in one frame that has chunks.
pub(super) struct View {
    pub frame: u32,
    /// Where it was when it was searched last.
    pub at: V3,
    pub velocity: V3,
    pub dirty: bool,
    /// What it holds.
    pub near: Vec<Near>,
    /// What of that has to come yet, the nearest last.
    pub wanted: Vec<Near>,
}

/// A source.
pub(super) struct Seeker {
    pub key: SourceKey,
    pub source: Source,
    /// It was set since its views were worked out.
    pub moved: bool,
    pub views: Vec<View>,
    /// Chunks that are ready and wait for their turn.
    pub waiting: Vec<First>,
    /// How many chunks are being prepared for it.
    pub preparing: u32,
    /// The time it was given, less for a high priority.
    pub served: f64,
    pub idle: bool,
}

/// How a source looks at the chunks of one size.
struct Lens {
    path: Path,
    range: f64,
}

impl Lens {
    fn new(
        channel: &ChannelState,
        source: &Source,
        size: i8,
        at: V3,
        velocity: V3,
    ) -> Option<Self> {
        let range = channel.config.range * f64::from(size).exp2() * f64::from(source.range_scale);
        let seconds = AHEAD_SECONDS.max(channel.usual);
        (range > 0.0).then(|| Lens {
            path: Path::new(at, velocity, seconds, range),
            range,
        })
    }
}

/// Which of two chunks (their distances and numbers) comes first for a source at `at`: the nearer. All on the way
/// ahead of a moving source are at no distance from it, so among those the one it gets to first: the nearest to
/// where it is now. Never left to chance: the same way through the same chunks asks for them in the same order.
pub(super) fn sooner(nodes: &[Node], at: V3, a: (f64, u32), b: (f64, u32)) -> Ordering {
    let here = Path {
        at,
        velocity: [0.0; 3],
        seconds: 0.0,
    };
    let from_here = |chunk: u32| here.distance(&nodes[chunk as usize].bounds);
    let nearer = a.0.total_cmp(&b.0);
    nearer
        .then_with(|| from_here(a.1).total_cmp(&from_here(b.1)))
        .then(a.1.cmp(&b.1))
}

fn sees(source: &Source, channel: u8) -> bool {
    channel < MAX_CHANNELS && source.channels >> channel & 1 == 1
}

impl View {
    /// Whether a source that is there now sees something else than when this was searched.
    fn differs(&self, at: V3, velocity: V3, notice: f64) -> bool {
        length(sub(at, self.at)) > notice
            || length(sub(velocity, self.velocity)) * AHEAD_SECONDS > notice
    }

    fn search(
        &self,
        frames: &Frames,
        nodes: &[Node],
        channels: &Channels,
        source: &Source,
        near: &mut Vec<Near>,
    ) {
        near.clear();
        for layer in frames.list[self.frame as usize]
            .layers
            .iter()
            .filter(|layer| sees(source, layer.channel))
        {
            let channel = channels.get(layer.channel);
            for level in layer
                .levels
                .iter()
                .filter(|level| level.size != ChunkId::FIXED)
            {
                let Some(lens) = Lens::new(channel, source, level.size, self.at, self.velocity)
                else {
                    continue;
                };
                let within = grown(&lens.path.bounds(), lens.range * channel.config.leave_at);
                level.visit(
                    channels.side(layer.channel, level.size),
                    &within,
                    |mut chunk| {
                        while chunk != NONE {
                            let node = &nodes[chunk as usize];
                            if !node.has(REMOVED) && touches(&node.bounds, &within) {
                                let distance = lens.path.distance(&node.bounds) / lens.range;
                                if distance <= channel.config.leave_at * channel.wants(node) {
                                    near.push(Near { distance, chunk });
                                }
                            }
                            chunk = node.next;
                        }
                    },
                );
            }
        }
    }
}

impl Seeker {
    /// Where it is in the frame of `node`.
    pub fn place(&self, node: &Node) -> V3 {
        let view = self.views.iter().find(|view| view.frame == node.frame);
        view.map_or([0.0; 3], |view| view.at)
    }

    /// How near `node` is to it, in ranges.
    pub fn distance(&self, channels: &Channels, node: &Node) -> f64 {
        let Some(view) = self.views.iter().find(|view| view.frame == node.frame) else {
            return f64::INFINITY;
        };
        if !sees(&self.source, node.channel) {
            return f64::INFINITY;
        }
        Lens::new(
            channels.get(node.channel),
            &self.source,
            node.size,
            view.at,
            view.velocity,
        )
        .map_or(f64::INFINITY, |lens| {
            lens.path.distance(&node.bounds) / lens.range
        })
    }

    /// Its share of the time, by priority.
    pub fn weight(&self) -> f64 {
        f64::from(self.source.priority).exp2()
    }
}

impl Grid {
    pub(super) fn put_source(&mut self, key: SourceKey, source: Source) {
        let scale = f64::from(source.range_scale);
        if scale > self.frames.scale {
            self.frames.scale = scale;
            self.frames.fit_all();
        }
        let Some(&at) = self.source_index.get(&key) else {
            self.source_index.insert(key, self.sources.len() as u32);
            // One of this name that was removed may have asked for some that are not reported yet.
            let open = self.open.values();
            let preparing = open.filter(|open| open.prepares_for(key)).count();
            self.sources.push(Seeker {
                key,
                source,
                moved: true,
                views: Vec::new(),
                waiting: Vec::new(),
                preparing: preparing as u32,
                served: self.served,
                idle: true,
            });
            (self.any_moved, self.work) = (true, true);
            return;
        };
        let of = &mut self.sources[at as usize];
        if of.source == source {
            return;
        }
        if of.source.range_scale != source.range_scale || of.source.channels != source.channels {
            of.views.iter_mut().for_each(|view| view.dirty = true);
            (self.any_dirty, self.work) = (true, true);
        }
        of.source = source;
        of.moved = true;
        self.any_moved = true;
    }

    pub(super) fn drop_source(&mut self, key: SourceKey) {
        let Some(at) = self.source_index.remove(&key) else {
            return;
        };
        let source = self.sources.swap_remove(at as usize);
        if let Some(moved) = self.sources.get(at as usize) {
            self.source_index.insert(moved.key, at);
        }
        for wait in &source.waiting {
            self.nodes[wait.chunk as usize].flags &= !WAITING;
        }
        // What waited for it may be wanted by others.
        self.rescan |= !source.waiting.is_empty();
        for near in source.views.iter().flat_map(|view| &view.near) {
            self.let_go(near.chunk);
        }
        // There may be room now for what others want.
        self.moved_on();
        self.work = true;
    }

    /// Something moved, so what did not fit may now, and a range that memory cut may grow again.
    fn moved_on(&mut self) {
        self.channels
            .0
            .iter_mut()
            .for_each(|channel| (channel.full, channel.waits) = (false, false));
    }

    /// Whether a source is somewhere else than when it was searched.
    pub(super) fn somebody_moved(&self) -> bool {
        let all = self.seen != self.frames.version;
        (all || self.any_moved)
            && self
                .sources
                .iter()
                .any(|of| (all || of.moved) && self.has_moved(of))
    }

    fn has_moved(&self, of: &Seeker) -> bool {
        let mut same = 0;
        !self.carry_source(of, &mut |frame, at, velocity| {
            let notice = self.frames.list[frame as usize].notice;
            let view = of.views.iter().find(|view| view.frame == frame);
            let stays = view.is_some_and(|view| !view.differs(at, velocity, notice));
            same += usize::from(stays);
            stays
        }) || same != of.views.len()
    }

    /// `each(frame, at, velocity)` for the frames with chunks that the source could reach.
    fn carry_source(&self, of: &Seeker, each: &mut dyn FnMut(u32, V3, V3) -> bool) -> bool {
        let Some(frame) = self.frames.find_live(of.source.frame) else {
            return true;
        };
        // A reach has room for the way it looks ahead.
        self.frames.carry(
            frame,
            (of.source.position, of.source.velocity),
            0.0,
            0.0,
            each,
        )
    }

    /// Bring everything up to where the frames, sources and bodies are.
    pub(super) fn refresh(&mut self) {
        let all = self.seen != self.frames.version;
        if all || self.any_moved {
            self.seen = self.frames.version;
            self.any_moved = false;
            for at in 0..self.sources.len() {
                if all || std::mem::take(&mut self.sources[at].moved) {
                    self.sources[at].moved = false;
                    self.place_views(at);
                }
            }
        }
        if self.bodies_seen != self.frames.version {
            self.follow_bodies();
        }
        if std::mem::take(&mut self.any_dirty) {
            for source in 0..self.sources.len() {
                for view in 0..self.sources[source].views.len() {
                    if std::mem::take(&mut self.sources[source].views[view].dirty) {
                        self.search(source, view);
                    }
                }
            }
        }
        while let Some(frame) = self.gone.pop() {
            let of = &self.frames.list[frame as usize];
            if of.dying && of.chunks == 0 {
                self.frames.forget(frame);
            }
        }
        if std::mem::take(&mut self.rescan) {
            self.rescan_all();
        }
    }

    /// Work out in which frames a source is, and where.
    fn place_views(&mut self, source: usize) {
        let mut seen = std::mem::take(&mut self.scratch.seen);
        seen.clear();
        self.carry_source(&self.sources[source], &mut |frame, at, velocity| {
            seen.push((frame, at, velocity));
            true
        });
        let mut moved = false;
        let mut at = 0;
        while at < self.sources[source].views.len() {
            let view = &self.sources[source].views[at];
            if seen.iter().any(|(frame, ..)| *frame == view.frame) {
                at += 1;
                continue;
            }
            moved = true;
            let view = self.sources[source].views.swap_remove(at);
            view.near.iter().for_each(|near| self.let_go(near.chunk));
            self.scratch.views.push(view);
        }
        for &(frame, at, velocity) in &seen {
            let notice = self.frames.list[frame as usize].notice;
            let views = &mut self.sources[source].views;
            match views.iter_mut().find(|view| view.frame == frame) {
                Some(view) if !view.differs(at, velocity, notice) => {}
                Some(view) => {
                    (view.at, view.velocity, view.dirty) = (at, velocity, true);
                    moved = true;
                }
                None => {
                    let (mut near, mut wanted) = self
                        .scratch
                        .views
                        .pop()
                        .map_or_else(Default::default, |view| (view.near, view.wanted));
                    near.clear();
                    wanted.clear();
                    views.push(View {
                        frame,
                        at,
                        velocity,
                        dirty: true,
                        near,
                        wanted,
                    });
                    moved = true;
                }
            }
        }
        self.scratch.seen = seen;
        if moved {
            self.any_dirty = true;
            self.moved_on();
        }
    }

    fn search(&mut self, source: usize, view: usize) {
        let mut near = std::mem::take(&mut self.scratch.near);
        let of = &self.sources[source];
        of.views[view].search(
            &self.frames,
            &self.nodes,
            &self.channels,
            &of.source,
            &mut near,
        );
        // The new ones first, so what stays is never without a holder.
        near.iter().for_each(|near| self.hold(near.chunk));
        std::mem::swap(&mut self.sources[source].views[view].near, &mut near);
        near.iter().for_each(|near| self.let_go(near.chunk));
        self.scratch.near = near;
        self.list_wanted(source, view);
    }

    /// Go through what a view holds for what has to come yet.
    pub(super) fn list_wanted(&mut self, source: usize, view: usize) {
        let mut wanted = std::mem::take(&mut self.sources[source].views[view].wanted);
        wanted.clear();
        wanted.extend(
            self.sources[source].views[view]
                .near
                .iter()
                .copied()
                .filter(|near| {
                    let node = &self.nodes[near.chunk as usize];
                    near.distance <= self.channels.get(node.channel).wants(node) && self.lacks(node)
                }),
        );
        let at = self.sources[source].views[view].at;
        wanted.sort_unstable_by(|a, b| {
            let key = |near: &Near| (near.distance, near.chunk);
            sooner(&self.nodes, at, key(b), key(a))
        });
        wanted
            .iter()
            .for_each(|near| self.begin_to_want(near.chunk));
        self.sources[source].views[view].wanted = wanted;
    }

    /// Whether a chunk that is wanted needs an order that nobody has seen to yet.
    pub(super) fn lacks(&self, node: &Node) -> bool {
        if node.state == ChunkState::Active || node.has(OPEN | FAILED | REMOVED | WAITING) {
            return false;
        }
        self.limit(node) > node.state
    }

    fn rescan_all(&mut self) {
        for source in 0..self.sources.len() {
            for view in 0..self.sources[source].views.len() {
                self.list_wanted(source, view);
            }
        }
        self.list_first();
    }

    /// Go through what comes before the sources' chunks for what has to come yet.
    fn list_first(&mut self) {
        self.first.clear();
        for at in 0..self.fixed.len() {
            self.ask_first(self.fixed[at], Need::Always);
        }
        for body in 0..self.known.len() {
            for at in 0..self.known[body].needs.len() {
                let (chunk, need) = self.known[body].needs[at];
                self.ask_first(chunk, need);
            }
        }
        self.sort_first();
    }

    /// Leave each chunk in the list once, as the one that needs it most asks for it.
    fn sort_first(&mut self) {
        self.first
            .sort_unstable_by_key(|first| (first.chunk, first.need));
        self.first.dedup_by_key(|first| first.chunk);
    }

    /// Bodies need something else than when [`Grid::first`] was listed.
    fn list_first_again(&mut self) {
        let mut before = std::mem::take(&mut self.scratch.first);
        before.clear();
        before.extend_from_slice(&self.first);
        self.list_first();
        // A source passes over what is being prepared for a body, so it has to look again at what left the list.
        let left = before.iter().any(|before| {
            let listed = self
                .first
                .binary_search_by_key(&before.chunk, |first| first.chunk);
            listed.is_err() && self.is_wanting(before.chunk)
        });
        if left {
            (self.rescan, self.work) = (true, true);
        }
        self.scratch.first = before;
    }

    fn ask_first(&mut self, chunk: u32, need: Need) {
        if need != Need::Stay && self.is_wanting(chunk) {
            self.begin_to_want(chunk);
            self.first.push(First {
                chunk,
                need,
                asked: 0,
                ready: false,
            });
            self.work = true;
        }
    }

    /// From when a chunk that is out waits.
    fn begin_to_want(&mut self, chunk: u32) {
        let node = &mut self.nodes[chunk as usize];
        if node.state == ChunkState::Out && !node.has(WANTED) {
            node.flags |= WANTED;
            node.since = self.now;
        }
    }

    /// Whether a chunk may still become more than it is.
    pub(super) fn is_wanting(&self, chunk: u32) -> bool {
        let node = &self.nodes[chunk as usize];
        node.holders > 0
            && node.state != ChunkState::Active
            && !node.has(FAILED | REMOVED)
            && (self.limit(node) > node.state || node.has(OPEN))
    }

    /// Look at where the bodies are.
    pub(super) fn follow_bodies(&mut self) {
        let moved = self.bodies_seen != self.frames.version;
        self.bodies_seen = self.frames.version;
        // While something has yet to come, what bodies needed before has to go from the list. Otherwise it is empty,
        // and looking at the bodies that changed is enough.
        let is_listed = !self.first.is_empty();
        let mut changed = self.known.len() > self.bodies.len();
        while self.known.len() > self.bodies.len() {
            let known = self.known.pop().expect("it is longer than the bodies");
            known
                .needs
                .iter()
                .for_each(|(chunk, _)| self.let_go(*chunk));
        }
        self.known.resize_with(self.bodies.len(), Known::default);
        for at in 0..self.bodies.len() {
            let body = self.bodies[at];
            if self.known[at].holds(&self.frames, &body, bodies::share(at), moved) {
                continue;
            }
            let mut before = std::mem::take(&mut self.scratch.needs);
            let mut known = std::mem::take(&mut self.known[at]);
            std::mem::swap(&mut before, &mut known.needs);
            known.look(&self.ground(), &body);
            known.needs.iter().for_each(|(chunk, _)| self.hold(*chunk));
            before.iter().for_each(|(chunk, _)| self.let_go(*chunk));
            if !is_listed {
                for &(chunk, need) in &known.needs {
                    self.ask_first(chunk, need);
                }
            }
            // One that is pushed about over the same ground costs no new list.
            changed |= before != known.needs;
            self.known[at] = known;
            self.scratch.needs = before;
        }
        if !is_listed {
            self.sort_first();
        } else if changed {
            self.list_first_again();
        }
    }

    /// Whether a chunk that a source is inside stays out because it does not fit into the memory limit. Others that
    /// do not fit are out of the range by then.
    fn is_left_out(&self, node: &Node) -> bool {
        let of = self.channels.get(node.channel);
        let is_out = node.state == ChunkState::Out && !node.has(OPEN);
        is_out && node.is_loose() && of.waits && of.stuck
    }

    pub(super) fn area_of(&self, source: SourceKey) -> Area {
        let Some(&at) = self.source_index.get(&source) else {
            return Area::Unknown;
        };
        let of = &self.sources[at as usize];
        let changed = self.seen != self.frames.version || of.moved;
        let is_stale =
            self.rescan || of.views.iter().any(|view| view.dirty) || changed && self.has_moved(of);
        if is_stale || self.frames.find_live(of.source.frame).is_none() {
            return Area::Unknown;
        }
        let (mut left, mut failed) = (0, 0);
        let mut count = |chunk: u32| {
            let node = &self.nodes[chunk as usize];
            if node.has(FAILED) {
                failed += 1;
            } else if node.state < self.limit(node) && !self.is_left_out(node) {
                left += 1;
            }
        };
        for near in of.views.iter().flat_map(|view| &view.near) {
            let node = &self.nodes[near.chunk as usize];
            if near.distance <= self.channels.get(node.channel).wants(node) {
                count(near.chunk);
            }
        }
        self.fixed.iter().for_each(|&chunk| count(chunk));
        match (left, failed) {
            (0, 0) => Area::Ready,
            (0, chunks) => Area::Failed { chunks },
            (left, _) => Area::Loading { left },
        }
    }
}
