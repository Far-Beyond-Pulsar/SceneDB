//! The implementation of [`pulsar_scenedb::stream`].
//!
//! | File | What |
//! | --- | --- |
//! | `space` | vectors, boxes and paths |
//! | `tiles` | the chunks of one size, by place |
//! | `frames` | the frames, and carrying something from one to the others |
//! | `search` | what each source wants |
//! | `bodies` | what each body needs |
//! | `orders` | whose turn it is, and what comes of an order |
//! | `memory` | the limit of a channel |
//! | `reports` | how it stands with each chunk, for a debug view |
//! | `records`, `events` | what play changed, and what happened |
//!
//! Every chunk has a [`Node`]. A source keeps the chunks within leaving distance in a list and holds each of
//! them; a body holds the solid ones it needs. A chunk that nobody holds leaves. So a search changes only the
//! chunks that came near or went away, and nothing ever goes through all chunks.

#[allow(unused_imports)]
pub use pulsar_scenedb::stream::*;

use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};
use std::time::Duration;

use ahash::AHashMap;
use pulsar_scenedb::change_journal::ChangeRead;

mod bodies;
mod events;
mod frames;
mod memory;
mod orders;
mod records;
mod reports;
mod search;
mod space;
pub(crate) mod tiles;

use bodies::{Known, Need};
use frames::Frames;
use orders::{First, Open};
use search::Seeker;
use space::{is_finite, union, Path};
use tiles::NONE;

/// It is removed, and goes once it is out and nobody holds it.
const REMOVED: u8 = 1;
/// It could not be prepared or activated.
const FAILED: u8 = 2;
/// It is in the waiting list of a source.
const WAITING: u8 = 4;
/// It leaves for memory, so it does not wait and is not asked for again.
const EVICTED: u8 = 8;
/// An order on it was given and not answered.
const OPEN: u8 = 16;
/// It is out and somebody wants it, since [`Node::since`].
const WANTED: u8 = 32;

/// Which queue of what leaves a chunk is in.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    None,
    /// Active, for as long as it has to be at least.
    Stay,
    /// Announced.
    Leaving,
    Release,
}

/// A chunk. What a search reads is in the first cache line.
#[repr(C, align(64))]
struct Node {
    bounds: Box3,
    /// The next chunk of the same place, which has another tag.
    next: u32,
    /// How many sources and bodies keep it from leaving.
    holders: u32,
    state: ChunkState,
    stage: Stage,
    flags: u8,
    channel: u8,
    /// Its solid box, or [`NONE`].
    solid: u32,
    place: [i64; 3],
    frame: u32,
    tag: Tag,
    size: i8,
    /// Where it is in [`Grid::loaded`], or [`NONE`].
    loaded_at: u32,
    baseline: u64,
    /// What it takes. While it is out, the most it took when it was in the world last, or since: it may take less
    /// when it is only ready, and would come and go if that were expected.
    bytes: u64,
    /// When it came to its state, or when it was wanted while it is out.
    since: u64,
}

impl Node {
    fn has(&self, flag: u8) -> bool {
        self.flags & flag != 0
    }
    fn is_fixed(&self) -> bool {
        self.size == ChunkId::FIXED
    }
    /// Whether it may leave for memory.
    fn is_loose(&self) -> bool {
        self.solid == NONE && !self.is_fixed()
    }
}

struct ChannelState {
    config: ChannelConfig,
    check: Option<ReadyCheck>,
    /// Bytes of its chunks that are not out.
    used: u64,
    /// Bytes expected of those being prepared.
    reserved: u64,
    /// Bytes of a chunk, on the average of late.
    typical: f64,
    /// Seconds from an order to prepare to its report, on the average of late.
    usual: f64,
    /// What the memory limit leaves of the range of loose chunks.
    scale: f64,
    /// Nothing more fits until something moves.
    full: bool,
    /// The next loose chunk does not fit. None is prepared before something left, moved, stays after all or was
    /// read.
    waits: bool,
    /// While it `waits`: a source is inside that chunk, and what leaves does not make room enough.
    stuck: bool,
    /// The step its range grew back in.
    grew: u64,
}

impl ChannelState {
    fn new() -> Self {
        ChannelState {
            config: ChannelConfig::default(),
            check: None,
            used: 0,
            reserved: 0,
            typical: 0.0,
            usual: 0.0,
            scale: 1.0,
            full: false,
            waits: false,
            stuck: false,
            grew: 0,
        }
    }

    /// How near, in ranges, a chunk is wanted.
    fn wants(&self, node: &Node) -> f64 {
        if node.is_loose() {
            self.scale
        } else {
            1.0
        }
    }
}

#[derive(Default)]
struct Channels(Vec<ChannelState>);

impl Channels {
    /// A channel that has chunks or was set.
    fn get(&self, channel: u8) -> &ChannelState {
        &self.0[usize::from(channel)]
    }
    fn at(&mut self, channel: u8) -> &mut ChannelState {
        while self.0.len() <= usize::from(channel) {
            self.0.push(ChannelState::new());
        }
        &mut self.0[usize::from(channel)]
    }
    /// The side of a cell.
    fn side(&self, channel: u8, size: i8) -> f64 {
        let cell = self
            .0
            .get(usize::from(channel))
            .map_or(ChannelConfig::default().cell_size, |of| of.config.cell_size);
        cell * f64::from(size).exp2()
    }
}

struct Grid {
    channels: Channels,
    frames: Frames,
    /// Removed frames that may have no chunk left.
    gone: Vec<u32>,
    nodes: Vec<Node>,
    free_nodes: Vec<u32>,
    solids: Vec<Box3>,
    free_solids: Vec<u32>,
    /// Every chunk that is not out or has an open order.
    loaded: Vec<u32>,
    /// What each of those will be expected to take once it is out.
    took: Vec<u64>,
    fixed: Vec<u32>,
    tags: AHashMap<Tag, (ChunkState, Keep)>,

    sources: Vec<Seeker>,
    source_index: AHashMap<SourceKey, u32>,
    /// Some source was set since it was looked at.
    any_moved: bool,
    /// Some view has to be searched.
    any_dirty: bool,
    /// The frames as the sources' views know them.
    seen: u64,
    /// The time given to the source whose turn it was last.
    served: f64,

    bodies: Vec<Body>,
    known: Vec<Known>,
    /// The frames as the bodies' chunks were looked for.
    bodies_seen: u64,

    /// What comes before the sources' chunks.
    first: Vec<First>,
    open: AHashMap<u32, Open>,
    /// Those with more to do.
    unfinished: VecDeque<u32>,
    /// By the time they may leave.
    stays: BinaryHeap<Reverse<(u64, u32)>>,
    leaving: VecDeque<(u64, u32)>,
    release: VecDeque<u32>,
    /// Orders for sources since one that takes something out.
    run: u32,

    events: events::Events,
    records: records::Records,

    now: u64,
    step: u64,
    /// Something changed since [`Grid::next`] had nothing to give.
    work: bool,
    /// A ready check said no in this step, a range may grow in the next one, or a chunk whose room was waited for
    /// stays.
    again: bool,
    /// What is wanted has to be gone through again.
    rescan: bool,
    scratch: Scratch,
}

/// Memory that is used again, so that a search allocates nothing.
#[derive(Default)]
struct Scratch {
    near: Vec<search::Near>,
    /// Those of frames that sources left.
    views: Vec<search::View>,
    seen: Vec<(u32, space::V3, space::V3)>,
    needs: Vec<(u32, Need)>,
    first: Vec<First>,
    distance: Vec<f64>,
    order: Vec<(f64, u32)>,
    furthest: Vec<(f64, u32)>,
}

impl Grid {
    fn new() -> Self {
        Grid {
            channels: Channels::default(),
            frames: Frames::default(),
            gone: Vec::new(),
            nodes: Vec::new(),
            free_nodes: Vec::new(),
            solids: Vec::new(),
            free_solids: Vec::new(),
            loaded: Vec::new(),
            took: Vec::new(),
            fixed: Vec::new(),
            tags: AHashMap::new(),
            sources: Vec::new(),
            source_index: AHashMap::new(),
            any_moved: false,
            any_dirty: false,
            seen: 0,
            served: 0.0,
            bodies: Vec::new(),
            known: Vec::new(),
            bodies_seen: 0,
            first: Vec::new(),
            open: AHashMap::new(),
            unfinished: VecDeque::new(),
            stays: BinaryHeap::new(),
            leaving: VecDeque::new(),
            release: VecDeque::new(),
            run: 0,
            events: events::Events::new(),
            records: records::Records::default(),
            now: 0,
            step: 0,
            work: false,
            again: false,
            rescan: false,
            scratch: Scratch::default(),
        }
    }

    fn find(&self, id: &ChunkId) -> Option<u32> {
        let frame = &self.frames.list[self.frames.find(id.frame)? as usize];
        let mut chunk = frame.level(id.channel.0, id.size)?.first(id.place);
        while chunk != NONE && self.nodes[chunk as usize].tag != id.tag {
            chunk = self.nodes[chunk as usize].next;
        }
        (chunk != NONE).then_some(chunk)
    }

    fn id(&self, chunk: u32) -> ChunkId {
        let node = &self.nodes[chunk as usize];
        ChunkId {
            frame: self.frames.list[node.frame as usize].key,
            channel: Channel(node.channel),
            tag: node.tag,
            size: node.size,
            place: node.place,
        }
    }

    /// The most its tag lets it be.
    fn limit(&self, node: &Node) -> ChunkState {
        if self.tags.is_empty() {
            return ChunkState::Active;
        }
        self.tags
            .get(&node.tag)
            .map_or(ChunkState::Active, |(limit, _)| *limit)
    }

    fn ground(&self) -> bodies::Ground<'_> {
        bodies::Ground {
            frames: &self.frames,
            nodes: &self.nodes,
            solids: &self.solids,
            channels: &self.channels,
        }
    }

    fn drops_records(&self, tag: Tag) -> bool {
        self.tags
            .get(&tag)
            .is_some_and(|(limit, keep)| *limit < ChunkState::Active && *keep == Keep::Nothing)
    }

    fn say(&mut self, chunk: u32, kind: ChunkEventKind) {
        self.events.say(self.id(chunk), kind);
    }

    fn hold(&mut self, chunk: u32) {
        let node = &mut self.nodes[chunk as usize];
        if node.holders == 0 {
            node.flags &= !EVICTED;
        }
        node.holders += 1;
    }

    fn let_go(&mut self, chunk: u32) {
        let node = &mut self.nodes[chunk as usize];
        node.holders -= 1;
        if node.holders == 0 {
            self.settle(chunk);
        }
    }

    /// Something about a chunk changed: queue it if it has to go. What has to come is found by the lists of who
    /// wants it.
    fn settle(&mut self, chunk: u32) {
        let node = &self.nodes[chunk as usize];
        if node.has(OPEN) {
            // Its report looks again.
            return;
        }
        match node.state {
            ChunkState::Out => {
                if node.holders == 0 {
                    self.nodes[chunk as usize].flags &= !(FAILED | EVICTED | WANTED);
                    if self.nodes[chunk as usize].has(REMOVED) {
                        self.free(chunk);
                    }
                }
            }
            ChunkState::Ready => {
                if self.goes_out(node) && node.stage == Stage::None {
                    self.nodes[chunk as usize].stage = Stage::Release;
                    self.release.push_back(chunk);
                    self.work = true;
                }
            }
            ChunkState::Active => {
                if self.goes_inactive(node) {
                    let at = self.may_leave(node);
                    if node.stage == Stage::None || node.stage == Stage::Stay && at == 0 {
                        self.nodes[chunk as usize].stage = Stage::Stay;
                        self.stays.push(Reverse((at, chunk)));
                        self.work = true;
                    }
                }
            }
        }
    }

    /// Whether a ready chunk has to be released.
    fn goes_out(&self, node: &Node) -> bool {
        node.holders == 0
            || node.has(REMOVED | FAILED | EVICTED)
            || self.limit(node) == ChunkState::Out
    }

    /// Whether an active chunk has to be taken out of the world.
    fn goes_inactive(&self, node: &Node) -> bool {
        node.holders == 0 || node.has(REMOVED | EVICTED) || self.limit(node) != ChunkState::Active
    }

    /// When an active chunk may leave: what the host asked for or memory needs does not wait.
    fn may_leave(&self, node: &Node) -> u64 {
        if node.has(REMOVED | EVICTED) || self.limit(node) != ChunkState::Active {
            return 0;
        }
        node.since
            .saturating_add(nanos(self.channels.get(node.channel).config.min_stay))
    }

    fn list_loaded(&mut self, chunk: u32) {
        let node = &mut self.nodes[chunk as usize];
        if node.loaded_at == NONE {
            node.loaded_at = self.loaded.len() as u32;
            self.loaded.push(chunk);
            self.took.push(node.bytes);
        }
    }

    fn unlist_loaded(&mut self, chunk: u32) {
        let at = std::mem::replace(&mut self.nodes[chunk as usize].loaded_at, NONE);
        if at != NONE {
            self.loaded.swap_remove(at as usize);
            self.nodes[chunk as usize].bytes = self.took.swap_remove(at as usize);
            if let Some(&moved) = self.loaded.get(at as usize) {
                self.nodes[moved as usize].loaded_at = at;
            }
        }
    }

    fn set_solid(&mut self, chunk: u32, solid: Option<Box3>) {
        let at = self.nodes[chunk as usize].solid;
        let (frame, channel, size) = {
            let node = &self.nodes[chunk as usize];
            (node.frame, node.channel, node.size)
        };
        let of = &mut self.frames.list[frame as usize];
        match (at, solid) {
            (NONE, None) => {}
            (NONE, Some(solid)) => {
                of.solids += 1;
                of.level_mut(channel, size).solids += 1;
                let at = match self.free_solids.pop() {
                    Some(free) => {
                        self.solids[free as usize] = solid;
                        free
                    }
                    None => {
                        self.solids.push(solid);
                        self.solids.len() as u32 - 1
                    }
                };
                self.nodes[chunk as usize].solid = at;
            }
            (at, Some(solid)) => self.solids[at as usize] = solid,
            (at, None) => {
                of.solids -= 1;
                of.level_mut(channel, size).solids -= 1;
                self.free_solids.push(at);
                self.nodes[chunk as usize].solid = NONE;
            }
        }
    }

    /// Add a chunk or change it. Gives its frame.
    fn add(&mut self, chunk: &Chunk) -> u32 {
        let id = &chunk.id;
        self.channels.at(id.channel.0);
        let side = self.channels.side(id.channel.0, id.size);
        let is_fixed = id.size == ChunkId::FIXED;
        let cell = if is_fixed {
            Box3::default()
        } else {
            tiles::cell(id.place, side)
        };
        let bounds = records::sound(&chunk.bounds, cell);
        let solid = chunk.solid.map(|solid| records::sound(&solid, bounds));
        let all = solid.map_or(bounds, |solid| union(&bounds, &solid));
        let frame = self.frames.find_or_add(id.frame);

        let at = match self.find(id) {
            Some(at) => {
                let node = &mut self.nodes[at as usize];
                if node.has(REMOVED) && is_fixed {
                    node.holders += 1;
                    self.fixed.push(at);
                }
                node.flags &= !(REMOVED | FAILED);
                node.bounds = bounds;
                node.baseline = chunk.baseline;
                // It may take something else now, and fit.
                match self.took.get_mut(node.loaded_at as usize) {
                    Some(took) => *took = 0,
                    None => node.bytes = 0,
                }
                let of = self.channels.at(id.channel.0);
                (of.full, of.waits) = (false, false);
                at
            }
            None => {
                let node = Node {
                    bounds,
                    next: NONE,
                    holders: u32::from(is_fixed),
                    state: ChunkState::Out,
                    stage: Stage::None,
                    flags: 0,
                    channel: id.channel.0,
                    solid: NONE,
                    place: id.place,
                    frame,
                    tag: id.tag,
                    size: id.size,
                    loaded_at: NONE,
                    baseline: chunk.baseline,
                    bytes: 0,
                    since: 0,
                };
                let at = match self.free_nodes.pop() {
                    Some(free) => {
                        self.nodes[free as usize] = node;
                        free
                    }
                    None => {
                        self.nodes.push(node);
                        self.nodes.len() as u32 - 1
                    }
                };
                let of = &mut self.frames.list[frame as usize];
                of.chunks += 1;
                let level = of.level_mut(id.channel.0, id.size);
                level.chunks += 1;
                self.nodes[at as usize].next = level.put_first(id.place, at);
                if is_fixed {
                    self.fixed.push(at);
                }
                at
            }
        };
        self.set_solid(at, solid);
        let of = &mut self.frames.list[frame as usize];
        of.content = Some(of.content.map_or(all, |content| union(&content, &all)));
        let level = of.level_mut(id.channel.0, id.size);
        level.cover(id.place, &all);
        if !is_fixed {
            level.overhang = level.overhang.max(tiles::overhang(id.place, side, &all));
        }
        frame
    }

    fn remove(&mut self, chunk: u32) {
        let node = &mut self.nodes[chunk as usize];
        if node.has(REMOVED) {
            return;
        }
        node.flags |= REMOVED;
        if node.is_fixed() {
            node.holders -= 1;
            self.fixed.retain(|&fixed| fixed != chunk);
        }
        self.settle(chunk);
    }

    /// Nobody holds it and nothing of it is here: forget it.
    fn free(&mut self, chunk: u32) {
        self.unlist_loaded(chunk);
        self.set_solid(chunk, None);
        let (frame, channel, size, place, next) = {
            let node = &self.nodes[chunk as usize];
            (node.frame, node.channel, node.size, node.place, node.next)
        };
        let of = &mut self.frames.list[frame as usize];
        of.chunks -= 1;
        if of.chunks == 0 && of.dying {
            self.gone.push(frame);
        }
        let level = of.level_mut(channel, size);
        level.chunks -= 1;
        let mut before = level.first(place);
        if before == chunk {
            if next == NONE {
                level.clear(place);
            } else {
                level.put_first(place, next);
            }
        } else {
            while self.nodes[before as usize].next != chunk {
                before = self.nodes[before as usize].next;
            }
            self.nodes[before as usize].next = next;
        }
        self.free_nodes.push(chunk);
    }

    /// The chunks of these frames changed, or the ranges did.
    fn frames_changed(&mut self, mut frames: Vec<u32>) {
        frames.sort_unstable();
        frames.dedup();
        for &frame in &frames {
            let of = &self.frames.list[frame as usize];
            let (mut notice, mut longest) = (f64::INFINITY, 0.0_f64);
            for layer in &of.layers {
                let config = &self.channels.get(layer.channel).config;
                for level in layer
                    .levels
                    .iter()
                    .filter(|level| level.size != ChunkId::FIXED)
                {
                    let times = f64::from(level.size).exp2();
                    notice = notice.min(config.cell_size * times / 16.0);
                    longest = longest.max(config.range * times * (config.leave_at + 1.0));
                }
            }
            let of = &mut self.frames.list[frame as usize];
            (of.notice, of.longest) = (notice, longest);
            self.frames.fit(frame);
        }
        self.frames.version += 1;
        for source in &mut self.sources {
            for view in &mut source.views {
                view.dirty |= frames.binary_search(&view.frame).is_ok();
            }
        }
        self.any_dirty = true;
        self.work = true;
        // What each needs may have changed without it having moved.
        self.known.iter_mut().for_each(Known::forget_place);
    }

    /// A channel's cells have another side.
    fn measure_overhang(&mut self, frame: usize, channel: u8) {
        for layer in self.frames.list[frame]
            .layers
            .iter_mut()
            .filter(|layer| layer.channel == channel)
        {
            for level in layer
                .levels
                .iter_mut()
                .filter(|level| level.size != ChunkId::FIXED)
            {
                let side = self.channels.side(channel, level.size);
                let mut most = 0.0_f64;
                level.all(|mut chunk| {
                    while chunk != NONE {
                        let node = &self.nodes[chunk as usize];
                        let solid = self.solids.get(node.solid as usize);
                        let all = solid.map_or(node.bounds, |solid| union(&node.bounds, solid));
                        most = most.max(tiles::overhang(node.place, side, &all));
                        chunk = node.next;
                    }
                });
                level.overhang = most;
            }
        }
    }
}

impl StreamGridOps for Grid {
    fn set_channel(&mut self, channel: Channel, config: ChannelConfig) {
        let usual = ChannelConfig::default();
        let or = |n: f64, least: f64, usual: f64| {
            if n.is_finite() && n >= least {
                n
            } else {
                usual
            }
        };
        let config = ChannelConfig {
            cell_size: or(config.cell_size, f64::MIN_POSITIVE, usual.cell_size),
            range: or(config.range, 0.0, usual.range),
            leave_at: or(config.leave_at, 1.0, usual.leave_at),
            ..config
        };
        let of = self.channels.at(channel.0);
        if of.config == config {
            return;
        }
        let recut = of.config.cell_size != config.cell_size;
        (of.config, of.scale, of.full, of.waits) = (config, 1.0, false, false);
        let mut frames = Vec::new();
        for frame in 0..self.frames.list.len() {
            let of = &self.frames.list[frame];
            if !of.layers.iter().any(|layer| layer.channel == channel.0) {
                continue;
            }
            frames.push(frame as u32);
            if !recut {
                continue;
            }
            self.measure_overhang(frame, channel.0);
        }
        self.frames_changed(frames);
        self.press(channel.0);
        // Chunks that memory kept out are wanted again.
        self.rescan = true;
    }

    fn set_ready_check(&mut self, channel: Channel, check: ReadyCheck) {
        self.channels.at(channel.0).check = Some(check);
        self.work = true;
    }

    fn set_frame(
        &mut self,
        key: FrameKey,
        parent: Option<FrameKey>,
        pose: Pose,
    ) -> Result<(), FrameError> {
        self.frames.set(key, parent, pose)
    }

    fn remove_frame(&mut self, key: FrameKey) {
        let Some(frame) = self.frames.find_live(key) else {
            return;
        };
        let frames = self.frames.remove(frame);
        for frame in frames {
            let mut chunks = Vec::new();
            for layer in &self.frames.list[frame as usize].layers {
                for level in &layer.levels {
                    level.all(|chunk| chunks.push(chunk));
                }
            }
            for mut chunk in chunks {
                while chunk != NONE {
                    let next = self.nodes[chunk as usize].next;
                    self.remove(chunk);
                    chunk = next;
                }
            }
            if self.frames.list[frame as usize].chunks == 0 {
                self.gone.push(frame);
            }
        }
        self.frames_changed(Vec::new());
    }

    fn add_chunks(&mut self, chunks: &[Chunk]) {
        let mut frames = Vec::new();
        for chunk in chunks {
            let frame = self.add(chunk);
            if frames.last() != Some(&frame) {
                frames.push(frame);
            }
        }
        if !frames.is_empty() {
            self.frames_changed(frames);
            // Fixed chunks and those that failed are in no search.
            self.rescan = true;
        }
    }

    fn remove_chunks(&mut self, chunks: &[ChunkId]) {
        let mut frames = Vec::new();
        for id in chunks {
            if let Some(chunk) = self.find(id) {
                frames.push(self.nodes[chunk as usize].frame);
                self.remove(chunk);
            }
        }
        if !frames.is_empty() {
            self.frames_changed(frames);
        }
    }

    fn set_source(&mut self, key: SourceKey, source: Option<Source>) {
        match source {
            Some(source) => {
                let sound = is_finite(&source.position)
                    && is_finite(&source.velocity)
                    && source.range_scale.is_finite();
                if sound {
                    self.put_source(key, source);
                }
            }
            None => self.drop_source(key),
        }
    }

    fn set_bodies(&mut self, bodies: &[Body]) {
        self.bodies.clear();
        self.bodies.extend_from_slice(bodies);
        self.follow_bodies();
    }

    fn set_tag(&mut self, tag: Tag, limit: ChunkState, keep: Keep) {
        let before = self
            .tags
            .insert(tag, (limit, keep))
            .map_or(ChunkState::Active, |(limit, _)| limit);
        if limit == ChunkState::Active {
            self.tags.remove(&tag);
        }
        if self.drops_records(tag) {
            self.records.drop_tag(tag);
        }
        if limit < before {
            for at in 0..self.loaded.len() {
                let chunk = self.loaded[at];
                if self.nodes[chunk as usize].tag == tag {
                    self.settle(chunk);
                }
            }
        }
        if limit != before {
            (self.rescan, self.work) = (true, true);
        }
    }

    fn has_work(&self) -> bool {
        self.work
            || self.again
            || !self.stays.is_empty()
            || !self.leaving.is_empty()
            || self.bodies_seen != self.frames.version && !self.bodies.is_empty()
            || self.somebody_moved()
    }

    fn needs_ground(&self) -> bool {
        let mut first = self.first.iter();
        first.any(|first| first.need == Need::Now && self.is_wanting(first.chunk))
    }

    fn next(&mut self, now: Duration) -> Option<Order> {
        self.next_order(now)
    }

    fn report(&mut self, order: Order, outcome: Outcome, spent: Duration) {
        self.take_report(order, outcome, spent)
    }

    fn state(&self, chunk: ChunkId) -> Option<ChunkState> {
        Some(self.nodes[self.find(&chunk)? as usize].state)
    }

    fn chunk(&self, chunk: ChunkId) -> Option<Chunk> {
        let node = &self.nodes[self.find(&chunk)? as usize];
        let solid = self.solids.get(node.solid as usize).copied();
        Some(Chunk {
            id: chunk,
            bounds: node.bounds,
            solid,
            baseline: node.baseline,
        })
    }

    fn memory(&self, channel: Channel) -> u64 {
        self.channels
            .0
            .get(usize::from(channel.0))
            .map_or(0, |of| of.used)
    }

    fn area(&self, source: SourceKey) -> Area {
        self.area_of(source)
    }

    fn missing_ground(&self, body: &Body, seconds: f64, out: &mut Vec<ChunkId>) {
        let margin = body.radius.max(0.0);
        if !seconds.is_finite() || seconds < 0.0 {
            return;
        }
        bodies::carry(
            &self.frames,
            body,
            seconds,
            margin,
            &mut |frame, at, velocity| {
                let path = Path {
                    at,
                    velocity,
                    seconds,
                };
                self.ground().near(
                    frame,
                    &path,
                    |_| margin,
                    |chunk, bounds, _| {
                        let node = &self.nodes[chunk as usize];
                        let belongs = !node.has(REMOVED) && self.limit(node) == ChunkState::Active;
                        if belongs
                            && node.state != ChunkState::Active
                            && path.passes(seconds, margin, bounds)
                        {
                            out.push(self.id(chunk));
                        }
                    },
                );
                true
            },
        );
    }

    fn visit(
        &self,
        frame: FrameKey,
        channel: Channel,
        within: Box3,
        each: &mut dyn FnMut(ChunkId, ChunkState),
    ) {
        let Some(frame) = self.frames.find(frame) else {
            return;
        };
        let layers = &self.frames.list[frame as usize].layers;
        for layer in layers.iter().filter(|layer| layer.channel == channel.0) {
            for level in &layer.levels {
                level.visit(
                    self.channels.side(layer.channel, level.size),
                    &within,
                    |mut chunk| {
                        while chunk != NONE {
                            let node = &self.nodes[chunk as usize];
                            if space::touches(&node.bounds, &within) {
                                each(self.id(chunk), node.state);
                            }
                            chunk = node.next;
                        }
                    },
                );
            }
        }
    }

    fn visit_loaded(&self, each: &mut dyn FnMut(ChunkId, ChunkState)) {
        for &chunk in &self.loaded {
            let state = self.nodes[chunk as usize].state;
            if state != ChunkState::Out {
                each(self.id(chunk), state);
            }
        }
    }

    fn visit_reports(&self, each: &mut dyn FnMut(ChunkReport)) {
        self.report_all(each)
    }

    fn open_events(&self) -> EventCursor {
        self.events.open()
    }

    fn read_events(&self, cursor: &mut EventCursor, out: &mut Vec<ChunkEvent>) -> ChangeRead {
        self.events.read(cursor, out)
    }

    fn set_authority(&mut self, frame: FrameKey, within: Box3, mine: bool) {
        self.records.set_authority(frame, within, mine)
    }

    fn is_mine(&self, chunk: ChunkId) -> bool {
        self.records
            .is_mine(&chunk, self.channels.side(chunk.channel.0, chunk.size))
    }

    fn put_record(&mut self, chunk: ChunkId, record: ChunkRecord) -> Result<(), RecordRefused> {
        let mine = self.is_mine(chunk);
        if mine && self.drops_records(chunk.tag) {
            return Ok(());
        }
        self.records.put(chunk, record, mine)
    }

    fn receive_record(&mut self, chunk: ChunkId, record: ChunkRecord) -> Result<(), RecordRefused> {
        if self.drops_records(chunk.tag) {
            return Ok(());
        }
        self.records.receive(chunk, record)
    }

    fn take_record(&mut self, chunk: ChunkId) -> Option<ChunkRecord> {
        self.records.take(&chunk)
    }

    fn record(&self, chunk: ChunkId) -> Option<&ChunkRecord> {
        self.records.get(&chunk)
    }

    fn visit_records(&self, each: &mut dyn FnMut(ChunkId, &ChunkRecord)) {
        self.records.visit(each)
    }

    fn visit_records_in(
        &self,
        frame: FrameKey,
        within: Box3,
        each: &mut dyn FnMut(ChunkId, &ChunkRecord),
    ) {
        let side = |chunk: &ChunkId| self.channels.side(chunk.channel.0, chunk.size);
        self.records.visit_in(frame, &within, side, each)
    }

    fn drop_records(&mut self, frame: FrameKey, within: Box3) -> usize {
        let channels = &self.channels;
        let side = |chunk: &ChunkId| channels.side(chunk.channel.0, chunk.size);
        self.records.drop_in(frame, &within, side)
    }

    fn record_bytes(&self) -> u64 {
        self.records.bytes()
    }

    fn set_record_limit(&mut self, bytes: u64) {
        self.records.set_limit(bytes)
    }
}

/// Nanoseconds: 584 years of them fit.
fn nanos(time: Duration) -> u64 {
    u64::try_from(time.as_nanos()).unwrap_or(u64::MAX)
}

fn make() -> Box<dyn StreamGridOps> {
    Box::new(Grid::new())
}

pub(crate) const API_STREAM_FREE: StreamFreeFns = StreamFreeFns {
    new_stream_grid: make,
};
