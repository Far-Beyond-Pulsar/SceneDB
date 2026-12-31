//! Whose turn it is, and what comes of an order.
//!
//! In this order: what bodies need, orders with more to do, fixed chunks, chunks to prepare and then to activate
//! for the source that was given the least time, and what leaves. Something that leaves gets a turn now and then
//! even while there is always more to bring in, or a fast source would fill the memory.

use super::*;

/// Chunks being prepared, or ready and waiting for their turn, for one source. A guess: enough to keep a disk busy,
/// and few enough that a source that turns around does not wait for what it left.
const AHEAD: usize = 8;
/// Chunks being prepared for all sources. A guess: as many as eight sources ask for.
const PREPARING: u32 = 64;
/// Orders for sources between two that take something out. A guess: what comes in matters more than what leaves.
const RUN: u32 = 4;
/// Seconds an order counts at least, so that sources take turns while nothing was reported yet.
const LEAST: f64 = 10e-6;
/// What a new value weighs in an average of late. A guess: one that is far off does not count for much.
const LATEST: f64 = 0.2;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    Prepare,
    Activate,
    Deactivate,
    Release,
}

/// An order that was given.
pub(super) struct Open {
    kind: Kind,
    /// The host has it. Otherwise it reported more to do and waits to be given it again.
    given: bool,
    source: Option<SourceKey>,
    at: u64,
    /// Bytes that room is kept for while it is prepared.
    pub reserved: u64,
}

impl Open {
    /// Whether its chunk is on the way out.
    pub fn takes_out(&self) -> bool {
        matches!(self.kind, Kind::Deactivate | Kind::Release)
    }

    /// Whether the source `key` has its chunk prepared.
    pub fn prepares_for(&self, key: SourceKey) -> bool {
        self.kind == Kind::Prepare && self.source == Some(key)
    }
}

/// A chunk that waits for its turn.
#[derive(Clone, Copy)]
pub(super) struct First {
    pub chunk: u32,
    pub need: Need,
    /// The step the ready check was asked in, and what it said.
    pub asked: u64,
    pub ready: bool,
}

/// What a chunk in [`Grid::first`] can be given now.
enum Turn {
    /// It needs nothing any more.
    Done,
    Wait,
    Order(Kind),
    Again,
}

impl Grid {
    pub(super) fn next_order(&mut self, now: Duration) -> Option<Order> {
        let now = nanos(now);
        if now > self.now || self.step == 0 {
            self.now = now;
            self.step += 1;
        }
        // A grid at rest does not look at its limits each time it is asked.
        let had_work = self.has_work();
        self.again = false;
        loop {
            self.refresh();
            if let Some(order) = self.pick() {
                self.work = true;
                return Some(order);
            }
            if had_work && self.press_again() {
                continue;
            }
            if !self.grow() {
                self.work = false;
                return None;
            }
        }
    }

    fn pick(&mut self) -> Option<Order> {
        if let Some(order) = self.for_first(Need::Soon) {
            return Some(order);
        }
        while let Some(chunk) = self.unfinished.pop_front() {
            if self.open.get(&chunk).is_some_and(|open| !open.given) {
                return Some(self.give_again(chunk));
            }
        }
        if self.run >= RUN {
            self.run = 0;
            if let Some(order) = self.take_out() {
                return Some(order);
            }
        }
        let order = self
            .for_first(Need::Always)
            .or_else(|| self.prepare())
            .or_else(|| self.activate());
        // The checks may have just said no to all that kept more from being prepared.
        let order = order.or_else(|| self.prepare());
        if order.is_some() {
            self.run += 1;
            return order;
        }
        self.take_out()
    }

    fn turn(&mut self, at: usize) -> Turn {
        let First { chunk, asked, .. } = self.first[at];
        if !self.is_wanting(chunk) {
            return Turn::Done;
        }
        let node = &self.nodes[chunk as usize];
        if node.has(OPEN) {
            return if self.open[&chunk].given {
                Turn::Wait
            } else {
                Turn::Again
            };
        }
        if node.state == ChunkState::Out {
            return Turn::Order(Kind::Prepare);
        }
        if asked != self.step {
            self.first[at].asked = self.step;
            self.first[at].ready = self.is_ready(chunk);
        }
        if self.first[at].ready {
            return Turn::Order(Kind::Activate);
        }
        self.again = true;
        Turn::Wait
    }

    /// The most needed of what comes before the sources, down to `least`.
    fn for_first(&mut self, least: Need) -> Option<Order> {
        let mut best: Option<(Need, u32, Turn)> = None;
        let mut at = 0;
        while at < self.first.len() {
            let First { chunk, need, .. } = self.first[at];
            if need > least || best.as_ref().is_some_and(|(best, ..)| *best <= need) {
                at += 1;
                continue;
            }
            match self.turn(at) {
                Turn::Done => {
                    self.first.swap_remove(at);
                    continue;
                }
                Turn::Wait => {}
                turn => {
                    best = Some((need, chunk, turn));
                    if need == Need::Now {
                        break;
                    }
                }
            }
            at += 1;
        }
        match best? {
            (_, chunk, Turn::Order(kind)) => Some(self.give(chunk, kind, None)),
            (_, chunk, _) => Some(self.give_again(chunk)),
        }
    }

    fn is_ready(&self, chunk: u32) -> bool {
        let check = &self.channels.get(self.nodes[chunk as usize].channel).check;
        check.as_ref().is_none_or(|check| check(self.id(chunk)))
    }

    fn order(&self, chunk: u32, kind: Kind) -> Order {
        let id = self.id(chunk);
        match kind {
            Kind::Prepare => Order::Prepare(id),
            Kind::Activate => Order::Activate(id),
            Kind::Deactivate => Order::Deactivate(id),
            Kind::Release => Order::Release(id),
        }
    }

    fn give_again(&mut self, chunk: u32) -> Order {
        let open = self
            .open
            .get_mut(&chunk)
            .expect("only an open order has more to do");
        open.given = true;
        let kind = open.kind;
        self.order(chunk, kind)
    }

    fn give(&mut self, chunk: u32, kind: Kind, source: Option<usize>) -> Order {
        let node = &mut self.nodes[chunk as usize];
        node.stage = Stage::None;
        node.flags = node.flags & !WAITING | OPEN;
        let mut reserved = 0;
        if kind == Kind::Prepare {
            reserved = self.expected(chunk);
            self.channels
                .at(self.nodes[chunk as usize].channel)
                .reserved += reserved;
        }
        let key = source.map(|source| {
            let of = &mut self.sources[source];
            of.preparing += u32::from(kind == Kind::Prepare);
            // Whoever had nothing to ask for saved no time up.
            if std::mem::take(&mut of.idle) {
                of.served = of.served.max(self.served);
            }
            self.served = self.served.max(of.served);
            of.served += LEAST / of.weight();
            of.key
        });
        self.open.insert(
            chunk,
            Open {
                kind,
                given: true,
                source: key,
                at: self.now,
                reserved,
            },
        );
        self.list_loaded(chunk);
        self.order(chunk, kind)
    }

    /// A chunk to prepare for the source that was given the least time.
    fn prepare(&mut self) -> Option<Order> {
        loop {
            if self.sources.iter().map(|of| of.preparing).sum::<u32>() >= PREPARING {
                return None;
            }
            let mut best: Option<(f64, usize, u32, f64)> = None;
            for source in 0..self.sources.len() {
                let of = &self.sources[source];
                // What waits only for its check does not keep others from being prepared.
                let waits = of
                    .waiting
                    .iter()
                    .filter(|wait| wait.ready || wait.asked == 0)
                    .count();
                if of.preparing as usize + waits >= AHEAD {
                    continue;
                }
                let Some((distance, chunk)) = self.nearest_out(source) else {
                    continue;
                };
                let served = self.served_of(source);
                if best.is_none_or(|(least, ..)| served < least) {
                    best = Some((served, source, chunk, distance));
                }
            }
            let (_, source, chunk, distance) = best?;
            // It may have cut the range and with it this chunk: then look again.
            if self.has_room(chunk, distance) {
                return Some(self.give(chunk, Kind::Prepare, Some(source)));
            }
        }
    }

    fn served_of(&self, source: usize) -> f64 {
        let of = &self.sources[source];
        if of.idle {
            of.served.max(self.served)
        } else {
            of.served
        }
    }

    /// The nearest chunk a source wants that is out. Those that are ready go to its waiting list on the way.
    fn nearest_out(&mut self, source: usize) -> Option<(f64, u32)> {
        let mut nearest: Option<(f64, u32)> = None;
        for view in 0..self.sources[source].views.len() {
            let mut at = self.sources[source].views[view].wanted.len();
            while at > 0 {
                at -= 1;
                let near = self.sources[source].views[view].wanted[at];
                let node = &self.nodes[near.chunk as usize];
                if self.lacks(node) && node.state == ChunkState::Out {
                    if node.is_loose() && self.channels.get(node.channel).waits {
                        // Another channel's may go first.
                        continue;
                    }
                    if nearest.is_none_or(|(distance, _)| near.distance < distance) {
                        nearest = Some((near.distance, near.chunk));
                    }
                    break;
                }
                if self.lacks(node) {
                    self.wait(source, near.chunk);
                }
                self.sources[source].views[view].wanted.remove(at);
            }
        }
        nearest
    }

    fn wait(&mut self, source: usize, chunk: u32) {
        self.nodes[chunk as usize].flags |= WAITING;
        self.sources[source].waiting.push(First {
            chunk,
            need: Need::Stay,
            asked: 0,
            ready: false,
        });
    }

    /// A chunk to activate for the source that was given the least time.
    fn activate(&mut self) -> Option<Order> {
        let mut best: Option<(f64, usize)> = None;
        for source in 0..self.sources.len() {
            let mut any = false;
            let mut at = 0;
            while at < self.sources[source].waiting.len() {
                let First {
                    chunk,
                    asked,
                    ready,
                    ..
                } = self.sources[source].waiting[at];
                let node = &self.nodes[chunk as usize];
                let waits = node.has(WAITING)
                    && !node.has(OPEN | FAILED | REMOVED | EVICTED)
                    && node.state == ChunkState::Ready
                    && node.holders > 0
                    && self.limit(node) == ChunkState::Active;
                if !waits {
                    self.nodes[chunk as usize].flags &= !WAITING;
                    self.sources[source].waiting.swap_remove(at);
                    continue;
                }
                let ready = if asked == self.step {
                    ready
                } else {
                    self.is_ready(chunk)
                };
                let of = &mut self.sources[source].waiting[at];
                (of.asked, of.ready) = (self.step, ready);
                any |= ready;
                self.again |= !ready;
                at += 1;
            }
            let of = &mut self.sources[source];
            let has_nothing = of.waiting.is_empty() && of.preparing == 0;
            if has_nothing && of.views.iter().all(|view| view.wanted.is_empty()) {
                of.idle = true;
            }
            let served = self.served_of(source);
            if any && best.is_none_or(|(least, _)| served < least) {
                best = Some((served, source));
            }
        }
        let (_, source) = best?;
        let of = &self.sources[source];
        let near = |wait: &First| {
            let node = &self.nodes[wait.chunk as usize];
            (of.distance(&self.channels, node), wait.chunk)
        };
        let ready = of.waiting.iter().enumerate().filter(|(_, wait)| wait.ready);
        let (at, _) = ready.min_by(|(_, a), (_, b)| {
            let at = of.place(&self.nodes[a.chunk as usize]);
            search::sooner(&self.nodes, at, near(a), near(b))
        })?;
        let chunk = self.sources[source].waiting.swap_remove(at).chunk;
        Some(self.give(chunk, Kind::Activate, Some(source)))
    }

    /// Say what leaves, and take out what was said in an earlier step.
    fn take_out(&mut self) -> Option<Order> {
        while let Some(&Reverse((at, chunk))) = self.stays.peek() {
            if at > self.now {
                break;
            }
            self.stays.pop();
            let node = &self.nodes[chunk as usize];
            // Chunks are not taken out of the queues when something else becomes of them.
            if node.stage != Stage::Stay {
                continue;
            }
            if !self.goes_inactive(node) {
                self.stay(chunk);
                continue;
            }
            let at = self.may_leave(node);
            if at > self.now {
                self.stays.push(Reverse((at, chunk)));
                continue;
            }
            self.nodes[chunk as usize].stage = Stage::Leaving;
            self.leaving.push_back((self.now, chunk));
            self.say(chunk, ChunkEventKind::Leaving);
        }
        while let Some(&(at, chunk)) = self.leaving.front() {
            if at >= self.now {
                break;
            }
            self.leaving.pop_front();
            let node = &self.nodes[chunk as usize];
            if node.stage != Stage::Leaving {
                continue;
            }
            if !self.goes_inactive(node) {
                self.stay(chunk);
                self.say(chunk, ChunkEventKind::Active);
                continue;
            }
            // From here on it is not wholly in the world.
            self.nodes[chunk as usize].state = ChunkState::Ready;
            return Some(self.give(chunk, Kind::Deactivate, None));
        }
        while let Some(chunk) = self.release.pop_front() {
            let node = &self.nodes[chunk as usize];
            if node.stage != Stage::Release {
                continue;
            }
            if self.goes_out(node) {
                return Some(self.give(chunk, Kind::Release, None));
            }
            self.stay(chunk);
        }
        None
    }

    /// A chunk that was to leave is wanted again. Whoever waits for its room has to look for other room.
    fn stay(&mut self, chunk: u32) {
        let node = &mut self.nodes[chunk as usize];
        node.stage = Stage::None;
        let of = self.channels.at(node.channel);
        self.again |= std::mem::take(&mut of.waits);
    }

    pub(super) fn take_report(&mut self, order: Order, outcome: Outcome, spent: Duration) {
        let (id, kind) = match order {
            Order::Prepare(id) => (id, Kind::Prepare),
            Order::Activate(id) => (id, Kind::Activate),
            Order::Deactivate(id) => (id, Kind::Deactivate),
            Order::Release(id) => (id, Kind::Release),
        };
        let Some(chunk) = self.find(&id) else { return };
        let Some(open) = self
            .open
            .get_mut(&chunk)
            .filter(|open| open.kind == kind && open.given)
        else {
            return;
        };
        let asked_by = open.source;
        let source = asked_by
            .and_then(|key| self.source_index.get(&key))
            .map(|&at| at as usize);
        if let Some(source) = source {
            let of = &mut self.sources[source];
            of.served += spent.as_secs_f64() / of.weight();
        }
        if outcome == Outcome::More {
            if kind != Kind::Prepare {
                open.given = false;
                self.unfinished.push_back(chunk);
                self.work = true;
            }
            return;
        }
        let Open { at, reserved, .. } = self.open.remove(&chunk).expect("it was just there");
        self.nodes[chunk as usize].flags &= !OPEN;
        self.work = true;
        if let (Kind::Prepare, Some(source)) = (kind, source) {
            self.sources[source].preparing -= 1;
        }
        let bytes = match outcome {
            Outcome::Done { bytes } => Some(bytes),
            _ => None,
        };
        match kind {
            Kind::Prepare => {
                let of = self.channels.at(id.channel.0);
                of.reserved -= reserved;
                // It takes something else than what room was kept for, or stays though it was to leave.
                of.waits = false;
                let took = Duration::from_nanos(self.now - at).as_secs_f64();
                of.usual += (took - of.usual) * LATEST;
                match bytes {
                    Some(bytes) => {
                        of.typical = if of.typical == 0.0 {
                            bytes as f64
                        } else {
                            of.typical + (bytes as f64 - of.typical) * LATEST
                        };
                        self.become_ready(chunk);
                        self.set_bytes(chunk, 0, bytes);
                        match source {
                            Some(source) if self.is_wanting(chunk) => self.wait(source, chunk),
                            None => self.rescan |= self.is_passed_over(chunk, asked_by.is_some()),
                            _ => {}
                        }
                    }
                    None => {
                        self.fail(chunk);
                        self.unlist_loaded(chunk);
                    }
                }
            }
            Kind::Activate => match bytes {
                Some(bytes) => {
                    let node = &mut self.nodes[chunk as usize];
                    (node.state, node.since) = (ChunkState::Active, self.now);
                    let before = node.bytes;
                    // What it took in the world before that says nothing any more.
                    let at = self.nodes[chunk as usize].loaded_at;
                    self.took[at as usize] = before;
                    self.set_bytes(chunk, before, bytes);
                    self.say(chunk, ChunkEventKind::Active);
                }
                None => self.fail(chunk),
            },
            Kind::Deactivate => {
                let before = self.nodes[chunk as usize].bytes;
                self.set_bytes(chunk, before, bytes.unwrap_or(before));
                self.become_ready(chunk);
                if self.is_wanting(chunk) {
                    self.rescan = true;
                    self.stay(chunk);
                }
            }
            Kind::Release => {
                let of = self.channels.at(id.channel.0);
                of.used -= self.nodes[chunk as usize].bytes;
                of.waits = false;
                let node = &mut self.nodes[chunk as usize];
                node.state = ChunkState::Out;
                node.flags &= !(EVICTED | WANTED);
                self.say(chunk, ChunkEventKind::Out);
                self.unlist_loaded(chunk);
                self.rescan |= self.is_wanting(chunk);
            }
        }
        self.settle(chunk);
    }

    /// Whether somebody holds a chunk that was prepared, and it is in no list: the source or body it was prepared
    /// for is gone, and a search leaves out what is being prepared.
    fn is_passed_over(&self, chunk: u32, for_a_source: bool) -> bool {
        self.nodes[chunk as usize].holders > 0
            && (for_a_source || !self.first.iter().any(|first| first.chunk == chunk))
    }

    fn become_ready(&mut self, chunk: u32) {
        let node = &mut self.nodes[chunk as usize];
        (node.state, node.since) = (ChunkState::Ready, self.now);
        node.flags &= !WANTED;
        self.say(chunk, ChunkEventKind::Ready);
    }

    fn fail(&mut self, chunk: u32) {
        self.nodes[chunk as usize].flags |= FAILED;
        self.say(chunk, ChunkEventKind::Failed);
    }
}
