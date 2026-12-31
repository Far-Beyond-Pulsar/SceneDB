//! One player's side of the server: what it is subscribed to, what it acknowledged, and what it is sent.

use std::any::Any;
use std::collections::VecDeque;

use ahash::AHashMap;

use super::fanout::{FanoutState, Head};
use super::values::{split_values, ValueSet};
use super::wire::{put_varint, varint_len};
use super::{Ack, Budget, Cell, FanoutOps, NetId, Parcel, ViewerOps, HISTORY, OWN, SHARED, VALUES};

/// Sends between two looks at what is in range.
const LOOK_EVERY: u32 = 3;
/// Datagrams remembered until they are acknowledged.
const MAX_FLIGHTS: usize = 64;
/// Most bytes of a number: a diff is headed by the one it goes by (and by its length if it is of values), a
/// datagram by its tick and its own.
const HEAD: usize = 5;
/// Largest part of the values that are too long for a datagram.
const MAX_PART: usize = 32 * 1024;

/// How far the player is with something that has versions.
#[derive(Clone, Copy, Default)]
struct Progress {
    /// Newest version the player has, 0 for none.
    acked: u32,
    /// Version last sent, 0 for none, and when.
    sent: u32,
    sent_tick: u32,
}

impl Progress {
    fn new(tick: u32) -> Self {
        Self { sent_tick: tick, ..Self::default() }
    }

    /// How overdue `version` is, 1 being just due.
    #[inline]
    fn due(&self, version: u32, when: &When, period: u32) -> Option<f32> {
        if self.acked == version {
            return None;
        }
        let waited = when.tick.wrapping_sub(self.sent_tick);
        let first = self.sent == 0;
        // Said already and on its way: only again once it must be lost.
        let period = if self.sent == version { period.max(when.again) } else { period };
        (first || waited >= period).then(|| waited as f32 / period as f32 + if first { 4.0 } else { 0.0 })
    }

    #[inline]
    fn sent(&mut self, version: u32, tick: u32) {
        self.sent = version;
        self.sent_tick = tick;
    }
}

struct When {
    tick: u32,
    /// How long an update is on its way at most.
    again: u32,
}

/// A segment the player is told about.
struct Subscription {
    segment: u32,
    /// Where the segment was at the last look. One that moved since is left alone until the next.
    cell: Cell,
    frame: u32,
    state: Progress,
    values: Progress,
    /// Datagrams before this one are from an earlier subscription.
    since: u32,
    /// Sends from one update to the next.
    period: u32,
    /// The objects the player was counted to know through this segment.
    roster: u32,
    ids: Vec<NetId>,
}

/// A datagram on its way.
#[derive(Default)]
struct Flight {
    number: u32,
    tick: u32,
    /// What it holds: the number it goes by, and its version.
    diffs: Vec<(u32, u32)>,
}

/// Something to send.
#[derive(Clone, Copy)]
struct Pick {
    /// The number it goes by.
    id: u32,
    /// Its subscription, if it is of a segment.
    at: u32,
    version: u32,
    age: u32,
    /// How overdue it is, 1 being just due.
    due: f32,
}

/// See [`Viewer`](super::Viewer).
pub(super) struct ViewerState {
    id: u32,
    position: [f64; 3],
    /// By segment.
    subscriptions: Vec<Subscription>,
    /// How far the player is with the values that belong to no segment.
    shared: Progress,
    own: Progress,
    flights: VecDeque<Flight>,
    /// Flights that landed, for their memory.
    landed: Vec<Flight>,
    number: u32,
    tokens: f64,
    spent_us: u64,
    look_at: u32,
    /// Ticks from a send to its acknowledgement.
    delay: f32,
    /// How many subscribed segments hold each object the player knows.
    known: AHashMap<NetId, u8>,
    /// Known objects that were in none at some point.
    missing: Vec<NetId>,
    picks: Vec<Pick>,
    near: Vec<(u32, f64)>,
    entered: Vec<NetId>,
    left: Vec<NetId>,
    dropped: Vec<u32>,
    datagram: Vec<u8>,
}

/// How often a segment this far away is sent: every tick in the nearest third of the range, every second tick
/// in the next, then every fourth. Both are squared.
fn period(distance2: f64, range2: f64) -> u32 {
    match 9.0 * distance2 / range2.max(1.0) {
        near if near < 1.0 => 1,
        middle if middle < 4.0 => 2,
        _ => 4,
    }
}

fn world(world: &dyn FanoutOps) -> &FanoutState {
    (world as &dyn Any).downcast_ref().expect("a fanout of this library")
}

impl ViewerState {
    pub fn new(position: [f64; 3], id: u32) -> Self {
        Self {
            id,
            position,
            subscriptions: Vec::new(),
            shared: Progress::default(),
            own: Progress::default(),
            flights: VecDeque::new(),
            landed: Vec::new(),
            number: 0,
            tokens: 0.0,
            spent_us: 0,
            look_at: id % LOOK_EVERY,
            delay: 3.0,
            known: AHashMap::new(),
            missing: Vec::new(),
            picks: Vec::new(),
            near: Vec::new(),
            entered: Vec::new(),
            left: Vec::new(),
            dropped: Vec::new(),
            datagram: Vec::new(),
        }
    }

    fn arrived(&mut self, flight: &Flight) {
        // A datagram holds the diffs of segments in rising order unless the budget was short, so the next one
        // is mostly right after the last.
        let mut next = 0;
        for &(id, version) in &flight.diffs {
            let progress = match id {
                SHARED => &mut self.shared,
                OWN => &mut self.own,
                _ => {
                    let segment = id % VALUES;
                    let is = |at: &usize| self.subscriptions.get(*at).is_some_and(|s| s.segment == segment);
                    let search = || self.subscriptions.binary_search_by_key(&segment, |s| s.segment).ok();
                    let Some(at) = Some(next).filter(is).or_else(search) else { continue };
                    next = at + 1;
                    let subscription = &mut self.subscriptions[at];
                    if flight.number < subscription.since {
                        continue;
                    }
                    if id < VALUES {
                        &mut subscription.state
                    } else {
                        &mut subscription.values
                    }
                }
            };
            progress.acked = progress.acked.max(version);
        }
    }

    /// Subscribe to what is in range and drop what is not.
    fn look(&mut self, world: &FanoutState) {
        let mut near = std::mem::take(&mut self.near);
        near.clear();
        let enter2 = world.range.enter * world.range.enter;
        world.near(self.position, world.range.exit, |segment, distance2| near.push((segment, distance2)));
        near.sort_unstable_by_key(|(segment, _)| *segment);
        // Between the two ends of the range only what is known already stays.
        let mut had = self.subscriptions.iter().map(|s| s.segment).peekable();
        near.retain(|(segment, distance2)| {
            while had.next_if(|had| had < segment).is_some() {}
            *distance2 <= enter2 || had.peek() == Some(segment)
        });
        limit(&mut near, world);

        let mut old = std::mem::take(&mut self.subscriptions).into_iter().peekable();
        let mut next = Vec::with_capacity(near.len());
        for &(segment, distance2) in &near {
            while let Some(gone) = old.next_if(|s| s.segment < segment) {
                self.drop_segment(&gone);
            }
            let period = period(distance2, enter2);
            let Head { cell, frame, roster, .. } = world.heads[segment as usize];
            match old.next_if(|s| s.segment == segment) {
                Some(kept) => next.push(Subscription { cell, frame, period, ..kept }),
                None => next.push(Subscription {
                    segment,
                    cell,
                    frame,
                    state: Progress::new(world.tick),
                    values: Progress::new(world.tick),
                    since: self.number.wrapping_add(1),
                    period,
                    // Differs, so its objects are counted.
                    roster: roster.wrapping_sub(1),
                    ids: Vec::new(),
                }),
            }
        }
        for gone in old {
            self.drop_segment(&gone);
        }
        self.subscriptions = next;
        self.near = near;
    }

    fn drop_segment(&mut self, gone: &Subscription) {
        self.dropped.push(gone.segment);
        for &id in gone.ids.iter().filter(|id| !id.is_none()) {
            forget(&mut self.known, &mut self.missing, id);
        }
    }

    /// The known objects that are in no subscribed segment are gone. Only right after a look: until then one
    /// may have moved to a new segment.
    fn part(&mut self) {
        for id in self.missing.drain(..) {
            if self.known.get(&id) == Some(&0) {
                self.known.remove(&id);
                self.left.push(id);
            }
        }
    }

    /// Count the objects of the segments whose objects changed, and pick what is due.
    fn pick(&mut self, world: &FanoutState, when: &When) {
        let Self { subscriptions, picks, entered, known, missing, .. } = self;
        for (at, subscription) in subscriptions.iter_mut().enumerate() {
            let segment = subscription.segment;
            let head = &world.heads[segment as usize];
            if (head.frame, head.cell) != (subscription.frame, subscription.cell) {
                continue;
            }
            if head.roster != subscription.roster {
                subscription.roster = head.roster;
                let has = world.ids(segment);
                meet(&mut subscription.ids, has, (known, entered, missing));
            }
            if !head.open {
                continue;
            }
            let wanted = &world.wanted[segment as usize];
            let period = subscription.period;
            if let Some(due) = subscription.state.due(head.version, when, period) {
                let age = head.age(subscription.state.acked);
                wanted.state.ask(age);
                picks.push(Pick { id: segment, at: at as u32, version: head.version, age, due });
            }
            if let Some(due) = subscription.values.due(head.values, when, period) {
                let age = world.bodies[segment as usize].values.age(subscription.values.acked);
                wanted.values.ask(age);
                picks.push(Pick { id: VALUES + segment, at: at as u32, version: head.values, age, due });
            }
        }
    }

    fn progress(&mut self, pick: &Pick) -> &mut Progress {
        match pick.id {
            SHARED => &mut self.shared,
            OWN => &mut self.own,
            id if id < VALUES => &mut self.subscriptions[pick.at as usize].state,
            _ => &mut self.subscriptions[pick.at as usize].values,
        }
    }

    /// The bytes of what was picked.
    #[inline]
    fn diff<'w>(&self, world: &'w FanoutState, pick: &Pick) -> &'w [u8] {
        let body = |id: u32| &world.bodies[(id % VALUES) as usize];
        match pick.id {
            SHARED => world.shared.0.diffs.get(pick.age),
            OWN => world.own.get(&self.id).map_or(&[], |(own, _)| own.diffs.get(pick.age)),
            id if id < VALUES => body(id).diffs.get(pick.age),
            id => body(id).values.diffs.get(pick.age),
        }
    }

    fn launch(&mut self, flight: Flight) {
        if self.flights.len() == MAX_FLIGHTS {
            let lost = self.flights.pop_front();
            self.landed.extend(lost);
        }
        self.flights.push_back(flight);
    }

    /// Send the datagram, if there is anything in it.
    fn send(&mut self, flight: &mut Flight, overhead: usize, send: &mut dyn FnMut(Parcel<'_>)) {
        if self.datagram.is_empty() {
            return;
        }
        self.tokens -= (self.datagram.len() + overhead) as f64;
        send(Parcel::Datagram(&self.datagram));
        self.datagram.clear();
        let mut empty = self.landed.pop().unwrap_or_default();
        empty.diffs.clear();
        self.launch(std::mem::replace(flight, empty));
    }
}

/// `had` becomes `has`: count who is there now, and who is not any more.
fn meet(
    had: &mut Vec<NetId>,
    has: &[NetId],
    (known, entered, missing): (&mut AHashMap<NetId, u8>, &mut Vec<NetId>, &mut Vec<NetId>),
) {
    let slot = |ids: &[NetId], slot: usize| ids.get(slot).copied().unwrap_or_default();
    for at in 0..had.len().max(has.len()) {
        let (had, has) = (slot(had, at), slot(has, at));
        if had == has {
            continue;
        }
        if !has.is_none() {
            let count = known.entry(has).or_insert_with(|| {
                entered.push(has);
                0
            });
            *count += 1;
        }
        if !had.is_none() {
            forget(known, missing, had);
        }
    }
    had.clear();
    had.extend_from_slice(has);
}

/// One segment less holds `id`.
fn forget(known: &mut AHashMap<NetId, u8>, missing: &mut Vec<NetId>, id: NetId) {
    if let Some(count) = known.get_mut(&id) {
        *count = count.saturating_sub(1);
        if *count == 0 {
            missing.push(id);
        }
    }
}

/// Keep the nearest segments, up to the most objects a player may have, by segment.
fn limit(near: &mut Vec<(u32, f64)>, world: &FanoutState) {
    let most = world.range.max_objects;
    if near.len() * world.plan.slots <= most {
        return;
    }
    let objects = |segment: u32| world.ids(segment).iter().filter(|id| !id.is_none()).count();
    if near.iter().map(|(segment, _)| objects(*segment)).sum::<usize>() <= most {
        return;
    }
    near.sort_unstable_by(|a, b| a.1.total_cmp(&b.1).then(a.0.cmp(&b.0)));
    let mut total = 0;
    let fit = near.iter().take_while(|(segment, _)| {
        total += objects(*segment);
        total <= most
    });
    let fit = fit.count();
    near.truncate(fit);
    near.sort_unstable_by_key(|(segment, _)| *segment);
}

impl ViewerOps for ViewerState {
    fn look_from(&mut self, position: [f64; 3]) {
        if position.iter().all(|v| v.is_finite()) {
            self.position = position;
        }
    }

    fn reset(&mut self) {
        self.subscriptions.clear();
        self.shared = Progress::default();
        self.own = Progress::default();
        self.flights.clear();
        self.known.clear();
        self.missing.clear();
        self.picks.clear();
        self.entered.clear();
        self.left.clear();
        self.dropped.clear();
        self.look_at = 0;
    }

    fn acknowledge(&mut self, ack: Ack, tick: u32) {
        let mut flights = std::mem::take(&mut self.flights);
        for _ in 0..flights.len() {
            let Some(flight) = flights.pop_front() else { break };
            let age = ack.newest.wrapping_sub(flight.number);
            if age >= 1 << 31 {
                flights.push_back(flight);
                continue;
            }
            if age < 64 && ack.received >> age & 1 == 1 {
                let took = tick.wrapping_sub(flight.tick) as f32;
                self.delay += (took.min(64.0) - self.delay) * 0.1;
                self.arrived(&flight);
            } else if age < 64 {
                flights.push_back(flight);
                continue;
            }
            self.landed.push(flight);
        }
        self.landed.truncate(4);
        self.flights = flights;
    }

    fn select(&mut self, fanout: &dyn FanoutOps) {
        let world = world(fanout);
        self.entered.clear();
        self.left.clear();
        self.dropped.clear();
        self.picks.clear();
        let exit2 = world.range.exit * world.range.exit;
        let opened = |(frame, cell): &(u32, Cell)| world.distance2(self.position, *frame, *cell) <= exit2;
        let look = world.tick.wrapping_sub(self.look_at) < 1 << 31 || self.number == 0;
        let look = look || world.opened.iter().any(opened);
        if look {
            self.look_at = world.tick.wrapping_add(LOOK_EVERY);
            self.look(world);
        }
        let when = When { tick: world.tick, again: self.delay.ceil() as u32 + 2 };
        self.pick(world, &when);
        if look {
            self.part();
        }
        let own = world.own.get(&self.id);
        let sets = [(SHARED, Some(&world.shared), &self.shared), (OWN, own, &self.own)];
        for (id, set, progress) in sets {
            let Some((set, asked)): Option<&(ValueSet, _)> = set else { continue };
            if let Some(due) = progress.due(set.version, &when, 1) {
                let age = set.age(progress.acked);
                asked.ask(age);
                self.picks.push(Pick { id, at: 0, version: set.version, age, due });
            }
        }
    }

    fn pack(
        &mut self,
        fanout: &dyn FanoutOps,
        budget: &Budget,
        limit: usize,
        now_us: u64,
        send: &mut dyn FnMut(Parcel<'_>),
    ) -> bool {
        let world = world(fanout);
        let passed = now_us.saturating_sub(self.spent_us) as f64 / 1e6;
        self.spent_us = now_us;
        self.tokens = (self.tokens + passed * budget.bytes_per_s as f64).min(budget.burst as f64);
        let kept = (self.tokens - limit as f64).max(0.0);
        self.tokens -= kept;
        let mut picks = std::mem::take(&mut self.picks);
        let mut cost = 0;
        picks.retain(|pick| {
            let bytes = self.diff(world, pick);
            cost += bytes.len() + HEAD;
            if bytes.is_empty() {
                // Changed and changed back: there is nothing to say, and the player does not have this version
                // to build on. With values there is no such thing: they build on nothing.
                let progress = self.progress(pick);
                progress.sent(pick.version, world.tick);
                if pick.id >= VALUES {
                    progress.acked = pick.version;
                }
            }
            !bytes.is_empty()
        });
        if cost as f64 > self.tokens {
            picks.sort_unstable_by(|a, b| b.due.total_cmp(&a.due));
        }
        let mut flight = self.landed.pop().unwrap_or_default();
        flight.diffs.clear();
        self.datagram.clear();
        let mut held_back = false;
        for pick in &picks {
            let diff = self.diff(world, pick);
            let mut size = varint_len(pick.id.into()) + diff.len();
            if pick.id >= VALUES {
                size += varint_len(diff.len() as u64);
                if size + 2 * HEAD > budget.datagram {
                    // It will arrive, so the player has it. It is paid for later.
                    let progress = self.progress(pick);
                    progress.sent(pick.version, world.tick);
                    progress.acked = pick.version;
                    self.tokens -= (size + budget.overhead) as f64;
                    let lasting = pick.id >= SHARED;
                    split_values(diff, MAX_PART, |bytes| send(Parcel::Values { tick: world.tick, lasting, bytes }));
                    continue;
                }
            }
            if self.datagram.len() + size > budget.datagram {
                self.send(&mut flight, budget.overhead, send);
            }
            let begun = if self.datagram.is_empty() { 2 * HEAD } else { self.datagram.len() };
            if (begun + size + budget.overhead) as f64 > self.tokens {
                held_back = kept > 0.0;
                break;
            }
            if self.datagram.is_empty() {
                self.number = self.number.wrapping_add(1);
                (flight.number, flight.tick) = (self.number, world.tick);
                put_varint(&mut self.datagram, world.tick.into());
                put_varint(&mut self.datagram, self.number.into());
            }
            put_varint(&mut self.datagram, pick.id.into());
            if pick.id >= VALUES {
                put_varint(&mut self.datagram, diff.len() as u64);
            }
            self.datagram.extend_from_slice(diff);
            flight.diffs.push((pick.id, pick.version));
            self.progress(pick).sent(pick.version, world.tick);
        }
        self.send(&mut flight, budget.overhead, send);
        self.landed.push(flight);
        self.picks = picks;
        self.tokens += kept;
        held_back
    }

    fn objects(&self) -> usize {
        self.known.len()
    }

    fn knows(&self, object: NetId) -> bool {
        self.known.contains_key(&object)
    }

    fn entered(&self) -> &[NetId] {
        &self.entered
    }

    fn left(&self) -> &[NetId] {
        &self.left
    }

    fn dropped(&self) -> &[u32] {
        &self.dropped
    }
}

// The bits of an acknowledgement reach further back than the versions do.
const _: () = assert!(HISTORY <= 64);
