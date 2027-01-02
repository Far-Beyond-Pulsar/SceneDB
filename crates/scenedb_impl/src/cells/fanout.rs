//! The reading side: which segments are where, the last versions of their blocks, and the diffs between them,
//! each made once whoever needs it.

use std::sync::Arc;

use ahash::AHashMap;

use super::block::{self, Block, Spot};
use super::frames::Frames;
use super::plan::Plan;
use super::values::{Asked, Diffs, ValueSet};
use super::{Anchor, Audience, Cell, EncodePart, FanoutOps, Frame, NetId, Part, Range, Value, HISTORY};
use pulsar_scenedb::stream::FrameKey;

/// What every viewer reads of every segment in its range at every tick, apart from the rest of the segment.
#[derive(Clone, Copy, Default)]
pub(super) struct Head {
    pub cell: Cell,
    /// Its frame, by its number in [`Frames`].
    pub frame: u32,
    pub open: bool,
    /// The version players are brought to.
    pub version: u32,
    /// The first version that is about this cell.
    pub since: u32,
    /// Counts how often its objects changed.
    pub roster: u32,
    /// The version of its values.
    pub values: u32,
}

impl Head {
    /// The version `acked` as an age, 0 when it cannot be built on.
    #[inline]
    pub fn age(&self, acked: u32) -> u32 {
        let age = self.version.wrapping_sub(acked);
        if acked >= self.since && acked != 0 && age < HISTORY {
            age
        } else {
            0
        }
    }
}

/// The ages somebody wants the diffs of, of a segment.
#[derive(Default)]
pub(super) struct Wanted {
    pub state: Asked,
    pub values: Asked,
}

/// The last versions of a block, in one piece of memory with room for `room` objects each.
struct History {
    room: usize,
    slots: [u8; HISTORY as usize],
    ids: Vec<NetId>,
    bytes: Vec<u8>,
}

impl History {
    fn new() -> Self {
        Self { room: 0, slots: [0; HISTORY as usize], ids: Vec::new(), bytes: Vec::new() }
    }

    #[inline]
    fn get(&self, version: u32, stride: usize) -> Block<'_> {
        let at = (version % HISTORY) as usize;
        let (from, slots) = (at * self.room, usize::from(self.slots[at]));
        Block { ids: &self.ids[from..from + slots], bytes: &self.bytes[from * stride..(from + slots) * stride] }
    }

    fn set(&mut self, version: u32, block: Block<'_>, plan: &Plan) {
        let slots = block.ids.len();
        if slots > self.room {
            self.grow(slots.next_power_of_two().min(plan.slots), plan.stride);
        }
        let at = (version % HISTORY) as usize;
        let from = at * self.room;
        self.slots[at] = slots as u8;
        self.ids[from..from + slots].copy_from_slice(block.ids);
        self.bytes[from * plan.stride..(from + slots) * plan.stride].copy_from_slice(block.bytes);
    }

    fn grow(&mut self, room: usize, stride: usize) {
        let mut ids = vec![NetId::NONE; room * HISTORY as usize];
        let mut bytes = vec![0; room * HISTORY as usize * stride];
        for version in 0..HISTORY {
            let old = self.get(version, stride);
            let from = version as usize * room;
            ids[from..from + old.ids.len()].copy_from_slice(old.ids);
            bytes[from * stride..][..old.bytes.len()].copy_from_slice(old.bytes);
        }
        (self.room, self.ids, self.bytes) = (room, ids, bytes);
    }
}

/// The rest of a segment.
pub(super) struct Body {
    history: History,
    pub diffs: Diffs,
    /// The key of the frame it is in.
    frame: FrameKey,
    /// The turn its version is of.
    turn: u64,
    /// Its objects before this turn, if they changed in it.
    moved: Option<Vec<NetId>>,
    /// What its objects say of themselves to those in range.
    pub values: ValueSet,
}

/// The values of an object.
#[derive(Default)]
struct Object {
    /// The segment that holds it, once one does.
    home: Option<u32>,
    values: Vec<(u16, Audience, Arc<[u8]>)>,
}

pub(super) struct FanoutState {
    pub plan: Plan,
    pub range: Range,
    pub heads: Vec<Head>,
    pub wanted: Vec<Wanted>,
    pub bodies: Vec<Body>,
    frames: Frames,
    /// Cells that got a segment this tick, each with its frame.
    pub opened: Vec<(u32, Cell)>,
    pub tick: u32,
    /// Counts the calls of `begin`, from 1.
    turn: u64,
    /// The segments whose objects changed in this turn.
    moved: Vec<u32>,
    objects: AHashMap<NetId, Object>,
    /// The values every player gets.
    pub shared: (ValueSet, Asked),
    /// The values one player alone gets.
    pub own: AHashMap<u32, (ValueSet, Asked)>,
}

impl FanoutState {
    pub fn new(plan: Plan, range: Range) -> Self {
        let frames = Frames::new(plan.cell_size(), plan.overhang());
        Self {
            plan,
            range,
            heads: Vec::new(),
            wanted: Vec::new(),
            bodies: Vec::new(),
            frames,
            opened: Vec::new(),
            tick: 0,
            turn: 0,
            moved: Vec::new(),
            objects: AHashMap::new(),
            shared: Default::default(),
            own: AHashMap::new(),
        }
    }

    /// The objects of a segment now. An empty slot is [`NetId::NONE`].
    pub fn ids(&self, segment: u32) -> &[NetId] {
        let head = &self.heads[segment as usize];
        if !head.open {
            return &[];
        }
        self.bodies[segment as usize].history.get(head.version, self.plan.stride).ids
    }

    fn take(&mut self, frame: &Frame) {
        for &segment in &frame.closed {
            self.close(segment);
        }
        for part in &frame.parts {
            let (from, to) = (part.from as usize, (part.from + part.slots) as usize);
            let stride = self.plan.stride;
            let block = Block { ids: &frame.ids[from..to], bytes: &frame.bytes[from * stride..to * stride] };
            self.refresh(part, block);
        }
    }

    fn refresh(&mut self, part: &Part, block: Block<'_>) {
        let at = part.segment as usize;
        while self.heads.len() <= at {
            self.heads.push(Head::default());
            self.wanted.push(Wanted::default());
            self.bodies.push(Body {
                history: History::new(),
                frame: FrameKey::default(),
                diffs: Diffs::default(),
                turn: 0,
                moved: None,
                values: ValueSet::default(),
            });
        }
        let before = self.ids(part.segment);
        let before = (before != block.ids).then(|| before.to_vec());
        let (head, body) = (&mut self.heads[at], &mut self.bodies[at]);
        if body.turn != self.turn {
            body.turn = self.turn;
            head.version += 1;
            body.diffs.clear();
        }
        if part.opened {
            head.cell = part.cell;
            body.frame = part.frame;
            head.frame = self.frames.insert(part.frame, part.cell, part.segment);
            head.since = head.version;
            head.open = true;
            self.opened.push((head.frame, part.cell));
        }
        body.history.set(head.version, block, &self.plan);
        if let Some(before) = before {
            self.house(part.segment, before);
        }
    }

    /// The objects of a segment are others than `before`.
    fn house(&mut self, segment: u32, before: Vec<NetId>) {
        let at = segment as usize;
        self.heads[at].roster = self.heads[at].roster.wrapping_add(1);
        if self.bodies[at].moved.is_none() {
            self.bodies[at].moved = Some(before);
            self.moved.push(segment);
        }
    }

    fn close(&mut self, segment: u32) {
        let at = segment as usize;
        if !self.heads.get(at).is_some_and(|head| head.open) {
            return;
        }
        let before = self.ids(segment).to_vec();
        self.house(segment, before);
        let head = &mut self.heads[at];
        head.open = false;
        self.frames.remove(head.frame, head.cell, segment);
    }

    fn set_value(&mut self, to: Audience, home: Option<u32>, object: NetId, field: u16, bytes: Arc<[u8]>) {
        let set = match to {
            Audience::Near => {
                let Some(home) = home else { return };
                let values = &mut self.bodies[home as usize].values;
                values.set(self.turn, object, field, bytes);
                self.heads[home as usize].values = values.version;
                return;
            }
            Audience::Everyone => &mut self.shared.0,
            Audience::Player(player) => &mut self.own.entry(player).or_default().0,
        };
        set.set(self.turn, object, field, bytes);
    }

    fn remove_values(&mut self, to: Audience, home: Option<u32>, object: NetId, field: Option<u16>) {
        let set = match to {
            Audience::Near => home.map(|home| &mut self.bodies[home as usize].values),
            Audience::Everyone => Some(&mut self.shared.0),
            Audience::Player(player) => self.own.get_mut(&player).map(|(set, _)| set),
        };
        if let Some(set) = set {
            set.remove(object, field);
        }
    }

    fn say(&mut self, value: Value) {
        let Value { object: id, field, to, bytes } = value;
        let object = self.objects.entry(id).or_default();
        let home = object.home;
        match object.values.iter_mut().find(|(known, ..)| *known == field) {
            // Who has it need not hear it again.
            Some((_, audience, known)) if *audience == to && *known == bytes => return,
            Some(known) => {
                let (_, before, _) = std::mem::replace(known, (field, to, bytes.clone()));
                if before != to {
                    self.remove_values(before, home, id, Some(field));
                }
            }
            None => object.values.push((field, to, bytes.clone())),
        }
        self.set_value(to, home, id, field, bytes);
    }

    /// Bring the values of the objects that changed segment along.
    fn move_values(&mut self) {
        for segment in std::mem::take(&mut self.moved) {
            let before = self.bodies[segment as usize].moved.take().unwrap_or_default();
            let now = self.ids(segment).to_vec();
            for id in before.iter().filter(|id| !id.is_none() && !now.contains(id)) {
                self.bodies[segment as usize].values.remove(*id, None);
                // Unless another segment has it already.
                if let Some(object) = self.objects.get_mut(id) {
                    object.home = object.home.filter(|home| *home != segment);
                }
            }
            for id in now.into_iter().filter(|id| !id.is_none() && !before.contains(id)) {
                let object = self.objects.entry(id).or_default();
                object.home = Some(segment);
                let near = object.values.iter().filter(|(_, to, _)| *to == Audience::Near);
                let near: Vec<_> = near.map(|(field, _, bytes)| (*field, bytes.clone())).collect();
                for (field, bytes) in near {
                    self.set_value(Audience::Near, Some(segment), id, field, bytes);
                }
            }
        }
    }

    fn forget(&mut self, id: NetId) {
        let Some(object) = self.objects.remove(&id) else { return };
        for (_, to, _) in object.values {
            self.remove_values(to, object.home, id, None);
        }
    }

    /// Every segment within `radius` of `point`, with its distance squared.
    pub fn near(&self, point: [f64; 3], radius: f64, mut each: impl FnMut(u32, f64)) {
        let limit = radius * radius;
        self.frames.visit(point, radius, |segment| {
            let head = &self.heads[segment as usize];
            let distance2 = self.distance2(point, head.frame, head.cell);
            if distance2 <= limit {
                each(segment, distance2);
            }
        });
    }

    /// How far `point`, in the world, is from the nearest place an object of `cell` of this frame can be, squared.
    #[inline]
    pub fn distance2(&self, point: [f64; 3], frame: u32, cell: Cell) -> f64 {
        self.frames.distance2(point, frame, cell)
    }
}

/// Make the diffs that were asked for of some segments.
fn encode(plan: &Plan, heads: &[Head], wanted: &mut [Wanted], bodies: &mut [Body]) {
    for ((head, wanted), body) in heads.iter().zip(wanted).zip(bodies) {
        let (state, values) = (wanted.state.take(), wanted.values.take());
        if state != 0 {
            let history = &body.history;
            let now = history.get(head.version, plan.stride);
            let spot = Spot { frame: body.frame, cell: head.cell };
            body.diffs.make(state, |age, out| {
                let base = (age != 0).then(|| (age, history.get(head.version - age, plan.stride)));
                block::write(plan, spot, head.version, now, base, out);
            });
        }
        if values != 0 {
            body.values.encode(values);
        }
    }
}

impl FanoutOps for FanoutState {
    fn begin(
        &mut self,
        tick: u32,
        frames: &mut dyn Iterator<Item = Frame>,
        values: &mut dyn Iterator<Item = Value>,
        gone: &mut dyn Iterator<Item = NetId>,
    ) {
        self.tick = tick;
        self.turn += 1;
        self.opened.clear();
        for frame in frames {
            self.take(&frame);
        }
        for value in values {
            self.say(value);
        }
        self.move_values();
        for id in gone {
            self.forget(id);
        }
    }

    fn encode_parts(&mut self, parts: usize) -> Vec<EncodePart<'_>> {
        let own = self.own.values_mut();
        for (set, asked) in own.chain([&mut self.shared]) {
            set.encode(asked.take());
        }
        let size = self.heads.len().div_ceil(parts.max(1)).max(1);
        let plan = &self.plan;
        let pieces = self.heads.chunks(size).zip(self.wanted.chunks_mut(size)).zip(self.bodies.chunks_mut(size));
        pieces
            .map(|((heads, wanted), bodies)| EncodePart(Box::new(move || encode(plan, heads, wanted, bodies))))
            .collect()
    }

    fn segments(&self) -> usize {
        self.frames.segments
    }

    fn set_anchor(&mut self, frame: FrameKey, anchor: Option<Anchor>) {
        self.frames.set_anchor(frame, anchor);
    }

    fn clear_values(&mut self) {
        #[expect(
            clippy::needless_collect,
            reason = "forgetting an object removes it from the map"
        )]
        for id in self.objects.keys().copied().collect::<Vec<_>>() {
            self.forget(id);
        }
    }

    fn forget_player(&mut self, player: u32) {
        self.own.remove(&player);
    }
}
