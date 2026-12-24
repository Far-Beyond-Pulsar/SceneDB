//! The client's side: from records and values to a world.

use std::cell::RefCell;

use ahash::AHashMap;

use super::super::mirror::MirrorState;
use super::super::plan::Plan;
use super::super::{Ack, MirrorOps, NetId, ReadError, Said, Seen};
use super::{read_self, Kind, Kinds, Where, Who, WorldMirrorOps, WorldSchema, SELF};
use crate::replication::ErrorCode;
use crate::{Entity, World};

/// Most objects a client keeps something of. A server's limit for one player is far below it.
const MOST_OBJECTS: usize = 1 << 18;
/// How long something read of an object that never entered is kept, in ticks.
const STRAY_TICKS: u32 = 600;

/// A record as numbers and plain bytes.
#[derive(Default, PartialEq)]
struct Record {
    numbers: Vec<f64>,
    plain: Vec<u8>,
}

/// A value as it was last said.
struct Heard {
    field: u16,
    tick: u32,
    lasting: bool,
    /// It was not written yet.
    new: bool,
    bytes: Box<[u8]>,
}

#[derive(Default)]
struct Object {
    /// The server said that it is in range.
    entered: bool,
    /// It is in the list of what [`State::apply`] looks at.
    listed: bool,
    entity: Option<Entity>,
    /// As of when the record is.
    tick: Option<u32>,
    record: Record,
    values: Vec<Heard>,
    /// What the entity has: its components, the owner they were written for, and the record.
    has: Kinds,
    owner: Option<u32>,
    shown: Record,
}

/// See [`WorldMirror`](super::WorldMirror).
pub(super) struct State {
    schema: WorldSchema,
    player: u32,
    cells: MirrorState,
    objects: AHashMap<NetId, Object>,
    entities: AHashMap<Entity, NetId>,
    /// Objects with something to write.
    listed: Vec<NetId>,
    /// Entities of objects that left.
    leaving: Vec<Entity>,
    newest: u32,
    /// How many objects there were after the last look for strays.
    kept: usize,
}

/// What of a component is written.
struct Changes<'a> {
    kind: &'a Kind,
    object: &'a Object,
    /// Everything, as the component or its owner is new.
    all: bool,
    fresh: bool,
    mine: bool,
}

impl Changes<'_> {
    /// The fields that differ from what the entity has.
    fn fields(&self) -> impl Iterator<Item = &super::Field> {
        self.kind.fields.iter().filter(|field| {
            let for_me = match field.who {
                Who::NearButOwner => !self.mine,
                Who::Theirs => !self.mine || self.fresh,
                Who::Near | Who::Owner | Who::Once => true,
            };
            let (now, shown) = (&self.object.record, &self.object.shown);
            for_me
                && match field.place {
                    Where::Numbers(at) => {
                        let these = at..at + field.ops.numbers;
                        self.all || now.numbers.get(these.clone()) != shown.numbers.get(these)
                    }
                    Where::Plain(at, size) => self.all || now.plain.get(at..at + size) != shown.plain.get(at..at + size),
                    Where::Value(number) => self.heard(number).is_some_and(|heard| self.all || heard.new),
                }
        })
    }

    fn heard(&self, number: u16) -> Option<&Heard> {
        self.object.values.iter().find(|heard| heard.field == number)
    }

    fn write(&self, to: &mut dyn std::any::Any) -> Result<(), ErrorCode> {
        let mut result = Ok(());
        for field in self.fields() {
            let written = match field.place {
                Where::Numbers(at) => {
                    (field.ops.take)(to, &self.object.record.numbers[at..at + field.ops.numbers]);
                    Ok(())
                }
                Where::Plain(at, size) => (field.ops.decode)(to, &self.object.record.plain[at..at + size]),
                Where::Value(number) => self.heard(number).map_or(Ok(()), |heard| (field.ops.decode)(to, &heard.bytes)),
            };
            result = result.and(written);
        }
        result
    }
}

impl State {
    pub fn new(schema: &WorldSchema, player: u32) -> Self {
        Self {
            player,
            cells: MirrorState::new(Plan::new(&schema.layout)),
            objects: AHashMap::new(),
            entities: AHashMap::new(),
            listed: Vec::new(),
            leaving: Vec::new(),
            newest: 0,
            kept: 0,
            schema: schema.clone(),
        }
    }

    fn list(objects: &mut AHashMap<NetId, Object>, listed: &mut Vec<NetId>, id: NetId, change: impl FnOnce(&mut Object)) {
        if objects.len() >= MOST_OBJECTS && !objects.contains_key(&id) {
            return;
        }
        let object = objects.entry(id).or_default();
        change(object);
        if !std::mem::replace(&mut object.listed, true) {
            listed.push(id);
        }
    }

    fn hear(objects: &mut AHashMap<NetId, Object>, listed: &mut Vec<NetId>, said: Said<'_>) {
        Self::list(objects, listed, said.object, |object| {
            let new = |bytes: &[u8]| Heard {
                field: said.field,
                tick: said.tick,
                lasting: said.lasting,
                new: true,
                bytes: bytes.into(),
            };
            match object.values.iter_mut().find(|heard| heard.field == said.field) {
                Some(heard) if heard.tick > said.tick => {}
                Some(heard) if *heard.bytes == *said.bytes => heard.tick = said.tick,
                Some(heard) => *heard = new(said.bytes),
                None => object.values.push(new(said.bytes)),
            }
        });
    }

    /// Forget what was read of objects that never entered: they left before that, or the server is wrong.
    fn forget_strays(&mut self) {
        if self.objects.len() < 2 * self.kept + 1_024 {
            return;
        }
        let newest = self.newest;
        let recent = |tick: u32| newest.saturating_sub(tick) < STRAY_TICKS;
        self.objects.retain(|_, object| {
            object.entered || object.tick.is_some_and(recent) || object.values.iter().any(|v| v.lasting || recent(v.tick))
        });
        self.kept = self.objects.len();
    }

    /// Bring the entity of `object` to what was read.
    fn show(&mut self, id: NetId, world: &mut World) -> Result<(), ErrorCode> {
        let Some(object) = self.objects.get_mut(&id) else { return Ok(()) };
        object.listed = false;
        let itself = object.values.iter().find(|heard| heard.field == SELF);
        let (true, Some(_), Some(itself)) = (object.entered, object.tick, itself) else { return Ok(()) };
        let (owner, kinds) = read_self(&itself.bytes).ok_or(ErrorCode::InvalidData)?;
        let entity = *object.entity.get_or_insert_with(|| {
            let entity = world.spawn();
            self.entities.insert(entity, id);
            entity
        });
        let mine = owner == Some(self.player);
        let passed_on = owner != object.owner;
        let mut result = Ok(());
        for (at, kind) in self.schema.kinds.iter().enumerate() {
            let had = object.has.has(at);
            if !kinds.has(at) {
                if had {
                    world.remove_dyn(entity, kind.component);
                }
                continue;
            }
            let changes = Changes { kind, object, all: !had || passed_on, fresh: !had, mine };
            if !had {
                // Whole before anything that follows the world hears of it.
                let mut value = (kind.new_value)();
                result = result.and(changes.write(&mut *value));
                let inserted = world.insert_dyn(entity, value);
                result = result.and(inserted.map(|_| ()).map_err(|_| ErrorCode::InvalidData));
            } else if changes.fields().next().is_some() {
                // `None`: the game took the component off, or despawned the entity.
                if let Some(mut value) = world.get_dyn_mut(entity, kind.component) {
                    result = result.and(changes.write(&mut *value));
                }
            }
        }
        object.has = kinds;
        object.owner = owner;
        object.values.iter_mut().for_each(|heard| heard.new = false);
        object.shown.numbers.clone_from(&object.record.numbers);
        object.shown.plain.clone_from(&object.record.plain);
        result
    }
}

impl WorldMirrorOps for State {
    fn read(&mut self, datagram: &[u8]) -> Result<(), ReadError> {
        let Self { cells, objects, listed, newest, .. } = self;
        let inbox = RefCell::new((objects, listed, newest));
        let mut seen = |seen: Seen<'_>| {
            let (objects, listed, newest) = &mut *inbox.borrow_mut();
            **newest = seen.tick.max(**newest);
            // A resting object is in every diff of its block; there is nothing to do for it.
            if let Some(object) = objects.get_mut(&seen.object) {
                if object.record.numbers == seen.state.numbers && object.record.plain == seen.state.bytes {
                    object.tick = object.tick.max(Some(seen.tick));
                    return;
                }
            }
            Self::list(objects, listed, seen.object, |object| {
                if object.tick <= Some(seen.tick) {
                    object.tick = Some(seen.tick);
                    object.record.numbers.clear();
                    object.record.numbers.extend_from_slice(seen.state.numbers);
                    object.record.plain.clear();
                    object.record.plain.extend_from_slice(seen.state.bytes);
                }
            });
        };
        let mut said = |said: Said<'_>| {
            let (objects, listed, _) = &mut *inbox.borrow_mut();
            Self::hear(objects, listed, said);
        };
        let result = cells.read(datagram, &mut seen, &mut said);
        self.forget_strays();
        result
    }

    fn read_values(&mut self, tick: u32, lasting: bool, bytes: &[u8]) -> Result<(), ReadError> {
        let Self { cells, objects, listed, .. } = self;
        cells.read_values(tick, lasting, bytes, &mut |said| Self::hear(objects, listed, said))
    }

    fn entered(&mut self, ids: &[NetId]) {
        for &id in ids.iter().filter(|id| !id.is_none()) {
            Self::list(&mut self.objects, &mut self.listed, id, |object| object.entered = true);
        }
    }

    fn left(&mut self, tick: u32, ids: &[NetId], dropped: &[u32]) {
        self.cells.forget(tick, dropped);
        for id in ids {
            let Some(mut object) = self.objects.remove(id) else { continue };
            if let Some(entity) = object.entity {
                self.entities.remove(&entity);
                self.leaving.push(entity);
            }
            // What does not depend on being near is not said again when it comes back, and it may be back already:
            // a datagram can overtake this message.
            let back = object.tick.filter(|of| *of > tick);
            object.values.retain(|heard| heard.lasting || heard.tick > tick);
            object.values.iter_mut().for_each(|heard| heard.new = true);
            if back.is_some() || !object.values.is_empty() {
                let record = if back.is_some() { object.record } else { Record::default() };
                self.objects.insert(*id, Object { tick: back, record, values: object.values, ..Object::default() });
            }
        }
    }

    fn apply(&mut self, world: &mut World) -> Result<(), ErrorCode> {
        for entity in self.leaving.drain(..) {
            world.despawn(entity);
        }
        let mut result = Ok(());
        let mut listed = std::mem::take(&mut self.listed);
        for id in listed.drain(..) {
            result = result.and(self.show(id, world));
        }
        self.listed = listed;
        result
    }

    fn ack(&self) -> Option<Ack> {
        self.cells.ack()
    }

    fn net_id(&self, entity: Entity) -> Option<NetId> {
        self.entities.get(&entity).copied()
    }

    fn entity(&self, object: NetId) -> Option<Entity> {
        self.objects.get(&object)?.entity
    }

    fn owner(&self, object: NetId) -> Option<u32> {
        let object = self.objects.get(&object)?;
        let itself = object.values.iter().find(|heard| heard.field == SELF)?;
        read_self(&itself.bytes)?.0
    }
}
