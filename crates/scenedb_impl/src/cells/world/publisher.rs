//! The server's side: from the changes of a world to records and values.

use std::hash::BuildHasher;

use ahash::{AHashMap, RandomState};

use super::super::plan::Plan;
use super::super::publisher::PublisherState;
use super::super::{Audience, NetId, Place, PublisherOps, State as Record, Value};
use super::{write_self, Kinds, Where, Who, WorldFrame, WorldPublisherOps, WorldSchema, SELF};
use crate::change_journal::{ChangeCursor, ChangeRead};
use pulsar_scenedb::stream::FrameKey;
use crate::{Entity, World};

struct Object {
    net: NetId,
    place: Option<Place>,
    has: Kinds,
    owner: Option<u32>,
    /// The hash of each value that was said.
    said: Vec<(u16, u64)>,
}

/// See [`WorldPublisher`](super::WorldPublisher).
pub(super) struct State {
    schema: WorldSchema,
    server: u16,
    next: u64,
    cursors: Vec<ChangeCursor>,
    cells: PublisherState,
    objects: AHashMap<Entity, Object>,
    entities: AHashMap<NetId, Entity>,
    owners: AHashMap<Entity, u32>,
    /// What changed since the last publish, in the order it was first heard of.
    dirty: Dirty,
    hasher: RandomState,
    numbers: Vec<f64>,
    plain: Vec<u8>,
    bytes: Vec<u8>,
}

#[derive(Default)]
struct Dirty {
    at: AHashMap<Entity, u32>,
    all: Vec<(Entity, Kinds)>,
}

impl Dirty {
    fn of(&mut self, entity: Entity) -> &mut Kinds {
        let at = *self.at.entry(entity).or_insert_with(|| {
            self.all.push((entity, Kinds::default()));
            self.all.len() as u32 - 1
        });
        &mut self.all[at as usize].1
    }
}

impl State {
    pub fn new(schema: &WorldSchema, server: u16) -> Self {
        Self {
            server,
            next: 1,
            cursors: Vec::new(),
            cells: PublisherState::new(Plan::new(&schema.layout)),
            objects: AHashMap::new(),
            entities: AHashMap::new(),
            owners: AHashMap::new(),
            dirty: Dirty::default(),
            hasher: RandomState::new(),
            numbers: Vec::new(),
            plain: Vec::new(),
            bytes: Vec::new(),
            schema: schema.clone(),
        }
    }

    /// Everything that changed in `world`.
    fn follow(&mut self, world: &World) {
        let mut missed = self.cursors.is_empty();
        if missed {
            self.cursors = self.schema.kinds.iter().map(|kind| world.open_change_cursor_id(kind.component)).collect();
        }
        let mut changes = Vec::new();
        for (kind, cursor) in self.cursors.iter_mut().enumerate() {
            changes.clear();
            missed |= world.read_changes(cursor, &mut changes) == ChangeRead::Overflowed;
            for change in &changes {
                self.dirty.of(change.entity).set(kind, true);
            }
        }
        if missed {
            let position = self.schema.kinds[self.schema.position].component;
            let there = world.archetypes.iter().filter(|archetype| archetype.active_cids.contains(&position));
            let there = there.flat_map(|archetype| &archetype.entities);
            for &entity in self.objects.keys().chain(there) {
                *self.dirty.of(entity) = Kinds::ALL;
            }
        }
    }

    fn drop_object(&mut self, entity: Entity, frame: &mut WorldFrame) {
        if let Some(object) = self.objects.remove(&entity) {
            if let Some(place) = object.place {
                self.cells.remove(place);
            }
            self.entities.remove(&object.net);
            frame.gone.push(object.net);
        }
    }

    /// Read what changed of an object that has a position.
    fn read(&mut self, world: &World, entity: Entity, changed: &Kinds, frame: &mut WorldFrame) {
        let Self { schema, objects, entities, next, server, owners, cells, hasher, numbers, plain, bytes, .. } = self;
        let mut new = false;
        let object = objects.entry(entity).or_insert_with(|| {
            new = true;
            let net = NetId::new(*server, *next);
            *next += 1;
            entities.insert(net, entity);
            Object { net, place: None, has: Kinds::default(), owner: None, said: Vec::new() }
        });
        let changed = if new { &Kinds::ALL } else { changed };
        let owner = owners.get(&entity).copied();
        let mut say = |object: &mut Object, field: u16, to: Audience, bytes: &[u8]| {
            let hash = hasher.hash_one(bytes);
            match object.said.iter_mut().find(|(said, _)| *said == field) {
                Some((_, said)) if *said == hash => return,
                Some((_, said)) => *said = hash,
                None => object.said.push((field, hash)),
            }
            frame.values.push(Value { object: object.net, field, to, bytes: bytes.into() });
        };

        let passed_on = owner != object.owner;
        if passed_on {
            object.owner = owner;
            // Someone else is to hear the owner's values.
            let for_owner = |field: u16| {
                let value = field.checked_sub(1).and_then(|at| schema.values.get(usize::from(at)));
                value.is_some_and(|&(kind, field)| schema.kinds[usize::from(kind)].fields[usize::from(field)].who == Who::Owner)
            };
            object.said.retain(|(field, _)| !for_owner(*field));
        }
        let mut record = object.place.is_none();
        for (at, kind) in schema.kinds.iter().enumerate() {
            let is_changed = changed.has(at);
            if !is_changed && !passed_on {
                continue;
            }
            let value = world.get_dyn(entity, kind.component);
            object.has.set(at, value.is_some());
            for field in &kind.fields {
                let Where::Value(number) = field.place else {
                    record |= is_changed;
                    continue;
                };
                let Some(value) = value else {
                    object.said.retain(|(said, _)| *said != number);
                    continue;
                };
                let to = match (field.who, owner) {
                    (Who::Owner, Some(owner)) => Audience::Player(owner),
                    (Who::Owner, None) => continue,
                    (Who::Once, _) if object.said.iter().any(|(said, _)| *said == number) => continue,
                    _ => Audience::Near,
                };
                bytes.clear();
                (field.ops.encode)(value, bytes);
                say(object, number, to, bytes);
            }
        }
        bytes.clear();
        write_self(owner, &object.has, bytes);
        say(object, SELF, Audience::Near, bytes);

        if record {
            numbers.clear();
            numbers.extend_from_slice(&schema.layout.rest);
            plain.clear();
            plain.resize(schema.layout.bytes, 0);
            for kind in schema.kinds.iter().enumerate().filter(|(at, _)| object.has.has(*at)).map(|(_, kind)| kind) {
                if kind.fields.iter().all(|field| matches!(field.place, Where::Value(_))) {
                    continue;
                }
                let Some(value) = world.get_dyn(entity, kind.component) else { continue };
                for field in &kind.fields {
                    match field.place {
                        Where::Numbers(at) => (field.ops.put)(value, &mut numbers[at..at + field.ops.numbers]),
                        Where::Plain(at, size) => {
                            bytes.clear();
                            (field.ops.encode)(value, bytes);
                            if bytes.len() == size {
                                plain[at..at + size].copy_from_slice(bytes);
                            }
                        }
                        Where::Value(_) => {}
                    }
                }
            }
            cells.set(FrameKey::default(), object.net, &mut object.place, Record { numbers, bytes: plain });
        }
    }
}

impl WorldPublisherOps for State {
    fn publish(&mut self, world: &World) -> WorldFrame {
        let mut frame = WorldFrame::default();
        self.follow(world);
        let mut dirty = std::mem::take(&mut self.dirty);
        let position = self.schema.kinds[self.schema.position].component;
        for (entity, changed) in &dirty.all {
            if world.has_component(*entity, position) {
                self.read(world, *entity, changed, &mut frame);
                continue;
            }
            self.drop_object(*entity, &mut frame);
            if !world.is_alive(*entity) {
                self.owners.remove(entity);
            }
        }
        dirty.at.clear();
        dirty.all.clear();
        self.dirty = dirty;
        frame.frame = self.cells.publish();
        frame
    }

    fn set_owner(&mut self, entity: Entity, owner: Option<u32>) {
        match owner {
            Some(owner) => self.owners.insert(entity, owner),
            None => self.owners.remove(&entity),
        };
        self.dirty.of(entity);
    }

    fn net_id(&self, entity: Entity) -> Option<NetId> {
        self.objects.get(&entity).map(|object| object.net)
    }

    fn entity(&self, object: NetId) -> Option<Entity> {
        self.entities.get(&object).copied()
    }

    fn len(&self) -> usize {
        self.objects.len()
    }

    fn without_room(&self) -> usize {
        self.objects.values().filter(|object| object.place.is_none()).count()
    }
}
