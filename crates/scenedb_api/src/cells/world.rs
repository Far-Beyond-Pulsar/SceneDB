//! A [`World`]'s `#[replicate]` components, replicated by [cells](super).
//!
//! [`WorldSchema`] works out from a [`ReplicationRegistry`] what an object's record holds: its
//! [`Position`](ReplicationEncoding::Position), then its [`Quantized`](ReplicationEncoding::Quantized) numbers,
//! then the fields that have a fixed size, of every component that everybody near may know. Any other field, such
//! as a text, a list, or one for the object's owner alone, is sent as a [`Value`]: whole, when it changes.
//!
//! On the server a [`WorldPublisher`] follows the changes of the world and makes what [`Fanout::begin`] takes. The
//! values are read from the world as they are at that moment, never recorded on the way. On a client a
//! [`WorldMirror`] reads the datagrams and writes them into the client's own world. The two worlds have nothing
//! in common but the [`NetId`]s: each has its own entities.
//!
//! ```text
//! server                                       client
//! publisher.publish(&world)                    mirror.read(datagram)
//! fanout.begin(tick, [frame], values, gone)    mirror.entered(ids); mirror.left(tick, ids, dropped)
//! viewer.select, fanout.encode, viewer.pack    mirror.apply(&mut world)
//! ```
//!
//! A server tells a player with reliable messages which objects entered and left, as [`Viewer`] says it.
//!
//! | [Condition](ReplicationCondition) | Who has the field |
//! |---|---|
//! | `Always`, `ServerAuthority`, `Multicast` | every player near the object |
//! | `ClientAuthority` | the same; the owner gets its first value and then keeps its own |
//! | `SkipOwner`, `SimulatedOnly` | every player near but the owner |
//! | `OwnerOnly`, `AutonomousOnly`, `ServerToClient` | the owner, wherever they are |
//! | `InitialOnly` | every player near, as it was when the component was added |
//! | `ClientToServer` | nobody: it is what the player sends |

use std::fmt;

use super::{Ack, Frame, Layout, NetId, ReadError, Value};
#[allow(unused_imports)]
use super::{Fanout, Viewer};
use crate::component::ComponentId;
use crate::replication::{ErrorCode, ReplicationRegistry, ValueOps};
#[allow(unused_imports)]
use crate::replication::{ReplicationCondition, ReplicationEncoding};
use crate::{Entity, World};

/// Most component types of a schema.
pub const MAX_COMPONENTS: usize = 256;
/// Largest field of a fixed size that goes into the record.
pub const MAX_PLAIN: usize = 64;

/// Why a registry makes no [`WorldSchema`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SchemaError {
    /// No field is a [`Position`](ReplicationEncoding::Position) of three numbers.
    NoPosition,
    /// Two are. The names of their components.
    TwoPositions(&'static str, &'static str),
    /// A step or a wrap that cannot be, or a field that was not declared as numbers.
    BadNumber(&'static str),
    /// More than [`MAX_COMPONENTS`], or more than 65,535 fields.
    TooMany,
}

impl fmt::Display for SchemaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoPosition => write!(f, "no replicated field is a `Position` of three numbers"),
            Self::TwoPositions(one, other) => write!(f, "both {one} and {other} have a `Position` field"),
            Self::BadNumber(of) => write!(f, "a `Quantized` or `Position` field of {of} has a step or a wrap that cannot be"),
            Self::TooMany => write!(f, "at most {MAX_COMPONENTS} component types and 65,535 fields can be replicated"),
        }
    }
}

impl std::error::Error for SchemaError {}

/// Who has a field.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Who {
    Near,
    NearButOwner,
    Owner,
    /// Near, but the owner keeps their own once they have it.
    Theirs,
    /// Near, and never again.
    Once,
}

/// Where a field is.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Where {
    /// Numbers of the record, from this one.
    Numbers(usize),
    /// Plain bytes of the record, from this one, so many.
    Plain(usize, usize),
    /// A value that goes by this number.
    Value(u16),
}

#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct Field {
    pub place: Where,
    pub who: Who,
    pub ops: ValueOps,
}

/// A component type.
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct Kind {
    pub component: ComponentId,
    pub name: &'static str,
    pub fields: Vec<Field>,
    pub new_value: fn() -> Box<dyn std::any::Any + Send + Sync>,
}

/// What of a world is replicated, and how. Both ends make it from the same components.
#[derive(Clone, Debug)]
pub struct WorldSchema {
    /// In the order of their names, which both ends agree on. A [`ComponentId`] is only this process's.
    #[doc(hidden)]
    pub kinds: Vec<Kind>,
    /// Which of them has the position.
    #[doc(hidden)]
    pub position: usize,
    /// For each value that goes by a number, its kind and its field there. The first number is the object's own.
    #[doc(hidden)]
    pub values: Vec<(u16, u16)>,
    #[doc(hidden)]
    pub layout: Layout,
}

/// What changed in a world: the arguments of [`Fanout::begin`].
#[derive(Debug, Default)]
pub struct WorldFrame {
    pub frame: Frame,
    pub values: Vec<Value>,
    /// Objects that are no more.
    pub gone: Vec<NetId>,
}

/// A server's side: follows a world.
pub struct WorldPublisher(#[doc(hidden)] pub Box<dyn WorldPublisherOps>);
/// A client's side: writes what it is sent into a world.
pub struct WorldMirror(#[doc(hidden)] pub Box<dyn WorldMirrorOps>);

#[doc(hidden)]
#[expect(clippy::len_without_is_empty, reason = "a hidden boundary trait; is_empty would be a table entry with no caller")]
pub trait WorldPublisherOps: Send {
    fn publish(&mut self, world: &World) -> WorldFrame;
    fn set_owner(&mut self, entity: Entity, owner: Option<u32>);
    fn net_id(&self, entity: Entity) -> Option<NetId>;
    fn entity(&self, object: NetId) -> Option<Entity>;
    fn len(&self) -> usize;
    fn without_room(&self) -> usize;
}

#[doc(hidden)]
pub trait WorldMirrorOps: Send {
    fn read(&mut self, datagram: &[u8]) -> Result<(), ReadError>;
    fn read_values(&mut self, tick: u32, lasting: bool, bytes: &[u8]) -> Result<(), ReadError>;
    fn entered(&mut self, objects: &[NetId]);
    fn left(&mut self, tick: u32, objects: &[NetId], dropped: &[u32]);
    fn apply(&mut self, world: &mut World) -> Result<(), ErrorCode>;
    fn ack(&self) -> Option<Ack>;
    fn net_id(&self, entity: Entity) -> Option<NetId>;
    fn entity(&self, object: NetId) -> Option<Entity>;
    fn owner(&self, object: NetId) -> Option<u32>;
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct CellsWorldFreeFns via (crate::boundary::api().cells_world_free);
    free {
        #[doc(hidden)]
        pub fn new_schema(registry: &ReplicationRegistry, cell_size: f64) -> Result<WorldSchema, SchemaError>;
        #[doc(hidden)]
        pub fn schema_fingerprint(schema: &WorldSchema) -> u64;
        #[doc(hidden)]
        pub fn new_world_publisher(schema: &WorldSchema, server: u16) -> Box<dyn WorldPublisherOps>;
        #[doc(hidden)]
        pub fn new_world_mirror(schema: &WorldSchema, player: u32) -> Box<dyn WorldMirrorOps>;
    }
}

impl WorldSchema {
    /// The components of `registry`, in cells of this size.
    ///
    /// # Panics
    ///
    /// When `cell_size` is not positive.
    pub fn new(registry: &ReplicationRegistry, cell_size: f64) -> Result<Self, SchemaError> {
        new_schema(registry, cell_size)
    }
    /// The same on both ends if and only if they read each other right: the components by name, their fields, the
    /// steps and the cell size. A connection starts with comparing it.
    pub fn fingerprint(&self) -> u64 {
        schema_fingerprint(self)
    }
    /// For [`Fanout::new`].
    pub fn layout(&self) -> &Layout {
        &self.layout
    }
}

impl WorldPublisher {
    /// Every entity that has the component with the position is an object of `server`. A game with one server
    /// calls it 0.
    pub fn new(schema: &WorldSchema, server: u16) -> Self {
        Self(new_world_publisher(schema, server))
    }
    /// What changed in `world` since the last call. The first one, or one with another world, reads all of it.
    pub fn publish(&mut self, world: &World) -> WorldFrame {
        self.0.publish(world)
    }
    /// The player `entity` belongs to from now on. Said before the entity has a position, too.
    pub fn set_owner(&mut self, entity: Entity, owner: Option<u32>) {
        self.0.set_owner(entity, owner)
    }
    /// The id of an entity that was published.
    pub fn net_id(&self, entity: Entity) -> Option<NetId> {
        self.0.net_id(entity)
    }
    /// The entity an id is about, such as one a player's input names.
    pub fn entity(&self, object: NetId) -> Option<Entity> {
        self.0.entity(object)
    }
    /// Objects published.
    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// Objects nobody can see as all segments are in use. They get a place as soon as one is free and they change.
    pub fn without_room(&self) -> usize {
        self.0.without_room()
    }
}

impl WorldMirror {
    /// `player` is the number the server's [`Viewer`] for this client has.
    pub fn new(schema: &WorldSchema, player: u32) -> Self {
        Self(new_world_mirror(schema, player))
    }
    /// Read a datagram. An error is no reason to disconnect: what was read before it counts, and the rest comes
    /// again.
    pub fn read(&mut self, datagram: &[u8]) -> Result<(), ReadError> {
        self.0.read(datagram)
    }
    /// Read a [`Parcel::Values`](super::Parcel::Values).
    pub fn read_values(&mut self, tick: u32, lasting: bool, bytes: &[u8]) -> Result<(), ReadError> {
        self.0.read_values(tick, lasting, bytes)
    }
    /// The server says that these came into range.
    pub fn entered(&mut self, objects: &[NetId]) {
        self.0.entered(objects)
    }
    /// The server says, as of `tick`, that these are gone or out of range, and that it dropped these segments.
    pub fn left(&mut self, tick: u32, objects: &[NetId], dropped: &[u32]) {
        self.0.left(tick, objects, dropped)
    }
    /// Write everything that was read since the last call into `world`: spawn the objects that entered, despawn
    /// those that left, and change the components and fields that changed, no others. A field that does not decode
    /// is left as it was; the first such error is returned after everything else is written.
    pub fn apply(&mut self, world: &mut World) -> Result<(), ErrorCode> {
        self.0.apply(world)
    }
    /// What to tell the server, once a datagram was read.
    pub fn ack(&self) -> Option<Ack> {
        self.0.ack()
    }
    /// The object that an entity of the client's world is.
    pub fn net_id(&self, entity: Entity) -> Option<NetId> {
        self.0.net_id(entity)
    }
    /// The entity an object has in the client's world.
    pub fn entity(&self, object: NetId) -> Option<Entity> {
        self.0.entity(object)
    }
    /// The player an object belongs to.
    pub fn owner(&self, object: NetId) -> Option<u32> {
        self.0.owner(object)
    }
}
