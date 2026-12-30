//! Replication of a world to many players, by grid cell and byte diff.
//!
//! No copy of the world is kept per player, and nothing is diffed per player. Space is cut into cells; a cell
//! owns *segments*, each a block of bytes: one fixed-size *record* per object. What a player is sent of a
//! segment is the bytes that differ from the block that player last confirmed, with their offsets.
//!
//! ```text
//! simulation thread   Publisher: set, remove; publish(tick) -> Frame     the blocks that changed
//!                          |  a Frame is moved to the other thread: nothing is shared, nothing locks
//! network thread      Fanout: begin(tick, frames, values, gone)          the grid, and 32 versions of each block
//!                     Viewer::select                                     what each player is due
//!                     Fanout::encode                                     each (block, confirmed version) once
//!                     Viewer::pack                                       shared diffs -> datagrams
//! client              Mirror: read(datagram), ack
//! ```
//!
//! * A diff depends on two versions of a block only, so every player who needs the same step gets the same
//!   bytes, made once.
//! * Nothing is sent again as such: a lost diff is replaced by the next one, made against the last confirmed
//!   version. A player who falls more than [`HISTORY`] versions behind gets the block whole.
//! * An object that appears, leaves or changes cell is a change of its block. Only who sees the cell is told.
//! * Near cells go at the full rate and far ones at a fraction of it. Under the byte budget the longest overdue
//!   go first, so none starves.
//! * What does not fit a fixed-size record (a name, a list) or is not for everybody near goes as a [`Value`]:
//!   whole when it changes, by the same confirmations.
//! * Positions are whole steps from the corner of the cell: as exact far from the origin as near it.
//!
//! # Frames
//!
//! An object's position can be relative to something: the deck of a ship, a folder that was moved. Say so with
//! [`Publisher::set_in`], under the [`FrameKey`] of that thing, and tell the fanout where the frame is with
//! [`Fanout::set_anchor`]. Cells are cut in the frame's own coordinates, so a moving frame changes no block, and
//! how far a player is from an object is measured in the world. A client gets the position as it was set and the key of
//! the frame ([`Seen::frame`]), and knows from elsewhere where that is. A key travels with each segment that is new to
//! a player, in as few bytes as it needs: below 128 it is one.
//!
//! # Several servers
//!
//! An object goes by its [`NetId`]: the number of the server that made it and its number there. No [`Entity`]
//! is sent, so a client numbers its own entities, and two servers never mean the same object by accident.
//!
//! # Malformed datagrams
//!
//! [`Mirror::read`] checks a whole diff before it applies any of it: every offset and length once, against the
//! size of a record. What is applied is a block of plain bytes in the mirror, never a component. Records
//! become numbers and typed fields after that. The two ends compare [`Layout::fingerprint`] when they connect.
//! A server reads only [`Ack`]s of its players, which hold no offsets.
//!
//! Datagrams may be lost, but must arrive in order (the transport drops a late one).
//!
//! # Threads
//!
//! SceneDB starts none for this. [`Viewer`]s may [`select`](Viewer::select) and [`pack`](Viewer::pack) in
//! parallel, and [`Fanout::encode_parts`] cuts the encoding into independent parts.
//!
//! [`Entity`]: crate::Entity

use std::any::Any;
use std::fmt;
use std::sync::Arc;

use crate::stream::FrameKey;

pub mod world;

/// Versions of a block that a diff can be made against: about a second at 30 Hz.
pub const HISTORY: u32 = 32;
/// Most segments in a world.
pub const MAX_SEGMENTS: usize = 1 << 17;
/// Largest record, in bytes.
pub const MAX_RECORD: usize = 256;
/// Most objects in one segment. A layout with large records has fewer.
pub const MAX_SLOTS: usize = 32;

/// An object as every machine knows it: the server that made it, and its number there.
///
/// The object number 0 of server 0 is no object ([`NetId::NONE`]).
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NetId(u64);

impl NetId {
    /// Not an object.
    pub const NONE: NetId = NetId(0);
    /// Bits of the object number.
    pub const OBJECT_BITS: u32 = 48;

    /// Object `object` of server `server`. Only the low [`NetId::OBJECT_BITS`] bits of `object` count.
    pub const fn new(server: u16, object: u64) -> Self {
        NetId((server as u64) << Self::OBJECT_BITS | object & ((1 << Self::OBJECT_BITS) - 1))
    }
    pub const fn server(self) -> u16 {
        (self.0 >> Self::OBJECT_BITS) as u16
    }
    pub const fn object(self) -> u64 {
        self.0 & ((1 << Self::OBJECT_BITS) - 1)
    }
    pub const fn is_none(self) -> bool {
        self.0 == 0
    }
}

impl fmt::Debug for NetId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.server(), self.object())
    }
}

/// A number of a record, sent as whole steps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Number {
    /// `round(value / step)` is what is kept.
    pub step: f64,
    /// An angle wraps at this (in the units of the value).
    pub wrap: Option<f64>,
}

impl Number {
    pub const fn steps(step: f64) -> Self {
        Number { step, wrap: None }
    }
    pub const fn degrees(step: f64) -> Self {
        Number { step, wrap: Some(360.0) }
    }
}

/// A cube of the grid, by its place along x, y and z.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Cell(pub [i32; 3]);

/// What a record is made of, and the size of a cell. Both ends must use the same one.
///
/// A record is some [`Number`]s, the first three of them the position, and then plain bytes.
#[derive(Clone, Debug, PartialEq)]
pub struct Layout {
    #[doc(hidden)] pub numbers: Vec<Number>,
    #[doc(hidden)] pub bytes: usize,
    #[doc(hidden)] pub cell_size: f64,
    #[doc(hidden)] pub rest: Vec<f64>,
}

/// Where an object is kept. Its owner holds this and passes it back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Place {
    #[doc(hidden)] pub segment: u32,
    #[doc(hidden)] pub slot: u8,
    #[doc(hidden)] pub cell: Cell,
    #[doc(hidden)] pub frame: FrameKey,
}

/// Where a frame is in the world: a place `p` in it is `origin + p.x * axes[0] + p.y * axes[1] + p.z * axes[2]`.
/// The axes turn, scale and may shear; they must not be flat.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Anchor {
    pub origin: [f64; 3],
    pub axes: [[f64; 3]; 3],
}

/// The state of an object.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct State<'a> {
    /// As many as the layout has; the position first.
    pub numbers: &'a [f64],
    /// As many as the layout has.
    pub bytes: &'a [u8],
}

/// A block as it was published.
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct Part {
    pub segment: u32,
    pub cell: Cell,
    pub frame: FrameKey,
    /// The segment was not in use before: no earlier version is about this cell.
    pub opened: bool,
    /// Its objects are `ids[from..from + slots]`, and so are its records.
    pub from: u32,
    pub slots: u32,
}

/// Every block that changed since the last one, as of a tick. Made by [`Publisher::publish`], taken by
/// [`Fanout::begin`].
#[derive(Debug, Default)]
pub struct Frame {
    #[doc(hidden)] pub parts: Vec<Part>,
    #[doc(hidden)] pub closed: Vec<u32>,
    #[doc(hidden)] pub ids: Vec<NetId>,
    #[doc(hidden)] pub bytes: Vec<u8>,
    /// Counts the frames that were not taken yet.
    #[doc(hidden)] pub token: Arc<()>,
}

/// How far players are told about objects.
#[derive(Clone, Copy, Debug)]
pub struct Range {
    /// A cell this close to the player is entered.
    pub enter: f64,
    /// A cell further than this is left.
    pub exit: f64,
    /// Most objects of one player; the nearest cells win.
    pub max_objects: usize,
}

/// Who gets a [`Value`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Audience {
    /// Players in range of the object.
    Near,
    /// Every player, wherever they are.
    Everyone,
    /// This player alone.
    Player(u32),
}

/// A value of an object that changed.
#[derive(Clone, Debug)]
pub struct Value {
    pub object: NetId,
    /// Which of the object's values it is.
    pub field: u16,
    pub to: Audience,
    pub bytes: Arc<[u8]>,
}

/// What one player may be sent.
#[derive(Clone, Copy, Debug)]
pub struct Budget {
    pub bytes_per_s: u64,
    /// How much of it may be saved up.
    pub burst: u64,
    /// Largest datagram, 1,150 or more: a block of any layout fits.
    pub datagram: usize,
    /// Bytes the transport adds to each.
    pub overhead: usize,
}

/// What a player is sent.
#[derive(Clone, Copy, Debug)]
pub enum Parcel<'a> {
    /// A datagram: it may be lost.
    Datagram(&'a [u8]),
    /// Values too long for one: these have to arrive. They are read with [`Mirror::read_values`].
    Values {
        tick: u32,
        lasting: bool,
        bytes: &'a [u8],
    },
}

/// Which datagrams arrived: the newest, and one bit for it and each of the 63 before it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ack {
    pub newest: u32,
    pub received: u64,
}

/// An object as a datagram says it is.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Seen<'a> {
    pub object: NetId,
    /// When it was so.
    pub tick: u32,
    /// What its position is relative to.
    pub frame: FrameKey,
    pub state: State<'a>,
}

/// A value an object says of itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Said<'a> {
    pub object: NetId,
    pub field: u16,
    /// The newest one counts.
    pub tick: u32,
    /// Whether it stays known while the object is out of range: every player gets it, or this one alone.
    pub lasting: bool,
    pub bytes: &'a [u8],
}

/// Why a datagram was refused. What was read before the fault still counts, and the datagram is not
/// acknowledged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadError {
    /// It ends in the middle of something.
    Short,
    /// An offset, a length or a number that cannot be.
    Invalid,
    /// It builds on a block that this side does not have.
    Unknown,
}

impl fmt::Display for ReadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            ReadError::Short => "the datagram ends early",
            ReadError::Invalid => "the datagram holds an impossible offset, length or number",
            ReadError::Unknown => "the datagram builds on a block that is not here",
        })
    }
}

impl std::error::Error for ReadError {}

/// Puts objects into segments and publishes the blocks that changed. Belongs to the simulation.
pub struct Publisher(#[doc(hidden)] pub Box<dyn PublisherOps>);
/// What every [`Viewer`] of one world shares: the grid, the versions of each block and their diffs.
pub struct Fanout(#[doc(hidden)] pub Box<dyn FanoutOps>);
/// One player's side of the server: what it sees, what it confirmed, and what it is due.
pub struct Viewer(#[doc(hidden)] pub Box<dyn ViewerOps>);
/// What a client knows of the server's world.
pub struct Mirror(#[doc(hidden)] pub Box<dyn MirrorOps>);
/// Some of the diffs that were asked for. The parts of one [`Fanout::encode_parts`] may run at the same time.
pub struct EncodePart<'a>(#[doc(hidden)] pub Box<dyn FnOnce() + Send + 'a>);

impl EncodePart<'_> {
    pub fn run(self) {
        (self.0)()
    }
}

// The four types above hold their state behind a trait object, so everything they are made of stays private to
// the implementation: these traits are the boundary's tables, one per type.

#[doc(hidden)]
pub trait PublisherOps: Send {
    fn set(&mut self, frame: FrameKey, object: NetId, place: &mut Option<Place>, state: State<'_>) -> bool;
    fn remove(&mut self, place: Place);
    fn publish(&mut self) -> Frame;
    fn segments(&self) -> usize;
}

#[doc(hidden)]
pub trait FanoutOps: Any + Send + Sync {
    fn begin(&mut self, tick: u32, frames: &mut dyn Iterator<Item = Frame>, values: &mut dyn Iterator<Item = Value>, gone: &mut dyn Iterator<Item = NetId>);
    fn encode_parts(&mut self, parts: usize) -> Vec<EncodePart<'_>>;
    fn segments(&self) -> usize;
    fn set_anchor(&mut self, frame: FrameKey, anchor: Option<Anchor>);
    fn clear_values(&mut self);
    fn forget_player(&mut self, player: u32);
}

#[doc(hidden)]
pub trait ViewerOps: Send {
    fn look_from(&mut self, position: [f64; 3]);
    fn reset(&mut self);
    fn acknowledge(&mut self, ack: Ack, tick: u32);
    fn select(&mut self, world: &dyn FanoutOps);
    fn pack(&mut self, world: &dyn FanoutOps, budget: &Budget, limit: usize, now_us: u64, send: &mut dyn FnMut(Parcel<'_>)) -> bool;
    fn objects(&self) -> usize;
    fn knows(&self, object: NetId) -> bool;
    fn entered(&self) -> &[NetId];
    fn left(&self) -> &[NetId];
    fn dropped(&self) -> &[u32];
}

#[doc(hidden)]
pub trait MirrorOps: Send {
    fn read(&mut self, datagram: &[u8], seen: &mut dyn FnMut(Seen<'_>), said: &mut dyn FnMut(Said<'_>)) -> Result<(), ReadError>;
    fn read_values(&self, tick: u32, lasting: bool, bytes: &[u8], said: &mut dyn FnMut(Said<'_>)) -> Result<(), ReadError>;
    fn ack(&self) -> Option<Ack>;
    fn find(&mut self, object: NetId) -> Option<Seen<'_>>;
    fn forget(&mut self, tick: u32, segments: &[u32]);
    fn forget_before(&mut self, tick: u32);
    fn segments(&self) -> usize;
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct CellsFreeFns via (crate::boundary::api().cells_free);
    free {
        #[doc(hidden)]
        pub fn new_layout(cell_size: f64, numbers: &[Number], bytes: usize, rest: &[f64]) -> Layout;
        #[doc(hidden)]
        pub fn layout_fingerprint(layout: &Layout) -> u64;
        #[doc(hidden)]
        pub fn layout_slots(layout: &Layout) -> usize;
        #[doc(hidden)]
        pub fn new_publisher(layout: &Layout) -> Box<dyn PublisherOps>;
        #[doc(hidden)]
        pub fn new_fanout(layout: &Layout, range: Range) -> Box<dyn FanoutOps>;
        #[doc(hidden)]
        pub fn new_viewer(position: [f64; 3], id: u32) -> Box<dyn ViewerOps>;
        #[doc(hidden)]
        pub fn new_mirror(layout: &Layout) -> Box<dyn MirrorOps>;
    }
}

impl Layout {
    /// `numbers` start with the position, whose three numbers have one step and do not wrap. `rest` is an
    /// object's usual state (a scale of one, say): a new object that has it costs least. Numbers it does not
    /// name rest at zero, and so do the `bytes`.
    ///
    /// # Panics
    ///
    /// Without a position, with a step or a cell size that is not positive, or when a record would be larger
    /// than [`MAX_RECORD`].
    pub fn new(cell_size: f64, numbers: &[Number], bytes: usize, rest: &[f64]) -> Self {
        new_layout(cell_size, numbers, bytes, rest)
    }
    /// The same on both ends if and only if they read each other's datagrams right.
    pub fn fingerprint(&self) -> u64 {
        layout_fingerprint(self)
    }
    /// Objects in one segment.
    pub fn slots(&self) -> usize {
        layout_slots(self)
    }
    pub fn cell_size(&self) -> f64 {
        self.cell_size
    }
}

impl Frame {
    /// Whether no block changed.
    pub fn is_empty(&self) -> bool {
        self.parts.is_empty() && self.closed.is_empty()
    }
}

impl Publisher {
    pub fn new(layout: &Layout) -> Self {
        Self(new_publisher(layout))
    }
    /// Set the state of `object`, which is new when `place` is `None`. `false`: the world is full, and the
    /// object has no place.
    pub fn set(&mut self, object: NetId, place: &mut Option<Place>, state: State<'_>) -> bool {
        self.set_in(FrameKey::default(), object, place, state)
    }
    /// [`Publisher::set`], with the position relative to `frame`. The frame `FrameKey::default()` is the world.
    pub fn set_in(&mut self, frame: FrameKey, object: NetId, place: &mut Option<Place>, state: State<'_>) -> bool {
        self.0.set(frame, object, place, state)
    }
    /// Take an object out.
    pub fn remove(&mut self, place: Place) {
        self.0.remove(place)
    }
    /// The blocks that changed since the last call. While the last few frames were not taken yet, the frame is
    /// empty and the changes wait for the next one: what a slow reader costs is bounded, and it gets the
    /// newest state.
    pub fn publish(&mut self) -> Frame {
        self.0.publish()
    }
    /// Segments in use.
    pub fn segments(&self) -> usize {
        self.0.segments()
    }
}

impl Fanout {
    pub fn new(layout: &Layout, range: Range) -> Self {
        Self(new_fanout(layout, range))
    }
    /// Turn to `tick`, which rises: `frames` is everything published since the last call, in order, `values`
    /// what objects said of themselves since, and `gone` the objects that are no more.
    pub fn begin(
        &mut self,
        tick: u32,
        frames: impl IntoIterator<Item = Frame>,
        values: impl IntoIterator<Item = Value>,
        gone: impl IntoIterator<Item = NetId>,
    ) {
        self.0.begin(tick, &mut frames.into_iter(), &mut values.into_iter(), &mut gone.into_iter())
    }
    /// Make every diff that the viewers asked for.
    pub fn encode(&mut self) {
        self.encode_parts(1).into_iter().for_each(EncodePart::run)
    }
    /// The same as at most `parts` independent parts. All of them must have run before [`Viewer::pack`].
    pub fn encode_parts(&mut self, parts: usize) -> Vec<EncodePart<'_>> {
        self.0.encode_parts(parts)
    }
    /// Segments in use.
    pub fn segments(&self) -> usize {
        self.0.segments()
    }
    /// `frame` is at `anchor` in the world from now on. `None`, an anchor that is not finite or one with flat
    /// axes: it is where the world is. The world's own frame, `FrameKey::default()`, cannot be moved.
    pub fn set_anchor(&mut self, frame: FrameKey, anchor: Option<Anchor>) {
        self.0.set_anchor(frame, anchor)
    }
    /// Everything objects said of themselves is over (the level changed).
    pub fn clear_values(&mut self) {
        self.0.clear_values()
    }
    /// This player is gone.
    pub fn forget_player(&mut self, player: u32) {
        self.0.forget_player(player)
    }
}

impl Viewer {
    /// `id` differs from player to player: it says whose values the player gets ([`Audience::Player`]), and
    /// spreads their work over the ticks.
    pub fn new(position: [f64; 3], id: u32) -> Self {
        Self(new_viewer(position, id))
    }
    /// Where the player looks from. Not a finite place: ignored.
    pub fn look_from(&mut self, position: [f64; 3]) {
        self.0.look_from(position)
    }
    /// Start over, as a player who knows nothing (the level changed).
    pub fn reset(&mut self) {
        self.0.reset()
    }
    /// The client has these datagrams.
    pub fn acknowledge(&mut self, ack: Ack, tick: u32) {
        self.0.acknowledge(ack, tick)
    }
    /// Decide what this player is due at the fanout's tick, and ask for the diffs. Many players may do so at
    /// once.
    pub fn select(&mut self, world: &Fanout) {
        self.0.select(&*world.0)
    }
    /// Hand `send` what was asked for in datagrams, within the budget and the `limit` bytes that the way to the
    /// player takes now. Whether the limit alone held something back. Call after [`Fanout::encode`].
    ///
    /// A limit must grow while it is not used, up to a datagram and its overhead at least: a block is never cut.
    pub fn pack(&mut self, world: &Fanout, budget: &Budget, limit: usize, now_us: u64, mut send: impl FnMut(Parcel<'_>)) -> bool {
        self.0.pack(&*world.0, budget, limit, now_us, &mut send)
    }
    /// Objects the player was told about.
    pub fn objects(&self) -> usize {
        self.0.objects()
    }
    /// Whether the player was told about `object`, which is in the grid.
    pub fn knows(&self, object: NetId) -> bool {
        self.0.knows(object)
    }
    /// Objects that came into range since [`Viewer::select`].
    pub fn entered(&self) -> &[NetId] {
        self.0.entered()
    }
    /// Objects that went out of range or are gone.
    pub fn left(&self) -> &[NetId] {
        self.0.left()
    }
    /// Segments the client can forget ([`Mirror::forget`]), as of this tick.
    pub fn dropped(&self) -> &[u32] {
        self.0.dropped()
    }
}

impl Mirror {
    pub fn new(layout: &Layout) -> Self {
        Self(new_mirror(layout))
    }
    /// Read a datagram: `seen` is called for every object of every block in it, and `said` for what objects say
    /// of themselves.
    pub fn read(&mut self, datagram: &[u8], mut seen: impl FnMut(Seen<'_>), mut said: impl FnMut(Said<'_>)) -> Result<(), ReadError> {
        self.0.read(datagram, &mut seen, &mut said)
    }
    /// Read values that came by themselves ([`Parcel::Values`]), as [`Mirror::read`] does.
    pub fn read_values(&self, tick: u32, lasting: bool, bytes: &[u8], mut said: impl FnMut(Said<'_>)) -> Result<(), ReadError> {
        self.0.read_values(tick, lasting, bytes, &mut said)
    }
    /// What to acknowledge; `None` before the first datagram.
    pub fn ack(&self) -> Option<Ack> {
        self.0.ack()
    }
    /// The newest state of `object`, if a block here holds it.
    pub fn find(&mut self, object: NetId) -> Option<Seen<'_>> {
        self.0.find(object)
    }
    /// The server no longer tells this client about these segments, as of `tick`. One heard of since was
    /// entered again.
    pub fn forget(&mut self, tick: u32, segments: &[u32]) {
        self.0.forget(tick, segments)
    }
    /// Forget everything heard before `tick` (the level changed).
    pub fn forget_before(&mut self, tick: u32) {
        self.0.forget_before(tick)
    }
    /// Segments held.
    pub fn segments(&self) -> usize {
        self.0.segments()
    }
}
