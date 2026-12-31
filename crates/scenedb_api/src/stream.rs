//! Which chunks of space are out, ready or active around any number of sources, in nested coordinate frames.
//!
//! [`StreamGrid`] decides and holds no content. The host adds [`Chunk`]s, says where the sources are, pulls
//! [`Order`]s with [`StreamGrid::next`], carries them out and answers each with [`StreamGrid::report`].
//!
//! ```text
//!         Prepare           Activate
//!  Out  ----------> Ready ----------> Active
//!       <----------       <----------
//!         Release          Deactivate
//! ```
//!
//! # A step
//!
//! ```
//! use scenedb_api::stream::*;
//! use std::time::Duration;
//!
//! fn tick(grid: &mut StreamGrid, now: Duration, mut carry_out: impl FnMut(Order) -> Outcome) {
//!     // Frames first, then what is in them.
//!     if !grid.has_work() {
//!         return;
//!     }
//!     while let Some(order) = grid.next(now) {
//!         // A host stops here when its time for this step is spent. A `Prepare` is reported later, when
//!         // its worker is done.
//!         let outcome = carry_out(order);
//!         grid.report(order, outcome, Duration::ZERO);
//!     }
//! }
//! ```
//!
//! All calls of [`next`](StreamGrid::next) with one `now` are one step. `now` counts from any moment and must
//! rise from step to step: a chunk that leaves is announced one step before it is taken out.
//!
//! # Frames
//!
//! Chunks, boxes, sources and bodies are in the 64-bit coordinates of a frame. A frame has a [`Pose`] in its
//! parent. A source is carried up to the parents of its frame, and down only into the frames whose content it
//! could reach, so a far frame costs a search nothing. Nothing goes through the root.
//!
//! # Chunks
//!
//! A chunk of size `k` has a cell of side `cell_size * 2^k` and is wanted within `range * 2^k` of a source's
//! path. What it holds may stick out of its cell. Chunks are found by hashing their place, so a search costs
//! what is near, whatever the size of the world.
//!
//! # Records
//!
//! What play changed of a chunk is a [`ChunkRecord`], kept under the chunk's whole id, its frame too, whether or
//! not the chunk is known. One process decides about a chunk ([`StreamGrid::set_authority`]) and writes its record
//! with [`StreamGrid::put_record`]; the others have a copy ([`StreamGrid::receive_record`]) and take only a newer one.
//!
//! **Versions.** The high 24 bits of a version are the *epoch*, the low 40 bits count within it
//! ([`ChunkRecord::first_version`]). A process that comes back after a crash may have older records than it told
//! others about, and they would ignore what it says from there on. So whenever it opens its store it takes a new
//! epoch, one more than the highest it has kept or received, stores that before it tells anyone anything, and gives
//! every record it puts the first version of its epoch. [`StreamGrid::put_record`] counts on from there, and from a
//! version received from an owner before it.
//!
//! **Handing over a region.** A record that was taken out or dropped has no version any more, and the next one could
//! get a version that others have seen already. So the old owner never takes records out for it:
//!
//! 1. It sends a copy of every record of the region ([`StreamGrid::visit_records_in`]) while it still decides.
//! 2. It stops deciding (`set_authority(frame, region, false)`) and sends the ones that changed since. Its records
//!    stay, as copies.
//! 3. The new owner receives them, and only then decides (`set_authority(frame, region, true)`). What it puts is
//!    newer than anything the old one said.
//!
//! **Memory.** [`StreamGrid::set_record_limit`] bounds what records take. No record is ever dropped for it: one that
//! does not fit is refused, and the host keeps what changed in the world, or asks for the record again later.
//!
//! Notes on exactness: a source or a frame that moved less than a sixteenth of a frame's smallest cell changes
//! nothing there. Every pose must be finite.

use std::fmt;
use std::sync::Arc;
use std::time::Duration;

use crate::change_journal::ChangeRead;

/// Events that are kept for readers. One who falls further behind has to look at everything again.
/// A guess: several chunks are said to come or go in a step, so it holds many steps, in less than 1 MB.
pub const EVENT_CAPACITY: usize = 1 << 14;
/// The largest number of a channel a source can ask for, plus one.
pub const MAX_CHANNELS: u8 = 64;

/// A coordinate frame, the same on every machine and in saves.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct FrameKey(pub u64);

/// Something chunks are wanted around.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SourceKey(pub u64);

/// One kind of content (scenery, gameplay, foliage) with sizes, ranges and a budget of its own.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Channel(pub u8);

/// A layer. Tag 0 is the level itself.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Tag(pub u32);

/// A box, both ends included.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Box3 {
    pub min: [f64; 3],
    pub max: [f64; 3],
}

/// A chunk by its place.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ChunkId {
    pub frame: FrameKey,
    pub channel: Channel,
    pub tag: Tag,
    /// Its cell's side is `cell_size * 2^size`. [`ChunkId::FIXED`]: it is wanted everywhere.
    pub size: i8,
    /// Its cell along x, y and z: cell `p` goes from `p * side` to `(p + 1) * side`. Of a fixed chunk these are
    /// plain numbers.
    pub place: [i64; 3],
}

impl ChunkId {
    /// The size of a chunk that is wanted whether or not there is a source, for what has no reach.
    pub const FIXED: i8 = i8::MIN;
}

/// What is known of a chunk while it is out.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Chunk {
    pub id: ChunkId,
    /// Around everything in it, in its frame. A box that is not finite counts as the chunk's cell.
    pub bounds: Box3,
    /// Around what bodies stand on or run into.
    pub solid: Option<Box3>,
    /// A hash of its content as authored. The grid keeps it for the host.
    pub baseline: u64,
}

/// Where a frame is in its parent and how it moves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pose {
    pub position: [f64; 3],
    /// A quaternion: x, y, z, w. It need not be of length one.
    pub rotation: [f64; 4],
    /// A second, along the parent's axes.
    pub velocity: [f64; 3],
    /// Radians a second about the parent's axes.
    pub spin: [f64; 3],
}

impl Default for Pose {
    /// At the parent's origin, at rest.
    fn default() -> Self {
        Pose {
            position: [0.0; 3],
            rotation: [0.0, 0.0, 0.0, 1.0],
            velocity: [0.0; 3],
            spin: [0.0; 3],
        }
    }
}

/// How the chunks of a channel come and go.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChannelConfig {
    /// Side of a chunk of size 0.
    pub cell_size: f64,
    /// How near a source wants a chunk of size 0.
    pub range: f64,
    /// A chunk leaves this many times its range away: 1 or more.
    pub leave_at: f64,
    /// How long a chunk is active at least once nothing wants it.
    pub min_stay: Duration,
    /// Most bytes in memory; `u64::MAX` for no limit. Chunks with something solid and fixed ones count, but
    /// never leave for it. While some that nobody wants have yet to leave, their bytes may be on top of it.
    pub memory: u64,
}

impl Default for ChannelConfig {
    fn default() -> Self {
        ChannelConfig {
            cell_size: 64.0,
            range: 256.0,
            leave_at: 1.15,
            min_stay: Duration::from_secs(2),
            memory: u64::MAX,
        }
    }
}

/// Something chunks are wanted around: a player, a camera.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Source {
    pub frame: FrameKey,
    pub position: [f64; 3],
    pub velocity: [f64; 3],
    /// Multiplies every range.
    pub range_scale: f32,
    /// One more is twice the share of the host's time. It never starves the others.
    pub priority: i8,
    /// Bit `n` is channel `n`.
    pub channels: u64,
}

/// Something that must not outrun what is solid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Body {
    pub frame: FrameKey,
    pub position: [f64; 3],
    pub velocity: [f64; 3],
    pub radius: f64,
}

/// How much of a chunk is here.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ChunkState {
    /// Only its id, box and record are known.
    #[default]
    Out,
    /// Decoded, but not in the world, or not wholly: on its way in or out.
    Ready,
    /// All of it is in the world.
    Active,
}

/// What the host is to do.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Order {
    /// Read and decode it, away from the tick.
    Prepare(ChunkId),
    /// Put it in the world.
    Activate(ChunkId),
    /// Take it out of the world and keep it decoded.
    Deactivate(ChunkId),
    /// Forget what was decoded.
    Release(ChunkId),
}

/// How an order went.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// There is more of it to do: [`StreamGrid::next`] gives the order again. A `Prepare` that is still being
    /// read is not reported at all.
    More,
    /// It is done, and the chunk takes this many bytes of memory now. The most it took is expected of it the next
    /// time, until it is in the world again or added again.
    Done { bytes: u64 },
    /// It could not be done, and what was begun is undone. The chunk is not tried again until nothing has
    /// wanted it, or it is added again. A `Deactivate` or `Release` that failed counts as done.
    Failed,
}

/// Whether what a source wants is there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Area {
    /// The source is not known, or the grid has not looked at where it is now.
    Unknown,
    /// This many chunks are still to come.
    Loading { left: u32 },
    /// Everything it wants is there. What does not fit into the memory limit of its channel is not wanted, even if
    /// the source is inside it. It is tried again when something leaves or moves, and then the area may load again.
    Ready,
    /// Everything is there but the chunks that failed. One that does not fit into the memory limit did not fail.
    Failed { chunks: u32 },
}

/// Who a chunk is here for: of those who hold it, the one that comes first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Holder {
    /// A body stands on it or goes there.
    Body,
    /// It is a fixed chunk.
    Fixed,
    /// The source it is nearest to, in ranges.
    Source(SourceKey),
    /// Nobody any more: it leaves once it was here long enough, or it is on its way out.
    Nobody,
}

/// How it stands with a chunk, for whoever looks for what is slow or never comes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChunkReport {
    pub chunk: ChunkId,
    pub state: ChunkState,
    pub holder: Holder,
    /// An order for it was given and is not done. One that is not active, is held and has no order waits for its
    /// turn.
    pub ordered: bool,
    /// It could not be prepared or activated.
    pub failed: bool,
    /// Bytes it takes, as reported; 0 while it is out.
    pub bytes: u64,
    /// How long it has been in this state, for one that is out since somebody wanted it. By the time that
    /// [`StreamGrid::next`] was told last.
    pub since: Duration,
}

/// What becomes of the records of a tag that is lowered.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Keep {
    #[default]
    Changes,
    /// They are dropped, and so is what is put while the tag is lowered.
    Nothing,
}

/// What play changed of a chunk, as bytes only the host understands. See [Records](self#records).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChunkRecord {
    /// The baseline it was made against.
    pub baseline: u64,
    /// The higher one is the newer one. An epoch and a count within it.
    pub version: u64,
    pub bytes: Arc<[u8]>,
}

impl ChunkRecord {
    /// The low bits of a version, which count within an epoch. The other 24 are the epoch: one a second lasts for
    /// half a year, and a trillion changes fit into each.
    pub const COUNT_BITS: u32 = 40;
    /// The last epoch there is.
    pub const LAST_EPOCH: u32 = (1 << (u64::BITS - Self::COUNT_BITS)) - 1;

    /// The lowest version of `epoch`, or of the last one there is.
    pub const fn first_version(epoch: u32) -> u64 {
        let epoch = if epoch > Self::LAST_EPOCH {
            Self::LAST_EPOCH
        } else {
            epoch
        };
        (epoch as u64) << Self::COUNT_BITS
    }

    /// The epoch of its version.
    pub const fn epoch(&self) -> u32 {
        (self.version >> Self::COUNT_BITS) as u32
    }
}

/// What happened to a chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ChunkEventKind {
    /// It is decoded and not in the world.
    Ready,
    /// It is in the world. Also said when a chunk that was leaving stays after all.
    Active,
    /// It will be taken out of the world, in a later step at the earliest.
    Leaving,
    Out,
    /// It could not be prepared or activated.
    Failed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkEvent {
    pub chunk: ChunkId,
    pub kind: ChunkEventKind,
}

/// A reader's position in the events of one grid.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EventCursor {
    #[doc(hidden)]
    pub grid: u64,
    #[doc(hidden)]
    pub next: u64,
}

/// Why a frame was refused. The frames are as they were.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameError {
    UnknownParent(FrameKey),
    /// The parent is the frame itself or below it.
    Cycle,
    /// A number of the pose is not finite, or the rotation has no length.
    NotFinite,
}

impl fmt::Display for FrameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FrameError::UnknownParent(key) => write!(f, "there is no parent frame {:#x}", key.0),
            FrameError::Cycle => f.write_str("the parent frame is below the frame itself"),
            FrameError::NotFinite => {
                f.write_str("the pose holds a number that is not finite, or no rotation")
            }
        }
    }
}

impl std::error::Error for FrameError {}

/// Why a record was refused. The one that was there is as it was.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordRefused {
    /// The chunk is another process's to change.
    NotMine,
    /// The record that is here has this version or a higher one.
    NotNewer,
    /// It does not fit into the limit ([`StreamGrid::set_record_limit`]).
    Full,
}

impl fmt::Display for RecordRefused {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            RecordRefused::NotMine => "the chunk is another process's to change",
            RecordRefused::NotNewer => "the record that is here is as new or newer",
            RecordRefused::Full => "the records take all the memory they may",
        })
    }
}

impl std::error::Error for RecordRefused {}

/// Whether a chunk is really ready, whatever the host reported: its navmesh or its colliders, say.
pub type ReadyCheck = Box<dyn Fn(ChunkId) -> bool + Send + Sync>;

/// Decides which chunks are out, ready or active. See the [module](self).
pub struct StreamGrid(#[doc(hidden)] pub Box<dyn StreamGridOps>);

// As in `cells`: the state is behind a trait object, so everything it is made of stays private to the
// implementation, and this trait is the boundary's table.
#[doc(hidden)]
pub trait StreamGridOps: Send + Sync {
    fn set_channel(&mut self, channel: Channel, config: ChannelConfig);
    fn set_ready_check(&mut self, channel: Channel, check: ReadyCheck);
    fn set_frame(
        &mut self,
        key: FrameKey,
        parent: Option<FrameKey>,
        pose: Pose,
    ) -> Result<(), FrameError>;
    fn remove_frame(&mut self, key: FrameKey);
    fn add_chunks(&mut self, chunks: &[Chunk]);
    fn remove_chunks(&mut self, chunks: &[ChunkId]);
    fn set_source(&mut self, key: SourceKey, source: Option<Source>);
    fn set_bodies(&mut self, bodies: &[Body]);
    fn set_tag(&mut self, tag: Tag, limit: ChunkState, keep: Keep);
    fn has_work(&self) -> bool;
    fn needs_ground(&self) -> bool;
    fn next(&mut self, now: Duration) -> Option<Order>;
    fn report(&mut self, order: Order, outcome: Outcome, spent: Duration);
    fn state(&self, chunk: ChunkId) -> Option<ChunkState>;
    fn chunk(&self, chunk: ChunkId) -> Option<Chunk>;
    fn memory(&self, channel: Channel) -> u64;
    fn area(&self, source: SourceKey) -> Area;
    fn missing_ground(&self, body: &Body, seconds: f64, out: &mut Vec<ChunkId>);
    fn visit(
        &self,
        frame: FrameKey,
        channel: Channel,
        within: Box3,
        each: &mut dyn FnMut(ChunkId, ChunkState),
    );
    fn visit_loaded(&self, each: &mut dyn FnMut(ChunkId, ChunkState));
    fn visit_reports(&self, each: &mut dyn FnMut(ChunkReport));
    fn open_events(&self) -> EventCursor;
    fn read_events(&self, cursor: &mut EventCursor, out: &mut Vec<ChunkEvent>) -> ChangeRead;
    fn set_authority(&mut self, frame: FrameKey, within: Box3, mine: bool);
    fn is_mine(&self, chunk: ChunkId) -> bool;
    fn put_record(&mut self, chunk: ChunkId, record: ChunkRecord) -> Result<(), RecordRefused>;
    fn receive_record(&mut self, chunk: ChunkId, record: ChunkRecord) -> Result<(), RecordRefused>;
    fn take_record(&mut self, chunk: ChunkId) -> Option<ChunkRecord>;
    fn record(&self, chunk: ChunkId) -> Option<&ChunkRecord>;
    fn visit_records(&self, each: &mut dyn FnMut(ChunkId, &ChunkRecord));
    fn visit_records_in(
        &self,
        frame: FrameKey,
        within: Box3,
        each: &mut dyn FnMut(ChunkId, &ChunkRecord),
    );
    fn drop_records(&mut self, frame: FrameKey, within: Box3) -> usize;
    fn record_bytes(&self) -> u64;
    fn set_record_limit(&mut self, bytes: u64);
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct StreamFreeFns via (crate::boundary::api().stream_free);
    free {
        #[doc(hidden)]
        pub fn new_stream_grid() -> Box<dyn StreamGridOps>;
    }
}

impl Default for StreamGrid {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamGrid {
    /// An empty grid.
    pub fn new() -> Self {
        Self(new_stream_grid())
    }

    /// Set how the chunks of `channel` come and go. A channel that was never set has
    /// [`ChannelConfig::default`]. Numbers that make no sense are replaced by the default's.
    ///
    /// The places of chunks are counted in cells: whoever changes `cell_size` adds the chunks again.
    pub fn set_channel(&mut self, channel: Channel, config: ChannelConfig) {
        self.0.set_channel(channel, config)
    }

    /// Ask `check` before a prepared chunk of `channel` is activated, once a step while it says no.
    pub fn set_ready_check(&mut self, channel: Channel, check: ReadyCheck) {
        self.0.set_ready_check(channel, check)
    }

    /// Add a frame, move it, or give it another parent. Its chunks and what is below it stay with it.
    ///
    /// A frame that chunks are added to before this is a root at rest.
    pub fn set_frame(
        &mut self,
        key: FrameKey,
        parent: Option<FrameKey>,
        pose: Pose,
    ) -> Result<(), FrameError> {
        self.0.set_frame(key, parent, pose)
    }

    /// Remove a frame, its chunks as [`remove_chunks`](Self::remove_chunks) does, and every frame below it. Its
    /// sources want nothing until it is there again.
    pub fn remove_frame(&mut self, key: FrameKey) {
        self.0.remove_frame(key)
    }

    /// Add chunks. One that is there already gets the new boxes and baseline, and is tried again if it failed. What
    /// it took is forgotten: add one whose content got smaller again, or it stays out while the old one does not fit.
    pub fn add_chunks(&mut self, chunks: &[Chunk]) {
        self.0.add_chunks(chunks)
    }

    /// Remove chunks. One that is not out is taken out by orders first, and known until then. Records stay.
    pub fn remove_chunks(&mut self, chunks: &[ChunkId]) {
        self.0.remove_chunks(chunks)
    }

    /// Add, change or remove (`None`) a source. One with a number that is not finite is ignored.
    pub fn set_source(&mut self, key: SourceKey, source: Option<Source>) {
        self.0.set_source(key, source)
    }

    /// Everything that falls or walks, those at rest too. The solid chunks around them come before those of the
    /// sources and stay. Cheapest when the order of the bodies stays the same.
    pub fn set_bodies(&mut self, bodies: &[Body]) {
        self.0.set_bodies(bodies)
    }

    /// The most the chunks of `tag` may be; [`ChunkState::Active`] for a tag that was never set. `keep` says what
    /// becomes of their records while `limit` is lower than that.
    pub fn set_tag(&mut self, tag: Tag, limit: ChunkState, keep: Keep) {
        self.0.set_tag(tag, limit, keep)
    }

    /// Read-only and cheap: whether [`next`](Self::next) has anything to give or to decide. It knows no time, so
    /// it is also true while a chunk waits for its time to leave or for a ready check.
    pub fn has_work(&self) -> bool {
        self.0.has_work()
    }

    /// Whether a body needs a chunk at once that is not active yet. [`next`](Self::next) gives those first, so a host
    /// that must not let a body fall goes on, over its budget, until this is false or there is no order and nothing
    /// being prepared. Cheap: it looks at no body.
    pub fn needs_ground(&self) -> bool {
        self.0.needs_ground()
    }

    /// The next thing to do at `now`, or nothing for now. An order is given once, and again after
    /// [`Outcome::More`].
    ///
    /// What bodies need comes first. Then the source that was given the least time gets its nearest chunk;
    /// of those on its way ahead, which are all at no distance, the one it gets to first.
    #[allow(clippy::should_implement_trait)]
    pub fn next(&mut self, now: Duration) -> Option<Order> {
        self.0.next(now)
    }

    /// How an order went, and the time the host's tick spent on it, which counts for whose turn is next. A report
    /// on an order that was not given is ignored.
    pub fn report(&mut self, order: Order, outcome: Outcome, spent: Duration) {
        self.0.report(order, outcome, spent)
    }

    /// `None` for a chunk that is not known.
    pub fn state(&self, chunk: ChunkId) -> Option<ChunkState> {
        self.0.state(chunk)
    }

    /// The chunk as it was added.
    pub fn chunk(&self, chunk: ChunkId) -> Option<Chunk> {
        self.0.chunk(chunk)
    }

    /// Bytes the chunks of `channel` take, as reported.
    pub fn memory(&self, channel: Channel) -> u64 {
        self.0.memory(channel)
    }

    /// Whether what `source` wants, and every fixed chunk, is there.
    pub fn area(&self, source: SourceKey) -> Area {
        self.0.area(source)
    }

    /// Add to `out` the solid chunks that `body` touches in the next `seconds`, going on as it does, and that are
    /// not active. A chunk its tag keeps out is not missing.
    pub fn missing_ground(&self, body: &Body, seconds: f64, out: &mut Vec<ChunkId>) {
        self.0.missing_ground(body, seconds, out)
    }

    /// Every chunk of the frame and channel whose bounds touch `within`, those that are out too.
    pub fn visit(
        &self,
        frame: FrameKey,
        channel: Channel,
        within: Box3,
        each: &mut dyn FnMut(ChunkId, ChunkState),
    ) {
        self.0.visit(frame, channel, within, each)
    }

    /// Every chunk that is ready or active, for a reader of events that fell behind.
    pub fn visit_loaded(&self, each: &mut dyn FnMut(ChunkId, ChunkState)) {
        self.0.visit_loaded(each)
    }

    /// Every chunk that is not out, and those that are out and wanted, in no order. For a debug view: it looks
    /// through all that sources and bodies hold.
    pub fn visit_reports(&self, each: &mut dyn FnMut(ChunkReport)) {
        self.0.visit_reports(each)
    }

    /// A cursor after every event so far.
    pub fn open_events(&self) -> EventCursor {
        self.0.open_events()
    }

    /// Add the events since `cursor` to `out`. After [`ChangeRead::Overflowed`] nothing was added and the cursor
    /// is at the newest event: the reader looks at everything again ([`visit_loaded`](Self::visit_loaded)).
    pub fn read_events(&self, cursor: &mut EventCursor, out: &mut Vec<ChunkEvent>) -> ChangeRead {
        self.0.read_events(cursor, out)
    }

    /// Chunks whose cell has its centre in `within` are this process's to change, or not. The lower edge belongs
    /// to the box and the upper one does not; the latest call wins. Until it is said, a chunk is this process's.
    /// A fixed chunk has its centre at the frame's origin.
    pub fn set_authority(&mut self, frame: FrameKey, within: Box3, mine: bool) {
        self.0.set_authority(frame, within, mine)
    }

    /// Whether the chunk is this process's to change. It need not be known.
    pub fn is_mine(&self, chunk: ChunkId) -> bool {
        self.0.is_mine(chunk)
    }

    /// Keep what play here changed. A record whose version is not higher than the one it replaces gets the next
    /// version. The host gives it the first version of its epoch (see [Records](self#records)).
    pub fn put_record(&mut self, chunk: ChunkId, record: ChunkRecord) -> Result<(), RecordRefused> {
        self.0.put_record(chunk, record)
    }

    /// Keep what the process that decides says of a chunk. It is refused unless its version is higher than the
    /// one here. After [`RecordRefused::Full`] the older one, if any, is still here, and its version says so.
    pub fn receive_record(
        &mut self,
        chunk: ChunkId,
        record: ChunkRecord,
    ) -> Result<(), RecordRefused> {
        self.0.receive_record(chunk, record)
    }

    /// Take a record out and forget it, its version too: for a chunk that is as authored again and that nobody was
    /// told about. Never for a hand-over, which keeps the record as a copy (see [Records](self#records)).
    pub fn take_record(&mut self, chunk: ChunkId) -> Option<ChunkRecord> {
        self.0.take_record(chunk)
    }

    /// Records are kept whether or not their chunk is known.
    pub fn record(&self, chunk: ChunkId) -> Option<&ChunkRecord> {
        self.0.record(chunk)
    }

    /// Every record, one's own and copies, in no order.
    pub fn visit_records(&self, each: &mut dyn FnMut(ChunkId, &ChunkRecord)) {
        self.0.visit_records(each)
    }

    /// The records of the chunks whose cell has its centre in `within`, as [`set_authority`](Self::set_authority)
    /// counts them, in no order. It goes through all records: for a hand-over, not for every step.
    pub fn visit_records_in(
        &self,
        frame: FrameKey,
        within: Box3,
        each: &mut dyn FnMut(ChunkId, &ChunkRecord),
    ) {
        self.0.visit_records_in(frame, within, each)
    }

    /// Forget the records [`visit_records_in`](Self::visit_records_in) gives, their versions too, and give their
    /// number. For copies: of what is too far away to matter, or of a process that lost its latest changes and tells
    /// all of them again. Whose the chunks are to change stays as it is.
    pub fn drop_records(&mut self, frame: FrameKey, within: Box3) -> usize {
        self.0.drop_records(frame, within)
    }

    /// Bytes the records take: what is in them, and their places in the list.
    pub fn record_bytes(&self) -> u64 {
        self.0.record_bytes()
    }

    /// The most [`record_bytes`](Self::record_bytes) may become; `u64::MAX`, for no limit, until it is set. A record
    /// that would need more is refused. One that takes no more than the one it replaces is always kept. A limit
    /// below what there is drops nothing.
    pub fn set_record_limit(&mut self, bytes: u64) {
        self.0.set_record_limit(bytes)
    }
}
