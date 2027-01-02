//! # SceneDB Replication Primitives
//!
//! SceneDB is the natural home for replication primitives because it already
//! owns the authoritative state of every scene in the engine — entities,
//! components, spatial cells, liveness, handles, generations, and the frame
//! phase machine. Replication is not a bolt-on service; it is the data layer
//! exposing a controlled, observable, and filterable stream of its own
//! mutations.
//!
//! ## Design tenets
//!
//! 1. **SceneDB owns the data pipeline** — change tracking, delta encoding,
//!    interest management, authority, and condition filtering. Everything up
//!    to encoded byte blobs.
//! 2. **SceneDB does NOT own transport** — networking, encryption, connection
//!    management, and asset streaming live in the engine. SceneDB produces
//!    `Delta` frames and `ReplicatedEvent` payloads; the engine ships them.
//! 3. **SceneDB does NOT own asset payloads** — a `gpu_handle`-mode field
//!    replicates only the handle index (8 bytes), not the vertex data. The
//!    asset system (`engine-fs`, streaming, etc.) independently ensures the
//!    resource exists on the remote peer.
//! 4. **SceneDB does NOT own editor collaboration** — operational transform,
//!    lock servers, undo history, and CRDTs live in the editor. SceneDB
//!    provides `Shared` ownership + deterministic frame-batched conflict
//!    resolution; the editor builds collaboration semantics on top.
//! 5. **Endianness is a non-concern** — every target platform (x86-64, ARM64,
//!    ARM64EC, WebAssembly) is little-endian. The build asserts
//!    `cfg!(target_endian = "little")` and fails fast otherwise.
//!
//! ## Two orthogonal axes
//!
//! Every replicated field declares:
//!
//! - A [`ReplicationEncoding`] — *how* the data is encoded on the wire
//! - A [`ReplicationCondition`] — *who* receives it and *who* owns it
//!
//! ## ReplicationEncoding
//!
//! | Variant | Wire cost | When to use |
//! |---|---|---|
//! | `Pod` | `sizeof(T)` bytes, direct memcpy | Simple value types — transforms, stats, enums. Default for anything implementing `Pod`. Schema negotiated once at handshake. |
//! | `Serialized` | Variable | Reflection-based via `EngineClass`. For blueprint/visual-scripting components. |
//! | `GpuHandle` | `sizeof(Handle)` = 8 B | Mesh references, texture handles, buffer bindings. Only the registry index travels; the GPU resource is loaded independently by the asset system. |
//! | `Quantized` | The bytes that changed | Numbers that are fine rounded to a step: health, cooldowns, angles, speeds. Each is a whole number of steps in the object's record, see [`crate::cells`]. |
//! | `Position` | The bytes that changed | Where the object is: three numbers. It decides which players hear of the object, see [`crate::cells::world`]. |
//! | `Event` | 0 in state deltas | One-shot RPC-style delivery. Never appears in frame snapshots or reconciliation state. Delivered on a separate channel. |
//! | `Opaque` | Custom | Escape hatch. The component provides `encode`/`decode` fn pointers at registration time. |
//!
//! ## ReplicationCondition
//!
//! Replication conditions jointly control two things:
//!
//! - **Visibility** — which clients receive this field's value in deltas
//! - **Authority** — which peer is allowed to write it
//!
//! | Condition | Visibility | Authority | other engines equivalent |
//! |---|---|---|---|
//! | `Always` | All clients | Server | `COND_None` |
//! | `OwnerOnly` | Owning client only | Server | `COND_OwnerOnly` |
//! | `SkipOwner` | All except owner | Server | `COND_SkipOwner` |
//! | `SimulatedOnly` | Non-owning clients only | Server | `COND_SimulatedOnly` |
//! | `AutonomousOnly` | Owning client only | Server | `COND_AutonomousOnly` |
//! | `InitialOnly` | Once, at spawn | Server | `COND_InitialOnly` |
//! | `ServerAuthority` | All clients | **Server** | default server-replicated |
//! | `ClientAuthority` | All clients | **Owning client** | client-replicated movement |
//! | `ServerToClient` | One specific client | Server | `Client` RPC direction |
//! | `ClientToServer` | Server only | Owning client | `Server` RPC direction |
//! | `Multicast` | All except sender | Anyone | `NetMulticast` RPC |
//!
//! `ServerAuthority` is the default for state fields. `ClientAuthority` is
//! used for fields the owning client controls (character movement input,
//! camera look) — the server still validates bounds and rejects violations.
//!
//! ## Events (RPCs)
//!
//! Fields declared with `encoding = ReplicationEncoding::Event` are **not**
//! state. They are one-shot invocations with typed arguments, delivered
//! on a separate reliable-or-unreliable channel:
//!
//! The `ReplicationCondition` on an event field determines direction:
//!
//! | Condition | Direction |
//! |---|---|
//! | `ClientToServer` | Client fires → server receives (a common engine's "Server" RPC) |
//! | `ServerToClient` | Server fires → one client receives (a common engine's "Client" RPC) |
//! | `Multicast` | Anyone fires → everyone else receives (a common engine's "NetMulticast") |
//!
//! Events are queued on the `ChangeTracker` as they fire and flushed once
//! per frame. Reliability is declared on the field, not negotiated per-call.
//!
//! ## Schema registration
//!
//! ```ignore
//! registry.register::<MeshRenderer>()
//!     .field("mesh",            |c| &c.mesh,            |c| &mut c.mesh,            ReplicationEncoding::GpuHandle,   ReplicationCondition::Always)
//!     .field("local_transform", |c| &c.local_transform, |c| &mut c.local_transform, ReplicationEncoding::Pod,         ReplicationCondition::ServerAuthority)
//!     .field("health",          |c| &c.health,          |c| &mut c.health,          ReplicationEncoding::Quantized(Number::steps(0.1)), ReplicationCondition::SimulatedOnly)
//!     .event("on_hit",          ReplicationCondition::Multicast,  EventChannel::Unreliable);
//! ```
//!
//! `#[derive(Replicate)]` generates exactly this shape from
//! `#[replicate(...)]` field attributes — see that macro's doc.
//!
//! The registry produces a `ReplicationSchema` — a compact per-component-type
//! descriptor table that the delta encoder walks at runtime. The schema is
//! also shared with remote peers during the initial connection handshake so
//! both sides agree on field layout and encoding.
//!
//! ## Authority model
//!
//! - `Server` is the default. Server authority + client prediction via the
//!   `Reconciler`.
//! - `Client(ClientId)` gives a specific client write permission. Server
//!   still receives the delta, validates bounds, and re-broadcasts.
//! - `Shared` is for multi-user editor sessions. Both peers can write the
//!   same field in the same frame. At the frame boundary, conflicts are
//!   resolved deterministically: the peer with the higher `ClientId` wins.
//!   No locks, no operational transform — optimistic apply with frame-level
//!   rollback.
//!
//! ## The delta pipeline
//!
//! Every frame, at the **SimulateB→Harvest** phase boundary:
//!
//! ```text
//! 1. ChangeTracker.drain()
//!      ↓
//! 2. For each connected client:
//!      a. RelevanceSet.filter(delta, client)
//!           - spatial filter (SpatialCell::query_aabb_in)
//!           - condition filter (ReplicationCondition per field)
//!      b. Encode filtered fields via ReplicationEncoding
//!      c. Append events from the event queue
//!      ↓
//! 3. Emit Delta (state) + EventBatch (RPCs)
//!      ↓
//! 4. Engine transports to remote peer
//! ```
//!
//! Step 2a reuses the existing SIMD-accelerated `SpatialCell::query_aabb_in`
//! with `LivenessSnapshot` — zero allocation, zero serialization for
//! out-of-relevance entities.
//!
//! ## Where SceneDB stops
//!
//! ```text
//! SceneDB owns:
//!   ┌──────────────────────────────────────────────────┐
//!   │ ChangeTracker → Delta/EventBatch                 │
//!   │ RelevanceSet  → per-connection filter            │
//!   │ AuthorityTable → condition + conflict resolution │
//!   │ ReplicationSchema → encoding dispatch            │
//!   │ Reconciler → client prediction + rollback        │
//!   └──────────────────────────────────────────────────┘
//!
//! NOT SceneDB:
//!   - Network transport (TCP, UDP, WebSocket, Steam, EOS, etc.)
//!   - Encryption, authentication, anti-cheat
//!   - Asset streaming (mesh/texture/sound payloads)
//!   - Editor OT/CRDT, lock server, undo history
//!   - Connection lifecycle, NAT punch, relay
//! ```
//!
//! ## Concurrency model
//!
//! `ReplicationRegistry`, `Delta`, `ChangeTracker`, `AuthorityTable`, and
//! `RelevanceSet` are all `Send + Sync` (asserted at compile time below) —
//! a `Delta` produced on a simulation thread can be hand off through a
//! channel to a network thread, and a `ReplicationRegistry` built once at
//! startup can be shared read-only (`&ReplicationRegistry`) across threads
//! that each encode/apply their own `Delta`s against their own `World`.
//!
//! What this module does **not** provide is safe *concurrent mutation* of
//! one `ChangeTracker`/`World` from multiple threads — `ChangeTracker`'s
//! `record_*` methods and `World`'s tracked mutators take `&mut self`, and
//! there is no internal locking. The intended shape (matching
//! `crate::gpu::phase`'s own single-threaded-caller design) is: one thread
//! owns a `World` + `ChangeTracker` pair for the duration of a frame; the
//! `Delta` that frame produces is the unit that crosses thread/connection
//! boundaries, not the mutable state itself.
//!
//! ## Implementation plan
//!
//! ### R1 — Core types and ChangeTracker
//!
//! - Define `ReplicationEncoding`, `ReplicationCondition`, `EventChannel`,
//!   `ClientId`, `Ownership`, `ReplicatedEvent`.
//! - Implement `ChangeTracker` with hooks for `spawn`, `despawn`,
//!   `insert`, `remove`, `set` on `World`.
//! - Wire `World` methods to accept `&mut ChangeTracker`.
//! - Unit tests verifying correct change accumulation across a frame.
//!
//! ### R2 — Schema and delta encoding
//!
//! - Define `ReplicationSchema` and `ReplicationRegistry`.
//! - Derive macro `#[replicate(...)]` for component fields.
//! - Implement `Delta` struct + encoding for all built-in
//!   `ReplicationEncoding` variants (Pod is a direct memcpy, etc.).
//! - Schema handshake message for connection initialization.
//! - Unit tests: round-trip encode/decode for every encoding mode.
//!
//! ### R3 — Relevance and conditions
//!
//! - Implement `RelevanceSet` with spatial filter
//!   (delegates to `SpatialCell::query_aabb_in`).
//! - Implement condition filter (owner check, simulated/autonomous check).
//! - Implement `AuthorityTable` with conflict detection at frame boundary.
//! - Integration test: 10,000 entities, 4 simulated clients, verify each
//!   receives only its relevant subset.
//!
//! ### R4 — Event channel
//!
//! - Wire event fields through `ChangeTracker` with a dedicated event queue.
//! - Define `EventBatch` message (separate from `Delta`).
//! - Implement direction enforcement (Client→Server, Server→Client, Multicast).
//! - Unit tests: event delivery ordering, reliability modes, dropped-event
//!   detection.
//!
//! ### R5 — Snapshot and reconciliation
//!
//! - Implement `Snapshot` (full/partial world state at a frame).
//! - Implement `Reconciler` with history ring buffer + pending input replay.
//! - Support `Shared` ownership with deterministic conflict resolution.
//! - Integration test: client-side prediction with server correction,
//!   verify rollback converges within 3 frames.

#![allow(unused_imports)]
use crate::archetype::ArchetypeKey;
use crate::cells::Number;
use crate::component::ComponentId;
use crate::entity::Entity;
use crate::snapshot::LivenessSnapshot;
use crate::spatial::Aabb;
use crate::spatial::SpatialCell;
use std::any::Any;
use std::borrow::Cow;
use std::collections::HashMap;
use std::marker::PhantomData;
use std::mem;
use std::sync::Arc;
use std::sync::Mutex;

/// Result code returned by encode/decode operations, especially Opaque mode.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ErrorCode {
    Ok,
    /// The output buffer was too small for the encoded data.
    BufferTooSmall { needed: usize },
    /// The input data was malformed or the schema didn't match.
    InvalidData,
    /// Version mismatch between encoder and decoder.
    VersionMismatch,
    /// Catch-all for custom errors in Opaque mode.
    Custom(u32),
    /// A delta spawns at entity index `index`, past the `limit` of the receiving world
    /// ([`crate::World::set_replication_slot_limit`]). Nothing was applied: the receiver may
    /// raise the limit and apply the same delta again.
    SlotLimit {
        index: u32,
        limit: u32,
    },
}

/// Opaque identifier for a connected client/session.
/// Assigned by the engine's connection manager, not by SceneDB.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ClientId(pub u64);

/// How a replicated field's value is encoded on the wire.
#[derive(Clone, Debug)]
pub enum ReplicationEncoding {
    /// Direct memcpy of Pod bytes. Schema negotiated at handshake.
    Pod,
    /// Reflection-based via EngineClass (blueprint components).
    Serialized,
    /// Only the registry handle/index (8 bytes). Asset payload is out-of-band.
    GpuHandle,
    /// Rounded to whole steps, for a field of [`Numbers`]. Replicated by cells ([`crate::cells::world`]) only
    /// the bytes that changed travel; a [`Delta`] has the whole value.
    Quantized(Number),
    /// The same, and it is where the object is: one field of three numbers in all components together.
    Position {
        step: f64,
    },
    /// One-shot RPC. Never included in state deltas.
    Event,
    /// Custom encode/decode closures provided at registration.
    /// `encode_size` returns the exact number of bytes needed to encode
    /// the value at `*const ()`.
    /// `encode` writes into `&mut [u8]` (pre-sized via `encode_size`).
    /// `decode` reads from `&[u8]` into the destination at `*mut ()`.
    Opaque {
        encode_size: fn(*const ()) -> usize,
        encode: fn(*const (), &mut [u8]) -> ErrorCode,
        decode: fn(&[u8], *mut ()) -> ErrorCode,
    },
}

/// Controls visibility (who receives) and authority (who writes) for a field.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum ReplicationCondition {
    /// All clients; server writes.
    Always,
    /// Owning client only; server writes.
    OwnerOnly,
    /// All except owner; server writes.
    SkipOwner,
    /// Non-owning clients only; server writes.
    SimulatedOnly,
    /// Owning client only; server writes.
    AutonomousOnly,
    /// Once at entity spawn. Never in subsequent deltas.
    InitialOnly,

    /// All clients; **server** writes (default for state).
    ServerAuthority,
    /// All clients; **owning client** writes (server validates).
    ClientAuthority,

    /// Server → one client (unidirectional).
    ServerToClient,
    /// Client → server (unidirectional).
    ClientToServer,
    /// One sender → all others.
    Multicast,
}

/// Delivery guarantees for the event (RPC) channel.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum EventChannel {
    /// Delivered in order, with retransmission on loss.
    ReliableOrdered,
    /// Fire-and-forget. May be dropped; may arrive out of order.
    Unreliable,
}

/// A one-shot RPC invocation, delivered separately from state deltas.
#[derive(Clone, Debug)]
pub struct ReplicatedEvent {
    pub entity: Entity,
    pub component_type: ComponentId,
    pub event_field: u32,
    pub payload: Vec<u8>,
    pub channel: EventChannel,
    /// For `ServerToClient` direction: the intended recipient.
    /// `None` for `ClientToServer` and `Multicast`.
    pub target_client: Option<ClientId>,
}

/// Who is allowed to modify an entity or field.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Ownership {
    /// Server exclusively (authoritative multiplayer — default).
    Server,
    /// A specific client (client-authoritative movement, etc.).
    Client(ClientId),
    /// Anyone (multi-user editor — optimistic, deterministic tiebreak).
    Shared,
}

/// Safe, generic wire encode/decode for one replicated *value* — a whole
/// component (for [`SchemaBuilder::whole_field`]) or one named field of it
/// (for [`SchemaBuilder::field`]).
///
/// This is the fix for the fundamental hole a byte-oriented replication
/// design has to close: [`crate::component::Column`] stores real `T` values
/// for ANY `T: Any + Send + Sync + 'static` (a `String`, a `Vec<u8>`, a
/// `Box<dyn Trait>` — anything), but the wire only ever carries bytes.
/// Reinterpreting arbitrary bytes as an arbitrary `T` (the previous
/// approach) is undefined behavior for anything that isn't
/// [`crate::page::Pod`] — a heap pointer read back from garbage bytes is a
/// real memory-safety bug, not a hypothetical one. `Replicable` moves that
/// boundary to a place where it can be checked by the compiler: every type
/// used in a replicated field must implement this trait, and every impl is
/// either the blanket `Pod` fast path below (reusing the crate's existing,
/// already-audited safety marker — no new unsafe surface) or ordinary safe
/// Rust (as the `String`/`Vec`/`Option`/`Box` impls below are).
///
/// Implement this yourself for any other type you want to replicate — the
/// bar is "safely constructible from bytes you produced yourself", which is
/// a much smaller ask than "safe to reinterpret from arbitrary bytes".
pub trait Replicable: Sized {
    /// The bytes of every value of this type, if all have as many.
    const SIZE: Option<usize> = None;

    /// A placeholder value used to grow a column by one row when an entity
    /// is spawned before its real field values arrive (see
    /// [`crate::World`]'s replication-support methods). Called once per
    /// spawned entity per field — never exposed to a remote peer.
    fn replicate_default() -> Self;

    /// Append this value's wire representation to `buf`. Must be exactly
    /// invertible by [`Self::replicate_decode`] given the bytes appended
    /// (and nothing else — no reliance on out-of-band length information).
    fn replicate_encode(&self, buf: &mut Vec<u8>);

    /// Reconstruct a value from exactly the bytes [`Self::replicate_encode`]
    /// produced for it. Must return [`ErrorCode::InvalidData`] (never
    /// panic, never read out of bounds) for truncated or malformed input —
    /// `bytes` may come from an untrusted remote peer.
    fn replicate_decode(bytes: &[u8]) -> Result<Self, ErrorCode>;

    /// Whether [`Self::replicate_decode`] would accept `bytes`, with the same
    /// error if not. [`Delta::apply`] asks this of every field before it changes
    /// anything. The default decodes and drops the value; a type that can tell
    /// without building one overrides it (the built-in ones allocate nothing).
    fn replicate_check(bytes: &[u8]) -> Result<(), ErrorCode> {
        Self::replicate_decode(bytes).map(drop)
    }
}

/// Fast path: any [`crate::page::Pod`] type is `Replicable` via a direct
/// memcpy. `Pod`'s own safety contract (all-zero / arbitrary bytes are a
/// valid value) is exactly what makes this sound — this reuses that
/// existing, audited marker rather than introducing a new unsafe contract.
impl<T: crate::page::Pod> Replicable for T {
    const SIZE: Option<usize> = Some(std::mem::size_of::<T>());

    fn replicate_default() -> Self {
        // SAFETY: `Pod` guarantees all-zero bytes are a valid `T`.
        unsafe { std::mem::zeroed() }
    }

    fn replicate_encode(&self, buf: &mut Vec<u8>) {
        // SAFETY: `T: Pod` guarantees every byte of `T`'s representation is
        // meaningful (no padding-UB) and safe to read.
        let bytes = unsafe {
            std::slice::from_raw_parts(self as *const T as *const u8, std::mem::size_of::<T>())
        };
        buf.extend_from_slice(bytes);
    }

    fn replicate_decode(bytes: &[u8]) -> Result<Self, ErrorCode> {
        if bytes.len() != std::mem::size_of::<T>() {
            return Err(ErrorCode::InvalidData);
        }
        let mut val = std::mem::MaybeUninit::<T>::uninit();
        // SAFETY: `bytes.len()` checked equal to `size_of::<T>()` above;
        // `T: Pod` guarantees any bit pattern (including these bytes) is a
        // valid `T`.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), val.as_mut_ptr() as *mut u8, bytes.len());
            Ok(val.assume_init())
        }
    }

    fn replicate_check(bytes: &[u8]) -> Result<(), ErrorCode> {
        if bytes.len() != std::mem::size_of::<T>() {
            return Err(ErrorCode::InvalidData);
        }
        Ok(())
    }
}

impl Replicable for String {
    fn replicate_default() -> Self {
        String::new()
    }
    fn replicate_encode(&self, buf: &mut Vec<u8>) {
        buf.extend_from_slice(self.as_bytes());
    }
    fn replicate_decode(bytes: &[u8]) -> Result<Self, ErrorCode> {
        String::from_utf8(bytes.to_vec()).map_err(|_| ErrorCode::InvalidData)
    }
    fn replicate_check(bytes: &[u8]) -> Result<(), ErrorCode> {
        std::str::from_utf8(bytes)
            .map(drop)
            .map_err(|_| ErrorCode::InvalidData)
    }
}

/// `Vec<T>` self-frames each element with a `u32` byte-length prefix so it
/// composes recursively (`Vec<String>`, `Vec<Vec<u8>>`, ...) without any
/// type needing to know its own encoded width up front.
impl<T: Replicable> Replicable for Vec<T> {
    fn replicate_default() -> Self {
        Vec::new()
    }
    fn replicate_encode(&self, buf: &mut Vec<u8>) {
        buf.extend_from_slice(&(self.len() as u32).to_le_bytes());
        for item in self {
            let mut elem = Vec::new();
            item.replicate_encode(&mut elem);
            buf.extend_from_slice(&(elem.len() as u32).to_le_bytes());
            buf.extend_from_slice(&elem);
        }
    }
    fn replicate_decode(bytes: &[u8]) -> Result<Self, ErrorCode> {
        if bytes.len() < 4 {
            return Err(ErrorCode::InvalidData);
        }
        let count = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
        let mut ofs = 4usize;
        let mut out = Vec::with_capacity(count.min(1 << 16));
        for _ in 0..count {
            if ofs + 4 > bytes.len() {
                return Err(ErrorCode::InvalidData);
            }
            let elem_len = u32::from_le_bytes([bytes[ofs], bytes[ofs + 1], bytes[ofs + 2], bytes[ofs + 3]]) as usize;
            ofs += 4;
            if elem_len > bytes.len() - ofs {
                return Err(ErrorCode::InvalidData);
            }
            out.push(T::replicate_decode(&bytes[ofs..ofs + elem_len])?);
            ofs += elem_len;
        }
        Ok(out)
    }
    fn replicate_check(bytes: &[u8]) -> Result<(), ErrorCode> {
        let (count, mut rest) = bytes
            .split_first_chunk::<4>()
            .ok_or(ErrorCode::InvalidData)?;
        for _ in 0..u32::from_le_bytes(*count) {
            let (len, tail) = rest
                .split_first_chunk::<4>()
                .ok_or(ErrorCode::InvalidData)?;
            let (elem, tail) = tail
                .split_at_checked(u32::from_le_bytes(*len) as usize)
                .ok_or(ErrorCode::InvalidData)?;
            T::replicate_check(elem)?;
            rest = tail;
        }
        Ok(())
    }
}

impl<T: Replicable> Replicable for Option<T> {
    fn replicate_default() -> Self {
        None
    }
    fn replicate_encode(&self, buf: &mut Vec<u8>) {
        match self {
            None => buf.push(0),
            Some(v) => {
                buf.push(1);
                v.replicate_encode(buf);
            }
        }
    }
    fn replicate_decode(bytes: &[u8]) -> Result<Self, ErrorCode> {
        match bytes.first() {
            Some(0) => Ok(None),
            Some(1) => Ok(Some(T::replicate_decode(&bytes[1..])?)),
            _ => Err(ErrorCode::InvalidData),
        }
    }
    fn replicate_check(bytes: &[u8]) -> Result<(), ErrorCode> {
        match bytes.first() {
            Some(0) => Ok(()),
            Some(1) => T::replicate_check(&bytes[1..]),
            _ => Err(ErrorCode::InvalidData),
        }
    }
}

/// A field that is one or more numbers, for [`ReplicationEncoding::Quantized`] and
/// [`ReplicationEncoding::Position`].
pub trait Numbers {
    const COUNT: usize;
    /// Write them to `out`, which has room for [`COUNT`](Self::COUNT).
    fn put(&self, out: &mut [f64]);
    /// Take them from `numbers`, which are as many.
    fn take(&mut self, numbers: &[f64]);
}

macro_rules! numbers {
    ($($t:ty),*) => {$(
        impl Numbers for $t {
            const COUNT: usize = 1;
            fn put(&self, out: &mut [f64]) {
                out[0] = f64::from(*self);
            }
            fn take(&mut self, numbers: &[f64]) {
                *self = numbers[0] as $t;
            }
        }
    )*};
}
// A cast from `f64` stays within the type.
numbers!(f32, f64, i8, i16, i32, u8, u16, u32);

impl<T: Numbers, const N: usize> Numbers for [T; N] {
    const COUNT: usize = N * T::COUNT;
    fn put(&self, out: &mut [f64]) {
        self.iter().zip(out.chunks_exact_mut(T::COUNT)).for_each(|(value, out)| value.put(out));
    }
    fn take(&mut self, numbers: &[f64]) {
        self.iter_mut().zip(numbers.chunks_exact(T::COUNT)).for_each(|(value, numbers)| value.take(numbers));
    }
}

/// A field of a component as a value, without its type: what replication by cells reads and writes through
/// [`crate::World::get_dyn`] and [`crate::World::get_dyn_mut`].
#[derive(Clone)]
#[doc(hidden)]
#[expect(clippy::type_complexity, reason = "each field is one closure; an alias would only move its signature")]
pub struct ValueOps {
    /// [`Replicable::SIZE`].
    pub size: Option<usize>,
    /// [`Numbers::COUNT`], 0 for a field that was not declared as numbers.
    pub numbers: usize,
    pub encode: Arc<dyn Fn(&dyn Any, &mut Vec<u8>) + Send + Sync>,
    pub decode: Arc<dyn Fn(&mut dyn Any, &[u8]) -> Result<(), ErrorCode> + Send + Sync>,
    pub put: Arc<dyn Fn(&dyn Any, &mut [f64]) + Send + Sync>,
    pub take: Arc<dyn Fn(&mut dyn Any, &[f64]) + Send + Sync>,
}

impl std::fmt::Debug for ValueOps {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ValueOps(..)")
    }
}

/// Local-only safe encode/decode dispatch for one field, captured
/// generically at [`SchemaBuilder::field`]/[`SchemaBuilder::whole_field`]
/// time (the field's own type `F: Replicable` and the component's type `T`
/// are both known there). `Arc` rather than a plain `fn` pointer because
/// these close over the field's accessor functions.
///
/// `None` on a [`FieldDescriptor`] built from
/// [`ReplicationRegistry::from_handshake`] — wire bytes carry field layout,
/// never Rust types or closures (same limitation
/// `ReplicationEncoding::Opaque`'s fn pointers already have — see
/// `u8_from_encoding`'s doc).
#[derive(Clone)]
#[expect(clippy::type_complexity, reason = "each field is one closure; an alias would only move its signature")]
#[doc(hidden)] pub struct FieldOps {
    pub encode: Arc<dyn Fn(&dyn crate::component::ErasedColumn, usize, &mut Vec<u8>) -> Result<(), ErrorCode> + Send + Sync>,
    pub decode_into: Arc<dyn Fn(&mut dyn crate::component::ErasedColumn, usize, &[u8]) -> Result<(), ErrorCode> + Send + Sync>,
    /// [`Replicable::replicate_check`].
    pub check: fn(&[u8]) -> Result<(), ErrorCode>,
}

impl std::fmt::Debug for FieldOps {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "FieldOps(..)")
    }
}

/// Local-only row constructors for a component type, captured generically at
/// [`ReplicationRegistry::register`] time (`T: Default` is known there).
/// Plain `fn` pointers (no captures needed) — `Clone`/`Debug` fall out of
/// the derive on [`ReplicationSchema`] for free.
#[derive(Clone, Copy, Debug)]
#[doc(hidden)] pub struct RowOps {
    pub new_column: fn() -> Box<dyn crate::component::ErasedColumn>,
    pub push_default: fn(&mut dyn crate::component::ErasedColumn),
    /// `T::default()`, for [`crate::World::insert_dyn`].
    pub new_value: fn() -> Box<dyn Any + Send + Sync>,
}

/// Describes one replicated field on a component type.
#[derive(Clone, Debug)]
pub struct FieldDescriptor {
    pub field_index: u32,
    pub encoding: ReplicationEncoding,
    pub condition: ReplicationCondition,
    pub event_channel: Option<EventChannel>,
    #[doc(hidden)] pub ops: Option<FieldOps>,
    #[doc(hidden)] pub value: Option<ValueOps>,
}

/// Per-component-type replication schema.
/// Produced by `ReplicationRegistry` and shared at connection handshake.
#[derive(Clone, Debug)]
pub struct ReplicationSchema {
    pub component_type: ComponentId,
    pub fields: Vec<FieldDescriptor>,
    /// `None` for schemas built by [`ReplicationRegistry::from_handshake`]
    /// — see [`RowOps`]'s doc.
    #[doc(hidden)] pub row_ops: Option<RowOps>,
}

/// Fluent builder for declaring a component type's replication layout.
/// Returned by [`ReplicationRegistry::register`].
pub struct SchemaBuilder<T> {
    #[doc(hidden)] pub component_type: ComponentId,
    #[doc(hidden)] pub fields: Vec<FieldDescriptor>,
    #[doc(hidden)] pub row_ops: RowOps,
    #[doc(hidden)] pub _phantom: PhantomData<T>,
}

impl<T: crate::Component> SchemaBuilder<T> {
    /// Declare a replicated field. `get`/`get_mut` are plain accessors to
    /// the named field on `T` (e.g. `|c: &Self| &c.pos`); `F: Replicable`
    /// is that field's own type — see [`Replicable`]'s doc for what
    /// qualifies (every [`crate::page::Pod`] type already does, plus
    /// `String`/`Vec<T>`/`Option<T>` out of the box). `field_index` is
    /// auto-incremented per call in declaration order.
    #[allow(clippy::type_complexity, reason = "the closure types are written where the closures are made")]
    pub fn field<F: Replicable + 'static>(
        mut self,
        _name: &str,
        get: fn(&T) -> &F,
        get_mut: fn(&mut T) -> &mut F,
        encoding: ReplicationEncoding,
        condition: ReplicationCondition,
    ) -> Self {
        let field_index = self.fields.len() as u32;
        let encode: Arc<
            dyn Fn(&dyn crate::component::ErasedColumn, usize, &mut Vec<u8>) -> Result<(), ErrorCode> + Send + Sync,
        > = Arc::new(move |col, row, buf| {
            let col = col
                .as_any()
                .downcast_ref::<crate::component::Column<T>>()
                .ok_or(ErrorCode::InvalidData)?;
            let val = col.data.get(row).ok_or(ErrorCode::InvalidData)?;
            get(val).replicate_encode(buf);
            Ok(())
        });
        let decode_into: Arc<
            dyn Fn(&mut dyn crate::component::ErasedColumn, usize, &[u8]) -> Result<(), ErrorCode> + Send + Sync,
        > = Arc::new(move |col, row, bytes| {
            let col = col
                .as_any_mut()
                .downcast_mut::<crate::component::Column<T>>()
                .ok_or(ErrorCode::InvalidData)?;
            let slot = col.data.get_mut(row).ok_or(ErrorCode::InvalidData)?;
            *get_mut(slot) = F::replicate_decode(bytes)?;
            Ok(())
        });
        self.fields.push(FieldDescriptor {
            field_index,
            encoding,
            condition,
            event_channel: None,
            ops: Some(FieldOps {
                encode,
                decode_into,
                check: F::replicate_check,
            }),
            value: Some(ValueOps {
                size: F::SIZE,
                numbers: 0,
                encode: Arc::new(move |of, buf| {
                    if let Some(of) = of.downcast_ref::<T>() {
                        get(of).replicate_encode(buf);
                    }
                }),
                decode: Arc::new(move |of, bytes| {
                    let of = of.downcast_mut::<T>().ok_or(ErrorCode::InvalidData)?;
                    *get_mut(of) = F::replicate_decode(bytes)?;
                    Ok(())
                }),
                put: Arc::new(|_, _| {}),
                take: Arc::new(|_, _| {}),
            }),
        });
        self
    }

    /// Declare a replicated field of numbers, with [`ReplicationEncoding::Quantized`] or
    /// [`ReplicationEncoding::Position`] as its encoding. Otherwise the same as [`Self::field`].
    pub fn numbers<F: Numbers + Replicable + 'static>(
        self,
        name: &str,
        get: fn(&T) -> &F,
        get_mut: fn(&mut T) -> &mut F,
        encoding: ReplicationEncoding,
        condition: ReplicationCondition,
    ) -> Self {
        let mut this = self.field(name, get, get_mut, encoding, condition);
        if let Some(value) = this.fields.last_mut().and_then(|field| field.value.as_mut()) {
            value.numbers = F::COUNT;
            value.put = Arc::new(move |of, out| {
                if let Some(of) = of.downcast_ref::<T>() {
                    get(of).put(out);
                }
            });
            value.take = Arc::new(move |of, numbers| {
                if let Some(of) = of.downcast_mut::<T>() {
                    get_mut(of).take(numbers);
                }
            });
        }
        this
    }

    /// Convenience for the common case where the WHOLE component `T` is
    /// itself the replicated value (e.g. registering a bare `f32`) — an
    /// identity-accessor wrapper around [`Self::field`].
    pub fn whole_field(self, name: &str, encoding: ReplicationEncoding, condition: ReplicationCondition) -> Self
    where
        T: Replicable + 'static,
    {
        self.field(name, |c: &T| c, |c: &mut T| c, encoding, condition)
    }

    /// Declare an event/RPC field. Its `encoding` is implicitly `Event`.
    pub fn event(mut self, _name: &str, condition: ReplicationCondition, channel: EventChannel) -> Self {
        let field_index = self.fields.len() as u32;
        self.fields.push(FieldDescriptor {
            field_index,
            encoding: ReplicationEncoding::Event,
            condition,
            event_channel: Some(channel),
            ops: None,
            value: None,
        });
        self
    }

    #[doc(hidden)] pub fn build(self) -> ReplicationSchema {
        ReplicationSchema {
            component_type: self.component_type,
            fields: self.fields,
            row_ops: Some(self.row_ops),
        }
    }
}

/// Registry of replication schemas for all component types.
/// Produces handshake messages for connection initialization and is used by
/// the delta encoder to dispatch per-field encoding.
#[derive(Clone, Debug)]
pub struct ReplicationRegistry {
    #[doc(hidden)] pub schemas: HashMap<ComponentId, ReplicationSchema>,
}

impl ReplicationRegistry {
    /// Register a component type and get a [`SchemaBuilder`] to describe its
    /// replicated fields. Call `.field(...)` / `.whole_field(...)` /
    /// `.event(...)` then pass the builder to [`Self::insert`].
    ///
    /// `T: Default` is used solely to grow a column by one placeholder row
    /// when [`crate::World`] spawns a replicated entity before its real
    /// field values arrive — see [`RowOps`].
    pub fn register<T: crate::Component + Default>(&mut self) -> SchemaBuilder<T> {
        SchemaBuilder {
            // Registered, so that it can be inserted without its type.
            component_type: crate::component::register_component::<T>(),
            fields: Vec::new(),
            row_ops: RowOps {
                new_column: || Box::new(crate::component::Column::<T>::new()),
                push_default: |col| {
                    let col = col
                        .as_any_mut()
                        .downcast_mut::<crate::component::Column<T>>()
                        .expect("push_default: column type mismatch — RowOps is generated per-T at register::<T>() time");
                    col.data.push(T::default());
                },
                new_value: || Box::new(T::default()),
            },
            _phantom: PhantomData,
        }
    }

    /// Finalise a builder and insert the resulting schema. Called internally
    /// by the builder when the caller is done chaining.
    pub fn insert<T: crate::Component>(&mut self, builder: SchemaBuilder<T>) {
        let schema = builder.build();
        self.schemas.insert(schema.component_type, schema);
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct ReplicationRegistryReplicationFns via (crate::boundary::api().replication_replicationregistry);
    impl ReplicationRegistry {
        pub fn new() -> ReplicationRegistry;
        /// Serialize all registered schemas into a handshake byte buffer.
        ///
        /// Wire format (all values little-endian):
        ///   `schema_count: u32`
        ///   for each schema:
        ///     `component_type: u32`
        ///     `field_count: u32`
        ///     for each field:
        ///       `field_index: u32`
        ///       `encoding: u8`    — 0=Pod,1=Serialized,2=GpuHandle,3=Quantized,4=Event,5=Opaque,6=Position
        ///       `condition: u8`   — 0=Always,1=OwnerOnly,2=SkipOwner,3=SimulatedOnly,4=AutonomousOnly,
        ///                           5=InitialOnly,6=ServerAuthority,7=ClientAuthority,8=ServerToClient,
        ///                           9=ClientToServer,10=Multicast
        ///       `event_channel: u8` — 0=None,1=ReliableOrdered,2=Unreliable
        pub fn handshake_message(&self) -> Vec<u8>;
        /// Deserialize a handshake message produced by a remote peer.
        pub fn from_handshake(bytes: &[u8]) -> Result<ReplicationRegistry, ErrorCode>;
        pub fn schema(&self, cid: ComponentId) -> Option<&ReplicationSchema>;
    }
}

impl Default for ReplicationRegistry {
    fn default() -> Self {
        Self::new()
    }
}

/// Frame-consistent set of state changes, for peers that share entity handles and lose nothing: an editor's
/// session, a replay. For players of a game see [`crate::cells::world`].
#[derive(Clone, Debug)]
pub struct Delta {
    pub frame: u64,
    pub base_frame: u64,
    pub spawned: Vec<(Entity, Vec<u8>)>,
    pub despawned: Vec<Entity>,
    pub component_deltas: Vec<ComponentDelta>,
    pub events: Vec<ReplicatedEvent>,
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct DeltaReplicationFns via (crate::boundary::api().replication_delta);
    impl Delta {
        /// Fill in the fields of every component that changed, as they are in `world` now.
        ///
        /// A tracker notes that a component changed, not to what: a write through `get_mut` cannot know. A
        /// component that is gone, or that `schema` does not have, keeps what it had.
        pub fn read_values(&mut self, world: &crate::World, schema: &ReplicationRegistry);
        /// Serialize this Delta into a byte buffer for network transport.
        ///
        /// Wire format (all values little-endian):
        ///
        /// `frame: u64`, `base_frame: u64`
        /// `spawned_count: u32`
        ///   for each: `entity: u64`, `blob_len: u32`, `blob[blob_len]: u8`
        /// `despawned_count: u32`
        ///   for each: `entity: u64`
        /// `cd_count: u32`
        ///   for each: `entity: u64`, `component_type: u32`, `field_count: u32`
        ///     for each field: `field_len: u32`, `field_data[field_len]: u8`
        /// `event_count: u32`
        ///   for each: `entity: u64`, `component_type: u32`, `event_field: u32`,
        ///   `payload_len: u32`, `payload[payload_len]: u8`,
        ///   `channel: u8` (0=ReliableOrdered, 1=Unreliable; not the handshake's numbering),
        ///   `has_target: u8`, `target_client: u64` (only if has_target != 0)
        pub fn to_bytes(&self) -> Vec<u8>;
        /// Deserialize a Delta from bytes produced by [`to_bytes`](Self::to_bytes).
        /// Returns `None` if the input is truncated or malformed.
        pub fn from_bytes(bytes: &[u8]) -> Option<Delta>;
        /// Apply this Delta's changes to a World.
        ///
        /// 1. Despawns removed entities.
        /// 2. Spawns new entities at their EXACT wire `Entity` (index +
        ///    generation) into the archetype encoded in each spawn's blob —
        ///    see [`encode_archetype_key`] / [`ChangeTracker::drain_with_world`].
        ///    A blob that isn't a valid archetype key (truncated, or the plain
        ///    placeholder [`ChangeTracker::drain`] produces) falls back to the
        ///    empty archetype.
        /// 3. Writes each field's bytes back via its own
        ///    [`Replicable::replicate_decode`] (reached through the
        ///    [`FieldOps`] closure captured at
        ///    [`SchemaBuilder::field`]/[`SchemaBuilder::whole_field`] time) —
        ///    `cd.field_data[field_index]` is exactly what
        ///    [`Replicable::replicate_encode`] produced for that field, so
        ///    there is no byte-width guessing: every field is safely,
        ///    generically reconstructed regardless of whether its type is
        ///    `Pod`, `String`, `Vec<T>`, or a user's own `Replicable` impl.
        ///
        /// Entities are placed at the SAME index+generation as the wire value
        /// (via `Entity::bits`/`from_bits`) — SceneDB's replication model
        /// assumes entity handles are shared verbatim between peers (see the
        /// module doc's "Endianness is a non-concern" design tenet). If that
        /// slot is already occupied by a different local entity, the incoming
        /// delta is authoritative and the old occupant is despawned first.
        ///
        /// The receiver bounds how far a spawn may grow its entity table
        /// ([`crate::World::set_replication_slot_limit`]): an index past it fails with
        /// [`ErrorCode::SlotLimit`] before anything changes. There is no bound on the gap
        /// between indices, so a new receiver can take the state of a long-running sender in
        /// one delta.
        ///
        /// Spawning an entity whose archetype names a component type `schema`
        /// has no local (non-handshake) registration for fails with
        /// [`ErrorCode::InvalidData`] before anything changes — see [`RowOps`]. A `ComponentDelta`
        /// targeting a dead entity, or a field with no local `ops` (same
        /// handshake limitation), is silently skipped rather than erroring. A
        /// genuine decode failure (malformed bytes from an untrusted peer) is
        /// returned as `Err` before anything changes (see
        /// [`Replicable::replicate_check`]), without panicking.
        pub fn apply(&self, world: &mut crate::World, schema: &ReplicationRegistry) -> Result<(), ErrorCode>;
        /// Like [`Self::apply`]. `scratch` is accepted for API stability with
        /// earlier callers but is no longer needed internally: field decoding
        /// now goes straight from wire bytes to the field's own owned value via
        /// [`Replicable::replicate_decode`] (a `String`/`Vec<T>` is heap data
        /// either way; a `Pod` field decodes into a stack `MaybeUninit`, not a
        /// `Vec` at all) — there is no intermediate byte buffer left to reuse.
        /// `benches/replication_bench.rs`'s `delta_apply` group measures this
        /// directly: `apply` and `apply_with_scratch` are statistically
        /// indistinguishable at both 1k and 10k entities (see
        /// `benches/BASELINE.md`) — this isn't a theoretical claim.
        pub fn apply_with_scratch(&self, world: &mut crate::World, schema: &ReplicationRegistry, _scratch: &mut Vec<u8>) -> Result<(), ErrorCode>;
        /// Apply a Delta sent by `client`, which is not trusted: [`Self::apply`] is for a peer
        /// whose word is law, such as the server.
        ///
        /// Spawns and despawns are refused. A field is written only when `authority` gives the
        /// client the entity (or the field) and the schema leaves the field to the owner
        /// (`ClientAuthority`, `ClientToServer`), or when the entity is `Shared`. Returns how
        /// many changes were refused.
        pub fn apply_from_client(&self, world: &mut crate::World, schema: &ReplicationRegistry, authority: &AuthorityTable, client: ClientId) -> Result<u32, ErrorCode>;
        /// Cut this delta into parts whose [`to_bytes`](Self::to_bytes) is at most `max_bytes`,
        /// such as a transport's datagram size. Every part has this delta's frame numbers;
        /// applied in order (see [`DeltaApplicator`]) they do what the whole does. One entry
        /// larger than the budget goes alone in an oversized part: nothing is dropped.
        pub fn split(&self, max_bytes: usize) -> Vec<Delta>;
    }
}

/// Sparse component data for one entity within a Delta.
#[derive(Clone, Debug)]
pub struct ComponentDelta {
    pub entity: Entity,
    pub component_type: ComponentId,
    pub field_data: Vec<Vec<u8>>,
}

/// Accumulates all mutations to a World during a single simulate phase.
/// Reset at the SimulateB→Harvest phase boundary.
#[derive(Clone, Debug)]
pub struct ChangeTracker {
    #[doc(hidden)] pub spawned: Vec<Entity>,
    #[doc(hidden)] pub despawned: Vec<Entity>,
    #[doc(hidden)] pub component_changes: Vec<ComponentDelta>,
    /// Where each `(entity, component)` sits in `component_changes`.
    #[doc(hidden)] pub change_index: ahash::AHashMap<(Entity, ComponentId), usize>,
    /// `(entity, component_type)` pairs for a component that stopped
    /// existing on `entity` since the last drain -- `World::remove::<T>`
    /// (entity survives, just loses `T`) and `World::despawn` (every
    /// component the entity had, recorded once per `ComponentId` before the
    /// row disappears). Deliberately separate from `component_changes`:
    /// that list's entries are ambiguous on their own (`insert_inner` and
    /// `remove_inner` both record a `ComponentDelta` with the same
    /// zero-field-data shape -- see each call site), and folding "this was
    /// specifically a removal" into `Delta`'s replication wire format would
    /// mean touching a schema-driven, network-facing shape for a purely
    /// local, in-process signal. A consumer that wants "did this
    /// component's lifetime end" unambiguously (e.g. a subsystem that
    /// created external state per-component and needs to tear it down --
    /// see Pulsar-Native's `pulsar_world_registry::WorldComponentRegistration
    /// ::on_removed`) drains this instead of cross-referencing
    /// `component_changes` against current `World` state by hand.
    #[doc(hidden)] pub component_removals: Vec<(Entity, ComponentId)>,
    #[doc(hidden)] pub events: Vec<ReplicatedEvent>,
    #[doc(hidden)] pub frame: u64,
    /// Monotonic count of every mutation ever recorded (spawn, despawn, component
    /// write/insert/remove, event). Never reset by a drain, so a consumer that
    /// only wants "has the world changed since I last looked?" -- an idle-frame
    /// check, a panel refresh -- compares two values instead of draining.
    #[doc(hidden)] pub revision: u64,
    /// Whether what happened is kept until it is drained. Without it only
    /// [`Self::revision`] counts; see [`Self::counting`].
    #[doc(hidden)] pub history: bool,
}

impl ChangeTracker {
    /// A tracker that counts mutations and keeps none of them, so there is
    /// nothing to drain: for a world whose readers ask only whether it changed
    /// ([`Self::revision`]). A world written thousands of times a frame pays a
    /// list entry and a lookup for each write otherwise.
    pub fn counting() -> Self {
        Self { history: false, ..Self::new() }
    }

    /// Monotonic mutation counter; see the `revision` field.
    pub fn revision(&self) -> u64 {
        self.revision
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct ChangeTrackerReplicationFns via (crate::boundary::api().replication_changetracker);
    impl ChangeTracker {
        pub fn new() -> ChangeTracker;
        pub fn record_spawn(&mut self, entity: Entity);
        pub fn record_despawn(&mut self, entity: Entity);
        /// Records that `component_type` stopped existing on `entity` --
        /// see [`Self::component_removals`]'s doc for why this is a separate,
        /// unambiguous list rather than folded into [`Self::record_component_change`].
        pub fn record_component_removal(&mut self, entity: Entity, component_type: ComponentId);
        /// Drains every `(entity, component_type)` removal recorded since the
        /// last call -- a lightweight, purely local (non-replication) signal;
        /// unlike [`Self::drain`]/[`Self::drain_with_world`] this doesn't touch
        /// `spawned`/`despawned`/`component_changes`/`events` at all, so a
        /// caller only interested in removals doesn't have to drain (and
        /// discard) everything else too.
        pub fn drain_component_removals(&mut self) -> Vec<(Entity, ComponentId)>;
        pub fn record_component_change(&mut self, entity: Entity, component_type: ComponentId, field_index: u32, field_bytes: Vec<u8>);
        pub fn record_event(&mut self, event: ReplicatedEvent);
        pub fn drain(&mut self, _schema: &ReplicationSchema, _client: ClientId, _authority: &AuthorityTable) -> (Delta, Vec<ReplicatedEvent>);
        pub fn end_frame(&mut self);
        /// Like [`drain`](Self::drain) but encodes each spawned entity's
        /// *current* archetype (looked up in `world`) as its blob via
        /// [`encode_archetype_key`], so the resulting [`Delta`] can be fully
        /// reconstructed on a remote peer by [`Delta::apply`]. Plain `drain`
        /// cannot do this — it has no `World` access, so its blob is just a
        /// placeholder frame marker.
        pub fn drain_with_world(&mut self, world: &crate::World) -> Delta;
    }
}

/// Cheap-to-clone, interior-mutable handle to a [`ChangeTracker`] --
/// `World::attach_change_tracker` holds one of these exactly the way it
/// already holds a `GpuMirrorHandle` (via `attach_gpu_mirror`), so every
/// mutating call (`spawn`/`insert`/`remove`/`despawn`/`get_mut`) records
/// automatically once a tracker is attached, with no `_tracked`-suffixed
/// call needed anywhere -- the same "attach once, every write already
/// knows" shape the GPU mirror already uses, applied to change tracking.
///
/// Before this type, a caller had to remember, at every single mutating
/// call site, whether *this particular write* needed tracking and reach
/// for the `_tracked` spelling if so -- a plain `world.insert(e, v)` on
/// otherwise-tracked data compiled fine and silently produced no signal.
/// `SharedChangeTracker` moves that decision to one place (whether a
/// tracker is attached to the `World` at all), matching how the crate
/// already decided this exact question for GPU mirroring.
///
/// Existing `_tracked` methods (which take an explicit `&mut ChangeTracker`
/// parameter) are untouched by this -- they keep working exactly as they
/// always have, independent of whether a `SharedChangeTracker` happens to
/// also be attached. This type is purely additive: a second, opt-in way to
/// reach a `ChangeTracker`, not a replacement for the first.
#[derive(Clone)]
pub struct SharedChangeTracker(
    #[doc(hidden)] pub Arc<Mutex<ChangeTracker>>,
    /// Shared writes not yet folded into the tracker: one dirty bit per entity and component.
    #[doc(hidden)] pub Arc<crate::change_journal::StagedChanges>,
);

impl SharedChangeTracker {
    /// Wraps a [`ChangeTracker::counting`].
    pub fn counting() -> Self {
        Self::from_tracker(ChangeTracker::counting())
    }

    /// Record a shared write without the tracker's lock: mark it, and let the
    /// next [`Self::lock`] (every drain and `revision` takes it) fold the marks
    /// in. The caller has issued a `SeqCst` fence after storing the value.
    #[doc(hidden)]
    #[inline]
    pub fn record_shared(&self, entity: Entity, component: ComponentId) {
        if self.1.mark_dirty(component, entity) {
            return;
        }
        self.1.watch_coalesced(component);
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        if !self.1.mark_dirty(component, entity) {
            // Beyond what the dirty set tracks.
            self.lock().record_component_change(entity, component, 0, Vec::new());
        }
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct SharedChangeTrackerReplicationFns via (crate::boundary::api().replication_sharedchangetracker);
    impl SharedChangeTracker {
        /// Wraps a fresh, empty [`ChangeTracker`].
        pub fn new() -> SharedChangeTracker;
        /// Wraps an existing [`ChangeTracker`] (e.g. one already populated by
        /// some earlier `_tracked` calls, or with a non-zero `frame` counter
        /// restored from elsewhere).
        pub fn from_tracker(tracker: ChangeTracker) -> SharedChangeTracker;
        /// Drain this frame's accumulated changes into a [`Delta`] -- same
        /// contract as [`ChangeTracker::drain_with_world`], just callable
        /// through the shared handle without the caller needing its own
        /// exclusive `&mut ChangeTracker`.
        pub fn drain_with_world(&self, world: &crate::World) -> Delta;
        /// Drain this frame's accumulated changes -- same contract as
        /// [`ChangeTracker::drain`].
        pub fn drain(&self, schema: &ReplicationSchema, client: ClientId, authority: &AuthorityTable) -> (Delta, Vec<ReplicatedEvent>);
        /// Monotonic mutation counter; see [`ChangeTracker::revision`].
        pub fn revision(&self) -> u64;
        /// Same contract as [`ChangeTracker::end_frame`].
        pub fn end_frame(&self);
        /// Drains every removal recorded so far -- same contract as
        /// [`ChangeTracker::drain_component_removals`].
        pub fn drain_component_removals(&self) -> Vec<(Entity, ComponentId)>;
        /// Locks the underlying [`ChangeTracker`] for direct access -- e.g. to
        /// call [`ChangeTracker::record_event`], which `World`'s automatic
        /// recording has no occasion to call on its own (events are enqueued
        /// by application code, not inferred from a component write).
        ///
        /// # Panics
        /// Panics if the lock is poisoned (a prior holder panicked while
        /// holding it) -- the same failure mode every other `Mutex`/`RwLock`
        /// use in this crate accepts rather than silently continuing on
        /// possibly-inconsistent tracker state.
        pub fn lock(&self) -> std::sync::MutexGuard<'_, ChangeTracker>;
    }
}

impl Default for SharedChangeTracker {
    fn default() -> Self {
        Self::new()
    }
}

/// Bi-directional mapping between ECS [`Entity`] handles and `(cell_index,
/// row_token)` pairs in a set of [`SpatialCell`]s.
///
/// [`RelevanceSet::from_frustum`] resolves each hit `(cell_idx, row_token)`
/// to an `Entity` via a caller-supplied closure; this map is the obvious
/// off-the-shelf resolver for the common case where spatial rows and ECS
/// entities are kept in a stable 1:1 correspondence (see
/// [`RelevanceSet::from_frustum_mapped`]).
#[derive(Clone, Debug, Default)]
pub struct EntityCellMap {
    #[doc(hidden)] pub entity_to_cell: HashMap<Entity, (usize, u32)>,
    #[doc(hidden)] pub cell_to_entity: HashMap<(usize, u32), Entity>,
}

impl EntityCellMap {
    /// Number of entities currently mapped.
    pub fn len(&self) -> usize {
        self.entity_to_cell.len()
    }

    /// Returns true if the map has no entries.
    pub fn is_empty(&self) -> bool {
        self.entity_to_cell.is_empty()
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct EntityCellMapReplicationFns via (crate::boundary::api().replication_entitycellmap);
    impl EntityCellMap {
        pub fn new() -> EntityCellMap;
        /// Record that `entity` lives at `(cell_idx, row)`. Overwrites any prior
        /// mapping for `entity` and for the `(cell_idx, row)` slot, keeping both
        /// directions consistent.
        pub fn insert(&mut self, entity: Entity, cell_idx: usize, row: u32);
        /// Remove `entity` from the map, if present.
        pub fn remove(&mut self, entity: Entity);
        /// Resolve a `(cell_idx, row_token)` pair to its mapped entity.
        pub fn entity_at(&self, cell_idx: usize, row: u32) -> Option<Entity>;
        /// Resolve an entity to its `(cell_idx, row_token)` pair.
        pub fn cell_of(&self, entity: Entity) -> Option<(usize, u32)>;
    }
}

/// Per-connection filter, built each frame from spatial queries + conditions.
#[derive(Clone, Debug)]
pub struct RelevanceSet {
    #[doc(hidden)] pub relevant_entities: Vec<Entity>,
}

impl RelevanceSet {
    /// Build from a frustum query against spatial cells.
    ///
    /// For each spatial cell with visible rows, calls `resolve(cell_idx, row_token)`
    /// which should return `Some(entity)` for rows that map to an ECS entity.
    /// Uses `SpatialCell::query_frustum_in` internally — zero alloc after warm-up
    /// when using `Scratchpad` + `LivenessSnapshot`.
    pub fn from_frustum(
        cells: &[SpatialCell],
        frustum: &crate::spatial::Frustum,
        _liveness: &LivenessSnapshot,
        scratch: &mut crate::lease::Scratchpad,
        mut resolve: impl FnMut(usize, u32) -> Option<Entity>,
    ) -> Self {
        let mut set = Self::new();
        for (i, cell) in cells.iter().enumerate() {
            let len = cell.rows_in_use() as usize;
            if len == 0 {
                continue;
            }
            let (out, words) = scratch.get_u32_u64(len, len.div_ceil(64));
            let nw = LivenessSnapshot::capture_words(cell.liveness(), len as u32, words);
            let nh = cell.query_frustum_in(frustum, &words[..nw], out) as usize;
            for &token in &out[..nh.min(len)] {
                if token != crate::registry::NULL_ROW {
                    if let Some(entity) = resolve(i, token) {
                        set.relevant_entities.push(entity);
                    }
                }
            }
        }
        set
    }

    /// Number of entities in this relevance set.
    pub fn len(&self) -> usize {
        self.relevant_entities.len()
    }

    /// Returns true if the set is empty.
    pub fn is_empty(&self) -> bool {
        self.relevant_entities.is_empty()
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct RelevanceSetReplicationFns via (crate::boundary::api().replication_relevanceset);
    impl RelevanceSet {
        /// Build an empty relevance set.
        pub fn new() -> RelevanceSet;
        /// Convenience wrapper over [`Self::from_frustum`] that resolves each
        /// hit `(cell_idx, row_token)` through an [`EntityCellMap`] instead of a
        /// caller-supplied closure — the common case where spatial rows and ECS
        /// entities are kept in a stable 1:1 correspondence via `map`.
        pub fn from_frustum_mapped(cells: &[SpatialCell], frustum: &crate::spatial::Frustum, liveness: &LivenessSnapshot, scratch: &mut crate::lease::Scratchpad, map: &EntityCellMap) -> RelevanceSet;
        /// Add an entity that should always be relevant (local player, HUD, etc.).
        pub fn add_always_relevant(&mut self, entity: Entity);
        /// Add an entity to the relevance set.
        pub fn add(&mut self, entity: Entity);
        /// Check whether a single entity is in the relevance set.
        pub fn contains(&self, entity: Entity) -> bool;
        /// Filter a Delta to only the changes relevant to `client`.
        ///
        /// Applies two layers of filtering:
        /// 1. Entity allowlist — only entities in this set are considered.
        /// 2. Per-field condition check — each `ComponentDelta`'s component schema
        ///    is checked against `ReplicationCondition` using the `AuthorityTable`.
        ///    A field that fails is left empty (not sent); a component with
        ///    nothing left to send is dropped.
        pub fn filter<'a>(&self, delta: &'a Delta, authority: &AuthorityTable, schema_registry: &ReplicationRegistry, client: ClientId) -> DeltaView<'a>;
    }
}

impl Default for RelevanceSet {
    fn default() -> Self {
        Self::new()
    }
}

/// Borrowed sub-slices of a Delta, filtered by relevance + conditions.
#[derive(Clone, Debug)]
pub struct DeltaView<'a> {
    pub spawned: &'a [(Entity, Vec<u8>)],
    pub despawned: &'a [Entity],
    /// Borrowed from the Delta, or a copy with the fields this client may not see left empty.
    pub component_deltas: Vec<Cow<'a, ComponentDelta>>,
    pub events: Vec<&'a ReplicatedEvent>,
}


/// A batch of events destined for one connection, sent separately from Deltas.
/// The engine transports this as a distinct message type (reliable or
/// unreliable depending on each event's [`EventChannel`]).
#[derive(Clone, Debug)]
pub struct EventBatch {
    pub frame: u64,
    pub events: Vec<ReplicatedEvent>,
}

/// Tracks ownership for entities and per-field overrides.
#[derive(Clone, Debug)]
pub struct AuthorityTable {
    #[doc(hidden)] pub entity_owners: Vec<(Entity, Ownership)>,
    #[doc(hidden)] pub field_owners: Vec<(Entity, ComponentId, u32, Ownership)>,
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct AuthorityTableReplicationFns via (crate::boundary::api().replication_authoritytable);
    impl AuthorityTable {
        pub fn new() -> AuthorityTable;
        pub fn set_entity_owner(&mut self, entity: Entity, owner: Ownership);
        pub fn set_field_owner(&mut self, entity: Entity, component: ComponentId, field: u32, owner: Ownership);
        pub fn owner_of(&self, entity: Entity) -> Ownership;
        pub fn can_write(&self, entity: Entity, component: ComponentId, field: u32, client: ClientId) -> bool;
        /// Resolve conflicting writes from two deltas (Shared / multi-user editor).
        ///
        /// For each entity+component in both deltas, the field values from the
        /// delta whose client has the higher `ClientId` are kept. Tiebreak is
        /// deterministic: higher `ClientId` wins. Spawns and despawns from both
        /// deltas are merged (deduplicated by Entity).
        pub fn resolve_conflict(_authority: &AuthorityTable, a: &Delta, client_a: ClientId, b: &Delta, client_b: ClientId) -> Delta;
    }
}

impl Default for AuthorityTable {
    fn default() -> Self {
        Self::new()
    }
}

/// A point-in-time capture of a world state at a specific frame.
/// Used as the basis for client correction in the reconciler.
#[derive(Clone, Debug)]
pub struct Snapshot {
    pub frame: u64,
    pub entities: Vec<EntitySnapshot>,
    /// Rows captured from [`SpatialCell`]s via [`Snapshot::capture_cells`].
    /// Empty for an archetype-`World` snapshot ([`Snapshot::capture_full`]/
    /// [`Snapshot::capture_relevant`]) — the two capture paths are
    /// independent and can be combined on one `Snapshot` when a scene mixes
    /// ECS entities and standalone spatial cells.
    pub cell_rows: Vec<CellRowSnapshot>,
}

/// A single entity's component data within a snapshot.
/// Each component's field data is encoded per its [`ReplicationEncoding`].
#[derive(Clone, Debug)]
pub struct EntitySnapshot {
    pub entity: Entity,
    pub components: Vec<(ComponentId, Vec<Vec<u8>>)>,
}

/// A single [`SpatialCell`] row's component data within a snapshot, captured
/// by [`Snapshot::capture_cells`]. Rows aren't ECS entities, so — unlike
/// [`EntitySnapshot`] — identity is just positional: `cell_index` plus this
/// entry's position among the cell's other captured rows (live-row order at
/// capture time).
#[derive(Clone, Debug)]
pub struct CellRowSnapshot {
    pub cell_index: usize,
    pub components: Vec<(ComponentId, Vec<Vec<u8>>)>,
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct SnapshotReplicationFns via (crate::boundary::api().replication_snapshot);
    impl Snapshot {
        /// Capture the full world state at `frame`.
        ///
        /// Walks every archetype, every entity, and encodes every component's
        /// field data using the schema registry. Returns a complete snapshot
        /// suitable for initial replication or full state recovery.
        pub fn capture_full(world: &crate::World, schema: &ReplicationRegistry, frame: u64) -> Snapshot;
        /// Capture only entities relevant to a specific client.
        /// Avoids serializing off-relevance entities — an optimization for
        /// initial spawn or recovery from packet loss.
        pub fn capture_relevant(world: &crate::World, schema: &ReplicationRegistry, relevance: &RelevanceSet, frame: u64) -> Snapshot;
        /// Restore a snapshot captured by [`Self::capture_full`]/
        /// [`Self::capture_relevant`] into a `World` — the ECS counterpart to
        /// [`Self::restore_to_cells`], and the actual recovery mechanism for a
        /// client that has fallen behind: a `Delta` only carries ONE frame's
        /// changes, so missing even one in a sequence (a dropped/late packet
        /// with no reliable-ordered retransmission — see the module's "SceneDB
        /// does NOT own transport" tenet) leaves no way to reconstruct the
        /// missing state from later `Delta`s alone. A fresh full or
        /// relevance-filtered `Snapshot` re-establishes a known-good baseline
        /// to resume applying `Delta`s from.
        ///
        /// Entities are (re)spawned at their exact snapshot `Entity` (index +
        /// generation) via [`crate::World`]'s replicated-spawn path — see
        /// [`Delta::apply`]'s doc for why entity handles are assumed shared
        /// verbatim between peers. A component this `schema` has no local
        /// registration for is silently skipped (the same handshake limitation
        /// [`RowOps`] documents); a malformed field's bytes are propagated as
        /// `Err` rather than silently ignored, since — unlike a `Delta` arriving
        /// mid-stream — a corrupt snapshot leaves the caller no better fallback
        /// to keep going with.
        pub fn restore_to_world(&self, world: &mut crate::World, schema: &ReplicationRegistry) -> Result<(), ErrorCode>;
        /// Capture all live rows from a set of [`SpatialCell`]s.
        ///
        /// For each cell, for each of `schema`'s registered component types that
        /// the cell exposes as a raw Pod column (`CellStorage::column_raw_bytes`
        /// — i.e. columns registered via `register_token_column`/`from_cell_type`,
        /// such as `SpatialCell::with_transform`'s transform/instance-info
        /// columns), encodes that row's bytes per schema field, indexed by
        /// `field.field_index` (matching [`Delta::apply`]'s convention so
        /// [`Self::restore_to_cells`] can invert this losslessly for Pod-style
        /// fields). Dead rows are skipped.
        pub fn capture_cells(cells: &[SpatialCell], schema: &ReplicationRegistry, frame: u64) -> Snapshot;
        /// Restore a snapshot captured by [`Self::capture_cells`] into a set of
        /// [`SpatialCell`]s. Allocates one fresh handle per captured row (in
        /// capture order — the snapshot doesn't carry original handle bits,
        /// since a row's identity is transient across cell compaction anyway)
        /// and writes each component's bytes back, packing fields sequentially
        /// by byte offset like [`Delta::apply`].
        ///
        /// Returns [`ErrorCode::InvalidData`] if a row names a `cell_index`
        /// outside `cells`, or if a cell is full and can't allocate.
        ///
        /// # Safety-adjacent caveat
        ///
        /// Like `Delta::apply`, this writes raw bytes into Pod columns — sound
        /// only for the Pod-like column types `SpatialCell`'s token-registered
        /// columns actually hold (`[f32; 16]`, `InstanceInfo`, plain `f32`
        /// bounds, etc.).
        pub fn restore_to_cells(&self, cells: &mut [SpatialCell], schema: &ReplicationRegistry) -> Result<(), ErrorCode>;
        /// Serialize for transport. All values little-endian:
        ///
        /// `frame: u64`
        /// `entity_count: u32`, each: `entity: u64`, components
        /// `cell_row_count: u32`, each: `cell_index: u64`, components
        ///
        /// where components are `count: u32`, each: `component_type: u32`,
        /// `field_count: u32`, each: `len: u32`, `bytes[len]`.
        pub fn to_bytes(&self) -> Vec<u8>;
        /// Read [`to_bytes`](Self::to_bytes). `None` if the input is truncated.
        pub fn from_bytes(bytes: &[u8]) -> Option<Snapshot>;
    }
}

impl EventBatch {
    /// The bytes of a [`Delta`] that carries only these events (see [`Delta::to_bytes`]).
    pub fn to_bytes(&self) -> Vec<u8> {
        Delta {
            frame: self.frame,
            base_frame: self.frame.wrapping_sub(1),
            spawned: Vec::new(),
            despawned: Vec::new(),
            component_deltas: Vec::new(),
            events: self.events.clone(),
        }
        .to_bytes()
    }

    /// Read [`to_bytes`](Self::to_bytes). `None` if the input is truncated, malformed, or
    /// carries state.
    pub fn from_bytes(bytes: &[u8]) -> Option<EventBatch> {
        let delta = Delta::from_bytes(bytes)?;
        let only_events = delta.spawned.is_empty()
            && delta.despawned.is_empty()
            && delta.component_deltas.is_empty();
        only_events.then_some(EventBatch { frame: delta.frame, events: delta.events })
    }
}

/// What a [`DeltaApplicator`] did with a delta.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Applied {
    /// It is in the world.
    Applied,
    /// Older than what the world holds: ignored.
    Stale,
    /// Frames before it were lost. Nothing was applied: restore a [`Snapshot`].
    Missed,
}

/// The receiver's frame-order guard over [`Delta::apply`].
///
/// It expects a delta for every frame, empty ones included. Parts of one frame
/// ([`Delta::split`]) carry the same frame and are all applied; a lost or reordered part is
/// not detected, so send parts over an ordered, reliable stream.
#[derive(Clone, Copy, Debug, Default)]
pub struct DeltaApplicator {
    frame: Option<u64>,
}

impl DeltaApplicator {
    /// The newest frame applied or restored.
    pub fn frame(&self) -> Option<u64> {
        self.frame
    }

    pub fn apply(&mut self, delta: &Delta, world: &mut crate::World, schema: &ReplicationRegistry) -> Result<Applied, ErrorCode> {
        if let Some(frame) = self.frame {
            if delta.frame < frame {
                return Ok(Applied::Stale);
            }
            if delta.base_frame > frame && delta.frame != frame {
                return Ok(Applied::Missed);
            }
        }
        delta.apply(world, schema)?;
        self.frame = Some(delta.frame);
        Ok(Applied::Applied)
    }

    /// Restore `snapshot` and go on from its frame. Entities the snapshot does not have are
    /// left as they are: restore into an empty world to drop them.
    pub fn restore(&mut self, snapshot: &Snapshot, world: &mut crate::World, schema: &ReplicationRegistry) -> Result<(), ErrorCode> {
        snapshot.restore_to_world(world, schema)?;
        self.frame = Some(snapshot.frame);
        Ok(())
    }
}

/// A predicted local write to be replayed after server correction.
#[derive(Clone, Debug)]
pub struct ClientInput {
    pub frame: u64,
    pub entity: Entity,
    pub component: ComponentId,
    pub field_data: Vec<(u32, Vec<u8>)>,
}

/// Client-side prediction reconciler.
///
/// Maintains a history ring buffer of server snapshots and a queue of
/// unacknowledged local inputs. When a server delta arrives,
/// [`reconcile`](Self::reconcile) applies it, rolls back to the matching
/// server snapshot, and replays pending local inputs on top.
#[derive(Clone, Debug)]
pub struct Reconciler {
    #[doc(hidden)] pub snapshots: Vec<Snapshot>,
    #[doc(hidden)] pub pending_inputs: Vec<ClientInput>,
    #[doc(hidden)] pub server_frame: u64,
    #[doc(hidden)] pub local_frame: u64,
}

impl Reconciler {
    pub fn pending_inputs(&self) -> &[ClientInput] {
        &self.pending_inputs
    }

    /// The most recent server frame the reconciler knows about.
    pub fn server_frame(&self) -> u64 {
        self.server_frame
    }

    /// The most recent local frame with pending inputs.
    pub fn local_frame(&self) -> u64 {
        self.local_frame
    }

    /// Apply a server delta and reconcile pending inputs on top.
    ///
    /// Steps:
    /// 1. Discard acknowledged inputs (frame <= delta.base_frame).
    /// 2. Discard snapshots older than delta.base_frame.
    /// 3. Call `replay(world, input)` for each remaining pending input
    ///    in frame order, re-applying predicted local writes on top of
    ///    the now-corrected world.
    ///
    /// # Usage
    ///
    /// The caller must apply `server_delta` to `world` *before* calling
    /// this method. The reconciler only handles replay of pending inputs:
    ///
    /// ```ignore
    /// apply_delta_to_world(&server_delta, &mut world, &schema);
    /// reconciler.reconcile(&server_delta, &mut world, |w, input| {
    ///     // write input.field_data back to w[input.entity][input.component]
    /// });
    /// ```
    pub fn reconcile(
        &mut self,
        server_delta: &Delta,
        world: &mut crate::World,
        mut replay: impl FnMut(&mut crate::World, &ClientInput),
    ) {
        let base = server_delta.base_frame;
        self.clear_before(base);

        // Re-play pending inputs in frame order.
        let to_replay: Vec<ClientInput> = self.pending_inputs.clone();
        for input in &to_replay {
            replay(world, input);
        }
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct ReconcilerReplicationFns via (crate::boundary::api().replication_reconciler);
    impl Reconciler {
        pub fn new() -> Reconciler;
        /// Push a server snapshot into the history ring buffer.
        /// Drops the oldest snapshot if the buffer exceeds 64 entries.
        pub fn push_snapshot(&mut self, snapshot: Snapshot);
        /// Record a local predicted write before the server responds.
        pub fn push_input(&mut self, input: ClientInput);
        /// Forget inputs and snapshots older than `frame`.
        pub fn clear_before(&mut self, frame: u64);
    }
}

impl Default for Reconciler {
    fn default() -> Self {
        Self::new()
    }
}

/// Non-GPU witness for the simulate phase. Always available (no `gpu`
/// feature required) — the counterpart to `phase::SimulateWitness`,
/// for callers that drive their own frame loop without the GPU-resident
/// scene store and its compile-time phase machine.
///
/// Holding this witness carries no compile-time ordering guarantee (unlike
/// `gpu::phase`'s sealed, consuming witness chain) — it exists purely to
/// give [`ChangeTracker::drain_with_world`] + [`ChangeTracker::end_frame`]
/// a named call site that mirrors the GPU path's `SimulateWitness::run_tracked`.
pub struct CpuSimulateWitness;

impl CpuSimulateWitness {
    pub fn new() -> Self {
        Self
    }

    /// Run a simulate phase with change tracking.
    ///
    /// Runs `systems` (which mutates `world` and records changes into
    /// `tracker`), then drains the tracker at the Simulate→Harvest boundary
    /// via [`ChangeTracker::drain_with_world`] (so spawns carry a real
    /// archetype-key blob — see [`encode_archetype_key`]) and advances the
    /// tracker's frame counter. Returns the resulting [`Delta`].
    pub fn run_tracked<F>(&self, world: &mut crate::World, tracker: &mut ChangeTracker, systems: F) -> Delta
    where
        F: FnOnce(&mut crate::World, &mut ChangeTracker),
    {
        systems(world, tracker);
        let delta = tracker.drain_with_world(world);
        tracker.end_frame();
        delta
    }
}

impl Default for CpuSimulateWitness {
    fn default() -> Self {
        Self::new()
    }
}

#[doc(hidden)]  const _: () = assert!(
    cfg!(target_endian = "little"),
    "SceneDB replication requires a little-endian target"
);

#[doc(hidden)]  const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<ReplicationRegistry>();
    assert_send_sync::<ReplicationSchema>();
    assert_send_sync::<FieldDescriptor>();
    assert_send_sync::<Delta>();
    assert_send_sync::<ChangeTracker>();
    assert_send_sync::<AuthorityTable>();
    assert_send_sync::<RelevanceSet>();
    assert_send_sync::<Reconciler>();
    assert_send_sync::<EntityCellMap>();
};

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct ReplicationUnsafeFns via (crate::boundary::api().replication_unsafe);
    unsafe free {
        /// Encode a Pod field directly into a byte slice — the zero-copy
        /// counterpart to [`encode_field_value`]'s `Pod`/`Serialized`/`GpuHandle`
        /// branch, which allocates into (and may reallocate/grow) a `Vec<u8>`. For
        /// hot paths that already own a destination buffer — e.g. assembling a
        /// network packet, or [`ChangeTracker`]'s per-field scratch — this memcpy's
        /// straight in with no intermediate allocation.
        ///
        /// Returns the number of bytes written (always `value_bytes.len()`).
        ///
        /// # Safety
        /// `buf` must be at least `value_bytes.len()` bytes.
        pub unsafe fn encode_pod_raw(value_bytes: &[u8], buf: &mut [u8]) -> usize;
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct ReplicationFreeFns via (crate::boundary::api().replication_free);
    free {
        /// Encode a field value according to its encoding mode into `buf`.
        pub fn encode_field_value(encoding: &ReplicationEncoding, value_bytes: &[u8], buf: &mut Vec<u8>) -> ErrorCode;
        /// Decode a field value from `data` according to its encoding mode into `value_bytes`.
        pub fn decode_field_value(encoding: &ReplicationEncoding, data: &[u8], value_bytes: &mut [u8]) -> ErrorCode;
        /// Serialize a set of component ids as an archetype-key blob (wire format:
        /// `count: u32` then `count` × `component_id: u32`, little-endian). Used to
        /// fill [`Delta::spawned`]'s per-entity blob (see
        /// [`ChangeTracker::drain_with_world`]) so [`Delta::apply`] can reconstruct
        /// the spawning entity's exact archetype on a remote peer.
        pub fn encode_archetype_key(ids: &[ComponentId]) -> Vec<u8>;
        /// Inverse of [`encode_archetype_key`]. Returns `None` if `bytes` is
        /// truncated, malformed, or simply isn't an archetype-key blob (e.g. the
        /// placeholder frame-number blob the plain [`ChangeTracker::drain`]
        /// produces) — callers should treat that as "unknown archetype" and fall
        /// back to the empty archetype.
        pub fn decode_archetype_key(bytes: &[u8]) -> Option<Vec<ComponentId>>;
        /// Returns `true` if `client` passes the replication condition given the
        /// entity's ownership.
        pub fn condition_passes(condition: &ReplicationCondition, owner: &Ownership, client: &ClientId) -> bool;
        /// Check whether an event may be sent from `sender` to `recipient` based on
        /// the event field's declared direction (encoded in the field's
        /// [`ReplicationCondition`] within the schema).
        ///
        /// The caller must look up the field's condition from the schema and pass it
        /// here. Invalid events (e.g. a client trying to multicast) return `false`
        /// and should be silently dropped.
        ///
        /// # Panics
        ///
        /// Panics if `direction` is not one of the three RPC direction conditions
        /// (`ClientToServer`, `ServerToClient`, `Multicast`).
        pub fn can_send_event(direction: &ReplicationCondition, sender: ClientId, recipient: ClientId) -> bool;
        /// Extract events from a filtered `DeltaView` into an `EventBatch`, applying
        /// direction enforcement. Returns `None` if no events pass the filter.
        ///
        /// The `schema_registry` is used to look up each event field's
        /// `ReplicationCondition` to determine direction. Events whose direction
        /// rejects `(sender, recipient)` are silently dropped.
        pub fn events_to_batch(view: &DeltaView, frame: u64, schema_registry: &ReplicationRegistry, sender: ClientId, recipient: ClientId) -> Option<EventBatch>;
        /// The state in a view as [`Delta::from_bytes`] reads it, for one client. Events are
        /// left out: they go in an [`EventBatch`] ([`events_to_batch`]), which enforces their
        /// direction.
        pub fn view_to_bytes(view: &DeltaView, frame: u64, base_frame: u64) -> Vec<u8>;
    }
}
