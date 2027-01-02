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

#[allow(unused_imports)]
pub use pulsar_scenedb::replication::*;
#[allow(unused_imports)]
use crate::imps::*;
use std::borrow::Cow;
use crate::cells::Number;
use crate::archetype::ArchetypeKey;
use crate::component::ComponentId;
use crate::entity::FREE_ROW;
use crate::entity::Entity;
use crate::snapshot::LivenessSnapshot;
use crate::spatial::{Aabb, SpatialCell};
use std::collections::HashMap;
use std::mem;
use std::sync::{Arc, Mutex};

// ── Error reporting ────────────────────────────────────────────────────────



// ── Client identity ────────────────────────────────────────────────────────



// ── Encoding ───────────────────────────────────────────────────────────────



// ── Conditions ─────────────────────────────────────────────────────────────



// ── Event channel ──────────────────────────────────────────────────────────





// ── Ownership ──────────────────────────────────────────────────────────────



// ── Replicable ───────────────────────────────────────────────────────────────





// NOTE: no separate `impl Replicable for [f32; N]` (N = 2, 3, 4) needed
// anymore. This used to require its own concrete, LE-explicit impls
// (`to_le_bytes`/`from_le_bytes`) because `[f32; 3]`/etc. weren't `Pod` —
// only `[f32; 16]` had a one-off `Pod` impl (the C5 mat4-transform special
// case), so the blanket `impl<T: Pod> Replicable for T` above didn't reach
// the smaller, equally common `[f32; 3]` position/color shape. `page.rs`'s
// blanket `impl<T: Pod, const N: usize> Pod for [T; N]` now covers every
// fixed-size array of a `Pod` element, `[f32; 2/3/4]` included, so they get
// `Replicable` for free through the `T: Pod` blanket like every other `Pod`
// type already does — same native-endian raw-byte encoding the rest of this
// blanket impl already uses (a de facto no-op change on every real
// deployment target here, all little-endian; see that impl's own doc).







// NOTE: no blanket `impl<T: Replicable> Replicable for Box<T>` — `Box` is a
// `#[fundamental]` type, so the compiler must treat it as potentially
// overlapping with the `T: Pod` blanket impl above (a downstream crate could
// legally write `unsafe impl Pod for Box<TheirLocalType>` precisely because
// `Box` is fundamental), and rustc rejects the two blanket impls as
// conflicting even though no such impl actually exists. If you need a boxed
// field, implement `Replicable` directly for your concrete `Box<YourType>`
// (a single non-blanket impl, which does not hit this rule) — it's just
// `(**self).replicate_encode(buf)` / `Box::new(YourType::replicate_decode(bytes)?)`.

// ── Schema ─────────────────────────────────────────────────────────────────











// ── Schema builder ─────────────────────────────────────────────────────────





// ── Registry ───────────────────────────────────────────────────────────────



pub(crate) trait ReplicationRegistryReplicationImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_new() -> Self;
    #[allow(dead_code, clippy::all)]
    fn row_ops(&self, cid: ComponentId) -> Option<&RowOps>;
    #[allow(dead_code, clippy::all)]
    fn imp_handshake_message(&self) -> Vec<u8>;
    #[allow(dead_code, clippy::all)]
    fn imp_from_handshake(bytes: &[u8]) -> Result<Self, ErrorCode>;
    #[allow(dead_code, clippy::all)]
    fn imp_schema(&self, cid: ComponentId) -> Option<&ReplicationSchema>;
}

impl ReplicationRegistryReplicationImpl for ReplicationRegistry {
     fn imp_new() -> Self {
        Self {
            schemas: HashMap::new(),
        }
    }

    /// Local-only row constructors for a registered component type (see
    /// [`RowOps`]). `None` if `cid` isn't registered or was learned only
    /// from a remote handshake.
     fn row_ops(&self, cid: ComponentId) -> Option<&RowOps> {
        self.schemas.get(&cid)?.row_ops.as_ref()
    }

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
     fn imp_handshake_message(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&(self.schemas.len() as u32).to_le_bytes());
        for schema in self.schemas.values() {
            buf.extend_from_slice(&schema.component_type.0.to_le_bytes());
            buf.extend_from_slice(&(schema.fields.len() as u32).to_le_bytes());
            for field in &schema.fields {
                buf.extend_from_slice(&field.field_index.to_le_bytes());
                buf.push(encoding_to_u8(&field.encoding));
                buf.push(condition_to_u8(&field.condition));
                buf.push(event_channel_to_u8(&field.event_channel));
            }
        }
        buf
    }

    /// Deserialize a handshake message produced by a remote peer.
     fn imp_from_handshake(bytes: &[u8]) -> Result<Self, ErrorCode> {
        let mut ofs = 0;
        if ofs + 4 > bytes.len() {
            return Err(ErrorCode::InvalidData);
        }
        let schema_count = u32::from_le_bytes([bytes[ofs], bytes[ofs + 1], bytes[ofs + 2], bytes[ofs + 3]]);
        ofs += 4;
        let mut schemas = HashMap::new();
        for _ in 0..schema_count {
            if ofs + 8 > bytes.len() {
                return Err(ErrorCode::InvalidData);
            }
            let component_type = ComponentId(u32::from_le_bytes([
                bytes[ofs], bytes[ofs + 1], bytes[ofs + 2], bytes[ofs + 3],
            ]));
            ofs += 4;
            let field_count = u32::from_le_bytes([
                bytes[ofs], bytes[ofs + 1], bytes[ofs + 2], bytes[ofs + 3],
            ]);
            ofs += 4;
            // See the identical cap in `Delta::from_bytes` — `field_count`
            // is an attacker-controlled `u32` read straight off the wire;
            // capping the pre-allocation at the bytes actually remaining
            // stops a tiny malicious handshake claiming billions of fields
            // from triggering an oversized allocation before the length
            // check below ever runs.
            let mut fields = Vec::with_capacity((field_count as usize).min(bytes.len().saturating_sub(ofs)));
            for _ in 0..field_count {
                // Each field is exactly 7 bytes on the wire: field_index
                // (4) + encoding (1) + condition (1) + event_channel (1).
                // This used to check for 10, which rejected otherwise
                // well-formed handshakes whenever the last field landed
                // exactly at the buffer's end (found by
                // `handshake_round_trip_random_schemas`'s fuzzing).
                if ofs + 7 > bytes.len() {
                    return Err(ErrorCode::InvalidData);
                }
                let field_index = u32::from_le_bytes([
                    bytes[ofs], bytes[ofs + 1], bytes[ofs + 2], bytes[ofs + 3],
                ]);
                ofs += 4;
                let encoding = u8_from_encoding(bytes[ofs])?;
                ofs += 1;
                let condition = u8_from_condition(bytes[ofs])?;
                ofs += 1;
                let event_channel = u8_from_event_channel(bytes[ofs])?;
                ofs += 1;
                fields.push(FieldDescriptor {
                    field_index,
                    encoding,
                    condition,
                    event_channel,
                    // Wire bytes never carry Rust types/closures — see
                    // `FieldOps`'s doc.
                    ops: None,
                    value: None,
                });
            }
            schemas.insert(
                component_type,
                ReplicationSchema {
                    component_type,
                    fields,
                    // Wire bytes never carry Rust types — see `RowOps`'s doc.
                    row_ops: None,
                },
            );
        }
        Ok(Self { schemas })
    }

     fn imp_schema(&self, cid: ComponentId) -> Option<&ReplicationSchema> {
        self.schemas.get(&cid)
    }

}

pub(crate) const API_REPLICATION_REPLICATIONREGISTRY: pulsar_scenedb::replication::ReplicationRegistryReplicationFns = pulsar_scenedb::replication::ReplicationRegistryReplicationFns {
    new: <ReplicationRegistry as ReplicationRegistryReplicationImpl>::imp_new,
    handshake_message: <ReplicationRegistry as ReplicationRegistryReplicationImpl>::imp_handshake_message,
    from_handshake: <ReplicationRegistry as ReplicationRegistryReplicationImpl>::imp_from_handshake,
    schema: <ReplicationRegistry as ReplicationRegistryReplicationImpl>::imp_schema,
};




// ── Encoding helpers ───────────────────────────────────────────────────────

fn encoding_to_u8(enc: &ReplicationEncoding) -> u8 {
    match enc {
        ReplicationEncoding::Pod => 0,
        ReplicationEncoding::Serialized => 1,
        ReplicationEncoding::GpuHandle => 2,
        ReplicationEncoding::Quantized(_) => 3,
        ReplicationEncoding::Event => 4,
        ReplicationEncoding::Opaque { .. } => 5,
        ReplicationEncoding::Position { .. } => 6,
    }
}

fn u8_from_encoding(v: u8) -> Result<ReplicationEncoding, ErrorCode> {
    match v {
        0 => Ok(ReplicationEncoding::Pod),
        1 => Ok(ReplicationEncoding::Serialized),
        2 => Ok(ReplicationEncoding::GpuHandle),
        // The step stays local, like the closures below: `WorldSchema::fingerprint` tells whether both peers
        // have the same.
        3 => Ok(ReplicationEncoding::Quantized(Number::steps(f64::NAN))),
        6 => Ok(ReplicationEncoding::Position { step: f64::NAN }),
        4 => Ok(ReplicationEncoding::Event),
        // Opaque fn pointers cannot be serialized over the wire.
        // The handshake only communicates *that* a field is Opaque;
        // the actual encode/decode closures must be configured locally
        // on each peer via the schema registration API.
        5 => Ok(ReplicationEncoding::Opaque {
            encode_size: |_| 0,
            encode: |_, _| ErrorCode::InvalidData,
            decode: |_, _| ErrorCode::InvalidData,
        }),
        _ => Err(ErrorCode::InvalidData),
    }
}

fn condition_to_u8(c: &ReplicationCondition) -> u8 {
    match c {
        ReplicationCondition::Always => 0,
        ReplicationCondition::OwnerOnly => 1,
        ReplicationCondition::SkipOwner => 2,
        ReplicationCondition::SimulatedOnly => 3,
        ReplicationCondition::AutonomousOnly => 4,
        ReplicationCondition::InitialOnly => 5,
        ReplicationCondition::ServerAuthority => 6,
        ReplicationCondition::ClientAuthority => 7,
        ReplicationCondition::ServerToClient => 8,
        ReplicationCondition::ClientToServer => 9,
        ReplicationCondition::Multicast => 10,
    }
}

fn u8_from_condition(v: u8) -> Result<ReplicationCondition, ErrorCode> {
    match v {
        0 => Ok(ReplicationCondition::Always),
        1 => Ok(ReplicationCondition::OwnerOnly),
        2 => Ok(ReplicationCondition::SkipOwner),
        3 => Ok(ReplicationCondition::SimulatedOnly),
        4 => Ok(ReplicationCondition::AutonomousOnly),
        5 => Ok(ReplicationCondition::InitialOnly),
        6 => Ok(ReplicationCondition::ServerAuthority),
        7 => Ok(ReplicationCondition::ClientAuthority),
        8 => Ok(ReplicationCondition::ServerToClient),
        9 => Ok(ReplicationCondition::ClientToServer),
        10 => Ok(ReplicationCondition::Multicast),
        _ => Err(ErrorCode::InvalidData),
    }
}

fn event_channel_to_u8(ch: &Option<EventChannel>) -> u8 {
    match ch {
        None => 0,
        Some(EventChannel::ReliableOrdered) => 1,
        Some(EventChannel::Unreliable) => 2,
    }
}

fn u8_from_event_channel(v: u8) -> Result<Option<EventChannel>, ErrorCode> {
    match v {
        0 => Ok(None),
        1 => Ok(Some(EventChannel::ReliableOrdered)),
        2 => Ok(Some(EventChannel::Unreliable)),
        _ => Err(ErrorCode::InvalidData),
    }
}

/// Encode a field value according to its encoding mode into `buf`.
pub fn encode_field_value(encoding: &ReplicationEncoding, value_bytes: &[u8], buf: &mut Vec<u8>) -> ErrorCode {
    match encoding {
        ReplicationEncoding::Pod
        | ReplicationEncoding::Serialized
        | ReplicationEncoding::GpuHandle
        | ReplicationEncoding::Quantized(_)
        | ReplicationEncoding::Position { .. } => {
            buf.extend_from_slice(value_bytes);
            ErrorCode::Ok
        }
        ReplicationEncoding::Event => ErrorCode::Ok,
        ReplicationEncoding::Opaque { encode_size, encode, .. } => {
            let ptr = value_bytes.as_ptr() as *const ();
            let needed = encode_size(ptr);
            let start = buf.len();
            buf.resize(start + needed, 0);
            encode(ptr, &mut buf[start..])
        }
    }
}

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
pub unsafe fn encode_pod_raw(value_bytes: &[u8], buf: &mut [u8]) -> usize {
    debug_assert!(buf.len() >= value_bytes.len(), "encode_pod_raw: buf too small");
    std::ptr::copy_nonoverlapping(value_bytes.as_ptr(), buf.as_mut_ptr(), value_bytes.len());
    value_bytes.len()
}

/// Decode a field value from `data` according to its encoding mode into `value_bytes`.
pub fn decode_field_value(encoding: &ReplicationEncoding, data: &[u8], value_bytes: &mut [u8]) -> ErrorCode {
    match encoding {
        ReplicationEncoding::Pod
        | ReplicationEncoding::Serialized
        | ReplicationEncoding::GpuHandle
        | ReplicationEncoding::Quantized(_)
        | ReplicationEncoding::Position { .. } => {
            if data.len() < value_bytes.len() {
                return ErrorCode::BufferTooSmall { needed: value_bytes.len() };
            }
            value_bytes.copy_from_slice(&data[..value_bytes.len()]);
            ErrorCode::Ok
        }
        ReplicationEncoding::Event => ErrorCode::Ok,
        ReplicationEncoding::Opaque { decode, .. } => {
            let dst = value_bytes.as_mut_ptr() as *mut ();
            decode(data, dst)
        }
    }
}

/// Serialize a set of component ids as an archetype-key blob (wire format:
/// `count: u32` then `count` × `component_id: u32`, little-endian). Used to
/// fill [`Delta::spawned`]'s per-entity blob (see
/// [`ChangeTracker::drain_with_world`]) so [`Delta::apply`] can reconstruct
/// the spawning entity's exact archetype on a remote peer.
pub fn encode_archetype_key(ids: &[ComponentId]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(4 + ids.len() * 4);
    buf.extend_from_slice(&(ids.len() as u32).to_le_bytes());
    for id in ids {
        buf.extend_from_slice(&id.0.to_le_bytes());
    }
    buf
}

/// Inverse of [`encode_archetype_key`]. Returns `None` if `bytes` is
/// truncated, malformed, or simply isn't an archetype-key blob (e.g. the
/// placeholder frame-number blob the plain [`ChangeTracker::drain`]
/// produces) — callers should treat that as "unknown archetype" and fall
/// back to the empty archetype.
pub fn decode_archetype_key(bytes: &[u8]) -> Option<Vec<ComponentId>> {
    if bytes.len() < 4 {
        return None;
    }
    let count = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    // Not `4 + count * 4`: the count is off the wire and could overflow.
    if !(bytes.len() - 4).is_multiple_of(4) || count != (bytes.len() - 4) / 4 {
        return None;
    }
    let mut ids = Vec::with_capacity(count);
    for i in 0..count {
        let ofs = 4 + i * 4;
        ids.push(ComponentId(u32::from_le_bytes([
            bytes[ofs], bytes[ofs + 1], bytes[ofs + 2], bytes[ofs + 3],
        ])));
    }
    Some(ids)
}

// ── Delta ──────────────────────────────────────────────────────────────────

pub(crate) trait DeltaReplicationImpl: Sized {
    fn imp_read_values(&mut self, world: &crate::World, schema: &ReplicationRegistry);
    #[allow(dead_code, clippy::all)]
    fn imp_to_bytes(&self) -> Vec<u8>;
    #[allow(dead_code, clippy::all)]
    fn imp_from_bytes(bytes: &[u8]) -> Option<Self>;
    #[allow(dead_code, clippy::all)]
    fn imp_apply(&self, world: &mut crate::World, schema: &ReplicationRegistry) -> Result<(), ErrorCode>;
    #[allow(dead_code, clippy::all)]
    fn imp_apply_with_scratch(&self, world: &mut crate::World, schema: &ReplicationRegistry, _scratch: &mut Vec<u8>) -> Result<(), ErrorCode>;
    #[allow(dead_code, clippy::all)]
    fn imp_apply_from_client(
        &self,
        world: &mut crate::World,
        schema: &ReplicationRegistry,
        authority: &AuthorityTable,
        client: ClientId,
    ) -> Result<u32, ErrorCode>;
    #[allow(dead_code, clippy::all)]
    fn imp_split(&self, max_bytes: usize) -> Vec<Delta>;
}

impl DeltaReplicationImpl for Delta {
    fn imp_read_values(&mut self, world: &crate::World, schema: &ReplicationRegistry) {
        for delta in &mut self.component_deltas {
            let Some(schema) = schema.imp_schema(delta.component_type) else { continue };
            let Some(value) = world.get_dyn(delta.entity, delta.component_type) else { continue };
            delta.field_data.resize(schema.fields.len(), Vec::new());
            for (field, bytes) in schema.fields.iter().zip(&mut delta.field_data) {
                bytes.clear();
                if let Some(ops) = &field.value {
                    (ops.encode)(value, bytes);
                }
            }
        }
    }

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
     fn imp_to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&self.frame.to_le_bytes());
        buf.extend_from_slice(&self.base_frame.to_le_bytes());

        buf.extend_from_slice(&(self.spawned.len() as u32).to_le_bytes());
        for (entity, blob) in &self.spawned {
            buf.extend_from_slice(&entity.bits().to_le_bytes());
            buf.extend_from_slice(&(blob.len() as u32).to_le_bytes());
            buf.extend_from_slice(blob);
        }

        buf.extend_from_slice(&(self.despawned.len() as u32).to_le_bytes());
        for entity in &self.despawned {
            buf.extend_from_slice(&entity.bits().to_le_bytes());
        }

        buf.extend_from_slice(&(self.component_deltas.len() as u32).to_le_bytes());
        for cd in &self.component_deltas {
            buf.extend_from_slice(&cd.entity.bits().to_le_bytes());
            buf.extend_from_slice(&cd.component_type.0.to_le_bytes());
            buf.extend_from_slice(&(cd.field_data.len() as u32).to_le_bytes());
            for field in &cd.field_data {
                buf.extend_from_slice(&(field.len() as u32).to_le_bytes());
                buf.extend_from_slice(field);
            }
        }

        buf.extend_from_slice(&(self.events.len() as u32).to_le_bytes());
        for ev in &self.events {
            buf.extend_from_slice(&ev.entity.bits().to_le_bytes());
            buf.extend_from_slice(&ev.component_type.0.to_le_bytes());
            buf.extend_from_slice(&ev.event_field.to_le_bytes());
            buf.extend_from_slice(&(ev.payload.len() as u32).to_le_bytes());
            buf.extend_from_slice(&ev.payload);
            // Peers already speak these values, and nothing in a delta says which numbering it uses.
            buf.push(match ev.channel {
                EventChannel::ReliableOrdered => 0,
                EventChannel::Unreliable => 1,
            });
            match ev.target_client {
                Some(id) => {
                    buf.push(1u8);
                    buf.extend_from_slice(&id.0.to_le_bytes());
                }
                None => buf.push(0u8),
            }
        }
        buf
    }

    /// Deserialize a Delta from bytes produced by [`to_bytes`](Self::to_bytes).
    /// Returns `None` if the input is truncated or malformed.
     fn imp_from_bytes(bytes: &[u8]) -> Option<Self> {
        let mut ofs = 0;
        macro_rules! read {
            ($n:expr) => {{
                // `$n` comes off the wire: `ofs + $n` could overflow a 32-bit usize.
                if $n > bytes.len() - ofs {
                    return None;
                }
                let slice = &bytes[ofs..ofs + $n];
                ofs += $n;
                slice
            }};
        }
        macro_rules! read_u64 {
            () => {{
                let s = read!(8);
                u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]])
            }};
        }
        macro_rules! read_u32 {
            () => {{
                let s = read!(4);
                u32::from_le_bytes([s[0], s[1], s[2], s[3]])
            }};
        }
        // A `count: u32` read straight off the wire is attacker-controlled
        // and can claim up to ~4 billion elements regardless of how much
        // data actually follows — pre-allocating `Vec::with_capacity(count)`
        // directly would let a tiny malicious packet (e.g. a legitimate
        // header immediately followed by `spawned_count = u32::MAX`) trigger
        // a multi-gigabyte allocation attempt before a single byte of the
        // claimed elements is even read. Every element in this format costs
        // at least 1 byte on the wire, so capping the capacity hint at the
        // number of bytes actually remaining bounds the allocation to what
        // the peer actually sent — legitimate large-but-truncated inputs are
        // unaffected (the loop below still runs `count` times and fails with
        // `None` the moment `read!` runs out of bytes; this only removes the
        // upfront over-allocation for a mismatched count).
        macro_rules! capped {
            ($count:expr) => {
                ($count as usize).min(bytes.len().saturating_sub(ofs))
            };
        }

        let frame = read_u64!();
        let base_frame = read_u64!();

        let spawned_count = read_u32!();
        let mut spawned = Vec::with_capacity(capped!(spawned_count));
        for _ in 0..spawned_count {
            let entity_bits = read_u64!();
            let blob_len = read_u32!() as usize;
            let blob = read!(blob_len).to_vec();
            spawned.push((Entity::imp_from_bits(entity_bits), blob));
        }

        let despawned_count = read_u32!();
        let mut despawned = Vec::with_capacity(capped!(despawned_count));
        for _ in 0..despawned_count {
            despawned.push(Entity::imp_from_bits(read_u64!()));
        }

        let cd_count = read_u32!();
        let mut component_deltas = Vec::with_capacity(capped!(cd_count));
        for _ in 0..cd_count {
            let entity = Entity::imp_from_bits(read_u64!());
            let component_type = ComponentId(read_u32!());
            let field_count = read_u32!();
            let mut field_data = Vec::with_capacity(capped!(field_count));
            for _ in 0..field_count {
                let field_len = read_u32!() as usize;
                field_data.push(read!(field_len).to_vec());
            }
            component_deltas.push(ComponentDelta { entity, component_type, field_data });
        }

        let event_count = read_u32!();
        let mut events = Vec::with_capacity(capped!(event_count));
        for _ in 0..event_count {
            let entity = Entity::imp_from_bits(read_u64!());
            let component_type = ComponentId(read_u32!());
            let event_field = read_u32!();
            let payload_len = read_u32!() as usize;
            let payload = read!(payload_len).to_vec();
            let channel = match read!(1)[0] {
                0 => EventChannel::ReliableOrdered,
                1 => EventChannel::Unreliable,
                _ => return None,
            };
            let has_target = read!(1)[0];
            let target_client = if has_target != 0 {
                Some(ClientId(read_u64!()))
            } else {
                None
            };
            events.push(ReplicatedEvent { entity, component_type, event_field, payload, channel, target_client });
        }

        Some(Delta { frame, base_frame, spawned, despawned, component_deltas, events })
    }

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
    /// Spawning an entity whose archetype names a component type `schema`
    /// has no local (non-handshake) registration for fails with
    /// [`ErrorCode::InvalidData`] before anything changes — see [`RowOps`]. A `ComponentDelta`
    /// targeting a dead entity, or a field with no local `ops` (same
    /// handshake limitation), is silently skipped rather than erroring. A
    /// genuine decode failure (malformed bytes from an untrusted peer) is
    /// returned as `Err` before anything changes, without panicking.
     fn imp_apply(&self, world: &mut crate::World, schema: &ReplicationRegistry) -> Result<(), ErrorCode> {
        let mut scratch = Vec::new();
        self.imp_apply_with_scratch(world, schema, &mut scratch)
    }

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
     fn imp_apply_with_scratch(
        &self,
        world: &mut crate::World,
        schema: &ReplicationRegistry,
        _scratch: &mut Vec<u8>,
    ) -> Result<(), ErrorCode> {
        // A spawn's index is off the wire and sizes the entity table: check them all before
        // anything changes. Slots the table already has cost nothing more.
        let limit = world.replication_slot_limit;
        let bound = (limit as usize).max(world.entity_slots.len());
        if let Some((entity, _)) = self
            .spawned
            .iter()
            .find(|(e, _)| e.index() as usize >= bound)
        {
            return Err(ErrorCode::SlotLimit {
                index: entity.index(),
                limit,
            });
        }

        // Likewise every spawn's components: one this world cannot build refuses the whole delta.
        let mut keys = Vec::with_capacity(self.spawned.len());
        for (_, blob) in &self.spawned {
            let cids = decode_archetype_key(blob).unwrap_or_default();
            if cids.iter().any(|&cid| schema.row_ops(cid).is_none()) {
                return Err(ErrorCode::InvalidData);
            }
            keys.push(ArchetypeKey::imp_new(cids));
        }

        // And every field's bytes: a malformed one refuses the whole delta too.
        for cd in &self.component_deltas {
            let Some(s) = schema.imp_schema(cd.component_type) else {
                continue;
            };
            for field in &s.fields {
                if matches!(field.encoding, ReplicationEncoding::Event) {
                    continue;
                }
                let bytes = cd
                    .field_data
                    .get(field.field_index as usize)
                    .filter(|b| !b.is_empty());
                if let (Some(ops), Some(bytes)) = (&field.ops, bytes) {
                    (ops.check)(bytes)?;
                }
            }
        }

        for &entity in &self.despawned {
            world.imp_despawn(entity);
        }

        for (&(entity, _), key) in self.spawned.iter().zip(keys) {
            let spawned =
                world.force_spawn_in_archetype(entity, key, |cid| schema.row_ops(cid).copied());
            debug_assert!(spawned.is_some(), "components were checked above");
        }
        // One pass for all the spawns: removing each slot as it is filled would cost the free
        // list's length per spawn.
        if !self.spawned.is_empty() {
            let slots = &world.entity_slots;
            world
                .free_slots
                .retain(|&i| slots[i as usize].row == FREE_ROW);
        }

        for cd in &self.component_deltas {
            let Some(s) = schema.imp_schema(cd.component_type) else {
                continue;
            };
            for field in &s.fields {
                if matches!(field.encoding, ReplicationEncoding::Event) {
                    continue;
                }
                let Some(ops) = &field.ops else {
                    continue;
                };
                let idx = field.field_index as usize;
                let Some(bytes) = cd.field_data.get(idx) else {
                    continue;
                };
                if bytes.is_empty() {
                    continue;
                }
                world.write_component_field(cd.entity, cd.component_type, &*ops.decode_into, bytes)?;
            }
        }

        Ok(())
    }

    fn imp_apply_from_client(
        &self,
        world: &mut crate::World,
        schema: &ReplicationRegistry,
        authority: &AuthorityTable,
        client: ClientId,
    ) -> Result<u32, ErrorCode> {
        // A client neither creates nor destroys entities.
        let mut refused = (self.spawned.len() + self.despawned.len()) as u32;
        for cd in &self.component_deltas {
            let Some(s) = schema.imp_schema(cd.component_type) else {
                continue;
            };
            for field in &s.fields {
                if matches!(field.encoding, ReplicationEncoding::Event) {
                    continue;
                }
                let idx = field.field_index as usize;
                let Some(bytes) = cd.field_data.get(idx).filter(|b| !b.is_empty()) else {
                    continue;
                };
                let owner = authority
                    .field_owners
                    .iter()
                    .find(|(e, c, f, _)| {
                        *e == cd.entity && *c == cd.component_type && *f == field.field_index
                    })
                    .map_or_else(|| authority.imp_owner_of(cd.entity), |entry| entry.3);
                // Its owner writes what the schema leaves to the owner; in a shared session
                // every peer writes everything.
                let allowed = match owner {
                    Ownership::Server => false,
                    Ownership::Client(id) => {
                        id == client
                            && matches!(
                                field.condition,
                                ReplicationCondition::ClientAuthority
                                    | ReplicationCondition::ClientToServer
                            )
                    }
                    Ownership::Shared => true,
                };
                if !allowed {
                    refused = refused.saturating_add(1);
                    continue;
                }
                let Some(ops) = &field.ops else {
                    continue;
                };
                world.write_component_field(cd.entity, cd.component_type, &*ops.decode_into, bytes)?;
            }
        }
        Ok(refused)
    }

    fn imp_split(&self, max_bytes: usize) -> Vec<Delta> {
        // Two frame numbers and four counts.
        const HEADER: usize = 32;
        let empty = || Delta {
            frame: self.frame,
            base_frame: self.base_frame,
            spawned: Vec::new(),
            despawned: Vec::new(),
            component_deltas: Vec::new(),
            events: Vec::new(),
        };
        let mut parts = Vec::new();
        let mut part = empty();
        let mut size = HEADER;
        macro_rules! put {
            ($len:expr, $list:ident, $item:expr) => {{
                let len = $len;
                if size > HEADER && size.saturating_add(len) > max_bytes {
                    parts.push(std::mem::replace(&mut part, empty()));
                    size = HEADER;
                }
                size = size.saturating_add(len);
                part.$list.push($item);
            }};
        }
        // The order `apply` works in, so parts applied in order do what the whole would.
        for &entity in &self.despawned {
            put!(8, despawned, entity);
        }
        for spawn in &self.spawned {
            put!(12 + spawn.1.len(), spawned, spawn.clone());
        }
        for cd in &self.component_deltas {
            let len = 16 + cd.field_data.iter().map(|f| 4 + f.len()).sum::<usize>();
            put!(len, component_deltas, cd.clone());
        }
        for event in &self.events {
            let target = if event.target_client.is_some() { 8 } else { 0 };
            put!(22 + event.payload.len() + target, events, event.clone());
        }
        parts.push(part);
        parts
    }

}

pub(crate) const API_REPLICATION_DELTA: pulsar_scenedb::replication::DeltaReplicationFns = pulsar_scenedb::replication::DeltaReplicationFns {
    read_values: <Delta as DeltaReplicationImpl>::imp_read_values,
    to_bytes: <Delta as DeltaReplicationImpl>::imp_to_bytes,
    from_bytes: <Delta as DeltaReplicationImpl>::imp_from_bytes,
    apply: <Delta as DeltaReplicationImpl>::imp_apply,
    apply_with_scratch: <Delta as DeltaReplicationImpl>::imp_apply_with_scratch,
    apply_from_client: <Delta as DeltaReplicationImpl>::imp_apply_from_client,
    split: <Delta as DeltaReplicationImpl>::imp_split,
};




// ── Change tracker ─────────────────────────────────────────────────────────



pub(crate) trait ChangeTrackerReplicationImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_new() -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_record_spawn(&mut self, entity: Entity);
    #[allow(dead_code, clippy::all)]
    fn imp_record_despawn(&mut self, entity: Entity);
    #[allow(dead_code, clippy::all)]
    fn imp_record_component_removal(&mut self, entity: Entity, component_type: ComponentId);
    #[allow(dead_code, clippy::all)]
    fn imp_drain_component_removals(&mut self) -> Vec<(Entity, ComponentId)>;
    #[allow(dead_code, clippy::all)]
    fn imp_record_component_change(&mut self, entity: Entity, component_type: ComponentId, field_index: u32, field_bytes: Vec<u8>);
    #[allow(dead_code, clippy::all)]
    fn imp_record_event(&mut self, event: ReplicatedEvent);
    #[allow(dead_code, clippy::all)]
    fn imp_drain(&mut self, _schema: &ReplicationSchema, _client: ClientId, _authority: &AuthorityTable) -> (Delta, Vec<ReplicatedEvent>);
    #[allow(dead_code, clippy::all)]
    fn imp_end_frame(&mut self);
    #[allow(dead_code, clippy::all)]
    fn imp_drain_with_world(&mut self, world: &crate::World) -> Delta;
}

impl ChangeTrackerReplicationImpl for ChangeTracker {
     fn imp_new() -> Self {
        Self {
            spawned: Vec::new(),
            despawned: Vec::new(),
            component_changes: Vec::new(),
            change_index: Default::default(),
            component_removals: Vec::new(),
            events: Vec::new(),
            frame: 0,
            revision: 0,
            history: true,
        }
    }

     fn imp_record_spawn(&mut self, entity: Entity) {
        self.revision = self.revision.wrapping_add(1);
        if self.history {
            self.spawned.push(entity);
        }
    }

     fn imp_record_despawn(&mut self, entity: Entity) {
        self.revision = self.revision.wrapping_add(1);
        if self.history {
            self.despawned.push(entity);
        }
    }

    /// Records that `component_type` stopped existing on `entity` --
    /// see [`Self::component_removals`]'s doc for why this is a separate,
    /// unambiguous list rather than folded into [`Self::record_component_change`].
     fn imp_record_component_removal(&mut self, entity: Entity, component_type: ComponentId) {
        self.revision = self.revision.wrapping_add(1);
        if self.history {
            self.component_removals.push((entity, component_type));
        }
    }

    /// Drains every `(entity, component_type)` removal recorded since the
    /// last call -- a lightweight, purely local (non-replication) signal;
    /// unlike [`Self::drain`]/[`Self::drain_with_world`] this doesn't touch
    /// `spawned`/`despawned`/`component_changes`/`events` at all, so a
    /// caller only interested in removals doesn't have to drain (and
    /// discard) everything else too.
     fn imp_drain_component_removals(&mut self) -> Vec<(Entity, ComponentId)> {
        mem::take(&mut self.component_removals)
    }

     fn imp_record_component_change(
        &mut self,
        entity: Entity,
        component_type: ComponentId,
        field_index: u32,
        field_bytes: Vec<u8>,
    ) {
        self.revision = self.revision.wrapping_add(1);
        if !self.history {
            return;
        }
        // Find existing ComponentDelta for this entity+component, or create one.
        let next = self.component_changes.len();
        let at = *self.change_index.entry((entity, component_type)).or_insert(next);
        if let Some(existing) = self.component_changes.get_mut(at) {
            // Ensure field_data is large enough, then insert at field_index.
            let idx = field_index as usize;
            if idx >= existing.field_data.len() {
                existing.field_data.resize(idx + 1, Vec::new());
            }
            existing.field_data[idx] = field_bytes;
        } else {
            let mut field_data = Vec::new();
            let idx = field_index as usize;
            if idx >= field_data.len() {
                field_data.resize(idx + 1, Vec::new());
            }
            field_data[idx] = field_bytes;
            self.component_changes.push(ComponentDelta {
                entity,
                component_type,
                field_data,
            });
        }
    }

     fn imp_record_event(&mut self, event: ReplicatedEvent) {
        self.revision = self.revision.wrapping_add(1);
        if self.history {
            self.events.push(event);
        }
    }

     fn imp_drain(
        &mut self,
        _schema: &ReplicationSchema,
        _client: ClientId,
        _authority: &AuthorityTable,
    ) -> (Delta, Vec<ReplicatedEvent>) {
        self.change_index.clear();
        let delta = Delta {
            frame: self.frame,
            base_frame: self.frame.wrapping_sub(1),
            spawned: mem::take(&mut self.spawned)
                .into_iter()
                .map(|e| (e, self.frame.to_le_bytes().to_vec()))
                .collect(),
            despawned: mem::take(&mut self.despawned),
            component_deltas: mem::take(&mut self.component_changes),
            events: mem::take(&mut self.events),
        };
        (delta, Vec::new())
    }

     fn imp_end_frame(&mut self) {
        self.frame = self.frame.wrapping_add(1);
    }

    /// Like [`drain`](Self::drain) but encodes each spawned entity's
    /// *current* archetype (looked up in `world`) as its blob via
    /// [`encode_archetype_key`], so the resulting [`Delta`] can be fully
    /// reconstructed on a remote peer by [`Delta::apply`]. Plain `drain`
    /// cannot do this — it has no `World` access, so its blob is just a
    /// placeholder frame marker.
     fn imp_drain_with_world(&mut self, world: &crate::World) -> Delta {
        self.change_index.clear();
        let spawned = mem::take(&mut self.spawned)
            .into_iter()
            .map(|e| {
                let blob = if world.is_alive(e) {
                    let arch_id = world.entity_slots[e.index() as usize].archetype;
                    encode_archetype_key(&world.archetypes[arch_id.0 as usize].active_cids)
                } else {
                    Vec::new()
                };
                (e, blob)
            })
            .collect();
        Delta {
            frame: self.frame,
            base_frame: self.frame.wrapping_sub(1),
            spawned,
            despawned: mem::take(&mut self.despawned),
            component_deltas: mem::take(&mut self.component_changes),
            events: mem::take(&mut self.events),
        }
    }

}

pub(crate) const API_REPLICATION_CHANGETRACKER: pulsar_scenedb::replication::ChangeTrackerReplicationFns = pulsar_scenedb::replication::ChangeTrackerReplicationFns {
    new: <ChangeTracker as ChangeTrackerReplicationImpl>::imp_new,
    record_spawn: <ChangeTracker as ChangeTrackerReplicationImpl>::imp_record_spawn,
    record_despawn: <ChangeTracker as ChangeTrackerReplicationImpl>::imp_record_despawn,
    record_component_removal: <ChangeTracker as ChangeTrackerReplicationImpl>::imp_record_component_removal,
    drain_component_removals: <ChangeTracker as ChangeTrackerReplicationImpl>::imp_drain_component_removals,
    record_component_change: <ChangeTracker as ChangeTrackerReplicationImpl>::imp_record_component_change,
    record_event: <ChangeTracker as ChangeTrackerReplicationImpl>::imp_record_event,
    drain: <ChangeTracker as ChangeTrackerReplicationImpl>::imp_drain,
    end_frame: <ChangeTracker as ChangeTrackerReplicationImpl>::imp_end_frame,
    drain_with_world: <ChangeTracker as ChangeTrackerReplicationImpl>::imp_drain_with_world,
};




pub(crate) trait SharedChangeTrackerReplicationImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_new() -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_from_tracker(tracker: ChangeTracker) -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_drain_with_world(&self, world: &crate::World) -> Delta;
    #[allow(dead_code, clippy::all)]
    fn imp_drain(&self, schema: &ReplicationSchema, client: ClientId, authority: &AuthorityTable) -> (Delta, Vec<ReplicatedEvent>);
    #[allow(dead_code, clippy::all)]
    fn imp_revision(&self) -> u64;
    #[allow(dead_code, clippy::all)]
    fn imp_end_frame(&self);
    #[allow(dead_code, clippy::all)]
    fn record_component_change(&self, entity: Entity, component_type: ComponentId, field_index: u32, field_bytes: Vec<u8>);
    #[allow(dead_code, clippy::all)]
    fn imp_drain_component_removals(&self) -> Vec<(Entity, ComponentId)>;
    #[allow(dead_code, clippy::all)]
    fn imp_lock(&self) -> std::sync::MutexGuard<'_, ChangeTracker>;
}

impl SharedChangeTrackerReplicationImpl for SharedChangeTracker {
    /// Wraps a fresh, empty [`ChangeTracker`].
     fn imp_new() -> Self {
        Self::imp_from_tracker(ChangeTracker::imp_new())
    }

    /// Wraps an existing [`ChangeTracker`] (e.g. one already populated by
    /// some earlier `_tracked` calls, or with a non-zero `frame` counter
    /// restored from elsewhere).
     fn imp_from_tracker(tracker: ChangeTracker) -> Self {
        Self(Arc::new(Mutex::new(tracker)), Arc::new(crate::change_journal::StagedChanges::new()))
    }

    /// Drain this frame's accumulated changes into a [`Delta`] -- same
    /// contract as [`ChangeTracker::drain_with_world`], just callable
    /// through the shared handle without the caller needing its own
    /// exclusive `&mut ChangeTracker`.
     fn imp_drain_with_world(&self, world: &crate::World) -> Delta {
        self.imp_lock().imp_drain_with_world(world)
    }

    /// Drain this frame's accumulated changes -- same contract as
    /// [`ChangeTracker::drain`].
     fn imp_drain(
        &self,
        schema: &ReplicationSchema,
        client: ClientId,
        authority: &AuthorityTable,
    ) -> (Delta, Vec<ReplicatedEvent>) {
        self.imp_lock().imp_drain(schema, client, authority)
    }

    /// Monotonic mutation counter; see [`ChangeTracker::revision`].
     fn imp_revision(&self) -> u64 {
        self.imp_lock().revision()
    }

    /// Same contract as [`ChangeTracker::end_frame`].
     fn imp_end_frame(&self) {
        self.imp_lock().imp_end_frame();
    }

    /// Records a component change directly through the shared handle --
    /// used by [`crate::world::Mut`]'s `Drop` impl, which only has this
    /// handle (cloned at `get_mut` time), not a live `&mut ChangeTracker`
    /// borrow to reuse. Same contract as [`ChangeTracker::record_component_change`].
     fn record_component_change(
        &self,
        entity: Entity,
        component_type: ComponentId,
        field_index: u32,
        field_bytes: Vec<u8>,
    ) {
        self.imp_lock()
            .imp_record_component_change(entity, component_type, field_index, field_bytes);
    }

    /// Drains every removal recorded so far -- same contract as
    /// [`ChangeTracker::drain_component_removals`].
     fn imp_drain_component_removals(&self) -> Vec<(Entity, ComponentId)> {
        self.imp_lock().imp_drain_component_removals()
    }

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
     fn imp_lock(&self) -> std::sync::MutexGuard<'_, ChangeTracker> {
        let mut tracker = match self.0.try_lock() {
            Ok(tracker) => tracker,
            Err(_) => {
                profiling::profile_scope!("SceneDB change tracker lock wait");
                self.0.lock().expect("SharedChangeTracker: mutex poisoned")
            }
        };
        // Folded before anything else is recorded or read, so a later exclusive write of the
        // same component lands on top.
        self.1.drain_dirty(|component, entity| {
            tracker.imp_record_component_change(entity, component, 0, Vec::new());
        });
        tracker
    }

}

pub(crate) const API_REPLICATION_SHAREDCHANGETRACKER: pulsar_scenedb::replication::SharedChangeTrackerReplicationFns = pulsar_scenedb::replication::SharedChangeTrackerReplicationFns {
    new: <SharedChangeTracker as SharedChangeTrackerReplicationImpl>::imp_new,
    from_tracker: <SharedChangeTracker as SharedChangeTrackerReplicationImpl>::imp_from_tracker,
    drain_with_world: <SharedChangeTracker as SharedChangeTrackerReplicationImpl>::imp_drain_with_world,
    drain: <SharedChangeTracker as SharedChangeTrackerReplicationImpl>::imp_drain,
    revision: <SharedChangeTracker as SharedChangeTrackerReplicationImpl>::imp_revision,
    end_frame: <SharedChangeTracker as SharedChangeTrackerReplicationImpl>::imp_end_frame,
    drain_component_removals: <SharedChangeTracker as SharedChangeTrackerReplicationImpl>::imp_drain_component_removals,
    lock: <SharedChangeTracker as SharedChangeTrackerReplicationImpl>::imp_lock,
};




// ── Entity ↔ spatial-cell mapping ───────────────────────────────────────────



pub(crate) trait EntityCellMapReplicationImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_new() -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_insert(&mut self, entity: Entity, cell_idx: usize, row: u32);
    #[allow(dead_code, clippy::all)]
    fn imp_remove(&mut self, entity: Entity);
    #[allow(dead_code, clippy::all)]
    fn imp_entity_at(&self, cell_idx: usize, row: u32) -> Option<Entity>;
    #[allow(dead_code, clippy::all)]
    fn imp_cell_of(&self, entity: Entity) -> Option<(usize, u32)>;
}

impl EntityCellMapReplicationImpl for EntityCellMap {
     fn imp_new() -> Self {
        Self {
            entity_to_cell: HashMap::new(),
            cell_to_entity: HashMap::new(),
        }
    }

    /// Record that `entity` lives at `(cell_idx, row)`. Overwrites any prior
    /// mapping for `entity` and for the `(cell_idx, row)` slot, keeping both
    /// directions consistent.
     fn imp_insert(&mut self, entity: Entity, cell_idx: usize, row: u32) {
        if let Some(old_key) = self.entity_to_cell.insert(entity, (cell_idx, row)) {
            if old_key != (cell_idx, row) {
                self.cell_to_entity.remove(&old_key);
            }
        }
        if let Some(old_entity) = self.cell_to_entity.insert((cell_idx, row), entity) {
            if old_entity != entity {
                self.entity_to_cell.remove(&old_entity);
            }
        }
    }

    /// Remove `entity` from the map, if present.
     fn imp_remove(&mut self, entity: Entity) {
        if let Some(key) = self.entity_to_cell.remove(&entity) {
            self.cell_to_entity.remove(&key);
        }
    }

    /// Resolve a `(cell_idx, row_token)` pair to its mapped entity.
     fn imp_entity_at(&self, cell_idx: usize, row: u32) -> Option<Entity> {
        self.cell_to_entity.get(&(cell_idx, row)).copied()
    }

    /// Resolve an entity to its `(cell_idx, row_token)` pair.
     fn imp_cell_of(&self, entity: Entity) -> Option<(usize, u32)> {
        self.entity_to_cell.get(&entity).copied()
    }

}

pub(crate) const API_REPLICATION_ENTITYCELLMAP: pulsar_scenedb::replication::EntityCellMapReplicationFns = pulsar_scenedb::replication::EntityCellMapReplicationFns {
    new: <EntityCellMap as EntityCellMapReplicationImpl>::imp_new,
    insert: <EntityCellMap as EntityCellMapReplicationImpl>::imp_insert,
    remove: <EntityCellMap as EntityCellMapReplicationImpl>::imp_remove,
    entity_at: <EntityCellMap as EntityCellMapReplicationImpl>::imp_entity_at,
    cell_of: <EntityCellMap as EntityCellMapReplicationImpl>::imp_cell_of,
};


// ── Interest management ────────────────────────────────────────────────────



pub(crate) trait RelevanceSetReplicationImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_new() -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_from_frustum_mapped(cells: &[SpatialCell], frustum: &crate::spatial::Frustum, liveness: &LivenessSnapshot, scratch: &mut crate::lease::Scratchpad, map: &EntityCellMap) -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_add_always_relevant(&mut self, entity: Entity);
    #[allow(dead_code, clippy::all)]
    fn imp_add(&mut self, entity: Entity);
    #[allow(dead_code, clippy::all)]
    fn imp_contains(&self, entity: Entity) -> bool;
    #[allow(dead_code, clippy::all)]
    fn imp_filter<'a>(&self, delta: &'a Delta, authority: &AuthorityTable, schema_registry: &ReplicationRegistry, client: ClientId) -> DeltaView<'a>;
}

impl RelevanceSetReplicationImpl for RelevanceSet {
    /// Build an empty relevance set.
     fn imp_new() -> Self {
        Self {
            relevant_entities: Vec::new(),
        }
    }

    /// Convenience wrapper over [`Self::from_frustum`] that resolves each
    /// hit `(cell_idx, row_token)` through an [`EntityCellMap`] instead of a
    /// caller-supplied closure — the common case where spatial rows and ECS
    /// entities are kept in a stable 1:1 correspondence via `map`.
     fn imp_from_frustum_mapped(
        cells: &[SpatialCell],
        frustum: &crate::spatial::Frustum,
        liveness: &LivenessSnapshot,
        scratch: &mut crate::lease::Scratchpad,
        map: &EntityCellMap,
    ) -> Self {
        Self::from_frustum(cells, frustum, liveness, scratch, |cell_idx, row| {
            map.imp_entity_at(cell_idx, row)
        })
    }

    /// Add an entity that should always be relevant (local player, HUD, etc.).
     fn imp_add_always_relevant(&mut self, entity: Entity) {
        self.relevant_entities.push(entity);
    }

    /// Add an entity to the relevance set.
     fn imp_add(&mut self, entity: Entity) {
        self.relevant_entities.push(entity);
    }

    /// Check whether a single entity is in the relevance set.
     fn imp_contains(&self, entity: Entity) -> bool {
        self.relevant_entities.contains(&entity)
    }

    /// Filter a Delta to only the changes relevant to `client`.
    ///
    /// Applies two layers of filtering:
    /// 1. Entity allowlist — only entities in this set are considered.
    /// 2. Per-field condition check — each `ComponentDelta`'s component schema
    ///    is checked against `ReplicationCondition` using the `AuthorityTable`.
     fn imp_filter<'a>(
        &self,
        delta: &'a Delta,
        authority: &AuthorityTable,
        schema_registry: &ReplicationRegistry,
        client: ClientId,
    ) -> DeltaView<'a> {
        let component_deltas = delta
            .component_deltas
            .iter()
            .filter_map(|cd| {
                if !self.relevant_entities.contains(&cd.entity) {
                    return None;
                }
                let mut seen = Cow::Borrowed(cd);
                let Some(schema) = schema_registry.imp_schema(cd.component_type) else {
                    return Some(seen);
                };
                let owner = authority.imp_owner_of(cd.entity);
                for field in &schema.fields {
                    // An event's condition is its direction, not who sees the component.
                    if matches!(field.encoding, ReplicationEncoding::Event)
                        || condition_passes(&field.condition, &owner, &client)
                    {
                        continue;
                    }
                    let idx = field.field_index as usize;
                    if seen
                        .field_data
                        .get(idx)
                        .is_some_and(|bytes| !bytes.is_empty())
                    {
                        // Empty bytes are a field that was not sent.
                        seen.to_mut().field_data[idx].clear();
                    }
                }
                let hidden = matches!(seen, Cow::Owned(_));
                (!hidden || seen.field_data.iter().any(|bytes| !bytes.is_empty())).then_some(seen)
            })
            .collect();

        let events = delta
            .events
            .iter()
            .filter(|ev| self.relevant_entities.contains(&ev.entity))
            .collect();

        DeltaView {
            spawned: &delta.spawned,
            despawned: &delta.despawned,
            component_deltas,
            events,
        }
    }

}

pub(crate) const API_REPLICATION_RELEVANCESET: pulsar_scenedb::replication::RelevanceSetReplicationFns = pulsar_scenedb::replication::RelevanceSetReplicationFns {
    new: <RelevanceSet as RelevanceSetReplicationImpl>::imp_new,
    from_frustum_mapped: <RelevanceSet as RelevanceSetReplicationImpl>::imp_from_frustum_mapped,
    add_always_relevant: <RelevanceSet as RelevanceSetReplicationImpl>::imp_add_always_relevant,
    add: <RelevanceSet as RelevanceSetReplicationImpl>::imp_add,
    contains: <RelevanceSet as RelevanceSetReplicationImpl>::imp_contains,
    filter: <RelevanceSet as RelevanceSetReplicationImpl>::imp_filter,
};




/// Returns `true` if `client` passes the replication condition given the
/// entity's ownership.
pub fn condition_passes(condition: &ReplicationCondition, owner: &Ownership, client: &ClientId) -> bool {
    match condition {
        ReplicationCondition::Always => true,
        ReplicationCondition::ServerAuthority => true,
        ReplicationCondition::ClientAuthority => true,
        ReplicationCondition::OwnerOnly => match owner {
            Ownership::Client(id) => id == client,
            Ownership::Server => false,
            Ownership::Shared => true,
        },
        ReplicationCondition::SkipOwner => match owner {
            Ownership::Client(id) => id != client,
            Ownership::Server => true,
            Ownership::Shared => true,
        },
        ReplicationCondition::SimulatedOnly => match owner {
            Ownership::Client(id) => id != client,
            Ownership::Server => true,
            Ownership::Shared => true,
        },
        ReplicationCondition::AutonomousOnly => match owner {
            Ownership::Client(id) => id == client,
            Ownership::Server => false,
            Ownership::Shared => true,
        },
        ReplicationCondition::InitialOnly => false,
        ReplicationCondition::ServerToClient => false,
        ReplicationCondition::ClientToServer => false,
        ReplicationCondition::Multicast => true,
    }
}



// ── Event / RPC channel ────────────────────────────────────────────────────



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
pub fn can_send_event(direction: &ReplicationCondition, sender: ClientId, recipient: ClientId) -> bool {
    match direction {
        ReplicationCondition::ClientToServer => true,
        ReplicationCondition::ServerToClient => sender == recipient,
        ReplicationCondition::Multicast => sender != recipient,
        _ => {
            // Other conditions don't make sense for events — treat as always
            // sendable (the state path handles them).
            true
        }
    }
}

/// Extract events from a filtered `DeltaView` into an `EventBatch`, applying
/// direction enforcement. Returns `None` if no events pass the filter.
///
/// The `schema_registry` is used to look up each event field's
/// `ReplicationCondition` to determine direction. Events whose direction
/// rejects `(sender, recipient)` are silently dropped.
pub fn events_to_batch(
    view: &DeltaView,
    frame: u64,
    schema_registry: &ReplicationRegistry,
    sender: ClientId,
    recipient: ClientId,
) -> Option<EventBatch> {
    let events: Vec<ReplicatedEvent> = view
        .events
        .iter()
        .filter(|ev| {
            if let Some(schema) = schema_registry.imp_schema(ev.component_type) {
                if let Some(field) = schema.fields.iter().find(|f| f.field_index == ev.event_field) {
                    return can_send_event(&field.condition, sender, recipient);
                }
            }
            true
        })
        .map(|ev| (*ev).clone())
        .collect();

    if events.is_empty() {
        None
    } else {
        Some(EventBatch { frame, events })
    }
}

// ── Authority table ────────────────────────────────────────────────────────



pub(crate) trait AuthorityTableReplicationImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_new() -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_set_entity_owner(&mut self, entity: Entity, owner: Ownership);
    #[allow(dead_code, clippy::all)]
    fn imp_set_field_owner(&mut self, entity: Entity, component: ComponentId, field: u32, owner: Ownership);
    #[allow(dead_code, clippy::all)]
    fn imp_owner_of(&self, entity: Entity) -> Ownership;
    #[allow(dead_code, clippy::all)]
    fn imp_can_write(&self, entity: Entity, component: ComponentId, field: u32, client: ClientId) -> bool;
    #[allow(dead_code, clippy::all)]
    fn imp_resolve_conflict(_authority: &Self, a: &Delta, client_a: ClientId, b: &Delta, client_b: ClientId) -> Delta;
}

impl AuthorityTableReplicationImpl for AuthorityTable {
     fn imp_new() -> Self {
        Self {
            entity_owners: Vec::new(),
            field_owners: Vec::new(),
        }
    }

     fn imp_set_entity_owner(&mut self, entity: Entity, owner: Ownership) {
        if let Some(slot) = self.entity_owners.iter_mut().find(|(e, _)| *e == entity) {
            slot.1 = owner;
        } else {
            self.entity_owners.push((entity, owner));
        }
    }

     fn imp_set_field_owner(
        &mut self,
        entity: Entity,
        component: ComponentId,
        field: u32,
        owner: Ownership,
    ) {
        if let Some(slot) = self
            .field_owners
            .iter_mut()
            .find(|(e, c, f, _)| *e == entity && *c == component && *f == field)
        {
            slot.3 = owner;
        } else {
            self.field_owners
                .push((entity, component, field, owner));
        }
    }

     fn imp_owner_of(&self, entity: Entity) -> Ownership {
        // Per-field override is not returned here — this is entity-level.
        self.entity_owners
            .iter()
            .find(|(e, _)| *e == entity)
            .map(|(_, o)| *o)
            .unwrap_or(Ownership::Server)
    }

     fn imp_can_write(
        &self,
        entity: Entity,
        component: ComponentId,
        field: u32,
        client: ClientId,
    ) -> bool {
        // Per-field override takes precedence, then entity-level.
        if let Some((_, _, _, owner)) = self
            .field_owners
            .iter()
            .find(|(e, c, f, _)| *e == entity && *c == component && *f == field)
        {
            return match owner {
                Ownership::Server => false,
                Ownership::Client(id) => *id == client,
                Ownership::Shared => true,
            };
        }
        if let Some((_, owner)) = self.entity_owners.iter().find(|(e, _)| *e == entity) {
            return match owner {
                Ownership::Server => false,
                Ownership::Client(id) => *id == client,
                Ownership::Shared => true,
            };
        }
        false
    }

    /// Resolve conflicting writes from two deltas (Shared / multi-user editor).
    ///
    /// For each entity+component in both deltas, the field values from the
    /// delta whose client has the higher `ClientId` are kept. Tiebreak is
    /// deterministic: higher `ClientId` wins. Spawns and despawns from both
    /// deltas are merged (deduplicated by Entity).
     fn imp_resolve_conflict(
        _authority: &Self,
        a: &Delta,
        client_a: ClientId,
        b: &Delta,
        client_b: ClientId,
    ) -> Delta {
        let winner = if client_a > client_b { a } else { b };
        let loser = if client_a > client_b { b } else { a };

        // Start with the winner's data.
        let mut spawned = winner.spawned.clone();
        let mut despawned = winner.despawned.clone();
        let mut component_deltas = winner.component_deltas.clone();
        let mut events = winner.events.clone();

        // Merge the loser's spawns that don't conflict with the winner.
        for s in &loser.spawned {
            if !spawned.iter().any(|(e, _)| e == &s.0) {
                spawned.push(s.clone());
            }
        }

        // Merge the loser's despawns.
        for d in &loser.despawned {
            if !despawned.contains(d) {
                despawned.push(*d);
            }
        }

        // Merge the loser's component deltas for entities the winner didn't touch.
        for cd in &loser.component_deltas {
            if !component_deltas.iter().any(|c| c.entity == cd.entity && c.component_type == cd.component_type) {
                component_deltas.push(cd.clone());
            }
        }

        // Merge events.
        for ev in &loser.events {
            events.push(ev.clone());
        }

        Delta {
            frame: winner.frame.max(loser.frame),
            base_frame: winner.base_frame.min(loser.base_frame),
            spawned,
            despawned,
            component_deltas,
            events,
        }
    }

}

pub(crate) const API_REPLICATION_AUTHORITYTABLE: pulsar_scenedb::replication::AuthorityTableReplicationFns = pulsar_scenedb::replication::AuthorityTableReplicationFns {
    new: <AuthorityTable as AuthorityTableReplicationImpl>::imp_new,
    set_entity_owner: <AuthorityTable as AuthorityTableReplicationImpl>::imp_set_entity_owner,
    set_field_owner: <AuthorityTable as AuthorityTableReplicationImpl>::imp_set_field_owner,
    owner_of: <AuthorityTable as AuthorityTableReplicationImpl>::imp_owner_of,
    can_write: <AuthorityTable as AuthorityTableReplicationImpl>::imp_can_write,
    resolve_conflict: <AuthorityTable as AuthorityTableReplicationImpl>::imp_resolve_conflict,
};




// ── Snapshot & reconciliation ──────────────────────────────────────────────







pub(crate) trait SnapshotReplicationImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_capture_full(world: &crate::World, schema: &ReplicationRegistry, frame: u64) -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_capture_relevant(world: &crate::World, schema: &ReplicationRegistry, relevance: &RelevanceSet, frame: u64) -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_restore_to_world(&self, world: &mut crate::World, schema: &ReplicationRegistry) -> Result<(), ErrorCode>;
    #[allow(dead_code, clippy::all)]
    fn capture_row_components(arch: &crate::archetype::Archetype, row: usize, schema: &ReplicationRegistry) -> Vec<(ComponentId, Vec<Vec<u8>>)>;
    #[allow(dead_code, clippy::all)]
    fn imp_capture_cells(cells: &[SpatialCell], schema: &ReplicationRegistry, frame: u64) -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_restore_to_cells(&self, cells: &mut [SpatialCell], schema: &ReplicationRegistry) -> Result<(), ErrorCode>;
    #[allow(dead_code, clippy::all)]
    fn imp_to_bytes(&self) -> Vec<u8>;
    #[allow(dead_code, clippy::all)]
    fn imp_from_bytes(bytes: &[u8]) -> Option<Self>;
}

impl SnapshotReplicationImpl for Snapshot {
    /// Capture the full world state at `frame`.
    ///
    /// Walks every archetype, every entity, and encodes every component's
    /// field data using the schema registry. Returns a complete snapshot
    /// suitable for initial replication or full state recovery.
     fn imp_capture_full(
        world: &crate::World,
        schema: &ReplicationRegistry,
        frame: u64,
    ) -> Self {
        let mut entities = Vec::new();
        for arch in &world.archetypes {
            for row in 0..arch.entities.len() {
                let entity = arch.entities[row];
                let components = Self::capture_row_components(arch, row, schema);
                entities.push(EntitySnapshot { entity, components });
            }
        }
        Self { frame, entities, cell_rows: Vec::new() }
    }

    /// Capture only entities relevant to a specific client.
    /// Avoids serializing off-relevance entities — an optimization for
    /// initial spawn or recovery from packet loss.
     fn imp_capture_relevant(
        world: &crate::World,
        schema: &ReplicationRegistry,
        relevance: &RelevanceSet,
        frame: u64,
    ) -> Self {
        let mut entities = Vec::new();
        for arch in &world.archetypes {
            for row in 0..arch.entities.len() {
                let entity = arch.entities[row];
                if !relevance.imp_contains(entity) {
                    continue;
                }
                let components = Self::capture_row_components(arch, row, schema);
                entities.push(EntitySnapshot { entity, components });
            }
        }
        Self { frame, entities, cell_rows: Vec::new() }
    }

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
     fn imp_restore_to_world(&self, world: &mut crate::World, schema: &ReplicationRegistry) -> Result<(), ErrorCode> {
        // As in `Delta::apply`: an index off the wire sizes the entity table.
        let limit = world.replication_slot_limit;
        let bound = (limit as usize).max(world.entity_slots.len());
        if let Some(snap) = self.entities.iter().find(|s| s.entity.index() as usize >= bound) {
            return Err(ErrorCode::SlotLimit {
                index: snap.entity.index(),
                limit,
            });
        }

        for entity_snap in &self.entities {
            let cids: Vec<ComponentId> = entity_snap.components.iter().map(|(cid, _)| *cid).collect();
            let key = ArchetypeKey::imp_new(cids);
            if world
                .force_spawn_in_archetype(entity_snap.entity, key, |cid| schema.row_ops(cid).copied())
                .is_none()
            {
                return Err(ErrorCode::InvalidData);
            }

            for (cid, field_data) in &entity_snap.components {
                let Some(s) = schema.imp_schema(*cid) else {
                    continue;
                };
                for field in &s.fields {
                    if matches!(field.encoding, ReplicationEncoding::Event) {
                        continue;
                    }
                    let Some(ops) = &field.ops else {
                        continue;
                    };
                    let idx = field.field_index as usize;
                    let Some(bytes) = field_data.get(idx) else {
                        continue;
                    };
                    if bytes.is_empty() {
                        continue;
                    }
                    world.write_component_field(entity_snap.entity, *cid, &*ops.decode_into, bytes)?;
                }
            }
        }
        Ok(())
    }

    /// Shared row-capture body for [`Self::capture_full`]/
    /// [`Self::capture_relevant`]: for every component the archetype
    /// carries, encode every schema field via its own
    /// [`FieldOps::encode`] closure (reached through
    /// [`Replicable::replicate_encode`]) — safe, and genuinely per-field
    /// (unlike the previous raw-byte approach, which re-read the whole
    /// column's bytes once per field, duplicating them across any
    /// multi-field schema).
    fn capture_row_components(
        arch: &crate::archetype::Archetype,
        row: usize,
        schema: &ReplicationRegistry,
    ) -> Vec<(ComponentId, Vec<Vec<u8>>)> {
        let mut components = Vec::new();
        for &cid in &arch.active_cids {
            let mut field_data: Vec<Vec<u8>> = Vec::new();
            if let Some(s) = schema.imp_schema(cid) {
                if let Some(col) = arch.get_erased(cid) {
                    for field in &s.fields {
                        let idx = field.field_index as usize;
                        if idx >= field_data.len() {
                            field_data.resize(idx + 1, Vec::new());
                        }
                        if matches!(field.encoding, ReplicationEncoding::Event) {
                            continue;
                        }
                        let Some(ops) = &field.ops else { continue };
                        let mut buf = Vec::new();
                        if (ops.encode)(col, row, &mut buf).is_ok() {
                            field_data[idx] = buf;
                        }
                    }
                }
            }
            components.push((cid, field_data));
        }
        components
    }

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
     fn imp_capture_cells(cells: &[SpatialCell], schema: &ReplicationRegistry, frame: u64) -> Self {
        let mut cell_rows = Vec::new();
        for (cell_index, cell) in cells.iter().enumerate() {
            let storage = cell.storage();
            let rows = storage.rows_in_use();
            if rows == 0 {
                continue;
            }
            let liveness = LivenessSnapshot::imp_capture(storage.liveness(), rows);
            for row in 0..rows {
                if !liveness.imp_is_live(row) {
                    continue;
                }
                let mut components = Vec::new();
                for s in schema.schemas.values() {
                    let Some(col_bytes) = storage.imp_column_raw_bytes(s.component_type) else {
                        continue;
                    };
                    let elem_size = col_bytes.len() / rows as usize;
                    if elem_size == 0 {
                        continue;
                    }
                    let start = row as usize * elem_size;
                    let value = &col_bytes[start..start + elem_size];

                    let mut field_data: Vec<Vec<u8>> = Vec::new();
                    let mut any = false;
                    for field in &s.fields {
                        let idx = field.field_index as usize;
                        if idx >= field_data.len() {
                            field_data.resize(idx + 1, Vec::new());
                        }
                        if matches!(field.encoding, ReplicationEncoding::Event) {
                            continue;
                        }
                        let mut buf = Vec::new();
                        encode_field_value(&field.encoding, value, &mut buf);
                        field_data[idx] = buf;
                        any = true;
                    }
                    if any {
                        components.push((s.component_type, field_data));
                    }
                }
                cell_rows.push(CellRowSnapshot { cell_index, components });
            }
        }
        Self { frame, entities: Vec::new(), cell_rows }
    }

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
     fn imp_restore_to_cells(&self, cells: &mut [SpatialCell], schema: &ReplicationRegistry) -> Result<(), ErrorCode> {
        // Reused across every field of every row instead of a fresh `Vec`
        // per field — same rationale as `Delta::apply_with_scratch`.
        let mut scratch: Vec<u8> = Vec::new();
        for row_snap in &self.cell_rows {
            let Some(cell) = cells.get_mut(row_snap.cell_index) else {
                return Err(ErrorCode::InvalidData);
            };
            let handle = cell
                .imp_alloc(Aabb { min: [0.0; 3], max: [0.0; 3] })
                .ok_or(ErrorCode::InvalidData)?;
            let row = cell.imp_row_of(handle).ok_or(ErrorCode::InvalidData)?;

            for (cid, field_data) in &row_snap.components {
                let Some(s) = schema.imp_schema(*cid) else {
                    continue;
                };
                let storage = cell.storage_mut();
                let rows_now = storage.rows_in_use();
                let Some(col_bytes) = storage.imp_column_raw_bytes_mut(*cid) else {
                    continue;
                };
                let elem_size = col_bytes.len() / rows_now as usize;
                if elem_size == 0 {
                    continue;
                }
                let start = row as usize * elem_size;
                let dst = &mut col_bytes[start..start + elem_size];

                let mut offset = 0usize;
                for field in &s.fields {
                    if offset >= elem_size {
                        break;
                    }
                    if matches!(field.encoding, ReplicationEncoding::Event) {
                        continue;
                    }
                    let idx = field.field_index as usize;
                    let Some(raw) = field_data.get(idx) else {
                        continue;
                    };
                    if raw.is_empty() {
                        continue;
                    }
                    let remaining = elem_size - offset;
                    let width = match &field.encoding {
                        ReplicationEncoding::Pod
        | ReplicationEncoding::Serialized
        | ReplicationEncoding::GpuHandle
        | ReplicationEncoding::Quantized(_)
        | ReplicationEncoding::Position { .. } => {
                            raw.len().min(remaining)
                        }
                        ReplicationEncoding::Opaque { .. } => remaining,
                        ReplicationEncoding::Event => 0,
                    };
                    if width == 0 {
                        continue;
                    }
                    scratch.clear();
                    scratch.resize(width, 0);
                    let code = decode_field_value(&field.encoding, raw, &mut scratch);
                    if code != ErrorCode::Ok {
                        return Err(code);
                    }
                    dst[offset..offset + width].copy_from_slice(&scratch);
                    offset += width;
                }
            }
        }
        Ok(())
    }

     fn imp_to_bytes(&self) -> Vec<u8> {
        fn components(buf: &mut Vec<u8>, components: &[(ComponentId, Vec<Vec<u8>>)]) {
            buf.extend_from_slice(&(components.len() as u32).to_le_bytes());
            for (cid, fields) in components {
                buf.extend_from_slice(&cid.0.to_le_bytes());
                buf.extend_from_slice(&(fields.len() as u32).to_le_bytes());
                for field in fields {
                    buf.extend_from_slice(&(field.len() as u32).to_le_bytes());
                    buf.extend_from_slice(field);
                }
            }
        }

        let mut buf = Vec::new();
        buf.extend_from_slice(&self.frame.to_le_bytes());
        buf.extend_from_slice(&(self.entities.len() as u32).to_le_bytes());
        for snap in &self.entities {
            buf.extend_from_slice(&snap.entity.bits().to_le_bytes());
            components(&mut buf, &snap.components);
        }
        buf.extend_from_slice(&(self.cell_rows.len() as u32).to_le_bytes());
        for row in &self.cell_rows {
            buf.extend_from_slice(&(row.cell_index as u64).to_le_bytes());
            components(&mut buf, &row.components);
        }
        buf
    }

     fn imp_from_bytes(bytes: &[u8]) -> Option<Self> {
        fn take<'a>(bytes: &mut &'a [u8], n: usize) -> Option<&'a [u8]> {
            if n > bytes.len() {
                return None;
            }
            let (head, tail) = bytes.split_at(n);
            *bytes = tail;
            Some(head)
        }
        fn u32_of(bytes: &mut &[u8]) -> Option<u32> {
            Some(u32::from_le_bytes(take(bytes, 4)?.try_into().ok()?))
        }
        fn u64_of(bytes: &mut &[u8]) -> Option<u64> {
            Some(u64::from_le_bytes(take(bytes, 8)?.try_into().ok()?))
        }
        // Counts come off the wire: nothing is reserved past what the input could hold.
        fn components(bytes: &mut &[u8]) -> Option<Vec<(ComponentId, Vec<Vec<u8>>)>> {
            let count = u32_of(bytes)?;
            let mut out = Vec::with_capacity((count as usize).min(bytes.len() / 8));
            for _ in 0..count {
                let cid = ComponentId(u32_of(bytes)?);
                let field_count = u32_of(bytes)?;
                let mut fields = Vec::with_capacity((field_count as usize).min(bytes.len() / 4));
                for _ in 0..field_count {
                    let len = u32_of(bytes)? as usize;
                    fields.push(take(bytes, len)?.to_vec());
                }
                out.push((cid, fields));
            }
            Some(out)
        }

        let mut rest = bytes;
        let frame = u64_of(&mut rest)?;
        let entity_count = u32_of(&mut rest)?;
        let mut entities = Vec::with_capacity((entity_count as usize).min(rest.len() / 12));
        for _ in 0..entity_count {
            let entity = Entity::imp_from_bits(u64_of(&mut rest)?);
            entities.push(EntitySnapshot { entity, components: components(&mut rest)? });
        }
        let row_count = u32_of(&mut rest)?;
        let mut cell_rows = Vec::with_capacity((row_count as usize).min(rest.len() / 12));
        for _ in 0..row_count {
            let cell_index = usize::try_from(u64_of(&mut rest)?).ok()?;
            cell_rows.push(CellRowSnapshot { cell_index, components: components(&mut rest)? });
        }
        Some(Self { frame, entities, cell_rows })
    }

}

pub(crate) const API_REPLICATION_SNAPSHOT: pulsar_scenedb::replication::SnapshotReplicationFns = pulsar_scenedb::replication::SnapshotReplicationFns {
    capture_full: <Snapshot as SnapshotReplicationImpl>::imp_capture_full,
    capture_relevant: <Snapshot as SnapshotReplicationImpl>::imp_capture_relevant,
    restore_to_world: <Snapshot as SnapshotReplicationImpl>::imp_restore_to_world,
    capture_cells: <Snapshot as SnapshotReplicationImpl>::imp_capture_cells,
    restore_to_cells: <Snapshot as SnapshotReplicationImpl>::imp_restore_to_cells,
    to_bytes: <Snapshot as SnapshotReplicationImpl>::imp_to_bytes,
    from_bytes: <Snapshot as SnapshotReplicationImpl>::imp_from_bytes,
};






pub(crate) trait ReconcilerReplicationImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_new() -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_push_snapshot(&mut self, snapshot: Snapshot);
    #[allow(dead_code, clippy::all)]
    fn imp_push_input(&mut self, input: ClientInput);
    #[allow(dead_code, clippy::all)]
    fn imp_clear_before(&mut self, frame: u64);
}

impl ReconcilerReplicationImpl for Reconciler {
     fn imp_new() -> Self {
        Self {
            snapshots: Vec::new(),
            pending_inputs: Vec::new(),
            server_frame: 0,
            local_frame: 0,
        }
    }

    /// Push a server snapshot into the history ring buffer.
    /// Drops the oldest snapshot if the buffer exceeds 64 entries.
     fn imp_push_snapshot(&mut self, snapshot: Snapshot) {
        self.server_frame = snapshot.frame;
        if self.snapshots.len() >= 64 {
            self.snapshots.remove(0);
        }
        self.snapshots.push(snapshot);
    }

    /// Record a local predicted write before the server responds.
     fn imp_push_input(&mut self, input: ClientInput) {
        self.local_frame = input.frame;
        self.pending_inputs.push(input);
    }

    /// Forget inputs and snapshots older than `frame`.
     fn imp_clear_before(&mut self, frame: u64) {
        self.pending_inputs.retain(|i| i.frame > frame);
        self.snapshots.retain(|s| s.frame > frame);
    }

}

pub(crate) const API_REPLICATION_RECONCILER: pulsar_scenedb::replication::ReconcilerReplicationFns = pulsar_scenedb::replication::ReconcilerReplicationFns {
    new: <Reconciler as ReconcilerReplicationImpl>::imp_new,
    push_snapshot: <Reconciler as ReconcilerReplicationImpl>::imp_push_snapshot,
    push_input: <Reconciler as ReconcilerReplicationImpl>::imp_push_input,
    clear_before: <Reconciler as ReconcilerReplicationImpl>::imp_clear_before,
};




// ── Frame phase machine integration ────────────────────────────────────────







// ── Assert endianness ──────────────────────────────────────────────────────





// ── Tests ──────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;
    use std::marker::PhantomData;
    use crate::Entity;
    use rand::{Rng, SeedableRng};
    use rand::rngs::StdRng;

    fn make_entity(index: u32, gen: u32) -> Entity {
        Entity::new(index, gen)
    }

    /// Empty-fields schema for tests that only exercise `ChangeTracker::drain`
    /// (which ignores its `_schema` argument entirely).
    fn test_schema(component_type: ComponentId) -> ReplicationSchema {
        ReplicationSchema { component_type, fields: vec![], row_ops: None }
    }

    /// `RowOps` for hand-built `SchemaBuilder::<f32>` test literals — mirrors
    /// exactly what `ReplicationRegistry::register::<f32>()` would capture.
    fn test_row_ops_f32() -> RowOps {
        RowOps {
            new_column: || Box::new(crate::component::Column::<f32>::new()),
            push_default: |col| {
                col.as_any_mut()
                    .downcast_mut::<crate::component::Column<f32>>()
                    .unwrap()
                    .data
                    .push(0.0);
            },
            new_value: || Box::new(0.0f32),
        }
    }

    // ── Fuzz / property-test helpers ─────────────────────────────────

    /// Random `ReplicationEncoding`, excluding `Opaque` — its fn pointers
    /// don't round-trip through the wire handshake format (see
    /// `u8_from_encoding`'s doc), so a generator feeding handshake/wire
    /// round-trip tests must not produce it.
    fn random_encoding(rng: &mut impl Rng) -> ReplicationEncoding {
        match rng.gen_range(0..5) {
            0 => ReplicationEncoding::Pod,
            1 => ReplicationEncoding::Serialized,
            2 => ReplicationEncoding::GpuHandle,
            3 => ReplicationEncoding::Quantized(Number::steps(0.1)),
            _ => ReplicationEncoding::Event,
        }
    }

    fn random_condition(rng: &mut impl Rng) -> ReplicationCondition {
        match rng.gen_range(0..11) {
            0 => ReplicationCondition::Always,
            1 => ReplicationCondition::OwnerOnly,
            2 => ReplicationCondition::SkipOwner,
            3 => ReplicationCondition::SimulatedOnly,
            4 => ReplicationCondition::AutonomousOnly,
            5 => ReplicationCondition::InitialOnly,
            6 => ReplicationCondition::ServerAuthority,
            7 => ReplicationCondition::ClientAuthority,
            8 => ReplicationCondition::ServerToClient,
            9 => ReplicationCondition::ClientToServer,
            _ => ReplicationCondition::Multicast,
        }
    }

    fn random_bytes(rng: &mut impl Rng, max_len: usize) -> Vec<u8> {
        let len = rng.gen_range(0..=max_len);
        (0..len).map(|_| rng.gen()).collect()
    }

    fn random_entity(rng: &mut impl Rng) -> Entity {
        make_entity(rng.gen_range(0..1000), rng.gen_range(0..10))
    }

    fn random_delta(rng: &mut impl Rng) -> Delta {
        let spawned = (0..rng.gen_range(0..5))
            .map(|_| (random_entity(rng), random_bytes(rng, 20)))
            .collect();
        let despawned = (0..rng.gen_range(0..5)).map(|_| random_entity(rng)).collect();
        let component_deltas = (0..rng.gen_range(0..5))
            .map(|_| ComponentDelta {
                entity: random_entity(rng),
                component_type: ComponentId(rng.gen_range(0..50)),
                field_data: (0..rng.gen_range(0..4)).map(|_| random_bytes(rng, 16)).collect(),
            })
            .collect();
        let events = (0..rng.gen_range(0..5))
            .map(|_| ReplicatedEvent {
                entity: random_entity(rng),
                component_type: ComponentId(rng.gen_range(0..50)),
                event_field: rng.gen_range(0..10),
                payload: random_bytes(rng, 20),
                channel: if rng.gen_bool(0.5) { EventChannel::ReliableOrdered } else { EventChannel::Unreliable },
                target_client: if rng.gen_bool(0.5) { Some(ClientId(rng.gen_range(0..20))) } else { None },
            })
            .collect();

        Delta {
            frame: rng.gen(),
            base_frame: rng.gen(),
            spawned,
            despawned,
            component_deltas,
            events,
        }
    }

    fn assert_deltas_equal(a: &Delta, b: &Delta) {
        assert_eq!(a.frame, b.frame);
        assert_eq!(a.base_frame, b.base_frame);
        assert_eq!(a.spawned, b.spawned);
        assert_eq!(a.despawned, b.despawned);
        assert_eq!(a.component_deltas.len(), b.component_deltas.len());
        for (x, y) in a.component_deltas.iter().zip(b.component_deltas.iter()) {
            assert_eq!(x.entity, y.entity);
            assert_eq!(x.component_type, y.component_type);
            assert_eq!(x.field_data, y.field_data);
        }
        assert_eq!(a.events.len(), b.events.len());
        for (x, y) in a.events.iter().zip(b.events.iter()) {
            assert_eq!(x.entity, y.entity);
            assert_eq!(x.component_type, y.component_type);
            assert_eq!(x.event_field, y.event_field);
            assert_eq!(x.payload, y.payload);
            assert_eq!(x.channel, y.channel);
            assert_eq!(x.target_client, y.target_client);
        }
    }

    #[test]
    fn tracker_records_spawns() {
        let mut t = ChangeTracker::new();
        let e1 = make_entity(0, 1);
        let e2 = make_entity(1, 1);
        t.record_spawn(e1);
        t.record_spawn(e2);
        let (delta, _events) = t.drain(&test_schema(ComponentId(0)), ClientId(0), &AuthorityTable::new());
        assert_eq!(delta.spawned.len(), 2);
        assert!(delta.spawned.iter().any(|(e, _)| *e == e1));
        assert!(delta.spawned.iter().any(|(e, _)| *e == e2));
        assert!(delta.despawned.is_empty());
        assert!(delta.component_deltas.is_empty());
        assert!(_events.is_empty());
    }

    #[test]
    fn tracker_records_despawns() {
        let mut t = ChangeTracker::new();
        let e = make_entity(0, 1);
        t.record_despawn(e);
        let (delta, _events) = t.drain(&test_schema(ComponentId(0)), ClientId(0), &AuthorityTable::new());
        assert_eq!(delta.despawned.len(), 1);
        assert_eq!(delta.despawned[0], e);
    }

    #[test]
    fn tracker_records_component_changes() {
        let mut t = ChangeTracker::new();
        let e = make_entity(0, 1);
        let cid = ComponentId(3);
        let data = vec![1u8, 2, 3, 4];
        t.record_component_change(e, cid, 0, data.clone());
        let (delta, _) = t.drain(&test_schema(cid), ClientId(0), &AuthorityTable::new());
        assert_eq!(delta.component_deltas.len(), 1);
        assert_eq!(delta.component_deltas[0].entity, e);
        assert_eq!(delta.component_deltas[0].component_type, cid);
        assert_eq!(delta.component_deltas[0].field_data[0], data);
    }

    #[test]
    fn tracker_accrues_multiple_fields_on_same_component() {
        let mut t = ChangeTracker::new();
        let e = make_entity(0, 1);
        let cid = ComponentId(7);
        t.record_component_change(e, cid, 1, vec![10u8]);
        t.record_component_change(e, cid, 0, vec![20u8]);
        let (delta, _) = t.drain(&test_schema(cid), ClientId(0), &AuthorityTable::new());
        assert_eq!(delta.component_deltas.len(), 1);
        assert_eq!(delta.component_deltas[0].field_data[0], vec![20u8]);
        assert_eq!(delta.component_deltas[0].field_data[1], vec![10u8]);
    }

    #[test]
    fn tracker_records_events() {
        let mut t = ChangeTracker::new();
        let e = make_entity(2, 5);
        let ev = ReplicatedEvent {
            entity: e,
            component_type: ComponentId(1),
            event_field: 0,
            payload: vec![99u8],
            channel: EventChannel::ReliableOrdered,
            target_client: None,
        };
        t.record_event(ev.clone());
        let (delta, _) = t.drain(&test_schema(ComponentId(1)), ClientId(0), &AuthorityTable::new());
        assert_eq!(delta.events.len(), 1);
        assert_eq!(delta.events[0].entity, e);
        assert_eq!(delta.events[0].payload, vec![99u8]);
    }

    #[test]
    fn drain_clears_tracker() {
        let mut t = ChangeTracker::new();
        t.record_spawn(make_entity(0, 1));
        let (delta, _) = t.drain(&test_schema(ComponentId(0)), ClientId(0), &AuthorityTable::new());
        assert_eq!(delta.spawned.len(), 1);
        let (delta2, _) = t.drain(&test_schema(ComponentId(0)), ClientId(0), &AuthorityTable::new());
        assert!(delta2.spawned.is_empty());
        assert!(delta2.despawned.is_empty());
        assert!(delta2.component_deltas.is_empty());
    }

    #[test]
    fn end_frame_increments_counter() {
        let mut t = ChangeTracker::new();
        assert_eq!(t.frame, 0);
        t.end_frame();
        assert_eq!(t.frame, 1);
        t.end_frame();
        assert_eq!(t.frame, 2);
    }

    #[test]
    fn drain_includes_frame_number() {
        let mut t = ChangeTracker::new();
        t.end_frame();
        let (delta, _) = t.drain(&test_schema(ComponentId(0)), ClientId(0), &AuthorityTable::new());
        assert_eq!(delta.frame, 1);
    }

    #[test]
    fn world_spawn_tracked_records_change() {
        crate::link_profiler();
        let mut world = crate::World::new();
        let mut tracker = ChangeTracker::new();
        let e = world.spawn_tracked(&mut tracker);
        let (delta, _) = tracker.drain(&test_schema(ComponentId(0)), ClientId(0), &AuthorityTable::new());
        assert_eq!(delta.spawned.len(), 1);
        assert_eq!(delta.spawned[0].0, e);
    }

    #[test]
    fn world_despawn_tracked_records_change() {
        crate::link_profiler();
        let mut world = crate::World::new();
        let mut tracker = ChangeTracker::new();
        let e = world.spawn();
        assert!(world.despawn_tracked(e, &mut tracker));
        let (delta, _) = tracker.drain(&test_schema(ComponentId(0)), ClientId(0), &AuthorityTable::new());
        assert_eq!(delta.despawned.len(), 1);
        assert_eq!(delta.despawned[0], e);
    }

    #[test]
    fn world_insert_tracked_records_change() {
        crate::link_profiler();
        let mut world = crate::World::new();
        let mut tracker = ChangeTracker::new();
        let e = world.spawn();
        // spawn is untracked here — only insert is tracked
        let cid = crate::component::component_id::<f32>();
        world.insert_tracked(e, 42.0f32, &mut tracker);
        let (delta, _) = tracker.drain(&test_schema(cid), ClientId(0), &AuthorityTable::new());
        assert_eq!(delta.component_deltas.len(), 1);
        assert_eq!(delta.component_deltas[0].entity, e);
    }

    #[test]
    fn world_remove_tracked_records_change() {
        crate::link_profiler();
        let mut world = crate::World::new();
        let mut tracker = ChangeTracker::new();
        let e = world.spawn();
        world.insert(e, 10.0f32);
        let removed = world.remove_tracked::<f32>(e, &mut tracker);
        assert_eq!(removed, Some(10.0f32));
        let (delta, _) = tracker.drain(&test_schema(crate::component::component_id::<f32>()), ClientId(0), &AuthorityTable::new());
        assert_eq!(delta.component_deltas.len(), 1);
        assert_eq!(delta.component_deltas[0].entity, e);
    }

    // ── R2: Schema builder and registry ─────────────────────────────────

    #[test]
    fn schema_builder_produces_correct_fields() {
        let cid = ComponentId(42);
        let schema = SchemaBuilder::<f32> {
            component_type: cid,
            fields: Vec::new(),
            row_ops: test_row_ops_f32(),
            _phantom: PhantomData,
        }
        .field("x", |c: &f32| c, |c: &mut f32| c, ReplicationEncoding::Pod, ReplicationCondition::Always)
        .field("y", |c: &f32| c, |c: &mut f32| c, ReplicationEncoding::Pod, ReplicationCondition::SimulatedOnly)
        .build();

        assert_eq!(schema.component_type, cid);
        assert_eq!(schema.fields.len(), 2);
        assert_eq!(schema.fields[0].field_index, 0);
        assert_eq!(schema.fields[1].field_index, 1);
        assert_eq!(schema.fields[1].condition, ReplicationCondition::SimulatedOnly);
    }

    #[test]
    fn schema_builder_event_field() {
        let schema = SchemaBuilder::<f32> {
            component_type: ComponentId(1),
            fields: Vec::new(),
            row_ops: test_row_ops_f32(),
            _phantom: PhantomData,
        }
        .event("on_foo", ReplicationCondition::Multicast, EventChannel::Unreliable)
        .build();

        assert_eq!(schema.fields.len(), 1);
        match &schema.fields[0].encoding {
            ReplicationEncoding::Event => {}
            _ => panic!("expected Event encoding"),
        }
        assert_eq!(schema.fields[0].event_channel, Some(EventChannel::Unreliable));
    }

    #[test]
    fn registry_register_and_lookup() {
        let mut reg = ReplicationRegistry::new();
        let cid = crate::component::component_id::<f32>();
        let builder = reg.register::<f32>();
        reg.insert(builder);
        assert!(reg.schema(cid).is_some());
        assert!(reg.schema(ComponentId(999)).is_none());
    }

    #[test]
    fn registry_handshake_round_trip() {
        let mut reg = ReplicationRegistry::new();

        let b1 = reg.register::<f32>();
        reg.insert(b1);

        let msg = reg.handshake_message();
        let reg2 = ReplicationRegistry::from_handshake(&msg).unwrap();

        assert_eq!(reg.schemas.len(), reg2.schemas.len());
        for (cid, s1) in &reg.schemas {
            let s2 = reg2.schema(*cid).unwrap();
            assert_eq!(s1.fields.len(), s2.fields.len());
        }
    }

    #[test]
    fn registry_handshake_empty() {
        let reg = ReplicationRegistry::new();
        let msg = reg.handshake_message();
        let reg2 = ReplicationRegistry::from_handshake(&msg).unwrap();
        assert_eq!(reg2.schemas.len(), 0);
    }

    #[test]
    fn registry_handshake_invalid_truncated() {
        let result = ReplicationRegistry::from_handshake(&[0x01, 0x00, 0x00, 0x00]);
        assert!(result.is_err());
        assert_eq!(result.unwrap_err(), ErrorCode::InvalidData);
    }

    /// Regression test for a fuzz-discovered off-by-3 in `from_handshake`'s
    /// per-field truncation check: it required 10 bytes remaining per field
    /// but only ever consumes 7 (field_index:4 + encoding:1 + condition:1 +
    /// event_channel:1), so a well-formed handshake whose LAST field landed
    /// exactly at the buffer's end was rejected as truncated.
    #[test]
    fn registry_handshake_last_field_at_exact_buffer_end() {
        let mut reg = ReplicationRegistry::new();
        let builder = reg.register::<f32>();
        reg.insert(builder.whole_field("val", ReplicationEncoding::Pod, ReplicationCondition::Always));

        let msg = reg.handshake_message();
        // The single field here is the last bytes of the buffer — exactly
        // the shape that used to trip the bug.
        let reg2 = ReplicationRegistry::from_handshake(&msg).expect("well-formed handshake must parse");
        assert_eq!(reg2.schemas.len(), 1);
    }

    #[test]
    fn encode_decode_pod_round_trip() {
        let original = vec![1u8, 2, 3, 4, 5];
        let mut buf = Vec::new();
        assert_eq!(encode_field_value(&ReplicationEncoding::Pod, &original, &mut buf), ErrorCode::Ok);
        let mut decoded = vec![0u8; 5];
        assert_eq!(decode_field_value(&ReplicationEncoding::Pod, &buf, &mut decoded), ErrorCode::Ok);
        assert_eq!(original, decoded);
    }

    #[test]
    fn encode_pod_raw_writes_bytes_directly() {
        let value = 0xDEAD_BEEFu32.to_le_bytes();
        let mut buf = [0u8; 8];
        // SAFETY: `buf` is at least as long as `value`.
        let n = unsafe { encode_pod_raw(&value, &mut buf) };
        assert_eq!(n, 4);
        assert_eq!(&buf[..4], &value);
        assert_eq!(&buf[4..], &[0u8; 4]);
    }

    #[test]
    fn encode_pod_raw_into_exact_size_buffer() {
        let value = [1u8, 2, 3];
        let mut buf = [0u8; 3];
        // SAFETY: `buf` is at least as long as `value`.
        let n = unsafe { encode_pod_raw(&value, &mut buf) };
        assert_eq!(n, 3);
        assert_eq!(buf, value);
    }

    #[test]
    fn apply_with_scratch_reuses_buffer_across_calls() {
        crate::link_profiler();
        let mut world = crate::World::new();
        let e = world.spawn();
        world.insert(e, 1.0f32);

        let mut reg = ReplicationRegistry::new();
        let cid = crate::component::component_id::<f32>();
        let builder = reg.register::<f32>();
        reg.insert(builder.whole_field("val", ReplicationEncoding::Pod, ReplicationCondition::Always));

        let mut scratch = Vec::new();
        for v in [1.0f32, 2.0, 3.0] {
            let delta = Delta {
                frame: 0, base_frame: 0,
                spawned: vec![], despawned: vec![],
                component_deltas: vec![ComponentDelta {
                    entity: e, component_type: cid,
                    field_data: vec![v.to_le_bytes().to_vec()],
                }],
                events: vec![],
            };
            assert_eq!(delta.apply_with_scratch(&mut world, &reg, &mut scratch), Ok(()));
            assert_eq!(*world.get::<f32>(e).unwrap(), v);
        }
    }

    #[test]
    fn encode_decode_gpu_handle_round_trip() {
        let original = 42u64.to_le_bytes().to_vec();
        let mut buf = Vec::new();
        assert_eq!(encode_field_value(&ReplicationEncoding::GpuHandle, &original, &mut buf), ErrorCode::Ok);
        let mut decoded = vec![0u8; 8];
        assert_eq!(decode_field_value(&ReplicationEncoding::GpuHandle, &buf, &mut decoded), ErrorCode::Ok);
        assert_eq!(original, decoded);
    }

    #[test]
    fn encode_decode_opaque_round_trip() {
        let opaque = ReplicationEncoding::Opaque {
            encode_size: |_ptr| {
                std::mem::size_of::<u64>()
            },
            encode: |ptr, buf| {
                // `ptr` comes from a `&[u8]`'s `.as_ptr()` (see
                // `encode_field_value`'s Opaque arm) — only byte-aligned,
                // not necessarily `u64`-aligned. A plain `*(ptr as *const
                // u64)` read is undefined behavior on a misaligned pointer
                // (caught by Miri); `read_unaligned` is the correct,
                // portable way to read a differently-typed value through a
                // pointer with weaker alignment.
                // SAFETY: `ptr` points at the 8 bytes of the encoded `u64`, and the read is unaligned.
                let val = unsafe { (ptr as *const u64).read_unaligned() };
                buf.copy_from_slice(&val.to_le_bytes());
                ErrorCode::Ok
            },
            decode: |data, dst| {
                let val = u64::from_le_bytes([data[0], data[1], data[2], data[3], data[4], data[5], data[6], data[7]]);
                // Same alignment caveat as `encode` above, for `dst`.
                // SAFETY: `dst` points at an 8-byte buffer, and the write is unaligned.
                unsafe { (dst as *mut u64).write_unaligned(val) };
                ErrorCode::Ok
            },
        };

        let original = 0xDEAD_BEEFu64;
        let bytes = original.to_le_bytes();
        let mut buf = Vec::new();
        assert_eq!(encode_field_value(&opaque, &bytes, &mut buf), ErrorCode::Ok);
        let mut decoded = vec![0u8; 8];
        assert_eq!(decode_field_value(&opaque, &buf, &mut decoded), ErrorCode::Ok);
        let result = u64::from_le_bytes(decoded.try_into().unwrap());
        assert_eq!(result, original);
    }

    // ── R3: Relevance, conditions, authority ────────────────────────

    #[test]
    fn condition_passes_always() {
        assert!(condition_passes(&ReplicationCondition::Always, &Ownership::Server, &ClientId(0)));
        assert!(condition_passes(&ReplicationCondition::Always, &Ownership::Client(ClientId(1)), &ClientId(0)));
    }

    #[test]
    fn condition_passes_owner_only() {
        let owner = Ownership::Client(ClientId(42));
        assert!(condition_passes(&ReplicationCondition::OwnerOnly, &owner, &ClientId(42)));
        assert!(!condition_passes(&ReplicationCondition::OwnerOnly, &owner, &ClientId(7)));
        assert!(!condition_passes(&ReplicationCondition::OwnerOnly, &Ownership::Server, &ClientId(0)));
    }

    #[test]
    fn condition_passes_skip_owner() {
        let owner = Ownership::Client(ClientId(42));
        assert!(!condition_passes(&ReplicationCondition::SkipOwner, &owner, &ClientId(42)));
        assert!(condition_passes(&ReplicationCondition::SkipOwner, &owner, &ClientId(7)));
    }

    #[test]
    fn condition_passes_simulated() {
        let owner = Ownership::Client(ClientId(42));
        assert!(!condition_passes(&ReplicationCondition::SimulatedOnly, &owner, &ClientId(42)));
        assert!(condition_passes(&ReplicationCondition::SimulatedOnly, &owner, &ClientId(7)));
        assert!(condition_passes(&ReplicationCondition::SimulatedOnly, &Ownership::Server, &ClientId(0)));
    }

    #[test]
    fn condition_passes_autonomous() {
        let owner = Ownership::Client(ClientId(42));
        assert!(condition_passes(&ReplicationCondition::AutonomousOnly, &owner, &ClientId(42)));
        assert!(!condition_passes(&ReplicationCondition::AutonomousOnly, &owner, &ClientId(7)));
        assert!(!condition_passes(&ReplicationCondition::AutonomousOnly, &Ownership::Server, &ClientId(0)));
    }

    #[test]
    fn condition_passes_authority_flags() {
        assert!(condition_passes(&ReplicationCondition::ServerAuthority, &Ownership::Server, &ClientId(0)));
        assert!(condition_passes(&ReplicationCondition::ClientAuthority, &Ownership::Server, &ClientId(0)));
        assert!(condition_passes(&ReplicationCondition::Multicast, &Ownership::Server, &ClientId(0)));
    }

    #[test]
    fn condition_passes_initial_and_rpc_always_false() {
        assert!(!condition_passes(&ReplicationCondition::InitialOnly, &Ownership::Server, &ClientId(0)));
        assert!(!condition_passes(&ReplicationCondition::ServerToClient, &Ownership::Server, &ClientId(0)));
        assert!(!condition_passes(&ReplicationCondition::ClientToServer, &Ownership::Server, &ClientId(0)));
    }

    #[test]
    fn authority_table_owner_of() {
        let mut at = AuthorityTable::new();
        let e1 = make_entity(0, 1);
        let e2 = make_entity(1, 1);
        assert_eq!(at.owner_of(e1), Ownership::Server); // default
        at.set_entity_owner(e1, Ownership::Client(ClientId(7)));
        assert_eq!(at.owner_of(e1), Ownership::Client(ClientId(7)));
        assert_eq!(at.owner_of(e2), Ownership::Server); // unset
    }

    #[test]
    fn authority_table_can_write_respects_entity_owner() {
        let mut at = AuthorityTable::new();
        let e = make_entity(0, 1);
        at.set_entity_owner(e, Ownership::Client(ClientId(5)));
        assert!(at.can_write(e, ComponentId(1), 0, ClientId(5)));
        assert!(!at.can_write(e, ComponentId(1), 0, ClientId(9)));
        // Server cannot write to a client-owned entity.
        assert!(!at.can_write(e, ComponentId(1), 0, ClientId(0)));
    }

    #[test]
    fn authority_table_can_write_field_override_takes_precedence() {
        let mut at = AuthorityTable::new();
        let e = make_entity(0, 1);
        at.set_entity_owner(e, Ownership::Client(ClientId(5)));
        at.set_field_owner(e, ComponentId(1), 0, Ownership::Shared);
        // Field override: anyone can write field 0.
        assert!(at.can_write(e, ComponentId(1), 0, ClientId(99)));
        // Different field still uses entity-level.
        assert!(!at.can_write(e, ComponentId(1), 1, ClientId(99)));
    }

    #[test]
    fn resolve_conflict_picks_higher_client_id() {
        let mut at = AuthorityTable::new();
        let e = make_entity(0, 1);
        let cid = ComponentId(1);

        let delta_a = Delta {
            frame: 10, base_frame: 9,
            spawned: vec![(e, vec![1])],
            despawned: vec![],
            component_deltas: vec![ComponentDelta { entity: e, component_type: cid, field_data: vec![vec![1]] }],
            events: vec![],
        };
        let delta_b = Delta {
            frame: 10, base_frame: 9,
            spawned: vec![],
            despawned: vec![],
            component_deltas: vec![ComponentDelta { entity: e, component_type: cid, field_data: vec![vec![2]] }],
            events: vec![],
        };

        // client_b (higher ID) wins.
        let merged = AuthorityTable::resolve_conflict(&at, &delta_a, ClientId(1), &delta_b, ClientId(2));
        assert_eq!(merged.component_deltas[0].field_data[0], vec![2]);
        assert_eq!(merged.spawned.len(), 1);
    }

    #[test]
    fn resolve_conflict_merges_spawns_from_both() {
        let at = AuthorityTable::new();
        let e1 = make_entity(0, 1);
        let e2 = make_entity(1, 1);
        let delta_a = Delta {
            frame: 1, base_frame: 0,
            spawned: vec![(e1, vec![])],
            despawned: vec![],
            component_deltas: vec![],
            events: vec![],
        };
        let delta_b = Delta {
            frame: 1, base_frame: 0,
            spawned: vec![(e2, vec![])],
            despawned: vec![],
            component_deltas: vec![],
            events: vec![],
        };
        let merged = AuthorityTable::resolve_conflict(&at, &delta_a, ClientId(1), &delta_b, ClientId(2));
        assert_eq!(merged.spawned.len(), 2);
    }

    #[test]
    fn relevance_set_condition_filter() {
        let mut set = RelevanceSet::new();
        let e = make_entity(0, 1);
        set.add(e);

        let mut authority = AuthorityTable::new();
        authority.set_entity_owner(e, Ownership::Client(ClientId(42)));

        let mut reg = ReplicationRegistry::new();
        let f32_cid = crate::component::component_id::<f32>();
        let builder = reg.register::<f32>();
        let builder = builder.whole_field("test", ReplicationEncoding::Pod, ReplicationCondition::SimulatedOnly);
        reg.insert(builder);

        let delta = Delta {
            frame: 1, base_frame: 0,
            spawned: vec![],
            despawned: vec![],
            component_deltas: vec![ComponentDelta { entity: e, component_type: f32_cid, field_data: vec![vec![1]] }],
            events: vec![],
        };

        // Different client (not owner) — SimulatedOnly passes because client != owner.
        let view = set.filter(&delta, &authority, &reg, ClientId(7));
        assert_eq!(view.component_deltas.len(), 1);

        // Owner client — SimulatedOnly fails because client == owner.
        let view = set.filter(&delta, &authority, &reg, ClientId(42));
        assert_eq!(view.component_deltas.len(), 0);
    }

    #[derive(Default)]
    struct Pawn {
        health: f32,
        aim: f32,
        secret: f32,
    }

    fn pawn_registry() -> ReplicationRegistry {
        let mut reg = ReplicationRegistry::new();
        let builder = reg
            .register::<Pawn>()
            .field(
                "health",
                |p| &p.health,
                |p| &mut p.health,
                ReplicationEncoding::Pod,
                ReplicationCondition::ServerAuthority,
            )
            .field(
                "aim",
                |p| &p.aim,
                |p| &mut p.aim,
                ReplicationEncoding::Pod,
                ReplicationCondition::ClientAuthority,
            )
            .field(
                "secret",
                |p| &p.secret,
                |p| &mut p.secret,
                ReplicationEncoding::Pod,
                ReplicationCondition::OwnerOnly,
            )
            .event(
                "shoot",
                ReplicationCondition::ClientToServer,
                EventChannel::ReliableOrdered,
            );
        reg.insert(builder);
        reg
    }

    fn pawn_delta(entity: Entity) -> Delta {
        Delta {
            frame: 1, base_frame: 0,
            spawned: vec![],
            despawned: vec![],
            component_deltas: vec![ComponentDelta {
                entity,
                component_type: crate::component::component_id::<Pawn>(),
                field_data: [1.0f32, 2.0, 3.0]
                    .iter()
                    .map(|v| v.to_le_bytes().to_vec())
                    .collect(),
            }],
            events: vec![],
        }
    }

    #[test]
    fn a_view_hides_fields_not_components_and_can_be_sent() {
        let reg = pawn_registry();
        let e = make_entity(0, 1);
        let mut set = RelevanceSet::new();
        set.add(e);
        let mut authority = AuthorityTable::new();
        authority.set_entity_owner(e, Ownership::Client(ClientId(1)));
        let delta = pawn_delta(e);

        let other = view_to_bytes(&set.filter(&delta, &authority, &reg, ClientId(2)), 1, 0);
        let other = Delta::from_bytes(&other).unwrap();
        let fields = &other.component_deltas[0].field_data;
        assert!(!fields[0].is_empty() && !fields[1].is_empty() && fields[2].is_empty());

        let owner = set.filter(&delta, &authority, &reg, ClientId(1));
        assert!(owner.component_deltas[0]
            .field_data
            .iter()
            .all(|f| !f.is_empty()));
    }

    #[test]
    fn a_snapshot_reads_back_and_restores_a_world() {
        crate::link_profiler();
        let reg = pawn_registry();
        let mut world = crate::World::new();
        let e = world.spawn();
        world.insert(e, Pawn::default());
        let bytes = Snapshot::capture_full(&world, &reg, 9).to_bytes();
        let read = Snapshot::from_bytes(&bytes).unwrap();
        assert_eq!(read.frame, 9);
        assert_eq!(read.to_bytes(), bytes);
        let mut other = crate::World::new();
        read.restore_to_world(&mut other, &reg).unwrap();
        assert!(other.get::<Pawn>(e).is_some());
        for cut in 0..bytes.len() {
            assert!(Snapshot::from_bytes(&bytes[..cut]).is_none());
        }
    }

    #[test]
    fn a_snapshot_past_the_slot_limit_is_refused() {
        let reg = pawn_registry();
        let mut world = crate::World::new();
        world.set_replication_slot_limit(4);
        let snapshot = Snapshot {
            frame: 1,
            entities: vec![EntitySnapshot { entity: make_entity(1000, 0), components: Vec::new() }],
            cell_rows: Vec::new(),
        };
        assert!(matches!(
            snapshot.restore_to_world(&mut world, &reg),
            Err(ErrorCode::SlotLimit { .. })
        ));
    }

    #[test]
    fn split_parts_stay_within_the_budget_and_keep_everything() {
        let delta = spawns(0..100);
        let parts = delta.split(200);
        assert!(parts.len() > 1);
        assert!(parts.iter().all(|p| p.to_bytes().len() <= 200));
        let spawned: Vec<_> = parts.iter().flat_map(|p| p.spawned.clone()).collect();
        assert_eq!(spawned, delta.spawned);
        assert_eq!(delta.split(usize::MAX).len(), 1);
    }

    #[test]
    fn the_applicator_refuses_old_frames_and_reports_lost_ones() {
        use pulsar_scenedb::replication::{Applied, DeltaApplicator};
        let reg = pawn_registry();
        let mut world = crate::World::new();
        let mut applicator = DeltaApplicator::default();
        let mut at = |frame: u64| {
            let mut delta = spawns([]);
            delta.frame = frame;
            delta.base_frame = frame - 1;
            applicator.apply(&delta, &mut world, &reg).unwrap()
        };
        assert_eq!(at(5), Applied::Applied);
        assert_eq!(at(5), Applied::Applied);
        assert_eq!(at(6), Applied::Applied);
        assert_eq!(at(4), Applied::Stale);
        assert_eq!(at(8), Applied::Missed);
        assert_eq!(at(7), Applied::Applied);
    }

    #[test]
    fn an_event_batch_reads_back_and_refuses_state() {
        use pulsar_scenedb::replication::EventBatch;
        let batch = EventBatch {
            frame: 3,
            events: vec![ReplicatedEvent {
                entity: make_entity(1, 0),
                component_type: ComponentId(2),
                event_field: 0,
                payload: vec![1, 2, 3],
                channel: EventChannel::Unreliable,
                target_client: Some(ClientId(9)),
            }],
        };
        let read = EventBatch::from_bytes(&batch.to_bytes()).unwrap();
        assert_eq!((read.frame, read.events.len()), (3, 1));
        assert_eq!(read.events[0].payload, vec![1, 2, 3]);
        assert!(EventBatch::from_bytes(&spawns([1]).to_bytes()).is_none());
    }

    #[test]
    fn a_client_writes_only_what_it_owns_and_the_schema_leaves_to_it() {
        crate::link_profiler();
        let reg = pawn_registry();
        let mut world = crate::World::new();
        let e = world.spawn();
        world.insert(e, Pawn::default());
        let mut authority = AuthorityTable::new();
        authority.set_entity_owner(e, Ownership::Client(ClientId(1)));
        let mut delta = pawn_delta(e);
        delta.despawned.push(e);

        let refused = delta
            .apply_from_client(&mut world, &reg, &authority, ClientId(2))
            .unwrap();
        assert_eq!(refused, 4);
        assert_eq!(world.get::<Pawn>(e).unwrap().aim, 0.0);

        let refused = delta
            .apply_from_client(&mut world, &reg, &authority, ClientId(1))
            .unwrap();
        assert_eq!(refused, 3);
        let pawn = world.get::<Pawn>(e).unwrap();
        assert_eq!((pawn.health, pawn.aim, pawn.secret), (0.0, 2.0, 0.0));
    }

    fn spawns(indices: impl IntoIterator<Item = u32>) -> Delta {
        let spawned = indices
            .into_iter()
            .map(|i| (make_entity(i, 0), Vec::new()))
            .collect();
        Delta {
            frame: 1,
            base_frame: 0,
            spawned,
            despawned: vec![],
            component_deltas: vec![],
            events: vec![],
        }
    }

    /// Every free slot is listed once, and nothing else is.
    fn assert_free_list(world: &crate::World) {
        let mut listed = world.free_slots.clone();
        listed.sort_unstable();
        let free: Vec<u32> = (0..world.entity_slots.len() as u32)
            .filter(|&i| world.entity_slots[i as usize].row == FREE_ROW)
            .collect();
        assert_eq!(listed, free);
    }

    /// A new client of a long-running server: its first delta names indices far past its empty
    /// table, in any order, with gaps.
    #[test]
    #[cfg_attr(miri, ignore = "too slow under Miri")]
    fn a_new_receiver_takes_high_and_sparse_indices() {
        let mut world = crate::World::new();
        let indices = [3_000_000u32, 2, 1_500_000];
        spawns(indices)
            .apply(&mut world, &ReplicationRegistry::new())
            .unwrap();
        for i in indices {
            assert!(world.is_alive(make_entity(i, 0)));
        }
        assert_eq!(world.entity_slots.len(), 3_000_001);
        assert_free_list(&world);
        let local = world.spawn();
        assert!(!indices.contains(&local.index()));
    }

    #[test]
    fn a_malformed_field_changes_nothing() {
        let mut reg = ReplicationRegistry::new();
        let builder = reg.register::<String>();
        reg.insert(builder.whole_field(
            "name",
            ReplicationEncoding::Serialized,
            ReplicationCondition::Always,
        ));
        let cid = crate::component::component_id::<String>();
        let mut world = crate::World::new();
        spawns([0]).apply(&mut world, &reg).unwrap();

        let mut delta = spawns([1]);
        delta.despawned.push(make_entity(0, 0));
        delta.component_deltas.push(ComponentDelta {
            entity: make_entity(1, 0),
            component_type: cid,
            field_data: vec![vec![0xff]],
        });
        assert_eq!(delta.apply(&mut world, &reg), Err(ErrorCode::InvalidData));
        assert!(world.is_alive(make_entity(0, 0)));
        assert!(!world.is_alive(make_entity(1, 0)));
    }

    #[test]
    fn replicate_check_agrees_with_replicate_decode() {
        type T = Vec<Option<String>>;
        let mut good = Vec::new();
        vec![None, Some("a".to_string())].replicate_encode(&mut good);
        for len in 0..=good.len() {
            let mut bytes = good[..len].to_vec();
            assert_eq!(
                T::replicate_check(&bytes),
                T::replicate_decode(&bytes).map(drop)
            );
            if let Some(last) = bytes.last_mut() {
                *last = 0xff;
                assert_eq!(
                    T::replicate_check(&bytes),
                    T::replicate_decode(&bytes).map(drop)
                );
            }
        }
    }

    #[test]
    fn a_spawn_past_the_slot_limit_changes_nothing() {
        let reg = ReplicationRegistry::new();
        let mut world = crate::World::new();
        assert_eq!(
            world.replication_slot_limit(),
            crate::World::DEFAULT_REPLICATION_SLOT_LIMIT
        );
        spawns([0]).apply(&mut world, &reg).unwrap();
        world.set_replication_slot_limit(100);

        for index in [100, u32::MAX] {
            let mut delta = spawns([5, index]);
            delta.despawned.push(make_entity(0, 0));
            assert_eq!(
                delta.apply(&mut world, &reg),
                Err(ErrorCode::SlotLimit { index, limit: 100 })
            );
            assert_eq!(world.entity_slots.len(), 1);
            assert!(world.is_alive(make_entity(0, 0)));
        }

        // The last slot under the limit fits, and a refused delta applies once it is raised.
        spawns([99]).apply(&mut world, &reg).unwrap();
        world.set_replication_slot_limit(101);
        spawns([100]).apply(&mut world, &reg).unwrap();
        assert!(world.is_alive(make_entity(100, 0)));
    }

    #[test]
    fn slots_the_table_already_has_ignore_the_limit() {
        crate::link_profiler();
        let mut world = crate::World::new();
        let held: Vec<_> = (0..10).map(|_| world.spawn()).collect();
        world.set_replication_slot_limit(0);
        spawns([held[9].index()])
            .apply(&mut world, &ReplicationRegistry::new())
            .unwrap();
        assert!(world.is_alive(make_entity(9, 0)));
        assert_free_list(&world);
    }

    #[test]
    fn the_free_list_holds_after_reused_and_repeated_slots() {
        crate::link_profiler();
        let reg = ReplicationRegistry::new();
        let mut world = crate::World::new();
        spawns([8]).apply(&mut world, &reg).unwrap();
        // A free slot, the occupied one, and each of them twice in one delta.
        spawns([3, 8, 3, 8]).apply(&mut world, &reg).unwrap();
        assert_free_list(&world);

        // A spawn of an unknown component refuses the whole delta: no despawn, no earlier spawn.
        let slots = world.entity_slots.len();
        let mut delta = spawns([4, 9]);
        delta.despawned.push(make_entity(8, 0));
        delta.spawned[1].1 = encode_archetype_key(&[ComponentId(u32::MAX)]);
        assert_eq!(delta.apply(&mut world, &reg), Err(ErrorCode::InvalidData));
        assert!(!world.is_alive(make_entity(4, 0)));
        assert!(world.is_alive(make_entity(8, 0)));
        assert_eq!(world.entity_slots.len(), slots);
        assert_free_list(&world);
    }

    #[test]
    fn an_unknown_event_channel_is_refused() {
        let mut delta = pawn_delta(make_entity(0, 1));
        delta.component_deltas.clear();
        delta.events.push(ReplicatedEvent {
            entity: make_entity(0, 1),
            component_type: crate::component::component_id::<Pawn>(),
            event_field: 3,
            payload: vec![],
            channel: EventChannel::ReliableOrdered,
            target_client: None,
        });
        let mut bytes = delta.to_bytes();
        let channel = bytes.len() - 2;
        for unknown in [2, u8::MAX] {
            bytes[channel] = unknown;
            assert!(Delta::from_bytes(&bytes).is_none());
        }
    }

    /// The bytes older peers send and read: changing them breaks a mixed session without an error.
    #[test]
    fn event_channel_bytes_of_a_delta_are_unchanged() {
        for (byte, channel) in [
            (0, EventChannel::ReliableOrdered),
            (1, EventChannel::Unreliable),
        ] {
            let mut delta = pawn_delta(make_entity(0, 1));
            delta.component_deltas.clear();
            delta.events.push(ReplicatedEvent {
                entity: make_entity(0, 1),
                component_type: crate::component::component_id::<Pawn>(),
                event_field: 3,
                payload: vec![],
                channel,
                target_client: None,
            });
            let bytes = delta.to_bytes();
            assert_eq!(bytes[bytes.len() - 2], byte);
            let decoded = Delta::from_bytes(&bytes).unwrap();
            assert_eq!(decoded.events[0].channel, channel);
        }
    }

    #[test]
    fn relevance_set_spawns_always_pass() {
        let set = RelevanceSet::new(); // empty
        let delta = Delta {
            frame: 1, base_frame: 0,
            spawned: vec![(make_entity(0, 1), vec![])],
            despawned: vec![],
            component_deltas: vec![],
            events: vec![],
        };
        let view = set.filter(&delta, &AuthorityTable::new(), &ReplicationRegistry::new(), ClientId(0));
        // Spawns pass through even with empty relevance set.
        assert_eq!(view.spawned.len(), 1);
    }

    #[test]
    fn multi_client_relevance_filter() {
        let e1 = make_entity(0, 1);
        let e2 = make_entity(1, 1);
        let e3 = make_entity(2, 1);
        let cid = crate::component::component_id::<f32>();

        let mut authority = AuthorityTable::new();
        authority.set_entity_owner(e1, Ownership::Client(ClientId(100)));
        authority.set_entity_owner(e2, Ownership::Client(ClientId(200)));
        // e3 has no owner (defaults to Server)

        // Client 100: only e1 and e3 are relevant.
        let mut set_a = RelevanceSet::new();
        set_a.add(e1);
        set_a.add(e3);

        // Client 200: only e2 and e3 are relevant.
        let mut set_b = RelevanceSet::new();
        set_b.add(e2);
        set_b.add(e3);

        let delta = Delta {
            frame: 5, base_frame: 4,
            spawned: vec![(e1, vec![]), (e2, vec![]), (e3, vec![])],
            despawned: vec![],
            component_deltas: vec![
                ComponentDelta { entity: e1, component_type: cid, field_data: vec![vec![10]] },
                ComponentDelta { entity: e2, component_type: cid, field_data: vec![vec![20]] },
                ComponentDelta { entity: e3, component_type: cid, field_data: vec![vec![30]] },
            ],
            events: vec![],
        };

        let reg = ReplicationRegistry::new(); // no schema means conditions always pass (empty fields)

        let view_a = set_a.filter(&delta, &authority, &reg, ClientId(100));
        assert_eq!(view_a.component_deltas.len(), 2); // e1 + e3
        assert!(view_a.component_deltas.iter().any(|cd| cd.entity == e1));
        assert!(view_a.component_deltas.iter().any(|cd| cd.entity == e3));
        assert!(!view_a.component_deltas.iter().any(|cd| cd.entity == e2));

        let view_b = set_b.filter(&delta, &authority, &reg, ClientId(200));
        assert_eq!(view_b.component_deltas.len(), 2); // e2 + e3
        assert!(view_b.component_deltas.iter().any(|cd| cd.entity == e2));
        assert!(view_b.component_deltas.iter().any(|cd| cd.entity == e3));
        assert!(!view_b.component_deltas.iter().any(|cd| cd.entity == e1));
    }

    #[test]
    fn shared_conflict_resolution_two_writes() {
        let at = AuthorityTable::new();
        let e = make_entity(0, 1);
        let cid = ComponentId(99);

        let delta_a = Delta {
            frame: 10, base_frame: 9,
            spawned: vec![],
            despawned: vec![],
            component_deltas: vec![ComponentDelta { entity: e, component_type: cid, field_data: vec![vec![10]] }],
            events: vec![],
        };
        let delta_b = Delta {
            frame: 10, base_frame: 9,
            spawned: vec![],
            despawned: vec![],
            component_deltas: vec![ComponentDelta { entity: e, component_type: cid, field_data: vec![vec![20]] }],
            events: vec![],
        };

        // Higher ClientId wins: client_b (200) beats client_a (100).
        let merged = AuthorityTable::resolve_conflict(&at, &delta_a, ClientId(100), &delta_b, ClientId(200));
        assert_eq!(merged.component_deltas[0].field_data[0], vec![20]);

        // Reversed: client_a (200) now beats client_b (100).
        let merged = AuthorityTable::resolve_conflict(&at, &delta_b, ClientId(100), &delta_a, ClientId(200));
        assert_eq!(merged.component_deltas[0].field_data[0], vec![10]);
    }

    // ── EntityCellMap ───────────────────────────────────────────────

    #[test]
    fn entity_cell_map_round_trips() {
        let mut map = EntityCellMap::new();
        let e = make_entity(3, 1);
        map.insert(e, 2, 5);
        assert_eq!(map.entity_at(2, 5), Some(e));
        assert_eq!(map.cell_of(e), Some((2, 5)));
        assert_eq!(map.len(), 1);
    }

    #[test]
    fn entity_cell_map_remove_clears_both_directions() {
        let mut map = EntityCellMap::new();
        let e = make_entity(0, 1);
        map.insert(e, 1, 1);
        map.remove(e);
        assert_eq!(map.entity_at(1, 1), None);
        assert_eq!(map.cell_of(e), None);
        assert!(map.is_empty());
    }

    #[test]
    fn entity_cell_map_reinsert_moves_entity_and_frees_old_slot() {
        let mut map = EntityCellMap::new();
        let e = make_entity(0, 1);
        map.insert(e, 0, 0);
        map.insert(e, 3, 7); // entity moved to a new cell/row
        assert_eq!(map.entity_at(0, 0), None, "old slot vacated");
        assert_eq!(map.entity_at(3, 7), Some(e));
        assert_eq!(map.cell_of(e), Some((3, 7)));
        assert_eq!(map.len(), 1);
    }

    #[test]
    fn entity_cell_map_reinsert_slot_evicts_old_entity() {
        let mut map = EntityCellMap::new();
        let e1 = make_entity(0, 1);
        let e2 = make_entity(1, 1);
        map.insert(e1, 0, 0);
        map.insert(e2, 0, 0); // e2 takes over e1's slot
        assert_eq!(map.entity_at(0, 0), Some(e2));
        assert_eq!(map.cell_of(e1), None, "e1 evicted from the map entirely");
        assert_eq!(map.len(), 1);
    }

    #[test]
    fn from_frustum_mapped_resolves_entities_via_map() {
        let mut cell = SpatialCell::new(64).unwrap();
        let h = cell
            .alloc(crate::spatial::Aabb { min: [0.0; 3], max: [1.0; 3] })
            .unwrap();
        let row = cell.row_of(h).unwrap();

        let mut map = EntityCellMap::new();
        let e = make_entity(9, 1);
        map.insert(e, 0, row);

        let liveness = LivenessSnapshot::capture(cell.liveness(), cell.rows_in_use());
        let frustum = crate::spatial::Frustum {
            planes: [
                [1.0, 0.0, 0.0, 10.0], [-1.0, 0.0, 0.0, 10.0],
                [0.0, 1.0, 0.0, 10.0], [0.0, -1.0, 0.0, 10.0],
                [0.0, 0.0, 1.0, 10.0], [0.0, 0.0, -1.0, 10.0],
            ],
        };
        let mut scratch = crate::lease::Scratchpad::new();
        let set = RelevanceSet::from_frustum_mapped(&[cell], &frustum, &liveness, &mut scratch, &map);
        assert!(set.contains(e));
        assert_eq!(set.len(), 1);
    }

    // ── R4: Event / RPC channel ────────────────────────────────────────

    #[test]
    fn event_batch_struct() {
        let batch = EventBatch {
            frame: 42,
            events: vec![],
        };
        assert_eq!(batch.frame, 42);
        assert!(batch.events.is_empty());
    }

    #[test]
    fn can_send_event_client_to_server() {
        // ClientToServer: always sendable (server will receive it).
        assert!(can_send_event(&ReplicationCondition::ClientToServer, ClientId(1), ClientId(0)));
        assert!(can_send_event(&ReplicationCondition::ClientToServer, ClientId(1), ClientId(2)));
    }

    #[test]
    fn can_send_event_server_to_client() {
        // ServerToClient: only send if sender == recipient (server targeting itself
        // isn't useful, but the primitive just checks equality).
        assert!(can_send_event(&ReplicationCondition::ServerToClient, ClientId(5), ClientId(5)));
        assert!(!can_send_event(&ReplicationCondition::ServerToClient, ClientId(5), ClientId(7)));
    }

    #[test]
    fn can_send_event_multicast() {
        // Multicast: send to everyone except sender.
        assert!(can_send_event(&ReplicationCondition::Multicast, ClientId(1), ClientId(2)));
        assert!(!can_send_event(&ReplicationCondition::Multicast, ClientId(1), ClientId(1)));
    }

    #[test]
    fn events_to_batch_filters_by_direction() {
        let e1 = make_entity(0, 1);
        let f32_cid = crate::component::component_id::<f32>();

        let mut reg = ReplicationRegistry::new();
        let builder = reg.register::<f32>();
        let builder = builder
            .event("rpc", ReplicationCondition::ClientToServer, EventChannel::ReliableOrdered);
        reg.insert(builder);

        let ev = ReplicatedEvent {
            entity: e1,
            component_type: f32_cid,
            event_field: 0,
            payload: vec![1, 2, 3],
            channel: EventChannel::ReliableOrdered,
            target_client: None,
        };

        let delta = Delta {
            frame: 5, base_frame: 4,
            spawned: vec![],
            despawned: vec![],
            component_deltas: vec![],
            events: vec![ev],
        };

        // Build DeltaView directly (no relevance filtering needed for direction tests).
        let view = DeltaView {
            spawned: &delta.spawned,
            despawned: &delta.despawned,
            component_deltas: delta.component_deltas.iter().map(Cow::Borrowed).collect(),
            events: delta.events.iter().collect(),
        };

        // A client sending to the server (client 1 → server 0) with ClientToServer should pass.
        let batch = events_to_batch(&view, 5, &reg, ClientId(1), ClientId(0));
        assert!(batch.is_some());
        assert_eq!(batch.unwrap().events.len(), 1);
    }

    #[test]
    fn events_to_batch_filters_out_multicast_to_self() {
        let f32_cid = crate::component::component_id::<f32>();

        let mut reg = ReplicationRegistry::new();
        let builder = reg.register::<f32>();
        let builder = builder
            .event("rpc", ReplicationCondition::Multicast, EventChannel::Unreliable);
        reg.insert(builder);

        let ev = ReplicatedEvent {
            entity: make_entity(0, 1),
            component_type: f32_cid,
            event_field: 0,
            payload: vec![],
            channel: EventChannel::Unreliable,
            target_client: None,
        };

        let delta = Delta {
            frame: 1, base_frame: 0,
            spawned: vec![],
            despawned: vec![],
            component_deltas: vec![],
            events: vec![ev],
        };

        let view = DeltaView {
            spawned: &delta.spawned,
            despawned: &delta.despawned,
            component_deltas: delta.component_deltas.iter().map(Cow::Borrowed).collect(),
            events: delta.events.iter().collect(),
        };

        // Sending to self: Multicast should be filtered out.
        let batch = events_to_batch(&view, 1, &reg, ClientId(5), ClientId(5));
        assert!(batch.is_none());

        // Sending to another client: should pass.
        let batch = events_to_batch(&view, 1, &reg, ClientId(5), ClientId(7));
        assert!(batch.is_some());
    }

    #[test]
    fn events_order_is_preserved_within_frame() {
        let e = make_entity(0, 1);
        let cid = ComponentId(20);

        let mut tracker = ChangeTracker::new();
        for i in 0..5u8 {
            tracker.record_event(ReplicatedEvent {
                entity: e,
                component_type: cid,
                event_field: i as u32,
                payload: vec![i],
                channel: EventChannel::ReliableOrdered,
                target_client: None,
            });
        }

        let mut reg = ReplicationRegistry::new();
        let builder = reg.register::<f32>();
        let builder = builder
            .event("ev0", ReplicationCondition::Multicast, EventChannel::ReliableOrdered)
            .event("ev1", ReplicationCondition::Multicast, EventChannel::ReliableOrdered)
            .event("ev2", ReplicationCondition::Multicast, EventChannel::ReliableOrdered)
            .event("ev3", ReplicationCondition::Multicast, EventChannel::ReliableOrdered)
            .event("ev4", ReplicationCondition::Multicast, EventChannel::ReliableOrdered);
        reg.insert(builder);

        let (delta, _) = tracker.drain(&test_schema(cid), ClientId(0), &AuthorityTable::new());
        assert_eq!(delta.events.len(), 5);
        for (i, ev) in delta.events.iter().enumerate() {
            assert_eq!(ev.event_field, i as u32);
            assert_eq!(ev.payload, vec![i as u8]);
        }
    }

    #[test]
    fn event_encoding_excluded_from_state_deltas() {
        // Event encoding should produce no bytes in the buffer.
        let mut buf = Vec::new();
        assert_eq!(encode_field_value(&ReplicationEncoding::Event, &[1, 2, 3], &mut buf), ErrorCode::Ok);
        assert!(buf.is_empty());
    }

    #[test]
    fn event_channel_marking_is_preserved() {
        let ev = ReplicatedEvent {
            entity: make_entity(0, 1),
            component_type: ComponentId(1),
            event_field: 0,
            payload: vec![],
            channel: EventChannel::Unreliable,
            target_client: None,
        };
        assert_eq!(ev.channel, EventChannel::Unreliable);

        let ev2 = ReplicatedEvent {
            channel: EventChannel::ReliableOrdered,
            ..ev.clone()
        };
        assert_eq!(ev2.channel, EventChannel::ReliableOrdered);
    }

    // ── R5: Snapshot + reconciliation ────────────────────────────────

    #[test]
    fn snapshot_capture_full_includes_all_entities() {
        crate::link_profiler();
        let mut world = crate::World::new();
        let e1 = world.spawn();
        let e2 = world.spawn();
        world.insert(e1, 1.0f32);
        world.insert(e2, 2.0f32);

        let reg = ReplicationRegistry::new();
        let snap = Snapshot::capture_full(&world, &reg, 7);
        assert_eq!(snap.frame, 7);
        assert_eq!(snap.entities.len(), 2);
    }

    #[test]
    fn snapshot_capture_relevant_filters_entities() {
        crate::link_profiler();
        let mut world = crate::World::new();
        let e1 = world.spawn();
        let e2 = world.spawn();

        let mut relevance = RelevanceSet::new();
        relevance.add(e1); // only e1 is relevant

        let reg = ReplicationRegistry::new();
        let snap = Snapshot::capture_relevant(&world, &reg, &relevance, 3);
        assert_eq!(snap.frame, 3);
        assert_eq!(snap.entities.len(), 1);
        assert_eq!(snap.entities[0].entity, e1);
    }

    #[test]
    fn snapshot_restore_to_world_round_trips_into_a_fresh_world() {
        crate::link_profiler();
        let mut source = crate::World::new();
        let e1 = source.spawn();
        source.insert(e1, 1.0f32);
        let e2 = source.spawn();
        source.insert(e2, 2.0f32);

        let mut reg = ReplicationRegistry::new();
        let builder = reg.register::<f32>();
        reg.insert(builder.whole_field("val", ReplicationEncoding::Pod, ReplicationCondition::Always));

        let snap = Snapshot::capture_full(&source, &reg, 7);
        assert_eq!(snap.entities.len(), 2);

        // A completely fresh World — this is the resync scenario: the
        // entities don't exist here at all until `restore_to_world`
        // reconstructs them purely from the snapshot's encoded bytes.
        let mut target = crate::World::new();
        assert_eq!(snap.restore_to_world(&mut target, &reg), Ok(()));

        assert!(target.is_alive(e1));
        assert!(target.is_alive(e2));
        assert_eq!(*target.get::<f32>(e1).unwrap(), 1.0f32);
        assert_eq!(*target.get::<f32>(e2).unwrap(), 2.0f32);
    }

    #[test]
    fn snapshot_restore_to_world_with_unregistered_component_fails_cleanly() {
        crate::link_profiler();
        let mut source = crate::World::new();
        let e = source.spawn();
        source.insert(e, 1.0f32);

        let mut reg = ReplicationRegistry::new();
        let builder = reg.register::<f32>();
        reg.insert(builder.whole_field("val", ReplicationEncoding::Pod, ReplicationCondition::Always));
        let snap = Snapshot::capture_full(&source, &reg, 1);

        // A registry that never registered `f32` — the receiving peer has
        // no local `RowOps` for that component, so restoring must fail
        // cleanly (matching `Delta::apply`'s identical contract) rather
        // than silently drop the entity or panic.
        let empty_reg = ReplicationRegistry::new();
        let mut target = crate::World::new();
        assert_eq!(snap.restore_to_world(&mut target, &empty_reg), Err(ErrorCode::InvalidData));
    }

    #[test]
    fn resync_via_snapshot_recovers_state_a_delta_gap_cannot() {
        crate::link_profiler();
        // Simulates the actual scenario `restore_to_world`'s doc describes:
        // a client that missed a run of Deltas can't reconstruct the
        // missing state from a LATER Delta alone (each Delta only carries
        // that frame's own changes), but a fresh Snapshot recovers fully.
        let mut server = crate::World::new();
        let mut reg = ReplicationRegistry::new();
        let builder = reg.register::<f32>();
        reg.insert(builder.whole_field("val", ReplicationEncoding::Pod, ReplicationCondition::Always));

        let e1 = server.spawn();
        server.insert(e1, 1.0f32);
        let e2 = server.spawn();
        server.insert(e2, 2.0f32);
        // `e3` stands in for everything the client missed while
        // disconnected (frames the client never received Deltas for).
        let e3 = server.spawn();
        server.insert(e3, 3.0f32);

        // The client only ever applied the delta that spawned e1 — frames
        // covering e2/e3 were lost. Continuing to apply new Deltas from
        // here on can only ever describe CHANGES, never fill in entities
        // the client never learned existed.
        let mut client = crate::World::new();
        let stale_blob = encode_archetype_key(&[crate::component::component_id::<f32>()]);
        let mut bytes = Vec::new();
        1.0f32.replicate_encode(&mut bytes);
        let catch_up_delta = Delta {
            frame: 1, base_frame: 0,
            spawned: vec![(e1, stale_blob)],
            despawned: vec![],
            component_deltas: vec![ComponentDelta {
                entity: e1,
                component_type: crate::component::component_id::<f32>(),
                field_data: vec![bytes],
            }],
            events: vec![],
        };
        assert_eq!(catch_up_delta.apply(&mut client, &reg), Ok(()));
        assert!(client.is_alive(e1));
        assert!(!client.is_alive(e2), "e2 was never learned about — a Delta gap can't fabricate it");

        // Resync: request and apply a fresh full snapshot instead of
        // continuing to apply Deltas the client has no baseline for.
        let snapshot = Snapshot::capture_full(&server, &reg, 10);
        assert_eq!(snapshot.restore_to_world(&mut client, &reg), Ok(()));

        assert!(client.is_alive(e1));
        assert!(client.is_alive(e2));
        assert!(client.is_alive(e3));
        assert_eq!(*client.get::<f32>(e1).unwrap(), 1.0f32);
        assert_eq!(*client.get::<f32>(e2).unwrap(), 2.0f32);
        assert_eq!(*client.get::<f32>(e3).unwrap(), 3.0f32);
    }

    #[test]
    fn delta_apply_does_not_protect_against_out_of_order_frames() {
        crate::link_profiler();
        // Documents an intentional, load-bearing contract: `Delta::apply`
        // unconditionally overwrites field values — it does NOT check
        // `delta.frame` against anything already applied. Frame ordering
        // is the transport/engine's job (see the module's "SceneDB does
        // NOT own transport" tenet), not something this method guards for
        // you. This test exists so that contract stays true on purpose,
        // not by accident — if `Delta::apply` ever starts silently
        // dropping stale frames, this test should be the one that notices.
        let mut world = crate::World::new();
        let mut reg = ReplicationRegistry::new();
        let builder = reg.register::<f32>();
        reg.insert(builder.whole_field("val", ReplicationEncoding::Pod, ReplicationCondition::Always));

        let e = world.spawn();
        world.insert(e, 0.0f32);
        let cid = crate::component::component_id::<f32>();

        let make_delta = |frame: u64, value: f32| {
            let mut bytes = Vec::new();
            value.replicate_encode(&mut bytes);
            Delta {
                frame, base_frame: frame.saturating_sub(1),
                spawned: vec![], despawned: vec![],
                component_deltas: vec![ComponentDelta { entity: e, component_type: cid, field_data: vec![bytes] }],
                events: vec![],
            }
        };

        // Apply frame 10 (newer), then frame 2 (older, arriving late) —
        // exactly what an unordered/best-effort channel can deliver.
        assert_eq!(make_delta(10, 100.0).apply(&mut world, &reg), Ok(()));
        assert_eq!(*world.get::<f32>(e).unwrap(), 100.0);
        assert_eq!(make_delta(2, 5.0).apply(&mut world, &reg), Ok(()));
        assert_eq!(
            *world.get::<f32>(e).unwrap(), 5.0,
            "apply() has no ordering guard by design — the caller must track \
             `delta.frame` itself and skip anything not newer than what it already applied",
        );

        // The correct pattern: the caller tracks the last-applied frame
        // and skips anything not strictly newer, exactly the check
        // `Delta::apply` deliberately doesn't make for you.
        let mut last_applied_frame = 10u64;
        let late_delta = make_delta(2, 999.0);
        if late_delta.frame > last_applied_frame {
            late_delta.apply(&mut world, &reg).unwrap();
            last_applied_frame = late_delta.frame;
        }
        let _ = last_applied_frame;
        assert_eq!(*world.get::<f32>(e).unwrap(), 5.0, "the guarded caller pattern correctly ignores the stale frame");
    }

    #[test]
    fn reconciler_push_and_clear() {
        let mut r = Reconciler::new();
        let snap = Snapshot { frame: 10, entities: vec![], cell_rows: vec![] };
        r.push_snapshot(snap);
        r.push_input(ClientInput {
            frame: 11, entity: make_entity(0, 1), component: ComponentId(1), field_data: vec![],
        });
        assert_eq!(r.server_frame(), 10);
        assert_eq!(r.local_frame(), 11);
        assert_eq!(r.pending_inputs().len(), 1);

        r.clear_before(10);
        assert_eq!(r.pending_inputs().len(), 1); // input at frame 11 > 10

        r.clear_before(12);
        assert!(r.pending_inputs().is_empty());
    }

    #[test]
    fn reconciler_ring_buffer_drops_oldest() {
        let mut r = Reconciler::new();
        for i in 0..70u64 {
            r.push_snapshot(Snapshot { frame: i, entities: vec![], cell_rows: vec![] });
        }
        // Ring buffer capped at 64 — oldest 6 frames dropped.
        assert!(r.snapshots.len() <= 64);
        assert_eq!(r.snapshots.first().unwrap().frame, 6);
        assert_eq!(r.snapshots.last().unwrap().frame, 69);
    }

    #[test]
    fn reconciler_reconcile_discards_old_inputs_and_replays() {
        let mut r = Reconciler::new();
        let e = make_entity(0, 1);

        // Three inputs at frames 1, 2, 3.
        for i in 1..=3u64 {
            r.push_input(ClientInput {
                frame: i,
                entity: e,
                component: ComponentId(1),
                field_data: vec![(0, vec![i as u8])],
            });
        }

        let server_delta = Delta {
            frame: 5, base_frame: 2,
            spawned: vec![],
            despawned: vec![],
            component_deltas: vec![],
            events: vec![],
        };

        let mut replayed: Vec<u64> = Vec::new();
        let mut world = crate::World::new();

        r.reconcile(&server_delta, &mut world, |_, input| {
            replayed.push(input.frame);
        });

        // Only input at frame 3 should be replayed (frame > base_frame 2).
        assert_eq!(replayed, vec![3]);
        // Input at frames 1, 2 should be discarded.
        assert_eq!(r.pending_inputs().len(), 1);
        assert_eq!(r.pending_inputs()[0].frame, 3);
    }

    #[test]
    fn reconciler_three_frame_prediction_cycle() {
        let mut r = Reconciler::new();
        let e = make_entity(0, 1);

        // Simulate 3 frames of client prediction.
        for i in 1..=3u64 {
            r.push_input(ClientInput {
                frame: i,
                entity: e,
                component: ComponentId(1),
                field_data: vec![(0, vec![i as u8])],
            });
        }

        // Server delta at frame 4, base frame 1 → acknowledges frames ≤1.
        let server_delta = Delta {
            frame: 4, base_frame: 1,
            spawned: vec![],
            despawned: vec![],
            component_deltas: vec![],
            events: vec![],
        };

        let mut replayed: Vec<u64> = Vec::new();
        let mut world = crate::World::new();
        r.reconcile(&server_delta, &mut world, |_, input| {
            replayed.push(input.frame);
        });

        // Frames 2 and 3 should be replayed.
        assert_eq!(replayed, vec![2, 3]);
        assert_eq!(r.pending_inputs().len(), 2);
    }

    // ── Delta serialization ──────────────────────────────────────────

    #[test]
    fn delta_to_bytes_round_trip_empty() {
        let d = Delta {
            frame: 0, base_frame: 0,
            spawned: vec![], despawned: vec![],
            component_deltas: vec![], events: vec![],
        };
        let bytes = d.to_bytes();
        let d2 = Delta::from_bytes(&bytes).unwrap();
        assert_eq!(d2.frame, 0);
        assert!(d2.spawned.is_empty());
        assert!(d2.despawned.is_empty());
    }

    #[test]
    fn delta_to_bytes_round_trip_full() {
        let e1 = make_entity(0, 1);
        let e2 = make_entity(1, 1);
        let cid = ComponentId(5);

        let d = Delta {
            frame: 42, base_frame: 40,
            spawned: vec![(e1, vec![1, 2, 3])],
            despawned: vec![e2],
            component_deltas: vec![ComponentDelta {
                entity: e1, component_type: cid,
                field_data: vec![vec![10], vec![20, 30]],
            }],
            events: vec![ReplicatedEvent {
                entity: e1, component_type: cid,
                event_field: 0, payload: vec![99],
                channel: EventChannel::Unreliable,
                target_client: None,
            }],
        };
        let bytes = d.to_bytes();
        let d2 = Delta::from_bytes(&bytes).unwrap();

        assert_eq!(d2.frame, 42);
        assert_eq!(d2.base_frame, 40);
        assert_eq!(d2.spawned.len(), 1);
        assert_eq!(d2.spawned[0].0, e1);
        assert_eq!(d2.spawned[0].1, vec![1, 2, 3]);
        assert_eq!(d2.despawned, vec![e2]);
        assert_eq!(d2.component_deltas.len(), 1);
        assert_eq!(d2.component_deltas[0].field_data[0], vec![10]);
        assert_eq!(d2.component_deltas[0].field_data[1], vec![20, 30]);
        assert_eq!(d2.events.len(), 1);
        assert_eq!(d2.events[0].payload, vec![99]);
    }

    #[test]
    fn delta_from_bytes_truncated_returns_none() {
        assert!(Delta::from_bytes(&[]).is_none());
        assert!(Delta::from_bytes(&[0u8; 7]).is_none());
    }

    // ── Snapshot field bytes ──────────────────────────────────────────

    #[test]
    fn snapshot_capture_reads_field_bytes() {
        crate::link_profiler();
        let mut world = crate::World::new();
        let e = world.spawn();
        world.insert(e, 42.0f32);

        let mut reg = ReplicationRegistry::new();
        let f32_cid = crate::component::component_id::<f32>();
        let builder = reg.register::<f32>();
        reg.insert(builder.whole_field("val", ReplicationEncoding::Pod, ReplicationCondition::Always));

        let snap = Snapshot::capture_full(&world, &reg, 1);
        assert_eq!(snap.entities.len(), 1);
        assert_eq!(snap.entities[0].entity, e);

        let has_bytes = snap.entities[0]
            .components
            .iter()
            .any(|(cid, data)| *cid == f32_cid && data.iter().any(|d| !d.is_empty()));
        assert!(has_bytes, "snapshot should contain non-empty field data for f32 component");
    }

    // ── Snapshot capture/restore for SpatialCell ────────────────────

    #[test]
    fn capture_and_restore_cells_round_trip() {
        let mut cell = crate::spatial::SpatialCell::with_transform(64).unwrap();
        let h = cell.alloc(Aabb { min: [0.0; 3], max: [1.0; 3] }).unwrap();
        let row = cell.row_of(h).unwrap() as usize;
        cell.storage_mut().column_for_mut::<crate::spatial::InstanceInfo>().unwrap()[row] =
            crate::spatial::InstanceInfo { mesh_index: 42, flags: 1 };

        let mut reg = ReplicationRegistry::new();
        let cid = crate::component::component_id::<crate::spatial::InstanceInfo>();
        let builder = reg.register::<crate::spatial::InstanceInfo>();
        reg.insert(builder.whole_field("info", ReplicationEncoding::Pod, ReplicationCondition::Always));

        let snap = Snapshot::capture_cells(&[cell], &reg, 1);
        assert_eq!(snap.frame, 1);
        assert_eq!(snap.cell_rows.len(), 1);
        assert_eq!(snap.cell_rows[0].cell_index, 0);
        assert!(snap.cell_rows[0].components.iter().any(|(c, _)| *c == cid));

        let mut restored = vec![crate::spatial::SpatialCell::with_transform(64).unwrap()];
        assert_eq!(snap.restore_to_cells(&mut restored, &reg), Ok(()));
        assert_eq!(restored[0].rows_in_use(), 1);
        let info = restored[0].storage().column_for::<crate::spatial::InstanceInfo>().unwrap()[0];
        assert_eq!(info, crate::spatial::InstanceInfo { mesh_index: 42, flags: 1 });
    }

    #[test]
    fn capture_cells_skips_dead_rows() {
        let mut cell = crate::spatial::SpatialCell::with_transform(64).unwrap();
        let ha = cell.alloc(Aabb { min: [0.0; 3], max: [1.0; 3] }).unwrap();
        let _hb = cell.alloc(Aabb { min: [0.0; 3], max: [1.0; 3] }).unwrap();
        cell.free(ha);

        let mut reg = ReplicationRegistry::new();
        let builder = reg.register::<crate::spatial::InstanceInfo>();
        reg.insert(builder.whole_field("info", ReplicationEncoding::Pod, ReplicationCondition::Always));

        let snap = Snapshot::capture_cells(&[cell], &reg, 1);
        assert_eq!(snap.cell_rows.len(), 1, "dead row excluded");
    }

    #[test]
    fn restore_to_cells_rejects_out_of_range_cell_index() {
        let snap = Snapshot {
            frame: 0,
            entities: vec![],
            cell_rows: vec![CellRowSnapshot { cell_index: 5, components: vec![] }],
        };
        let reg = ReplicationRegistry::new();
        let mut cells: Vec<crate::spatial::SpatialCell> = vec![];
        assert_eq!(snap.restore_to_cells(&mut cells, &reg), Err(ErrorCode::InvalidData));
    }

    // ── Frame phase machine integration ─────────────────────────────

    #[test]
    fn cpu_simulate_witness_runs_tracked_and_advances_frame() {
        crate::link_profiler();
        let witness = CpuSimulateWitness::new();
        let mut world = crate::World::new();
        let mut tracker = ChangeTracker::new();

        let delta = witness.run_tracked(&mut world, &mut tracker, |w, t| {
            w.spawn_tracked(t);
        });

        assert_eq!(delta.frame, 0);
        assert_eq!(delta.spawned.len(), 1);
        // A second run_tracked call should observe the advanced frame
        // counter and an emptied tracker.
        let delta2 = witness.run_tracked(&mut world, &mut tracker, |_, _| {});
        assert_eq!(delta2.frame, 1);
        assert!(delta2.spawned.is_empty());
    }

    // ── Concurrency: the intended hand-off pattern, exercised for real ──

    #[test]
    fn delta_crosses_a_real_thread_boundary_via_channel() {
        crate::link_profiler();
        // Thread A owns a World + ChangeTracker for the frame and produces
        // a Delta; thread B (a stand-in for a network/send thread) receives
        // it over a channel and applies it to its OWN, separate World —
        // exactly the "Delta is the unit that crosses threads, not the
        // mutable state" shape documented in this module's "Concurrency
        // model" section.
        let (tx, rx) = std::sync::mpsc::channel::<Delta>();

        let mut reg = ReplicationRegistry::new();
        let builder = reg.register::<f32>();
        reg.insert(builder.whole_field("val", ReplicationEncoding::Pod, ReplicationCondition::Always));

        let producer = std::thread::spawn(move || {
            let mut world = crate::World::new();
            let mut tracker = ChangeTracker::new();
            let witness = CpuSimulateWitness::new();
            let e = world.spawn_tracked(&mut tracker);
            world.insert(e, 42.0f32);
            let mut delta = witness.run_tracked(&mut world, &mut tracker, |_, _| {});
            // `insert`'s in-place-vs-migration split (see `World::insert`'s
            // doc) means the migration path doesn't capture field bytes by
            // itself — patch the real value in like a real caller reading
            // it back, matching every other spawn+insert test in this file.
            delta.component_deltas.push(ComponentDelta {
                entity: e,
                component_type: crate::component::component_id::<f32>(),
                field_data: vec![42.0f32.to_le_bytes().to_vec()],
            });
            tx.send(delta).expect("receiver still alive");
            e
        });

        let spawned_entity = producer.join().expect("producer thread panicked");
        let delta = rx.recv().expect("delta received over the channel");

        let mut consumer_world = crate::World::new();
        assert_eq!(delta.apply(&mut consumer_world, &reg), Ok(()));
        assert!(consumer_world.is_alive(spawned_entity));
        assert_eq!(*consumer_world.get::<f32>(spawned_entity).unwrap(), 42.0f32);
    }

    // ── Delta::apply ─────────────────────────────────────────────────

    #[test]
    fn archetype_key_round_trips() {
        let ids = vec![ComponentId(3), ComponentId(7), ComponentId(1)];
        let bytes = encode_archetype_key(&ids);
        let decoded = decode_archetype_key(&bytes).unwrap();
        assert_eq!(decoded, ids);
    }

    #[test]
    fn archetype_key_decode_rejects_garbage() {
        assert!(decode_archetype_key(&[]).is_none());
        assert!(decode_archetype_key(&[1, 0, 0, 0]).is_none()); // claims 1 id, has 0
        // Plain `drain`'s placeholder blob (a bare frame u64) isn't valid.
        assert!(decode_archetype_key(&7u64.to_le_bytes()).is_none());
    }

    #[test]
    fn apply_writes_component_update_to_existing_entity() {
        crate::link_profiler();
        let mut world = crate::World::new();
        let e = world.spawn();
        world.insert(e, 1.0f32);

        let mut reg = ReplicationRegistry::new();
        let cid = crate::component::component_id::<f32>();
        let builder = reg.register::<f32>();
        reg.insert(builder.whole_field("val", ReplicationEncoding::Pod, ReplicationCondition::Always));

        let delta = Delta {
            frame: 1, base_frame: 0,
            spawned: vec![],
            despawned: vec![],
            component_deltas: vec![ComponentDelta {
                entity: e,
                component_type: cid,
                field_data: vec![9.5f32.to_le_bytes().to_vec()],
            }],
            events: vec![],
        };

        assert_eq!(delta.apply(&mut world, &reg), Ok(()));
        assert_eq!(*world.get::<f32>(e).unwrap(), 9.5f32);
    }

    #[test]
    fn apply_despawns_entities() {
        crate::link_profiler();
        let mut world = crate::World::new();
        let e = world.spawn();
        assert!(world.is_alive(e));

        let reg = ReplicationRegistry::new();
        let delta = Delta {
            frame: 1, base_frame: 0,
            spawned: vec![],
            despawned: vec![e],
            component_deltas: vec![],
            events: vec![],
        };
        assert_eq!(delta.apply(&mut world, &reg), Ok(()));
        assert!(!world.is_alive(e));
    }

    #[test]
    fn apply_spawns_entity_at_exact_wire_handle_with_archetype() {
        let mut world = crate::World::new();

        let mut reg = ReplicationRegistry::new();
        let cid = crate::component::component_id::<f32>();
        let builder = reg.register::<f32>();
        reg.insert(builder.whole_field("val", ReplicationEncoding::Pod, ReplicationCondition::Always));

        let wire_entity = make_entity(41, 3);
        let blob = encode_archetype_key(&[cid]);
        let delta = Delta {
            frame: 1, base_frame: 0,
            spawned: vec![(wire_entity, blob)],
            despawned: vec![],
            component_deltas: vec![ComponentDelta {
                entity: wire_entity,
                component_type: cid,
                field_data: vec![3.25f32.to_le_bytes().to_vec()],
            }],
            events: vec![],
        };

        assert_eq!(delta.apply(&mut world, &reg), Ok(()));
        assert!(world.is_alive(wire_entity), "entity lands at the exact wire index+generation");
        assert_eq!(*world.get::<f32>(wire_entity).unwrap(), 3.25f32);
    }

    #[test]
    fn apply_spawn_with_unknown_component_fails() {
        let mut world = crate::World::new();
        // Registry has no locally-registered factory for this component —
        // only a bare ComponentId with nothing behind it.
        let reg = ReplicationRegistry::new();
        let blob = encode_archetype_key(&[ComponentId(999)]);
        let delta = Delta {
            frame: 1, base_frame: 0,
            spawned: vec![(make_entity(0, 0), blob)],
            despawned: vec![],
            component_deltas: vec![],
            events: vec![],
        };
        assert_eq!(delta.apply(&mut world, &reg), Err(ErrorCode::InvalidData));
    }

    #[test]
    fn apply_spawn_with_malformed_blob_falls_back_to_empty_archetype() {
        let mut world = crate::World::new();
        let reg = ReplicationRegistry::new();
        let e = make_entity(5, 0);
        let delta = Delta {
            frame: 1, base_frame: 0,
            spawned: vec![(e, vec![1, 2, 3])], // not a valid archetype-key blob
            despawned: vec![],
            component_deltas: vec![],
            events: vec![],
        };
        assert_eq!(delta.apply(&mut world, &reg), Ok(()));
        assert!(world.is_alive(e));
    }

    #[test]
    fn apply_respawn_evicts_old_occupant_at_same_slot() {
        crate::link_profiler();
        let mut world = crate::World::new();
        let reg = ReplicationRegistry::new();

        let old = world.spawn(); // claims index 0, generation 0
        assert!(world.is_alive(old));

        // A wire entity at the same index but generation 5 — a later
        // delta's spawn is authoritative over whatever locally occupies
        // that slot.
        let new_wire = make_entity(old.index(), 5);
        let delta = Delta {
            frame: 1, base_frame: 0,
            spawned: vec![(new_wire, Vec::new())],
            despawned: vec![],
            component_deltas: vec![],
            events: vec![],
        };
        assert_eq!(delta.apply(&mut world, &reg), Ok(()));
        assert!(!world.is_alive(old), "old occupant evicted");
        assert!(world.is_alive(new_wire), "new wire entity now owns the slot");
    }

    #[test]
    fn drain_with_world_encodes_real_archetype_key() {
        crate::link_profiler();
        let mut world = crate::World::new();
        let mut tracker = ChangeTracker::new();
        let e = world.spawn_tracked(&mut tracker);
        let cid = crate::component::component_id::<f32>();
        world.insert(e, 1.0f32); // not tracked — spawn's archetype is looked up at drain time

        let delta = tracker.drain_with_world(&world);
        assert_eq!(delta.spawned.len(), 1);
        let (spawned_entity, blob) = &delta.spawned[0];
        assert_eq!(*spawned_entity, e);
        let cids = decode_archetype_key(blob).expect("valid archetype-key blob");
        assert_eq!(cids, vec![cid]);
    }

    #[test]
    fn full_round_trip_drain_wire_apply() {
        crate::link_profiler();
        // Server-side world: spawn + insert, drain with real archetype info.
        let mut server = crate::World::new();
        let mut tracker = ChangeTracker::new();
        let e = server.spawn_tracked(&mut tracker);

        let mut reg = ReplicationRegistry::new();
        let cid = crate::component::component_id::<f32>();
        let builder = reg.register::<f32>();
        reg.insert(builder.whole_field("val", ReplicationEncoding::Pod, ReplicationCondition::Always));

        server.insert(e, 7.0f32);
        let mut server_delta = tracker.drain_with_world(&server);
        // insert_inner recorded the change with empty field data (the value
        // had already moved into the column) — patch it in like a real
        // caller would after reading the value back out.
        server_delta.component_deltas.push(ComponentDelta {
            entity: e,
            component_type: cid,
            field_data: vec![server.get::<f32>(e).unwrap().to_le_bytes().to_vec()],
        });

        // Wire round trip.
        let bytes = server_delta.to_bytes();
        let wire_delta = Delta::from_bytes(&bytes).unwrap();

        // Client-side world: starts empty, apply reconstructs the entity.
        let mut client = crate::World::new();
        assert_eq!(wire_delta.apply(&mut client, &reg), Ok(()));
        assert!(client.is_alive(e));
        assert_eq!(*client.get::<f32>(e).unwrap(), 7.0f32);
    }

    // ── Fuzz / property tests ────────────────────────────────────────

    #[test]
    #[cfg_attr(miri, ignore = "too slow under Miri")]
    fn delta_round_trip_random() {
        let mut rng = StdRng::seed_from_u64(0xD317A);
        for _ in 0..100 {
            let d = random_delta(&mut rng);
            let bytes = d.to_bytes();
            let d2 = Delta::from_bytes(&bytes).expect("round trip should decode");
            assert_deltas_equal(&d, &d2);
        }
    }

    #[test]
    fn handshake_round_trip_random_schemas() {
        // component_id() can't mint an arbitrary ComponentId out of thin
        // air, so schemas are built directly (registry internals are
        // visible within this module) with random ComponentIds and random
        // field descriptors — the actual variability this test wants to
        // exercise is the field-level encode/decode, not the id allocator.
        let mut rng = StdRng::seed_from_u64(0xC0FFEE);
        for _ in 0..30 {
            let mut reg = ReplicationRegistry::new();
            let n_schemas = rng.gen_range(1..6);
            let mut expected: Vec<ReplicationSchema> = Vec::new();
            for _ in 0..n_schemas {
                let component_type = ComponentId(rng.gen_range(1..1000));
                let n_fields = rng.gen_range(0..8);
                let fields = (0..n_fields)
                    .map(|field_index| {
                        let encoding = random_encoding(&mut rng);
                        let condition = random_condition(&mut rng);
                        let event_channel = if matches!(encoding, ReplicationEncoding::Event) {
                            Some(if rng.gen_bool(0.5) { EventChannel::ReliableOrdered } else { EventChannel::Unreliable })
                        } else {
                            None
                        };
                        FieldDescriptor { field_index, encoding, condition, event_channel, ops: None, value: None }
                    })
                    .collect();
                let schema = ReplicationSchema { component_type, fields, row_ops: None };
                reg.schemas.insert(component_type, schema.clone());
                expected.push(schema);
            }

            let msg = reg.handshake_message();
            let reg2 = ReplicationRegistry::from_handshake(&msg).expect("valid handshake");

            assert_eq!(reg2.schemas.len(), expected.len());
            for schema in &expected {
                let s2 = reg2.schema(schema.component_type).expect("schema present after round trip");
                assert_eq!(s2.fields.len(), schema.fields.len());
                for (f1, f2) in schema.fields.iter().zip(s2.fields.iter()) {
                    assert_eq!(f1.field_index, f2.field_index);
                    assert_eq!(encoding_to_u8(&f1.encoding), encoding_to_u8(&f2.encoding));
                    assert_eq!(f1.condition, f2.condition);
                    assert_eq!(f1.event_channel, f2.event_channel);
                }
            }
        }
    }

    #[test]
    fn encode_decode_round_trip_random_bytes() {
        let mut rng = StdRng::seed_from_u64(0xFEED);
        for _ in 0..200 {
            let len = rng.gen_range(1..=16);
            let original: Vec<u8> = (0..len).map(|_| rng.gen()).collect();

            for encoding in [ReplicationEncoding::Pod, ReplicationEncoding::Serialized, ReplicationEncoding::GpuHandle] {
                let mut buf = Vec::new();
                assert_eq!(encode_field_value(&encoding, &original, &mut buf), ErrorCode::Ok);
                let mut decoded = vec![0u8; original.len()];
                assert_eq!(decode_field_value(&encoding, &buf, &mut decoded), ErrorCode::Ok);
                assert_eq!(decoded, original, "encoding {encoding:?} round trip");
            }

            // Opaque: `decode` here is a raw memcpy from `data`, so it
            // round-trips any random payload regardless of length —
            // `encode`/`encode_size` aren't exercised on this path since
            // `decode_field_value` only calls `decode`.
            let opaque = ReplicationEncoding::Opaque {
                encode_size: |_| 0,
                encode: |_, _| ErrorCode::Ok,
                // SAFETY: the test passes a `dst` as long as `data`, in a separate allocation.
                decode: |data, dst| unsafe {
                    std::ptr::copy_nonoverlapping(data.as_ptr(), dst as *mut u8, data.len());
                    ErrorCode::Ok
                },
            };
            let mut decoded_opaque = vec![0u8; original.len()];
            let code = decode_field_value(&opaque, &original, &mut decoded_opaque);
            assert_eq!(code, ErrorCode::Ok);
            assert_eq!(decoded_opaque, original, "Opaque decode is a raw memcpy from `data`");
        }
    }

    #[test]
    fn relevance_set_filter_matches_manual_condition_evaluation_random() {
        let mut rng = StdRng::seed_from_u64(0xABCD);
        for _ in 0..200 {
            let entity = random_entity(&mut rng);
            let in_set = rng.gen_bool(0.5);
            let mut set = RelevanceSet::new();
            if in_set {
                set.add(entity);
            }

            let owner = match rng.gen_range(0..3) {
                0 => Ownership::Server,
                1 => Ownership::Client(ClientId(rng.gen_range(0..5))),
                _ => Ownership::Shared,
            };
            let mut authority = AuthorityTable::new();
            authority.set_entity_owner(entity, owner);

            let client = ClientId(rng.gen_range(0..5));

            let cid = ComponentId(1);
            let n_fields = rng.gen_range(0..5);
            let conditions: Vec<ReplicationCondition> = (0..n_fields).map(|_| random_condition(&mut rng)).collect();
            let schema_fields = conditions
                .iter()
                .enumerate()
                .map(|(i, &condition)| FieldDescriptor {
                    field_index: i as u32,
                    encoding: ReplicationEncoding::Pod,
                    condition,
                    event_channel: None,
                    ops: None,
                    value: None,
                })
                .collect();

            let mut reg = ReplicationRegistry::new();
            reg.schemas.insert(cid, ReplicationSchema { component_type: cid, fields: schema_fields, row_ops: None });

            let delta = Delta {
                frame: 0, base_frame: 0,
                spawned: vec![], despawned: vec![],
                component_deltas: vec![ComponentDelta {
                    entity,
                    component_type: cid,
                    field_data: vec![vec![1]; n_fields],
                }],
                events: vec![],
            };

            let view = set.filter(&delta, &authority, &reg, client);
            let expected = in_set
                && (conditions.is_empty()
                    || conditions
                        .iter()
                        .any(|c| condition_passes(c, &owner, &client)));
            for (field, bytes) in view
                .component_deltas
                .iter()
                .flat_map(|cd| cd.field_data.iter().enumerate())
            {
                assert_eq!(
                    !bytes.is_empty(),
                    condition_passes(&conditions[field], &owner, &client)
                );
            }
            assert_eq!(
                !view.component_deltas.is_empty(),
                expected,
                "in_set={in_set} owner={owner:?} client={client:?} conditions={conditions:?}"
            );
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "too slow under Miri")]
    fn resolve_conflict_is_deterministic_random() {
        let mut rng = StdRng::seed_from_u64(0x5EED);
        let at = AuthorityTable::new();
        for _ in 0..50 {
            let a = random_delta(&mut rng);
            let b = random_delta(&mut rng);
            let ca = ClientId(rng.gen_range(0..10));
            let cb = ClientId(rng.gen_range(0..10));

            let r1 = AuthorityTable::resolve_conflict(&at, &a, ca, &b, cb);
            let r2 = AuthorityTable::resolve_conflict(&at, &a, ca, &b, cb);
            assert_deltas_equal(&r1, &r2);
        }
    }

    // ── Adversarial / boundary fuzzing ──────────────────────────────
    //
    // The tests above feed well-formed random *content*. These feed
    // well-formed messages truncated at every possible byte offset — the
    // shape a hostile or simply out-of-sync peer's traffic actually takes.
    // Every decoder here must return a clean `Err`/`None` for a truncated
    // or malformed buffer; a panic (or, before this hardening pass, actual
    // undefined behavior for non-`Pod` fields) is a test failure.

    #[test]
    #[cfg_attr(miri, ignore = "too slow under Miri")]
    fn delta_from_bytes_truncated_at_every_offset_never_panics() {
        let mut rng = StdRng::seed_from_u64(0xBEEF01);
        for _ in 0..20 {
            let d = random_delta(&mut rng);
            let bytes = d.to_bytes();
            for cut in 0..bytes.len() {
                // Must not panic; a `Some` result (rare — only when `cut`
                // happens to land on a valid message boundary) must itself
                // be internally consistent, not garbage.
                let _ = Delta::from_bytes(&bytes[..cut]);
            }
            // The untruncated buffer must still decode correctly.
            assert!(Delta::from_bytes(&bytes).is_some());
        }
    }

    /// Flipped bytes that still decode are applied, by both paths, without a panic, and leave
    /// a world that still works.
    #[test]
    #[cfg_attr(miri, ignore = "too slow under Miri")]
    fn mutated_delta_bytes_never_panic_on_apply() {
        let reg = pawn_registry();
        let pawn = crate::component::component_id::<Pawn>();
        let mut rng = StdRng::seed_from_u64(0xBEEF05);
        for _ in 0..1000 {
            let mut d = random_delta(&mut rng);
            let e = make_entity(5, 0);
            d.spawned.push((e, encode_archetype_key(&[pawn])));
            d.component_deltas.extend(pawn_delta(e).component_deltas);
            // A slot the spawn above skips over: free, and at the generation named.
            d.despawned.push(make_entity(2, 0));

            let mut bytes = d.to_bytes();
            for _ in 0..rng.gen_range(1..=8) {
                let at = rng.gen_range(0..bytes.len());
                if rng.gen_bool(0.2) && at + 4 <= bytes.len() {
                    bytes[at..at + 4].copy_from_slice(&u32::MAX.to_le_bytes());
                } else {
                    bytes[at] ^= 1 << rng.gen_range(0..8);
                }
            }
            let Some(mutated) = Delta::from_bytes(&bytes) else {
                continue;
            };

            let mut authority = AuthorityTable::new();
            for cd in &mutated.component_deltas {
                authority.set_entity_owner(cd.entity, Ownership::Shared);
            }
            const LIMIT: u32 = 1 << 16;
            let mut world = crate::World::new();
            world.set_replication_slot_limit(LIMIT);
            let _ = mutated.apply_from_client(&mut world, &reg, &authority, ClientId(1));
            assert!(world.entity_slots.is_empty());

            let _ = mutated.apply(&mut world, &reg);
            assert!(world.entity_slots.len() <= LIMIT as usize);
            let _ = mutated.apply_from_client(&mut world, &reg, &authority, ClientId(1));
            // Again, over what the first pass left, then take it all apart.
            let _ = mutated.apply(&mut world, &reg);
            for &(entity, _) in &mutated.spawned {
                world.despawn(entity);
            }
            let fresh = world.spawn();
            assert!(world.despawn(fresh));
        }
    }

    #[test]
    fn a_despawn_of_a_slot_that_was_never_filled_does_nothing() {
        crate::link_profiler();
        let mut world = crate::World::new();
        let reg = ReplicationRegistry::new();
        let mut delta = Delta {
            frame: 1, base_frame: 0,
            spawned: vec![(make_entity(5, 0), Vec::new())],
            despawned: vec![],
            component_deltas: vec![],
            events: vec![],
        };
        delta.apply(&mut world, &reg).unwrap();
        delta.spawned.clear();
        delta.despawned.push(make_entity(2, 0));
        delta.apply(&mut world, &reg).unwrap();
        assert!(!world.is_alive(make_entity(2, 0)));
        assert!(world.is_alive(make_entity(5, 0)));
        // Nor is a handle naming the generation a freed slot now carries.
        delta.despawned = vec![make_entity(5, 0)];
        delta.apply(&mut world, &reg).unwrap();
        assert!(!world.is_alive(make_entity(5, 1)));
        assert!(!world.despawn(make_entity(5, 1)));
    }

    #[test]
    fn a_refused_spawn_leaves_no_entity_behind() {
        crate::link_profiler();
        let reg = pawn_registry();
        let pawn = crate::component::component_id::<Pawn>();
        for unknown in [ComponentId(0), ComponentId(u32::MAX)] {
            let mut world = crate::World::new();
            let e = make_entity(3, 0);
            let delta = Delta {
                frame: 1,
                base_frame: 0,
                spawned: vec![(e, encode_archetype_key(&[pawn, unknown]))],
                despawned: vec![],
                component_deltas: vec![],
                events: vec![],
            };
            assert_eq!(delta.apply(&mut world, &reg), Err(ErrorCode::InvalidData));
            assert!(!world.is_alive(e));
            assert!(!world.despawn(e));
            assert!(world.entity_slots.is_empty());
        }
    }

    /// Regression test: every `count: u32` field in the wire format is
    /// attacker-controlled and was, until this check existed, used
    /// unchecked as a `Vec::with_capacity` hint — a tiny malicious packet
    /// claiming `spawned_count = u32::MAX` (etc.) could trigger a
    /// multi-gigabyte allocation attempt before a single element byte was
    /// even read. Each of these five fields must fail cleanly with `None`
    /// against a truncated buffer of a fixed few dozen bytes, never
    /// allocate proportionally to the claimed count.
    #[test]
    fn delta_from_bytes_huge_claimed_counts_do_not_over_allocate() {
        fn header_with_count_at(offset_in_body: usize, count: u32) -> Vec<u8> {
            // frame(8) + base_frame(8), then the target count field at the
            // requested position with everything before it zeroed (valid
            // empty prior sections), and nothing at all after it.
            let mut bytes = vec![0u8; 16 + offset_in_body + 4];
            bytes[16 + offset_in_body..16 + offset_in_body + 4].copy_from_slice(&count.to_le_bytes());
            bytes
        }

        // spawned_count is the first count field, right after the header.
        assert!(Delta::from_bytes(&header_with_count_at(0, u32::MAX)).is_none());

        // despawned_count: after an empty spawned section (count=0, 4 bytes).
        assert!(Delta::from_bytes(&header_with_count_at(4, u32::MAX)).is_none());

        // cd_count: after empty spawned + despawned sections.
        assert!(Delta::from_bytes(&header_with_count_at(8, u32::MAX)).is_none());

        // event_count: after empty spawned + despawned + component_deltas.
        assert!(Delta::from_bytes(&header_with_count_at(12, u32::MAX)).is_none());
    }

    #[test]
    fn delta_from_bytes_huge_nested_field_count_does_not_over_allocate() {
        // frame(8) + base_frame(8) + spawned_count(0) + despawned_count(0)
        // + cd_count(1) + entity(8) + component_type(4) + field_count(u32::MAX),
        // then nothing — the nested per-component `field_data` capacity hint.
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&0u64.to_le_bytes()); // frame
        bytes.extend_from_slice(&0u64.to_le_bytes()); // base_frame
        bytes.extend_from_slice(&0u32.to_le_bytes()); // spawned_count
        bytes.extend_from_slice(&0u32.to_le_bytes()); // despawned_count
        bytes.extend_from_slice(&1u32.to_le_bytes()); // cd_count
        bytes.extend_from_slice(&0u64.to_le_bytes()); // entity
        bytes.extend_from_slice(&0u32.to_le_bytes()); // component_type
        bytes.extend_from_slice(&u32::MAX.to_le_bytes()); // field_count
        assert!(Delta::from_bytes(&bytes).is_none());
    }

    #[test]
    fn handshake_huge_claimed_field_count_does_not_over_allocate() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&1u32.to_le_bytes()); // schema_count
        bytes.extend_from_slice(&1u32.to_le_bytes()); // component_type
        bytes.extend_from_slice(&u32::MAX.to_le_bytes()); // field_count
        assert!(ReplicationRegistry::from_handshake(&bytes).is_err());
    }

    #[test]
    fn handshake_truncated_at_every_offset_never_panics() {
        let mut rng = StdRng::seed_from_u64(0xBEEF02);
        for _ in 0..20 {
            let mut reg = ReplicationRegistry::new();
            let n_schemas = rng.gen_range(1..4);
            for _ in 0..n_schemas {
                let component_type = ComponentId(rng.gen_range(1..1000));
                let n_fields = rng.gen_range(0..5);
                let fields = (0..n_fields)
                    .map(|field_index| FieldDescriptor {
                        field_index,
                        encoding: random_encoding(&mut rng),
                        condition: random_condition(&mut rng),
                        event_channel: None,
                        ops: None,
                        value: None,
                    })
                    .collect();
                reg.schemas.insert(component_type, ReplicationSchema { component_type, fields, row_ops: None });
            }
            let msg = reg.handshake_message();
            for cut in 0..msg.len() {
                let _ = ReplicationRegistry::from_handshake(&msg[..cut]);
            }
            assert!(ReplicationRegistry::from_handshake(&msg).is_ok());
        }
    }

    #[test]
    fn string_replicate_decode_never_panics_on_random_bytes() {
        let mut rng = StdRng::seed_from_u64(0xBEEF03);
        for _ in 0..500 {
            let bytes = random_bytes(&mut rng, 32);
            // Either a valid UTF-8 string comes back, or a clean error —
            // never a panic, regardless of what garbage bytes arrive.
            let _ = String::replicate_decode(&bytes);
        }
    }

    #[test]
    fn vec_replicate_decode_rejects_truncated_length_prefix() {
        // Declares 100 elements but supplies none — must error, not read
        // out of bounds or loop forever.
        let mut bytes = 100u32.to_le_bytes().to_vec();
        assert_eq!(Vec::<u32>::replicate_decode(&bytes), Err(ErrorCode::InvalidData));

        // Declares one element with a byte-length far larger than what's
        // actually supplied.
        bytes = 1u32.to_le_bytes().to_vec();
        bytes.extend_from_slice(&1_000_000u32.to_le_bytes());
        bytes.extend_from_slice(&[1, 2, 3]);
        assert_eq!(Vec::<u32>::replicate_decode(&bytes), Err(ErrorCode::InvalidData));

        // Fuzz: random short buffers must never panic, even though they
        // often start with a `count` prefix implying far more data than
        // is actually present.
        let mut rng = StdRng::seed_from_u64(0xBEEF04);
        for _ in 0..500 {
            let bytes = random_bytes(&mut rng, 16);
            let _ = Vec::<u32>::replicate_decode(&bytes);
            let _ = Vec::<String>::replicate_decode(&bytes);
        }
    }

    #[test]
    fn option_replicate_decode_rejects_invalid_tag() {
        assert_eq!(Option::<u32>::replicate_decode(&[]), Err(ErrorCode::InvalidData));
        assert_eq!(Option::<u32>::replicate_decode(&[2]), Err(ErrorCode::InvalidData));
        assert_eq!(Option::<u32>::replicate_decode(&[0]), Ok(None));
        // Tag says `Some` but the payload is truncated for a 4-byte u32.
        assert_eq!(Option::<u32>::replicate_decode(&[1, 0, 0]), Err(ErrorCode::InvalidData));
    }

    #[test]
    fn pod_replicate_decode_rejects_wrong_length_instead_of_ub() {
        assert_eq!(f32::replicate_decode(&[1, 2, 3]), Err(ErrorCode::InvalidData));
        assert_eq!(f32::replicate_decode(&[1, 2, 3, 4, 5]), Err(ErrorCode::InvalidData));
        assert_eq!(u64::replicate_decode(&[0u8; 7]), Err(ErrorCode::InvalidData));
        assert!(f32::replicate_decode(&1.5f32.to_le_bytes()).is_ok());
    }

    #[test]
    fn f32_array_replicate_decode_rejects_wrong_length() {
        assert_eq!(<[f32; 3]>::replicate_decode(&[0u8; 11]), Err(ErrorCode::InvalidData));
        assert_eq!(<[f32; 3]>::replicate_decode(&[0u8; 13]), Err(ErrorCode::InvalidData));
        let encoded = {
            let mut buf = Vec::new();
            [1.0f32, 2.0, 3.0].replicate_encode(&mut buf);
            buf
        };
        assert_eq!(<[f32; 3]>::replicate_decode(&encoded), Ok([1.0, 2.0, 3.0]));
    }
}

pub(crate) const API_REPLICATION_UNSAFE: pulsar_scenedb::replication::ReplicationUnsafeFns = pulsar_scenedb::replication::ReplicationUnsafeFns {
    encode_pod_raw,
};

pub fn view_to_bytes(view: &DeltaView, frame: u64, base_frame: u64) -> Vec<u8> {
    Delta {
        frame,
        base_frame,
        spawned: view.spawned.to_vec(),
        despawned: view.despawned.to_vec(),
        component_deltas: view
            .component_deltas
            .iter()
            .map(|cd| cd.as_ref().clone())
            .collect(),
        events: Vec::new(),
    }
    .to_bytes()
}

pub(crate) const API_REPLICATION_FREE: pulsar_scenedb::replication::ReplicationFreeFns = pulsar_scenedb::replication::ReplicationFreeFns {
    encode_field_value,
    decode_field_value,
    encode_archetype_key,
    decode_archetype_key,
    condition_passes,
    can_send_event,
    events_to_batch,
    view_to_bytes,
};
