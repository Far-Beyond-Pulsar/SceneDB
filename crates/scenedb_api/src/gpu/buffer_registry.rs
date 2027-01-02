//! The single keyed buffer registry (design: "Make the buffers generic") —
//! the one place that maps a declared `BufferKey` to its current
//! `wgpu::Buffer` + allocation `epoch`.
//!
//! This is the Tier 1 primitive the renderer handoff and the registry
//! collapse both build on:
//!
//! - A component's `#[gpu(buffer = "builtin_material")]` field declares the
//!   *key* of the buffer it belongs to; registration resolves that key here
//!   and lands the field in the same physical buffer as every other field /
//!   asset entry that declared the same key.
//! - A system declares which buffers it consumes (`Buffer<"key">`); the
//!   engine resolves them from this registry at setup and hands back a
//!   [`BufferHandle`] — an owned `wgpu::Buffer` plus the `epoch` for rebind
//!   decisions.
//!
//! # Soundness: the handoff never outlives a growth
//!
//! Growable buffers reallocate on growth, which changes the `wgpu::Buffer`
//! identity — a borrowed `&wgpu::Buffer` handed out across that boundary
//! would dangle. [`Self::resolve`] therefore returns an **owned** clone of
//! the current buffer (`wgpu::Buffer` is cheap to clone: a refcounted
//! handle, not a byte copy) paired with that buffer's `epoch`. A consumer
//! holds no borrow from inside the registry's lock scope; on the next frame
//! it re-resolves and compares `epoch` against the value it cached, and
//! rebinds only when the underlying buffer actually changed.
//!
//! No `&wgpu::Buffer` is ever returned by this registry.
//!
//! # Compatibility is validated at registration, not at runtime
//!
//! Registering a second element type (or access mode, or mirror mode) under
//! a key that already exists is a [`BufferRegistrationError`], never a
//! silent re-registration that replaces the first buffer — two components
//! declaring `buffer = "builtin_material"` share one physical buffer only
//! when they agree on element type, stride, access, and mirror mode. An
//! `Once`-mode buffer may only be shared by other `Once` fields of the same
//! element type (the buffer's element type is the *heavy* type the fields'
//! upload mappers produce); a `DirtyTracked` buffer likewise only by
//! `DirtyTracked` fields.
//!
//! Resource entries (the byte-range suballocator `GeometryArena`, the
//! texture-array `TextureStore`) register under the same namespace as row
//! buffers, so `"builtin_mesh_vertex"` and `"builtin_texture"` are ordinary
//! keys too — but a resource entry and a row buffer can never collide on
//! one key.

#![allow(unused_imports)]
use crate::page::Pod;
use crate::token::HasTypeToken;
use std::any::TypeId;
use std::collections::HashMap;
use std::fmt;
use std::sync::RwLock;
use crate::gpu::MirrorMode;
use serde_json::Value;
use pulsar_reflection::RUNTIME_TYPE_REGISTRY;

#[doc(hidden)] pub type RowInspector = fn(&[u8]) -> Value;

#[doc(hidden)] pub fn inspect_row<T: Pod + pulsar_reflection::Reflectable + 'static>(bytes: &[u8]) -> Value {
    assert_eq!(bytes.len(), std::mem::size_of::<T>());
    // SAFETY: the length is `size_of::<T>()` (asserted), the read is unaligned, and any bytes are a `Pod`
    // value.
    let value = unsafe { std::ptr::read_unaligned(bytes.as_ptr() as *const T) };
    let mut serializer = pulsar_reflection::JsonSerializer::new();
    <T as pulsar_reflection::Reflectable>::serialize(&value, &mut serializer)
        .map(|_| serializer.into_json())
        .unwrap_or_else(|error| serde_json::json!({ "__reflection_error__": error.to_string() }))
}

/// A named, `'static` buffer key — the string a `#[gpu(buffer = "...")]`
/// field (or a hand-built asset buffer) declares, and the handle a system
/// uses to resolve the buffer from [`GpuBufferRegistry`].
///
/// `&'static str`-backed so it is `Copy`, zero-size-allocating, and usable
/// as a `HashMap` key without allocation. Built from a string literal via
/// [`BufferKey::of`]; the derive macro emits these from the literal inside
/// `#[gpu(buffer = "...")]`.
#[derive(Copy, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BufferKey(#[doc(hidden)] pub &'static str);

impl BufferKey {
    /// Wrap a `'static` string literal as a buffer key.
    pub const fn of(key: &'static str) -> Self {
        assert!(!key.is_empty(), "BufferKey must not be empty");
        BufferKey(key)
    }

    /// The underlying `&'static str`.
    pub const fn as_str(self) -> &'static str {
        self.0
    }
}

impl fmt::Debug for BufferKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.0, f)
    }
}

impl fmt::Display for BufferKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self.0, f)
    }
}

impl AsRef<str> for BufferKey {
    fn as_ref(&self) -> &str {
        self.0
    }
}

/// Declared access on a keyed buffer. A `Buffer<"key">`-style param declares
/// read-only vs read-write so the registry (and ultimately the engine) can
/// refuse to hand a system write access to a read-only registration.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BufferAccess {
    /// The buffer is only ever bound read-only on the GPU.
    ReadOnly,
    /// The buffer may be written/bound read-write.
    ReadWrite,
}

/// The owned result of resolving a key from [`GpuBufferRegistry`]: the
/// buffer's current `wgpu::Buffer` and the allocation `epoch` it was
/// captured at. See the module doc's soundness section for why this is
/// owned, never a borrow.
///
/// `wgpu::Buffer` is a cheap, refcounted handle, so `BufferHandle` is `Clone`
/// and can be held for as long as a frame needs it.
#[derive(Clone, Debug)]
pub struct BufferHandle {
    /// The current `wgpu::Buffer` (owned clone — safe across growth).
    pub buffer: wgpu::Buffer,
    /// Bumped by exactly one on every reallocation. Compare against a
    /// previously cached value to decide whether a bind group built against
    /// [`Self::buffer`] needs rebuilding.
    pub epoch: u64,
    /// Row stride in bytes for a row buffer; `0` for raw resources and
    /// anything else without a fixed row. A growable row buffer's current
    /// capacity is [`Self::row_capacity`], not a compile-time constant.
    pub row_bytes: u64,
    /// Bumped whenever SceneDB uploads new contents into this buffer (a
    /// mirror flush that wrote rows, an immediate row write, a var-len pool
    /// write). Unchanged means no CPU-side write reached the buffer since
    /// the value was observed, so a consumer may reuse results derived from
    /// it; pair it with [`Self::epoch`] for bind-group identity. Writes made
    /// by GPU passes into a buffer they own are not tracked here.
    pub content_generation: u64,
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct BufferHandleGpuBufferRegistryFns via (crate::boundary::api().gpu_buffer_registry_bufferhandle);
    impl BufferHandle {
        /// Rows the buffer currently holds room for (`0` if it has no fixed
        /// row stride). Grows with the buffer; unused rows are zeroed.
        pub fn row_capacity(&self) -> u32;
    }
}

/// Why a registration was rejected. All variants are "the key already exists
/// with an incompatible registration" — the registry never silently aliases
/// two different buffers onto one key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BufferRegistrationError {
    /// A row buffer of a different element type is already registered.
    ElementTypeMismatch {
        key: BufferKey,
        existing: Option<TypeId>,
        incoming: Option<TypeId>,
    },
    /// An element/stride mismatch: `Pod` types with different sizes cannot
    /// share a row buffer.
    ElementSizeMismatch {
        key: BufferKey,
        existing: usize,
        incoming: usize,
    },
    /// The key already exists under a different access declaration.
    AccessMismatch {
        key: BufferKey,
        existing: BufferAccess,
        incoming: BufferAccess,
    },
    /// The key already exists under a different mirror mode. `Once` shares
    /// only with `Once`; `DirtyTracked` only with `DirtyTracked`.
    MirrorModeMismatch {
        key: BufferKey,
        existing: Option<MirrorMode>,
        incoming: Option<MirrorMode>,
    },
    /// The key already exists under a different entry KIND (row buffer,
    /// byte-range resource, or texture array) than the incoming
    /// registration — e.g. a row buffer re-registered as a resource, or a
    /// texture-array key claimed by a row buffer. Any two of the three kinds
    /// colliding on one key is this variant; which two is not distinguished
    /// (the fix is always "pick a different key").
    RowResourceCollision { key: BufferKey },
}

impl fmt::Display for BufferRegistrationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { self.fwd_display_fmt(f) }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct BufferRegistrationErrorDisplayFns via (crate::boundary::api().gpu_buffer_registry_bufferregistrationerror_display);
    impl BufferRegistrationError {
        #[doc(hidden)]
        pub fn fwd_display_fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result;
    }
}

impl std::error::Error for BufferRegistrationError {}

/// Which of the registry's three entry shapes a [`BufferKey`] was claimed
/// under. A key belongs to exactly one kind for its lifetime — a second
/// registration under a different kind is a
/// [`BufferRegistrationError::RowResourceCollision`], never a silent
/// overwrite.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[doc(hidden)] pub enum EntryKind {
    /// A `T: Pod` row buffer — [`GpuBufferRegistry::register_row`].
    Row,
    /// A byte-range resource (e.g. `GeometryArena`'s vertex/index arenas) —
    /// [`GpuBufferRegistry::register_resource`]. Still backed by one
    /// `wgpu::Buffer`, just not a dense `T` row array.
    Resource,
    /// A texture-array slot table (e.g. `TextureStore`) — has NO single
    /// `wgpu::Buffer` (it is N independent `wgpu::Texture` objects), so this
    /// entry reserves the key's namespace and records its slot capacity
    /// without holding a buffer handle at all. See
    /// [`GpuBufferRegistry::register_texture_array`].
    TextureArray,
}

/// A single keyed registration: the current buffer + epoch (for
/// buffer-backed kinds) or just the slot capacity (for a texture array),
/// plus the compatibility metadata registration validated. Internal to the
/// registry; callers interact with it through [`BufferHandle`] and
/// `resolve`.
#[doc(hidden)] pub struct RegistryEntry {
    #[doc(hidden)] pub key: BufferKey,
    #[doc(hidden)] pub kind: EntryKind,
    /// Element type identity for row buffers; `None` for resource entries
    /// and texture arrays.
    #[doc(hidden)] pub element_type_id: Option<TypeId>,
    /// Row stride for `Row`; total byte size for `Resource`; slot capacity
    /// for `TextureArray` (documented per-variant — not bytes in that case).
    #[doc(hidden)] pub element_size: usize,
    #[doc(hidden)] pub access: BufferAccess,
    #[doc(hidden)] pub mirror_mode: Option<MirrorMode>,
    /// `Some` for `Row`/`Resource` (buffer-backed); `None` for
    /// `TextureArray`, which has no `wgpu::Buffer` to hold.
    #[doc(hidden)] pub inner: Option<RwLock<EntryInner>>,
    #[doc(hidden)] pub row_inspector: Option<RowInspector>,
    #[doc(hidden)] pub row_type_name: Option<&'static str>,
}

#[doc(hidden)] pub struct EntryInner {
    /// The buffer and its epoch. A device-shared pool's entries all hold the
    /// pool's own target, so its growth reaches every store's registry.
    #[doc(hidden)] pub target: std::sync::Arc<RwLock<BufferTarget>>,
    #[doc(hidden)] pub content_generation: u64,
}

/// The buffer behind an entry: replaced, with a higher epoch, on growth.
#[doc(hidden)] pub struct BufferTarget {
    #[doc(hidden)] pub buffer: wgpu::Buffer,
    #[doc(hidden)] pub epoch: u64,
}

/// Bundles [`GpuBufferRegistry::insert`]'s parameters — a private helper
/// struct purely to keep that function's argument count readable
/// (`register_row`/`register_resource` are the only two callers, both of
/// which already have every field in hand from their own public
/// signatures).
#[doc(hidden)] pub struct InsertSpec {
    #[doc(hidden)] pub key: BufferKey,
    #[doc(hidden)] pub kind: EntryKind,
    #[doc(hidden)] pub element_type_id: Option<TypeId>,
    #[doc(hidden)] pub element_size: usize,
    #[doc(hidden)] pub access: BufferAccess,
    #[doc(hidden)] pub mirror_mode: Option<MirrorMode>,
    #[doc(hidden)] pub buffer: wgpu::Buffer,
    #[doc(hidden)] pub row_inspector: Option<RowInspector>,
    #[doc(hidden)] pub row_type_name: Option<&'static str>,
}

/// The single keyed buffer registry (Tier 1). Maps [`BufferKey`] → the
/// current `wgpu::Buffer` + `epoch`, validating compatibility on every
/// registration.
///
/// Thread-safe (`RwLock`-backed); registration and resolution both take
/// `&self`, matching how `SceneGpuStore` registers its World-mirrored
/// buffers through shared references.
#[derive(Default)]
pub struct GpuBufferRegistry {
    #[doc(hidden)] pub entries: RwLock<HashMap<BufferKey, RegistryEntry>>,
}

impl GpuBufferRegistry {
    /// Register (or re-resolve, if the key already exists compatibly) a row
    /// buffer of `T: Pod` under `key`, with `buffer` as its current
    /// `wgpu::Buffer` and `access`/`mode` as its declared access and mirror
    /// mode.
    ///
    /// If `key` is already registered, the incoming registration must match
    /// the existing one's element type, stride, access, and mirror mode —
    /// otherwise this returns a [`BufferRegistrationError`] and nothing
    /// changes (the shared-key rule: two components declaring the same key
    /// share one physical buffer only when they agree on everything the
    /// layout engine validates).
    pub fn register_row<T: Pod + HasTypeToken + pulsar_reflection::Reflectable + 'static>(
        &self,
        key: BufferKey,
        buffer: wgpu::Buffer,
        access: BufferAccess,
        mode: MirrorMode,
    ) -> Result<(), BufferRegistrationError> {
        self.insert(InsertSpec {
            key,
            kind: EntryKind::Row,
            element_type_id: Some(TypeId::of::<T>()),
            element_size: std::mem::size_of::<T>(),
            access,
            mirror_mode: Some(mode),
            buffer,
            row_inspector: Some(inspect_row::<T>),
            row_type_name: Some(<T as pulsar_reflection::Reflectable>::type_info().type_name),
        })
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct GpuBufferRegistryGpuBufferRegistryFns via (crate::boundary::api().gpu_buffer_registry_gpubufferregistry);
    impl GpuBufferRegistry {
        /// A fresh, empty registry.
        pub fn new() -> GpuBufferRegistry;
        /// Register a *resource* entry (not a `T: Pod` row buffer) under `key`:
        /// the byte-range suballocator `GeometryArena` (`"builtin_mesh_vertex"`,
        /// `"builtin_mesh_index"`). `size` is the entry's total size in bytes —
        /// stored for introspection, not bounds-checked by this registry.
        ///
        /// A resource entry, a row buffer, and a texture array can never share a
        /// key. For a texture array specifically (no single `wgpu::Buffer` to
        /// register here), use [`Self::register_texture_array`] instead.
        pub fn register_resource(&self, key: BufferKey, size: usize, buffer: wgpu::Buffer, access: BufferAccess) -> Result<(), BufferRegistrationError>;
        /// [`Self::register_resource`] for a resource whose buffer its owner
        /// replaces in `target` (a device-shared var-len pool). The key must
        /// be new.
        #[doc(hidden)]
        pub fn register_shared_resource(&self, key: BufferKey, size: usize, target: std::sync::Arc<RwLock<BufferTarget>>, access: BufferAccess) -> Result<(), BufferRegistrationError>;
        /// Register a *texture array* slot table under `key` — e.g.
        /// `TextureStore` (`"builtin_texture"`). Unlike [`Self::register_row`]/
        /// [`Self::register_resource`], this reserves the key's namespace
        /// (blocking a row buffer or byte-range resource from ever claiming the
        /// same key) WITHOUT storing a `wgpu::Buffer` — a texture array is N
        /// independent `wgpu::Texture` objects, which this `wgpu::Buffer`-keyed
        /// registry has no slot for. [`Self::resolve`] always returns `None` for
        /// a texture-array key; texture access stays entirely through the
        /// owning `TextureStore`'s own API (`texture(slot)`) — see the module
        /// doc's "Resource entries" paragraph and issue #41's "What legitimately
        /// stays bespoke" section.
        ///
        /// `slot_capacity` is the array's current slot-table extent (e.g.
        /// `TextureStore::physical_extent()`) — stored for introspection via
        /// [`Self::texture_array_slot_capacity`], not bounds-checked here. Safe
        /// to call again with a larger `slot_capacity` as the table grows (a
        /// compatible re-registration, same as a row buffer's growth) — smaller
        /// or equal is also accepted (never shrinks the stored value below what
        /// growth already recorded is not enforced; callers should pass the
        /// current true extent each time, matching `TextureStore::physical_extent`'s
        /// own monotonically-nondecreasing contract).
        pub fn register_texture_array(&self, key: BufferKey, slot_capacity: u32, access: BufferAccess) -> Result<(), BufferRegistrationError>;
        /// Whether `key` is registered as a texture array (see
        /// [`Self::register_texture_array`]). `false` for an unregistered key or
        /// one registered as a row buffer / resource.
        pub fn is_texture_array(&self, key: BufferKey) -> bool;
        /// The slot capacity last recorded for a texture-array key (see
        /// [`Self::register_texture_array`]). `None` if `key` isn't registered
        /// as a texture array.
        pub fn texture_array_slot_capacity(&self, key: BufferKey) -> Option<u32>;
        #[doc(hidden)]
        pub fn insert(&self, spec: InsertSpec) -> Result<(), BufferRegistrationError>;
        /// Refresh `key`'s live buffer/epoch snapshot without re-validating
        /// compatibility — for a caller (namely [`super::SceneGpuStore`]) that
        /// already gates registration/growth compatibility itself via its own
        /// owner-tracking and just needs this registry's copy to stop going
        /// stale after the first registration.
        ///
        /// Unlike [`Self::register_row`]/[`Self::register_resource`], `epoch` is
        /// set to the caller-supplied ABSOLUTE value (not bumped by one), because
        /// the caller here already knows the true epoch from the buffer's real
        /// owner (e.g. `DynamicGpuBuffer::epoch()`), which increments exactly
        /// once per reallocation regardless of how many times this is called in
        /// between. A no-op if `epoch` hasn't advanced past what's stored, so
        /// calling this on every resolve is cheap and idempotent. Also a no-op if
        /// `key` was never registered — this never creates an entry.
        /// A no-op if `key` is registered as a texture array (see
        /// [`Self::register_texture_array`]) — there is no buffer slot to sync.
        pub fn sync(&self, key: BufferKey, buffer: wgpu::Buffer, epoch: u64);
        /// Record that new contents were uploaded into `key`'s buffer (see
        /// [`BufferHandle::content_generation`]). No-op for unknown keys and
        /// texture arrays.
        pub fn note_content_write(&self, key: BufferKey);
        /// Resolve `key` to its current [`BufferHandle`] (owned buffer + epoch).
        /// `None` if the key was never registered, OR if it was registered as a
        /// texture array ([`Self::register_texture_array`]) — a texture array
        /// has no single `wgpu::Buffer` to hand back; use
        /// [`Self::is_texture_array`]/[`Self::texture_array_slot_capacity`] plus
        /// the owning `TextureStore`'s own API for that case.
        ///
        /// The returned buffer is an owned clone captured atomically with the
        /// epoch it belongs to, so a growth between this call and the consumer's
        /// bind-group use can only invalidate the *epoch*, never the buffer's
        /// memory (see the module doc's soundness section).
        pub fn resolve(&self, key: BufferKey) -> Option<BufferHandle>;
        /// The current epoch of `key`'s buffer, or `None` if never registered or
        /// registered as a texture array (no epoch concept — see
        /// [`Self::resolve`]).
        /// `Some` does not guarantee `resolve` will succeed (a concurrent
        /// compatible re-registration can't remove a key, but nothing here
        /// removes keys today).
        pub fn epoch(&self, key: BufferKey) -> Option<u64>;
        /// Whether `key` is registered.
        pub fn contains_key(&self, key: BufferKey) -> bool;
        /// Every registered key, in arbitrary order.
        pub fn keys(&self) -> Vec<BufferKey>;
        /// Return a stable description of every registered SceneDB GPU entry.
        /// This is the source for the SceneDB inspector inventory.
        #[allow(clippy::type_complexity, reason = "the row the inspector shows")]
        pub fn telemetry_entries(&self) -> Vec<(BufferKey, &'static str, usize, BufferAccess, Option<MirrorMode>, Option<u64>, Option<u64>)>;
        /// Read back bounded raw chunks for any buffer-backed registry entry.
        pub fn inspect_bytes(&self, device: &wgpu::Device, queue: &wgpu::Queue, key: BufferKey, max_bytes: u64) -> Vec<(u64, String)>;
        /// Resolve an inspector-supplied name without manufacturing a
        /// non-static BufferKey.
        pub fn key_named(&self, name: &str) -> Option<BufferKey>;
        /// Read exactly one bounded byte range from a registered GPU buffer.
        /// This is intentionally a diagnostic operation; callers should run it
        /// away from the render thread because the readback waits for the GPU.
        pub fn inspect_bytes_range(&self, device: &wgpu::Device, queue: &wgpu::Queue, key: BufferKey, offset: u64, len: u64) -> Option<Vec<u8>>;
        /// Read back a bounded set of row cells for diagnostic inspection.
        /// Returns the reflected value when the registered element type has a
        /// reflection serializer, plus the raw bytes for every returned cell.
        #[allow(clippy::type_complexity, reason = "the row the inspector shows")]
        pub fn inspect_rows(&self, device: &wgpu::Device, queue: &wgpu::Queue, key: BufferKey, max_bytes: u64) -> Option<(Option<&'static str>, Vec<(u32, String, Value)>, bool)>;
        /// Number of registered entries.
        pub fn len(&self) -> usize;
        /// Whether the registry is empty.
        pub fn is_empty(&self) -> bool;
        /// The registered element type of `key`'s row buffer (`None` for a
        /// resource entry, or an unregistered key).
        pub fn element_type(&self, key: BufferKey) -> Option<Option<TypeId>>;
    }
}
