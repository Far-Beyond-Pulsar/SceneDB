//! GPU textures made from assets: where an asset's GPU forms live.
//!
//! An asset can have several GPU forms, its *variants* (the same image
//! sampled as a colour and as data is different texels on the GPU). The
//! variant's number is the owner's: SceneDB only tells variants apart. The
//! owner also makes the texels ([`TextureImage`]); this module decides when
//! it has to, and shares the result:
//!
//! - **one upload per device** for each (asset, variant): scenes on one
//!   device (two viewports of a level) show one GPU allocation;
//! - **one handle per texture store** for each (asset, variant), which a
//!   caller reads into the rows it writes (the "slot" of this module's names
//!   is that handle: a virtual id and a generation,
//!   [`texture_entry`](crate::gpu::texture_entry)). The handle is the same for
//!   the whole life of the texture: a new revision, a finer or a coarser range of
//!   levels, an eviction and a revive all swap a texture into it
//!   ([`TextureStore::replace`]) with no row touched; the physical slot the
//!   texture is bound in may change, and the store's entry says where it is;
//! - a **revision** is the owner's too: whatever would change the texels (the
//!   asset's content version, a cook setting). How much of the mip chain is
//!   resident is *not* part of it: that is the request's range;
//! - nothing is made or uploaded twice, and no lock is held while the owner
//!   makes texels, which can take a while.
//!
//! # Resident range
//!
//! A texture holds the levels `first_level..total_levels` of its image's
//! chain (`first_level` 0 is the finest). The range is a property of the
//! device's texture, not of the revision:
//!
//! - a request for a level the texture already has, or a coarser one, is a
//!   hit: nothing is made, nothing moves. Scenes that want different detail
//!   share the finest anyone asked for, so they cannot make it thrash;
//! - a request for a finer level is a *grow*: a texture over the new range is
//!   made, the levels it shares with the old are copied on the GPU (never
//!   uploaded again), only the new top levels are written, and it takes the
//!   old one's slot when whole. The old texture stays bound until then;
//! - dropping detail is only ever explicit: [`trim`] by whoever owns the
//!   decision, and [`evict`] for the whole texture (the slot stays, rows read
//!   the reader's fallback);
//! - a request that arrives while the slot's upload is in flight does not
//!   cancel it unless it asks two or more levels finer than the upload's
//!   target, or no band has been written yet.
//!
//! # Locks
//!
//! The table's lock is taken before a texture store's, everywhere. A
//! completion callback ([`TextureStore::take_completed`]) therefore runs after
//! the store's lock is released, and a whole upload's CPU work (copying the
//! texels to the queue) is done before either is taken.
//!
//! The table is process-wide, in the asset registries, so a plugin library's
//! copy of this crate shares it.

#![allow(unused_imports)]
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::RwLock;
use std::sync::Weak;
use crate::assets::AssetId;
use crate::gpu::GpuMirrorHandle;
use crate::gpu::MipSource;
use crate::gpu::TextureError;
use crate::gpu::TextureStore;
use crate::gpu::UploadBudget;
use crate::gpu::UploadPriorityFn;
use crate::gpu::UploadReport;

/// [`Held::first_level`] of a slot that shows no texture of its revision:
/// nothing resident (vacated, or still showing another revision's).
pub const NOT_RESIDENT: u32 = u32::MAX;

/// Which GPU form of which asset, at which revision, and how much of its mip
/// chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TextureRequest {
    pub asset: AssetId,
    /// The owner's number for this GPU form of the asset.
    pub variant: u64,
    /// The owner's number for what the texels are made from. A slot holding
    /// another revision is replaced. It is content only: the range of levels
    /// is `first_level`/`total_levels`, never folded into it.
    pub revision: u64,
    /// The finest level wanted (0 is the full image). A texture holding this
    /// level or a finer one satisfies the request. Clamped to the last level.
    pub first_level: u32,
    /// The levels of the full chain, at least 1. The texture the owner makes
    /// has `total_levels - first_level` levels, the first being level
    /// `first_level` of the chain.
    pub total_levels: u32,
}

/// When a new GPU texture is written.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextureUpload {
    /// Before the call returns.
    Whole,
    /// Over the following frames, under the store's upload budget
    /// ([`TextureStore::advance_uploads`], or `World::advance_texture_uploads`,
    /// which also runs the completions): the call returns the slot at once. The
    /// slot a newer revision or range replaces keeps its texture until the new
    /// one is whole; a new slot shows nothing until then.
    Staged,
}

/// Called when a texture becomes shareable on its device, with the bytes all
/// shared textures would take at full detail (the sum of
/// [`TextureImage::native_bytes`]) and the bytes they take as resident,
/// counting a texture being replaced and its replacement both.
pub type PublishedFn = Box<dyn FnOnce(u64, u64) + Send + Sync>;

/// The texels of one variant over the requested range, as its owner made them.
pub struct TextureImage {
    /// A single-layer, single-sample 2D texture of `request.total_levels -
    /// request.first_level` levels, whose level 0 is level `request.first_level`
    /// of the image.
    pub descriptor: wgpu::TextureDescriptor<'static>,
    /// The levels the descriptor names. When the texture is a grow of a
    /// resident one, the levels already resident are copied on the GPU and not
    /// read from here.
    pub texels: Arc<dyn MipSource>,
    /// Bytes the full image takes at full detail, for an owner's memory budget.
    pub native_bytes: u64,
    pub published: Option<PublishedFn>,
}

/// Why a request got no handle.
#[derive(Debug)]
pub enum SharedTextureError {
    /// The scene has no texture store.
    NoTextureStore,
    /// A lock was poisoned.
    Poisoned,
    /// The owner could not make the texels, or made ones that do not fit the
    /// request.
    Produce(String),
    /// The store refused the texture; `slots` is the size of its physical table
    /// (`TextureStore::slot_capacity`: the reserved ones excluded). `PhysicalSlotsExhausted` is the table
    /// being full: the owner evicts something and asks again; the owner's
    /// `produce` has not run for a request that needed a new physical slot.
    Store { error: TextureError, slots: u32 },
}

#[doc(hidden)] pub type Store = RwLock<TextureStore>;

/// An upload this store has in flight for a slot.
#[derive(Clone, Copy, Debug)]
#[doc(hidden)] pub struct Pending {
    /// Tells this upload from a later one for the same slot.
    #[doc(hidden)] pub ticket: u64,
    /// The finest level the upload will hold.
    #[doc(hidden)] pub first_level: u32,
    /// What the new texture takes.
    #[doc(hidden)] pub bytes: u64,
}

/// A slot one texture store holds.
#[doc(hidden)] pub struct Held {
    #[doc(hidden)] pub owner: Weak<Store>,
    /// The revision the slot is meant to show.
    #[doc(hidden)] pub revision: u64,
    /// Stable for as long as the entry exists.
    #[doc(hidden)] pub slot: u32,
    /// The finest level the texture the slot shows has, [`NOT_RESIDENT`] when
    /// it shows none of `revision`.
    #[doc(hidden)] pub first_level: u32,
    /// What the texture the slot shows takes: 0 when vacated.
    #[doc(hidden)] pub resident_bytes: u64,
    #[doc(hidden)] pub pending: Option<Pending>,
}

/// A texture on one device.
#[doc(hidden)] pub struct Shared {
    #[doc(hidden)] pub revision: u64,
    /// The finest level the texture has.
    #[doc(hidden)] pub first_level: u32,
    /// The levels of the image's full chain.
    #[doc(hidden)] pub total_levels: u32,
    /// What the full image takes at full detail.
    #[doc(hidden)] pub native_bytes: u64,
    /// What the texture takes.
    #[doc(hidden)] pub resident_bytes: u64,
    #[doc(hidden)] pub texture: wgpu::Texture,
    /// The stores holding a clone; the entry goes when none is left.
    #[doc(hidden)] pub users: Vec<Weak<Store>>,
}

/// (the store's or device's address, asset, variant).
#[doc(hidden)] pub type Key = (usize, AssetId, u64);

#[derive(Default)]
#[doc(hidden)] pub struct Table {
    #[doc(hidden)] pub slots: HashMap<Key, Held>,
    #[doc(hidden)] pub devices: HashMap<Key, Shared>,
}

/// What a request needs from its owner.
#[doc(hidden)] pub enum Begin {
    /// Nothing: the slot already shows (or will show) enough.
    Slot(u32),
    /// Texels over the requested range, and a resident texture of the same
    /// image to copy the shared levels from (with its first level), if any.
    Make(Option<(wgpu::Texture, u32)>),
}

/// What a store's slot for a variant holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Residency {
    pub slot: u32,
    pub revision: u64,
    /// The finest level the slot's texture has; `None` when it shows none of
    /// the revision (vacated, or an upload for a new revision in flight).
    pub first_level: Option<u32>,
    /// What the slot's texture takes; 0 when vacated.
    pub resident_bytes: u64,
    /// The finest level of the upload in flight for the slot, if any.
    pub pending_first_level: Option<u32>,
}

/// What the shared textures of every device take.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TextureTotals {
    /// At full detail ([`TextureImage::native_bytes`]).
    pub native_bytes: u64,
    /// As resident: each device texture once, plus the textures being written
    /// for a swap. Vacated and evicted textures count 0.
    pub resident_bytes: u64,
}

/// What [`trim`] did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrimOutcome {
    /// The texture now starts at `first_level`, the asked level or, for a block
    /// compressed format, the nearest finer level whose size is a whole number
    /// of blocks; `freed_bytes` fewer bytes are resident (once no store holds
    /// the old texture).
    Trimmed { first_level: u32, freed_bytes: u64 },
    /// The texture already starts at the asked level or a coarser one.
    Unchanged,
    /// A store has an upload in flight for the variant (a grow not yet published
    /// counts, whatever the device holds): try again when it has finished. Checked
    /// before anything else, so it is also what a trim of a variant being grown
    /// answers when it would otherwise change nothing.
    Busy,
    /// A block compressed texture cannot start at any level in between: the
    /// levels after its current first one are not whole blocks.
    NotBlockAligned,
    /// Nothing of the variant is resident on the device.
    NotResident,
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct TableGpuSharedTexturesFns via (crate::boundary::api().gpu_shared_textures_table);
    impl Table {
        /// Forgets what dropped stores held, so their textures can be freed.
        #[doc(hidden)]
        pub fn prune(&mut self);
    }
}

/// The slot `request` holds in `mirror`'s texture store. `produce` is called
/// only when neither the store nor its device has the revision at the
/// requested level or finer; for a grow the owner makes texels for the whole
/// requested range and the levels already resident are not read from them.
///
/// The slot returned for a variant is the same one for as long as the store
/// holds the variant, whatever happens to the texture in it.
pub fn acquire(
    mirror: &GpuMirrorHandle,
    request: TextureRequest,
    upload: TextureUpload,
    produce: impl FnOnce(&wgpu::Device) -> Result<TextureImage, String>,
) -> Result<u32, SharedTextureError> {
    profiling::profile_scope!("SharedTextures::acquire");
    match begin(mirror, request)? {
        Begin::Slot(slot) => Ok(slot),
        Begin::Make(base) => {
            // No lock is held while the owner makes the texels.
            let device = mirror.store().device_arc();
            let image = produce(&device).map_err(SharedTextureError::Produce)?;
            finish(mirror, request, upload, image, base)
        }
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct GpuSharedTexturesFreeFns via (crate::boundary::api().gpu_shared_textures_free);
    free {
        #[doc(hidden)]
        pub fn table() -> Result<std::sync::MutexGuard<'static, Table>, SharedTextureError>;
        #[doc(hidden)]
        pub fn keys(mirror: &GpuMirrorHandle, store: &Arc<Store>, request: TextureRequest) -> (Key, Key);
        /// The first half of [`acquire`]: the slot if it needs nothing from the
        /// owner (a hit, or the device's texture shared into the slot), else
        /// what the owner has to make.
        #[doc(hidden)]
        pub fn begin(mirror: &GpuMirrorHandle, request: TextureRequest) -> Result<Begin, SharedTextureError>;
        /// The second half of [`acquire`]: installs the owner's texels in the
        /// request's slot.
        #[doc(hidden)]
        pub fn finish(mirror: &GpuMirrorHandle, request: TextureRequest, upload: TextureUpload, image: TextureImage, base: Option<(wgpu::Texture, u32)>) -> Result<u32, SharedTextureError>;
        /// Whether [`acquire`] would need no texels from the owner: this scene's
        /// store holds the revision at the level or finer (or has an upload that
        /// will), or its device already has it.
        pub fn holds(mirror: &GpuMirrorHandle, request: TextureRequest) -> bool;
        /// Whether `mirror`'s store holds a slot for any variant of `asset`.
        pub fn holds_asset(mirror: &GpuMirrorHandle, asset: AssetId) -> bool;
        /// What `mirror`'s store holds for a variant of an asset, if anything.
        pub fn residency(mirror: &GpuMirrorHandle, asset: AssetId, variant: u64) -> Option<Residency>;
        /// What the shared textures of every device take.
        pub fn totals() -> TextureTotals;
        /// Gives back every slot `mirror`'s store holds for `asset`, whatever the
        /// variant. The device's texture goes once no other store shows it. Returns
        /// how many slots were freed. The slot ids go back to the store for reuse:
        /// call it when nothing holds them any more; to drop only the memory, use
        /// [`evict`].
        pub fn release(mirror: &GpuMirrorHandle, asset: AssetId) -> usize;
        /// Drops the textures `mirror`'s store shows for `asset`, every variant,
        /// and keeps the slots: `texture(slot)` is `None` (rows read the reader's
        /// fallback) and no other texture can be given the ids. A later request
        /// for the asset fills the same slots again. The device's texture goes
        /// once no other store shows it. Returns how many slots were vacated.
        /// This, not [`release`], is how a texture is evicted.
        pub fn evict(mirror: &GpuMirrorHandle, asset: AssetId) -> usize;
        /// [`evict`] for one variant: drops the texture `mirror`'s store shows for
        /// `(asset, variant)`, keeps its slot, cancels an upload in flight for it and
        /// takes the store off that variant's device record. The asset's other
        /// variants keep their textures and slots. Returns how many slots it vacated
        /// (0 or 1; 0 also when a lock is poisoned). A later request fills the same slot.
        pub fn evict_variant(mirror: &GpuMirrorHandle, asset: AssetId, variant: u64) -> usize;
        /// Drops the finest levels of the device's texture for `(asset, variant)`
        /// so that it starts at `first_level`: a texture over the smaller range is
        /// made by copying on the GPU and takes the old one's place in the slot of
        /// every store showing it. The owner's decision, never made by a request.
        pub fn trim(mirror: &GpuMirrorHandle, asset: AssetId, variant: u64, first_level: u32) -> Result<TrimOutcome, SharedTextureError>;
        /// Writes the mirror's staged textures within `budget` and runs the
        /// completions of those that became whole, with no lock held. The same
        /// as `World::advance_texture_uploads` without the asset ranking.
        pub fn advance(mirror: &GpuMirrorHandle, budget: UploadBudget, priority: Option<&UploadPriorityFn<'_>>) -> UploadReport;
    }
}
