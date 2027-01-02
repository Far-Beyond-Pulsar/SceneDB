//! GPU textures made from assets: where an asset's GPU forms live.
//!
//! See the API crate's module documentation for the model (resident range,
//! slot stability, lock order). Everything here takes the table's lock before
//! any texture store's, and never holds either while the owner makes texels or
//! while a whole upload copies them to the queue.

#[allow(unused_imports)]
pub use pulsar_scenedb::gpu::shared_textures::*;
#[allow(unused_imports)]
use crate::imps::*;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};

use crate::assets::AssetId;
use crate::gpu::{
    GpuMirrorHandle, TextureError, TextureStore, UploadBudget, UploadPriorityFn, UploadReport,
};

pub(crate) trait TableGpuSharedTexturesImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_prune(&mut self);
}

impl TableGpuSharedTexturesImpl for Table {
    /// Forgets what dropped stores held, so their textures can be freed.
    fn imp_prune(&mut self) {
        self.slots.retain(|_, held| held.owner.strong_count() != 0);
        self.devices.retain(|_, shared| {
            shared.users.retain(|user| user.strong_count() != 0);
            !shared.users.is_empty()
        });
    }
}

pub(crate) const API_GPU_SHARED_TEXTURES_TABLE: pulsar_scenedb::gpu::shared_textures::TableGpuSharedTexturesFns = pulsar_scenedb::gpu::shared_textures::TableGpuSharedTexturesFns {
    prune: <Table as TableGpuSharedTexturesImpl>::imp_prune,
};

/// Tells one in-flight upload from another for the same slot.
static NEXT_TICKET: AtomicU64 = AtomicU64::new(1);

fn table() -> Result<std::sync::MutexGuard<'static, Table>, SharedTextureError> {
    crate::assets::registries()
        .textures
        .lock()
        .map_err(|_| SharedTextureError::Poisoned)
}

fn keys(mirror: &GpuMirrorHandle, store: &Arc<Store>, request: TextureRequest) -> (Key, Key) {
    (
        (Arc::as_ptr(store) as usize, request.asset, request.variant),
        device_key(mirror, request.asset, request.variant),
    )
}

fn device_key(mirror: &GpuMirrorHandle, asset: AssetId, variant: u64) -> Key {
    let device = mirror.store().imp_device_arc();
    (Arc::as_ptr(&device) as usize, asset, variant)
}

/// The request with its first level clamped to the chain.
fn normalize(request: TextureRequest) -> Result<TextureRequest, SharedTextureError> {
    if request.total_levels == 0 {
        return Err(SharedTextureError::Produce(
            "a texture request needs at least one level".into(),
        ));
    }
    Ok(TextureRequest {
        first_level: request.first_level.min(request.total_levels - 1),
        ..request
    })
}

fn store_error(store: &TextureStore, error: TextureError) -> SharedTextureError {
    SharedTextureError::Store {
        error,
        slots: store.slot_capacity(),
    }
}

/// Whether the slot shows, or an upload in flight will show, the revision at
/// the requested level or finer.
fn satisfies(held: &Held, request: &TextureRequest) -> bool {
    held.revision == request.revision
        && (held.first_level <= request.first_level
            || held
                .pending
                .is_some_and(|pending| pending.first_level <= request.first_level))
}

/// Whether the upload in flight for the slot is left to finish although the
/// request wants a finer level than it will have: a restage cancels the work
/// done, so it needs the target to have moved by 2 or more levels, or no band
/// to have been written yet.
fn keeps_upload(held: &Held, request: &TextureRequest, store: &Arc<Store>) -> bool {
    let Some(pending) = held.pending else {
        return false;
    };
    held.revision == request.revision
        && pending.first_level > request.first_level
        && pending.first_level - request.first_level < 2
        && store
            .read()
            .is_ok_and(|store| store.imp_staged_written(held.slot).is_some_and(|bytes| bytes > 0))
}

fn begin(
    mirror: &GpuMirrorHandle,
    request: TextureRequest,
) -> Result<Begin, SharedTextureError> {
    let request = normalize(request)?;
    let texture_store = mirror
        .imp_texture_store()
        .ok_or(SharedTextureError::NoTextureStore)?;
    let (store_key, device_key) = keys(mirror, &texture_store, request);
    let mut guard = table()?;
    let table = &mut *guard;
    table.imp_prune();
    if let Some(held) = table.slots.get(&store_key) {
        if satisfies(held, &request) || keeps_upload(held, &request, &texture_store) {
            return Ok(Begin::Slot(held.slot));
        }
    }
    let mut base: Option<(wgpu::Texture, u32)> = None;
    if let Some(shared) = table.devices.get_mut(&device_key) {
        if shared.revision == request.revision && shared.total_levels == request.total_levels {
            if shared.first_level <= request.first_level {
                // The device has enough: show it in this store's slot.
                let me = Arc::downgrade(&texture_store);
                if !shared.users.iter().any(|user| user.ptr_eq(&me)) {
                    shared.users.push(me.clone());
                }
                let (texture, first_level, resident_bytes) =
                    (shared.texture.clone(), shared.first_level, shared.resident_bytes);
                let mut store = texture_store
                    .write()
                    .map_err(|_| SharedTextureError::Poisoned)?;
                let slot = match table.slots.get(&store_key).map(|held| held.slot) {
                    Some(slot) => {
                        store
                            .imp_replace(slot, texture, first_level)
                            .map_err(|error| store_error(&store, error))?;
                        slot
                    }
                    None => store
                        .imp_register_shared(texture, first_level)
                        .map_err(|error| store_error(&store, error))?,
                };
                drop(store);
                table.slots.insert(
                    store_key,
                    Held {
                        owner: me,
                        revision: request.revision,
                        slot,
                        first_level,
                        resident_bytes,
                        pending: None,
                    },
                );
                return Ok(Begin::Slot(slot));
            }
            base = Some((shared.texture.clone(), shared.first_level));
        }
    }
    // The slot's own texture is a base too, when it is of the same image and
    // finer than the device's.
    if let Some(held) = table.slots.get(&store_key) {
        if held.revision == request.revision
            && held.first_level != NOT_RESIDENT
            && base.as_ref().is_none_or(|(_, first)| held.first_level < *first)
        {
            if let Ok(store) = texture_store.read() {
                if let Some(texture) = store.imp_texture(held.slot) {
                    base = Some((texture.clone(), held.first_level));
                }
            }
        }
    }
    // The owner is asked for texels only if the texture can be bound when
    // they arrive: a request that needs a physical slot while the table is full
    // is refused before `produce` runs.
    {
        let store = texture_store
            .read()
            .map_err(|_| SharedTextureError::Poisoned)?;
        let placed = table
            .slots
            .get(&store_key)
            .is_some_and(|held| store.imp_has_physical(held.slot));
        if !placed && store.physical_free() == 0 {
            return Err(store_error(&store, TextureError::PhysicalSlotsExhausted));
        }
    }
    Ok(Begin::Make(base))
}

fn finish(
    mirror: &GpuMirrorHandle,
    request: TextureRequest,
    upload: TextureUpload,
    image: TextureImage,
    base: Option<(wgpu::Texture, u32)>,
) -> Result<u32, SharedTextureError> {
    let request = normalize(request)?;
    let wanted = request.total_levels - request.first_level;
    if image.descriptor.mip_level_count != wanted {
        return Err(SharedTextureError::Produce(format!(
            "the texture has {} levels but the request asks for levels {}..{} ({wanted})",
            image.descriptor.mip_level_count, request.first_level, request.total_levels
        )));
    }
    let texture_store = mirror
        .imp_texture_store()
        .ok_or(SharedTextureError::NoTextureStore)?;
    let device = mirror.store().imp_device_arc();
    let (store_key, device_key) = keys(mirror, &texture_store, request);
    // New level n is the base's level n - (base first - new first).
    let base = base.map(|(texture, first)| (texture, first as i32 - request.first_level as i32));
    let owner = Arc::downgrade(&texture_store);
    let slots_now = || texture_store.read().map_or(0, |store| store.slot_capacity());

    match upload {
        TextureUpload::Whole => {
            // A full physical table refuses before the texels are copied, not after.
            {
                let guard = table()?;
                let store = texture_store
                    .read()
                    .map_err(|_| SharedTextureError::Poisoned)?;
                let placed = guard
                    .slots
                    .get(&store_key)
                    .is_some_and(|held| store.imp_has_physical(held.slot));
                if !placed && store.physical_free() == 0 {
                    return Err(store_error(&store, TextureError::PhysicalSlotsExhausted));
                }
            }
            // The CPU work of a whole upload (the texels to the queue) runs
            // before any lock is taken.
            let texture = TextureStore::imp_make_mips(
                &device,
                mirror.queue(),
                &image.descriptor,
                &*image.texels,
                base,
            )
            .map_err(|error| SharedTextureError::Store {
                error,
                slots: slots_now(),
            })?;
            let resident_bytes = TextureStore::imp_bytes_of(&texture);
            let mut guard = table()?;
            let table = &mut *guard;
            if let Some(held) = table.slots.get(&store_key) {
                if satisfies(held, &request) {
                    // Another caller got there first.
                    return Ok(held.slot);
                }
            }
            let mut store = texture_store
                .write()
                .map_err(|_| SharedTextureError::Poisoned)?;
            let slot = match table.slots.get(&store_key).map(|held| held.slot) {
                Some(slot) => {
                    store
                        .imp_replace(slot, texture.clone(), request.first_level)
                        .map_err(|error| store_error(&store, error))?;
                    slot
                }
                None => store
                    .imp_register_shared(texture.clone(), request.first_level)
                    .map_err(|error| store_error(&store, error))?,
            };
            store.upload_count += 1;
            drop(store);
            table.slots.insert(
                store_key,
                Held {
                    owner: owner.clone(),
                    revision: request.revision,
                    slot,
                    first_level: request.first_level,
                    resident_bytes,
                    pending: None,
                },
            );
            drop(guard);
            publish_shared(
                device_key,
                request.revision,
                request.first_level,
                request.total_levels,
                image.native_bytes,
                texture,
                owner,
                image.published,
                None,
            );
            Ok(slot)
        }
        TextureUpload::Staged => {
            let mut guard = table()?;
            let table = &mut *guard;
            if let Some(held) = table.slots.get(&store_key) {
                if satisfies(held, &request) {
                    return Ok(held.slot);
                }
            }
            let mut store = texture_store
                .write()
                .map_err(|_| SharedTextureError::Poisoned)?;
            let old = table.slots.get(&store_key);
            let replace = old.map(|held| held.slot);
            // What the slot keeps showing until the new texture is whole.
            let (shown_first, shown_bytes) = match old {
                Some(held) if held.revision == request.revision => {
                    (held.first_level, held.resident_bytes)
                }
                Some(held) => (NOT_RESIDENT, held.resident_bytes),
                None => (NOT_RESIDENT, 0),
            };
            let ticket = NEXT_TICKET.fetch_add(1, Ordering::Relaxed);
            let bytes = super::assets::descriptor_bytes(&image.descriptor);
            let (native_bytes, published) = (image.native_bytes, image.published);
            let (revision, first_level, total_levels) =
                (request.revision, request.first_level, request.total_levels);
            let on_owner = owner.clone();
            // Published when whole, not now: another scene must not share half
            // a texture. Runs from the completion, with no lock held.
            let on_complete = Box::new(move |texture: &wgpu::Texture| {
                publish_shared(
                    device_key,
                    revision,
                    first_level,
                    total_levels,
                    native_bytes,
                    texture.clone(),
                    on_owner,
                    published,
                    Some(ticket),
                );
            });
            let slot = store
                .imp_register_mips_staged(
                    &device,
                    &image.descriptor,
                    image.texels,
                    replace,
                    request.asset.0,
                    Some(on_complete),
                    base,
                    request.first_level,
                )
                .map_err(|error| store_error(&store, error))?;
            drop(store);
            table.slots.insert(
                store_key,
                Held {
                    owner,
                    revision: request.revision,
                    slot,
                    first_level: shown_first,
                    resident_bytes: shown_bytes,
                    pending: Some(Pending {
                        ticket,
                        first_level: request.first_level,
                        bytes,
                    }),
                },
            );
            Ok(slot)
        }
    }
}

/// What every device's shared textures take, with the textures still being
/// written counted beside the ones they replace.
fn totals_of(table: &Table) -> TextureTotals {
    let native_bytes = table.devices.values().map(|shared| shared.native_bytes).sum();
    let resident_bytes = table
        .devices
        .values()
        .map(|shared| shared.resident_bytes)
        .sum::<u64>()
        + table
            .slots
            .values()
            .filter_map(|held| held.pending)
            .map(|pending| pending.bytes)
            .sum::<u64>();
    TextureTotals {
        native_bytes,
        resident_bytes,
    }
}

/// Whether [`acquire`] would need no texels from the owner: this scene's
/// store holds the revision at the level or finer (or has an upload that
/// will), or its device already has it.
pub fn holds(mirror: &GpuMirrorHandle, request: TextureRequest) -> bool {
    let Ok(request) = normalize(request) else {
        return false;
    };
    let Some(store) = mirror.imp_texture_store() else {
        return false;
    };
    let (store_key, device_key) = keys(mirror, &store, request);
    table().is_ok_and(|table| {
        table
            .slots
            .get(&store_key)
            .is_some_and(|held| satisfies(held, &request))
            || table.devices.get(&device_key).is_some_and(|shared| {
                shared.revision == request.revision
                    && shared.total_levels == request.total_levels
                    && shared.first_level <= request.first_level
            })
    })
}

/// Whether `mirror`'s store holds a slot for any variant of `asset`.
pub fn holds_asset(mirror: &GpuMirrorHandle, asset: AssetId) -> bool {
    let Some(store) = mirror.imp_texture_store() else {
        return false;
    };
    let address = Arc::as_ptr(&store) as usize;
    table().is_ok_and(|table| {
        table
            .slots
            .keys()
            .any(|(owner, held, _)| *owner == address && *held == asset)
    })
}

/// What `mirror`'s store holds for a variant of an asset, if anything.
pub fn residency(mirror: &GpuMirrorHandle, asset: AssetId, variant: u64) -> Option<Residency> {
    let store = mirror.imp_texture_store()?;
    let key = (Arc::as_ptr(&store) as usize, asset, variant);
    let table = table().ok()?;
    let held = table.slots.get(&key)?;
    Some(Residency {
        slot: held.slot,
        revision: held.revision,
        first_level: (held.first_level != NOT_RESIDENT).then_some(held.first_level),
        resident_bytes: held.resident_bytes,
        pending_first_level: held.pending.map(|pending| pending.first_level),
    })
}

/// What the shared textures of every device take.
pub fn totals() -> TextureTotals {
    table().map(|table| totals_of(&table)).unwrap_or_default()
}

/// Gives back every slot `mirror`'s store holds for `asset`, whatever the
/// variant. The device's texture goes once no other store shows it. Returns
/// how many slots were freed.
pub fn release(mirror: &GpuMirrorHandle, asset: AssetId) -> usize {
    let Some(texture_store) = mirror.imp_texture_store() else {
        return 0;
    };
    let Ok(mut table) = table() else {
        return 0;
    };
    let store_address = Arc::as_ptr(&texture_store) as usize;
    let keys: Vec<Key> = table
        .slots
        .keys()
        .filter(|(store, held, _)| *store == store_address && *held == asset)
        .copied()
        .collect();
    if keys.is_empty() {
        return 0;
    }
    let Ok(mut store) = texture_store.write() else {
        return 0;
    };
    for key in &keys {
        if let Some(held) = table.slots.remove(key) {
            let _ = store.imp_unregister(held.slot);
        }
    }
    drop(store);
    forget_user(&mut table, &texture_store, asset, None);
    keys.len()
}

/// Takes `store` off the users of `asset`'s device textures; those left with
/// no user go.
fn forget_user(table: &mut Table, store: &Arc<Store>, asset: AssetId, only: Option<u64>) {
    let me = Arc::downgrade(store);
    table.devices.retain(|(_, shared_asset, shared_variant), shared| {
        if *shared_asset == asset && only.is_none_or(|variant| variant == *shared_variant) {
            shared.users.retain(|user| !user.ptr_eq(&me));
        }
        !shared.users.is_empty()
    });
}

/// Drops the textures `mirror`'s store shows for `asset`, every variant, and
/// keeps the slots.
pub fn evict(mirror: &GpuMirrorHandle, asset: AssetId) -> usize {
    evict_matching(mirror, asset, None)
}

/// Drops the texture `mirror`'s store shows for one variant of `asset`, and keeps
/// the slot; the asset's other variants are untouched.
pub fn evict_variant(mirror: &GpuMirrorHandle, asset: AssetId, variant: u64) -> usize {
    evict_matching(mirror, asset, Some(variant))
}

fn evict_matching(mirror: &GpuMirrorHandle, asset: AssetId, only: Option<u64>) -> usize {
    let Some(texture_store) = mirror.imp_texture_store() else {
        return 0;
    };
    let Ok(mut table) = table() else {
        return 0;
    };
    let store_address = Arc::as_ptr(&texture_store) as usize;
    let keys: Vec<Key> = table
        .slots
        .keys()
        .filter(|(store, held, variant)| {
            *store == store_address
                && *held == asset
                && only.is_none_or(|only| only == *variant)
        })
        .copied()
        .collect();
    if keys.is_empty() {
        return 0;
    }
    let Ok(mut store) = texture_store.write() else {
        return 0;
    };
    let mut vacated = 0;
    for key in &keys {
        if let Some(held) = table.slots.get_mut(key) {
            if store.imp_vacate(held.slot).is_ok() {
                held.first_level = NOT_RESIDENT;
                held.resident_bytes = 0;
                held.pending = None;
                vacated += 1;
            }
        }
    }
    drop(store);
    forget_user(&mut table, &texture_store, asset, only);
    vacated
}

/// Drops the finest levels of the device's texture for `(asset, variant)` so
/// that it starts at `first_level`.
pub fn trim(
    mirror: &GpuMirrorHandle,
    asset: AssetId,
    variant: u64,
    first_level: u32,
) -> Result<TrimOutcome, SharedTextureError> {
    profiling::profile_scope!("SharedTextures::trim");
    let device = mirror.store().imp_device_arc();
    let device_key = device_key(mirror, asset, variant);
    let mut guard = table()?;
    let table = &mut *guard;
    table.imp_prune();
    // Any store with an upload in flight for the variant, whether or not it is
    // among the device record's users yet: its completion would publish over
    // the trimmed texture.
    if table.slots.iter().any(|((_, held_asset, held_variant), held)| {
        *held_asset == asset
            && *held_variant == variant
            && held.pending.is_some()
            && held.owner.strong_count() != 0
    }) {
        return Ok(TrimOutcome::Busy);
    }
    let Some(shared) = table.devices.get(&device_key) else {
        return Ok(TrimOutcome::NotResident);
    };
    let wanted = first_level.min(shared.total_levels.saturating_sub(1));
    if wanted <= shared.first_level {
        return Ok(TrimOutcome::Unchanged);
    }
    // A block compressed texture can only start at a level whose size is whole
    // blocks (wgpu validates it): the nearest finer such level.
    let (block_width, block_height) = shared.texture.format().block_dimensions();
    let (old_width, old_height) = (shared.texture.width(), shared.texture.height());
    let aligned = |level: u32| {
        let delta = level - shared.first_level;
        (old_width >> delta).max(1).is_multiple_of(block_width)
            && (old_height >> delta).max(1).is_multiple_of(block_height)
    };
    let Some(first) = (shared.first_level + 1..=wanted).rev().find(|level| aligned(*level)) else {
        return Ok(TrimOutcome::NotBlockAligned);
    };
    let stores: Vec<Arc<Store>> = shared.users.iter().filter_map(Weak::upgrade).collect();
    let store_key = |store: &Arc<Store>| (Arc::as_ptr(store) as usize, asset, variant);
    let old = shared.texture.clone();
    if !old.usage().contains(wgpu::TextureUsages::COPY_SRC) {
        return Err(SharedTextureError::Produce(
            "the shared texture was not made with COPY_SRC and cannot be trimmed".into(),
        ));
    }
    let (revision, old_first, old_bytes) = (shared.revision, shared.first_level, shared.resident_bytes);

    // The smaller texture is made from the larger by copying on the GPU.
    let delta = first - old_first;
    let desc = wgpu::TextureDescriptor {
        label: Some("Shared Texture (trimmed)"),
        size: wgpu::Extent3d {
            width: (old.width() >> delta).max(1),
            height: (old.height() >> delta).max(1),
            depth_or_array_layers: 1,
        },
        mip_level_count: old.mip_level_count() - delta,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: old.format(),
        usage: old.usage() | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    };
    let new = {
        let _vram_owner = super::vram::owner();
        device.create_texture(&desc)
    };
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("scenedb texture trim"),
    });
    for level in 0..desc.mip_level_count {
        let extent = wgpu::Extent3d {
            width: (desc.size.width >> level).max(1),
            height: (desc.size.height >> level).max(1),
            depth_or_array_layers: 1,
        }
        .physical_size(desc.format);
        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &old,
                mip_level: level + delta,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture: &new,
                mip_level: level,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            extent,
        );
    }
    mirror.queue().submit([encoder.finish()]);
    let new_bytes = TextureStore::imp_bytes_of(&new);

    // Every store showing the old texture shows the new one, in the same slot.
    for store in &stores {
        let Some(held) = table.slots.get_mut(&store_key(store)) else {
            continue;
        };
        if held.revision != revision
            || held.first_level == NOT_RESIDENT
            || held.first_level >= first
        {
            continue;
        }
        let Ok(mut guard) = store.write() else {
            continue;
        };
        if guard.imp_replace(held.slot, new.clone(), first).is_ok() {
            held.first_level = first;
            held.resident_bytes = new_bytes;
        }
    }
    if let Some(shared) = table.devices.get_mut(&device_key) {
        shared.texture = new;
        shared.first_level = first;
        shared.resident_bytes = new_bytes;
    }
    Ok(TrimOutcome::Trimmed {
        first_level: first,
        freed_bytes: old_bytes.saturating_sub(new_bytes),
    })
}

/// Writes the mirror's staged textures within `budget`, then runs the
/// completions of those that became whole, with no lock held.
pub fn advance(
    mirror: &GpuMirrorHandle,
    budget: UploadBudget,
    priority: Option<&UploadPriorityFn<'_>>,
) -> UploadReport {
    let Some(store) = mirror.imp_texture_store() else {
        return UploadReport::default();
    };
    let (report, completed) = {
        let Ok(mut guard) = store.write() else {
            return UploadReport::default();
        };
        let report = guard.imp_advance_uploads(mirror.queue(), budget, priority);
        (report, guard.imp_take_completed())
    };
    for done in completed {
        done.run();
    }
    report
}

/// Records `texture` as the device's copy of the variant at its range, and
/// shows it in the slots of the stores that show a coarser one.
///
/// Nothing is recorded unless the owner's slot still waits for this very
/// upload (`ticket`; none for a whole upload, which is only checked for its
/// revision): a slot that was released, evicted or taken over by a later
/// upload has nothing to show, and a record no slot shows would count in the
/// totals. When the device already has the revision at the same level or a
/// finer one (another store got there first), that record stays, and the owner's
/// slot is switched to it: the coarser texture the owner just made is dropped.
#[expect(clippy::too_many_arguments, reason = "one publish step; a struct would only rename the arguments")]
fn publish_shared(
    device_key: Key,
    revision: u64,
    first_level: u32,
    total_levels: u32,
    native_bytes: u64,
    texture: wgpu::Texture,
    owner: Weak<Store>,
    published: Option<PublishedFn>,
    ticket: Option<u64>,
) {
    let totals = {
        let Ok(mut guard) = table() else {
            return;
        };
        let table = &mut *guard;
        let (_, asset, variant) = device_key;
        let owner_key = (owner.as_ptr() as usize, asset, variant);
        let still_waiting = owner.strong_count() != 0
            && table.slots.get(&owner_key).is_some_and(|held| {
                held.revision == revision
                    && ticket.is_none_or(|ticket| {
                        held.pending.is_some_and(|pending| pending.ticket == ticket)
                    })
            });
        if !still_waiting {
            return;
        }
        let resident_bytes = TextureStore::imp_bytes_of(&texture);
        let finer = table.devices.get(&device_key).is_some_and(|old| {
            old.revision == revision
                && old.total_levels == total_levels
                && old.first_level <= first_level
        });
        if finer {
            // The record stays; the owner's slot follows it.
            let (kept, kept_first, kept_bytes) = {
                let old = table.devices.get_mut(&device_key).expect("checked above");
                if !old.users.iter().any(|user| user.ptr_eq(&owner)) {
                    old.users.push(owner.clone());
                }
                (old.texture.clone(), old.first_level, old.resident_bytes)
            };
            let held = table.slots.get_mut(&owner_key).expect("checked above");
            let switched = owner.upgrade().is_some_and(|store| {
                store
                    .write()
                    .is_ok_and(|mut store| store.imp_replace(held.slot, kept, kept_first).is_ok())
            });
            if switched {
                held.first_level = kept_first;
                held.resident_bytes = kept_bytes;
            }
            held.pending = None;
        } else {
            let mut users = match table.devices.remove(&device_key) {
                Some(old) if old.revision == revision => old.users,
                _ => Vec::new(),
            };
            if !users.iter().any(|user| user.ptr_eq(&owner)) {
                users.push(owner.clone());
            }
            if let Some(held) = table.slots.get_mut(&owner_key) {
                held.first_level = first_level;
                held.resident_bytes = resident_bytes;
                held.pending = None;
            }
            // Stores showing a coarser texture of the same revision follow: one
            // allocation, and the old one is freed. A vacated slot stays
            // vacated, and one with an upload in flight finishes it.
            for user in &users {
                if user.ptr_eq(&owner) {
                    continue;
                }
                let Some(store) = user.upgrade() else {
                    continue;
                };
                let Some(held) = table
                    .slots
                    .get_mut(&(Arc::as_ptr(&store) as usize, asset, variant))
                else {
                    continue;
                };
                if held.revision != revision
                    || held.pending.is_some()
                    || held.first_level == NOT_RESIDENT
                    || held.first_level <= first_level
                {
                    continue;
                }
                let Ok(mut guard) = store.write() else {
                    continue;
                };
                if guard.imp_replace(held.slot, texture.clone(), first_level).is_ok() {
                    held.first_level = first_level;
                    held.resident_bytes = resident_bytes;
                }
            }
            table.devices.insert(
                device_key,
                Shared {
                    revision,
                    first_level,
                    total_levels,
                    native_bytes,
                    resident_bytes,
                    texture,
                    users,
                },
            );
        }
        totals_of(table)
    };
    if let Some(published) = published {
        published(totals.native_bytes, totals.resident_bytes);
    }
}

pub(crate) const API_GPU_SHARED_TEXTURES_FREE: pulsar_scenedb::gpu::shared_textures::GpuSharedTexturesFreeFns = pulsar_scenedb::gpu::shared_textures::GpuSharedTexturesFreeFns {
    table,
    keys,
    begin,
    finish,
    holds,
    holds_asset,
    residency,
    totals,
    release,
    evict,
    evict_variant,
    trim,
    advance,
};
