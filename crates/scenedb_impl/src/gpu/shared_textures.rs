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
//! - **one slot per texture store** for each (asset, variant), which a
//!   caller reads into the rows it writes. A new revision of the content
//!   takes the old one's place;
//! - a **revision** is the owner's too: whatever would change the texels
//!   (the asset's content version, a detail level);
//! - nothing is made or uploaded twice, and no lock is held while the owner
//!   makes texels, which can take a while.
//!
//! The table is process-wide, in the asset registries, so a plugin library's
//! copy of this crate shares it.

#[allow(unused_imports)]
pub use pulsar_scenedb::gpu::shared_textures::*;
#[allow(unused_imports)]
use crate::imps::*;
use std::collections::HashMap;
use std::sync::{Arc, RwLock, Weak};

use crate::assets::AssetId;
use crate::gpu::{GpuMirrorHandle, MipSource, TextureError, TextureStore};





















pub(crate) trait TableGpuSharedTexturesImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_prune(&mut self);
    #[allow(dead_code, clippy::all)]
    fn imp_held(&self, key: Key, revision: u64) -> Option<u32>;
    #[allow(dead_code, clippy::all)]
    fn imp_share(&mut self, key: Key, revision: u64, store: &Arc<Store>) -> Option<wgpu::Texture>;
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

    fn imp_held(&self, key: Key, revision: u64) -> Option<u32> {
        self.slots
            .get(&key)
            .filter(|held| held.revision == revision)
            .map(|held| held.slot)
    }

    /// The device's texture at `revision`, with `store` recorded as a user.
    fn imp_share(&mut self, key: Key, revision: u64, store: &Arc<Store>) -> Option<wgpu::Texture> {
        let shared = self.devices.get_mut(&key)?;
        if shared.revision != revision {
            return None;
        }
        let me = Arc::downgrade(store);
        if !shared.users.iter().any(|user| user.ptr_eq(&me)) {
            shared.users.push(me);
        }
        Some(shared.texture.clone())
    }

}

pub(crate) const API_GPU_SHARED_TEXTURES_TABLE: pulsar_scenedb::gpu::shared_textures::TableGpuSharedTexturesFns = pulsar_scenedb::gpu::shared_textures::TableGpuSharedTexturesFns {
    prune: <Table as TableGpuSharedTexturesImpl>::imp_prune,
    held: <Table as TableGpuSharedTexturesImpl>::imp_held,
    share: <Table as TableGpuSharedTexturesImpl>::imp_share,
};


fn table() -> Result<std::sync::MutexGuard<'static, Table>, SharedTextureError> {
    crate::assets::registries()
        .textures
        .lock()
        .map_err(|_| SharedTextureError::Poisoned)
}

fn keys(mirror: &GpuMirrorHandle, store: &Arc<Store>, request: TextureRequest) -> (Key, Key) {
    let device = mirror.store().imp_device_arc();
    (
        (Arc::as_ptr(store) as usize, request.asset, request.variant),
        (
            Arc::as_ptr(&device) as usize,
            request.asset,
            request.variant,
        ),
    )
}

/// Whether [`acquire`] would need no texels from the owner: this scene's
/// store holds the revision, or its device already has it.
pub fn holds(mirror: &GpuMirrorHandle, request: TextureRequest) -> bool {
    let Some(store) = mirror.imp_texture_store() else {
        return false;
    };
    let (store_key, device_key) = keys(mirror, &store, request);
    table().is_ok_and(|table| {
        table.imp_held(store_key, request.revision).is_some()
            || table
                .devices
                .get(&device_key)
                .is_some_and(|shared| shared.revision == request.revision)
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
    let me = Arc::downgrade(&texture_store);
    table.devices.retain(|(_, shared_asset, _), shared| {
        if *shared_asset == asset {
            shared.users.retain(|user| !user.ptr_eq(&me));
        }
        !shared.users.is_empty()
    });
    keys.len()
}

/// Records `texture` as the device's one copy of the variant.
fn publish_shared(
    device_key: Key,
    revision: u64,
    native_bytes: u64,
    texture: wgpu::Texture,
    owner: Weak<Store>,
    published: Option<PublishedFn>,
) {
    let total = {
        let Ok(mut table) = table() else {
            return;
        };
        table.devices.insert(
            device_key,
            Shared {
                revision,
                native_bytes,
                texture,
                users: vec![owner],
            },
        );
        table
            .devices
            .values()
            .map(|shared| shared.native_bytes)
            .sum()
    };
    if let Some(published) = published {
        published(total);
    }
}

pub(crate) const API_GPU_SHARED_TEXTURES_FREE: pulsar_scenedb::gpu::shared_textures::GpuSharedTexturesFreeFns = pulsar_scenedb::gpu::shared_textures::GpuSharedTexturesFreeFns {
    table,
    keys,
    holds,
    holds_asset,
    release,
    publish_shared,
};
