//! `gpu::shared_textures`: one upload per device and asset variant, one slot
//! per texture store, slots given back when released, and a texture's resident
//! range of mip levels changed in place: grown by copying on the GPU, trimmed
//! by the owner, evicted without giving the slot up.
//!
//! Every test needs a GPU adapter and skips (printing `SKIPPED`) without one,
//! or fails when `PULSAR_REQUIRE_GPU=1`;
//! each prints `ran` when it did run, so a run can be counted
//! (`cargo test ... -- --nocapture | grep "\[gpu-test\]"`).
//!
//! The tests of this file take turns (`serial`): the shared-texture table is
//! process-wide, so its totals are only meaningful while nothing else uses it.

extern crate scenedb_api as pulsar_scenedb;

use pulsar_scenedb::gpu::shared_textures::{
    self, SharedTextureError, TextureImage, TextureRequest, TextureUpload, TrimOutcome, NOT_RESIDENT,
};
use pulsar_scenedb::gpu::{
    EngineGpuContext, GpuMirrorHandle, MipSource, SceneGpuConfig, SceneGpuStore, TextureError,
    TextureStore, UploadBudget,
};
use pulsar_scenedb::AssetId;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

/// A mip chain as the bytes of its levels.
struct Chain(Vec<Vec<u8>>);

impl MipSource for Chain {
    fn level_count(&self) -> u32 {
        self.0.len() as u32
    }

    fn level(&self, level: u32) -> &[u8] {
        &self.0[level as usize]
    }
}

struct Gpu {
    ctx: EngineGpuContext,
    bc: bool,
    _serial: std::sync::MutexGuard<'static, ()>,
}

/// A test without a GPU is skipped, unless `PULSAR_REQUIRE_GPU=1`: then it fails.
fn require_gpu(test: &str, what: &str) {
    if std::env::var("PULSAR_REQUIRE_GPU").is_ok_and(|value| value == "1") {
        panic!("[gpu-test] {test}: {what} and PULSAR_REQUIRE_GPU=1");
    }
    eprintln!("[gpu-test] {test}: SKIPPED ({what})");
}

/// The image the ranged tests use: `W` x `W`, `LEVELS` levels.
const W: u32 = 64;
const LEVELS: u32 = 7;

/// A context, or `None` (and a note) without an adapter. Holds the lock that
/// makes the tests of this file take turns, and takes the one that serialises
/// device creation (several wgpu instances created at once crash lavapipe).
fn gpu(test: &str) -> Option<Gpu> {
    static SERIAL: Mutex<()> = Mutex::new(());
    static DEVICE_CREATION: Mutex<()> = Mutex::new(());
    let serial = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
    let _creation = DEVICE_CREATION.lock().unwrap_or_else(|p| p.into_inner());
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }))
    .ok();
    let Some(adapter) = adapter else {
        require_gpu(test, "no adapter");
        return None;
    };
    let bc = adapter
        .features()
        .contains(wgpu::Features::TEXTURE_COMPRESSION_BC);
    let required_features = if bc {
        wgpu::Features::TEXTURE_COMPRESSION_BC
    } else {
        wgpu::Features::empty()
    };
    let device = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("shared-textures-test"),
        required_features,
        ..Default::default()
    }));
    let Ok((device, queue)) = device else {
        require_gpu(test, "no device");
        return None;
    };
    eprintln!("[gpu-test] {test}: ran");
    Some(Gpu {
        ctx: EngineGpuContext::new(Arc::new(device), Arc::new(queue)),
        bc,
        _serial: serial,
    })
}

fn scene(ctx: &EngineGpuContext, slots: u32) -> GpuMirrorHandle {
    let store = Arc::new(SceneGpuStore::new(
        ctx,
        SceneGpuConfig {
            classes: vec![],
            tombstone_headroom: 0,
            max_cells_metadata: 0,
        },
    ));
    GpuMirrorHandle::new(store, Arc::clone(ctx.queue()))
        .with_texture_store(Arc::new(RwLock::new(TextureStore::new(slots))))
        .expect("a texture store on the mirror's device")
}

fn slot_texture(scene: &GpuMirrorHandle, slot: u32) -> Option<wgpu::Texture> {
    scene.texture_store().unwrap().read().unwrap().texture(slot).cloned()
}

fn finish_uploads(scene: &GpuMirrorHandle) {
    let store = scene.texture_store().unwrap();
    let mut rounds = 0;
    while store.read().unwrap().has_staged_uploads() {
        shared_textures::advance(
            scene,
            UploadBudget {
                bytes: usize::MAX,
                time: None,
            },
            None,
        );
        rounds += 1;
        assert!(rounds < 100, "the uploads never finished");
    }
}

// ---------------------------------------------------------------------------
// One-level images (the share-and-release tests)
// ---------------------------------------------------------------------------

fn image() -> TextureImage {
    TextureImage {
        descriptor: wgpu::TextureDescriptor {
            label: Some("shared-textures-test"),
            size: wgpu::Extent3d {
                width: 4,
                height: 4,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        },
        texels: Arc::new(Chain(vec![vec![7; 64]])),
        native_bytes: 64,
        published: None,
    }
}

/// Requests `request`, counting how often the owner is asked for texels.
fn take(
    scene: &GpuMirrorHandle,
    request: TextureRequest,
    upload: TextureUpload,
    made: &AtomicUsize,
) -> Result<u32, SharedTextureError> {
    shared_textures::acquire(scene, request, upload, |_| {
        made.fetch_add(1, Ordering::Relaxed);
        Ok(image())
    })
}

fn request(asset: &str, variant: u64, revision: u64) -> TextureRequest {
    TextureRequest {
        asset: AssetId::of("shared-textures-test", asset),
        variant,
        revision,
        first_level: 0,
        total_levels: 1,
    }
}

#[test]
fn a_variant_is_made_once_and_shared_between_the_scenes_of_a_device() {
    let Some(gpu) = gpu("a_variant_is_made_once") else {
        return;
    };
    let ctx = &gpu.ctx;
    let (first, second) = (scene(ctx, 8), scene(ctx, 8));
    let made = AtomicUsize::new(0);
    let wanted = request("shared", 0, 1);

    let slot = take(&first, wanted, TextureUpload::Whole, &made).unwrap();
    assert_eq!(
        take(&first, wanted, TextureUpload::Whole, &made).unwrap(),
        slot
    );
    assert!(shared_textures::holds(&second, wanted));
    take(&second, wanted, TextureUpload::Whole, &made).unwrap();
    assert_eq!(made.load(Ordering::Relaxed), 1);

    // Another variant of the same asset is other texels.
    let data = request("shared", 1, 1);
    assert!(!shared_textures::holds(&first, data));
    assert_ne!(
        take(&first, data, TextureUpload::Whole, &made).unwrap(),
        slot
    );
    assert_eq!(made.load(Ordering::Relaxed), 2);
}

#[test]
fn a_new_revision_takes_the_old_ones_place_and_release_gives_slots_back() {
    let Some(gpu) = gpu("a_new_revision_takes_the_old_ones_place") else {
        return;
    };
    // Three physical slots, one reserved: two textures can be bound.
    let scene = scene(&gpu.ctx, 3);
    let made = AtomicUsize::new(0);

    let old = take(
        &scene,
        request("reloaded", 0, 1),
        TextureUpload::Whole,
        &made,
    )
    .unwrap();
    let new = take(
        &scene,
        request("reloaded", 0, 2),
        TextureUpload::Whole,
        &made,
    )
    .unwrap();
    assert_eq!(new, old, "the replaced slot is reused");
    take(
        &scene,
        request("reloaded", 1, 2),
        TextureUpload::Whole,
        &made,
    )
    .unwrap();

    let other = request("other", 0, 1);
    let full = take(&scene, other, TextureUpload::Whole, &made);
    assert!(
        matches!(
            full,
            Err(SharedTextureError::Store { error: TextureError::PhysicalSlotsExhausted, slots: 2 })
        ),
        "{full:?}"
    );
    assert_eq!(
        shared_textures::release(&scene, request("reloaded", 0, 2).asset),
        2
    );
    take(&scene, other, TextureUpload::Whole, &made).unwrap();
    // Released and held by no other scene: made again when asked for.
    assert!(!shared_textures::holds(&scene, request("reloaded", 0, 2)));
}

#[test]
fn a_staged_texture_is_shared_only_once_it_is_whole() {
    let Some(gpu) = gpu("a_staged_texture_is_shared_only_once_whole") else {
        return;
    };
    let ctx = &gpu.ctx;
    let (first, second) = (scene(ctx, 4), scene(ctx, 4));
    let made = AtomicUsize::new(0);
    let wanted = request("staged", 0, 1);

    take(&first, wanted, TextureUpload::Staged, &made).unwrap();
    assert!(!shared_textures::holds(&second, wanted));
    finish_uploads(&first);
    assert!(shared_textures::holds(&second, wanted));
    take(&second, wanted, TextureUpload::Staged, &made).unwrap();
    assert_eq!(made.load(Ordering::Relaxed), 1);
}

#[test]
fn an_owner_that_cannot_make_the_texels_takes_no_slot() {
    let Some(gpu) = gpu("an_owner_that_cannot_make_the_texels") else {
        return;
    };
    // One usable physical slot (slot 0 is never handed out).
    let scene = scene(&gpu.ctx, 2);
    let wanted = request("broken", 0, 1);
    let failed = shared_textures::acquire(&scene, wanted, TextureUpload::Whole, |_| {
        Err("not an image".into())
    });
    assert!(matches!(failed, Err(SharedTextureError::Produce(_))));
    take(&scene, wanted, TextureUpload::Whole, &AtomicUsize::new(0)).unwrap();
}

#[test]
fn a_texture_that_does_not_fit_the_requested_range_is_refused() {
    let Some(gpu) = gpu("a_texture_that_does_not_fit") else {
        return;
    };
    let scene = scene(&gpu.ctx, 2);
    // The request wants levels 0..3, the owner makes one.
    let mut wanted = request("misfit", 0, 1);
    wanted.total_levels = 3;
    let made = AtomicUsize::new(0);
    let refused = take(&scene, wanted, TextureUpload::Whole, &made);
    assert!(
        matches!(refused, Err(SharedTextureError::Produce(_))),
        "{refused:?}"
    );
    // Nothing was taken.
    assert!(!shared_textures::holds_asset(&scene, wanted.asset));
}

// ---------------------------------------------------------------------------
// Ranged textures
// ---------------------------------------------------------------------------

/// Bytes of a level of `size` texels square.
fn level_len(format: wgpu::TextureFormat, size: u32) -> usize {
    let (block, _) = format.block_dimensions();
    let blocks = size.div_ceil(block) as usize;
    blocks * blocks * format.block_copy_size(None).unwrap() as usize
}

/// Recognisable bytes of the absolute level `level`.
fn pattern(level: u32, length: usize) -> Vec<u8> {
    (0..length)
        .map(|i| (i as u32 * 7 + level * 41 + 3) as u8)
        .collect()
}

/// What the owner makes for levels `first..LEVELS`. The levels from
/// `poison_from` on are filled with garbage: a texture that shows the right
/// bytes there got them from a copy of the resident texture, not from here.
fn ranged_image(
    format: wgpu::TextureFormat,
    first: u32,
    poison_from: u32,
) -> TextureImage {
    let levels = (first..LEVELS)
        .map(|level| {
            let length = level_len(format, (W >> level).max(1));
            if level >= poison_from {
                vec![0xEE; length]
            } else {
                pattern(level, length)
            }
        })
        .collect();
    TextureImage {
        descriptor: wgpu::TextureDescriptor {
            label: Some("shared-textures-ranged"),
            size: wgpu::Extent3d {
                width: W >> first,
                height: W >> first,
                depth_or_array_layers: 1,
            },
            mip_level_count: LEVELS - first,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
            texture_binding_view_dimension: None,
        },
        texels: Arc::new(Chain(levels)),
        native_bytes: 100_000,
        published: None,
    }
}

fn ranged_request(asset: &str, revision: u64, first_level: u32) -> TextureRequest {
    TextureRequest {
        asset: AssetId::of("shared-textures-ranged", asset),
        variant: 0,
        revision,
        first_level,
        total_levels: LEVELS,
    }
}

/// Requests levels `first..`; the owner's levels from `poison_from` are garbage.
fn ask(
    scene: &GpuMirrorHandle,
    format: wgpu::TextureFormat,
    wanted: TextureRequest,
    upload: TextureUpload,
    poison_from: u32,
    made: &AtomicUsize,
) -> u32 {
    shared_textures::acquire(scene, wanted, upload, |_| {
        made.fetch_add(1, Ordering::Relaxed);
        Ok(ranged_image(format, wanted.first_level, poison_from))
    })
    .expect("the request is served")
}

/// Level `level` of `texture` as tightly packed rows of blocks.
fn read_level(ctx: &EngineGpuContext, texture: &wgpu::Texture, level: u32) -> Vec<u8> {
    let format = texture.format();
    let (block_width, block_height) = format.block_dimensions();
    let block_size = format.block_copy_size(None).unwrap();
    let logical = wgpu::Extent3d {
        width: (texture.width() >> level).max(1),
        height: (texture.height() >> level).max(1),
        depth_or_array_layers: 1,
    };
    let physical = logical.physical_size(format);
    let rows = physical.height / block_height;
    let unpadded = (physical.width / block_width) * block_size;
    let padded = unpadded.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)
        * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let staging = ctx.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("shared-textures-readback"),
        size: u64::from(padded * rows),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = ctx.device().create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture,
            mip_level: level,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded),
                rows_per_image: Some(rows),
            },
        },
        physical,
    );
    ctx.queue().submit([encoder.finish()]);
    staging
        .slice(..)
        .map_async(wgpu::MapMode::Read, |result| result.expect("map"));
    ctx.device()
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll");
    let mapped = staging
        .slice(..)
        .get_mapped_range()
        .expect("mapped range")
        .to_vec();
    let mut packed = Vec::with_capacity((unpadded * rows) as usize);
    for row in 0..rows {
        let start = (row * padded) as usize;
        packed.extend_from_slice(&mapped[start..start + unpadded as usize]);
    }
    packed
}

/// Every level of `texture`, which starts at level `first` of the image, reads
/// back as the owner's pattern for that level.
fn assert_content(ctx: &EngineGpuContext, texture: &wgpu::Texture, first: u32, what: &str) {
    assert_eq!(texture.mip_level_count(), LEVELS - first, "{what}: levels");
    assert_eq!(texture.width(), W >> first, "{what}: width");
    for level in 0..texture.mip_level_count() {
        let absolute = first + level;
        let expected = pattern(absolute, level_len(texture.format(), (W >> absolute).max(1)));
        assert!(
            read_level(ctx, texture, level) == expected,
            "{what}: level {absolute} (texture level {level}) holds other texels"
        );
    }
}

/// Shrinks and grows a texture in its slot and checks levels, bytes and
/// content, for `format` and an upload mode.
fn range_roundtrip(gpu: &Gpu, format: wgpu::TextureFormat, upload: TextureUpload, tag: &str) {
    let ctx = &gpu.ctx;
    let scene = scene(ctx, 4);
    let made = AtomicUsize::new(0);
    let wanted = ranged_request(tag, 1, 2);

    // Resident from level 2: 5 levels.
    let slot = ask(&scene, format, wanted, upload, LEVELS, &made);
    finish_uploads(&scene);
    let texture = slot_texture(&scene, slot).expect("resident");
    assert_content(ctx, &texture, 2, "levels 2..");
    let residency = shared_textures::residency(&scene, wanted.asset, 0).unwrap();
    assert_eq!(residency.slot, slot);
    assert_eq!(residency.first_level, Some(2));
    assert_eq!(residency.resident_bytes, TextureStore::bytes_of(&texture));
    let small = residency.resident_bytes;
    drop(texture);

    // Grow to the full chain: the resident levels (2..) are garbage in the
    // owner's texels, so they can only be right if copied on the GPU.
    let grown = ranged_request(tag, 1, 0);
    assert_eq!(ask(&scene, format, grown, upload, 2, &made), slot, "grow: slot");
    finish_uploads(&scene);
    assert_eq!(made.load(Ordering::Relaxed), 2);
    let texture = slot_texture(&scene, slot).expect("grown");
    assert_content(ctx, &texture, 0, "grown to level 0");
    let residency = shared_textures::residency(&scene, wanted.asset, 0).unwrap();
    assert_eq!(residency.slot, slot, "grow: slot id");
    assert_eq!(residency.first_level, Some(0));
    assert_eq!(residency.pending_first_level, None);
    assert!(residency.resident_bytes > small);
    let full: usize = (0..LEVELS).map(|l| level_len(format, (W >> l).max(1))).sum();
    assert_eq!(residency.resident_bytes, full as u64, "the whole chain");
    drop(texture);

    // Trim to level 3: a smaller texture in the same slot, made on the GPU.
    let outcome = shared_textures::trim(&scene, wanted.asset, 0, 3).unwrap();
    assert!(matches!(outcome, TrimOutcome::Trimmed { first_level: 3, freed_bytes } if freed_bytes > 0));
    let texture = slot_texture(&scene, slot).expect("trimmed");
    assert_content(ctx, &texture, 3, "trimmed to level 3");
    let residency = shared_textures::residency(&scene, wanted.asset, 0).unwrap();
    assert_eq!((residency.slot, residency.first_level), (slot, Some(3)));
    assert_eq!(residency.resident_bytes, TextureStore::bytes_of(&texture));
    assert_eq!(
        shared_textures::trim(&scene, wanted.asset, 0, 3).unwrap(),
        TrimOutcome::Unchanged
    );
    drop(texture);

    // A request coarser than what is resident is a hit.
    assert_eq!(
        ask(&scene, format, ranged_request(tag, 1, 5), upload, LEVELS, &made),
        slot
    );
    assert_eq!(made.load(Ordering::Relaxed), 2, "a coarser request is a hit");

    // Grow again from the trimmed texture, to level 1.
    let again = ranged_request(tag, 1, 1);
    assert_eq!(ask(&scene, format, again, upload, 3, &made), slot);
    finish_uploads(&scene);
    let texture = slot_texture(&scene, slot).expect("grown again");
    assert_content(ctx, &texture, 1, "grown again to level 1");
}

#[test]
fn a_range_shrinks_and_grows_in_the_same_slot_whole() {
    let Some(gpu) = gpu("a_range_shrinks_and_grows_in_the_same_slot_whole") else {
        return;
    };
    range_roundtrip(
        &gpu,
        wgpu::TextureFormat::Rgba8Unorm,
        TextureUpload::Whole,
        "rgba-whole",
    );
}

#[test]
fn a_range_shrinks_and_grows_in_the_same_slot_staged() {
    let Some(gpu) = gpu("a_range_shrinks_and_grows_in_the_same_slot_staged") else {
        return;
    };
    range_roundtrip(
        &gpu,
        wgpu::TextureFormat::Rgba8Unorm,
        TextureUpload::Staged,
        "rgba-staged",
    );
}

#[test]
fn a_block_compressed_range_grows_and_trims_by_copying_blocks() {
    let Some(gpu) = gpu("a_block_compressed_range_grows_and_trims") else {
        return;
    };
    if !gpu.bc {
        eprintln!("[gpu-test] block compressed: SKIPPED (adapter has no BC)");
        return;
    }
    range_roundtrip(
        &gpu,
        wgpu::TextureFormat::Bc7RgbaUnorm,
        TextureUpload::Staged,
        "bc7-staged",
    );
    range_roundtrip(
        &gpu,
        wgpu::TextureFormat::Bc7RgbaUnorm,
        TextureUpload::Whole,
        "bc7-whole",
    );
}

#[test]
fn the_slot_stays_valid_and_the_old_texture_bound_until_the_new_one_is_whole() {
    let Some(gpu) = gpu("the_slot_stays_valid_and_the_old_texture_bound") else {
        return;
    };
    let ctx = &gpu.ctx;
    let scene = scene(ctx, 4);
    let made = AtomicUsize::new(0);
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let coarse = ranged_request("swap", 1, 3);
    let slot = ask(&scene, format, coarse, TextureUpload::Staged, LEVELS, &made);
    finish_uploads(&scene);
    let before = slot_texture(&scene, slot).unwrap();

    let fine = ranged_request("swap", 1, 0);
    assert_eq!(ask(&scene, format, fine, TextureUpload::Staged, 3, &made), slot);
    let store = scene.texture_store().unwrap();
    // Write a little: the upload is under way, the slot still shows the old texture.
    shared_textures::advance(
        &scene,
        UploadBudget {
            bytes: 1,
            time: None,
        },
        None,
    );
    assert!(store.read().unwrap().has_staged_uploads());
    assert_eq!(
        slot_texture(&scene, slot).as_ref(),
        Some(&before),
        "the old texture stays bound during the swap"
    );
    let residency = shared_textures::residency(&scene, fine.asset, 0).unwrap();
    assert_eq!(residency.slot, slot);
    assert_eq!(residency.first_level, Some(3), "still showing level 3");
    assert_eq!(residency.pending_first_level, Some(0));

    finish_uploads(&scene);
    let after = slot_texture(&scene, slot).unwrap();
    assert_ne!(after, before);
    assert_eq!(after.width(), W);
    assert_eq!(
        shared_textures::residency(&scene, fine.asset, 0).unwrap().slot,
        slot
    );
}

#[test]
fn a_swap_counts_the_old_and_the_new_texture_until_it_completes() {
    let Some(gpu) = gpu("a_swap_counts_the_old_and_the_new_texture") else {
        return;
    };
    let scene = scene(&gpu.ctx, 4);
    let made = AtomicUsize::new(0);
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let reported: Arc<Mutex<Vec<(u64, u64)>>> = Arc::new(Mutex::new(Vec::new()));
    let produce = |first: u32, poison: u32| {
        let reported = Arc::clone(&reported);
        let made = &made;
        move |_: &wgpu::Device| {
            made.fetch_add(1, Ordering::Relaxed);
            let mut image = ranged_image(format, first, poison);
            image.native_bytes = 1 << 20;
            image.published = Some(Box::new(move |native, resident| {
                reported.lock().unwrap().push((native, resident));
            }));
            Ok::<_, String>(image)
        }
    };

    let coarse = ranged_request("count", 1, 3);
    shared_textures::acquire(&scene, coarse, TextureUpload::Staged, produce(3, LEVELS)).unwrap();
    finish_uploads(&scene);
    let resident_coarse = shared_textures::residency(&scene, coarse.asset, 0)
        .unwrap()
        .resident_bytes;
    let baseline = shared_textures::totals();
    {
        let reported = reported.lock().unwrap();
        let (native, resident) = *reported.last().expect("published");
        assert!(native >= 1 << 20, "native bytes are reported: {native}");
        assert!(resident >= resident_coarse, "resident bytes are reported");
    }

    // Staged and not yet written: old and new are both resident.
    let fine = ranged_request("count", 1, 0);
    shared_textures::acquire(&scene, fine, TextureUpload::Staged, produce(0, 3)).unwrap();
    let full: u64 = (0..LEVELS)
        .map(|l| level_len(format, (W >> l).max(1)) as u64)
        .sum();
    let during = shared_textures::totals();
    assert_eq!(
        during.resident_bytes,
        baseline.resident_bytes + full,
        "old plus new during the swap"
    );
    assert_eq!(during.native_bytes, baseline.native_bytes, "native does not move");

    finish_uploads(&scene);
    let after = shared_textures::totals();
    assert_eq!(
        after.resident_bytes,
        baseline.resident_bytes - resident_coarse + full,
        "only the new one once it is whole"
    );
    let reported = reported.lock().unwrap();
    assert_eq!(reported.last().unwrap().1, after.resident_bytes);
}

#[test]
fn vacate_keeps_the_slot_and_the_texture_comes_back_into_it() {
    let Some(gpu) = gpu("vacate_keeps_the_slot") else {
        return;
    };
    let (device, queue) = (gpu.ctx.device(), gpu.ctx.queue());
    let mut store = TextureStore::new(4);
    let desc = ranged_image(wgpu::TextureFormat::Rgba8Unorm, 4, LEVELS).descriptor;
    let mips = ranged_image(wgpu::TextureFormat::Rgba8Unorm, 4, LEVELS).texels;
    let levels: Vec<&[u8]> = (0..mips.level_count()).map(|l| mips.level(l)).collect();
    let slot = store.register_mips(device, queue, &desc, &levels).unwrap();
    assert!(store.texture(slot).is_some());

    store.vacate(slot).unwrap();
    assert!(store.texture(slot).is_none(), "rows read the fallback");
    store.vacate(slot).expect("vacating a vacant slot is fine");
    // The id is still taken: nothing else is given it.
    let other = store.register_mips(device, queue, &desc, &levels).unwrap();
    assert_ne!(other, slot);
    assert!(store.texture(slot).is_none());
    // And the slot takes a texture again, staying the same slot.
    let texture = store.texture(other).unwrap().clone();
    store.replace(slot, texture.clone(), 0).unwrap();
    assert_eq!(store.texture(slot), Some(&texture));
    assert_eq!(store.id_count(), 3, "the fallback and two textures");
    assert_eq!(store.vacate(9), Err(TextureError::SlotOutOfRange));
}

#[test]
fn evict_drops_the_texture_and_keeps_the_slot() {
    let Some(gpu) = gpu("evict_drops_the_texture_and_keeps_the_slot") else {
        return;
    };
    let ctx = &gpu.ctx;
    let (a, b) = (scene(ctx, 4), scene(ctx, 4));
    let made = AtomicUsize::new(0);
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let wanted = ranged_request("evict", 1, 1);
    let slot = ask(&a, format, wanted, TextureUpload::Whole, LEVELS, &made);
    let slot_b = ask(&b, format, wanted, TextureUpload::Whole, LEVELS, &made);
    assert_eq!(made.load(Ordering::Relaxed), 1, "one device texture");

    assert_eq!(shared_textures::evict(&a, wanted.asset), 1);
    assert!(slot_texture(&a, slot).is_none(), "rows read the fallback");
    let residency = shared_textures::residency(&a, wanted.asset, 0).unwrap();
    assert_eq!(
        (residency.slot, residency.first_level, residency.resident_bytes),
        (slot, None, 0)
    );
    assert!(shared_textures::holds_asset(&a, wanted.asset), "the slot is kept");
    // The other scene still shows it, so the device still has it.
    assert!(slot_texture(&b, slot_b).is_some());
    assert!(shared_textures::holds(&b, wanted));
    // An evicted slot is not a hit for its own store, but the device's texture
    // is shared into the same slot again without asking the owner.
    assert!(shared_textures::holds(&a, wanted));
    assert_eq!(ask(&a, format, wanted, TextureUpload::Whole, LEVELS, &made), slot);
    assert_eq!(made.load(Ordering::Relaxed), 1);
    assert!(slot_texture(&a, slot).is_some());

    // Evicted by every scene showing it: nothing is left on the device, and
    // the next request makes the texels again, into the same slots.
    assert_eq!(shared_textures::evict(&a, wanted.asset), 1);
    assert_eq!(shared_textures::evict(&b, wanted.asset), 1);
    assert!(!shared_textures::holds(&a, wanted));
    assert_eq!(ask(&a, format, wanted, TextureUpload::Staged, LEVELS, &made), slot);
    finish_uploads(&a);
    assert_eq!(made.load(Ordering::Relaxed), 2);
    assert!(slot_texture(&a, slot).is_some());
    // Release gives the id back, which evict never does.
    assert_eq!(shared_textures::release(&a, wanted.asset), 1);
    assert!(!shared_textures::holds_asset(&a, wanted.asset));
}

#[test]
fn an_upload_in_flight_is_not_cancelled_by_a_one_level_change() {
    let Some(gpu) = gpu("an_upload_in_flight_is_not_cancelled") else {
        return;
    };
    let scene = scene(&gpu.ctx, 4);
    let made = AtomicUsize::new(0);
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let store = scene.texture_store().unwrap();
    let asset = ranged_request("flight", 1, 0).asset;
    let write_one_band = || {
        shared_textures::advance(
            &scene,
            UploadBudget {
                bytes: 1,
                time: None,
            },
            None,
        )
    };

    // Level 3 is staged and a band of it is written.
    let slot = ask(&scene, format, ranged_request("flight", 1, 3), TextureUpload::Staged, LEVELS, &made);
    assert!(write_one_band().bytes > 0);
    let written = store.read().unwrap().staged_written(slot).unwrap();
    assert!(written > 0);
    assert_eq!(made.load(Ordering::Relaxed), 1);

    // One level finer: the work done is kept.
    assert_eq!(
        ask(&scene, format, ranged_request("flight", 1, 2), TextureUpload::Staged, LEVELS, &made),
        slot
    );
    assert_eq!(made.load(Ordering::Relaxed), 1, "the owner was not asked again");
    assert_eq!(store.read().unwrap().staged_written(slot), Some(written));
    assert_eq!(
        shared_textures::residency(&scene, asset, 0).unwrap().pending_first_level,
        Some(3)
    );

    // Two levels finer than the target: it is restaged, from scratch.
    assert_eq!(
        ask(&scene, format, ranged_request("flight", 1, 1), TextureUpload::Staged, LEVELS, &made),
        slot
    );
    assert_eq!(made.load(Ordering::Relaxed), 2);
    assert_eq!(store.read().unwrap().staged_written(slot), Some(0));
    assert_eq!(
        shared_textures::residency(&scene, asset, 0).unwrap().pending_first_level,
        Some(1)
    );
    // A coarser request does not touch it either.
    ask(&scene, format, ranged_request("flight", 1, 4), TextureUpload::Staged, LEVELS, &made);
    assert_eq!(made.load(Ordering::Relaxed), 2);

    // Nothing written yet: even a one-level change restages.
    ask(&scene, format, ranged_request("flight", 1, 0), TextureUpload::Staged, LEVELS, &made);
    assert_eq!(made.load(Ordering::Relaxed), 3, "no band written, so restaged");
    finish_uploads(&scene);
    let texture = slot_texture(&scene, slot).unwrap();
    assert_content(&gpu.ctx, &texture, 0, "after restaging");
}

#[test]
fn two_stores_on_one_device_see_one_device_texture() {
    let Some(gpu) = gpu("two_stores_on_one_device_see_one_device_texture") else {
        return;
    };
    let ctx = &gpu.ctx;
    let (a, b) = (scene(ctx, 4), scene(ctx, 4));
    let made = AtomicUsize::new(0);
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let wanted = ranged_request("pair", 1, 2);

    let slot_a = ask(&a, format, wanted, TextureUpload::Whole, LEVELS, &made);
    // The other store wants less: it shows the device's texture.
    let slot_b = ask(&b, format, ranged_request("pair", 1, 3), TextureUpload::Whole, LEVELS, &made);
    assert_eq!(made.load(Ordering::Relaxed), 1);
    let (ta, tb) = (slot_texture(&a, slot_a).unwrap(), slot_texture(&b, slot_b).unwrap());
    assert_eq!(ta, tb, "one device texture");
    assert_eq!(ta.mip_level_count(), LEVELS - 2);

    // One store grows it; the other follows to the same new texture.
    ask(&a, format, ranged_request("pair", 1, 0), TextureUpload::Staged, 2, &made);
    finish_uploads(&a);
    let (ta, tb) = (slot_texture(&a, slot_a).unwrap(), slot_texture(&b, slot_b).unwrap());
    assert_eq!(ta, tb, "both show the grown texture");
    assert_eq!(ta.width(), W);
    assert_content(ctx, &tb, 0, "grown, seen by the other store");
    assert_eq!(
        shared_textures::residency(&b, wanted.asset, 0).unwrap().first_level,
        Some(0)
    );

    // The owner trims it: every store shows the smaller texture, same slots.
    assert!(matches!(
        shared_textures::trim(&b, wanted.asset, 0, 4).unwrap(),
        TrimOutcome::Trimmed { .. }
    ));
    let (ta, tb) = (slot_texture(&a, slot_a).unwrap(), slot_texture(&b, slot_b).unwrap());
    assert_eq!(ta, tb);
    assert_content(ctx, &ta, 4, "trimmed, seen by both");
    // Evicting one store leaves the other showing it.
    assert_eq!(shared_textures::evict(&a, wanted.asset), 1);
    assert!(slot_texture(&a, slot_a).is_none());
    assert!(slot_texture(&b, slot_b).is_some());
}

#[test]
fn oscillating_requests_do_not_thrash() {
    let Some(gpu) = gpu("oscillating_requests_do_not_thrash") else {
        return;
    };
    let scene = scene(&gpu.ctx, 4);
    let made = AtomicUsize::new(0);
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let near = ranged_request("oscillate", 1, 0);
    let far = ranged_request("oscillate", 1, 3);

    // Start far, then near: two makes. After that every request is a hit.
    let slot = ask(&scene, format, far, TextureUpload::Whole, LEVELS, &made);
    ask(&scene, format, near, TextureUpload::Whole, 3, &made);
    assert_eq!(made.load(Ordering::Relaxed), 2);
    let texture = slot_texture(&scene, slot).unwrap();
    let bytes = shared_textures::residency(&scene, near.asset, 0).unwrap().resident_bytes;
    for round in 0..20 {
        let wanted = if round % 2 == 0 { far } else { near };
        assert_eq!(ask(&scene, format, wanted, TextureUpload::Whole, LEVELS, &made), slot);
        assert_eq!(
            slot_texture(&scene, slot).as_ref(),
            Some(&texture),
            "round {round}: the texture did not change"
        );
    }
    assert_eq!(made.load(Ordering::Relaxed), 2, "no more texels were made");
    assert_eq!(
        shared_textures::residency(&scene, near.asset, 0).unwrap().resident_bytes,
        bytes
    );
}

#[test]
fn advancing_uploads_while_acquiring_does_not_deadlock() {
    let Some(gpu) = gpu("advancing_uploads_while_acquiring") else {
        return;
    };
    let scene = Arc::new(scene(&gpu.ctx, 64));
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let (tx, rx) = std::sync::mpsc::channel();

    let advancer = {
        let (scene, done, tx) = (Arc::clone(&scene), Arc::clone(&done), tx.clone());
        std::thread::spawn(move || {
            while !done.load(Ordering::Relaxed) {
                shared_textures::advance(
                    &scene,
                    UploadBudget {
                        bytes: 4096,
                        time: None,
                    },
                    None,
                );
            }
            tx.send("advancer").unwrap();
        })
    };
    let acquirer = {
        let (scene, done, tx) = (Arc::clone(&scene), Arc::clone(&done), tx);
        std::thread::spawn(move || {
            let made = AtomicUsize::new(0);
            for round in 0..60u64 {
                let name = format!("deadlock-{}", round % 20);
                // Newer revisions and finer ranges, staged: every acquire races
                // a completion that publishes into the table.
                let wanted = ranged_request(&name, round / 20 + 1, (round % 3) as u32);
                let _ = shared_textures::acquire(&scene, wanted, TextureUpload::Staged, |_| {
                    made.fetch_add(1, Ordering::Relaxed);
                    Ok(ranged_image(format, wanted.first_level, LEVELS))
                });
            }
            done.store(true, Ordering::Relaxed);
            tx.send("acquirer").unwrap();
        })
    };
    for _ in 0..2 {
        rx.recv_timeout(std::time::Duration::from_secs(60))
            .expect("a thread is stuck: the table and store locks deadlocked");
    }
    advancer.join().unwrap();
    acquirer.join().unwrap();
    finish_uploads(&scene);
}

// ---------------------------------------------------------------------------
// Review follow-ups: late publishes, racing releases, trim guards, invariants
// ---------------------------------------------------------------------------

fn full_bytes(format: wgpu::TextureFormat, first: u32) -> u64 {
    (first..LEVELS)
        .map(|l| level_len(format, (W >> l).max(1)) as u64)
        .sum()
}

#[test]
fn a_late_coarser_publish_does_not_replace_a_finer_record() {
    let Some(gpu) = gpu("a_late_coarser_publish_does_not_replace") else {
        return;
    };
    let ctx = &gpu.ctx;
    let (a, b) = (scene(ctx, 4), scene(ctx, 4));
    let made = AtomicUsize::new(0);
    let format = wgpu::TextureFormat::Rgba8Unorm;
    // The first request prunes what earlier tests left behind.
    ask(&b, format, ranged_request("warm", 1, 0), TextureUpload::Whole, LEVELS, &made);
    let baseline = shared_textures::totals().resident_bytes;

    // A stages level 2 and is slow; B uploads level 0 whole and publishes first.
    let slot_a = ask(&a, format, ranged_request("late", 1, 2), TextureUpload::Staged, LEVELS, &made);
    let slot_b = ask(&b, format, ranged_request("late", 1, 0), TextureUpload::Whole, LEVELS, &made);
    finish_uploads(&a);

    let (ta, tb) = (slot_texture(&a, slot_a).unwrap(), slot_texture(&b, slot_b).unwrap());
    assert_eq!(ta, tb, "A's slot shows the finer record, not its own coarser texture");
    assert_eq!(ta.width(), W);
    let residency = shared_textures::residency(&a, ranged_request("late", 1, 0).asset, 0).unwrap();
    assert_eq!((residency.first_level, residency.pending_first_level), (Some(0), None));
    assert_eq!(
        shared_textures::totals().resident_bytes,
        baseline + full_bytes(format, 0),
        "one texture counted, the finer one"
    );
    assert_content(ctx, &ta, 0, "the finer record");
}

#[test]
fn a_release_racing_a_completion_leaves_nothing_counted() {
    let Some(gpu) = gpu("a_release_racing_a_completion") else {
        return;
    };
    let a = scene(&gpu.ctx, 40);
    let made = AtomicUsize::new(0);
    let format = wgpu::TextureFormat::Rgba8Unorm;
    ask(&a, format, ranged_request("race-warm", 1, 0), TextureUpload::Whole, LEVELS, &made);
    let baseline = shared_textures::totals().resident_bytes;
    let after_warm = baseline;
    for round in 0..30 {
        let wanted = ranged_request(&format!("race-{round}"), 1, 1);
        ask(&a, format, wanted, TextureUpload::Staged, LEVELS, &made);
        // The upload is finished and its completion taken, as the frame does.
        let done = {
            let store = a.texture_store().unwrap();
            let mut store = store.write().unwrap();
            store.advance_uploads(
                a.queue(),
                UploadBudget {
                    bytes: usize::MAX,
                    time: None,
                },
                None,
            );
            store.take_completed()
        };
        assert_eq!(done.len(), 1);
        let barrier = std::sync::Barrier::new(2);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                barrier.wait();
                shared_textures::release(&a, wanted.asset);
            });
            scope.spawn(|| {
                barrier.wait();
                for done in done {
                    done.run();
                }
            });
        });
        assert!(!shared_textures::holds_asset(&a, wanted.asset), "round {round}");
        assert_eq!(
            shared_textures::totals().resident_bytes,
            after_warm,
            "round {round}: a record no slot shows is counted"
        );
    }
}

#[test]
fn trim_is_busy_while_any_store_grows_and_a_trim_then_a_grow_agree() {
    let Some(gpu) = gpu("trim_is_busy_while_any_store_grows") else {
        return;
    };
    let ctx = &gpu.ctx;
    let (a, b) = (scene(ctx, 4), scene(ctx, 4));
    let made = AtomicUsize::new(0);
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let asset = ranged_request("busy", 1, 0).asset;

    // A first request in flight: nothing is on the device yet, but it is busy.
    let slot_a = ask(&a, format, ranged_request("busy", 1, 3), TextureUpload::Staged, LEVELS, &made);
    assert_eq!(shared_textures::trim(&a, asset, 0, 5).unwrap(), TrimOutcome::Busy);
    finish_uploads(&a);

    // B shows the same texture, then grows it; A cannot trim meanwhile.
    let slot_b = ask(&b, format, ranged_request("busy", 1, 3), TextureUpload::Whole, LEVELS, &made);
    ask(&b, format, ranged_request("busy", 1, 0), TextureUpload::Staged, 3, &made);
    assert_eq!(shared_textures::trim(&a, asset, 0, 5).unwrap(), TrimOutcome::Busy);
    assert_eq!(
        shared_textures::trim(&a, asset, 0, 2).unwrap(),
        TrimOutcome::Busy,
        "busy, not unchanged, while a grow is in flight"
    );
    finish_uploads(&b);
    let (ta, tb) = (slot_texture(&a, slot_a).unwrap(), slot_texture(&b, slot_b).unwrap());
    assert_eq!((ta.width(), ta == tb), (W, true), "A follows B's grow");

    // Now A trims, and B sees the trimmed texture in its slot.
    assert_eq!(
        shared_textures::trim(&a, asset, 0, 5).unwrap(),
        TrimOutcome::Trimmed {
            first_level: 5,
            freed_bytes: full_bytes(format, 0) - full_bytes(format, 5)
        }
    );
    let (ta, tb) = (slot_texture(&a, slot_a).unwrap(), slot_texture(&b, slot_b).unwrap());
    assert_eq!(ta, tb);
    assert_content(ctx, &ta, 5, "trimmed to 5");
    // And B grows it again; A follows.
    ask(&b, format, ranged_request("busy", 1, 1), TextureUpload::Staged, 5, &made);
    finish_uploads(&b);
    let (ta, tb) = (slot_texture(&a, slot_a).unwrap(), slot_texture(&b, slot_b).unwrap());
    assert_eq!(ta, tb);
    assert_content(ctx, &ta, 1, "grown to 1 after the trim");
}

#[test]
fn a_block_compressed_trim_stops_at_the_last_whole_block_level() {
    let Some(gpu) = gpu("a_block_compressed_trim_stops") else {
        return;
    };
    if !gpu.bc {
        eprintln!("[gpu-test] block compressed trim: SKIPPED (adapter has no BC)");
        return;
    }
    let ctx = &gpu.ctx;
    let scene = scene(ctx, 4);
    let made = AtomicUsize::new(0);
    let format = wgpu::TextureFormat::Bc7RgbaUnorm;
    let wanted = ranged_request("bc-trim", 1, 0);
    let slot = ask(&scene, format, wanted, TextureUpload::Whole, LEVELS, &made);

    // Level 6 is 1x1: the nearest level of whole blocks is 4 (4x4).
    let outcome = shared_textures::trim(&scene, wanted.asset, 0, 6).unwrap();
    assert!(
        matches!(outcome, TrimOutcome::Trimmed { first_level: 4, .. }),
        "{outcome:?}"
    );
    assert_content(ctx, &slot_texture(&scene, slot).unwrap(), 4, "clamped to level 4");
    // No block-valid level is left below it.
    assert_eq!(
        shared_textures::trim(&scene, wanted.asset, 0, 6).unwrap(),
        TrimOutcome::NotBlockAligned
    );
    assert_eq!(
        shared_textures::trim(&scene, wanted.asset, 0, 3).unwrap(),
        TrimOutcome::Unchanged
    );
}

#[test]
fn releases_in_the_middle_of_a_swap_leave_the_other_store_and_the_totals_right() {
    let Some(gpu) = gpu("releases_in_the_middle_of_a_swap") else {
        return;
    };
    let ctx = &gpu.ctx;
    let (a, b) = (scene(ctx, 4), scene(ctx, 4));
    a.texture_store().unwrap().write().unwrap().set_id_quarantine(0);
    let made = AtomicUsize::new(0);
    let format = wgpu::TextureFormat::Rgba8Unorm;
    ask(&b, format, ranged_request("mid-warm", 1, 0), TextureUpload::Whole, LEVELS, &made);
    let baseline = shared_textures::totals().resident_bytes;
    let wanted = ranged_request("mid", 1, 3);
    let asset = wanted.asset;

    let slot_a = ask(&a, format, wanted, TextureUpload::Whole, LEVELS, &made);
    let slot_b = ask(&b, format, wanted, TextureUpload::Whole, LEVELS, &made);
    let coarse = full_bytes(format, 3);
    assert_eq!(shared_textures::totals().resident_bytes, baseline + coarse);

    // A grows; mid-swap, A lets go of the asset.
    ask(&a, format, ranged_request("mid", 1, 0), TextureUpload::Staged, 3, &made);
    shared_textures::advance(&a, UploadBudget { bytes: 1, time: None }, None);
    assert_eq!(shared_textures::release(&a, asset), 1);
    assert_eq!(shared_textures::release(&a, asset), 0, "a second release finds nothing");
    finish_uploads(&a);
    assert_eq!(
        shared_textures::totals().resident_bytes,
        baseline + coarse,
        "the cancelled grow is not counted, and B's texture still is"
    );
    assert_content(ctx, &slot_texture(&b, slot_b).unwrap(), 3, "B is untouched");
    // A comes back into a slot of its own and shares B's texture.
    let again = ask(&a, format, wanted, TextureUpload::Whole, LEVELS, &made);
    use pulsar_scenedb::gpu::texture_entry::{handle_generation, handle_id};
    assert_eq!(handle_id(again), handle_id(slot_a), "the freed id is reused");
    assert_eq!(handle_generation(again), handle_generation(slot_a) + 1, "with a new generation");
    assert!(slot_texture(&a, slot_a).is_none(), "the old handle reads nothing");
    assert_eq!(slot_texture(&a, again), slot_texture(&b, slot_b));

    // B lets go mid-swap of A's second grow: A's grow still lands.
    ask(&a, format, ranged_request("mid", 1, 0), TextureUpload::Staged, 3, &made);
    assert_eq!(shared_textures::release(&b, asset), 1);
    finish_uploads(&a);
    assert_content(ctx, &slot_texture(&a, again).unwrap(), 0, "A's grow landed");
    assert_eq!(
        shared_textures::totals().resident_bytes,
        baseline + full_bytes(format, 0)
    );
    shared_textures::release(&a, asset);
    assert_eq!(shared_textures::totals().resident_bytes, baseline);
}

/// A small deterministic generator (the test needs no more).
struct Lcg(u64);

impl Lcg {
    fn next(&mut self, below: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) % below
    }
}

/// What must hold after any operation: every slot that shows a level shows a
/// texture of exactly the bytes and levels it says, a vacated slot shows
/// nothing, and every device record is shown by its users and counted once.
fn check_invariants(scenes: &[&GpuMirrorHandle], assets: &[AssetId], step: usize) {
    let total = shared_textures::totals().resident_bytes;
    let table = shared_textures::table().unwrap();
    let device = Arc::as_ptr(&scenes[0].store().device_arc()) as usize;
    let mut ours = 0u64;
    for scene in scenes {
        let store = scene.texture_store().unwrap();
        let address = Arc::as_ptr(&store) as usize;
        for asset in assets {
            let Some(held) = table.slots.get(&(address, *asset, 0)) else {
                continue;
            };
            let guard = store.read().unwrap();
            let shown = guard.texture(held.slot);
            if held.first_level == NOT_RESIDENT {
                assert!(
                    held.pending.is_some() || shown.is_none(),
                    "step {step}: a vacated slot shows a texture"
                );
                assert!(held.pending.is_some() || held.resident_bytes == 0, "step {step}");
            } else {
                let texture = shown.unwrap_or_else(|| panic!("step {step}: a resident slot is empty"));
                assert_eq!(TextureStore::bytes_of(texture), held.resident_bytes, "step {step}: bytes");
                assert_eq!(texture.mip_level_count(), LEVELS - held.first_level, "step {step}: levels");
                let record = table
                    .devices
                    .get(&(device, *asset, 0))
                    .unwrap_or_else(|| panic!("step {step}: a shown texture has no device record"));
                assert!(
                    record.users.iter().any(|user| user.as_ptr() as usize == address),
                    "step {step}: a store showing the texture is not among its users"
                );
            }
            if let Some(pending) = held.pending {
                ours += pending.bytes;
            }
        }
    }
    for asset in assets {
        if let Some(record) = table.devices.get(&(device, *asset, 0)) {
            assert!(!record.users.is_empty(), "step {step}: a record with no user");
            assert_eq!(
                record.resident_bytes,
                TextureStore::bytes_of(&record.texture),
                "step {step}: record bytes"
            );
            ours += record.resident_bytes;
        }
    }
    assert!(
        total >= ours && total < 1 << 40,
        "step {step}: totals {total} against what this test holds {ours}"
    );
}

#[test]
fn totals_and_slots_stay_consistent_over_a_random_sequence() {
    let Some(gpu) = gpu("totals_and_slots_stay_consistent") else {
        return;
    };
    let ctx = &gpu.ctx;
    let (a, b) = (scene(ctx, 16), scene(ctx, 16));
    let scenes = [&a, &b];
    let made = AtomicUsize::new(0);
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let assets: Vec<AssetId> = (0..3)
        .map(|i| ranged_request(&format!("prop-{i}"), 1, 0).asset)
        .collect();
    let mut rng = Lcg(0x5CE4_EDB0_2026_1201);
    for step in 0..400 {
        let scene = scenes[rng.next(2) as usize];
        let asset = rng.next(3) as usize;
        let name = format!("prop-{asset}");
        match rng.next(8) {
            0..=2 => {
                let upload = if rng.next(2) == 0 {
                    TextureUpload::Whole
                } else {
                    TextureUpload::Staged
                };
                ask(scene, format, ranged_request(&name, 1, rng.next(6) as u32), upload, LEVELS, &made);
            }
            3 => {
                shared_textures::advance(scene, UploadBudget { bytes: 300, time: None }, None);
            }
            4 => {
                shared_textures::advance(scene, UploadBudget { bytes: usize::MAX, time: None }, None);
            }
            5 => {
                shared_textures::trim(scene, assets[asset], 0, rng.next(7) as u32).unwrap();
            }
            6 => {
                shared_textures::evict(scene, assets[asset]);
            }
            _ => {
                shared_textures::release(scene, assets[asset]);
            }
        }
        check_invariants(&scenes, &assets, step);
    }
    for scene in scenes {
        finish_uploads(scene);
        for asset in &assets {
            shared_textures::release(scene, *asset);
        }
    }
    check_invariants(&scenes, &assets, 400);
    let table = shared_textures::table().unwrap();
    let device = Arc::as_ptr(&a.store().device_arc()) as usize;
    assert!(
        assets.iter().all(|asset| !table.devices.contains_key(&(device, *asset, 0))),
        "everything released, nothing left on the device"
    );
}

// ---------------------------------------------------------------------------
// Evicting one variant
// ---------------------------------------------------------------------------

fn variant_request(asset: &str, variant: u64, first_level: u32) -> TextureRequest {
    TextureRequest {
        variant,
        ..ranged_request(asset, 1, first_level)
    }
}

#[test]
fn evicting_one_variant_leaves_the_others_texture_and_slot() {
    let Some(gpu) = gpu("evicting_one_variant_leaves_the_others") else {
        return;
    };
    let ctx = &gpu.ctx;
    let (a, b) = (scene(ctx, 8), scene(ctx, 8));
    let made = AtomicUsize::new(0);
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let (colour, data) = (variant_request("variants", 0, 1), variant_request("variants", 1, 2));
    let slot_colour = ask(&a, format, colour, TextureUpload::Whole, LEVELS, &made);
    let slot_data = ask(&a, format, data, TextureUpload::Whole, LEVELS, &made);
    // Another scene shows the data variant too.
    ask(&b, format, data, TextureUpload::Whole, LEVELS, &made);
    let colour_texture = slot_texture(&a, slot_colour).unwrap();

    assert_eq!(shared_textures::evict_variant(&a, colour.asset, 1), 1);
    assert!(slot_texture(&a, slot_data).is_none(), "the data variant is vacated");
    assert_eq!(
        shared_textures::residency(&a, colour.asset, 1).map(|r| (r.slot, r.first_level, r.resident_bytes)),
        Some((slot_data, None, 0))
    );
    assert_eq!(slot_texture(&a, slot_colour).as_ref(), Some(&colour_texture), "colour untouched");
    let residency = shared_textures::residency(&a, colour.asset, 0).unwrap();
    assert_eq!((residency.slot, residency.first_level), (slot_colour, Some(1)));
    assert!(shared_textures::holds(&a, colour));
    assert!(shared_textures::holds(&b, data), "the other scene still shows data");
    // Nothing to evict: an unknown variant, an evicted one, an unknown asset.
    assert_eq!(shared_textures::evict_variant(&a, colour.asset, 7), 0);
    assert_eq!(shared_textures::evict_variant(&a, colour.asset, 1), 1, "already vacant: still its slot");
    assert_eq!(
        shared_textures::evict_variant(&a, variant_request("nothing", 0, 0).asset, 0),
        0
    );
    // The whole-asset evict still takes what is left.
    assert_eq!(shared_textures::evict(&a, colour.asset), 2);
    assert!(slot_texture(&a, slot_colour).is_none());
}

#[test]
fn evict_variant_cancels_the_upload_in_flight_and_only_that_one() {
    let Some(gpu) = gpu("evict_variant_cancels_the_upload_in_flight") else {
        return;
    };
    let scene = scene(&gpu.ctx, 8);
    let made = AtomicUsize::new(0);
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let colour = variant_request("flight-variants", 0, 2);
    let data = variant_request("flight-variants", 1, 0);
    ask(&scene, format, ranged_request("warm-variants", 1, 0), TextureUpload::Whole, LEVELS, &made);
    let slot_colour = ask(&scene, format, colour, TextureUpload::Whole, LEVELS, &made);
    let baseline = shared_textures::totals().resident_bytes;

    let slot_data = ask(&scene, format, data, TextureUpload::Staged, LEVELS, &made);
    shared_textures::advance(&scene, UploadBudget { bytes: 1, time: None }, None);
    let store = scene.texture_store().unwrap();
    assert!(store.read().unwrap().staged_written(slot_data).unwrap() > 0);
    // The colour variant grows too, and must survive the other's eviction.
    ask(&scene, format, variant_request("flight-variants", 0, 0), TextureUpload::Staged, 2, &made);

    assert_eq!(shared_textures::evict_variant(&scene, data.asset, 1), 1);
    assert_eq!(store.read().unwrap().staged_written(slot_data), None, "its upload is cancelled");
    let residency = shared_textures::residency(&scene, data.asset, 1).unwrap();
    assert_eq!((residency.first_level, residency.pending_first_level), (None, None));
    assert!(store.read().unwrap().staged_written(slot_colour).is_some(), "colour's grow goes on");
    finish_uploads(&scene);
    assert!(slot_texture(&scene, slot_data).is_none(), "nothing arrived for the evicted variant");
    assert_content(&gpu.ctx, &slot_texture(&scene, slot_colour).unwrap(), 0, "colour grew");
    let full = full_bytes(format, 0);
    assert_eq!(shared_textures::totals().resident_bytes, baseline - full_bytes(format, 2) + full);
}

#[test]
fn a_variant_revives_into_the_same_slot_after_evict_variant() {
    let Some(gpu) = gpu("a_variant_revives_into_the_same_slot") else {
        return;
    };
    let ctx = &gpu.ctx;
    let scene = scene(ctx, 8);
    let made = AtomicUsize::new(0);
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let data = variant_request("revive", 1, 1);
    let other = variant_request("revive", 0, 1);
    let slot = ask(&scene, format, data, TextureUpload::Whole, LEVELS, &made);
    let slot_other = ask(&scene, format, other, TextureUpload::Whole, LEVELS, &made);
    assert_eq!(shared_textures::evict_variant(&scene, data.asset, 1), 1);
    assert!(!shared_textures::holds(&scene, data), "nothing on the device for it any more");
    assert!(shared_textures::holds(&scene, other));

    assert_eq!(ask(&scene, format, data, TextureUpload::Staged, LEVELS, &made), slot, "same slot");
    finish_uploads(&scene);
    assert_content(ctx, &slot_texture(&scene, slot).unwrap(), 1, "revived");
    assert_eq!(made.load(Ordering::Relaxed), 3, "its texels were made again");
    assert_eq!(
        shared_textures::residency(&scene, data.asset, 0).unwrap().slot,
        slot_other,
        "the other variant kept its slot"
    );
}

// ---------------------------------------------------------------------------
// Virtual ids: handles, the physical table, evict and revive
// ---------------------------------------------------------------------------

fn entry_of(scene: &GpuMirrorHandle, handle: u32) -> pulsar_scenedb::gpu::texture_entry::TextureEntry {
    scene
        .texture_store()
        .unwrap()
        .read()
        .unwrap()
        .entry(pulsar_scenedb::gpu::texture_entry::handle_id(handle))
        .unwrap()
}

#[test]
fn a_request_that_needs_a_physical_slot_is_refused_before_the_owner_makes_texels() {
    let Some(gpu) = gpu("a_request_that_needs_a_physical_slot") else {
        return;
    };
    // Three physical slots, one reserved: two textures can be bound.
    let scene = scene(&gpu.ctx, 3);
    let made = AtomicUsize::new(0);
    take(&scene, request("full-a", 0, 1), TextureUpload::Whole, &made).unwrap();
    take(&scene, request("full-b", 0, 1), TextureUpload::Whole, &made).unwrap();
    assert_eq!(made.load(Ordering::Relaxed), 2);
    for upload in [TextureUpload::Whole, TextureUpload::Staged] {
        let refused = take(&scene, request("full-c", 0, 1), upload, &made);
        assert!(
            matches!(
                refused,
                Err(SharedTextureError::Store { error: TextureError::PhysicalSlotsExhausted, slots: 2 })
            ),
            "{refused:?}"
        );
    }
    assert_eq!(made.load(Ordering::Relaxed), 2, "the owner was not asked to make texels it could not place");
    assert!(!shared_textures::holds_asset(&scene, request("full-c", 0, 1).asset), "nothing was taken");
    let ids = scene.texture_store().unwrap().read().unwrap().id_count();
    assert_eq!(ids, 3, "no id was allocated for the refused request");
}

#[test]
fn an_evicted_variant_revives_with_the_same_handle_in_another_physical_slot() {
    let Some(gpu) = gpu("an_evicted_variant_revives") else {
        return;
    };
    let scene = scene(&gpu.ctx, 3);
    let made = AtomicUsize::new(0);
    let (ra, rb, rc) = (request("revive-a", 0, 1), request("revive-b", 0, 1), request("revive-c", 0, 1));
    let a = take(&scene, ra, TextureUpload::Whole, &made).unwrap();
    let b = take(&scene, rb, TextureUpload::Whole, &made).unwrap();
    let slot_a = entry_of(&scene, a).physical;
    assert_ne!(slot_a, 0);

    // Evict a: its slot is free at once and another texture takes it. a's handle is
    // untouched, so is every row that holds it.
    assert_eq!(shared_textures::evict_variant(&scene, ra.asset, 0), 1);
    assert_eq!(entry_of(&scene, a).physical, 0);
    assert!(slot_texture(&scene, a).is_none(), "rows read the fallback");
    let c = take(&scene, rc, TextureUpload::Whole, &made).unwrap();
    assert_eq!(entry_of(&scene, c).physical, slot_a, "the freed slot is given to the next texture");

    // a cannot come back while the table is full, and the owner is not asked.
    let before = made.load(Ordering::Relaxed);
    let full = take(&scene, ra, TextureUpload::Whole, &made);
    assert!(matches!(full, Err(SharedTextureError::Store { error: TextureError::PhysicalSlotsExhausted, .. })), "{full:?}");
    assert_eq!(made.load(Ordering::Relaxed), before);

    // Evict b: a revives, with its own handle, in b's old slot.
    let slot_b = entry_of(&scene, b).physical;
    assert_eq!(shared_textures::evict_variant(&scene, rb.asset, 0), 1);
    let revived = take(&scene, ra, TextureUpload::Whole, &made).unwrap();
    assert_eq!(revived, a, "evict then revive keeps the handle: no row is touched");
    assert_eq!(entry_of(&scene, a).physical, slot_b, "a is in another physical slot than before");
    assert_ne!(slot_b, slot_a);
    assert!(slot_texture(&scene, a).is_some());
    let residency = shared_textures::residency(&scene, ra.asset, 0).unwrap();
    assert_eq!(residency.slot, a);
}

#[test]
fn a_staged_revive_shows_no_texture_until_whole_and_keeps_the_handle() {
    let Some(gpu) = gpu("a_staged_revive_shows_no_texture") else {
        return;
    };
    let scene = scene(&gpu.ctx, 4);
    let made = AtomicUsize::new(0);
    let wanted = request("staged-revive", 0, 1);
    let a = take(&scene, wanted, TextureUpload::Staged, &made).unwrap();
    finish_uploads(&scene);
    assert_ne!(entry_of(&scene, a).physical, 0);

    assert_eq!(shared_textures::evict_variant(&scene, wanted.asset, 0), 1);
    // The device record went with the last store showing it: the owner makes texels again.
    let again = take(&scene, wanted, TextureUpload::Staged, &made).unwrap();
    assert_eq!(again, a);
    assert_eq!(made.load(Ordering::Relaxed), 2);
    assert_eq!(entry_of(&scene, a).physical, 0, "the entry shows nothing until the texture is whole");
    assert!(slot_texture(&scene, a).is_none());
    finish_uploads(&scene);
    assert_ne!(entry_of(&scene, a).physical, 0);
    assert!(slot_texture(&scene, a).is_some());
}

#[test]
fn a_released_asset_leaves_a_stale_handle_and_its_id_returns_with_a_new_generation() {
    let Some(gpu) = gpu("a_released_asset_leaves_a_stale_handle") else {
        return;
    };
    use pulsar_scenedb::gpu::texture_entry::{handle_generation, handle_id};
    let scene = scene(&gpu.ctx, 4);
    scene.texture_store().unwrap().write().unwrap().set_id_quarantine(0);
    let made = AtomicUsize::new(0);
    let old_request = request("released", 0, 1);
    let old = take(&scene, old_request, TextureUpload::Whole, &made).unwrap();
    assert_eq!(shared_textures::release(&scene, old_request.asset), 1);
    assert!(slot_texture(&scene, old).is_none());
    assert!(!scene.texture_store().unwrap().read().unwrap().is_live(old));

    let new = take(&scene, request("reused", 0, 1), TextureUpload::Whole, &made).unwrap();
    assert_eq!(handle_id(new), handle_id(old), "the id came back");
    assert_eq!(handle_generation(new), handle_generation(old) + 1);
    assert!(slot_texture(&scene, old).is_none(), "a row that still holds the old handle reads the fallback");
    assert!(slot_texture(&scene, new).is_some());
}

#[test]
fn a_released_asset_that_was_evicted_gives_its_id_back() {
    let Some(gpu) = gpu("a_released_asset_that_was_evicted") else {
        return;
    };
    let scene = scene(&gpu.ctx, 4);
    let made = AtomicUsize::new(0);
    let wanted = request("evicted-then-released", 0, 1);
    take(&scene, wanted, TextureUpload::Whole, &made).unwrap();
    shared_textures::evict(&scene, wanted.asset);
    assert_eq!(shared_textures::release(&scene, wanted.asset), 1);
    assert_eq!(
        scene.texture_store().unwrap().read().unwrap().quarantined_ids(),
        1,
        "the id of an evicted texture is released too"
    );
}

#[test]
fn two_stores_on_one_device_share_the_texture_and_keep_their_own_ids_and_journals() {
    let Some(gpu) = gpu("two_stores_on_one_device") else {
        return;
    };
    let (first, second) = (scene(&gpu.ctx, 4), scene(&gpu.ctx, 4));
    let made = AtomicUsize::new(0);
    let (ra, rb) = (request("pair-a", 0, 1), request("pair-b", 0, 1));
    let a1 = take(&first, ra, TextureUpload::Whole, &made).unwrap();
    // The second store asks in the other order: its ids differ from the first's.
    let b2 = take(&second, rb, TextureUpload::Whole, &made).unwrap();
    let a2 = take(&second, ra, TextureUpload::Whole, &made).unwrap();
    assert_eq!(made.load(Ordering::Relaxed), 2, "one device texture each");
    assert_ne!(a1, a2, "ids are per store");
    assert_eq!(slot_texture(&first, a1), slot_texture(&second, a2), "one GPU texture");

    // Evicting in one store leaves the other showing it.
    assert_eq!(shared_textures::evict_variant(&first, ra.asset, 0), 1);
    assert!(slot_texture(&first, a1).is_none());
    assert!(slot_texture(&second, a2).is_some());
    assert!(slot_texture(&second, b2).is_some());

    let mut cursor = pulsar_scenedb::gpu::TextureCursor::NEW;
    let mut changes = Vec::new();
    let store = first.texture_store().unwrap();
    cursor = store.read().unwrap().changes_since(cursor, &mut changes);
    assert!(matches!(changes.as_slice(), [pulsar_scenedb::gpu::TextureChange::Resync]));
    changes.clear();
    assert_eq!(store.read().unwrap().changes_since(cursor, &mut changes), cursor);
    assert!(changes.is_empty());
}
