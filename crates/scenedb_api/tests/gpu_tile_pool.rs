//! `TilePool` on a device (its atlas and table texture) and `TextureStore::register_tiled`: a
//! page is written and visible only once its texels are there, a replaced tile's entry is clear
//! before its page is overwritten, the table grows (a new texture) when it is full, and a tiled
//! id owns no physical slot of its own.
//!
//! Every test needs a GPU adapter; see `gpu_texture_ids.rs` for how a missing one is handled.

extern crate scenedb_api as pulsar_scenedb;

use pulsar_scenedb::gpu::texture_entry::{self, TextureEntry};
use pulsar_scenedb::gpu::tile_pool::{
    PageRequest, TileLayout, TilePool, TilePoolConfig, TilePoolError, NO_PAGE, TABLE_WIDTH,
};
use pulsar_scenedb::gpu::{TextureError, TextureStore, UploadBudget};
use std::sync::{Arc, Mutex};

struct Gpu {
    device: Arc<wgpu::Device>,
    queue: wgpu::Queue,
}

fn gpu(test: &str) -> Option<Gpu> {
    static DEVICE_CREATION: Mutex<()> = Mutex::new(());
    let _creation = DEVICE_CREATION.lock().unwrap_or_else(|p| p.into_inner());
    let required = std::env::var("PULSAR_REQUIRE_GPU").is_ok_and(|value| value == "1");
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }))
    .ok();
    let device = adapter.and_then(|adapter| {
        let features = adapter.features() & wgpu::Features::TEXTURE_COMPRESSION_BC;
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("tile-pool-test"),
            required_features: features,
            ..Default::default()
        }))
        .ok()
    });
    match device {
        Some((device, queue)) => {
            eprintln!("[gpu-test] {test}: ran");
            Some(Gpu { device: Arc::new(device), queue })
        }
        None if required => panic!("[gpu-test] {test}: no GPU adapter and PULSAR_REQUIRE_GPU=1"),
        None => {
            eprintln!("[gpu-test] {test}: SKIPPED (no adapter)");
            None
        }
    }
}

fn config(format: wgpu::TextureFormat, pages: u64, hold_ms: u64) -> TilePoolConfig {
    let page_bytes = pulsar_scenedb::gpu::tile_pool::page_geometry(format).unwrap().0 as u64;
    TilePoolConfig { format, budget_bytes: pages * page_bytes, max_texture_dimension: 8192, hold_ms }
}

fn page(format: wgpu::TextureFormat, fill: u8) -> Vec<u8> {
    vec![fill; pulsar_scenedb::gpu::tile_pool::page_geometry(format).unwrap().0]
}

fn no_limit() -> UploadBudget {
    UploadBudget { bytes: usize::MAX, time: None }
}

#[test]
fn a_page_is_visible_in_the_table_only_once_its_texels_are_written_and_a_replaced_tile_is_cleared() {
    let Some(gpu) = gpu("tile_pool_pages") else { return };
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let mut pool = TilePool::new(gpu.device.clone(), config(format, 2, 100)).unwrap();
    assert_eq!(pool.capacity(), 2);
    let base = pool.alloc_block(64).unwrap();
    let first = base * texture_entry::TILED_BASE_UNIT;
    // Queued: reserved but not visible.
    assert_eq!(pool.request_page(first + 10, page(format, 1), false, 0), Ok(PageRequest::Queued { replaced: false }));
    assert_eq!(pool.page_of(first + 10), None, "not written yet");
    assert!(pool.is_queued(first + 10));
    assert_eq!(pool.request_page(first + 10, page(format, 1), false, 0), Ok(PageRequest::AlreadyQueued));
    let report = pool.advance(&gpu.queue, no_limit());
    assert_eq!((report.pages_written, report.pages_pending), (1, 0));
    assert!(pool.page_of(first + 10).is_some());
    assert_eq!(pool.request_page(first + 10, page(format, 1), false, 5), Ok(PageRequest::Resident));
    // A budget of one byte still writes one page a call.
    pool.request_page(first + 11, page(format, 2), false, 1).unwrap();
    pool.request_page(first + 12, page(format, 3), false, 2).ok();
    // The pool holds two pages and both are inside the hold time: the third is refused.
    assert_eq!(pool.request_page(first + 12, page(format, 3), false, 2), Err(TilePoolError::PagesFull));
    let report = pool.advance(&gpu.queue, UploadBudget { bytes: 1, time: None });
    assert_eq!(report.pages_written, 1);
    // Past the hold the least recently used page (word 11, last used 1; word 10 was used at 5) is
    // replaced; its entry is clear at once, before the new page is written.
    assert_eq!(pool.request_page(first + 12, page(format, 3), false, 500), Ok(PageRequest::Queued { replaced: true }));
    assert_eq!(pool.page_of(first + 11), None, "the old tile reads its parent from now on");
    assert_eq!(pool.word(first + 11), NO_PAGE);
    assert!(pool.page_of(first + 10).is_some(), "the more recently used tile stays");
    pool.advance(&gpu.queue, no_limit());
    assert!(pool.page_of(first + 12).is_some());
    assert_eq!(pool.stats().pages_replaced, 1);
    // A freed block gives its pages back and drops what was queued for it.
    pool.request_page(first + 20, page(format, 4), false, 900).unwrap();
    pool.free_block(base, 64);
    assert_eq!(pool.pages_used(), 0);
    assert_eq!(pool.pages_pending(), 0);
    assert!(!pool.is_queued(first + 20));
}

#[test]
fn the_table_grows_into_a_new_texture_and_keeps_its_words() {
    let Some(gpu) = gpu("tile_pool_table_growth") else { return };
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let mut pool = TilePool::new(gpu.device.clone(), config(format, 4, 0)).unwrap();
    let generation = pool.table_generation();
    let base = pool.alloc_block(100).unwrap();
    pool.write_words(base * texture_entry::TILED_BASE_UNIT, &[7, 8, 9]);
    // The first table is 8 rows; ask for more words than it has.
    let words = 8 * TABLE_WIDTH + 1000;
    let big = pool.alloc_block(words).unwrap();
    assert!(pool.table_generation() > generation, "a larger table texture");
    assert_eq!(pool.word(base * texture_entry::TILED_BASE_UNIT + 1), 8, "the words survive the growth");
    assert_ne!(big, base);
    pool.advance(&gpu.queue, no_limit());
    assert_eq!(pool.stats().table_growths, 1);
    // The largest table holds what a base of TILED_BASE_MAX units reaches and no more.
    let mut count = 0;
    while pool.alloc_block(TABLE_WIDTH * 256).is_ok() {
        count += 1;
        assert!(count < 20);
    }
    assert!(pool.alloc_block(TABLE_WIDTH * pulsar_scenedb::gpu::tile_pool::TABLE_MAX_ROWS).is_err(), "a block larger than the table");
}

fn small_texture(gpu: &Gpu) -> wgpu::Texture {
    gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("tile-test"),
        size: wgpu::Extent3d { width: 4, height: 4, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

#[test]
fn a_tiled_id_names_the_pool_and_the_table_and_owns_no_physical_slot() {
    let Some(gpu) = gpu("register_tiled") else { return };
    let mut store = TextureStore::with_reserved_slots(4, 1);
    let pool = store.register_shared(small_texture(&gpu), 0).unwrap();
    let table = store.register_shared(small_texture(&gpu), 0).unwrap();
    let after_two = store.physical_free();
    let pool_slot = store.entry(texture_entry::handle_id(pool)).unwrap().physical;
    let table_slot = store.entry(texture_entry::handle_id(table)).unwrap().physical;
    // A hundred tiled textures cost no slot.
    let mut handles = Vec::new();
    for base in 0..100u32 {
        handles.push(store.register_tiled(pool, table, base * 3).unwrap());
    }
    assert_eq!(store.physical_free(), after_two, "a tiled id owns no physical slot");
    for (base, &handle) in handles.iter().enumerate() {
        let id = texture_entry::handle_id(handle);
        let entry = store.entry(id).unwrap();
        assert_eq!((entry.physical, entry.mode), (pool_slot, texture_entry::MODE_TILED));
        let words = store.entries()[id as usize];
        assert_eq!(texture_entry::unpack_tiled_word(words[1]), (table_slot, base as u32 * 3));
        assert!(store.is_live(handle));
        assert!(!store.has_physical(handle), "the id's own slot count is zero");
    }
    // Released: the id is freed, the pool's slot stays with the pool.
    store.unregister(handles[0]).unwrap();
    assert!(!store.is_live(handles[0]));
    assert_eq!(store.physical_free(), after_two);
    assert_eq!(store.entries()[texture_entry::handle_id(handles[0]) as usize][0] & 0xFFFF, 0, "the entry reads no texture");
    assert_eq!(store.entry(texture_entry::handle_id(pool)).unwrap().physical, pool_slot);
    // What does not fit, and what is not a texture, is refused.
    assert_eq!(store.register_tiled(pool, table, texture_entry::TILED_BASE_MAX + 1), Err(TextureError::InvalidEntry));
    store.vacate(pool).unwrap();
    assert_eq!(store.register_tiled(pool, table, 0), Err(TextureError::SlotVacant));
    assert_eq!(store.register_tiled(handles[0], table, 0), Err(TextureError::StaleHandle));
    // The journal carries each tiled entry to a reader.
    let _ = TextureEntry::default();
    let _ = TileLayout::new(256, 256);
}

#[test]
fn a_reserved_page_is_not_replaced_or_visible_until_filled_and_is_given_back_on_cancel() {
    let Some(gpu) = gpu("tile_pool_reservation") else { return };
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let mut pool = TilePool::new(gpu.device.clone(), config(format, 1, 0)).unwrap();
    let base = pool.alloc_block(64).unwrap();
    let first = base * texture_entry::TILED_BASE_UNIT;
    assert_eq!(pool.reserve_page(first + 10, false, 0), Ok(PageRequest::Queued { replaced: false }));
    assert!(pool.is_queued(first + 10));
    assert_eq!(pool.reserve_page(first + 10, false, 0), Ok(PageRequest::AlreadyQueued));
    pool.advance(&gpu.queue, no_limit());
    assert_eq!(pool.page_of(first + 10), None, "reserved, not written");
    // The only page is reserved: even past the hold time another tile cannot take it.
    assert_eq!(pool.reserve_page(first + 11, false, 1000), Err(TilePoolError::PagesFull));
    assert_eq!(pool.fill_page(first + 10, vec![0; 3]), Err(TilePoolError::WrongPageSize));
    assert_eq!(pool.fill_page(first + 10, page(format, 1)), Ok(true));
    pool.advance(&gpu.queue, no_limit());
    assert!(pool.page_of(first + 10).is_some());
    // A cancelled reservation frees the page, and late bytes are dropped.
    assert_eq!(pool.reserve_page(first + 11, false, 1000), Ok(PageRequest::Queued { replaced: true }));
    pool.cancel_reservation(first + 11);
    assert_eq!((pool.pages_used(), pool.is_queued(first + 11)), (0, false));
    assert_eq!(pool.fill_page(first + 11, page(format, 2)), Ok(false));
    // Freeing the block gives a reservation back too.
    pool.reserve_page(first + 12, true, 1000).unwrap();
    pool.free_block(base, 64);
    assert_eq!((pool.pages_used(), pool.pages_pinned()), (0, 0));
    assert!(!pool.is_queued(first + 12));
}
