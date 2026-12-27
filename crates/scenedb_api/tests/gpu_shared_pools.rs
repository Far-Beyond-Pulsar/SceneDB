//! Device-shared var-len pools (`#[gpu(content_id = "...", shared)]`,
//! SceneDB#90): two scenes on one device hold one copy of each content, and
//! neither can change or free what the other reads.
//!
//! "Scene" here is a `World` with its own `SceneGpuStore`; both stores are on
//! the same `wgpu::Device` unless a test says otherwise. Each test makes its
//! own device, so tests running in parallel never share a pool.

#![cfg(feature = "gpu")]

extern crate scenedb_api as pulsar_scenedb;

use pulsar_scenedb::gpu::{
    BufferKey, EngineGpuContext, GpuMirrorHandle, SceneGpuConfig, SceneGpuStore, VarLenHandle,
};
use pulsar_scenedb::handle_ledger::{ContentAddressed, HandleId};
use pulsar_scenedb::{Entity, SceneStore, World};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct AssetKey(HandleId);

impl ContentAddressed for AssetKey {
    fn content_id(&self) -> HandleId {
        self.0
    }
}

#[derive(Clone, Debug, SceneStore)]
struct SharedMesh {
    asset: AssetKey,
    #[gpu(buffer = "shared90_vertices", mirror = Once, content_id = "asset", shared)]
    vertices: Vec<u32>,
    #[gpu(buffer = "shared90_indices", mirror = Once, content_id = "asset", shared)]
    indices: Vec<u32>,
}

type Gpu = (Arc<wgpu::Device>, Arc<wgpu::Queue>);

fn test_device() -> Gpu {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }))
    .expect("no adapter — GPU tests need a local GPU");
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("shared-pools-test"),
        ..Default::default()
    }))
    .expect("device");
    (Arc::new(device), Arc::new(queue))
}

fn new_store((device, queue): &Gpu) -> Arc<SceneGpuStore> {
    let ctx = EngineGpuContext::new(device.clone(), queue.clone());
    Arc::new(SceneGpuStore::new(
        &ctx,
        SceneGpuConfig {
            classes: vec![],
            tombstone_headroom: 8,
            max_cells_metadata: 16,
        },
    ))
}

fn scene(gpu: &Gpu) -> (World, Arc<SceneGpuStore>) {
    let store = new_store(gpu);
    let mut world = World::new();
    world.attach_gpu_mirror(GpuMirrorHandle::new(Arc::clone(&store), Arc::clone(&gpu.1)));
    (world, store)
}

fn place(world: &mut World, id: u128, vertices: &[u32]) -> Entity {
    let entity = world.spawn();
    world.insert(entity, mesh(id, vertices));
    entity
}

fn mesh(id: u128, vertices: &[u32]) -> SharedMesh {
    SharedMesh {
        asset: AssetKey(HandleId(id)),
        vertices: vertices.to_vec(),
        indices: vec![0, 1, 2],
    }
}

fn range(store: &SceneGpuStore, entity: Entity) -> VarLenHandle {
    SharedMesh::vertices_gpu_handle(store, entity.index()).expect("row written")
}

fn vertex_key() -> BufferKey {
    BufferKey::of("shared90_vertices")
}

/// How many live pools have `key` in their label.
fn pools_named(key: &str) -> usize {
    pulsar_scenedb::gpu::vram_use()
        .into_iter()
        .filter(|pool| pool.label.contains(key))
        .count()
}

/// The elements `range` names, read through the store's keyed registry the way
/// a renderer binds them.
fn read(gpu: &Gpu, store: &SceneGpuStore, key: BufferKey, range: VarLenHandle) -> Vec<u32> {
    let (device, queue) = gpu;
    let pool = store
        .resolve_buffer_handle(key)
        .expect("pool registered")
        .buffer;
    let size = u64::from(range.count) * 4;
    let staging = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("shared-pools-readback"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut encoder = device.create_command_encoder(&Default::default());
    encoder.copy_buffer_to_buffer(&pool, u64::from(range.offset) * 4, &staging, 0, size);
    queue.submit([encoder.finish()]);
    let slice = staging.slice(..);
    slice.map_async(wgpu::MapMode::Read, |result| result.expect("map"));
    device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("poll");
    let bytes = slice.get_mapped_range().expect("mapped range").to_vec();
    staging.unmap();
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_ne_bytes(c.try_into().unwrap()))
        .collect()
}

#[derive(Clone, Debug, SceneStore)]
struct OwnMesh {
    asset: AssetKey,
    #[gpu(buffer = "own2853_vertices", mirror = Once, content_id = "asset")]
    vertices: Vec<u32>,
}

fn own_mesh(id: u128, vertices: &[u32]) -> OwnMesh {
    OwnMesh {
        asset: AssetKey(HandleId(id)),
        vertices: vertices.to_vec(),
    }
}

/// Pulsar-Native#2853: handles reach the GPU at the flush and payloads at once,
/// so what a row held at the last flush must not be written over before the
/// next one, in a pool of the store's own or a device-shared one.
#[test]
fn a_range_the_uploaded_handles_name_is_not_written_before_the_next_flush() {
    let gpu = test_device();
    let (mut world, store) = scene(&gpu);
    let own_key = BufferKey::of("own2853_vertices");
    let own_range = |entity: Entity| {
        OwnMesh::vertices_gpu_handle(&store, entity.index()).expect("row written")
    };

    let a = place(&mut world, 1, &[10, 11, 12]);
    let own_a = world.spawn();
    world.insert(own_a, own_mesh(1, &[10, 11, 12]));
    world.flush_gpu_mirror(&gpu.1).unwrap();
    let (old, own_old) = (range(&store, a), own_range(own_a));

    // A tick beside the frame under way: A changes, then B is written.
    world.insert(a, mesh(2, &[20, 21, 22]));
    let b = place(&mut world, 3, &[30, 31, 32]);
    world.insert(own_a, own_mesh(2, &[20, 21, 22]));
    let own_b = world.spawn();
    world.insert(own_b, own_mesh(3, &[30, 31, 32]));
    assert_ne!(range(&store, b).offset, old.offset);
    assert_ne!(own_range(own_b).offset, own_old.offset);
    assert_eq!(read(&gpu, &store, vertex_key(), old), vec![10, 11, 12]);
    assert_eq!(read(&gpu, &store, own_key, own_old), vec![10, 11, 12]);

    // The flushed handles no longer name the old ranges: they are free again.
    world.flush_gpu_mirror(&gpu.1).unwrap();
    let c = place(&mut world, 4, &[40, 41, 42]);
    let own_c = world.spawn();
    world.insert(own_c, own_mesh(4, &[40, 41, 42]));
    assert_eq!(range(&store, c).offset, old.offset);
    assert_eq!(own_range(own_c).offset, own_old.offset);
}

#[test]
fn two_scenes_on_one_device_hold_one_copy() {
    let gpu = test_device();
    let (mut world_a, store_a) = scene(&gpu);
    let (mut world_b, store_b) = scene(&gpu);
    let a = place(&mut world_a, 1, &[10, 11, 12]);
    let b = place(&mut world_b, 1, &[10, 11, 12]);

    assert_eq!(
        range(&store_a, a),
        range(&store_b, b),
        "one range for one content"
    );
    let buffer_a = store_a.resolve_buffer_handle(vertex_key()).unwrap().buffer;
    let buffer_b = store_b.resolve_buffer_handle(vertex_key()).unwrap().buffer;
    assert_eq!(buffer_a, buffer_b, "both scenes bind the same buffer");

    // Each scene counts its own references.
    for store in [&store_a, &store_b] {
        let pool = store.interned_var_len_pool::<u32>(vertex_key()).unwrap();
        assert_eq!(pool.audit(), vec![(HandleId(1), 1, 12)]);
    }

    // The next content lands right after the first: B's copy of the first
    // took no space of its own.
    let next = place(&mut world_b, 2, &[20]);
    assert_eq!(range(&store_b, next).offset, range(&store_a, a).offset + 3);
}

#[test]
fn a_range_is_freed_with_its_last_use_across_scenes() {
    let gpu = test_device();
    let (mut world_a, store_a) = scene(&gpu);
    let (mut world_b, store_b) = scene(&gpu);
    let a = place(&mut world_a, 1, &[10, 11, 12]);
    let b = place(&mut world_b, 1, &[10, 11, 12]);
    let shared = range(&store_a, a);

    world_a.despawn(a);
    assert_eq!(
        read(&gpu, &store_b, vertex_key(), range(&store_b, b)),
        vec![10, 11, 12]
    );
    let other = place(&mut world_a, 2, &[7, 7, 7]);
    assert_ne!(
        range(&store_a, other),
        shared,
        "still held by the other scene"
    );

    world_b.despawn(b);
    let after = place(&mut world_a, 3, &[8, 8, 8]);
    assert_eq!(
        range(&store_a, after).offset,
        shared.offset,
        "freed by the last use, and reused"
    );
}

#[test]
fn closing_a_scene_returns_what_only_it_held() {
    let gpu = test_device();
    let (mut world_a, store_a) = scene(&gpu);
    let (mut world_b, store_b) = scene(&gpu);
    let only_a = place(&mut world_a, 1, &[1, 1, 1]);
    let both_a = place(&mut world_a, 2, &[2, 2, 2]);
    // A row with no content id has a private range in the same pool.
    let private_a = place(&mut world_a, 0, &[3, 3, 3]);
    let both_b = place(&mut world_b, 2, &[2, 2, 2]);
    let (only, both, private) = (
        range(&store_a, only_a),
        range(&store_a, both_a),
        range(&store_a, private_a),
    );

    // Closing without despawning anything.
    drop(world_a);
    drop(store_a);

    assert_eq!(range(&store_b, both_b), both);
    assert_eq!(read(&gpu, &store_b, vertex_key(), both), vec![2, 2, 2]);
    let x = place(&mut world_b, 4, &[4, 4, 4]);
    let y = place(&mut world_b, 5, &[5, 5, 5]);
    assert_eq!(
        [range(&store_b, x).offset, range(&store_b, y).offset],
        [only.offset, private.offset],
        "the closed scene's own ranges are free again, the shared one is not"
    );
}

#[test]
fn an_edit_in_one_scene_leaves_the_other_as_it_was() {
    let gpu = test_device();
    let (mut world_a, store_a) = scene(&gpu);
    let (mut world_b, store_b) = scene(&gpu);
    let a = place(&mut world_a, 1, &[10, 11, 12]);
    let b = place(&mut world_b, 1, &[10, 11, 12]);

    // An edit that gives the content a new id.
    world_a.insert(a, mesh(2, &[90, 91, 92]));
    assert_eq!(
        read(&gpu, &store_a, vertex_key(), range(&store_a, a)),
        vec![90, 91, 92]
    );
    assert_eq!(
        read(&gpu, &store_b, vertex_key(), range(&store_b, b)),
        vec![10, 11, 12]
    );
}

#[test]
fn one_id_with_different_bytes_in_two_scenes_is_two_ranges() {
    let gpu = test_device();
    let (mut world_a, store_a) = scene(&gpu);
    let (mut world_b, store_b) = scene(&gpu);
    // One scene loaded the asset before it changed, the other after, under one id.
    let a = place(&mut world_a, 1, &[10, 11, 12]);
    let b = place(&mut world_b, 1, &[50, 51, 52]);

    assert_ne!(range(&store_a, a), range(&store_b, b));
    assert_eq!(
        read(&gpu, &store_a, vertex_key(), range(&store_a, a)),
        vec![10, 11, 12]
    );
    assert_eq!(
        read(&gpu, &store_b, vertex_key(), range(&store_b, b)),
        vec![50, 51, 52]
    );
}

/// Every scene showing one mapped mesh hands over the same slice, which is
/// hashed for the first of them only.
#[test]
fn a_slice_another_scene_read_is_known_by_id_and_address() {
    use pulsar_scenedb::gpu::shared_pool::{known_fingerprint, SharedRange};

    let mut interns = std::collections::BTreeMap::new();
    let range = VarLenHandle::default();
    for (id, fingerprint, source) in [(1, 7, (64, 3)), (1, 8, (128, 3)), (2, 9, (64, 3))] {
        interns.insert(
            (HandleId(id), fingerprint, 3),
            SharedRange {
                range,
                holders: 1,
                source,
            },
        );
    }
    let known = |id, source| known_fingerprint(&interns, HandleId(id), source);
    assert_eq!(known(1, (64, 3)), Some(7));
    assert_eq!(known(1, (128, 3)), Some(8));
    assert_eq!(known(2, (64, 3)), Some(9));
    assert_eq!(known(2, (128, 3)), None);
    assert_eq!(known(3, (64, 3)), None);
}

/// A freed slice's address is soon another's: other bytes there are not taken
/// for the ones hashed before.
#[test]
fn other_bytes_at_a_known_address_are_their_own_range() {
    let gpu = test_device();
    let (mut world_a, store_a) = scene(&gpu);
    let (mut world_b, store_b) = scene(&gpu);
    let a = place(&mut world_a, 1, &[10, 11, 12]);
    let slice: Arc<Vec<u32>> = Arc::new(vec![10, 11, 12]);
    let b = world_b.spawn();
    world_b.insert(b, mesh(1, &slice));
    // B lets go and comes back with other bytes, wherever they land.
    world_b.despawn(b);
    let b = place(&mut world_b, 1, &[20, 21, 22]);
    assert_eq!(
        read(&gpu, &store_b, vertex_key(), range(&store_b, b)),
        [20, 21, 22]
    );
    assert_eq!(
        read(&gpu, &store_a, vertex_key(), range(&store_a, a)),
        [10, 11, 12]
    );
}

#[test]
fn growth_by_one_scene_rebinds_the_other() {
    let gpu = test_device();
    let (mut world_a, store_a) = scene(&gpu);
    let (mut world_b, store_b) = scene(&gpu);
    let b = place(&mut world_b, 1, &[10, 11, 12]);
    place(&mut world_a, 1, &[10, 11, 12]);
    let before = store_b.resolve_buffer_handle(vertex_key()).unwrap();

    // Far past any initial capacity: the buffer is replaced.
    let large: Vec<u32> = (0..100_000).collect();
    let big = place(&mut world_a, 2, &large);

    // B wrote nothing, and still sees the new buffer at a higher epoch.
    let after = store_b.resolve_buffer_handle(vertex_key()).unwrap();
    assert!(
        after.epoch > before.epoch,
        "the other scene is told to rebind"
    );
    assert_ne!(after.buffer, before.buffer);
    assert_eq!(
        after.buffer,
        store_a.resolve_buffer_handle(vertex_key()).unwrap().buffer
    );
    assert_eq!(
        after.content_generation, before.content_generation,
        "nothing B reads was rewritten"
    );
    assert_eq!(
        read(&gpu, &store_b, vertex_key(), range(&store_b, b)),
        vec![10, 11, 12]
    );
    assert_eq!(
        read(&gpu, &store_a, vertex_key(), range(&store_a, big)),
        large
    );
}

#[test]
fn a_new_device_gets_its_own_pool() {
    // What a lost device's replacement looks like: the old scene is still
    // alive, on a device that is not this one.
    let old = test_device();
    let new = test_device();
    let (mut world_old, store_old) = scene(&old);
    let (mut world_new, store_new) = scene(&new);
    place(&mut world_old, 1, &[10, 11, 12]);
    let b = place(&mut world_new, 1, &[10, 11, 12]);

    // Each device's store has a pool of its own under the one name.
    let key = BufferKey::of("shared90_two_devices");
    let _a = store_old.register_shared_interned_var_len_gpu_pool::<u32>(key, 16, &old.0);
    let _b = store_new.register_shared_interned_var_len_gpu_pool::<u32>(key, 16, &new.0);
    assert_eq!(pools_named("shared90_two_devices"), 2);
    assert_eq!(
        read(&new, &store_new, vertex_key(), range(&store_new, b)),
        vec![10, 11, 12]
    );
    drop(world_old);
    drop(store_old);
    assert_eq!(
        read(&new, &store_new, vertex_key(), range(&store_new, b)),
        vec![10, 11, 12]
    );
}

#[test]
fn every_handle_on_a_device_finds_its_pool() {
    // The editor wraps the window's device again for each viewport.
    let (device, queue) = test_device();
    let again = (Arc::new((*device).clone()), Arc::clone(&queue));
    let store_a = new_store(&(Arc::clone(&device), queue));
    let store_b = new_store(&again);
    let key = BufferKey::of("shared90_two_handles");
    let _a = store_a.register_shared_interned_var_len_gpu_pool::<u32>(key, 16, &device);
    let _b = store_b.register_shared_interned_var_len_gpu_pool::<u32>(key, 16, &again.0);
    assert_eq!(pools_named("shared90_two_handles"), 1);
}

#[test]
fn a_shared_pool_is_counted_once_and_goes_with_its_last_store() {
    let gpu = test_device();
    let key = BufferKey::of("shared90_counted");
    let pools = || pools_named("shared90_counted");
    let store_a = new_store(&gpu);
    let store_b = new_store(&gpu);
    let a = store_a.register_shared_interned_var_len_gpu_pool::<u32>(key, 16, &gpu.0);
    let b = store_b.register_shared_interned_var_len_gpu_pool::<u32>(key, 16, &gpu.0);
    assert_eq!(
        pools(),
        1,
        "two stores, one allocation in the memory report"
    );

    // A lease (a view cache's reference) shares like a row does.
    let held_a = a.acquire_shared(&gpu.1, HandleId(1), &[1, 2, 3]).unwrap();
    let held_b = b.acquire_shared(&gpu.1, HandleId(1), &[1, 2, 3]).unwrap();
    assert_eq!(held_a.range(), held_b.range());

    drop((held_a, a, store_a));
    assert_eq!(pools(), 1, "the other store still holds it");
    drop((held_b, b, store_b));
    assert_eq!(pools(), 0, "freed with the last store");
}

/// A bind group kept by something that draws nothing for a while.
static KEPT: std::sync::Mutex<Option<(wgpu::Buffer, wgpu::BindGroup)>> =
    std::sync::Mutex::new(None);

/// Growth tells who keeps bind groups, and the old buffers go: none of them is
/// left once the holder let go, though it never drew again.
#[test]
fn a_grown_pool_leaves_one_buffer_when_its_holders_are_told() {
    let gpu = test_device();
    let store = new_store(&gpu);
    let key = BufferKey::of("shared90_replaced");
    let pool = store.register_shared_interned_var_len_gpu_pool::<u32>(key, 1 << 16, &gpu.0);
    pulsar_scenedb::gpu::on_buffer_replaced(|old| {
        let mut kept = KEPT.lock().unwrap();
        if kept.as_ref().is_some_and(|(buffer, _)| buffer == old) {
            *kept = None;
        }
    });
    let layout = gpu.0.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: None,
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });
    let mut leases = Vec::new();
    let first = store.resolve_buffer_handle(key).unwrap().epoch;
    for step in 0..4u128 {
        let buffer = store.resolve_buffer_handle(key).unwrap().buffer;
        let group = gpu.0.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            }],
        });
        *KEPT.lock().unwrap() = Some((buffer, group));
        let data = vec![step as u32; 1 << (16 + step)];
        leases.push(pool.acquire_shared(&gpu.1, HandleId(1 + step), &data).unwrap());
    }
    assert!(store.resolve_buffer_handle(key).unwrap().epoch >= first + 3, "it grew");
    gpu.0.poll(wgpu::PollType::wait_indefinitely()).unwrap();
    let Some(report) = gpu.0.generate_allocator_report() else {
        return;
    };
    let live = report
        .allocations
        .iter()
        .filter(|allocation| allocation.name.contains("shared90_replaced"))
        .count();
    assert_eq!(live, 1);
}

/// A pool told what is coming makes room for it in one growth, and grows by its
/// steps again once that is written.
#[test]
fn a_pool_grows_once_to_what_was_announced() {
    let gpu = test_device();
    let store = new_store(&gpu);
    let key = BufferKey::of("shared90_expected");
    let pool = store.register_shared_interned_var_len_gpu_pool::<u32>(key, 16, &gpu.0);
    let epoch = || store.resolve_buffer_handle(key).unwrap().epoch;
    let before = epoch();
    pool.underlying().expect(100 * 1000);
    assert_eq!(epoch(), before, "nothing is allocated for an announcement");
    let data: Vec<Vec<u32>> = (0..100u32).map(|at| vec![at; 1000]).collect();
    let mut leases = Vec::new();
    for (at, data) in data.iter().enumerate() {
        leases.push(pool.acquire_shared(&gpu.1, HandleId(1 + at as u128), data).unwrap());
    }
    assert_eq!(epoch(), before + 1, "one growth for the hundred");
    assert_eq!(pool.underlying().capacity(), 100 * 1000);
    pool.underlying().expect(0);
    leases.push(pool.acquire_shared(&gpu.1, HandleId(500), &[1; 8]).unwrap());
    assert!(pool.underlying().capacity() > 100 * 1000 + 8);
}
