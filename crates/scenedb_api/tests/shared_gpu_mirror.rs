//! Shared writes reach the GPU mirror, from several threads, and the mirror
//! agrees with the CPU row afterwards (the last writer of a row wins on both).

extern crate scenedb_api as pulsar_scenedb;

use pulsar_scenedb::gpu::{EngineGpuContext, GpuColumnSet, GpuMirrorHandle, RegionClassConfig, SceneGpuConfig, SceneGpuStore};
use pulsar_scenedb::{SharedCell, SharedPlain, SharedWorld, World};
use pulsar_scenedb_derive::SceneStore;
use std::sync::Arc;

fn test_context() -> EngineGpuContext {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }))
    .expect("no adapter — GPU tests need a local GPU");
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("scenedb-shared-gpu-mirror-test"),
        ..Default::default()
    }))
    .expect("device");
    EngineGpuContext::new(Arc::new(device), Arc::new(queue))
}

fn readback_u32(ctx: &EngineGpuContext, buf: &wgpu::Buffer, row: u64) -> u32 {
    let staging = ctx.device().create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: 4,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = ctx.device().create_command_encoder(&Default::default());
    enc.copy_buffer_to_buffer(buf, row * 4, &staging, 0, 4);
    ctx.queue().submit([enc.finish()]);
    let slice = staging.slice(..);
    slice.map_async(wgpu::MapMode::Read, |r| r.expect("map"));
    ctx.device().poll(wgpu::PollType::wait_indefinitely()).expect("poll");
    let data = slice.get_mapped_range().expect("mapped range").to_vec();
    staging.unmap();
    u32::from_ne_bytes(data.try_into().unwrap())
}

#[derive(SceneStore, Clone, Copy)]
struct Hp {
    #[gpu]
    hp: u32,
    #[gpu]
    mirror_of_hp: u32,
}
// SAFETY: `Copy`, no `Drop`, no handle fields, and no padding: two `u32`s.
unsafe impl SharedPlain for Hp {}

pulsar_scenedb::shared_component! {
    struct Health(Hp);
}
pulsar_scenedb::shared_gpu_forward!(Health);

#[test]
fn shared_writes_from_many_threads_leave_the_mirror_equal_to_the_row() {
    const ROWS: usize = 8;
    let ctx = test_context();
    let mut store = SceneGpuStore::new(
        &ctx,
        SceneGpuConfig {
            classes: vec![RegionClassConfig { capacity: 64, max_resident_cells: 1 }],
            tombstone_headroom: 8,
            max_cells_metadata: 16,
        },
    );
    Hp::register_gpu_columns_growable(&mut store, 16, ctx.device());
    let store = Arc::new(store);
    let mut world = World::new();
    world.attach_gpu_mirror(GpuMirrorHandle::new(Arc::clone(&store), Arc::clone(ctx.queue())));
    let es: Vec<_> = (0..ROWS)
        .map(|_| {
            let e = world.spawn();
            world.insert(e, Health::new(Hp { hp: 0, mirror_of_hp: 0 }));
            e
        })
        .collect();
    let world = Arc::new(SharedWorld::new(world));

    // Every row is hit by 4 threads (contended): the last writer's value must be on both sides.
    let hs: Vec<_> = (0..4u32)
        .map(|t| {
            let (w, es) = (world.clone(), es.clone());
            std::thread::spawn(move || {
                for k in 1..=2_000u32 {
                    for e in &es {
                        let v = t * 100_000 + k;
                        w.shared().write::<Health>(*e, Hp { hp: v, mirror_of_hp: v }).unwrap();
                    }
                }
            })
        })
        .collect();
    for h in hs {
        h.join().unwrap();
    }

    let mut w = world.exclusive();
    w.flush_gpu_mirror(ctx.queue()).expect("mirror attached");
    let columns = Hp::gpu_columns();
    let hp_id = columns.iter().find(|c| c.buffer_name == "hp").unwrap().field_token.id();
    for e in &es {
        let cpu = w.get::<Health>(*e).unwrap().load().hp;
        let mut gpu = u32::MAX;
        store.with_dirty_tracked_buffer_for_id(hp_id, &mut |buf| gpu = readback_u32(&ctx, buf, e.index() as u64));
        assert_eq!(gpu, cpu, "row {}: mirror and CPU row disagree", e.index());
    }
}

/// Flushes that run beside writers upload whole rows, and a batch whole or not at all.
#[test]
fn a_flush_beside_batches_uploads_each_batch_whole() {
    const ROWS: usize = 256;
    let ctx = test_context();
    let mut store = SceneGpuStore::new(
        &ctx,
        SceneGpuConfig {
            classes: vec![RegionClassConfig { capacity: 512, max_resident_cells: 1 }],
            tombstone_headroom: 8,
            max_cells_metadata: 16,
        },
    );
    Hp::register_gpu_columns_growable(&mut store, 512, ctx.device());
    let store = Arc::new(store);
    let mut world = World::new();
    world.attach_gpu_mirror(GpuMirrorHandle::new(Arc::clone(&store), Arc::clone(ctx.queue())));
    let es: Vec<_> = (0..ROWS)
        .map(|_| {
            let e = world.spawn();
            world.insert(e, Health::new(Hp { hp: 0, mirror_of_hp: 0 }));
            e
        })
        .collect();
    let world = Arc::new(std::sync::RwLock::new(world));
    let writer = {
        let (w, es) = (world.clone(), es.clone());
        std::thread::spawn(move || {
            for k in 1..=300u32 {
                let items: Vec<_> = es.iter().map(|e| (*e, Hp { hp: k, mirror_of_hp: k })).collect();
                w.read().unwrap().shared_view().write_batch::<Health>(&items).unwrap();
            }
        })
    };
    let hp_id = Hp::gpu_columns().iter().find(|c| c.buffer_name == "hp").unwrap().field_token.id();
    let gpu = |e: &pulsar_scenedb::Entity| {
        let mut v = u32::MAX;
        store.with_dirty_tracked_buffer_for_id(hp_id, &mut |buf| v = readback_u32(&ctx, buf, e.index() as u64));
        v
    };
    while !writer.is_finished() {
        // Under the *read* lock, as a renderer does: only the batch gate keeps the upload whole.
        world.read().unwrap().flush_gpu_mirror(ctx.queue()).expect("mirror attached");
        let (first, last) = (gpu(&es[0]), gpu(&es[ROWS - 1]));
        assert_eq!(first, last, "half a batch reached the GPU");
    }
    writer.join().unwrap();
    world.read().unwrap().flush_gpu_mirror(ctx.queue()).expect("mirror attached");
    assert!(es.iter().all(|e| gpu(e) == 300));
}
