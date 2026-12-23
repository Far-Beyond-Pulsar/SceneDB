//! `TextureStore`'s virtual ids: allocation, release and reuse behind a
//! quarantine, generations that reject a stale handle, a texture that is evicted
//! and comes back keeping its id, the change journal that drives a renderer's
//! copy of the tables, many ids over a small physical table, and a seeded
//! random sequence checked against a model.
//!
//! Every test needs a GPU adapter. Without one a test prints `SKIPPED`, unless
//! `PULSAR_REQUIRE_GPU=1`, which makes it fail instead (`[gpu-test] name: ran`
//! otherwise, so a run can be counted).

extern crate scenedb_api as pulsar_scenedb;

use pulsar_scenedb::gpu::texture_entry::{self, TextureEntry};
use pulsar_scenedb::gpu::{
    TextureChange, TextureCursor, TextureError, TextureStore, JOURNAL_CAPACITY,
};
use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, Mutex};

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
}

/// A device, `None` (and a note) without an adapter, and a panic without one
/// when `PULSAR_REQUIRE_GPU=1`.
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
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("texture-ids-test"),
            ..Default::default()
        }))
        .ok()
    });
    match device {
        Some((device, queue)) => {
            eprintln!("[gpu-test] {test}: ran");
            Some(Gpu { device, queue })
        }
        None if required => panic!("[gpu-test] {test}: no GPU adapter and PULSAR_REQUIRE_GPU=1"),
        None => {
            eprintln!("[gpu-test] {test}: SKIPPED (no adapter)");
            None
        }
    }
}

fn texture(gpu: &Gpu) -> wgpu::Texture {
    gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("texture-ids-test"),
        size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
        texture_binding_view_dimension: None,
    })
}

/// What a renderer keeps: its copy of the entry table and of the physical table,
/// brought up to date from the journal.
struct Reader {
    cursor: TextureCursor,
    entries: Vec<[u32; 2]>,
    physical: Vec<Option<wgpu::Texture>>,
    resyncs: usize,
}

impl Reader {
    fn new() -> Reader {
        Reader { cursor: TextureCursor::NEW, entries: Vec::new(), physical: Vec::new(), resyncs: 0 }
    }

    fn update(&mut self, store: &TextureStore) -> usize {
        let mut changes = Vec::new();
        self.cursor = store.changes_since(self.cursor, &mut changes);
        let count = changes.len();
        for change in changes {
            match change {
                TextureChange::Resync => {
                    self.resyncs += 1;
                    self.entries = store.entries().to_vec();
                    self.physical = (0..store.physical_extent()).map(|slot| store.texture_at(slot).cloned()).collect();
                }
                TextureChange::Entry { id, words } => {
                    if self.entries.len() <= id as usize {
                        self.entries.resize(id as usize + 1, [0, 0]);
                    }
                    self.entries[id as usize] = words;
                }
                TextureChange::Physical { slot, texture } => {
                    if self.physical.len() <= slot as usize {
                        self.physical.resize(slot as usize + 1, None);
                    }
                    self.physical[slot as usize] = texture;
                }
            }
        }
        count
    }

    /// Whether the reader's copies are exactly the store's.
    fn agrees_with(&self, store: &TextureStore) -> bool {
        self.entries == store.entries()
            && (0..store.physical_extent()).all(|slot| {
                self.physical.get(slot as usize).and_then(Option::as_ref) == store.texture_at(slot)
            })
    }
}

#[test]
fn ids_are_allocated_released_and_reused_after_the_quarantine() {
    let Some(gpu) = gpu("ids_are_allocated_released_and_reused") else { return };
    let mut store = TextureStore::new(8);
    store.set_id_quarantine(3);
    let a = store.register_shared(texture(&gpu), 0).unwrap();
    let b = store.register_shared(texture(&gpu), 0).unwrap();
    assert_eq!((texture_entry::handle_id(a), texture_entry::handle_id(b)), (1, 2), "id 0 is the fallback");
    assert_eq!(texture_entry::handle_generation(a), 0);

    store.unregister(a).unwrap();
    assert_eq!(store.quarantined_ids(), 1);
    // Within the quarantine a new texture gets a fresh id, not a's.
    let c = store.register_shared(texture(&gpu), 0).unwrap();
    assert_eq!(texture_entry::handle_id(c), 3, "a released id is not reused inside its quarantine");

    // Each advance_uploads is one tick.
    let budget = pulsar_scenedb::gpu::UploadBudget { bytes: 1, time: None };
    for _ in 0..2 {
        store.advance_uploads(&gpu.queue, budget, None);
        let still = store.register_shared(texture(&gpu), 0).unwrap();
        assert_ne!(texture_entry::handle_id(still), 1, "still quarantined");
        store.unregister(still).unwrap();
    }
    for _ in 0..4 {
        store.advance_uploads(&gpu.queue, budget, None);
    }
    let reused = store.register_shared(texture(&gpu), 0).unwrap();
    assert!(
        [1, 4, 5].contains(&texture_entry::handle_id(reused)),
        "ids come back LIFO once their quarantine is over"
    );
    // Whatever came back, id 1 is reused in time and with its generation bumped.
    store.unregister(reused).unwrap();
    let mut seen_one = None;
    for _ in 0..8 {
        store.advance_uploads(&gpu.queue, budget, None);
        let handle = store.register_shared(texture(&gpu), 0).unwrap();
        if texture_entry::handle_id(handle) == 1 {
            seen_one = Some(handle);
            break;
        }
    }
    let one = seen_one.expect("id 1 was reused after its quarantine");
    assert_eq!(texture_entry::handle_generation(one), 1, "the reused id's generation moved");
    assert_eq!(b, store.handle_of(2).unwrap());
}

#[test]
fn a_stale_handle_is_rejected_everywhere_and_reads_nothing() {
    let Some(gpu) = gpu("a_stale_handle_is_rejected") else { return };
    let mut store = TextureStore::new(8);
    store.set_id_quarantine(0);
    let old = store.register_shared(texture(&gpu), 0).unwrap();
    store.unregister(old).unwrap();
    let new = store.register_shared(texture(&gpu), 0).unwrap();
    assert_eq!(texture_entry::handle_id(old), texture_entry::handle_id(new), "the id was reused");
    assert_ne!(old, new);

    assert!(store.texture(old).is_none() && store.texture(new).is_some());
    assert!(!store.is_live(old) && store.is_live(new));
    assert_eq!(store.vacate(old), Err(TextureError::StaleHandle));
    assert_eq!(store.replace(old, texture(&gpu), 0), Err(TextureError::StaleHandle));
    assert_eq!(store.set_sampler(old, 2), Err(TextureError::StaleHandle));
    assert_eq!(store.unregister(old), Err(TextureError::StaleHandle));
    assert!(store.texture(new).is_some(), "the stale calls changed nothing");
    assert_eq!(store.entry(texture_entry::handle_id(new)).unwrap().sampler, 0);
    // The entry carries the current generation, the one a shader compares a row's handle to.
    assert_eq!(
        store.entry(texture_entry::handle_id(new)).unwrap().generation,
        texture_entry::handle_generation(new)
    );
    assert_ne!(texture_entry::handle_generation(old), texture_entry::handle_generation(new));

    assert_eq!(store.texture(texture_entry::NONE_HANDLE), None);
    assert_eq!(store.unregister(texture_entry::NONE_HANDLE), Err(TextureError::SlotOutOfRange));
    assert_eq!(store.unregister(0), Err(TextureError::SlotVacant));
}

#[test]
fn generations_wrap_after_256_reuses_of_one_id() {
    let Some(gpu) = gpu("generations_wrap") else { return };
    let mut store = TextureStore::new(4);
    store.set_id_quarantine(0);
    let first = store.register_shared(texture(&gpu), 0).unwrap();
    let shared = texture(&gpu);
    let mut handle = first;
    for round in 1..=256u32 {
        store.unregister(handle).unwrap();
        handle = store.register_shared(shared.clone(), 0).unwrap();
        assert_eq!(texture_entry::handle_id(handle), 1);
        assert_eq!(texture_entry::handle_generation(handle), round & 0xFF);
    }
    // The documented limit of 8 bits: after 256 reuses the first handle is current again.
    assert_eq!(handle, first);
}

#[test]
fn an_evicted_texture_comes_back_with_the_same_id_in_another_physical_slot() {
    let Some(gpu) = gpu("an_evicted_texture_comes_back") else { return };
    // Physical slots: 0 reserved, 1 and 2 usable.
    let mut store = TextureStore::new(3);
    let a = store.register_shared(texture(&gpu), 0).unwrap();
    let b = store.register_shared(texture(&gpu), 0).unwrap();
    let id_a = texture_entry::handle_id(a);
    assert_eq!(store.entry(id_a).unwrap().physical, 1);
    assert_eq!(store.physical_free(), 0);

    // Evict a: its physical slot is free at once, the entry shows none, the id stays.
    store.vacate(a).unwrap();
    assert!(store.texture(a).is_none());
    assert!(store.is_live(a), "the handle is still current");
    assert_eq!(store.entry(id_a).unwrap().physical, 0);
    assert_eq!(store.physical_free(), 1);
    assert!(!store.has_physical(a));

    // Another texture takes the free slot while a is away.
    let c = store.register_shared(texture(&gpu), 0).unwrap();
    assert_eq!(store.entry(texture_entry::handle_id(c)).unwrap().physical, 1);
    // a cannot come back: the table is full, and nothing was taken.
    let extent = store.id_count();
    assert_eq!(store.replace(a, texture(&gpu), 0), Err(TextureError::PhysicalSlotsExhausted));
    assert_eq!(store.id_count(), extent);
    assert!(store.is_live(a));

    // Make room, and a revives with its own handle, in another physical slot.
    store.vacate(c).unwrap();
    let revived = texture(&gpu);
    store.replace(a, revived.clone(), 2).unwrap();
    assert_eq!(store.texture(a), Some(&revived));
    let entry = store.entry(id_a).unwrap();
    assert_eq!((entry.physical, entry.first_level), (1, 2));
    assert_eq!(entry.generation, texture_entry::handle_generation(a), "the row's handle still matches");
    assert!(store.texture(b).is_some());

    // Release frees both the id and the slot.
    store.unregister(a).unwrap();
    assert_eq!(store.physical_free(), 1);
}

#[test]
fn a_staged_revive_holds_its_slot_and_binds_when_whole() {
    let Some(gpu) = gpu("a_staged_revive") else { return };
    struct One(Vec<u8>);
    impl pulsar_scenedb::gpu::MipSource for One {
        fn level_count(&self) -> u32 {
            1
        }
        fn level(&self, _: u32) -> &[u8] {
            &self.0
        }
    }
    let desc = wgpu::TextureDescriptor {
        label: Some("revive"),
        size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
        texture_binding_view_dimension: None,
    };
    let mut store = TextureStore::new(3);
    let a = store.register_shared(texture(&gpu), 0).unwrap();
    store.vacate(a).unwrap();
    let id = texture_entry::handle_id(a);

    let source = Arc::new(One(vec![1, 2, 3, 4]));
    let handle = store
        .register_mips_staged(&gpu.device, &desc, source.clone(), Some(a), 1, None, None, 3)
        .unwrap();
    assert_eq!(handle, a, "a revive keeps the handle");
    assert!(store.has_physical(a), "the slot is held while the upload is in flight");
    assert_eq!(store.entry(id).unwrap().physical, 0, "the entry shows no texture until it is whole");
    assert!(store.texture(a).is_none());
    // Only one usable slot is left for others: a's is held.
    let other = store.register_shared(texture(&gpu), 0).unwrap();
    assert_eq!(
        store.register_shared(texture(&gpu), 0),
        Err(TextureError::PhysicalSlotsExhausted),
        "the held slot is not given away"
    );
    assert!(store.texture(other).is_some());

    store.advance_uploads(&gpu.queue, pulsar_scenedb::gpu::UploadBudget { bytes: usize::MAX, time: None }, None);
    let entry = store.entry(id).unwrap();
    assert_ne!(entry.physical, 0);
    assert_eq!(entry.first_level, 3, "the entry says which levels the texture holds");
    assert!(store.texture(a).is_some());
    for done in store.take_completed() {
        assert_eq!(done.slot(), a);
        done.run();
    }

    // A full table refuses a new staged upload before anything is made.
    let extent = store.id_count();
    let refused = store.register_mips_staged(&gpu.device, &desc, source, None, 2, None, None, 0);
    assert_eq!(refused, Err(TextureError::PhysicalSlotsExhausted));
    assert_eq!(store.id_count(), extent, "no id taken");
    assert!(!store.has_staged_uploads());
}

#[test]
fn entry_writes_do_no_texture_work_and_reject_values_that_do_not_fit() {
    let Some(gpu) = gpu("entry_writes") else { return };
    let mut store = TextureStore::new(4);
    let a = store.register_shared(texture(&gpu), 0).unwrap();
    let id = texture_entry::handle_id(a);
    let uploads = store.upload_count();
    store.set_sampler(a, 5).unwrap();
    store.set_mode(a, texture_entry::MODE_NORMAL_RG).unwrap();
    store.set_payload(a, texture_entry::PAYLOAD_MAX).unwrap();
    let entry = store.entry(id).unwrap();
    assert_eq!((entry.sampler, entry.mode, entry.payload), (5, 1, texture_entry::PAYLOAD_MAX));
    assert_eq!(entry.physical, 1, "the physical slot is not touched");
    assert_eq!(store.upload_count(), uploads);
    assert_eq!(store.set_sampler(a, 6), Err(TextureError::InvalidEntry));
    assert_eq!(store.set_mode(a, 8), Err(TextureError::InvalidEntry));
    assert_eq!(store.set_payload(a, texture_entry::PAYLOAD_MAX + 1), Err(TextureError::InvalidEntry));
    assert_eq!(store.replace(a, texture(&gpu), 32), Err(TextureError::InvalidEntry));
    assert_eq!(store.entry(id).unwrap(), entry, "a refused write changed nothing");
    // The values survive an eviction and a revive: they are the texture's, not the slot's.
    store.vacate(a).unwrap();
    store.replace(a, texture(&gpu), 4).unwrap();
    let revived = store.entry(id).unwrap();
    assert_eq!((revived.sampler, revived.mode, revived.payload, revived.first_level), (5, 1, texture_entry::PAYLOAD_MAX, 4));
    // A released id starts clean.
    store.unregister(a).unwrap();
    let cleared = store.entry(id).unwrap();
    assert_eq!((cleared.physical, cleared.sampler, cleared.mode, cleared.payload), (0, 0, 0, 0));
}

#[test]
fn the_journal_says_what_changed_once_and_nothing_when_nothing_did() {
    let Some(gpu) = gpu("the_journal") else { return };
    let mut store = TextureStore::new(8);
    let mut reader = Reader::new();

    // A new reader resyncs, then has nothing to do.
    let mut out = Vec::new();
    let cursor = store.changes_since(TextureCursor::NEW, &mut out);
    assert!(matches!(out.as_slice(), [TextureChange::Resync]));
    out.clear();
    assert_eq!(store.changes_since(cursor, &mut out), cursor);
    assert!(out.is_empty(), "no change, nothing appended");
    reader.update(&store);

    let version = store.version();
    let a = store.register_shared(texture(&gpu), 0).unwrap();
    assert_ne!(store.version(), version);
    out.clear();
    let next = store.changes_since(cursor, &mut out);
    let entries: Vec<_> = out.iter().filter(|c| matches!(c, TextureChange::Entry { .. })).collect();
    let physical: Vec<_> = out.iter().filter_map(|c| match c {
        TextureChange::Physical { slot, texture } => Some((*slot, texture.is_some())),
        _ => None,
    }).collect();
    assert_eq!(entries.len(), 1, "id 1's entry once, though it changed twice (allocated, bound)");
    assert_eq!(physical, vec![(1, true)]);

    // Several changes to one id and one slot are one change each.
    store.set_sampler(a, 1).unwrap();
    store.set_sampler(a, 2).unwrap();
    store.set_mode(a, 1).unwrap();
    out.clear();
    store.changes_since(next, &mut out);
    assert_eq!(out.len(), 1);
    let TextureChange::Entry { id, words } = &out[0] else { panic!("{out:?}") };
    assert_eq!(*id, 1);
    let entry = TextureEntry::unpack(*words);
    assert_eq!((entry.sampler, entry.mode), (2, 1));

    // Setting a value that is already there is no change.
    let version = store.version();
    store.set_sampler(a, 2).unwrap();
    assert_eq!(store.version(), version);

    // A swap in the same slot with the same first level changes the slot, not the entry.
    let before = reader.cursor;
    reader.update(&store);
    let cursor = reader.cursor;
    assert_ne!(before, cursor);
    store.replace(a, texture(&gpu), 0).unwrap();
    out.clear();
    store.changes_since(cursor, &mut out);
    assert!(matches!(out.as_slice(), [TextureChange::Physical { slot: 1, texture: Some(_) }]), "{out:?}");
    // A different first level is an entry change too.
    store.replace(a, texture(&gpu), 1).unwrap();
    reader.update(&store);
    assert!(reader.agrees_with(&store));

    // Evict: the slot is empty, the entry shows none.
    let cursor = reader.cursor;
    store.vacate(a).unwrap();
    out.clear();
    store.changes_since(cursor, &mut out);
    assert!(out.iter().any(|c| matches!(c, TextureChange::Physical { slot: 1, texture: None })));
    assert!(out.iter().any(|c| matches!(c, TextureChange::Entry { id: 1, words } if TextureEntry::unpack(*words).physical == 0)));
    reader.update(&store);
    assert!(reader.agrees_with(&store));
}

#[test]
fn a_reader_that_falls_behind_the_journal_resyncs() {
    let Some(gpu) = gpu("a_reader_that_falls_behind") else { return };
    let mut store = TextureStore::new(4);
    let a = store.register_shared(texture(&gpu), 0).unwrap();
    let mut slow = Reader::new();
    let mut fast = Reader::new();
    slow.update(&store);
    fast.update(&store);
    assert_eq!((slow.resyncs, fast.resyncs), (1, 1));

    for round in 0..JOURNAL_CAPACITY + 10 {
        store.set_sampler(a, (round % 5 + 1) as u32).unwrap();
        if round % 1000 == 0 {
            fast.update(&store);
        }
    }
    fast.update(&store);
    assert_eq!(fast.resyncs, 1, "a reader that keeps up never resyncs");
    assert!(fast.agrees_with(&store));
    slow.update(&store);
    assert_eq!(slow.resyncs, 2, "a reader more than JOURNAL_CAPACITY changes behind resyncs");
    assert!(slow.agrees_with(&store));
    // A cursor from the future (another store's) is a resync too, not a panic.
    let mut out = Vec::new();
    store.changes_since(TextureCursor(u64::MAX - 1), &mut out);
    assert!(matches!(out.as_slice(), [TextureChange::Resync]));
}

#[test]
fn many_ids_over_a_small_physical_table_and_no_cap_on_ids() {
    let Some(gpu) = gpu("many_ids_over_a_small_physical_table") else { return };
    // Seven usable physical slots; far more ids than any physical or 16 bit field holds.
    let mut store = TextureStore::new(8);
    let shared = texture(&gpu);
    let mut handles = Vec::new();
    let ids: u32 = 300_000;
    for index in 0..ids {
        // Every id is bound for a moment, then evicted to make room: ids are not slots.
        let handle = store.register_shared(shared.clone(), index % 32).unwrap();
        if index >= 6 {
            let victim = handles[(index - 6) as usize];
            store.vacate(victim).unwrap();
        }
        handles.push(handle);
    }
    assert_eq!(store.id_count(), ids + 1, "one entry per id and the fallback");
    assert!(store.id_count() > 1 << 18, "more ids than an 18 bit field");
    assert_eq!(store.physical_extent(), 8);
    assert_eq!(store.physical_free(), 1);
    // Only the last 6 hold a physical slot, the rest are evicted and still live.
    let bound = handles.iter().filter(|&&h| store.texture(h).is_some()).count();
    assert_eq!(bound, 6);
    assert!(handles.iter().all(|&h| store.is_live(h)), "every handle is still current");
    assert_eq!(texture_entry::handle_id(*handles.last().unwrap()), ids);
    // Any evicted id revives, whatever its number.
    let victim = handles[1234];
    store.vacate(handles[ids as usize - 1]).unwrap();
    store.replace(victim, shared, 0).unwrap();
    assert!(store.texture(victim).is_some());
    let mut reader = Reader::new();
    reader.update(&store);
    assert!(reader.agrees_with(&store));
}

/// A small deterministic generator (xorshift64*), so a failure replays.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// What the store should say about one handle.
#[derive(Clone, Debug)]
struct Expect {
    handle: u32,
    live: bool,
    /// Index into the texture pool when bound.
    texture: Option<usize>,
    sampler: u32,
    mode: u32,
    payload: u32,
    first_level: u32,
    /// The tick the handle was released at.
    released_at: Option<u64>,
}

#[test]
fn a_random_sequence_keeps_every_invariant() {
    let Some(gpu) = gpu("a_random_sequence") else { return };
    const SLOTS: u32 = 6; // physical slots 1..=5 usable
    const QUARANTINE: u32 = 4;
    let pool: Vec<wgpu::Texture> = (0..24).map(|_| texture(&gpu)).collect();
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut store = TextureStore::new(SLOTS);
    store.set_id_quarantine(QUARANTINE);
    let mut reader = Reader::new();
    // Every handle ever made, by id, newest last.
    let mut handles: Vec<Expect> = Vec::new();
    let mut tick = 0u64;
    let mut last_release: HashMap<u32, u64> = HashMap::new();
    let resident = |expect: &Vec<Expect>| expect.iter().filter(|e| e.live && e.texture.is_some()).count();

    for step in 0..2000 {
        let live: Vec<usize> = (0..handles.len()).filter(|&i| handles[i].live).collect();
        match rng.below(8) {
            0 | 1 => {
                // Register.
                let index = rng.below(pool.len());
                let first = rng.below(8) as u32;
                let free = store.physical_free();
                match store.register_shared(pool[index].clone(), first) {
                    Ok(handle) => {
                        assert!(free > 0, "step {step}: registered with no free slot");
                        let id = texture_entry::handle_id(handle);
                        if let Some(released) = last_release.get(&id) {
                            assert!(
                                tick >= released + u64::from(QUARANTINE),
                                "step {step}: id {id} reused {} ticks after its release",
                                tick - released
                            );
                        }
                        // A new handle never equals a stale one made for the same id before.
                        assert!(
                            !handles.iter().any(|e| e.handle == handle && e.live),
                            "step {step}: two live handles equal"
                        );
                        handles.push(Expect { handle, live: true, texture: Some(index), sampler: 0, mode: 0, payload: 0, first_level: first, released_at: None });
                    }
                    Err(error) => {
                        assert_eq!(error, TextureError::PhysicalSlotsExhausted, "step {step}");
                        assert_eq!(free, 0, "step {step}: refused with a free slot");
                    }
                }
            }
            2 if !live.is_empty() => {
                // Evict.
                let i = live[rng.below(live.len())];
                store.vacate(handles[i].handle).unwrap();
                handles[i].texture = None;
            }
            3 if !live.is_empty() => {
                // Revive or swap.
                let i = live[rng.below(live.len())];
                let index = rng.below(pool.len());
                let first = rng.below(8) as u32;
                let needs_slot = handles[i].texture.is_none();
                let free = store.physical_free();
                match store.replace(handles[i].handle, pool[index].clone(), first) {
                    Ok(()) => {
                        assert!(!needs_slot || free > 0, "step {step}");
                        handles[i].texture = Some(index);
                        handles[i].first_level = first;
                    }
                    Err(error) => {
                        assert_eq!((error, needs_slot, free), (TextureError::PhysicalSlotsExhausted, true, 0), "step {step}");
                    }
                }
            }
            4 if !live.is_empty() => {
                // Release.
                let i = live[rng.below(live.len())];
                store.unregister(handles[i].handle).unwrap();
                handles[i].live = false;
                handles[i].texture = None;
                handles[i].released_at = Some(tick);
                last_release.insert(texture_entry::handle_id(handles[i].handle), tick);
            }
            5 if !live.is_empty() => {
                let i = live[rng.below(live.len())];
                let (sampler, mode, payload) = (rng.below(6) as u32, rng.below(3) as u32, rng.below(1 << 20) as u32);
                store.set_sampler(handles[i].handle, sampler).unwrap();
                store.set_mode(handles[i].handle, mode).unwrap();
                store.set_payload(handles[i].handle, payload).unwrap();
                handles[i].sampler = sampler;
                handles[i].mode = mode;
                handles[i].payload = payload;
            }
            6 => {
                tick += 1;
                store.advance_uploads(&gpu.queue, pulsar_scenedb::gpu::UploadBudget { bytes: 1, time: None }, None);
            }
            _ => {
                // A stale handle must be refused by every verb.
                let stale: Vec<usize> = (0..handles.len()).filter(|&i| !handles[i].live).collect();
                if !stale.is_empty() {
                    let i = stale[rng.below(stale.len())];
                    let handle = handles[i].handle;
                    assert!(store.texture(handle).is_none());
                    assert_eq!(store.vacate(handle), Err(TextureError::StaleHandle), "step {step}");
                    assert_eq!(store.set_mode(handle, 1), Err(TextureError::StaleHandle), "step {step}");
                }
            }
        }

        // The invariants, every step.
        let bound = resident(&handles) as u32;
        assert_eq!(store.physical_free(), SLOTS - 1 - bound, "step {step}: free + bound = usable");
        let mut slots = BTreeSet::new();
        for e in handles.iter().filter(|e| e.live) {
            let id = texture_entry::handle_id(e.handle);
            let entry = store.entry(id).unwrap();
            assert_eq!(entry.generation, texture_entry::handle_generation(e.handle), "step {step}");
            assert_eq!((entry.sampler, entry.mode, entry.payload), (e.sampler, e.mode, e.payload), "step {step}");
            match e.texture {
                Some(index) => {
                    assert_eq!(store.texture(e.handle), Some(&pool[index]), "step {step}");
                    assert_eq!(store.texture_at(entry.physical), Some(&pool[index]), "step {step}: the table slot holds it");
                    assert!(entry.physical >= 1 && entry.physical < SLOTS, "step {step}");
                    assert!(slots.insert(entry.physical), "step {step}: slot {} given twice", entry.physical);
                    assert_eq!(entry.first_level, e.first_level, "step {step}");
                }
                None => {
                    assert!(store.texture(e.handle).is_none(), "step {step}");
                    assert_eq!(entry.physical, 0, "step {step}");
                }
            }
        }
        for e in handles.iter().filter(|e| !e.live) {
            assert!(store.texture(e.handle).is_none(), "step {step}: a stale handle shows a texture");
            assert!(!store.is_live(e.handle), "step {step}");
        }
        // The reader that reads every few steps agrees with the store.
        if step % 3 == 0 {
            reader.update(&store);
            assert!(reader.agrees_with(&store), "step {step}: a renderer's copies drifted from the store");
        }
    }
    assert_eq!(reader.resyncs, 1, "a reader that keeps up never resyncs");
    assert!(handles.iter().filter(|e| e.released_at.is_some()).count() > 50, "the sequence released ids");
    assert!(handles.len() > 150, "the sequence made many handles");
}

#[test]
fn the_wgsl_constants_decode_an_entry_the_way_rust_does() {
    let Some(gpu) = gpu("the_wgsl_constants_decode") else { return };
    let mut store = TextureStore::new(8);
    store.set_id_quarantine(0);
    let a = store.register_shared(texture(&gpu), 7).unwrap();
    store.set_sampler(a, 3).unwrap();
    store.set_mode(a, texture_entry::MODE_TILED).unwrap();
    store.set_payload(a, 123_456).unwrap();
    let b = store.register_shared(texture(&gpu), 0).unwrap();
    store.vacate(b).unwrap();
    store.unregister(a).unwrap();
    let a2 = store.register_shared(texture(&gpu), 31).unwrap();
    let words: Vec<[u32; 2]> = store.entries().to_vec();

    let shader = format!(
        "{}
@group(0) @binding(0) var<storage, read> entries: array<vec2<u32>>;
@group(0) @binding(1) var<storage, read_write> out: array<u32>;
@group(0) @binding(2) var<storage, read> handles: array<u32>;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    let e = entries[id.x];
    let o = id.x * 8u;
    out[o] = e.x & TEXTURE_ENTRY_PHYSICAL_MASK;
    out[o + 1u] = (e.x >> TEXTURE_ENTRY_GENERATION_SHIFT) & 255u;
    out[o + 2u] = (e.x >> TEXTURE_ENTRY_SAMPLER_SHIFT) & 7u;
    out[o + 3u] = (e.x >> TEXTURE_ENTRY_MODE_SHIFT) & 7u;
    out[o + 4u] = e.y & TEXTURE_ENTRY_FIRST_LEVEL_MASK;
    out[o + 5u] = e.y >> TEXTURE_ENTRY_PAYLOAD_SHIFT;
    // A handle whose generation matches the entry's: 1, else 0.
    let h = handles[id.x];
    let same = (h & TEXTURE_HANDLE_ID_MASK) == id.x
        && (h >> TEXTURE_HANDLE_GENERATION_SHIFT) == ((e.x >> TEXTURE_ENTRY_GENERATION_SHIFT) & 255u);
    out[o + 6u] = select(0u, 1u, same);
    out[o + 7u] = select(0u, 1u, h == TEXTURE_NONE_HANDLE);
}}",
        texture_entry::wgsl_constants()
    );
    // The handles a row might hold: the current ones, the stale one, and none.
    let mut handles = vec![texture_entry::NONE_HANDLE; words.len()];
    handles[texture_entry::handle_id(a2) as usize] = a2;
    handles[texture_entry::handle_id(b) as usize] = b;
    let stale = a; // same id as a2, an older generation
    assert_eq!(texture_entry::handle_id(stale), texture_entry::handle_id(a2));

    let upload = |label: &str, bytes: &[u8], usage: wgpu::BufferUsages| {
        let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: bytes.len() as u64,
            usage: usage | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        gpu.queue.write_buffer(&buffer, 0, bytes);
        buffer
    };
    let entry_bytes: Vec<u8> = words.iter().flatten().flat_map(|w| w.to_le_bytes()).collect();
    let handle_bytes: Vec<u8> = handles.iter().flat_map(|w| w.to_le_bytes()).collect();
    let entries_buffer = upload("entries", &entry_bytes, wgpu::BufferUsages::STORAGE);
    let handles_buffer = upload("handles", &handle_bytes, wgpu::BufferUsages::STORAGE);
    let out_size = (words.len() * 8 * 4) as u64;
    let out = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("out"),
        size: out_size,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("staging"),
        size: out_size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let module = gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("entry decode"),
        source: wgpu::ShaderSource::Wgsl(shader.into()),
    });
    let pipeline = gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("entry decode"),
        layout: None,
        module: &module,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let bind = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout: &pipeline.get_bind_group_layout(0),
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: entries_buffer.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: out.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: handles_buffer.as_entire_binding() },
        ],
    });
    let mut encoder = gpu.device.create_command_encoder(&Default::default());
    {
        let mut pass = encoder.begin_compute_pass(&Default::default());
        pass.set_pipeline(&pipeline);
        pass.set_bind_group(0, &bind, &[]);
        pass.dispatch_workgroups(words.len() as u32, 1, 1);
    }
    encoder.copy_buffer_to_buffer(&out, 0, &staging, 0, out_size);
    gpu.queue.submit([encoder.finish()]);
    staging.slice(..).map_async(wgpu::MapMode::Read, |r| r.expect("map"));
    gpu.device.poll(wgpu::PollType::wait_indefinitely()).expect("poll");
    let mapped = staging.slice(..).get_mapped_range().expect("mapped").to_vec();
    let decoded: Vec<u32> = mapped.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();

    for (id, pair) in words.iter().enumerate() {
        let entry = TextureEntry::unpack(*pair);
        let got = &decoded[id * 8..id * 8 + 8];
        assert_eq!(
            got[..6],
            [entry.physical, entry.generation, entry.sampler, entry.mode, entry.first_level, entry.payload],
            "id {id}: the shader reads what Rust packed"
        );
        let expected_same = u32::from(handles[id] != texture_entry::NONE_HANDLE
            && texture_entry::handle_generation(handles[id]) == entry.generation);
        assert_eq!(got[6], expected_same, "id {id}: the generation check");
        assert_eq!(got[7], u32::from(handles[id] == texture_entry::NONE_HANDLE), "id {id}: NONE");
    }
    // The stale handle fails the shader's generation check, the current one passes it.
    let a2_entry = TextureEntry::unpack(words[texture_entry::handle_id(a2) as usize]);
    assert_ne!(texture_entry::handle_generation(stale), a2_entry.generation);
    assert_eq!(a2_entry.first_level, 31);
}
