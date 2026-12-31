//! Asset references owned by the world (SceneDB#84): a component names an
//! asset by [`AssetId`], and [`World::pump_assets`] loads it off the write
//! path and binds the result into every component that references it.
//!
//! The loader and binding registries are process-wide and these tests run
//! in parallel, so each test declares its own asset kind and sources.

extern crate scenedb_api as pulsar_scenedb;

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Duration;

use pulsar_scenedb::{
    asset_load_workers, register_binding, register_loader, register_payload_size, AssetId,
    AssetPayload, AssetStage, AssetState, AssetView, Entity, SceneStore, World,
};

/// A mesh-like component: it names its asset, and its binding fills in
/// data derived from the asset (here a digest of its vertices).
#[derive(Clone, Copy, Debug, SceneStore)]
struct Mesh {
    asset: AssetId,
    tint: u32,
    /// The bound vertices' sum and count.
    sum: u32,
    len: u32,
    /// 0 unresolved, 1 ready, 2 failed.
    status: u32,
    version: u64,
    binds: u64,
}

impl Mesh {
    fn of(asset: AssetId) -> Self {
        Self {
            asset,
            tint: 0,
            sum: 0,
            len: 0,
            status: 0,
            version: 0,
            binds: 0,
        }
    }
}

fn bind_mesh(mesh: &mut Mesh, view: &AssetView) {
    assert_eq!(
        view.id, mesh.asset,
        "bound to an asset the mesh does not name"
    );
    match view.state {
        AssetState::Ready => {
            let vertices = view.payload::<Vec<u32>>().unwrap();
            mesh.sum = vertices.iter().sum();
            mesh.len = vertices.len() as u32;
            mesh.status = 1;
        }
        AssetState::Failed(_) => {
            mesh.sum = 0;
            mesh.len = 0;
            mesh.status = 2;
        }
        other => panic!("bound while {other:?}"),
    }
    mesh.version = view.version;
    mesh.binds += 1;
}

/// What each source currently holds: geometry, or an error message.
type Contents = Mutex<HashMap<String, Result<Vec<u32>, String>>>;

fn contents() -> &'static Contents {
    static CONTENTS: OnceLock<Contents> = OnceLock::new();
    CONTENTS.get_or_init(Default::default)
}

fn set_content(source: &str, content: Result<Vec<u32>, String>) {
    contents()
        .lock()
        .unwrap()
        .insert(source.to_owned(), content);
}

/// Holds loads until opened, and counts them.
#[derive(Default)]
struct Gate {
    open: Mutex<bool>,
    opened: Condvar,
    calls: AtomicUsize,
}

impl Gate {
    fn open(&self) {
        *self.open.lock().unwrap() = true;
        self.opened.notify_all();
    }

    fn close(&self) {
        *self.open.lock().unwrap() = false;
    }

    fn calls(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }
}

/// Register `kind`'s loader (reading [`contents`], waiting on the returned
/// gate, which starts open) and its binding to [`Mesh`].
fn kind(kind: &'static str) -> Arc<Gate> {
    let gate = Arc::new(Gate::default());
    gate.open();
    let loader_gate = gate.clone();
    register_loader(kind, move |source| -> Result<AssetPayload, String> {
        loader_gate.calls.fetch_add(1, Ordering::SeqCst);
        let mut open = loader_gate.open.lock().unwrap();
        while !*open {
            open = loader_gate.opened.wait(open).unwrap();
        }
        drop(open);
        let content = contents().lock().unwrap().get(source).cloned();
        match content {
            Some(Ok(vertices)) => Ok(Arc::new(vertices)),
            Some(Err(message)) if message == "panic" => panic!("corrupt asset"),
            Some(Err(message)) => Err(message),
            None => Err(format!("{source}: not found")),
        }
    });
    register_binding::<Mesh>(kind, bind_mesh);
    gate
}

const WAIT: Duration = Duration::from_secs(10);

fn resolve(world: &mut World) {
    assert!(
        world.resolve_assets_blocking(WAIT),
        "assets did not resolve"
    );
}

fn mesh(world: &World, entity: Entity) -> Mesh {
    *world.get::<Mesh>(entity).unwrap()
}

/// What a mesh bound to `vertices` holds.
fn geometry(vertices: &[u32]) -> (u32, u32) {
    (vertices.iter().sum(), vertices.len() as u32)
}

impl Mesh {
    fn geometry(&self) -> (u32, u32) {
        (self.sum, self.len)
    }
}

/// The world's incremental reference counts agree with a full rescan.
fn assert_counts_agree(world: &World) {
    for (id, count) in world.handle_audit() {
        assert_eq!(world.handle_ref_count(id), count, "{id:?}");
    }
}

#[test]
fn a_referenced_asset_loads_and_binds_without_the_caller_loading_it() {
    let _gate = kind("t-basic");
    set_content("basic/cube", Ok(vec![1, 2, 3]));
    let id = AssetId::declare("t-basic", "basic/cube");
    assert_eq!(id, AssetId::of("t-basic", "basic/cube"));
    assert_eq!(id.source().unwrap().1.as_ref(), "basic/cube");

    let mut world = World::new();
    let e = world.spawn();
    world.insert(e, Mesh::of(id));
    assert_eq!(world.asset_state(id), AssetState::Unresolved);
    assert_eq!(world.asset_ref_count(id), 1);

    resolve(&mut world);
    assert_eq!(world.asset_state(id), AssetState::Ready);
    let m = mesh(&world, e);
    assert_eq!(
        (m.geometry(), m.status, m.version, m.binds),
        (geometry(&[1, 2, 3]), 1, 1, 1)
    );
    assert_eq!(*world.asset_payload::<Vec<u32>>(id).unwrap(), vec![1, 2, 3]);
    assert_counts_agree(&world);
}

#[test]
fn missing_and_corrupt_assets_fail_and_their_components_see_it() {
    let _gate = kind("t-fail");
    set_content("fail/corrupt", Err("panic".into()));
    let missing = AssetId::declare("t-fail", "fail/missing");
    let corrupt = AssetId::declare("t-fail", "fail/corrupt");

    let mut world = World::new();
    let a = world.spawn();
    let b = world.spawn();
    world.insert(a, Mesh::of(missing));
    world.insert(b, Mesh::of(corrupt));
    resolve(&mut world);

    assert_eq!(
        world.asset_state(missing),
        AssetState::Failed("fail/missing: not found".into())
    );
    assert_eq!(
        world.asset_state(corrupt),
        AssetState::Failed("the loader panicked".into())
    );
    assert_eq!(mesh(&world, a).status, 2);
    assert_eq!(mesh(&world, b).status, 2);
    assert!(world.asset_payload::<Vec<u32>>(missing).is_none());

    // A fixed source and a reload recover it.
    set_content("fail/missing", Ok(vec![7]));
    world.reload_asset(missing);
    resolve(&mut world);
    assert_eq!(world.asset_state(missing), AssetState::Ready);
    let m = mesh(&world, a);
    assert_eq!((m.geometry(), m.status, m.version), (geometry(&[7]), 1, 2));
}

#[test]
fn a_kind_without_a_loader_fails_and_binds_the_failure() {
    register_binding::<Mesh>("t-noloader", bind_mesh);
    let id = AssetId::declare("t-noloader", "noloader/a");
    let mut world = World::new();
    let e = world.spawn();
    world.insert(e, Mesh::of(id));
    let report = world.pump_assets();
    assert_eq!((report.started, report.bound), (0, 1));
    assert!(matches!(world.asset_state(id), AssetState::Failed(_)));
    assert_eq!(mesh(&world, e).status, 2);
}

#[test]
fn an_undeclared_id_is_not_loaded() {
    let gate = kind("t-undeclared");
    let id = AssetId::of("t-undeclared", "undeclared/a");
    let mut world = World::new();
    let e = world.spawn();
    world.insert(e, Mesh::of(id));
    resolve(&mut world);
    assert_eq!(world.asset_state(id), AssetState::Unresolved);
    assert_eq!(gate.calls(), 0);
    assert_eq!(mesh(&world, e).binds, 0);
}

#[test]
fn entities_sharing_an_asset_share_one_load() {
    let gate = kind("t-shared");
    set_content("shared/rock", Ok(vec![4, 5]));
    let id = AssetId::declare("t-shared", "shared/rock");

    let mut world = World::new();
    let entities: Vec<Entity> = (0..8)
        .map(|_| {
            let e = world.spawn();
            world.insert(e, Mesh::of(id));
            e
        })
        .collect();
    resolve(&mut world);
    assert_eq!(gate.calls(), 1);
    assert_eq!(world.asset_ref_count(id), 8);
    for &e in &entities {
        let m = mesh(&world, e);
        assert_eq!((m.geometry(), m.binds), (geometry(&[4, 5]), 1));
    }

    // A late reference binds from the loaded payload.
    let late = world.spawn();
    world.insert(late, Mesh::of(id));
    let report = world.pump_assets();
    assert_eq!(report.started, 0);
    assert_eq!(gate.calls(), 1);
    assert_eq!(mesh(&world, late).geometry(), geometry(&[4, 5]));
    assert_counts_agree(&world);
    // The ones that had it are left alone.
    assert_eq!(report.bound, 1);
    for &e in &entities {
        assert_eq!(mesh(&world, e).binds, 1);
    }
}

#[test]
fn a_new_reference_that_is_gone_before_the_pump_is_not_bound() {
    let _gate = kind("t-gone");
    let [a, b] = ["gone/a", "gone/b"].map(|source| {
        set_content(source, Ok(vec![3]));
        AssetId::declare("t-gone", source)
    });
    let mut world = World::new();
    let [keeps_a, keeps_b] = [a, b].map(|id| {
        let e = world.spawn();
        world.insert(e, Mesh::of(id));
        e
    });
    resolve(&mut world);

    let [changed, despawned, stays] = [(); 3].map(|()| {
        let e = world.spawn();
        world.insert(e, Mesh::of(a));
        e
    });
    // `bind_mesh` asserts the id it is bound to is the one it names.
    world.get_mut::<Mesh>(changed).unwrap().asset = b;
    world.despawn(despawned);
    assert_eq!(world.pump_assets().bound, 2);
    assert_eq!(mesh(&world, changed).geometry(), geometry(&[3]));
    assert_eq!(mesh(&world, stays).geometry(), geometry(&[3]));
    assert_eq!(
        [keeps_a, keeps_b].map(|e| mesh(&world, e).binds),
        [1, 1]
    );
    assert_counts_agree(&world);
}

/// A world that is not pumped lists no more new references than it has values
/// for; past that everything that names the asset is bound.
#[test]
fn references_that_come_and_go_unpumped_are_not_all_remembered() {
    let _gate = kind("t-unpumped");
    set_content("unpumped/a", Ok(vec![3]));
    let id = AssetId::declare("t-unpumped", "unpumped/a");
    let mut world = World::new();
    let first = world.spawn();
    world.insert(first, Mesh::of(id));
    resolve(&mut world);
    for _ in 0..200 {
        let e = world.spawn();
        world.insert(e, Mesh::of(id));
        world.despawn(e);
    }
    let last = world.spawn();
    world.insert(last, Mesh::of(id));
    assert_eq!(world.pump_assets().bound, 2);
    assert_eq!(mesh(&world, last).geometry(), geometry(&[3]));
    assert!(!world.asset_work_pending());
}

#[test]
fn editing_another_property_does_not_reload() {
    let gate = kind("t-edit");
    set_content("edit/a", Ok(vec![1]));
    let id = AssetId::declare("t-edit", "edit/a");
    let mut world = World::new();
    let e = world.spawn();
    world.insert(e, Mesh::of(id));
    resolve(&mut world);

    world.get_mut::<Mesh>(e).unwrap().tint = 9;
    let report = world.pump_assets();
    assert_eq!((report.started, report.bound), (0, 0));
    let m = mesh(&world, e);
    assert_eq!((m.tint, m.binds), (9, 1));

    // Replacing the whole value rebinds it (from the loaded payload, so a
    // value without derived data gets it back), but never reloads.
    let mut overwritten = mesh(&world, e);
    overwritten.tint = 10;
    world.insert(e, overwritten);
    let report = world.pump_assets();
    assert_eq!((report.started, report.bound), (0, 1));
    assert_eq!(gate.calls(), 1);
    let m = mesh(&world, e);
    assert_eq!((m.tint, m.binds), (10, 2));
}

#[test]
fn replacing_an_asset_while_it_loads_never_binds_the_old_one() {
    let gate = kind("t-replace");
    set_content("replace/a", Ok(vec![1]));
    set_content("replace/b", Ok(vec![2]));
    let a = AssetId::declare("t-replace", "replace/a");
    let b = AssetId::declare("t-replace", "replace/b");

    let mut world = World::new();
    let e = world.spawn();
    gate.close();
    world.insert(e, Mesh::of(a));
    assert_eq!(world.pump_assets().started, 1);
    assert_eq!(world.asset_state(a), AssetState::Loading);

    // The component now names B; A is still loading.
    world.get_mut::<Mesh>(e).unwrap().asset = b;
    assert_eq!(world.asset_ref_count(a), 0);
    gate.open();
    resolve(&mut world);

    // A finished too, but nothing references it, so nothing was bound to it
    // (`bind_mesh` asserts the id it is bound to is the one it names).
    assert_eq!(world.asset_state(a), AssetState::Ready);
    let m = mesh(&world, e);
    assert_eq!((m.asset, m.geometry(), m.binds), (b, geometry(&[2]), 1));
    assert_counts_agree(&world);
}

#[test]
fn removing_a_component_while_its_asset_loads_skips_it_and_re_adding_reuses_the_load() {
    let gate = kind("t-remove");
    set_content("remove/a", Ok(vec![3, 3]));
    let id = AssetId::declare("t-remove", "remove/a");

    let mut world = World::new();
    let e = world.spawn();
    gate.close();
    world.insert(e, Mesh::of(id));
    world.pump_assets();
    world.remove::<Mesh>(e).unwrap();
    gate.open();
    resolve(&mut world);
    assert_eq!(world.asset_state(id), AssetState::Ready);
    assert!(world.get::<Mesh>(e).is_none());

    world.insert(e, Mesh::of(id));
    let report = world.pump_assets();
    assert_eq!((report.started, report.bound), (0, 1));
    assert_eq!(gate.calls(), 1);
    assert_eq!(mesh(&world, e).geometry(), geometry(&[3, 3]));
}

#[test]
fn a_reference_released_before_the_pump_starts_no_load() {
    let gate = kind("t-transient");
    let id = AssetId::declare("t-transient", "transient/a");
    let mut world = World::new();
    let e = world.spawn();
    world.insert(e, Mesh::of(id));
    world.despawn(e);
    assert_eq!(world.pump_assets().started, 0);
    assert_eq!(gate.calls(), 0);
}

#[test]
fn a_reload_supersedes_the_load_in_flight_and_rebinds_every_dependent() {
    let gate = kind("t-reload");
    set_content("reload/a", Ok(vec![1]));
    let id = AssetId::declare("t-reload", "reload/a");

    let mut world = World::new();
    let a = world.spawn();
    let b = world.spawn();
    world.insert(a, Mesh::of(id));
    world.insert(b, Mesh::of(id));
    gate.close();
    world.pump_assets();

    // The source changes while the first load is in flight.
    set_content("reload/a", Ok(vec![2, 2]));
    assert_eq!(world.asset_source_changed("reload/a"), 1);
    assert_eq!(world.pump_assets().started, 1);
    gate.open();

    let mut stale = 0;
    let deadline = std::time::Instant::now() + WAIT;
    while world.asset_state(id) != AssetState::Ready || stale == 0 {
        assert!(std::time::Instant::now() < deadline, "loads did not finish");
        stale += world.pump_assets().stale;
        std::thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(stale, 1, "the superseded load is dropped");
    assert_eq!(gate.calls(), 2);
    assert_eq!(world.asset_version(id), 1, "only the current load applied");
    for e in [a, b] {
        let m = mesh(&world, e);
        assert_eq!((m.geometry(), m.binds), (geometry(&[2, 2]), 1));
    }

    // A later edit to the source reloads and rebinds both.
    set_content("reload/a", Ok(vec![5]));
    assert_eq!(world.asset_source_changed("reload/a"), 1);
    resolve(&mut world);
    for e in [a, b] {
        let m = mesh(&world, e);
        assert_eq!((m.geometry(), m.version, m.binds), (geometry(&[5]), 2, 2));
    }
    assert_eq!(world.asset_source_changed("reload/unknown"), 0);
}

#[test]
fn eviction_drops_only_unreferenced_assets() {
    let gate = kind("t-evict");
    set_content("evict/kept", Ok(vec![1]));
    set_content("evict/dropped", Ok(vec![2]));
    let kept = AssetId::declare("t-evict", "evict/kept");
    let dropped = AssetId::declare("t-evict", "evict/dropped");

    let mut world = World::new();
    let a = world.spawn();
    let b = world.spawn();
    world.insert(a, Mesh::of(kept));
    world.insert(b, Mesh::of(dropped));
    resolve(&mut world);
    world.despawn(b);

    assert_eq!(world.evict_unreferenced_assets(), 1);
    assert_eq!(world.asset_state(kept), AssetState::Ready);
    assert_eq!(world.asset_state(dropped), AssetState::Unresolved);
    assert!(world.asset_payload::<Vec<u32>>(dropped).is_none());

    // Referencing it again loads it again.
    let c = world.spawn();
    world.insert(c, Mesh::of(dropped));
    resolve(&mut world);
    assert_eq!(gate.calls(), 3);
    assert_eq!(mesh(&world, c).geometry(), geometry(&[2]));
    assert_counts_agree(&world);
}

/// `t-budget`'s payloads count 4 bytes per vertex.
fn vertex_bytes(payload: &AssetPayload) -> usize {
    payload
        .downcast_ref::<Vec<u32>>()
        .map_or(0, |v| v.len() * 4)
}

#[test]
fn the_cache_budget_drops_the_payloads_referenced_longest_ago() {
    let gate = kind("t-budget");
    register_payload_size("t-budget", vertex_bytes);
    // 100 vertices: 400 bytes each.
    let ids: Vec<AssetId> = ["a", "b", "c", "d"]
        .iter()
        .map(|name| {
            let source = format!("budget/{name}");
            set_content(&source, Ok(vec![1; 100]));
            AssetId::declare("t-budget", &source)
        })
        .collect();
    let mut world = World::new();
    world.set_asset_cache_budget(1000);
    let entities: Vec<Entity> = ids
        .iter()
        .map(|&id| {
            let e = world.spawn();
            world.insert(e, Mesh::of(id));
            e
        })
        .collect();
    resolve(&mut world);
    assert_eq!(world.unreferenced_asset_bytes(), 0);

    // Released one at a time: a first, then b, then c.
    world.despawn(entities[0]);
    assert_eq!(world.pump_assets().evicted, 0, "400 bytes fit");
    world.despawn(entities[1]);
    assert_eq!(world.pump_assets().evicted, 0, "800 bytes fit");
    world.despawn(entities[2]);
    assert_eq!(world.pump_assets().evicted, 1, "1200 bytes do not");

    assert_eq!(
        world.asset_state(ids[0]),
        AssetState::Unresolved,
        "the one referenced longest ago goes"
    );
    assert_eq!(world.asset_state(ids[1]), AssetState::Ready);
    assert_eq!(world.asset_state(ids[2]), AssetState::Ready);
    assert_eq!(world.unreferenced_asset_bytes(), 800);

    // A referenced payload is never evicted, whatever the budget.
    world.set_asset_cache_budget(0);
    assert_eq!(world.pump_assets().evicted, 2);
    assert_eq!(world.asset_state(ids[3]), AssetState::Ready);
    assert_eq!(mesh(&world, entities[3]).geometry(), geometry(&[1; 100]));

    // An evicted asset loads again when referenced again.
    let calls = gate.calls();
    let again = world.spawn();
    world.insert(again, Mesh::of(ids[0]));
    resolve(&mut world);
    assert_eq!(gate.calls(), calls + 1);
    assert_eq!(mesh(&world, again).geometry(), geometry(&[1; 100]));
    assert_counts_agree(&world);
}

#[test]
fn a_kind_without_a_size_is_never_evicted_by_the_budget() {
    kind("t-unsized");
    set_content("unsized/a", Ok(vec![1; 100]));
    let id = AssetId::declare("t-unsized", "unsized/a");
    let mut world = World::new();
    world.set_asset_cache_budget(0);
    let e = world.spawn();
    world.insert(e, Mesh::of(id));
    resolve(&mut world);
    world.despawn(e);
    assert_eq!(world.pump_assets().evicted, 0);
    assert_eq!(world.asset_state(id), AssetState::Ready);
    // Eviction on request still drops it.
    assert_eq!(world.evict_unreferenced_assets(), 1);
}

#[test]
fn loads_beyond_the_worker_count_queue_and_all_finish() {
    static IN_FLIGHT: AtomicUsize = AtomicUsize::new(0);
    static MOST: AtomicUsize = AtomicUsize::new(0);
    register_loader("t-many", |source| -> Result<AssetPayload, String> {
        let now = IN_FLIGHT.fetch_add(1, Ordering::SeqCst) + 1;
        MOST.fetch_max(now, Ordering::SeqCst);
        std::thread::sleep(Duration::from_millis(20));
        IN_FLIGHT.fetch_sub(1, Ordering::SeqCst);
        Ok(Arc::new(vec![source.len() as u32]))
    });
    register_binding::<Mesh>("t-many", bind_mesh);

    let count = asset_load_workers() * 3;
    let mut world = World::new();
    let entities: Vec<(Entity, String)> = (0..count)
        .map(|index| {
            let source = format!("many/{index}");
            let e = world.spawn();
            world.insert(e, Mesh::of(AssetId::declare("t-many", &source)));
            (e, source)
        })
        .collect();
    // Only the in-flight cap starts at once; the rest follow as those finish.
    assert_eq!(world.pump_assets().started, count.min(asset_load_workers() * 2));
    resolve(&mut world);

    assert!(
        MOST.load(Ordering::SeqCst) <= asset_load_workers(),
        "{} loads ran at once on {} workers",
        MOST.load(Ordering::SeqCst),
        asset_load_workers()
    );
    for (e, source) in entities {
        assert_eq!(mesh(&world, e).geometry(), geometry(&[source.len() as u32]));
    }
}

#[test]
fn asset_ids_are_stable_and_never_zero_for_a_real_source() {
    assert_eq!(AssetId::of("mesh", ""), AssetId::ZERO);
    assert!(AssetId::ZERO.is_zero());
    let id = AssetId::of("mesh", "a.glb");
    assert!(!id.is_zero());
    assert_eq!(id, AssetId::of("mesh", "a.glb"));
    assert_ne!(id, AssetId::of("texture", "a.glb"));
    assert_ne!(id, AssetId::of("mesh", "b.glb"));
    // Kind and source are separated, so moving bytes between them changes
    // the id.
    assert_ne!(AssetId::of("ab", "c"), AssetId::of("a", "bc"));
}

#[test]
fn asset_work_pending_tells_a_frame_loop_when_to_pump() {
    let gate = kind("t-pending");
    set_content("pending/a", Ok(vec![1]));
    let id = AssetId::declare("t-pending", "pending/a");
    let mut world = World::new();
    assert!(!world.asset_work_pending());

    let e = world.spawn();
    world.insert(e, Mesh::of(id));
    assert!(world.asset_work_pending(), "a new reference");

    gate.close();
    world.pump_assets();
    assert!(world.asset_work_pending(), "a load in flight");
    gate.open();
    resolve(&mut world);
    assert!(!world.asset_work_pending());

    // A superseded load still counts until its result is received.
    gate.close();
    world.reload_asset(id);
    assert!(world.asset_work_pending(), "a requested reload");
    world.pump_assets();
    world.reload_asset(id);
    world.pump_assets();
    gate.open();
    resolve(&mut world);
    assert!(!world.asset_work_pending());
    assert_eq!(mesh(&world, e).geometry(), geometry(&[1]));
}

#[test]
fn registering_a_binding_again_replaces_it() {
    let _gate = kind("t-rebind");
    // A second copy of the defining crate registers the same binding.
    register_binding::<Mesh>("t-rebind", bind_mesh);
    set_content("rebind/a", Ok(vec![2]));
    let id = AssetId::declare("t-rebind", "rebind/a");
    let mut world = World::new();
    let e = world.spawn();
    world.insert(e, Mesh::of(id));
    resolve(&mut world);
    assert_eq!(
        mesh(&world, e).binds,
        1,
        "bound once, not once per registration"
    );
}

#[test]
fn replacing_a_component_with_one_naming_the_same_asset_binds_it_again() {
    let gate = kind("t-replace-same");
    set_content("replace-same/a", Ok(vec![4, 4]));
    let id = AssetId::declare("t-replace-same", "replace-same/a");
    let mut world = World::new();
    let e = world.spawn();
    world.insert(e, Mesh::of(id));
    resolve(&mut world);

    // A value decoded from a file names the asset but carries no derived data.
    world.insert(e, Mesh::of(id));
    assert_eq!(mesh(&world, e).geometry(), (0, 0));
    let report = world.pump_assets();
    assert_eq!((report.started, report.bound), (0, 1));
    assert_eq!(mesh(&world, e).geometry(), geometry(&[4, 4]));
    assert_eq!(gate.calls(), 1, "bound from the loaded payload");
    assert_eq!(world.asset_ref_count(id), 1);

    // Bindings write through `get_mut`, which does not rebind.
    assert!(!world.asset_work_pending());
}

/// A component naming a list of assets (a mesh's material slots): its
/// hand-written collector reports one id per entry, so its count follows
/// the value.
#[derive(Clone, Debug, Default)]
struct Palette {
    assets: Vec<AssetId>,
    /// Each asset bound into this palette, in binding order.
    bound: Vec<AssetId>,
}

fn collect_palette(value: *const (), out: &mut Vec<pulsar_scenedb::handle_ledger::HandleId>) {
    // SAFETY: reached only through `Palette`'s own registration, with a
    // pointer to a live `Palette`.
    let palette = unsafe { &*(value as *const Palette) };
    out.extend(palette.assets.iter().map(|id| id.handle()));
}

pulsar_scenedb::pulsar_reflection::inventory::submit! {
    pulsar_scenedb::handle_ledger::HandleLedgerRegistration {
        component_id: pulsar_scenedb::component_id::<Palette>,
        collect_from_value: collect_palette,
    }
}

fn bind_palette(palette: &mut Palette, view: &AssetView) {
    assert!(
        palette.assets.contains(&view.id),
        "bound to an asset the palette does not name"
    );
    palette.bound.push(view.id);
}

#[test]
fn a_list_of_references_counts_each_entry_and_rebinds_only_new_ones() {
    let _gate = kind("t-list");
    register_binding::<Palette>("t-list", bind_palette);
    let [a, b, c] = ["list/a", "list/b", "list/c"].map(|source| {
        set_content(source, Ok(vec![1]));
        AssetId::declare("t-list", source)
    });
    let counts = |world: &World| [a, b, c].map(|id| world.asset_ref_count(id));
    let bound = |world: &World, e| world.get::<Palette>(e).unwrap().bound.clone();

    let mut world = World::new();
    let e = world.spawn();
    world.insert(
        e,
        Palette {
            assets: vec![a],
            ..Default::default()
        },
    );
    resolve(&mut world);
    assert_eq!(counts(&world), [1, 0, 0]);
    assert_eq!(bound(&world, e), vec![a]);

    // A write that adds an entry references it; the one already there is
    // neither released nor bound again.
    world.get_mut::<Palette>(e).unwrap().assets.push(b);
    assert_eq!(counts(&world), [1, 1, 0]);
    resolve(&mut world);
    assert_eq!(bound(&world, e), vec![a, b]);
    assert_counts_agree(&world);

    // The same id twice is two references (the new one binds, as any new
    // reference to a resolved asset does).
    world.get_mut::<Palette>(e).unwrap().assets.push(b);
    assert_eq!(counts(&world), [1, 2, 0]);
    resolve(&mut world);
    assert_eq!(bound(&world, e), vec![a, b, b]);

    // Dropping entries releases them and binds nothing.
    world
        .get_mut::<Palette>(e)
        .unwrap()
        .assets
        .retain(|id| *id == b);
    assert_eq!(counts(&world), [0, 2, 0]);
    resolve(&mut world);
    assert_eq!(bound(&world, e), vec![a, b, b], "nothing new to bind");

    // Replacing the value whole with a different-length list counts each
    // entry once, and (as for any whole replacement) binds every asset it
    // names, since a new value carries none of the bound data.
    world.insert(
        e,
        Palette {
            assets: vec![b, c, a],
            bound: Vec::new(),
        },
    );
    assert_eq!(counts(&world), [1, 1, 1]);
    resolve(&mut world);
    let mut rebound = bound(&world, e);
    rebound.sort_by_key(|id| id.0);
    let mut expected = vec![a, b, c];
    expected.sort_by_key(|id| id.0);
    assert_eq!(rebound, expected);
    assert_counts_agree(&world);

    // Emptied, then removed: nothing is left referenced.
    world.get_mut::<Palette>(e).unwrap().assets.clear();
    assert_eq!(counts(&world), [0, 0, 0]);
    world.get_mut::<Palette>(e).unwrap().assets = vec![c];
    assert!(world.remove::<Palette>(e).is_some());
    assert_eq!(counts(&world), [0, 0, 0]);
    assert_counts_agree(&world);
}

#[test]
fn every_asset_says_whether_it_is_loading_resident_stale_evicted_or_failed() {
    register_loader("t-status", |source| -> Result<AssetPayload, String> {
        match source {
            "status/broken" => Err("no such file".into()),
            _ => Ok(Arc::new(vec![1u32, 2])),
        }
    });
    register_payload_size("t-status", vertex_bytes);
    register_binding::<Mesh>("t-status", bind_mesh);
    let kept = AssetId::declare("t-status", "status/kept");
    let gone = AssetId::declare("t-status", "status/gone");
    let broken = AssetId::declare("t-status", "status/broken");
    let stage = |world: &World, id: AssetId| {
        let statuses = world.asset_statuses();
        statuses.into_iter().find(|status| status.id == id)
    };

    let mut world = World::new();
    assert!(stage(&world, kept).is_none(), "never loaded here");
    let spawn = |world: &mut World, id| {
        let entity = world.spawn();
        world.insert(entity, Mesh::of(id));
        entity
    };
    spawn(&mut world, kept);
    let leaving = spawn(&mut world, gone);
    spawn(&mut world, broken);
    resolve(&mut world);

    let resident = stage(&world, kept).unwrap();
    assert_eq!(resident.stage, AssetStage::Resident);
    assert_eq!(
        (resident.references, resident.bytes, resident.version),
        (1, 8, 1)
    );
    assert_eq!(
        (resident.kind, &*resident.source),
        ("t-status", "status/kept")
    );
    assert!(matches!(
        stage(&world, broken).unwrap().stage,
        AssetStage::Failed(reason) if &*reason == "no such file"
    ));

    world.despawn(leaving);
    assert_eq!(stage(&world, gone).unwrap().stage, AssetStage::Cached);

    world.reload_asset(kept);
    assert_eq!(stage(&world, kept).unwrap().stage, AssetStage::Stale);
    resolve(&mut world);
    assert_eq!(stage(&world, kept).unwrap().stage, AssetStage::Resident);

    world.evict_unreferenced_assets();
    let evicted = stage(&world, gone).unwrap();
    assert_eq!((evicted.stage, evicted.bytes), (AssetStage::Evicted, 0));

    // A new reference brings it back, and it is listed once.
    spawn(&mut world, gone);
    resolve(&mut world);
    let back: Vec<_> = world
        .asset_statuses()
        .into_iter()
        .filter(|status| status.id == gone)
        .collect();
    assert_eq!(back.len(), 1);
    assert_eq!(back[0].stage, AssetStage::Resident);
}
