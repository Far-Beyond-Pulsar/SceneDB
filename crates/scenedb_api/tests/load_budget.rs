//! The budget of the loads in flight: a level that names many large assets
//! takes what it keeps plus the budget, not all of them at once. The budget is
//! the process's, so everything is in one test.

extern crate scenedb_api as pulsar_scenedb;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use pulsar_scenedb::{
    load_budget_use, register_asset_extent, register_binding, register_load_cost, register_loader,
    set_load_budget, AssetId, AssetPayload, AssetView, Entity, SceneStore, World,
};

const MIB: u64 = 1 << 20;

#[derive(Clone, Copy, Debug, SceneStore)]
struct Thing {
    asset: AssetId,
    bound: u32,
}

fn bind(thing: &mut Thing, _: &AssetView) {
    thing.bound += 1;
}

fn spawn(world: &mut World, kind: &'static str, sources: &[String]) -> Vec<Entity> {
    sources
        .iter()
        .map(|source| {
            let entity = world.spawn();
            let asset = AssetId::declare(kind, source);
            world.insert(entity, Thing { asset, bound: 0 });
            entity
        })
        .collect()
}

fn settle(world: &mut World) {
    assert!(world.resolve_assets_blocking(Duration::from_secs(20)));
}

#[test]
fn loads_in_flight_stay_within_the_budget() {
    static NOW: AtomicU64 = AtomicU64::new(0);
    static MOST: AtomicU64 = AtomicU64::new(0);
    static ORDER: Mutex<Vec<String>> = Mutex::new(Vec::new());
    // The source names its megabytes: "<name> <size>".
    fn cost(source: &str, _: u8) -> u64 {
        source.split(' ').nth(1).unwrap().parse::<u64>().unwrap() * MIB
    }
    register_load_cost("l-large", cost);
    register_loader("l-large", |source| {
        let now = NOW.fetch_add(cost(source, 0), Ordering::SeqCst) + cost(source, 0);
        MOST.fetch_max(now, Ordering::SeqCst);
        ORDER.lock().unwrap().push(source.to_owned());
        std::thread::sleep(Duration::from_millis(5));
        NOW.fetch_sub(cost(source, 0), Ordering::SeqCst);
        Ok(Arc::new(1u32) as AssetPayload)
    });
    register_binding::<Thing>("l-large", bind);
    set_load_budget(Some(100 * MIB));

    // Twenty of 40 MiB: two at a time.
    let mut world = World::new();
    let sources: Vec<String> = (0..20).map(|at| format!("a{at} 40")).collect();
    let entities = spawn(&mut world, "l-large", &sources);
    settle(&mut world);
    assert!(entities
        .iter()
        .all(|e| world.get::<Thing>(*e).unwrap().bound == 1));
    assert!(MOST.load(Ordering::SeqCst) <= 80 * MIB, "{MOST:?}");
    let after = load_budget_use();
    assert_eq!((after.in_flight, after.waiting), (0, 0), "all given back");
    assert!(after.peak <= 80 * MIB);

    // One larger than the budget loads, alone.
    MOST.store(0, Ordering::SeqCst);
    let sources: Vec<String> = ["b0 30", "b1 400", "b2 30"].map(str::to_owned).into();
    spawn(&mut world, "l-large", &sources);
    settle(&mut world);
    assert_eq!(MOST.load(Ordering::SeqCst), 400 * MIB);
    assert_eq!(load_budget_use().largest, 400 * MIB);

    // Small ones neither wait nor count.
    let peak = load_budget_use().peak;
    spawn(&mut world, "l-large", &["c0 0".to_owned()]);
    settle(&mut world);
    assert_eq!(load_budget_use().peak, peak);

    // A world that goes gives back what its loads hold.
    let mut leaving = World::new();
    let sources: Vec<String> = (0..6).map(|at| format!("d{at} 60")).collect();
    spawn(&mut leaving, "l-large", &sources);
    leaving.pump_assets();
    drop(leaving);
    let wait = std::time::Instant::now();
    while load_budget_use().in_flight > 0 || load_budget_use().waiting > 0 {
        assert!(wait.elapsed() < Duration::from_secs(10));
        std::thread::sleep(Duration::from_millis(1));
    }

    // Of two equally near, the larger one first.
    set_load_budget(Some(10 * MIB));
    register_asset_extent("l-large", |id| {
        let (_, source) = id.source()?;
        source.ends_with(" 9").then_some(50.0)
    });
    world.set_asset_priority(Some(|_: &World, _: Entity| Some(10.0)));
    world.set_max_loads_in_flight(1);
    ORDER.lock().unwrap().clear();
    let sources: Vec<String> = ["e0 8", "e1 8", "e2 9", "e3 8"].map(str::to_owned).into();
    spawn(&mut world, "l-large", &sources);
    settle(&mut world);
    // Loads the dropped world had queued may still run beside these.
    let order = ORDER.lock().unwrap();
    assert_eq!(order.iter().find(|s| s.starts_with('e')).map(String::as_str), Some("e2 9"));
    drop(order);
    set_load_budget(None);
}
