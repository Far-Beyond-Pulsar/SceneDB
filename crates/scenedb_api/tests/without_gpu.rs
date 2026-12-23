//! A component with `#[gpu]` fields is a plain component where SceneDB has no
//! GPU mirror, and its crate needs no feature of its own to say so.

#![cfg(feature = "reflection")]

extern crate scenedb_api as pulsar_scenedb;

use pulsar_scenedb::{Component, SceneStore, World};

#[derive(Clone, Copy, Debug, PartialEq, SceneStore)]
#[gpu(layout = packed, buffer = "without_gpu_rows")]
#[repr(C)]
struct Row {
    #[gpu]
    position: [f32; 3],
    #[gpu]
    kind: u32,
}

#[derive(Clone, Debug, PartialEq, SceneStore)]
struct Many {
    #[gpu]
    weights: Vec<f32>,
}

fn round_trip<T: Component + Clone + PartialEq + std::fmt::Debug>(value: T) {
    let mut world = World::new();
    let entity = world.spawn();
    world.insert(entity, value.clone());
    assert_eq!(world.get::<T>(entity), Some(&value));
}

#[test]
fn components_with_gpu_fields_are_stored() {
    round_trip(Row { position: [1.0, 2.0, 3.0], kind: 7 });
    round_trip(Many { weights: vec![0.25, 0.75] });
}
