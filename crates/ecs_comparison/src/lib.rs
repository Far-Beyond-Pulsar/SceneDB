//! Speed comparisons of SceneDB with other ECS crates. There is no library code: see `benches/` and
//! `examples/`.
//!
//! ```text
//! cargo bench -p ecs_comparison --bench vs_bevy_ecs
//! cargo run --release -p ecs_comparison --example bulk_compare
//! cargo run --release -p ecs_comparison --example shared_hammer
//! ```
