use proc_macro::TokenStream;
use syn::{parse_macro_input, DeriveInput, ItemImpl};

mod cell;
#[cfg(feature = "reflection")]
mod component_methods;
mod gpu;
mod replicate;
mod scene_store;
mod subsystem;
mod ty_shape;
mod var_len;

/// Derive `HasTypeToken`, `Pod`, `SceneColumnSet`, and `GpuColumnSet` for a
/// SceneDB component struct.
///
/// # Attributes
///
/// - `#[gpu]` — mark a field as GPU-mirrored (no effect when
///   `pulsar_scenedb` is built without its `gpu` feature).
/// - `#[gpu(mirror = Once)]` — GPU-mirrored field uploaded once at registration.
/// - `#[gpu(mirror = DirtyTracked)]` — GPU-mirrored field synced every frame
///   (default for bare `#[gpu]`).
/// - `#[scene_store(collect_handles = path)]` (on the struct) — references
///   the type's fields do not spell as `HandleId`/`AssetId` fields (one per
///   entry of a list, an id derived from a path): `path` is a
///   `fn(&Self, &mut Vec<HandleId>)` the generated handle collector calls
///   after the fields.
#[proc_macro_derive(SceneStore, attributes(gpu, scene_store))]
pub fn derive_scene_store(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    scene_store::expand(input)
        .unwrap_or_else(|err| err.to_compile_error().into())
        .into()
}

/// Derive a `register_replication` method that builds a
/// [`ReplicationSchema`](pulsar_scenedb::ReplicationSchema) from
/// `#[replicate(encoding = ..., condition = ...)]` field attributes.
///
/// Each annotated field is registered with a real accessor into that named
/// field (not the whole struct), so replicated updates are byte-accurate
/// per field — the field's own type must implement
/// [`Replicable`](pulsar_scenedb::Replicable) (every `Pod` type already
/// does; `String`/`Vec<T>`/`Option<T>` work out of the box too). The struct
/// itself must also implement `Default` — used to fill a placeholder row
/// when an entity is spawned before its real field values arrive.
///
/// # Example
///
/// ```ignore
/// #[derive(Replicate, Default)]
/// struct Health {
///     #[replicate(encoding = Quantized, step = 0.1, condition = SimulatedOnly)]
///     value: f32,
/// }
///
/// let mut registry = ReplicationRegistry::new();
/// Health::register_replication(&mut registry);
/// ```
#[proc_macro_derive(Replicate, attributes(replicate))]
pub fn derive_replicate(input: TokenStream) -> TokenStream {
    let input = parse_macro_input!(input as DeriveInput);
    replicate::expand(input)
        .unwrap_or_else(|err| err.to_compile_error().into())
        .into()
}

/// Mark an `impl Foo { .. }` block as a SceneDB subsystem, registering every
/// `#[subsystem_method]`-marked method into Pulsar's reflection database
/// (`pulsar_reflection::DYN_METHOD_REGISTRY`) at link time via
/// `inventory::submit!`.
///
/// `name = "..."` sets the registry key subsystems are dispatched under
/// (via [`pulsar_scenedb::SubsystemRegistry::dispatch`] /
/// [`pulsar_scenedb::SceneDb::dispatch`]); defaults to the type's name.
///
/// # Example
///
/// ```ignore
/// #[scenedb_subsystem(name = "physics")]
/// impl PhysicsSubsystem {
///     #[subsystem_method]
///     pub fn apply_impulse(&mut self, entity: Handle, impulse: [f32; 3]) {
///         // ...
///     }
/// }
/// ```
#[proc_macro_attribute]
pub fn scenedb_subsystem(attr: TokenStream, item: TokenStream) -> TokenStream {
    let impl_block = parse_macro_input!(item as ItemImpl);
    subsystem::expand(attr.into(), impl_block)
        .unwrap_or_else(|err| err.to_compile_error())
        .into()
}

/// Marks a method inside a `#[scenedb_subsystem]` impl block as
/// dynamically dispatchable by name. A real (identity) attribute macro —
/// not a bare marker `#[scenedb_subsystem]` has to strip — so it's valid
/// syntax on its own even before `#[scenedb_subsystem]` processes it.
///
/// `#[subsystem_method(category = "...")]` optionally sets a display
/// category, mirroring `engine_class_derive`'s `#[method(...)]`.
#[proc_macro_attribute]
pub fn subsystem_method(_attr: TokenStream, item: TokenStream) -> TokenStream {
    item
}

/// Register methods callable on a component from scripts and tools.
///
/// On an inherent impl block of a component type, registers:
///
/// - methods marked `#[reflect_method(...)]` (`&self` / `&mut self` /
///   associated fns), exactly as `pulsar_reflection`'s `#[reflect_methods]`;
/// - methods marked `#[world_method(...)]`, whose first two parameters are
///   the world (`&mut World` or `&World`) and the entity. They are called
///   with the entity whose component the script refers to, and can reach
///   anything else in the world.
///
/// Both markers take the same options: `pure`, `side_effect_free`,
/// `deterministic`, `name = "..."` and free-form `key = "value"` pairs.
///
/// ```ignore
/// #[pulsar_scenedb::component_methods]
/// impl Health {
///     #[reflect_method(pure)]
///     pub fn current(&self) -> f32 { self.value }
///
///     #[world_method]
///     pub fn transfer(world: &mut World, entity: Entity, to: Entity, amount: f32) { .. }
/// }
/// ```
#[cfg(feature = "reflection")]
#[proc_macro_attribute]
pub fn component_methods(attr: TokenStream, item: TokenStream) -> TokenStream {
    let impl_block = parse_macro_input!(item as ItemImpl);
    component_methods::expand(attr.into(), impl_block)
        .unwrap_or_else(|err| err.to_compile_error())
        .into()
}
