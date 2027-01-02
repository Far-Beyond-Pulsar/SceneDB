//! Asset references, owned by the world (SceneDB#84).
//!
//! A component names an asset with an [`AssetId`] field: a stable identity
//! for the asset's *source* (a kind and a source string, such as a mesh path),
//! not for its content. The world resolves every asset its components
//! reference, with no caller-side loading:
//!
//! - **Declaring** an id ([`AssetId::declare`]) records which kind and source
//!   it names, process-wide, so any world can resolve it.
//! - **Writing** a component that references a declared id (insert,
//!   overwrite, `get_mut`) marks the id in the world, through the same
//!   reference counting [`crate::handle_ledger`] does for content handles. The
//!   derive treats an `AssetId` field exactly like a `HandleId` field.
//! - **[`World::pump_assets`]** starts loads for referenced ids the world has
//!   not resolved, off the write path (one of a fixed set of worker threads
//!   runs the kind's loader; more loads than workers wait their turn), and
//!   applies finished loads: each records the payload and its
//!   state and *binds* every component that references the id. A binding
//!   ([`register_binding`]) is a kind's way to derive component data from the
//!   payload (a mesh component's geometry, say), written through `get_mut`
//!   so GPU mirrors, change tracking and journals see it like any write.
//! - A load result is **generation-checked**: a request carries a token, and
//!   a reload or a newer request for the same id makes older results stale,
//!   so they are dropped. Bindings look up the *current* references when
//!   they run, so a component that was removed, or that now names another
//!   asset, is never bound to a result it no longer asked for.
//! - **Reload** ([`World::reload_asset`], [`World::asset_source_changed`])
//!   bumps the asset's content version and rebinds every dependent when the
//!   new data arrives. No editor subscription is needed for this.
//! - The world keeps each asset's payload (its CPU data) while components
//!   reference it, so a rebuild has something to rebuild from. Payloads no
//!   component references any more stay cached, up to a byte budget
//!   ([`World::set_asset_cache_budget`]): past it, [`World::pump_assets`]
//!   drops the ones referenced longest ago. A kind reports its payloads'
//!   size with [`register_payload_size`]; payloads of a kind that does not
//!   are never evicted by the budget. [`World::evict_unreferenced_assets`]
//!   drops them all.
//!
//! # Assets that need assets
//!
//! A kind registered with [`register_composer`] says which other assets a
//! loaded payload needs (a material its textures). The world counts those as
//! references for as long as it keeps the payload, loads them like any other
//! asset (tiers, priority, sharing: an asset needed by two others is loaded
//! once), and, once each has loaded or failed, runs the kind's *compose* step
//! on a loader thread to make the payload its components are bound to. It
//! composes again whenever one of them changes (a finer tier, a reload), so
//! an asset is as sharp as what it needs, and shows its coarsest form first.
//! No loader reads another asset itself.
//!
//! # Release
//!
//! An asset is *in use* while a component references it or an asset in use
//! needs it. A payload the cache keeps does not count. Once an asset this
//! world had references to has been out of use for
//! [`World::set_asset_release_delay`] pumps, the GPU textures the world's
//! store holds for it are given back ([`crate::gpu::shared_textures`]), and
//! so are those of whatever only it needed. The delay keeps a component that
//! is rewritten, or a level that is switched, from freeing and uploading the
//! same textures. Whoever keeps a slot must therefore reference the asset it
//! came from.
//!
//! # Budgets, priority and quality tiers
//!
//! [`World::pump_assets`] does all of its work in one call. A frame thread
//! calls [`World::pump_assets_within`] with an [`AssetBudget`] instead: at most
//! that many finished loads are applied, and that many assets bound, per call
//! (or until the time budget is spent); the rest wait in the world and
//! [`AssetPumpReport::pending`] says how many. Loads are not all started at
//! once: at most [`World::set_max_loads_in_flight`] run, chosen nearest first
//! by the score [`World::set_asset_priority`]'s function gives the entities
//! that reference the asset (lower is sooner). A kind registered with
//! [`register_tiered_loader`] loads coarse first: each finished tier is bound
//! (a component sees [`AssetView::tier`] and [`AssetView::complete`]) and the
//! next tier is requested, after every first-tier load, again nearest first.
//!
//! How many loads run says nothing of their size. A kind that registers
//! [`register_load_cost`] is held to a budget in bytes too, one for the
//! process ([`set_load_budget`]): a level that names hundreds of large assets
//! takes what it keeps plus the budget, not all their files at once. A kind that
//! registers [`register_asset_extent`] loads by size on screen, not by distance
//! alone.
//!
//! Loaders and bindings are registered process-wide, once, by the crate that
//! defines the asset kind; every world uses them.
//!
//! # Readiness
//!
//! [`World::asset_state`] answers whether an asset is unresolved, loading,
//! ready or failed. A binding runs for ready and failed results alike, so a
//! component can show that its asset is missing or corrupt.

#![allow(unused_imports)]
use std::any::Any;
use std::collections::HashMap;
use std::collections::HashSet;
use std::sync::mpsc::channel;
use std::sync::mpsc::Receiver;
use std::sync::mpsc::Sender;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::RwLock;
use std::time::Duration;
use std::time::Instant;
use crate::component::component_id;
use crate::component::Component;
use crate::component::ComponentId;
use crate::entity::Entity;
use crate::handle_ledger::HandleId;
use crate::World;

/// A stable identity for an asset source: what a component stores to
/// reference an asset. `repr(C)` `Pod` newtype over `u128`, like
/// [`HandleId`]; [`Self::ZERO`] means "no asset".
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default, PartialOrd, Ord)]
pub struct AssetId(pub u128);

// SAFETY: one `u128`, so all-zero bytes are a value; `Copy`, no `Drop`.
unsafe impl crate::page::Pod for AssetId {}

impl AssetId {
    /// The "no asset" sentinel.
    pub const ZERO: AssetId = AssetId(0);

    /// Whether this is the "no asset" sentinel.
    #[inline]
    pub fn is_zero(self) -> bool {
        self.0 == 0
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct AssetIdAssetsFns via (crate::boundary::api().assets_assetid);
    impl AssetId {
        /// The id of `source` as an asset of `kind`. Deterministic across runs
        /// and processes (a fixed 128-bit FNV-1a over both strings), so it can be
        /// persisted. An empty `source` is [`Self::ZERO`].
        pub fn of(kind: &str, source: &str) -> AssetId;
        /// [`Self::of`], recording which kind and source the id names so every
        /// world can resolve it. Idempotent.
        pub fn declare(kind: &'static str, source: &str) -> AssetId;
        /// The kind and source a declared id names.
        pub fn source(self) -> Option<(&'static str, Arc<str>)>;
        /// The same bits as a [`HandleId`], under which the world counts
        /// references to this asset.
        pub fn handle(self) -> HandleId;
    }
}

/// Where an asset stands in a world.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AssetState {
    /// Referenced, not yet requested (the next [`World::pump_assets`] starts
    /// it), or not referenced at all.
    Unresolved,
    /// A load is in flight.
    Loading,
    /// Loaded; the payload is available.
    Ready,
    /// The last load failed, with the loader's message. A reload retries.
    Failed(Arc<str>),
}

/// What a world holds of an asset, as a person would ask about it
/// ([`World::asset_statuses`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AssetStage {
    /// Named, and not being loaded yet.
    Waiting,
    /// A load is in flight and there is no data yet.
    Loading,
    /// The data is here and something uses it.
    Resident,
    /// The data is here and nothing uses it: the next thing to be dropped.
    Cached,
    /// The data here is being replaced: a reload is waiting or in flight.
    Stale,
    /// The data was dropped. A new reference loads it again.
    Evicted,
    /// The last load failed, with the loader's message.
    Failed(Arc<str>),
}

/// One asset a world knows of ([`World::asset_statuses`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AssetStatus {
    pub id: AssetId,
    pub kind: &'static str,
    pub source: Arc<str>,
    pub stage: AssetStage,
    /// How many component fields name it.
    pub references: i64,
    /// The data's size, when its kind reports one.
    pub bytes: usize,
    /// How many times it has finished (re)loading.
    pub version: u64,
}

/// An asset in use that could not be loaded ([`World::failed_assets`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FailedAsset {
    pub id: AssetId,
    pub kind: &'static str,
    pub source: Arc<str>,
    /// The loader's message.
    pub reason: Arc<str>,
}

/// A loaded asset's data, shared by every component that references it.
pub type AssetPayload = Arc<dyn Any + Send + Sync>;

/// What a binding sees of an asset.
pub struct AssetView<'a> {
    pub id: AssetId,
    pub kind: &'static str,
    pub source: &'a str,
    pub state: &'a AssetState,
    /// Bumped by every completed (re)load: a component can store it to skip
    /// binding the same content twice.
    pub version: u64,
    /// The tier of the payload (0 = coarsest; see [`register_tiered_loader`]).
    pub tier: u8,
    /// Whether the payload is the finest tier: no upgrade is coming.
    pub complete: bool,
    #[doc(hidden)] pub payload: Option<&'a AssetPayload>,
}

impl AssetView<'_> {
    /// The payload as `T`, when the asset is ready and the kind's loader
    /// produced a `T`.
    pub fn payload<T: Any + Send + Sync>(&self) -> Option<Arc<T>> {
        self.payload
            .cloned()
            .and_then(|payload| payload.downcast::<T>().ok())
    }
}

/// One tier of an asset, as a tiered loader returns it.
pub struct TierLoad {
    pub payload: AssetPayload,
    /// No finer tier exists: the asset is complete.
    pub last: bool,
}

/// Loads one tier of an asset of a kind from its source: runs on a worker
/// thread. Tier 0 is the coarsest; the world asks for tier N+1 after tier N
/// finished with `last == false`.
pub type TieredLoadFn = Arc<dyn Fn(&str, u8) -> Result<TierLoad, String> + Send + Sync>;

/// Register the loader for `kind`, replacing any earlier one. The asset is
/// loaded at full quality in one step.
pub fn register_loader(
    kind: &'static str,
    load: impl Fn(&str) -> Result<AssetPayload, String> + Send + Sync + 'static,
) {
    register_tiered_loader(kind, move |source, _| {
        load(source).map(|payload| TierLoad {
            payload,
            last: true,
        })
    });
}

/// Register a loader that produces `kind`'s assets coarse first (low mips, a
/// reduced mesh): the world binds each tier as it arrives and requests the
/// next one while the asset stays referenced. Replaces any earlier loader.
pub fn register_tiered_loader(
    kind: &'static str,
    load: impl Fn(&str, u8) -> Result<TierLoad, String> + Send + Sync + 'static,
) {
    loaders()
        .write()
        .expect("asset loaders poisoned")
        .insert(kind, Arc::new(load));
}

/// How many bytes a loaded payload holds, for the cache budget.
pub type SizeFn = fn(&AssetPayload) -> usize;

/// How many bytes loading a source (at a tier) takes at its height, beyond
/// what the loaded asset keeps. Runs on a loader thread; it may read a header,
/// not the asset.
pub type LoadCostFn = fn(&str, u8) -> u64;

/// The radius of what an asset shows, in metres, when it is known: asked under
/// the world's lock, so it must not read a file.
pub type ExtentFn = fn(AssetId) -> Option<f32>;

/// What a load holds of the budget ([`set_load_budget`]); given back when
/// dropped.
#[doc(hidden)] pub type LoadLease = Box<dyn Any + Send + Sync>;

/// What the loads in flight take of their budget ([`load_budget_use`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LoadBudgetUse {
    /// The budget, bytes.
    pub limit: u64,
    /// What the loads that run, or whose result is not bound yet, take.
    pub in_flight: u64,
    /// The most that was in flight at once.
    pub peak: u64,
    /// The largest single load since the budget was set: one past it runs alone.
    pub largest: u64,
    /// Loads waiting for the budget.
    pub waiting: usize,
}

/// Register what loads of `kind` take while they run, replacing any earlier
/// one: they are held to the budget of the loads in flight
/// ([`set_load_budget`]). Loads of other kinds are not counted.
pub fn register_load_cost(kind: &'static str, cost: LoadCostFn) {
    registries()
        .load_costs
        .write()
        .expect("asset load costs poisoned")
        .insert(kind, cost);
}

/// Register how large the assets of `kind` are, replacing any earlier one: a
/// load's score is divided by it, so of two assets equally far away the larger
/// loads first. An asset of no known extent counts as 1 m.
pub fn register_asset_extent(kind: &'static str, extent: ExtentFn) {
    registries()
        .extents
        .write()
        .expect("asset extents poisoned")
        .insert(kind, extent);
}

/// Register how components of type `T` take in assets of `kind`, replacing
/// an earlier registration for the same kind and component: `bind`
/// runs, through `get_mut`, on every `T` whose `AssetId` fields name an
/// asset of `kind` when that asset finishes loading (ready or failed), and
/// when a `T` starts referencing an asset that is already resolved. `bind`
/// receives the asset it is bound to; with several `AssetId` fields of the
/// same kind, it decides which field the asset belongs to.
///
/// `T` must have at least one `AssetId` field (`#[derive(SceneStore)]`
/// counts it); otherwise its references are invisible and it is never bound.
pub fn register_binding<T: Component>(kind: &'static str, bind: fn(&mut T, &AssetView)) {
    let binding = Binding {
        component: component_id::<T>,
        apply: Arc::new(move |world: &mut World, entity: Entity, view: &AssetView| {
            if let Some(mut component) = world.get_mut::<T>(entity) {
                bind(&mut component, view);
            }
        }),
    };
    let mut bindings = bindings().write().expect("asset bindings poisoned");
    let kind_bindings = bindings.entry(kind).or_default();
    // Each statically linked copy of the defining crate registers its own; the
    // component id is shared, so the last one replaces the others.
    let component = component_id::<T>();
    kind_bindings.retain(|existing| (existing.component)() != component);
    kind_bindings.push(binding);
}

/// One of the assets a payload needs, as its compose step sees it.
#[derive(Clone)]
pub struct AssetDependency {
    pub id: AssetId,
    /// [`AssetState::Ready`] or [`AssetState::Failed`].
    pub state: AssetState,
    /// Its content version: it changes with every tier and reload, so what
    /// is made from this asset alone can be told apart by it.
    pub version: u64,
    /// The tier of the payload, and whether it is the finest.
    pub tier: u8,
    pub complete: bool,
    #[doc(hidden)] pub payload: Option<AssetPayload>,
}

impl AssetDependency {
    /// The payload as `T`, when the asset is ready.
    pub fn payload<T: Any + Send + Sync>(&self) -> Option<Arc<T>> {
        self.payload
            .clone()
            .and_then(|payload| payload.downcast::<T>().ok())
    }
}

#[doc(hidden)] pub type DependenciesFn = Arc<dyn Fn(&AssetPayload) -> Vec<AssetId> + Send + Sync>;

#[doc(hidden)] pub type ComposeFn =
    Arc<dyn Fn(&AssetPayload, &[AssetDependency]) -> Result<AssetPayload, String> + Send + Sync>;

#[derive(Clone)]
#[doc(hidden)] pub struct Composer {
    #[doc(hidden)] pub dependencies: DependenciesFn,
    #[doc(hidden)] pub compose: ComposeFn,
}

/// Register how `kind`'s assets are made from other assets, replacing any
/// earlier registration. `dependencies` names what the payload the loader
/// made needs, by declared ids ([`AssetId::declare`]). `compose` makes the
/// payload components are bound to from the loader's and the dependencies,
/// in the order `dependencies` named them; it runs on a loader thread, so it
/// is where to prepare whatever the frame thread will need of them. An asset
/// that needs itself, directly or not, fails.
pub fn register_composer(
    kind: &'static str,
    dependencies: impl Fn(&AssetPayload) -> Vec<AssetId> + Send + Sync + 'static,
    compose: impl Fn(&AssetPayload, &[AssetDependency]) -> Result<AssetPayload, String>
        + Send
        + Sync
        + 'static,
) {
    registries()
        .composers
        .write()
        .expect("asset composers poisoned")
        .insert(
            kind,
            Composer {
                dependencies: Arc::new(dependencies),
                compose: Arc::new(compose),
            },
        );
}

#[doc(hidden)] pub struct Declared {
    #[doc(hidden)] pub kind: &'static str,
    #[doc(hidden)] pub source: Arc<str>,
}

#[doc(hidden)] pub type ApplyFn = Arc<dyn Fn(&mut World, Entity, &AssetView) + Send + Sync>;

#[derive(Clone)]
#[doc(hidden)] pub struct Binding {
    #[doc(hidden)] pub component: fn() -> ComponentId,
    #[doc(hidden)] pub apply: ApplyFn,
}

/// The declared sources, loaders and bindings: process-wide, and shared by
/// every copy of this crate through [`crate::runtime`], so an asset a
/// plugin declares, or a loader it registers, serves the editor's worlds.
/// (A payload crosses copies as `dyn Any`: [`AssetView::payload`] finds it
/// only from the copy whose `T` the loader built.)
#[derive(Default)]
#[doc(hidden)] pub struct AssetRegistries {
    #[doc(hidden)] pub sources: RwLock<HashMap<AssetId, Declared>>,
    #[doc(hidden)] pub loaders: RwLock<HashMap<&'static str, TieredLoadFn>>,
    #[doc(hidden)] pub bindings: RwLock<HashMap<&'static str, Vec<Binding>>>,
    #[doc(hidden)] pub sizes: RwLock<HashMap<&'static str, SizeFn>>,
    #[doc(hidden)] pub load_costs: RwLock<HashMap<&'static str, LoadCostFn>>,
    #[doc(hidden)] pub extents: RwLock<HashMap<&'static str, ExtentFn>>,
    #[doc(hidden)] pub composers: RwLock<HashMap<&'static str, Composer>>,
    /// The residency cache (see [`crate::residency`]).
    #[doc(hidden)] pub residency: Mutex<crate::residency::State>,
    /// The derived-data cache (see [`crate::derived`]).
    #[doc(hidden)] pub derived: Mutex<crate::derived::State>,
    /// Var-len pools every store on one device shares (see
    /// [`crate::gpu::shared_pool`]).
    #[cfg(feature = "gpu")]
    #[doc(hidden)] pub shared_pools: Mutex<crate::gpu::shared_pool::Table>,
    /// Who is told of a buffer that growth replaced (see
    /// [`crate::gpu::on_buffer_replaced`]).
    #[cfg(feature = "gpu")]
    #[doc(hidden)] pub replaced_buffer_hooks: Mutex<Vec<crate::gpu::ReplacedHook>>,
    /// GPU textures made from assets (see [`crate::gpu::shared_textures`]).
    #[cfg(feature = "gpu")]
    #[doc(hidden)] pub textures: Mutex<crate::gpu::shared_textures::Table>,
}

#[doc(hidden)] pub struct Entry {
    #[doc(hidden)] pub kind: &'static str,
    #[doc(hidden)] pub source: Arc<str>,
    #[doc(hidden)] pub state: AssetState,
    #[doc(hidden)] pub version: u64,
    /// The request a completion must carry to be applied.
    #[doc(hidden)] pub token: u64,
    #[doc(hidden)] pub payload: Option<AssetPayload>,
    /// The payload's size, when its kind reports one.
    #[doc(hidden)] pub bytes: usize,
    /// The last pump that saw a component reference it.
    #[doc(hidden)] pub last_used: u64,
    /// The tier `payload` holds.
    #[doc(hidden)] pub tier: u8,
    /// `payload` is the finest tier.
    #[doc(hidden)] pub complete: bool,
    /// A finer tier is loading while the coarser payload stays bound.
    #[doc(hidden)] pub upgrading: bool,
    /// What the payload is made from, for a kind with a composer.
    #[doc(hidden)] pub composed: Option<Composed>,
}

/// The loader's half of a composed asset.
#[doc(hidden)] pub struct Composed {
    /// What the loader made.
    #[doc(hidden)] pub raw: AssetPayload,
    #[doc(hidden)] pub raw_tier: u8,
    #[doc(hidden)] pub raw_complete: bool,
    /// What it needs, each held as a reference in this world.
    #[doc(hidden)] pub needs: Vec<AssetId>,
    /// The compose a completion must carry to be applied.
    #[doc(hidden)] pub token: u64,
    #[doc(hidden)] pub composing: bool,
    /// Something it needs changed while it was composing.
    #[doc(hidden)] pub again: bool,
}

#[doc(hidden)] pub struct Completion {
    #[doc(hidden)] pub id: AssetId,
    #[doc(hidden)] pub token: u64,
    #[doc(hidden)] pub tier: u8,
    /// The result of a compose step, not of the loader.
    #[doc(hidden)] pub composed: bool,
    #[doc(hidden)] pub result: Result<TierLoad, String>,
    /// What the load holds of the budget, until its result is on the GPU.
    #[doc(hidden)] pub lease: Option<LoadLease>,
}

/// A load whose result was applied, and what it still holds of the budget.
#[doc(hidden)] pub struct Landing {
    #[doc(hidden)] pub id: AssetId,
    #[doc(hidden)] pub lease: LoadLease,
    /// The first pump that found it bound: a frame later it is uploaded.
    #[doc(hidden)] pub bound_at: Option<u64>,
}

/// How an entity ranks for loading: lower loads sooner (a camera distance,
/// say). `None` ranks last.
pub type AssetPriorityFn = Arc<dyn Fn(&World, Entity) -> Option<f32> + Send + Sync>;

/// Where the viewer is and what it sees, for ranking loads and uploads
/// ([`World::set_asset_viewer`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AssetViewer {
    /// The eye, world space.
    pub eye: [f64; 3],
    /// The unit direction the viewer looks along.
    pub forward: [f32; 3],
    /// Tangent of the half field of view across and up the frame: the cone
    /// that holds the frustum has the half angle `atan(hypot(x, y))`.
    pub tan_half_fov: [f32; 2],
}

/// The default [`World::set_asset_release_delay`], pumps.
pub const DEFAULT_ASSET_RELEASE_DELAY: u64 = 120;

/// What one [`World::pump_assets_within`] call may spend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AssetBudget {
    /// Finished loads applied, and assets bound, per call. A call always
    /// makes progress, so a budget of 0 behaves as 1.
    pub max_assets: usize,
    /// Wall time after which the call stops taking more work, checked
    /// between assets (one asset's dependents are bound together).
    pub time: Option<Duration>,
}

impl AssetBudget {
    /// No limit: [`World::pump_assets`].
    pub const UNLIMITED: AssetBudget = AssetBudget {
        max_assets: usize::MAX,
        time: None,
    };

    /// A frame thread's share: 8 assets or 2 ms.
    pub const FRAME: AssetBudget = AssetBudget {
        max_assets: 8,
        time: Some(Duration::from_millis(2)),
    };
}

/// The entities of one asset's binding that are still to be bound (the last
/// first, so `pop` takes the next). One that no longer names the asset when its
/// turn comes is passed over.
#[doc(hidden)] pub struct PartialBind {
    #[doc(hidden)] pub id: AssetId,
    #[doc(hidden)] pub kind: &'static str,
    #[doc(hidden)] pub binding: Binding,
    #[doc(hidden)] pub entities: Vec<Entity>,
}

/// A world's assets: the [`AssetState`], version and payload of every asset
/// it has resolved, and its in-flight loads.
#[doc(hidden)] pub struct AssetTable {
    #[doc(hidden)] pub entries: HashMap<AssetId, Entry>,
    /// Ids whose entry was dropped, so that they can be told from ones never
    /// loaded.
    #[doc(hidden)] pub dropped: HashSet<AssetId>,
    #[doc(hidden)] pub next_token: u64,
    #[doc(hidden)] pub sender: Sender<Completion>,
    #[doc(hidden)] pub receiver: Mutex<Receiver<Completion>>,
    /// Ids to (re)load at the next pump.
    #[doc(hidden)] pub requested: HashSet<AssetId>,
    /// Loads started whose completion has not been received yet (stale ones
    /// included).
    #[doc(hidden)] pub outstanding: usize,
    /// Pumps run, for [`Entry::last_used`].
    #[doc(hidden)] pub pumps: u64,
    /// Bytes of unreferenced payloads kept cached.
    #[doc(hidden)] pub budget: usize,
    /// Finished loads received but not applied yet (over budget).
    #[doc(hidden)] pub arrived: Vec<Completion>,
    /// Applied loads that still count against the budget of loads in flight.
    #[doc(hidden)] pub landing: Vec<Landing>,
    /// Applied assets whose dependents are not bound yet.
    #[doc(hidden)] pub bind_queue: Vec<AssetId>,
    /// For each asset another needs, the assets that need it.
    #[doc(hidden)] pub needed_by: HashMap<AssetId, HashSet<AssetId>>,
    /// Assets that fell out of use, by the pump that saw it: their GPU forms
    /// are given back [`Self::release_delay`] pumps later if still unused.
    #[doc(hidden)] pub releasing: HashMap<AssetId, u64>,
    #[doc(hidden)] pub release_delay: u64,
    /// Dependents still to be bound to an asset that is here: those that
    /// started naming it since, and those a pump ran out of time before
    /// reaching (one asset shared by thousands of entities is bound over
    /// several frames).
    #[doc(hidden)] pub partial_binds: std::collections::VecDeque<PartialBind>,
    /// Assets whose next tier should load once no first tier waits.
    #[doc(hidden)] pub upgrades: HashSet<AssetId>,
    /// At most this many loads run at once.
    #[doc(hidden)] pub max_in_flight: usize,
    #[doc(hidden)] pub priority: Option<AssetPriorityFn>,
    #[doc(hidden)] pub scores: HashMap<AssetId, f32>,
    #[doc(hidden)] pub scored_at: u64,
    /// Where the viewer is; the priority function reads it.
    #[doc(hidden)] pub focus: [f64; 3],
    /// Which way the viewer looks and how wide it sees, when the host says
    /// ([`World::set_asset_viewer`]); the priority function reads it.
    #[doc(hidden)] pub view: Option<AssetViewer>,
    /// Seconds one asset takes to bind (a moving average): how many a pump
    /// with a time budget binds before it checks the clock again.
    #[doc(hidden)] pub bind_cost: f64,
}

/// The default [`World::set_asset_cache_budget`]: 256 MiB of payloads no
/// component references.
pub const DEFAULT_ASSET_CACHE_BUDGET: usize = 256 << 20;

impl Default for AssetTable {
    fn default() -> Self { <AssetTable>::fwd_default_default() }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct AssetTableDefaultFns via (crate::boundary::api().assets_assettable_default);
    impl AssetTable {
        #[doc(hidden)]
        pub fn fwd_default_default() -> AssetTable;
    }
}

/// What one [`World::pump_assets`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AssetPumpReport {
    /// Loads started.
    pub started: usize,
    /// Loads applied (ready or failed).
    pub completed: usize,
    /// Results dropped because a newer request superseded them.
    pub stale: usize,
    /// Components bound.
    pub bound: usize,
    /// Loads still in flight.
    pub loading: usize,
    /// Unreferenced payloads dropped to stay within the cache budget.
    pub evicted: usize,
    /// GPU texture slots given back for assets out of use.
    pub released: usize,
    /// Work left for later pumps: loads not started, in flight or finished
    /// but not applied, finer tiers not loaded, assets not bound. Zero means
    /// the world is settled.
    pub pending: usize,
}

impl World {
    /// Rank loads by `priority`: it scores an entity that references an asset
    /// (lower loads sooner; a camera distance), and an asset takes the lowest
    /// score of its dependents. Without one, loads start in no set order.
    pub fn set_asset_priority(
        &mut self,
        priority: Option<impl Fn(&World, Entity) -> Option<f32> + Send + Sync + 'static>,
    ) {
        self.assets.priority = priority.map(|f| Arc::new(f) as AssetPriorityFn);
        self.assets.scores.clear();
    }

    /// What [`Self::set_asset_viewer`] set, if the host did.
    pub fn asset_viewer(&self) -> Option<AssetViewer> {
        self.assets.view
    }

    /// The point [`Self::set_asset_focus`] set.
    pub fn asset_focus(&self) -> [f64; 3] {
        self.assets.focus
    }

    /// `id`'s payload as `T`, when ready.
    pub fn asset_payload<T: Any + Send + Sync>(&self, id: AssetId) -> Option<Arc<T>> {
        self.assets
            .entries
            .get(&id)
            .and_then(|entry| entry.payload.clone())
            .and_then(|payload| payload.downcast::<T>().ok())
    }

    /// The budget [`Self::set_asset_cache_budget`] set.
    pub fn asset_cache_budget(&self) -> usize {
        self.assets.budget
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct WorldAssetsFns via (crate::boundary::api().assets_world);
    impl World {
        /// Advance asset resolution without a limit: [`Self::pump_assets_within`]
        /// with [`AssetBudget::UNLIMITED`]. For headless loading and tests; a
        /// frame thread uses the budgeted form.
        pub fn pump_assets(&mut self) -> AssetPumpReport;
        /// Advance asset resolution within `budget`: apply finished loads
        /// (dropping stale ones), start loads for newly referenced or reloaded
        /// assets (nearest first, at most [`Self::set_max_loads_in_flight`] at a
        /// time), and bind the components that reference assets which resolved or
        /// which they started referencing. What the budget leaves undone waits for
        /// the next call; [`AssetPumpReport::pending`] counts it. Cheap when
        /// nothing changed; call it once per frame (or tick).
        pub fn pump_assets_within(&mut self, budget: AssetBudget) -> AssetPumpReport;
        /// At most `max` loads run at once (default twice the loader threads);
        /// the rest wait, nearest first. At least 1.
        pub fn set_max_loads_in_flight(&mut self, max: usize);
        /// Where the viewer is, in world space: what a priority function
        /// ([`Self::set_asset_priority`]) measures distance from. Set it each
        /// frame; requests still waiting are rescored from it periodically.
        pub fn set_asset_focus(&mut self, focus: [f64; 3]);
        /// Where the viewer is and what it sees, in world space: the focus plus
        /// the direction and field of view a priority function ranks by, so what is
        /// in view loads and uploads before what is behind the viewer.
        pub fn set_asset_viewer(&mut self, view: AssetViewer);
        /// Pump until no load is in flight, or `timeout` passes: for headless
        /// loading and tests. Superseded loads still running count as in
        /// flight, so every load started has finished when this returns `true`.
        /// Returns `false` on timeout.
        pub fn resolve_assets_blocking(&mut self, timeout: std::time::Duration) -> bool;
        /// Whether textures staged on the GPU mirror's store are still being
        /// written ([`Self::advance_texture_uploads`]). Cheap, `&self`.
        pub fn texture_uploads_pending(&self) -> bool;
        /// Write staged textures within `budget`, most urgent first (the same
        /// ranking that orders loads: nearest the viewer, [`Self::set_asset_focus`]).
        /// The frame thread's half of a texture upload: the cook ran on a loader,
        /// the copy to the GPU happens here, a few block rows at a time.
        #[cfg(feature = "gpu")]
        pub fn advance_texture_uploads(&mut self, budget: crate::gpu::UploadBudget) -> crate::gpu::UploadReport;
        /// Whether [`Self::pump_assets`] has anything to do: a load in flight,
        /// one requested, or an asset newly referenced. Cheap and `&self`, so a
        /// frame loop can skip taking the world mutably when it is `false`.
        pub fn asset_work_pending(&self) -> bool;
        /// How many pumps an asset stays out of use before its GPU textures are
        /// given back (see the module doc). Defaults to
        /// [`DEFAULT_ASSET_RELEASE_DELAY`].
        pub fn set_asset_release_delay(&mut self, pumps: u64);
        /// Whether a component references `id`, or an asset in use needs it.
        pub fn asset_in_use(&self, id: AssetId) -> bool;
        /// Where `id` stands in this world.
        pub fn asset_state(&self, id: AssetId) -> AssetState;
        /// The assets in use that failed to load, by kind and source. One that
        /// failed because an asset it needs did is left out: that one is
        /// listed. Cheap while nothing failed; no component is read.
        pub fn failed_assets(&self) -> Vec<FailedAsset>;
        /// Every asset this world has loaded or is loading, and those whose
        /// data it dropped, by kind and source. It visits each one, so call
        /// it at a tool's pace, not every frame.
        pub fn asset_statuses(&self) -> Vec<AssetStatus>;
        /// For each of `ids`, the entities with a component that references it
        /// or an asset that needs it, however far. It reads every component
        /// that can hold a reference: call it off the frame thread.
        pub fn asset_users(&self, ids: &[AssetId]) -> Vec<Vec<Entity>>;
        /// How many times `id` has finished (re)loading in this world.
        pub fn asset_version(&self, id: AssetId) -> u64;
        /// How many component fields reference `id`.
        pub fn asset_ref_count(&self, id: AssetId) -> i64;
        /// Load `id` again at the next pump; its dependents are rebound when the
        /// new data arrives. A load already in flight becomes stale.
        pub fn reload_asset(&mut self, id: AssetId);
        /// The source `source` changed: reload every asset this world resolved
        /// from it. Returns how many were queued.
        pub fn asset_source_changed(&mut self, source: &str) -> usize;
        /// Keep at most `bytes` of payloads no component references (see
        /// [`register_payload_size`]); the next [`Self::pump_assets`] that has
        /// work drops the ones referenced longest ago until they fit. Payloads
        /// components reference are never evicted. Defaults to
        /// [`DEFAULT_ASSET_CACHE_BUDGET`].
        pub fn set_asset_cache_budget(&mut self, bytes: usize);
        /// Bytes of cached payloads no component references.
        pub fn unreferenced_asset_bytes(&self) -> usize;
        /// Drop the payloads of assets no component references, keeping their
        /// identity (a later reference loads them again). Returns how many.
        pub fn evict_unreferenced_assets(&mut self) -> usize;
    }
}

#[doc(hidden)] pub type LoadJob = Box<dyn FnOnce() + Send>;

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct AssetsFreeFns via (crate::boundary::api().assets_free);
    free {
        /// Register how to measure `kind`'s payloads, replacing any earlier one.
        /// The world counts them against its cache budget once no component
        /// references them ([`World::set_asset_cache_budget`]).
        pub fn register_payload_size(kind: &'static str, size: SizeFn);
        /// What a world's loading would end with for `payload`, a payload the loader
        /// of `kind` made, on the calling thread: the finest tier of everything it
        /// needs is loaded (with the registered loaders), then composed. For tools
        /// that show an asset outside a world; nothing is cached or shared. A kind
        /// with no composer returns `payload`.
        pub fn compose_asset_now(kind: &str, payload: AssetPayload) -> Result<AssetPayload, String>;
        #[doc(hidden)]
        pub fn registries() -> &'static AssetRegistries;
        #[doc(hidden)]
        pub fn loaders() -> &'static RwLock<HashMap<&'static str, TieredLoadFn>>;
        #[doc(hidden)]
        pub fn bindings() -> &'static RwLock<HashMap<&'static str, Vec<Binding>>>;
        /// How many threads run loaders: half the machine's parallelism, at least 4,
        /// so one slow load does not hold up the rest and the other half stays free
        /// for the frame thread, the renderer's encoder threads and physics (a load
        /// is a cook: all-core CPU work that would otherwise preempt them and show up
        /// as frame-time spikes while a level streams in). Loads beyond it queue.
        pub fn asset_load_workers() -> usize;
        /// The most bytes the loads in flight may take together, over all worlds;
        /// `None` (the start): a sixteenth of the machine's memory, from 256 MiB
        /// to 4 GiB. Counts the kinds that registered [`register_load_cost`], from
        /// the start of a load until what it made is bound and uploaded. The rest
        /// wait in the order they were started; a load larger than the budget runs
        /// alone.
        pub fn set_load_budget(bytes: Option<u64>);
        /// What the loads in flight take of it now.
        pub fn load_budget_use() -> LoadBudgetUse;
        /// Queue `job` on the loader threads, starting them on first use.
        #[doc(hidden)]
        pub fn run_load(job: LoadJob);
    }
}
