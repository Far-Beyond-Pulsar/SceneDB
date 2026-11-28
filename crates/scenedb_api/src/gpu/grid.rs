//! Concentric streaming grid — pure logic (design Rev 2 §4, spec §5/§5.3/§5.5).
//!
//! Classifies each tracked cell into a residency [`Domain`] (`Outer` →
//! `Warm`* → `Margin` → `Inner`) from the observer set, with §5.5 hysteresis
//! to damp boundary jitter, and tracks a per-cell cross-fade `alpha` (§5.2).
//! (*`Warm` — a system-RAM residency tier between "not tracked anywhere" and
//! "GPU-resident" — is OPT-IN via [`GridConfig::warm`]; without it the
//! machine is exactly the legacy `Outer`/`Margin`/`Inner` ladder.)
//! Classification itself (`classify`, `commit_transition`, `advance_crossfade`)
//! stays PURE LOGIC: it decides *what* should transition and queues the
//! decision as a [`Transition`], touching neither `SceneGpuStore` nor wgpu.
//! [`execute_transitions`] (M2b-β T5) is this module's one exception: it
//! drains [`StreamingGrid::take_transitions`] and wires each transition to
//! `SceneGpuStore::register_cell`/`unregister_cell`, and
//! [`StreamingGrid::write_cell_metadata`] packs the per-cell α/domain SSBO
//! straight from wgpu — both live here because the grid's committed
//! domain/α state is exactly what they read. This module lives under `gpu`
//! because it depends on [`super::RegionClassConfig`] for the budget check
//! below and, now, on the store/wgpu types those two items touch.
//!
//! ## β simplification: grid is XZ-planar
//!
//! A cell's bounds are unbounded on Y (`[-inf, inf]`): observer altitude
//! never affects classification. Spec §5 allows a `[min_y, max_y]` cell
//! extent; that's out of scope for β and is a documented simplification, not
//! an oversight.
//!
//! ## Classification: the hysteresis band machine (authoritative)
//!
//! A cell's **base bounds** are its world AABB from `coord × cell_width`
//! (XZ only, Y unbounded — see above). All AABB tests below use **closed**
//! intervals: touching faces count as intersecting (crate-wide §8.2
//! discipline; see `spatial.rs`). Let `pad = pad_fraction × cell_width`
//! (§5.5 Δpad) and `hyst = hysteresis` (§5.5 δhyst).
//!
//! Per cell, up to six concentric zones are derived from the base bounds,
//! each tested for intersection against the observer union (any-of):
//!
//! | zone             | base grown by                       | role                        |
//! |------------------|-------------------------------------|-----------------------------|
//! | `inner_promote`  | `pad`                               | Margin→Inner trigger        |
//! | `inner_demote`   | `pad + hyst`                        | Inner→Margin hold zone      |
//! | `margin_promote` | `margin_radius + pad`               | Outer/Warm→Margin trigger   |
//! | `margin_demote`  | `margin_radius + pad + hyst`        | Margin→{Outer,Warm} hold    |
//! | `warm_promote`*  | `warm.radius + warm.pad_fraction·w` | Outer→Warm trigger          |
//! | `warm_demote`*   | `warm.radius + warm pad + warm hyst`| Warm→Outer hold zone        |
//!
//! (*opt-in RAM tier only — see the tier section below.)
//!
//! Transition rules — **at most one step per `classify` call**, evaluated
//! from the cell's *committed* domain only. With the RAM tier OFF:
//!
//! - `Outer`: intersects `margin_promote` → queue `→Margin`. Else nothing.
//! - `Margin`: intersects `inner_promote` → queue `→Inner`; else if NOT
//!   intersecting `margin_demote` → queue `→Outer`; else nothing.
//! - `Inner`: NOT intersecting `inner_demote` → queue `→Margin`. Else
//!   nothing.
//!
//! With the RAM tier ON (full rules in the tier section below): `Outer`
//! additionally checks `warm_promote` (after `margin_promote`, which keeps
//! its fast path), `Warm` promotes on `margin_promote` and cools to `Outer`
//! past `warm_demote`, and `Margin` demotes to `Warm` instead of `Outer`.
//! Every GPU-residency boundary (`margin_promote`, `margin_demote`,
//! `inner_*`) keeps its exact legacy threshold either way — the tier only
//! changes what happens *between* those boundaries.
//!
//! The promotion boundary stands `pad` proud of the unpadded region edge
//! (§5.5 PromotionBoundary = CellBounds + Δpad: an observer promotes
//! *earlier* than the plain edge), and the demotion boundary stands a
//! further `hyst` beyond that. The gap between them IS the §5.5 hysteresis
//! band: an observer parked (or jittering) anywhere inside it triggers no
//! transition in either direction. Multi-ring promotion (`Outer→Inner`)
//! therefore takes two `classify` calls — one step each — as does the
//! symmetric demotion cascade.
//!
//! **α**: a transition crossing INTO GPU residency (`to` ∈ {`Margin`,
//! `Inner`}, more resident than `from`) sets `alpha_target = 1.0`; every
//! other transition — demotions, and promotions into the RAM tier, which
//! has no on-screen content — sets `alpha_target = 0.0` (applied in
//! [`StreamingGrid::commit_transition`], never in `classify`).
//! [`StreamingGrid::advance_crossfade`] moves `alpha` linearly toward
//! `alpha_target` by `distance / fade_distance`, clamped to `[0, 1]`.
//!
//! ## The system-RAM residency tier (`Warm`) — opt-in (issue #43)
//!
//! Between "not tracked anywhere" (`Outer`: no GPU buffer, nothing staged)
//! and "GPU-resident" (`Margin`/`Inner`) sits an optional third residency
//! state: `Warm`, a cell whose source data is loaded into **system RAM**,
//! ready for a cheap GPU promote, occupying no VRAM. Design decisions
//! (resolving the open questions in issue #43):
//!
//! - **One state machine, not an orthogonal flag.** `Warm` is a [`Domain`]
//!   variant (`Outer < Warm < Margin < Inner` by [`domain_rank`]), so the
//!   existing single-step/hysteresis/drain machinery governs the RAM tier
//!   too; no parallel promotion path to keep in sync.
//! - **Band geometry.** `warm_promote`/`warm_demote` reuse the §5.5 pad +
//!   hysteresis construction with their OWN radius/pad/hysteresis pair
//!   ([`WarmTierConfig`] — typically wider than the GPU pair). Two
//!   deliberate asymmetries preserve legacy GPU timing exactly:
//!   *promotion fast path* — `Outer` checks `margin_promote` FIRST, so an
//!   observer sprinting in skips RAM staging entirely and registers straight
//!   away (`Outer→Margin→Inner`, two steps, as today); *graded teardown* —
//!   leaving drops GPU first at the unchanged `margin_demote`
//!   (`Margin→Warm`, VRAM freed, RAM retained), then RAM one wider band
//!   later (`Warm→Outer`). A player who steps just outside the margin and
//!   back re-promotes from the warm copy without any reload.
//! - **SceneDB owns accounting, not bytes.** The grid tracks the state and
//!   a count ([`StreamingGrid::ram_cached_count`]); the actual cached bytes
//!   stay in an engine-side asset cache, reached through caller-supplied
//!   hooks ([`RamHooks`]) passed to [`execute_transitions_with_ram`] — the
//!   same callback shape as `execute_transitions`' `class_of`. Disk/network
//!   asset delivery stays out of scope exactly as before.
//! - **Budget.** [`StreamingBudget::ram_budget`] /
//!   [`StreamingBudget::max_ram_cached_cells`] are validated against each
//!   other (and `max_materialized_cells`) once at construction, mirroring
//!   the VRAM checks. At runtime, `classify` refuses to queue `Outer→Warm`
//!   while `max_ram_cached_cells` warm cells exist (graceful hold-and-retry,
//!   §8-style); LRU-style eviction of warm cells under pressure is future
//!   work. Pins bypass the cap, as they bypass every concentric rule.
//! - **Shader-visible encoding is unchanged.** [`StreamingGrid::
//!   write_cell_metadata`] encodes `Warm` as `0` — indistinguishable from
//!   `Outer`, correct since neither has VRAM content — and α stays 0, so
//!   the M3 stipple pass needs no knowledge of the tier.
//!
//! With `GridConfig::warm = None` (the default shape for callers that don't
//! opt in) the machine, thresholds, executor behavior, and metadata bytes
//! are bit-for-bit identical to the pre-tier implementation. One documented
//! asymmetry when the tier IS on: a cell that sprinted in via the fast path
//! never had its copy staged by this tier, yet its eventual `Warm→Outer`
//! still fires `RamHooks::evict` — engines treat evict as a hint and no-op
//! on cache misses (the hook contract below).
//!
//! ## Drain-every-boundary contract
//!
//! `classify` never mutates a cell's committed `domain`/`alpha_target` — it
//! only queues [`Transition`]s. The caller MUST drain the queue via
//! [`StreamingGrid::take_transitions`] once per boundary, execute, and
//! report success via [`StreamingGrid::commit_transition`] (a declined
//! transition simply isn't committed; the next `classify` re-evaluates from
//! the unchanged committed state and re-queues it). Calling `classify` with
//! an undrained queue is a contract violation: a stale queued transition
//! could contradict what the newer classification would decide (e.g. a
//! queued `Inner→Margin` surviving a frame in which the observer moved back
//! inside), and the executor would apply it. `classify` debug-asserts the
//! queue is empty, and — belt and braces for release builds — drops any
//! stale queued transition for a cell before queueing that cell's new one,
//! so the queue never holds two transitions for the same coord.

#![allow(unused_imports)]
use std::collections::HashMap;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::Ordering;
use crate::gpu::CellId;
use crate::gpu::RegionClassConfig;
use crate::gpu::RetiredPhase;
use crate::gpu::SceneGpuStore;
use crate::spatial::Aabb;
use crate::spatial::SpatialCell;

/// §5.5 tunables. `pad_fraction` default is 0.10 (§5.5 Δpad); `hysteresis`
/// is δhyst, additional world units layered on top of the pad for the
/// demotion test only.
#[derive(Clone, Copy, Debug)]
pub struct GridConfig {
    pub cell_width: f32,
    /// World units beyond the inner union that count as `Margin`.
    pub margin_radius: f32,
    /// §5.5 Δpad fraction of `cell_width`; default 0.10.
    pub pad_fraction: f32,
    /// §5.5 δhyst, world units beyond the pad, demotion-only.
    pub hysteresis: f32,
    /// Opt-in system-RAM residency tier between `Outer` and `Margin`
    /// (`None` = disabled: the machine is exactly the legacy
    /// `Outer`/`Margin`/`Inner` ladder). See the module-doc tier section.
    pub warm: Option<WarmTierConfig>,
}

/// The opt-in RAM-tier's own §5.5-style tunables ([`GridConfig::warm`]).
/// Deliberately a separate pair from the GPU pad/hysteresis: the warm band
/// sits further out and typically wants wider jitter damping — its promote
/// boundary must lie strictly beyond the GPU one
/// (`radius > margin_radius`, validated at [`StreamingGrid::new`]).
#[derive(Clone, Copy, Debug)]
pub struct WarmTierConfig {
    /// World units beyond the base bounds that count as `Warm`.
    pub radius: f32,
    /// Δpad fraction of `cell_width` for the `warm_promote` boundary;
    /// same construction as [`GridConfig::pad_fraction`].
    pub pad_fraction: f32,
    /// δhyst, world units beyond the warm pad, demotion-only.
    pub hysteresis: f32,
}

/// Dense grid coordinate: cell `(x, z)` spans world
/// `[x * cell_width, (x+1) * cell_width) × [z * cell_width, (z+1) * cell_width)`
/// (Y unbounded — see module docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CellCoord {
    pub x: i32,
    pub z: i32,
}

/// Residency domain, ordered `Outer < Warm < Margin < Inner` (least to most
/// resident; `Warm` is the opt-in system-RAM tier — see the module-doc
/// tier section). The enum's declared variant order is documentation-only —
/// [`domain_rank`] is the authoritative ordering used for the α-target
/// promotion/demotion distinction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Domain {
    Inner,
    Margin,
    Warm,
    Outer,
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct DomainGpuGridFns via (crate::boundary::api().gpu_grid_domain);
    impl Domain {
        /// Whether a cell in this domain is GPU-resident (`Margin`/`Inner`):
        /// registered with `SceneGpuStore` and carrying VRAM content. `Warm`
        /// cells hold system-RAM copies only, and `Outer` cells hold nothing.
        pub fn is_gpu_resident(self) -> bool;
    }
}

/// A single queued domain change for one cell. `from` is the committed
/// domain at queue time; under the drain-every-boundary contract (module
/// docs) it is always the cell's current domain when the executor sees it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Transition {
    pub coord: CellCoord,
    pub from: Domain,
    pub to: Domain,
}

/// §5.3 VRAM budget inputs, checked once at construction (α-audit
/// bounded-extent input: `max_materialized_cells` bounds the HLOD term
/// regardless of how large the world actually is). The `ram_*` fields bound
/// the opt-in system-RAM tier the same way; they are validated even when
/// [`GridConfig::warm`] is `None`, mirroring how the VRAM fields are
/// validated unconditionally.
#[derive(Clone, Copy, Debug)]
pub struct StreamingBudget {
    pub vram_hlod_budget: u64,
    pub vram_geometry_budget: u64,
    /// Bounded worst-case count of simultaneously materialized cells.
    pub max_materialized_cells: u32,
    pub proxy_mesh_bytes: u64,
    pub mean_cell_geometry_bytes: u64,
    /// System-RAM ceiling for the warm tier's cached cell data.
    /// Accounting-only: SceneDB tracks the bookkeeping (see
    /// [`StreamingGrid::ram_cached_count`]) while an engine-side asset cache
    /// owns the actual memory (module-doc tier section).
    pub ram_budget: u64,
    /// Bounded worst-case count of simultaneously warm (RAM-cached) cells;
    /// enforced at runtime by `classify` as a hold-and-retry cap.
    pub max_ram_cached_cells: u32,
}

/// §5.3 budget-validation failures, surfaced at [`StreamingGrid::new`].
#[derive(Debug, PartialEq)]
pub enum BudgetError {
    HlodOverBudget,
    GeometryOverBudget,
    /// `max_ram_cached_cells × mean_cell_geometry_bytes` exceeds
    /// `ram_budget`.
    RamOverBudget,
    /// `max_ram_cached_cells` exceeds `max_materialized_cells`.
    RamCapExceedsMaterialized,
    /// The warm tier's promote boundary would sit at or inside the GPU
    /// margin boundary (`warm.radius ≤ margin_radius`) — the ladder must be
    /// strictly ordered `Outer < Warm < Margin` for the band machine to
    /// terminate sensibly.
    WarmRadiusNotBeyondMargin,
}

#[derive(Debug)]
#[doc(hidden)] pub struct GridCellState {
    #[doc(hidden)] pub domain: Domain,
    /// If `Some`, the cell is pinned to this domain — concentric
    /// classification is bypassed and the grid forces residency at
    /// this level regardless of observer distance. `None` (default)
    /// means the cell follows the standard concentric rules.
    #[doc(hidden)] pub pinned_domain: Option<Domain>,
    #[doc(hidden)] pub dense_id: u32,
    #[doc(hidden)] pub alpha: f32,
    #[doc(hidden)] pub alpha_target: f32,
    /// The store-side region assignment while GPU-resident (`Margin`/
    /// `Inner`); `None` while `Outer` or `Warm`. Set by
    /// [`execute_transitions`] at a successful promotion into GPU residency,
    /// cleared at a demotion out of it — the grid never allocates or frees
    /// this itself, only records what the executor reports (module docs:
    /// `execute_transitions` is the one place this module touches
    /// `SceneGpuStore`).
    #[doc(hidden)] pub gpu_id: Option<CellId>,
}

/// Pure-logic concentric streaming grid — see module docs for the full
/// band-machine/cross-fade contract.
#[derive(Debug)]
pub struct StreamingGrid {
    #[doc(hidden)] pub cfg: GridConfig,
    #[doc(hidden)] pub cells: HashMap<CellCoord, GridCellState>,
    #[doc(hidden)] pub next_dense_id: u32,
    #[doc(hidden)] pub transitions: Vec<Transition>,
    /// Runtime warm-tier cap, copied from `StreamingBudget::
    /// max_ram_cached_cells` at construction: `classify` holds `Outer→Warm`
    /// promotions while this many cells are warm (hold-and-retry, §8-style).
    #[doc(hidden)] pub max_ram_cached_cells: u32,
    /// Current count of `Warm`-domain cells — the live side of the
    /// `max_ram_cached_cells` accounting. Maintained only by
    /// [`StreamingGrid::commit_transition`] (the single writer of committed
    /// domain state).
    #[doc(hidden)] pub warm_count: u32,
    /// Test 13 instrumentation (see `upload_count` below). `write_cell_metadata`
    /// takes `&self` (it only reads `cells`/`next_dense_id`, no mutation), so
    /// this needs interior mutability — `AtomicU64` with `Relaxed` ordering,
    /// unlike the plain `u64` counters on the other asset stores (whose
    /// write methods already take `&mut self`). `Relaxed` is sufficient
    /// because this is monotonic instrumentation only: the count itself
    /// carries no data other stores/threads synchronize on, so there is no
    /// ordering relationship to preserve with any other memory operation.
    #[doc(hidden)] pub upload_count: AtomicU64,
}

impl StreamingGrid {
    /// Current count of warm (RAM-cached) cells — the runtime side of
    /// `StreamingBudget::max_ram_cached_cells`. Maintained by
    /// [`Self::commit_transition`] only.
    pub fn ram_cached_count(&self) -> u32 {
        self.warm_count
    }
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct StreamingGridGpuGridFns via (crate::boundary::api().gpu_grid_streaminggrid);
    impl StreamingGrid {
        /// Validates the §5.3 budget once, up front: `max_materialized_cells ×
        /// proxy_mesh_bytes ≤ vram_hlod_budget` (HLOD/proxy term) and
        /// `(Σ inner_classes.max_resident_cells) × mean_cell_geometry_bytes ≤
        /// vram_geometry_budget` (resident-geometry term). The warm-tier
        /// equivalents (`max_ram_cached_cells` against `max_materialized_cells`
        /// and `ram_budget`) are validated unconditionally, as is the tier
        /// ladder ordering when [`GridConfig::warm`] is enabled.
        pub fn new(cfg: GridConfig, budget: StreamingBudget, inner_classes: &[RegionClassConfig]) -> Result<StreamingGrid, BudgetError>;
        /// Track a content-bearing cell (assigns a dense id, starts `Outer`).
        /// Idempotent: re-materializing an already-tracked coord returns its
        /// existing dense id and leaves its state untouched.
        pub fn materialize(&mut self, coord: CellCoord) -> u32;
        pub fn domain(&self, coord: CellCoord) -> Option<Domain>;
        pub fn alpha(&self, coord: CellCoord) -> Option<f32>;
        pub fn dense_id(&self, coord: CellCoord) -> Option<u32>;
        /// Pin a cell to a specific domain, bypassing concentric classification.
        /// The cell will be forced to `domain` regardless of observer distance.
        /// Returns `false` if the coord is not tracked (call `materialize` first).
        pub fn pin(&mut self, coord: CellCoord, domain: Domain) -> bool;
        /// Remove a pin, returning the cell to standard concentric classification.
        /// A no-op for an untracked coord or one that was never pinned.
        pub fn unpin(&mut self, coord: CellCoord);
        /// Returns the pinned domain override, if any. `None` means the cell
        /// follows standard concentric rules.
        pub fn pinned_domain(&self, coord: CellCoord) -> Option<Option<Domain>>;
        /// The store-side region assignment for a resident cell — `None` for an
        /// `Outer` cell or an untracked coord. Set/cleared by
        /// [`execute_transitions`] only.
        pub fn gpu_id(&self, coord: CellCoord) -> Option<CellId>;
        /// Executor-only: record (`Some`) or clear (`None`) a cell's store-side
        /// region assignment. A no-op for an untracked coord.
        pub fn set_gpu_id(&mut self, coord: CellCoord, id: Option<CellId>);
        /// Whether a tracked coord currently holds a warm (system-RAM-cached,
        /// not GPU-resident) copy — i.e. its domain is [`Domain::Warm`].
        /// `None` for an untracked coord. Accounting only: whether real bytes
        /// are cached is the engine-side cache's truth (module-doc tier
        /// section); the grid tracks the residency *decision*.
        pub fn ram_cached(&self, coord: CellCoord) -> Option<bool>;
        /// §5 classification via the §5.5 hysteresis band machine (module docs).
        /// Queues at most one single-step [`Transition`] per cell; applies NO
        /// state change to `domain`/`alpha_target` — that happens only in
        /// [`Self::commit_transition`].
        ///
        /// CONTRACT: the caller must drain [`Self::take_transitions`] every
        /// boundary, before the next `classify` — an undrained queue can hold a
        /// transition the newer observer positions would no longer justify.
        /// Debug builds assert this; release builds additionally self-heal by
        /// evicting any stale queued transition for a cell before queueing that
        /// cell's new one.
        pub fn classify(&mut self, observer_aabbs: &[Aabb]);
        /// Drain queued transitions (caller executes them at the boundary).
        pub fn take_transitions(&mut self) -> Vec<Transition>;
        /// Confirm an executed transition (caller reports success/decline by
        /// simply not calling this for a declined one). Sets the cell's domain
        /// to `t.to` and its α target: 1.0 only when crossing INTO GPU
        /// residency (`to` ∈ {`Margin`, `Inner`} and more resident than `from`)
        /// — every other transition, including promotions into the RAM tier,
        /// targets 0.0 (module-doc tier section: `Warm` has no on-screen
        /// content). Also maintains [`Self::ram_cached_count`].
        pub fn commit_transition(&mut self, t: Transition);
        /// §5.2: advance cross-fade by observer world-distance travelled,
        /// linearly, clamped to `[0, 1]`.
        pub fn advance_crossfade(&mut self, distance: f32, fade_distance: f32);
        /// Packs `(f32 alpha, u32 domain)` for every materialized cell into
        /// `buf` at byte offset `dense_id * 8` — the M3 stipple-pass contract.
        /// Domain encoding: `Outer` = 0, `Margin` = 1, `Inner` = 2 — and the
        /// RAM-tier's `Warm` ALSO encodes as 0: it has no VRAM content, so
        /// shaders see exactly what an `Outer` cell looks like (module-doc tier
        /// section; the pass needs no knowledge of the tier).
        ///
        /// Simple full rewrite of every materialized entry's 8 bytes on every
        /// call (bounded by `next_dense_id ≤ max_cells_metadata`, §8);
        /// delta-tracking (skipping unchanged entries) is a recorded future
        /// optimization, not built here.
        pub fn write_cell_metadata(&self, queue: &wgpu::Queue, buf: &wgpu::Buffer);
        /// Test 13 instrumentation: the teardown gate asserts these do not move
        /// across the renderer drop/rebind window. `Relaxed` load — see the
        /// `upload_count` field doc for why no stronger ordering is needed.
        #[doc(hidden)]
        pub fn upload_count(&self) -> u64;
    }
}

/// Outcome tally for one [`execute_transitions`]/
/// [`execute_transitions_with_ram`] call.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct TransitionStats {
    /// GPU registrations that succeeded (`register_cell` returned `Ok`) —
    /// both legacy `Outer→Margin` promotions and RAM-tier `Warm→Margin`
    /// promotions (which register straight from the warm copy, no reload).
    pub promoted: u32,
    /// GPU teardowns executed (`unregister_cell`): `Margin→Outer` (legacy)
    /// and, with the tier on, `Margin→Warm` (VRAM freed, RAM retained).
    pub demoted: u32,
    /// GPU registrations that `register_cell` declined
    /// (`Err(RegionError)`, §8 graceful degradation) — the cell stays in its
    /// current domain and is re-classified on the next `classify` call.
    pub declined: u32,
    /// Drained transitions dropped because the grid's committed domain no
    /// longer matched `t.from` at execution time (T3 reviewer: release-build
    /// stale-queue hole). A dropped transition is safe by construction —
    /// the next `classify()` re-derives intent from committed state.
    pub dropped_stale: u32,
    /// RAM-tier: `Outer→Warm` transitions whose [`RamHooks::load`] reported
    /// success. The engine-side cache now holds the cell's source bytes.
    pub warmed: u32,
    /// RAM-tier: `Warm→Outer` transitions whose [`RamHooks::evict`] ran.
    pub cooled: u32,
    /// RAM-tier: `Outer→Warm` transitions refused — no hooks were supplied
    /// to the executor, `load` returned `false`, or the runtime warm cap
    /// held the promotion at `classify` time (the last case never reaches
    /// the executor). The cell stays in its current domain; the next
    /// `classify` re-queues when conditions allow.
    pub ram_declined: u32,
}

/// Caller-supplied system-RAM residency hooks for
/// [`execute_transitions_with_ram`] — the RAM-tier analog of the existing
/// `class_of` callback shape. SceneDB owns the *decisions* and the
/// *bookkeeping* ([`StreamingGrid::ram_cached_count`]); these hooks own the
/// bytes. Disk/network asset delivery stays the engine's job exactly as
/// before (module-doc tier section).
pub struct RamHooks<'a> {
    /// Populate the RAM-resident source data for `coord` in the engine's
    /// cache. Return `false` to refuse (cache miss, pressure, …): the
    /// transition is not committed and the cell stays in its current
    /// domain, re-queued on a later boundary.
    pub load: &'a dyn Fn(CellCoord) -> bool,
    /// Drop the RAM-resident copy for `coord`. Infallible hint semantics:
    /// fired on every committed `Warm→Outer` demotion, which — via the
    /// sprint-in fast path — can occur for a coord this tier never loaded
    /// (module-doc tier section). Engines no-op the miss.
    pub evict: &'a dyn Fn(CellCoord),
}

pulsar_boundary::boundary! {
    #[doc(hidden)]
    pub struct GpuGridFreeFns via (crate::boundary::api().gpu_grid_free);
    free {
        /// Boundary transition executor (M2b-β T5): drains
        /// [`StreamingGrid::take_transitions`] and applies each against `store` and
        /// `cells`, reporting outcomes via [`TransitionStats`]. Legacy entry point:
        /// identical to [`execute_transitions_with_ram`] with no [`RamHooks`] — an
        /// `Outer→Warm` transition can then only be *declined* (`stats.
        /// ram_declined`), so callers that never enable [`GridConfig::warm`] see
        /// bit-for-bit legacy behavior through this function.
        ///
        /// - **Into GPU residency** (`from` ∈ {`Outer`, `Warm`} → `to` ∈
        ///   {`Margin`, `Inner`}, including pin jumps): `store.register_cell(cell.
        ///   storage(), class_of(coord))`. From `Warm` this registers straight from
        ///   the already-RAM-resident copy — **no loader round-trip**, the point of
        ///   the tier. `Ok(id)` → commit the transition and record `id` via
        ///   [`StreamingGrid::set_gpu_id`] (`stats.promoted += 1`). `Err(RegionError)`
        ///   → DECLINE: the transition is not committed (the cell stays in its
        ///   current domain, grid state unchanged), `stats.declined += 1`, and a
        ///   `tracing::warn!` records the exhaustion (§8 graceful degradation).
        /// - **Out of GPU residency into `Warm`**: `store.unregister_cell(id, …)`
        ///   using the id recorded at promotion, cleared via `set_gpu_id(coord,
        ///   None)` (`stats.demoted += 1`). The RAM copy is deliberately NOT
        ///   evicted — that retention is the feature.
        /// - **`Margin/Inner → Outer`**: same unregister, full teardown (legacy
        ///   shape, still produced by pins and by tier-off grids).
        /// - **`Outer → Warm`** (`stats.warmed += 1` on success): `(hooks.load)(
        ///   coord)`; `false`/absent hooks → DECLINE (`stats.ram_declined += 1`,
        ///   warn), cell unchanged.
        /// - **`Warm → Outer`**: `(hooks.evict)(coord)` (hint — see [`RamHooks::
        ///   evict`]), commit (`stats.cooled += 1`).
        /// - **`Margin↔Inner`**: commit-only — a domain-flag change with no store
        ///   interaction.
        ///
        /// `_w: &RetiredPhase` is a witness, not a value read here: it proves the
        /// caller has run this frame's `retire` boundary stage (so eviction serials
        /// and pending-retire drains are already resolved) before promoting or
        /// evicting any cell this boundary.
        ///
        /// Before applying ANY drained transition, its coord's *current* committed
        /// domain is checked against `t.from`; a mismatch means the queue held a
        /// transition from before some other write invalidated it (T3 reviewer,
        /// release-build stale-queue hole) — it is silently dropped and counted in
        /// `stats.dropped_stale`. A dropped transition is safe by construction — the
        /// next `classify()` re-derives intent from committed state.
        ///
        /// **Trust contract on `class_of`:** its return value is used as-is to index
        /// `SceneGpuStore`'s internal per-class region pools (`register_cell`'s
        /// `row_pools[class]`/`slot_pools[class]`); this function does not validate
        /// it against the store's configured class count. A `class_of` that returns
        /// an index outside the range the `SceneGpuStore` was constructed with (its
        /// `SceneGpuConfig::classes` length) panics inside `register_cell` on the
        /// next promotion into GPU residency, not here — the caller owns keeping
        /// `class_of`'s range in sync with the store's class configuration.
        pub fn execute_transitions(grid: &mut StreamingGrid, store: &mut SceneGpuStore, cells: &mut HashMap<CellCoord, SpatialCell>, class_of: &dyn Fn(CellCoord) -> usize, eviction_serial: u64, _w: &RetiredPhase) -> TransitionStats;
        /// [`execute_transitions`] with the opt-in RAM tier's [`RamHooks`] attached
        /// (`ram: None` ≡ [`execute_transitions`]). See that function's doc for the
        /// per-transition contract; the hooks only ever fire on `Outer→Warm`
        /// (`load`) and `Warm→Outer` (`evict`) — GPU registrations/unregistrations
        /// are unchanged store interactions.
        pub fn execute_transitions_with_ram(grid: &mut StreamingGrid, store: &mut SceneGpuStore, cells: &mut HashMap<CellCoord, SpatialCell>, class_of: &dyn Fn(CellCoord) -> usize, ram: Option<&RamHooks<'_>>, eviction_serial: u64, _w: &RetiredPhase) -> TransitionStats;
    }
}
