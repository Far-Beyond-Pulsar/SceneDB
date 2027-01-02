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

#[allow(unused_imports)]
pub use pulsar_scenedb::assets::*;
#[allow(unused_imports)]
use crate::imps::*;
use std::collections::{HashMap, HashSet};
use std::sync::mpsc::{channel, Sender};
use std::sync::{Arc, Mutex, RwLock};
use std::time::Instant;

use crate::component::ComponentId;
use crate::entity::Entity;
use crate::handle_ledger::HandleId;
use crate::World;





pub(crate) trait AssetIdAssetsImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_of(kind: &str, source: &str) -> AssetId;
    #[allow(dead_code, clippy::all)]
    fn imp_declare(kind: &'static str, source: &str) -> AssetId;
    #[allow(dead_code, clippy::all)]
    fn imp_source(self) -> Option<(&'static str, Arc<str>)>;
    #[allow(dead_code, clippy::all)]
    fn imp_handle(self) -> HandleId;
}

impl AssetIdAssetsImpl for AssetId {
    /// The id of `source` as an asset of `kind`. Deterministic across runs
    /// and processes (a fixed 128-bit FNV-1a over both strings), so it can be
    /// persisted. An empty `source` is [`Self::ZERO`].
     fn imp_of(kind: &str, source: &str) -> AssetId {
        if source.is_empty() {
            return AssetId::ZERO;
        }
        let mut hash: u128 = 0x6c62_272e_07bb_0142_62b8_2175_6295_c58d;
        let prime: u128 = 0x0000_0000_0100_0000_0000_0000_0000_013b;
        for byte in kind.bytes().chain([0]).chain(source.bytes()) {
            hash ^= u128::from(byte);
            hash = hash.wrapping_mul(prime);
        }
        // Never ZERO for a real source.
        AssetId(hash.max(1))
    }

    /// [`Self::of`], recording which kind and source the id names so every
    /// world can resolve it. Idempotent.
     fn imp_declare(kind: &'static str, source: &str) -> AssetId {
        let id = Self::imp_of(kind, source);
        if !id.is_zero() {
            let mut sources = sources().write().expect("asset sources poisoned");
            sources.entry(id).or_insert_with(|| Declared {
                kind,
                source: Arc::from(source),
            });
        }
        id
    }

    /// The kind and source a declared id names.
     fn imp_source(self) -> Option<(&'static str, Arc<str>)> {
        sources()
            .read()
            .expect("asset sources poisoned")
            .get(&self)
            .map(|declared| (declared.kind, declared.source.clone()))
    }

    /// The same bits as a [`HandleId`], under which the world counts
    /// references to this asset.
    #[inline]
     fn imp_handle(self) -> HandleId {
        HandleId(self.0)
    }

}

pub(crate) const API_ASSETS_ASSETID: pulsar_scenedb::assets::AssetIdAssetsFns = pulsar_scenedb::assets::AssetIdAssetsFns {
    of: <AssetId as AssetIdAssetsImpl>::imp_of,
    declare: <AssetId as AssetIdAssetsImpl>::imp_declare,
    source: <AssetId as AssetIdAssetsImpl>::imp_source,
    handle: <AssetId as AssetIdAssetsImpl>::imp_handle,
};




















/// Register how to measure `kind`'s payloads, replacing any earlier one.
/// The world counts them against its cache budget once no component
/// references them ([`World::set_asset_cache_budget`]).
pub fn register_payload_size(kind: &'static str, size: SizeFn) {
    registries()
        .sizes
        .write()
        .expect("asset sizes poisoned")
        .insert(kind, size);
}














/// What a world's loading would end with for `payload`, a payload the loader
/// of `kind` made, on the calling thread: the finest tier of everything it
/// needs is loaded (with the registered loaders), then composed. For tools
/// that show an asset outside a world; nothing is cached or shared. A kind
/// with no composer returns `payload`.
pub fn compose_asset_now(kind: &str, payload: AssetPayload) -> Result<AssetPayload, String> {
    compose_now(kind, payload, &mut Vec::new())
}

fn compose_now(
    kind: &str,
    payload: AssetPayload,
    above: &mut Vec<AssetId>,
) -> Result<AssetPayload, String> {
    let Some(composer) = composer(kind) else {
        return Ok(payload);
    };
    let mut needs = Vec::new();
    for id in (composer.dependencies)(&payload) {
        let loaded = if above.contains(&id) {
            Err("the asset needs itself".to_string())
        } else {
            load_now(id, above)
        };
        needs.push(AssetDependency {
            id,
            state: match &loaded {
                Ok(_) => AssetState::Ready,
                Err(message) => AssetState::Failed(Arc::from(message.as_str())),
            },
            version: 1,
            tier: 0,
            complete: true,
            payload: loaded.ok(),
        });
    }
    (composer.compose)(&payload, &needs)
}

fn load_now(id: AssetId, above: &mut Vec<AssetId>) -> Result<AssetPayload, String> {
    let (kind, source) = id.imp_source().ok_or("the asset was never declared")?;
    let loader = loaders()
        .read()
        .expect("asset loaders poisoned")
        .get(kind)
        .cloned()
        .ok_or_else(|| format!("no loader for asset kind `{kind}`"))?;
    let mut tier = 0;
    let payload = loop {
        let load = loader(&source, tier)?;
        if load.last {
            break load.payload;
        }
        tier += 1;
    };
    above.push(id);
    let composed = compose_now(kind, payload, above);
    above.pop();
    composed
}

fn composer(kind: &str) -> Option<Composer> {
    registries()
        .composers
        .read()
        .expect("asset composers poisoned")
        .get(kind)
        .cloned()
}









pub(crate) fn registries() -> &'static AssetRegistries {
    (crate::runtime::runtime().asset_registries)()
}

fn sources() -> &'static RwLock<HashMap<AssetId, Declared>> {
    &registries().sources
}

fn loaders() -> &'static RwLock<HashMap<&'static str, TieredLoadFn>> {
    &registries().loaders
}

fn bindings() -> &'static RwLock<HashMap<&'static str, Vec<Binding>>> {
    &registries().bindings
}

/// Whether `id` names a declared asset: the handle ledger records references
/// to these for [`World::pump_assets`].
pub(crate) fn is_declared(id: HandleId) -> bool {
    sources()
        .read()
        .expect("asset sources poisoned")
        .contains_key(&AssetId(id.0))
}





pub(crate) enum LoadStart {
    Started,
    Failed,
    Undeclared,
}







const UNRANKED: f32 = f32::MAX;
/// Ids bound per column walk while a pump has time left.
const BIND_CHUNK: usize = 16;

/// Pumps between rescoring requests that still wait.
const RESCORE_PUMPS: u64 = 30;











pub(crate) trait AssetTableDefaultImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_fwd_default_default() -> Self;
}
impl AssetTableDefaultImpl for AssetTable {
    fn imp_fwd_default_default() -> Self {
        let (sender, receiver) = channel();
        Self {
            entries: HashMap::new(),
            dropped: HashSet::new(),
            next_token: 0,
            sender,
            receiver: Mutex::new(receiver),
            requested: HashSet::new(),
            outstanding: 0,
            pumps: 0,
            budget: DEFAULT_ASSET_CACHE_BUDGET,
            arrived: Vec::new(),
            landing: Vec::new(),
            bind_queue: Vec::new(),
            needed_by: HashMap::new(),
            releasing: HashMap::new(),
            release_delay: DEFAULT_ASSET_RELEASE_DELAY,
            partial_binds: std::collections::VecDeque::new(),
            upgrades: HashSet::new(),
            max_in_flight: asset_load_workers() * 2,
            priority: None,
            scores: HashMap::new(),
            scored_at: 0,
            focus: [0.0; 3],
            view: None,
            bind_cost: 0.0,
        }
    }
}

pub(crate) const API_ASSETS_ASSETTABLE_DEFAULT: pulsar_scenedb::assets::AssetTableDefaultFns = pulsar_scenedb::assets::AssetTableDefaultFns {
    fwd_default_default: <AssetTable as AssetTableDefaultImpl>::imp_fwd_default_default,
};



pub(crate) trait WorldAssetsImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_pump_assets(&mut self) -> AssetPumpReport;
    #[allow(dead_code, clippy::all)]
    fn imp_pump_assets_within(&mut self, budget: AssetBudget) -> AssetPumpReport;
    #[allow(dead_code, clippy::all)]
    fn release_landed(&mut self);

    fn start_pending_loads(&mut self, report: &mut AssetPumpReport);
    #[allow(dead_code, clippy::all)]
    fn refresh_scores(&mut self, ids: &[AssetId]);
    #[allow(dead_code, clippy::all)]
    fn imp_set_max_loads_in_flight(&mut self, max: usize);
    #[allow(dead_code, clippy::all)]
    fn imp_set_asset_focus(&mut self, focus: [f64; 3]);
    #[allow(dead_code, clippy::all)]
    fn imp_set_asset_viewer(&mut self, view: AssetViewer);
    #[allow(dead_code, clippy::all)]
    fn imp_resolve_assets_blocking(&mut self, timeout: std::time::Duration) -> bool;
    #[allow(dead_code, clippy::all)]
    fn imp_texture_uploads_pending(&self) -> bool;
    #[cfg(feature = "gpu")]
#[allow(dead_code, clippy::all)]
    fn imp_advance_texture_uploads(&mut self, budget: crate::gpu::UploadBudget) -> crate::gpu::UploadReport;
    #[allow(dead_code, clippy::all)]
    fn imp_asset_work_pending(&self) -> bool;
    #[allow(dead_code, clippy::all)]
    fn imp_set_asset_release_delay(&mut self, pumps: u64);
    #[allow(dead_code, clippy::all)]
    fn imp_asset_in_use(&self, id: AssetId) -> bool;
    #[allow(dead_code, clippy::all)]
    fn may_hold_gpu_forms(&self, id: AssetId) -> bool;
    #[allow(dead_code, clippy::all)]
    fn release_unused_assets(&mut self) -> usize;
    #[allow(dead_code, clippy::all)]
    fn imp_asset_state(&self, id: AssetId) -> AssetState;
    #[allow(dead_code, clippy::all)]
    fn imp_failed_assets(&self) -> Vec<FailedAsset>;
    #[allow(dead_code, clippy::all)]
    fn imp_asset_statuses(&self) -> Vec<AssetStatus>;
    #[allow(dead_code, clippy::all)]
    fn imp_asset_users(&self, ids: &[AssetId]) -> Vec<Vec<Entity>>;
    #[allow(dead_code, clippy::all)]
    fn imp_asset_version(&self, id: AssetId) -> u64;
    #[allow(dead_code, clippy::all)]
    fn imp_asset_ref_count(&self, id: AssetId) -> i64;
    #[allow(dead_code, clippy::all)]
    fn imp_reload_asset(&mut self, id: AssetId);
    #[allow(dead_code, clippy::all)]
    fn imp_asset_source_changed(&mut self, source: &str) -> usize;
    #[allow(dead_code, clippy::all)]
    fn imp_set_asset_cache_budget(&mut self, bytes: usize);
    #[allow(dead_code, clippy::all)]
    fn imp_unreferenced_asset_bytes(&self) -> usize;
    #[allow(dead_code, clippy::all)]
    fn enforce_asset_cache_budget(&mut self) -> usize;
    #[allow(dead_code, clippy::all)]
    fn imp_evict_unreferenced_assets(&mut self) -> usize;
    #[allow(dead_code, clippy::all)]
    fn drop_entry(&mut self, id: AssetId);
    #[allow(dead_code, clippy::all)]
    fn set_needs(&mut self, parent: AssetId, old: &[AssetId], new: &[AssetId]);
    #[allow(dead_code, clippy::all)]
    fn needs_asset(&self, from: AssetId, target: AssetId) -> bool;
    #[allow(dead_code, clippy::all)]
    fn loaded_for_composing(&mut self, id: AssetId, raw: AssetPayload, raw_tier: u8, raw_complete: bool, needs: Vec<AssetId>);
    #[allow(dead_code, clippy::all)]
    fn dependency_changed(&mut self, id: AssetId);
    #[allow(dead_code, clippy::all)]
    fn compose_when_ready(&mut self, id: AssetId);
    #[allow(dead_code, clippy::all)]
    fn apply_composed(&mut self, completion: Completion) -> bool;
    #[allow(dead_code, clippy::all)]
    fn start_load(&mut self, id: AssetId, tier: u8) -> LoadStart;
    #[allow(dead_code, clippy::all)]
    fn bind_dependents(&mut self, ids: &HashSet<AssetId>, deadline: Option<Instant>) -> usize;
    #[allow(dead_code, clippy::all)]
    fn resume_partial_binds(&mut self, deadline: Option<Instant>) -> usize;
    #[allow(dead_code, clippy::all)]
    fn names_asset(&self, entity: Entity, component: ComponentId, id: AssetId) -> bool;
    #[allow(dead_code, clippy::all)]
    fn queue_new_holders(&mut self, id: AssetId, holders: &[crate::handle_ledger::Holder]);
    #[allow(dead_code, clippy::all)]
    fn entities_referencing(&self, component: ComponentId, wanted: &HashSet<HandleId>) -> HashMap<HandleId, Vec<Entity>>;
}

impl WorldAssetsImpl for World {
    /// Advance asset resolution without a limit: [`Self::pump_assets_within`]
    /// with [`AssetBudget::UNLIMITED`]. For headless loading and tests; a
    /// frame thread uses the budgeted form.
     fn imp_pump_assets(&mut self) -> AssetPumpReport {
        self.imp_pump_assets_within(AssetBudget::UNLIMITED)
    }

    /// Advance asset resolution within `budget`: apply finished loads
    /// (dropping stale ones), start loads for newly referenced or reloaded
    /// assets (nearest first, at most [`Self::set_max_loads_in_flight`] at a
    /// time), and bind the components that reference assets which resolved or
    /// which they started referencing. What the budget leaves undone waits for
    /// the next call; [`AssetPumpReport::pending`] counts it. Cheap when
    /// nothing changed; call it once per frame (or tick).
     fn imp_pump_assets_within(&mut self, budget: AssetBudget) -> AssetPumpReport {
        let began = Instant::now();
        let max = budget.max_assets.max(1);
        let out_of_time =
            |done: usize| done >= 1 && budget.time.is_some_and(|limit| began.elapsed() >= limit);
        let mut report = AssetPumpReport::default();
        self.assets.pumps += 1;
        self.release_landed();
        crate::load_gate::pass_unclaimed();
        let completions_scope =
            profiling::ProfileScope::new_static("Assets::apply_completed_loads");

        // Finished loads: take them all off the channel, apply the nearest
        // first while the budget lasts.
        let received: Vec<Completion> = {
            let receiver = self
                .assets
                .receiver
                .lock()
                .expect("asset receiver poisoned");
            receiver.try_iter().collect()
        };
        self.assets.outstanding -= received.len();
        self.assets.arrived.extend(received);
        if self.assets.arrived.len() > 1 {
            // Best last, so `pop` takes it.
            let scores = &self.assets.scores;
            self.assets.arrived.sort_by(|a, b| {
                let key = |c: &Completion| scores.get(&c.id).copied().unwrap_or(UNRANKED);
                key(b).total_cmp(&key(a))
            });
        }
        let mut applied = 0usize;
        while applied < max && !out_of_time(applied) {
            let Some(completion) = self.assets.arrived.pop() else {
                break;
            };
            let id = completion.id;
            if completion.composed {
                if self.apply_composed(completion) {
                    report.completed += 1;
                    applied += 1;
                } else {
                    report.stale += 1;
                }
                continue;
            }
            let Some(entry) = self.assets.entries.get_mut(&id) else {
                report.stale += 1;
                continue;
            };
            if entry.token != completion.token
                || !(entry.state == AssetState::Loading || entry.upgrading)
            {
                report.stale += 1;
                continue;
            }
            if let Some(lease) = completion.lease {
                self.assets.landing.push(Landing { id, lease, bound_at: None });
            }
            let was_upgrade = entry.upgrading;
            entry.upgrading = false;
            let composer = composer(entry.kind);
            if let (Some(composer), Ok(load)) = (composer, &completion.result) {
                // What the loader made is not what components bind: that is
                // composed once what it needs is in.
                let needs = (composer.dependencies)(&load.payload);
                self.loaded_for_composing(
                    id,
                    load.payload.clone(),
                    completion.tier,
                    load.last,
                    needs,
                );
                report.completed += 1;
                applied += 1;
                continue;
            }
            let entry = self.assets.entries.get_mut(&id).expect("entry applied");
            match completion.result {
                Ok(load) => {
                    entry.version += 1;
                    entry.bytes = payload_size(entry.kind, &load.payload);
                    entry.state = AssetState::Ready;
                    entry.payload = Some(load.payload);
                    entry.tier = completion.tier;
                    entry.complete = load.last;
                    if !load.last {
                        self.assets.upgrades.insert(id);
                    }
                }
                Err(message) if was_upgrade => {
                    // The coarse tier stays; there is nothing finer to wait for.
                    tracing::warn!(kind = entry.kind, source = %entry.source, %message, "asset upgrade failed to load");
                    entry.complete = true;
                }
                Err(message) => {
                    entry.version += 1;
                    tracing::warn!(kind = entry.kind, source = %entry.source, %message, "asset failed to load");
                    entry.state = AssetState::Failed(Arc::from(message));
                    entry.payload = None;
                    entry.bytes = 0;
                    entry.complete = true;
                }
            }
            if entry.complete {
                self.assets.scores.remove(&id);
            }
            report.completed += 1;
            applied += 1;
            self.assets.bind_queue.push(id);
            self.dependency_changed(id);
        }

        drop(completions_scope);
        let touched_scope = profiling::ProfileScope::new_static("Assets::collect_touched");
        // Assets that components started referencing since the last pump. One
        // that is here is bound to those components alone: the others have it,
        // and binding them again would send all their data to the GPU again.
        let touched = self
            .handle_counts
            .lock()
            .expect("World handle_counts: mutex poisoned")
            .take_touched_assets();
        for (handle, new) in touched {
            let id = AssetId(handle.0);
            // Referenced and released again before this pump: nothing to do.
            if self.imp_asset_ref_count(id) == 0 {
                continue;
            }
            match self.assets.entries.get(&id).map(|entry| &entry.state) {
                None | Some(AssetState::Unresolved) => {
                    self.assets.requested.insert(id);
                }
                Some(AssetState::Loading) => {}
                Some(AssetState::Ready | AssetState::Failed(_)) if new.any => {
                    self.assets.bind_queue.push(id);
                }
                Some(AssetState::Ready | AssetState::Failed(_)) => {
                    self.queue_new_holders(id, &new.holders);
                }
            }
        }

        drop(touched_scope);
        self.start_pending_loads(&mut report);

        // New holders of loaded assets, and what an earlier pump left of one
        // asset's dependents, come first.
        let deadline = budget.time.map(|limit| began + limit);
        if !self.assets.partial_binds.is_empty() {
            report.bound += self.resume_partial_binds(deadline);
        }

        // Bind, nearest first, in chunks (one column walk per chunk and kind).
        if !self.assets.bind_queue.is_empty() && self.assets.partial_binds.is_empty() {
            let mut seen = HashSet::new();
            let mut queue: Vec<AssetId> = std::mem::take(&mut self.assets.bind_queue)
                .into_iter()
                .filter(|id| seen.insert(*id))
                .collect();
            let scores = &self.assets.scores;
            queue.sort_by(|a, b| {
                let key = |id: &AssetId| scores.get(id).copied().unwrap_or(UNRANKED);
                key(a).total_cmp(&key(b))
            });
            let mut next = 0usize;
            while next < queue.len() && next < max && !out_of_time(next) {
                // A chunk is one column walk, so bigger is cheaper per asset;
                // but a bind can cost milliseconds (a material uploads its
                // textures) and the clock is read between chunks only: take as
                // many as the time left holds at the cost seen so far, at
                // least one.
                let fit = match budget.time {
                    Some(limit) if self.assets.bind_cost > 0.0 => {
                        let left = limit.saturating_sub(began.elapsed()).as_secs_f64();
                        (left / self.assets.bind_cost) as usize
                    }
                    Some(_) => 1,
                    None => BIND_CHUNK,
                };
                let end = (next + fit.clamp(1, BIND_CHUNK)).min(queue.len()).min(max);
                let chunk: HashSet<AssetId> = queue[next..end].iter().copied().collect();
                let started = Instant::now();
                report.bound += self.bind_dependents(&chunk, deadline);
                let each = started.elapsed().as_secs_f64() / (end - next) as f64;
                self.assets.bind_cost = if self.assets.bind_cost > 0.0 {
                    self.assets.bind_cost * 0.7 + each * 0.3
                } else {
                    each
                };
                next = end;
            }
            self.assets.bind_queue = queue.split_off(next);
        }

        report.loading = self
            .assets
            .entries
            .values()
            .filter(|entry| entry.state == AssetState::Loading)
            .count();
        report.evicted = self.enforce_asset_cache_budget();
        report.released = self.release_unused_assets();
        report.pending = self.assets.outstanding
            + self.assets.arrived.len()
            + self.assets.bind_queue.len()
            + self.assets.partial_binds.len()
            + self.assets.requested.len()
            + self.assets.upgrades.len()
            + self.assets.landing.len();
        report
    }

    /// Gives back what applied loads hold of the budget, a pump after the one
    /// that found them bound: the frame between them uploaded what they brought.
    fn release_landed(&mut self) {
        if self.assets.landing.is_empty() {
            return;
        }
        let waiting: HashSet<AssetId> = self
            .assets
            .bind_queue
            .iter()
            .copied()
            .chain(self.assets.partial_binds.iter().map(|partial| partial.id))
            .collect();
        let pumps = self.assets.pumps;
        self.assets.landing.retain_mut(|landing| {
            if waiting.contains(&landing.id) {
                return true;
            }
            *landing.bound_at.get_or_insert(pumps) == pumps
        });
    }

    /// Start the nearest requested loads, up to the in-flight cap; finer
    /// tiers only once no first tier waits.
    fn start_pending_loads(&mut self, report: &mut AssetPumpReport) {
        profiling::profile_scope!("Assets::start_pending_loads");
        // Backpressure: what loaded but is not bound yet counts against the
        // cap. Loads that finish faster than the frame binds them would pile up
        // their cooked data until the residency cache evicts the oldest of it
        // (which the bind then rebuilds on the frame thread).
        let backlog =
            self.assets.outstanding + self.assets.arrived.len() + self.assets.bind_queue.len();
        let free = self.assets.max_in_flight.saturating_sub(backlog);
        if free == 0 {
            return;
        }
        let upgrading = self.assets.requested.is_empty();
        let mut candidates: Vec<AssetId> = if upgrading {
            self.assets.upgrades.iter().copied().collect()
        } else {
            self.assets.requested.iter().copied().collect()
        };
        if candidates.is_empty() {
            return;
        }
        if candidates.len() > free {
            self.refresh_scores(&candidates);
            let scores = &self.assets.scores;
            candidates.sort_by(|a, b| {
                let key = |id: &AssetId| scores.get(id).copied().unwrap_or(UNRANKED);
                key(a).total_cmp(&key(b))
            });
            candidates.truncate(free);
        }
        for id in candidates {
            if upgrading {
                self.assets.upgrades.remove(&id);
                let ready = self
                    .assets
                    .entries
                    .get(&id)
                    .is_some_and(|entry| entry.state == AssetState::Ready && !entry.complete);
                // Nothing shows it any more: keep the coarse payload as it is.
                if !ready || self.imp_asset_ref_count(id) == 0 {
                    continue;
                }
                let tier = self.assets.entries[&id].tier + 1;
                if matches!(self.start_load(id, tier), LoadStart::Started) {
                    report.started += 1;
                }
            } else {
                self.assets.requested.remove(&id);
                match self.start_load(id, 0) {
                    LoadStart::Started => report.started += 1,
                    // No loader: failed on the spot, which its dependents see.
                    LoadStart::Failed => {
                        self.assets.bind_queue.push(id);
                        self.dependency_changed(id);
                    }
                    LoadStart::Undeclared => {}
                }
            }
        }
    }

    /// Score `ids` for loading order: the lowest score the priority function
    /// gives an entity that references the asset. Scores are kept until the
    /// asset completes and rescored every [`RESCORE_PUMPS`] pumps, since the
    /// camera moves; one walk of each bound component's column serves every
    /// id of its kind.
    fn refresh_scores(&mut self, ids: &[AssetId]) {
        profiling::profile_scope!("Assets::refresh_scores");
        let Some(priority) = self.assets.priority.clone() else {
            return;
        };
        let stale = self.assets.pumps - self.assets.scored_at >= RESCORE_PUMPS;
        let mut wanted: Vec<AssetId> = ids
            .iter()
            .copied()
            .filter(|id| stale || !self.assets.scores.contains_key(id))
            .collect();
        if stale {
            // Every kept score is from where the viewer was, so all of them
            // are redone. Only this moves `scored_at`: scoring a newly
            // requested asset must not put the rescore off, or a steady
            // stream of requests would leave the waiting ones ranked for a
            // place the viewer has left.
            self.assets.scored_at = self.assets.pumps;
            let asked: HashSet<AssetId> = wanted.iter().copied().collect();
            wanted.extend(self.assets.scores.keys().filter(|id| !asked.contains(id)));
        }
        if wanted.is_empty() {
            return;
        }
        let mut by_kind: HashMap<&'static str, HashSet<HandleId>> = HashMap::new();
        // An asset others need has no entity of its own: it ranks as the
        // nearest of what needs it, so those are scored too.
        let mut ranked: Vec<AssetId> = wanted.clone();
        let mut seen: HashSet<AssetId> = ranked.iter().copied().collect();
        let mut next = 0;
        while next < ranked.len() {
            for parent in self
                .assets
                .needed_by
                .get(&ranked[next])
                .into_iter()
                .flatten()
            {
                if seen.insert(*parent) {
                    ranked.push(*parent);
                }
            }
            next += 1;
        }
        let mut scored: HashMap<AssetId, f32> = ranked.iter().map(|id| (*id, UNRANKED)).collect();
        for id in &ranked {
            if let Some((kind, _)) = id.imp_source() {
                by_kind.entry(kind).or_default().insert(id.imp_handle());
            }
        }
        for (kind, handles) in by_kind {
            let extent = registries()
                .extents
                .read()
                .expect("asset extents poisoned")
                .get(kind)
                .copied();
            let kind_bindings = bindings()
                .read()
                .expect("asset bindings poisoned")
                .get(kind)
                .cloned()
                .unwrap_or_default();
            for binding in &kind_bindings {
                for (handle, entities) in self.entities_referencing((binding.component)(), &handles)
                {
                    let best = entities
                        .iter()
                        .filter_map(|&entity| priority(self, entity))
                        .fold(UNRANKED, f32::min);
                    let id = AssetId(handle.0);
                    let extent = extent.and_then(|extent| extent(id)).unwrap_or(1.0);
                    // Of one not ranked, the size says nothing.
                    let best = if best < UNRANKED { best / extent.max(1.0e-3) } else { best };
                    let slot = scored.entry(id).or_insert(UNRANKED);
                    *slot = slot.min(best);
                }
            }
        }
        // Parents come after what needs them in `ranked`.
        for id in ranked.iter().rev() {
            let best = self
                .assets
                .needed_by
                .get(id)
                .into_iter()
                .flatten()
                .filter_map(|parent| scored.get(parent))
                .fold(UNRANKED, |best, score| best.min(*score));
            let slot = scored.entry(*id).or_insert(UNRANKED);
            *slot = slot.min(best);
        }
        self.assets.scores.extend(scored);
    }

    /// At most `max` loads run at once (default twice the loader threads);
    /// the rest wait, nearest first. At least 1.
     fn imp_set_max_loads_in_flight(&mut self, max: usize) {
        self.assets.max_in_flight = max.max(1);
    }

    /// Where the viewer is, in world space: what a priority function
    /// ([`Self::set_asset_priority`]) measures distance from. Set it each
    /// frame; requests still waiting are rescored from it periodically.
     fn imp_set_asset_focus(&mut self, focus: [f64; 3]) {
        self.assets.focus = focus;
        self.assets.view = None;
    }

    /// Where the viewer is and what it sees, in world space: the focus plus
    /// the direction and field of view a priority function ranks by, so what is
    /// in view loads and uploads before what is behind the viewer.
     fn imp_set_asset_viewer(&mut self, view: AssetViewer) {
        self.assets.focus = view.eye;
        self.assets.view = Some(view);
    }

    /// Pump until no load is in flight, or `timeout` passes: for headless
    /// loading and tests. Superseded loads still running count as in
    /// flight, so every load started has finished when this returns `true`.
    /// Returns `false` on timeout.
     fn imp_resolve_assets_blocking(&mut self, timeout: std::time::Duration) -> bool {
        let deadline = std::time::Instant::now() + timeout;
        loop {
            let report = self.imp_pump_assets();
            // Settled: nothing loading, waiting, unapplied, unbound or left to
            // upgrade (every tier is loaded).
            if report.pending == 0 {
                // Staged textures are written whole: a caller that waits for
                // the world wants every texture in, not a frame's share.
                #[cfg(feature = "gpu")]
                self.imp_advance_texture_uploads(crate::gpu::UploadBudget {
                    bytes: usize::MAX,
                    time: None,
                });
                // One more pump binds anything the last one completed.
                return true;
            }
            if std::time::Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// Whether textures staged on the GPU mirror's store are still being
    /// written ([`Self::advance_texture_uploads`]). Cheap, `&self`.
     fn imp_texture_uploads_pending(&self) -> bool {
        #[cfg(feature = "gpu")]
        {
            if let Some(store) = self.gpu_mirror().and_then(|mirror| mirror.imp_texture_store()) {
                return store
                    .read()
                    .map(|store| store.has_staged_uploads())
                    .unwrap_or(false);
            }
        }
        false
    }

    /// Write staged textures within `budget`, most urgent first (the same
    /// ranking that orders loads: nearest the viewer, [`Self::set_asset_focus`]).
    /// The frame thread's half of a texture upload: the cook ran on a loader,
    /// the copy to the GPU happens here, a few block rows at a time.
    #[cfg(feature = "gpu")]
     fn imp_advance_texture_uploads(
        &mut self,
        budget: crate::gpu::UploadBudget,
    ) -> crate::gpu::UploadReport {
        profiling::profile_scope!("Assets::advance_texture_uploads");
        let Some(mirror) = self.gpu_mirror() else {
            return Default::default();
        };
        let Some(store) = mirror.imp_texture_store() else {
            return Default::default();
        };
        // A load's score is dropped when it completes, so a staged texture has
        // none: rank each by the viewer now (the same function and view that
        // order loads, so the nearest, and what is in view when the host says
        // which way it looks, is written first). Scores are kept for the
        // staged ones, rescored every few pumps as the camera moves.
        let staged: Vec<AssetId> = match store.read() {
            Ok(store) => store.imp_staged_keys().into_iter().map(AssetId).collect(),
            Err(_) => return Default::default(),
        };
        if staged.is_empty() {
            // Nothing to write, but a texture finished by a direct
            // `TextureStore::advance_uploads` may be waiting for its completion.
            let waiting = store.read().is_ok_and(|store| store.has_completed_uploads());
            if waiting {
                let completed = match store.write() {
                    Ok(mut store) => store.imp_take_completed(),
                    Err(_) => Vec::new(),
                };
                for done in completed {
                    done.run();
                }
            }
            return Default::default();
        }
        self.refresh_scores(&staged);
        let Some(mirror) = self.gpu_mirror() else {
            return Default::default();
        };
        let scores = &self.assets.scores;
        let priority = |key: u128| scores.get(&AssetId(key)).copied().unwrap_or(UNRANKED);
        let Ok(mut guard) = store.write() else {
            return Default::default();
        };
        let report = guard.imp_advance_uploads(
            mirror.queue(),
            budget,
            Some(&priority as &crate::gpu::UploadPriorityFn<'_>),
        );
        let waiting: HashSet<u128> = guard.imp_staged_keys().into_iter().collect();
        // Completions run with no store lock held: they take the shared-texture
        // table's lock, which is taken before the store's everywhere else.
        let completed = guard.imp_take_completed();
        drop(guard);
        for done in completed {
            done.run();
        }
        for id in staged {
            if !waiting.contains(&id.0) {
                self.assets.scores.remove(&id);
            }
        }
        report
    }

    /// Whether [`Self::pump_assets`] has anything to do: a load in flight,
    /// one requested, or an asset newly referenced. Cheap and `&self`, so a
    /// frame loop can skip taking the world mutably when it is `false`.
     fn imp_asset_work_pending(&self) -> bool {
        self.assets.outstanding > 0
            || self.imp_texture_uploads_pending()
            || !self.assets.requested.is_empty()
            || !self.assets.arrived.is_empty()
            || !self.assets.landing.is_empty()
            || !self.assets.bind_queue.is_empty()
            || !self.assets.partial_binds.is_empty()
            || !self.assets.upgrades.is_empty()
            || !self.assets.releasing.is_empty()
            || {
                let counts = self
                    .handle_counts
                    .lock()
                    .expect("World handle_counts: mutex poisoned");
                counts.has_touched_assets() || counts.has_unused_assets()
            }
    }

    /// How many pumps an asset stays out of use before its GPU textures are
    /// given back (see the module doc). Defaults to
    /// [`DEFAULT_ASSET_RELEASE_DELAY`].
     fn imp_set_asset_release_delay(&mut self, pumps: u64) {
        self.assets.release_delay = pumps;
    }

    /// Whether a component references `id`, or an asset in use needs it.
     fn imp_asset_in_use(&self, id: AssetId) -> bool {
        let mut pending = vec![id];
        let mut seen = HashSet::new();
        while let Some(id) = pending.pop() {
            if !seen.insert(id) {
                continue;
            }
            // References other than the ones assets hold are components'.
            let mut held = 0i64;
            for parent in self.assets.needed_by.get(&id).into_iter().flatten() {
                if let Some(composed) = self
                    .assets
                    .entries
                    .get(parent)
                    .and_then(|entry| entry.composed.as_ref())
                {
                    held += composed.needs.iter().filter(|need| **need == id).count() as i64;
                }
                pending.push(*parent);
            }
            if self.imp_asset_ref_count(id) > held {
                return true;
            }
        }
        false
    }

    /// Whether releasing `id` could free anything: the world's texture store
    /// holds slots for it, or it needs other assets.
    fn may_hold_gpu_forms(&self, id: AssetId) -> bool {
        #[cfg(feature = "gpu")]
        if self
            .gpu_mirror()
            .is_some_and(|mirror| crate::gpu::shared_textures::holds_asset(mirror, id))
        {
            return true;
        }
        self.assets
            .entries
            .get(&id)
            .and_then(|entry| entry.composed.as_ref())
            .is_some_and(|composed| !composed.needs.is_empty())
    }

    /// Give back the GPU forms of assets that stayed out of use long enough.
    /// Returns how many texture slots that freed.
    fn release_unused_assets(&mut self) -> usize {
        let unused = self
            .handle_counts
            .lock()
            .expect("World handle_counts: mutex poisoned")
            .take_unused_assets();
        let pump = self.assets.pumps;
        for handle in unused {
            let id = AssetId(handle.0);
            // With nothing to give back, now or through what it needs, there
            // is no wait and no pumps are asked for.
            if self.may_hold_gpu_forms(id) {
                self.assets.releasing.entry(id).or_insert(pump);
            }
        }
        let delay = self.assets.release_delay;
        let mut due: Vec<AssetId> = self
            .assets
            .releasing
            .iter()
            .filter(|(_, since)| pump.saturating_sub(**since) >= delay)
            .map(|(id, _)| *id)
            .collect();
        #[cfg_attr(not(feature = "gpu"), expect(unused_mut, reason = "only the GPU mirror releases anything"))]
        let mut released = 0;
        let mut seen = HashSet::new();
        while let Some(id) = due.pop() {
            self.assets.releasing.remove(&id);
            if !seen.insert(id) || self.imp_asset_in_use(id) {
                continue;
            }
            profiling::profile_scope!("Assets::release_unused");
            #[cfg(feature = "gpu")]
            if let Some(mirror) = self.gpu_mirror() {
                released += crate::gpu::shared_textures::release(mirror, id);
            }
            // What it needs may only have been in use through it.
            if let Some(composed) = self
                .assets
                .entries
                .get(&id)
                .and_then(|entry| entry.composed.as_ref())
            {
                due.extend(
                    composed
                        .needs
                        .iter()
                        .copied()
                        .filter(|need| !need.is_zero()),
                );
            }
        }
        released
    }

    /// Where `id` stands in this world.
     fn imp_asset_state(&self, id: AssetId) -> AssetState {
        self.assets
            .entries
            .get(&id)
            .map_or(AssetState::Unresolved, |entry| entry.state.clone())
    }

    fn imp_failed_assets(&self) -> Vec<FailedAsset> {
        let entries = &self.assets.entries;
        let has_failed = |id: &AssetId| {
            let entry = entries.get(id);
            entry.is_some_and(|entry| matches!(entry.state, AssetState::Failed(_)))
        };
        let mut failed: Vec<FailedAsset> = entries
            .iter()
            .filter_map(|(id, entry)| {
                let AssetState::Failed(reason) = &entry.state else {
                    return None;
                };
                let mut needs = entry.composed.iter().flat_map(|composed| &composed.needs);
                // Assets that need each other are all listed.
                let is_anothers =
                    needs.any(|need| has_failed(need) && !self.needs_asset(*need, *id));
                (!is_anothers && self.imp_asset_in_use(*id)).then(|| FailedAsset {
                    id: *id,
                    kind: entry.kind,
                    source: entry.source.clone(),
                    reason: reason.clone(),
                })
            })
            .collect();
        failed.sort_by(|a, b| (a.kind, &a.source).cmp(&(b.kind, &b.source)));
        failed
    }

    fn imp_asset_statuses(&self) -> Vec<AssetStatus> {
        let table = &self.assets;
        let held = table.entries.iter().map(|(&id, entry)| {
            let references = self.imp_asset_ref_count(id);
            let waiting = table.requested.contains(&id);
            let stage = match (&entry.state, &entry.payload) {
                (AssetState::Failed(reason), _) => AssetStage::Failed(reason.clone()),
                (AssetState::Ready, _) if !waiting => {
                    if self.imp_asset_in_use(id) {
                        AssetStage::Resident
                    } else {
                        AssetStage::Cached
                    }
                }
                (_, Some(_)) => AssetStage::Stale,
                (AssetState::Loading, None) => AssetStage::Loading,
                (_, None) => AssetStage::Waiting,
            };
            AssetStatus {
                id,
                kind: entry.kind,
                source: entry.source.clone(),
                stage,
                references,
                bytes: if entry.payload.is_some() {
                    entry.bytes
                } else {
                    0
                },
                version: entry.version,
            }
        });
        let gone = table
            .dropped
            .iter()
            .filter(|id| !table.entries.contains_key(id))
            .filter_map(|&id| {
                let (kind, source) = id.source()?;
                Some(AssetStatus {
                    id,
                    kind,
                    source,
                    stage: AssetStage::Evicted,
                    references: self.imp_asset_ref_count(id),
                    bytes: 0,
                    version: 0,
                })
            });
        let mut statuses: Vec<AssetStatus> = held.chain(gone).collect();
        statuses.sort_by(|a, b| (a.kind, &a.source).cmp(&(b.kind, &b.source)));
        statuses
    }

    fn imp_asset_users(&self, ids: &[AssetId]) -> Vec<Vec<Entity>> {
        // Which of `ids` a reference to each asset counts for.
        let mut counts_for: HashMap<HandleId, Vec<usize>> = HashMap::new();
        for (at, id) in ids.iter().enumerate() {
            let mut met = HashSet::from([*id]);
            let mut next = vec![*id];
            while let Some(id) = next.pop() {
                counts_for.entry(id.imp_handle()).or_default().push(at);
                let parents = self.assets.needed_by.get(&id).into_iter().flatten();
                next.extend(parents.filter(|parent| met.insert(**parent)));
            }
        }
        let mut users = vec![Vec::new(); ids.len()];
        if ids.is_empty() {
            return users;
        }
        let mut scratch = Vec::new();
        for arch in &self.archetypes {
            for (component, col) in arch.columns.iter().enumerate() {
                let Some(col) = col else { continue };
                let component = ComponentId(component as _);
                let Some(collect) = crate::handle_ledger::collect_fn_for(component) else {
                    continue;
                };
                for row in 0..col.len() {
                    scratch.clear();
                    // SAFETY: `row` is in `[0, col.len())` of this column, as in
                    // `entities_referencing`.
                    (collect)(unsafe { col.get_raw(row) }, &mut scratch);
                    let of = scratch.iter().filter_map(|handle| counts_for.get(handle));
                    for at in of.flatten() {
                        users[*at].push(arch.entities[row]);
                    }
                }
            }
        }
        for users in &mut users {
            users.sort_unstable_by_key(|entity: &Entity| entity.0);
            users.dedup();
        }
        users
    }

    /// How many times `id` has finished (re)loading in this world.
     fn imp_asset_version(&self, id: AssetId) -> u64 {
        self.assets
            .entries
            .get(&id)
            .map_or(0, |entry| entry.version)
    }

    /// How many component fields reference `id`.
     fn imp_asset_ref_count(&self, id: AssetId) -> i64 {
        self.imp_handle_ref_count(id.imp_handle())
    }

    /// Load `id` again at the next pump; its dependents are rebound when the
    /// new data arrives. A load already in flight becomes stale.
     fn imp_reload_asset(&mut self, id: AssetId) {
        if id.is_zero() {
            return;
        }
        if let Some(entry) = self.assets.entries.get_mut(&id) {
            // A newer request supersedes the one in flight.
            entry.token = entry.token.wrapping_add(1);
            entry.state = AssetState::Unresolved;
            entry.upgrading = false;
        }
        self.assets.upgrades.remove(&id);
        self.assets.requested.insert(id);
    }

    /// The source `source` changed: reload every asset this world resolved
    /// from it. Returns how many were queued.
     fn imp_asset_source_changed(&mut self, source: &str) -> usize {
        let ids: Vec<AssetId> = self
            .assets
            .entries
            .iter()
            .filter(|(_, entry)| &*entry.source == source)
            .map(|(id, _)| *id)
            .collect();
        for &id in &ids {
            self.imp_reload_asset(id);
        }
        ids.len()
    }

    /// Keep at most `bytes` of payloads no component references (see
    /// [`register_payload_size`]); the next [`Self::pump_assets`] that has
    /// work drops the ones referenced longest ago until they fit. Payloads
    /// components reference are never evicted. Defaults to
    /// [`DEFAULT_ASSET_CACHE_BUDGET`].
     fn imp_set_asset_cache_budget(&mut self, bytes: usize) {
        self.assets.budget = bytes;
    }

    /// Bytes of cached payloads no component references.
     fn imp_unreferenced_asset_bytes(&self) -> usize {
        self.assets
            .entries
            .iter()
            .filter(|(id, _)| self.imp_asset_ref_count(**id) == 0)
            .map(|(_, entry)| entry.bytes)
            .sum()
    }

    /// Note which assets components still reference, then drop unreferenced
    /// payloads, least recently referenced first, until they fit the budget.
    /// Returns how many were dropped.
    fn enforce_asset_cache_budget(&mut self) -> usize {
        profiling::profile_scope!("Assets::enforce_cache_budget");
        let pump = self.assets.pumps;
        let mut unreferenced: Vec<(u64, AssetId, usize)> = Vec::new();
        let mut cached = 0usize;
        let ids: Vec<AssetId> = self.assets.entries.keys().copied().collect();
        for id in ids {
            let referenced = self.imp_asset_ref_count(id) > 0;
            let entry = self.assets.entries.get_mut(&id).expect("listed entry");
            if referenced {
                entry.last_used = pump;
            } else if entry.bytes > 0 && entry.state != AssetState::Loading {
                cached += entry.bytes;
                unreferenced.push((entry.last_used, id, entry.bytes));
            }
        }
        if cached <= self.assets.budget {
            return 0;
        }
        unreferenced.sort_unstable();
        let mut evicted = 0;
        for (_, id, bytes) in unreferenced {
            if cached <= self.assets.budget {
                break;
            }
            self.drop_entry(id);
            cached -= bytes;
            evicted += 1;
        }
        evicted
    }

    /// Drop the payloads of assets no component references, keeping their
    /// identity (a later reference loads them again). Returns how many.
     fn imp_evict_unreferenced_assets(&mut self) -> usize {
        let unreferenced: Vec<AssetId> = self
            .assets
            .entries
            .iter()
            .filter(|(id, entry)| {
                entry.state != AssetState::Loading && self.imp_asset_ref_count(**id) == 0
            })
            .map(|(id, _)| *id)
            .collect();
        for &id in &unreferenced {
            self.drop_entry(id);
        }
        // Dropping one releases what it needed, which may now be unused.
        match unreferenced.len() {
            0 => 0,
            dropped => dropped + self.imp_evict_unreferenced_assets(),
        }
    }

    /// Forget `id`'s entry and give back the references it held.
    fn drop_entry(&mut self, id: AssetId) {
        let Some(entry) = self.assets.entries.remove(&id) else {
            return;
        };
        self.assets.dropped.insert(id);
        if let Some(composed) = entry.composed {
            self.set_needs(id, &composed.needs, &[]);
        }
    }

    /// Replace the references `parent` holds: `old` with `new`. What it
    /// newly needs is requested.
    fn set_needs(&mut self, parent: AssetId, old: &[AssetId], new: &[AssetId]) {
        {
            let mut counts = self
                .handle_counts
                .lock()
                .expect("World handle_counts: mutex poisoned");
            // Acquired before released, so one kept in both never reaches zero.
            for id in new.iter().filter(|id| !id.is_zero()) {
                counts.hold(id.imp_handle());
            }
            for id in old.iter().filter(|id| !id.is_zero()) {
                counts.let_go(id.imp_handle());
            }
        }
        for id in old {
            if let Some(parents) = self.assets.needed_by.get_mut(id) {
                parents.remove(&parent);
                if parents.is_empty() {
                    self.assets.needed_by.remove(id);
                }
            }
        }
        for &id in new.iter().filter(|id| !id.is_zero()) {
            self.assets.needed_by.entry(id).or_default().insert(parent);
            let unresolved = self
                .assets
                .entries
                .get(&id)
                .is_none_or(|entry| entry.state == AssetState::Unresolved);
            if unresolved {
                self.assets.requested.insert(id);
            }
        }
    }

    /// Whether `from` needs `target`, directly or through what it needs.
    fn needs_asset(&self, from: AssetId, target: AssetId) -> bool {
        let mut pending = vec![from];
        let mut seen = HashSet::new();
        while let Some(id) = pending.pop() {
            if id == target {
                return true;
            }
            if !seen.insert(id) {
                continue;
            }
            if let Some(composed) = self
                .assets
                .entries
                .get(&id)
                .and_then(|entry| entry.composed.as_ref())
            {
                pending.extend(composed.needs.iter().copied());
            }
        }
        false
    }

    /// The loader of a composed asset finished a tier.
    fn loaded_for_composing(
        &mut self,
        id: AssetId,
        raw: AssetPayload,
        raw_tier: u8,
        raw_complete: bool,
        needs: Vec<AssetId>,
    ) {
        if needs.iter().any(|&need| self.needs_asset(need, id)) {
            let Some(entry) = self.assets.entries.get_mut(&id) else {
                return;
            };
            tracing::warn!(kind = entry.kind, source = %entry.source, "asset needs itself");
            entry.version += 1;
            entry.state = AssetState::Failed(Arc::from("the asset needs itself"));
            entry.payload = None;
            entry.bytes = 0;
            entry.complete = true;
            self.assets.bind_queue.push(id);
            self.dependency_changed(id);
            return;
        }
        let Some(entry) = self.assets.entries.get_mut(&id) else {
            return;
        };
        let previous = entry.composed.take();
        let (old, token) = previous.map_or((Vec::new(), 0), |c| (c.needs, c.token));
        entry.composed = Some(Composed {
            raw,
            raw_tier,
            raw_complete,
            needs: needs.clone(),
            // Newer than any compose of the earlier payload still running.
            token: token + 1,
            composing: false,
            again: false,
        });
        self.set_needs(id, &old, &needs);
        self.compose_when_ready(id);
    }

    /// `id` changed: what needs it composes again.
    fn dependency_changed(&mut self, id: AssetId) {
        let parents: Vec<AssetId> = self
            .assets
            .needed_by
            .get(&id)
            .map(|parents| parents.iter().copied().collect())
            .unwrap_or_default();
        for parent in parents {
            self.compose_when_ready(parent);
        }
    }

    /// Start `id`'s compose step if everything it needs has loaded or failed.
    fn compose_when_ready(&mut self, id: AssetId) {
        let Some(entry) = self.assets.entries.get(&id) else {
            return;
        };
        let (kind, Some(composed)) = (entry.kind, entry.composed.as_ref()) else {
            return;
        };
        let mut complete = composed.raw_complete;
        let mut needs = Vec::with_capacity(composed.needs.len());
        for &need in &composed.needs {
            if need.is_zero() {
                needs.push(AssetDependency {
                    id: need,
                    state: AssetState::Failed(Arc::from("no asset")),
                    version: 0,
                    tier: 0,
                    complete: true,
                    payload: None,
                });
                continue;
            }
            let Some(other) = self.assets.entries.get(&need) else {
                return;
            };
            if !matches!(other.state, AssetState::Ready | AssetState::Failed(_)) {
                return;
            }
            complete &= other.complete;
            needs.push(AssetDependency {
                id: need,
                state: other.state.clone(),
                version: other.version,
                tier: other.tier,
                complete: other.complete,
                payload: other.payload.clone(),
            });
        }
        let Some(composer) = composer(kind) else {
            return;
        };
        let composed = self
            .assets
            .entries
            .get_mut(&id)
            .and_then(|entry| entry.composed.as_mut())
            .expect("checked above");
        if composed.composing {
            composed.again = true;
            return;
        }
        composed.composing = true;
        composed.token += 1;
        let (token, tier, raw) = (composed.token, composed.raw_tier, composed.raw.clone());
        self.assets.outstanding += 1;
        let sender = self.assets.sender.clone();
        run_load(Box::new(move || {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                (composer.compose)(&raw, &needs)
            }))
            .unwrap_or_else(|_| Err("the compose step panicked".to_owned()))
            .map(|payload| TierLoad {
                payload,
                last: complete,
            });
            let _ = sender.send(Completion {
                id,
                token,
                tier,
                composed: true,
                result,
                lease: None,
            });
        }));
    }

    /// Apply a finished compose step. `false` when a newer one superseded it.
    fn apply_composed(&mut self, completion: Completion) -> bool {
        let id = completion.id;
        let Some(entry) = self.assets.entries.get_mut(&id) else {
            return false;
        };
        let Some(composed) = entry.composed.as_mut() else {
            return false;
        };
        if composed.token != completion.token || !composed.composing {
            return false;
        }
        composed.composing = false;
        let again = std::mem::take(&mut composed.again);
        let raw_complete = composed.raw_complete;
        entry.version += 1;
        entry.tier = completion.tier;
        match completion.result {
            Ok(load) => {
                entry.bytes = payload_size(entry.kind, &load.payload);
                entry.state = AssetState::Ready;
                entry.payload = Some(load.payload);
                entry.complete = load.last;
            }
            Err(message) => {
                tracing::warn!(kind = entry.kind, source = %entry.source, %message, "asset failed to compose");
                entry.state = AssetState::Failed(Arc::from(message));
                entry.payload = None;
                entry.bytes = 0;
                entry.complete = true;
            }
        }
        if !raw_complete {
            self.assets.upgrades.insert(id);
        }
        if entry.complete {
            self.assets.scores.remove(&id);
        }
        self.assets.bind_queue.push(id);
        if again {
            self.compose_when_ready(id);
        }
        self.dependency_changed(id);
        true
    }

    /// Queue a worker load of `id`. An id whose kind has no loader is marked
    /// failed instead; an undeclared one is left unresolved.
    fn start_load(&mut self, id: AssetId, tier: u8) -> LoadStart {
        let Some((kind, source)) = id.imp_source() else {
            tracing::warn!(?id, "asset id was never declared; it cannot be loaded");
            return LoadStart::Undeclared;
        };
        let token = self.assets.next_token;
        self.assets.next_token += 1;
        let entry = self.assets.entries.entry(id).or_insert_with(|| Entry {
            kind,
            source: source.clone(),
            state: AssetState::Unresolved,
            version: 0,
            token,
            payload: None,
            bytes: 0,
            last_used: 0,
            tier: 0,
            complete: false,
            upgrading: false,
            composed: None,
        });
        entry.token = token;
        let loader = loaders()
            .read()
            .expect("asset loaders poisoned")
            .get(kind)
            .cloned();
        let Some(loader) = loader else {
            entry.version += 1;
            entry.state =
                AssetState::Failed(Arc::from(format!("no loader for asset kind `{kind}`")));
            entry.payload = None;
            return LoadStart::Failed;
        };
        if tier == 0 {
            entry.state = AssetState::Loading;
            entry.upgrading = false;
            entry.complete = false;
        } else {
            // The coarser payload stays bound while the finer tier loads.
            entry.upgrading = true;
        }
        self.assets.outstanding += 1;
        let sender = self.assets.sender.clone();
        let cost = registries()
            .load_costs
            .read()
            .expect("asset load costs poisoned")
            .get(kind)
            .copied();
        run_load(Box::new(move || {
            let bytes = cost.map_or(0, |cost| {
                std::panic::catch_unwind(|| cost(&source, tier)).unwrap_or(0)
            });
            crate::load_gate::admit(bytes, move |lease| {
                let result =
                    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| loader(&source, tier)))
                        .unwrap_or_else(|_| Err("the loader panicked".to_owned()));
                crate::load_gate::finished(&lease);
                let _ = sender.send(Completion {
                    id,
                    token,
                    tier,
                    composed: false,
                    result,
                    lease,
                });
            });
        }));
        LoadStart::Started
    }

    /// Bind every component that references any of `ids` to its entry.
    ///
    /// One walk of each bound component's column serves every asset of the
    /// kind, so a pump that completes N assets costs one pass over the
    /// entities, not N. The pump runs under the world's write lock: with each
    /// asset scanning every row itself, a level with thousands of assets and
    /// entities froze every reader for seconds.
    ///
    /// With a `deadline`, an asset whose dependents outlast it is bound as far
    /// as the time allows and the rest is kept for the next pump
    /// ([`Self::resume_partial_binds`]): the entities are checked against the
    /// clock after each entity, so one mesh shared by thousands of entities is
    /// not one frame-sized step (a bind costs microseconds and up; a clock read
    /// is tens of nanoseconds).
    fn bind_dependents(&mut self, ids: &HashSet<AssetId>, deadline: Option<Instant>) -> usize {
        profiling::profile_scope!("Assets::bind_dependents");
        // A new bind of an asset covers every dependent: what was waiting is moot.
        self.assets
            .partial_binds
            .retain(|partial| !ids.contains(&partial.id));
        let mut by_kind: HashMap<&'static str, Vec<AssetId>> = HashMap::new();
        for &id in ids {
            if let Some(entry) = self.assets.entries.get(&id) {
                by_kind.entry(entry.kind).or_default().push(id);
            }
        }
        let mut bound = 0;
        for (kind, kind_ids) in by_kind {
            let kind_bindings = bindings()
                .read()
                .expect("asset bindings poisoned")
                .get(kind)
                .cloned()
                .unwrap_or_default();
            let wanted: HashSet<HandleId> = kind_ids.iter().map(|id| id.imp_handle()).collect();
            let find_scope = profiling::interned_scope("Assets::find_referencing ", kind);
            let found: Vec<HashMap<HandleId, Vec<Entity>>> = kind_bindings
                .iter()
                .map(|binding| self.entities_referencing((binding.component)(), &wanted))
                .collect();
            drop(find_scope);
            let _apply_scope = profiling::interned_scope("Assets::apply_bindings ", kind);
            for id in kind_ids {
                let Some(entry) = self.assets.entries.get(&id) else {
                    continue;
                };
                let source = entry.source.clone();
                let state = entry.state.clone();
                let version = entry.version;
                let (tier, complete) = (entry.tier, entry.complete);
                let payload = entry.payload.clone();
                let view = AssetView {
                    id,
                    kind,
                    source: &source,
                    state: &state,
                    version,
                    tier,
                    complete,
                    payload: payload.as_ref(),
                };
                for (binding, found) in kind_bindings.iter().zip(&found) {
                    let Some(entities) = found.get(&id.imp_handle()) else {
                        continue;
                    };
                    for (at, &entity) in entities.iter().enumerate() {
                        if at >= 1 && deadline.is_some_and(|limit| Instant::now() >= limit) {
                            self.assets.partial_binds.push_back(PartialBind {
                                id,
                                kind,
                                binding: binding.clone(),
                                entities: entities[at..].iter().rev().copied().collect(),
                            });
                            break;
                        }
                        (binding.apply)(self, entity, &view);
                        bound += 1;
                    }
                }
            }
        }
        bound
    }

    /// Have [`Self::resume_partial_binds`] bind the loaded asset `id` to `holders`.
    fn queue_new_holders(&mut self, id: AssetId, holders: &[crate::handle_ledger::Holder]) {
        let Some(kind) = self.assets.entries.get(&id).map(|entry| entry.kind) else {
            return;
        };
        let bindings = bindings().read().expect("asset bindings poisoned");
        for binding in bindings.get(kind).into_iter().flatten() {
            let component = (binding.component)();
            let entities: Vec<Entity> = holders
                .iter()
                .rev()
                .filter(|(_, held_by)| *held_by == component)
                .map(|(entity, _)| *entity)
                .collect();
            if !entities.is_empty() {
                self.assets.partial_binds.push_back(PartialBind {
                    id,
                    kind,
                    binding: binding.clone(),
                    entities,
                });
            }
        }
    }

    /// Bind the new holders of loaded assets and the dependents an earlier
    /// pump left (see [`Self::bind_dependents`]), oldest first, until `deadline`. At least one entity is bound, so a pump
    /// always makes progress.
    fn resume_partial_binds(&mut self, deadline: Option<Instant>) -> usize {
        profiling::profile_scope!("Assets::resume_partial_binds");
        let mut bound = 0;
        while let Some(mut partial) = self.assets.partial_binds.pop_front() {
            let Some(entry) = self.assets.entries.get(&partial.id) else {
                continue;
            };
            // Loading again: when it is done every dependent is bound.
            if !matches!(entry.state, AssetState::Ready | AssetState::Failed(_)) {
                continue;
            }
            let source = entry.source.clone();
            let state = entry.state.clone();
            let payload = entry.payload.clone();
            let view = AssetView {
                id: partial.id,
                kind: partial.kind,
                source: &source,
                state: &state,
                version: entry.version,
                tier: entry.tier,
                complete: entry.complete,
                payload: payload.as_ref(),
            };
            let component = (partial.binding.component)();
            while let Some(entity) = partial.entities.pop() {
                if !self.names_asset(entity, component, partial.id) {
                    continue;
                }
                (partial.binding.apply)(self, entity, &view);
                bound += 1;
                if deadline.is_some_and(|limit| Instant::now() >= limit) {
                    break;
                }
            }
            if !partial.entities.is_empty() {
                self.assets.partial_binds.push_front(partial);
                break;
            }
        }
        bound
    }

    /// Whether `entity`'s `component` has a counted field naming `id`.
    fn names_asset(&self, entity: Entity, component: ComponentId, id: AssetId) -> bool {
        let Some(collect) = crate::handle_ledger::collect_fn_for(component) else {
            return false;
        };
        if !self.is_alive(entity) {
            return false;
        }
        let slot = &self.entity_slots[entity.index() as usize];
        let archetype = &self.archetypes[slot.archetype.0 as usize];
        let Some(Some(column)) = archetype.columns.get(component.0 as usize) else {
            return false;
        };
        // SAFETY: a live entity's row is in `[0, column.len())` of every column
        // of its archetype.
        let value = unsafe { column.get_raw(slot.row as usize) };
        crate::handle_ledger::with_scratch(|named| {
            (collect)(value, named);
            named.contains(&id.imp_handle())
        })
    }

    /// The entities whose `component` holds each of `wanted` in a counted
    /// field, found in one walk of the column.
    fn entities_referencing(
        &self,
        component: ComponentId,
        wanted: &HashSet<HandleId>,
    ) -> HashMap<HandleId, Vec<Entity>> {
        let mut found: HashMap<HandleId, Vec<Entity>> = HashMap::new();
        let Some(collect) = crate::handle_ledger::collect_fn_for(component) else {
            return found;
        };
        let mut scratch = Vec::new();
        for arch in &self.archetypes {
            let Some(Some(col)) = arch.columns.get(component.0 as usize) else {
                continue;
            };
            for row in 0..col.len() {
                // SAFETY: `row` is in `[0, col.len())` of this column, the
                // contract `handle_audit`'s identical walk relies on.
                let ptr = unsafe { col.get_raw(row) };
                scratch.clear();
                (collect)(ptr, &mut scratch);
                let entity = arch.entities[row];
                for handle in scratch.iter().filter(|h| wanted.contains(*h)) {
                    let list = found.entry(*handle).or_default();
                    if list.last() != Some(&entity) {
                        list.push(entity);
                    }
                }
            }
        }
        found
    }

}

pub(crate) const API_ASSETS_WORLD: pulsar_scenedb::assets::WorldAssetsFns = pulsar_scenedb::assets::WorldAssetsFns {
    pump_assets: <World as WorldAssetsImpl>::imp_pump_assets,
    pump_assets_within: <World as WorldAssetsImpl>::imp_pump_assets_within,
    set_max_loads_in_flight: <World as WorldAssetsImpl>::imp_set_max_loads_in_flight,
    set_asset_focus: <World as WorldAssetsImpl>::imp_set_asset_focus,
    set_asset_viewer: <World as WorldAssetsImpl>::imp_set_asset_viewer,
    resolve_assets_blocking: <World as WorldAssetsImpl>::imp_resolve_assets_blocking,
    texture_uploads_pending: <World as WorldAssetsImpl>::imp_texture_uploads_pending,
    #[cfg(feature = "gpu")]
    advance_texture_uploads: <World as WorldAssetsImpl>::imp_advance_texture_uploads,
    asset_work_pending: <World as WorldAssetsImpl>::imp_asset_work_pending,
    set_asset_release_delay: <World as WorldAssetsImpl>::imp_set_asset_release_delay,
    asset_in_use: <World as WorldAssetsImpl>::imp_asset_in_use,
    asset_state: <World as WorldAssetsImpl>::imp_asset_state,
    failed_assets: <World as WorldAssetsImpl>::imp_failed_assets,
    asset_statuses: <World as WorldAssetsImpl>::imp_asset_statuses,
    asset_users: <World as WorldAssetsImpl>::imp_asset_users,
    asset_version: <World as WorldAssetsImpl>::imp_asset_version,
    asset_ref_count: <World as WorldAssetsImpl>::imp_asset_ref_count,
    reload_asset: <World as WorldAssetsImpl>::imp_reload_asset,
    asset_source_changed: <World as WorldAssetsImpl>::imp_asset_source_changed,
    set_asset_cache_budget: <World as WorldAssetsImpl>::imp_set_asset_cache_budget,
    unreferenced_asset_bytes: <World as WorldAssetsImpl>::imp_unreferenced_asset_bytes,
    evict_unreferenced_assets: <World as WorldAssetsImpl>::imp_evict_unreferenced_assets,
};


/// `payload`'s size as its kind reports it, or 0.
fn payload_size(kind: &str, payload: &AssetPayload) -> usize {
    registries()
        .sizes
        .read()
        .expect("asset sizes poisoned")
        .get(kind)
        .map_or(0, |size| size(payload))
}



/// How many threads run loaders: half the machine's parallelism, at least 4,
/// so one slow load does not hold up the rest, but always two cores fewer than
/// the machine has. Those stay free for the frame thread, the renderer's
/// encoder threads and physics: a load is a cook, CPU work that would
/// otherwise preempt them and show up as frame-time spikes while a level
/// streams in. Loads beyond it queue.
pub fn asset_load_workers() -> usize {
    loader_count(std::thread::available_parallelism().map_or(8, |n| n.get()))
}

fn loader_count(cores: usize) -> usize {
    (cores / 2).max(4).min(cores.saturating_sub(2)).max(1)
}

#[cfg(test)]
mod loader_count_tests {
    #[test]
    fn loaders_leave_two_cores_to_the_frame() {
        let counts = [1, 2, 4, 6, 8, 16, 32].map(super::loader_count);
        assert_eq!(counts, [1, 1, 2, 4, 4, 8, 16]);
    }
}

/// Queue `job` on the loader threads, starting them on first use.
pub(crate) fn run_load(job: LoadJob) {
    static JOBS: std::sync::OnceLock<Sender<LoadJob>> = std::sync::OnceLock::new();
    let jobs = JOBS.get_or_init(|| {
        let (sender, receiver) = channel::<LoadJob>();
        let receiver = Arc::new(Mutex::new(receiver));
        for index in 0..asset_load_workers() {
            let receiver = receiver.clone();
            std::thread::Builder::new()
                .name(format!("scenedb-asset-load-{index}"))
                .spawn(move || loop {
                    let job = receiver.lock().expect("asset load queue poisoned").recv();
                    match job {
                        Ok(job) => job(),
                        Err(_) => return,
                    }
                })
                .expect("spawn asset loader thread");
        }
        sender
    });
    jobs.send(job).expect("asset loader threads are running");
}

pub(crate) const API_ASSETS_FREE: pulsar_scenedb::assets::AssetsFreeFns = pulsar_scenedb::assets::AssetsFreeFns {
    register_payload_size,
    compose_asset_now,
    registries,
    loaders,
    bindings,
    asset_load_workers,
    set_load_budget: crate::load_gate::set_load_budget,
    load_budget_use: crate::load_gate::load_budget_use,
    run_load,
};
