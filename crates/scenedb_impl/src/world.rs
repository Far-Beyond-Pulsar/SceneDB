#[allow(unused_imports)]
pub use pulsar_scenedb::world::*;
#[allow(unused_imports)]
use crate::imps::*;
use crate::archetype::{Archetype, ArchetypeId, ArchetypeKey};
use crate::component::{Column, Component, ComponentId, ErasedColumn};
use crate::entity::{Entity, EntitySlot};
use crate::replication::ChangeTracker;
use ahash::AHashMap;
use std::mem::MaybeUninit;
use std::any::Any;

/// Fixed-capacity, over-aligned scratch buffer for a single erased-component
/// move (swap-remove -> push) during archetype migration
/// ([`World::move_column_row`]), without a heap allocation.
///
/// `CAP = 128` bytes at `ALIGN = 16` covers the overwhelming majority of
/// real ECS components -- a 4x4 `f32` transform matrix is 64 bytes at
/// 4-byte alignment; ordinary game components (positions, velocities,
/// health, tags, small structs) are typically well under this. SIMD-shaped
/// types (`[f32; 4]`, etc.) never exceed 16-byte natural alignment on any
/// target this crate supports. A component whose size or alignment
/// requirement genuinely exceeds these bounds is rare, and
/// `move_column_row` falls back to the original heap-allocating path for
/// it -- correctness holds either way; only the common case skips the
/// allocator.
#[repr(align(16))]
struct MoveScratch {
    bytes: [MaybeUninit<u8>; Self::CAP],
}

impl MoveScratch {
    const CAP: usize = 128;
    const ALIGN: usize = 16;

    #[inline]
    fn new() -> Self {
        // SAFETY-adjacent note: `MaybeUninit<u8>` needs no initialization
        // (it is explicitly "possibly uninitialized"), so leaving every
        // byte uninitialized here is not itself unsafe -- only reading the
        // bytes before they've been written (which `move_column_row` never
        // does; it always writes via `swap_remove_into` before reading via
        // `push_from`) would be.
        Self {
            bytes: [MaybeUninit::uninit(); Self::CAP],
        }
    }

    #[inline]
    fn as_mut_ptr(&mut self) -> *mut u8 {
        self.bytes.as_mut_ptr() as *mut u8
    }

    #[inline]
    fn as_ptr(&self) -> *const u8 {
        self.bytes.as_ptr() as *const u8
    }
}



pub use crate::mut_guard::{Mut, MutDyn};
use crate::mut_guard::{HookSources, MutHooks};

pub(crate) trait WorldWorldImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_new() -> Self;
    #[cfg(feature = "telemetry")]
#[allow(dead_code, clippy::all)]
    fn imp_set_inspector_callback(&mut self, callback: Box<dyn Fn(&crate::WorldSnapshot) + Send + Sync>);
    #[cfg(feature = "telemetry")]
#[allow(dead_code, clippy::all)]
    fn notify_inspector(&self);
    #[cfg(feature = "telemetry")]
#[allow(dead_code, clippy::all)]
    fn imp_set_inspector_metadata_callback(&mut self, callback: Box<dyn Fn(&crate::WorldSnapshot) + Send + Sync>);
    #[cfg(feature = "telemetry")]
#[allow(dead_code, clippy::all)]
    fn imp_set_inspector_request_queue(&mut self, queue: std::sync::Arc<std::sync::Mutex<std::collections::VecDeque<Vec<u8>>>>);
    #[cfg(feature = "telemetry")]
#[allow(dead_code, clippy::all)]
    fn imp_set_inspector_response_callback(&mut self, callback: std::sync::Arc<dyn Fn(Vec<u8>) + Send + Sync>);
    #[cfg(feature = "telemetry")]
#[allow(dead_code, clippy::all)]
    fn service_inspector_requests(&self);
    #[allow(dead_code, clippy::all)]
    fn imp_new_with_change_tracker(tracker: crate::replication::SharedChangeTracker) -> Self;
    #[allow(dead_code, clippy::all)]
    fn imp_attach_change_tracker(&mut self, tracker: crate::replication::SharedChangeTracker);
    #[allow(dead_code, clippy::all)]
    fn imp_detach_change_tracker(&mut self) -> Option<crate::replication::SharedChangeTracker>;
    #[allow(dead_code, clippy::all)]
    fn imp_revision(&self) -> u64;
    #[allow(dead_code, clippy::all)]
    fn imp_open_change_cursor_id(&self, component: ComponentId) -> crate::change_journal::ChangeCursor;
    #[allow(dead_code, clippy::all)]
    fn imp_read_changes(&self, cursor: &mut crate::change_journal::ChangeCursor, out: &mut Vec<crate::change_journal::ComponentChange>) -> crate::change_journal::ChangeRead;
    #[allow(dead_code, clippy::all)]
    fn imp_set_object_resolver(&mut self, resolver: crate::object_subscriptions::ObjectResolver);
    #[allow(dead_code, clippy::all)]
    fn imp_object_of(&self, entity: Entity) -> Entity;
    #[allow(dead_code, clippy::all)]
    fn imp_unsubscribe_object(&mut self, id: crate::object_subscriptions::SubscriptionId) -> bool;
    #[allow(dead_code, clippy::all)]
    fn imp_object_subscribers(&self, entity: Entity) -> Option<(Entity, Vec<crate::object_subscriptions::ObjectCallback>)>;
    #[allow(dead_code, clippy::all)]
    fn imp_notify_object_write(&self, entity: Entity, component: ComponentId, kind: crate::change_journal::ComponentChangeKind);
    #[allow(dead_code, clippy::all)]
    fn imp_record_journal(&self, entity: Entity, component: ComponentId, kind: crate::change_journal::ComponentChangeKind);
    #[allow(dead_code, clippy::all)]
    fn imp_handle_ref_count(&self, id: crate::handle_ledger::HandleId) -> i64;
    #[allow(dead_code, clippy::all)]
    fn imp_handle_audit(&self) -> Vec<(crate::handle_ledger::HandleId, i64)>;
    #[cfg(feature = "gpu")]
#[allow(dead_code, clippy::all)]
    fn imp_attach_gpu_mirror(&mut self, mirror: crate::gpu::GpuMirrorHandle);
    #[cfg(feature = "gpu")]
#[allow(dead_code, clippy::all)]
    fn replay_gpu_mirror(&self);
    #[cfg(feature = "gpu")]
#[allow(dead_code, clippy::all)]
    fn imp_detach_gpu_mirror(&mut self) -> Option<crate::gpu::GpuMirrorHandle>;
    #[cfg(feature = "gpu")]
#[allow(dead_code, clippy::all)]
    fn imp_flush_gpu_mirror(&self, queue: &wgpu::Queue) -> Option<crate::gpu::SyncStats>;
    #[allow(dead_code, clippy::all)]
    fn imp_publish_inspector_snapshot(&self);
    #[cfg(feature = "gpu")]
#[allow(dead_code, clippy::all)]
    fn imp_touch_tier(&self, sel: crate::gpu::TierSelector, span: crate::gpu::TierSpan, target: crate::gpu::Tier) -> Result<(), crate::gpu::TierError>;
    #[cfg(feature = "gpu")]
#[allow(dead_code, clippy::all)]
    fn imp_release_tier(&self, sel: crate::gpu::TierSelector, span: crate::gpu::TierSpan) -> Result<(), crate::gpu::TierError>;
    #[cfg(feature = "gpu")]
#[allow(dead_code, clippy::all)]
    fn imp_reserve_gpu_mirror_capacity(&self, queue: &wgpu::Queue, n: u32) -> Option<Result<(), crate::gpu::CapacityError>>;
    #[cfg(feature = "gpu")]
#[allow(dead_code, clippy::all)]
    fn imp_shrink_gpu_mirror_to_fit(&self, queue: &wgpu::Queue, highest_live_row: u32, slack_factor: f32);
    #[allow(dead_code, clippy::all)]
    fn imp_assert_archetype_consistency(&self);
    #[allow(dead_code, clippy::all)]
    fn imp_reserve_entities(&mut self, count: u32);
    #[allow(dead_code, clippy::all)]
    fn imp_spawn(&mut self) -> Entity;
    #[allow(dead_code, clippy::all)]
    fn imp_spawn_tracked(&mut self, tracker: &mut ChangeTracker) -> Entity;
    #[allow(dead_code, clippy::all)]
    fn imp_spawn_inner(&mut self, tracker: Option<&mut ChangeTracker>) -> Entity;
    #[allow(dead_code, clippy::all)]
    fn imp_despawn(&mut self, entity: Entity) -> bool;
    #[allow(dead_code, clippy::all)]
    fn imp_despawn_tracked(&mut self, entity: Entity, tracker: &mut ChangeTracker) -> bool;
    #[allow(dead_code, clippy::all)]
    fn despawn_inner(&mut self, entity: Entity, tracker: Option<&mut ChangeTracker>) -> bool;
    #[allow(dead_code, clippy::all)]
    fn imp_is_alive(&self, entity: Entity) -> bool;
    #[allow(dead_code, clippy::all)]
    fn imp_has_column_id(arch: &Archetype, cid: ComponentId) -> bool;
    #[allow(dead_code, clippy::all)]
    fn imp_get_erased_mut(arch: &mut Archetype, cid: ComponentId) -> Option<&mut Box<dyn ErasedColumn>>;
    #[allow(dead_code, clippy::all)]
    fn imp_get_erased(arch: &Archetype, cid: ComponentId) -> Option<&Box<dyn ErasedColumn>>;
    #[allow(dead_code, clippy::all)]
    fn imp_set_column(arch: &mut Archetype, cid: ComponentId, col: Box<dyn ErasedColumn>);
    #[allow(dead_code, clippy::all)]
    fn collect_cids(arch: &Archetype) -> Vec<ComponentId>;
    #[allow(dead_code, clippy::all)]
    fn collect_cids_skip(arch: &Archetype, skip: ComponentId) -> Vec<ComponentId>;
    #[allow(dead_code, clippy::all)]
    fn imp_insert_dyn(&mut self, entity: Entity, value: Box<dyn Any + Send + Sync>) -> Result<ComponentId, InsertDynError>;
    #[allow(dead_code, clippy::all)]
    fn imp_remove_dyn(&mut self, entity: Entity, component: ComponentId) -> Option<Box<dyn Any + Send + Sync>>;
    #[allow(dead_code, clippy::all)]
    fn imp_has_component(&self, entity: Entity, component: ComponentId) -> bool;
    #[allow(dead_code, clippy::all)]
    fn imp_get_dyn(&self, entity: Entity, component: ComponentId) -> Option<&dyn Any>;
    #[allow(dead_code, clippy::all)]
    fn imp_get_dyn_mut(&mut self, entity: Entity, component: ComponentId) -> Option<MutDyn<'_>>;
    #[allow(dead_code, clippy::all)]
    fn imp_locate(&self, entity: Entity) -> Option<(ArchetypeId, usize)>;
    #[allow(dead_code, clippy::all)]
    fn force_spawn_in_archetype(&mut self, entity: Entity, key: ArchetypeKey, row_ops: impl FnMut(ComponentId) -> Option<crate::replication::RowOps>) -> Option<Entity>;
    #[allow(dead_code, clippy::all)]
    fn write_component_field(&mut self, entity: Entity, cid: ComponentId, decode_into: &(dyn Fn(&mut dyn ErasedColumn, usize, &[u8]) -> Result<(), crate::replication::ErrorCode>
              + Send
              + Sync), bytes: &[u8]) -> Result<(), crate::replication::ErrorCode>;
    #[allow(dead_code, clippy::all)]
    fn imp_get_or_create_archetype(&mut self, key: ArchetypeKey) -> ArchetypeId;
    #[allow(dead_code, clippy::all)]
    fn move_column_row(&mut self, old_arch_id: ArchetypeId, old_row: usize, new_arch_id: ArchetypeId, cid: ComponentId);
    #[allow(dead_code, clippy::all)]
    fn imp_migrate_row(&mut self, entity: Entity, old_arch_id: ArchetypeId, old_row: usize, new_arch_id: ArchetypeId);
    #[allow(dead_code, clippy::all)]
    fn imp_migrate_row_skip(&mut self, entity: Entity, old_arch_id: ArchetypeId, old_row: usize, new_arch_id: ArchetypeId, skip_cid: ComponentId);
}

impl WorldWorldImpl for World {
    /// Create an empty world with one empty archetype and no entities.
     fn imp_new() -> Self {
        let empty = Archetype::new_empty(ArchetypeId::EMPTY);
        let mut archetype_index = AHashMap::default();
        archetype_index.insert(ArchetypeKey(vec![]), ArchetypeId::EMPTY);
        Self {
            entity_slots: Vec::new(),
            free_slots: Vec::new(),
            archetypes: vec![empty],
            archetype_index,
            #[cfg(feature = "gpu")]
            gpu_mirror: None,
            change_tracker: None,
            #[cfg(feature = "telemetry")]
            inspector_callback: None,
            #[cfg(feature = "telemetry")]
            inspector_metadata_callback: None,
            #[cfg(feature = "telemetry")]
            inspector_last_publish: std::sync::Mutex::new(None),
            #[cfg(feature = "telemetry")]
            inspector_request_queue: None,
            #[cfg(feature = "telemetry")]
            inspector_response_callback: None,
            object_subscriptions: None,
            object_resolver: crate::object_subscriptions::entity_is_its_own_object,
            change_journals: std::sync::OnceLock::new(),
            handle_counts: std::sync::Arc::new(std::sync::Mutex::new(
                crate::handle_ledger::HandleCounts::default(),
            )),
            assets: <crate::assets::AssetTable as crate::assets::AssetTableDefaultImpl>::imp_fwd_default_default(),
            extensions: Default::default(),
            shared_stripes: Default::default(),
        }
    }

    /// Install an optional callback used by external SceneDB inspector bridges.
    /// The callback is invoked after public world mutations and GPU flushes.
    #[cfg(feature = "telemetry")]
     fn imp_set_inspector_callback(
        &mut self,
        callback: Box<dyn Fn(&crate::WorldSnapshot) + Send + Sync>,
    ) {
        self.inspector_callback = Some(callback);
    }

    #[cfg(feature = "telemetry")]
    fn notify_inspector(&self) {
        profiling::profile_scope_loc!("World::telemetry::notify_inspector");
        if let Some(callback) = &self.inspector_callback {
            let snapshot = self.imp_telemetry_snapshot();
            callback(&snapshot);
        }
        if let Some(callback) = &self.inspector_metadata_callback {
            let snapshot = self.imp_telemetry_snapshot_metadata();
            callback(&snapshot);
        }
    }

    /// Install the metadata-only callback used by live tooling. Unlike
    /// [Self::set_inspector_callback], this never traverses ECS rows.
    #[cfg(feature = "telemetry")]
     fn imp_set_inspector_metadata_callback(
        &mut self,
        callback: Box<dyn Fn(&crate::WorldSnapshot) + Send + Sync>,
    ) {
        self.inspector_metadata_callback = Some(callback);
    }

    /// Install the request half of the live inspector bridge. The queue is
    /// fed by the agent's shared-memory reader thread and drained only at an
    /// explicit frame boundary by [Self::publish_inspector_snapshot].
    #[cfg(feature = "telemetry")]
     fn imp_set_inspector_request_queue(
        &mut self,
        queue: std::sync::Arc<std::sync::Mutex<std::collections::VecDeque<Vec<u8>>>>,
    ) {
        self.inspector_request_queue = Some(queue);
    }

    /// Install the response sink used by the agent to publish selective
    /// detail responses. GPU responses are delivered later from a worker.
    #[cfg(feature = "telemetry")]
     fn imp_set_inspector_response_callback(
        &mut self,
        callback: std::sync::Arc<dyn Fn(Vec<u8>) + Send + Sync>,
    ) {
        self.inspector_response_callback = Some(callback);
    }

    #[cfg(feature = "telemetry")]
    fn service_inspector_requests(&self) {
        profiling::profile_scope_loc!("World::telemetry::service_inspector_requests");
        let Some(queue) = &self.inspector_request_queue else { return };
        let requests = {
            let mut queue = queue.lock().expect("SceneDB inspector request queue poisoned");
            queue.drain(..).take(8).collect::<Vec<_>>()
        };
        for bytes in requests {
            let request = match serde_json::from_slice::<crate::InspectorRequest>(&bytes) {
                Ok(request) => request,
                Err(error) => {
                    eprintln!("SceneDB inspector request decode failed: {error}");
                    continue;
                }
            };
            let cpu = request.cpu.as_ref().and_then(|request| self.imp_inspector_cpu_range(request));
            let cpu_ranges = request.cpu_ranges.as_ref().map(|ranges| {
                ranges
                    .iter()
                    .filter_map(|range| self.imp_inspector_cpu_range(range))
                    .collect::<Vec<_>>()
            });
            let callback = self.inspector_response_callback.clone();
            let request_id = request.request_id;
            let gpu_requested = request.gpu.is_some();
            if let Some(gpu_request) = request.gpu.clone() {
                #[cfg(feature = "gpu")]
                if let (Some(mirror), Some(callback)) = (self.gpu_mirror.clone(), callback.clone()) {
                    std::thread::Builder::new().name("scenedb-inspector-gpu-readback".into()).spawn(move || {
                        let result = mirror.store().buffer_registry().imp_key_named(&gpu_request.buffer)
                            .and_then(|key| {
                                let device = mirror.store().imp_device_arc();
                                let bytes = mirror.store().buffer_registry().imp_inspect_bytes_range(
                                    &device, mirror.queue(), key, gpu_request.byte_offset, gpu_request.byte_len,
                                )?;
                                Some(crate::InspectorGpuResponse {
                                    buffer: gpu_request.buffer,
                                    byte_offset: gpu_request.byte_offset,
                                    bytes_hex: bytes.iter().map(|byte| format!("{byte:02x}")).collect(),
                                    cell: gpu_request.cell,
                                })
                            });
                        let response = crate::InspectorResponse {
                            kind: "detail", request_id, cpu, cpu_ranges, gpu: result, error: None,
                        };
                        if let Ok(bytes) = serde_json::to_vec(&response) { callback(bytes); }
                    }).ok();
                    continue;
                }
            }
            if let Some(callback) = callback {
                let response = crate::InspectorResponse {
                    kind: "detail", request_id, cpu, cpu_ranges, gpu: None,
                    error: gpu_requested.then(|| "GPU mirror unavailable".to_owned()),
                };
                if let Ok(bytes) = serde_json::to_vec(&response) { callback(bytes); }
            }
        }
    }

    /// Like [`Self::new`], already wired to `tracker` — the constructor
    /// counterpart of [`Self::attach_change_tracker`], for a caller that
    /// knows its tracker up front (mirrors [`crate::SceneDb::new_with_gpu_mirror`]'s
    /// shape for the GPU mirror).
     fn imp_new_with_change_tracker(tracker: crate::replication::SharedChangeTracker) -> Self {
        let mut world = Self::imp_new();
        world.imp_attach_change_tracker(tracker);
        world
    }

    /// Attach a [`crate::replication::SharedChangeTracker`] so that every
    /// future `spawn`/`insert`/`remove`/`despawn`/`get_mut` call
    /// automatically records into it — no `_tracked`-suffixed call needed
    /// anywhere. Exactly the same shape as [`Self::attach_gpu_mirror`],
    /// applied to change tracking instead of GPU mirroring: before this,
    /// every mutating call site had to remember, on its own, whether *this*
    /// write needed tracking; now it's a property of whether a tracker is
    /// attached to the `World` at all.
    ///
    /// Existing `_tracked` methods (`insert_tracked`, etc, which take an
    /// explicit `&mut ChangeTracker` parameter) are unaffected by this —
    /// they keep recording into whatever tracker the caller passes them,
    /// independent of whatever is or isn't attached here.
    ///
    /// Idempotent: calling this again replaces the previous handle, it does
    /// not stack.
     fn imp_attach_change_tracker(&mut self, tracker: crate::replication::SharedChangeTracker) {
        self.change_tracker = Some(tracker);
    }

    /// Detach the change tracker, if any — subsequent plain
    /// `spawn`/`insert`/`remove`/`despawn`/`get_mut` calls stop recording
    /// (existing `_tracked` call sites are unaffected either way).
     fn imp_detach_change_tracker(&mut self) -> Option<crate::replication::SharedChangeTracker> {
        self.change_tracker.take()
    }

    /// Monotonic count of every mutation this world has recorded, or `0` when no
    /// change tracker is attached. Two equal readings mean nothing changed between
    /// them -- the cheap "is the world dirty?" check for idle frames and panels.
     fn imp_revision(&self) -> u64 {
        self.change_tracker.as_ref().map_or(0, |tracker| tracker.imp_revision())
    }

    /// Untyped [`Self::open_change_cursor`].
     fn imp_open_change_cursor_id(&self, component: ComponentId) -> crate::change_journal::ChangeCursor {
        let journals = self.change_journals.get_or_init(crate::change_journal::new_handle);
        crate::change_journal::lock(journals).open(component)
    }

    /// Append every change recorded for `cursor`'s component type since the
    /// cursor's last read to `out`, in order, and advance the cursor. Other
    /// readers are unaffected. Returns [`crate::change_journal::ChangeRead::Overflowed`]
    /// (appending nothing) when the journal evicted unread entries, or once
    /// for a cursor opened on another `World` (rebinding it here); rescan in
    /// that case.
     fn imp_read_changes(
        &self,
        cursor: &mut crate::change_journal::ChangeCursor,
        out: &mut Vec<crate::change_journal::ComponentChange>,
    ) -> crate::change_journal::ChangeRead {
        let journals = self.change_journals.get_or_init(crate::change_journal::new_handle);
        crate::change_journal::lock(journals).read(cursor, out)
    }

    /// Set how an entity maps to the object its components belong to (see
    /// [`crate::object_subscriptions`]). The default maps every entity to
    /// itself. A host keeping an object's components on their own entities
    /// maps those to their owner, so an object subscription covers them.
     fn imp_set_object_resolver(&mut self, resolver: crate::object_subscriptions::ObjectResolver) {
        self.object_resolver = resolver;
    }

    /// The object `entity` belongs to, by this world's resolver.
     fn imp_object_of(&self, entity: Entity) -> Entity {
        (self.object_resolver)(self, entity)
    }

    /// End a subscription. `false` if it already ended (unsubscribed, or its
    /// object despawned).
     fn imp_unsubscribe_object(&mut self, id: crate::object_subscriptions::SubscriptionId) -> bool {
        match &self.object_subscriptions {
            Some(handle) => crate::object_subscriptions::lock(handle).unsubscribe(id),
            None => false,
        }
    }

    /// The object `entity` belongs to and the callbacks watching it, or
    /// `None` when nobody watches it (always, in a world without
    /// subscriptions).
    fn imp_object_subscribers(
        &self,
        entity: Entity,
    ) -> Option<(Entity, Vec<crate::object_subscriptions::ObjectCallback>)> {
        let handle = self.object_subscriptions.as_ref()?;
        if crate::object_subscriptions::lock(handle).is_empty() {
            return None;
        }
        let object = (self.object_resolver)(self, entity);
        let callbacks = crate::object_subscriptions::lock(handle).callbacks(object);
        (!callbacks.is_empty()).then_some((object, callbacks))
    }

    /// Tell `entity`'s object subscribers that `component` changed; the
    /// value delivered is the stored one.
    fn imp_notify_object_write(&self, entity: Entity, component: ComponentId, kind: crate::change_journal::ComponentChangeKind) {
        if let Some((object, callbacks)) = self.imp_object_subscribers(entity) {
            crate::object_subscriptions::deliver(
                &callbacks,
                object,
                crate::object_subscriptions::ObjectChange {
                    entity,
                    component,
                    kind,
                    value: self.imp_get_dyn(entity, component),
                },
            );
        }
    }

    #[inline]
    fn imp_record_journal(
        &self,
        entity: Entity,
        component: ComponentId,
        kind: crate::change_journal::ComponentChangeKind,
    ) {
        if let Some(journals) = self.change_journals.get() {
            crate::change_journal::lock(journals).record(entity, component, kind);
        }
    }

    /// Current live reference count for `id` across every component in this
    /// `World` -- `0` for an id never acquired or already fully released.
    /// O(1): one lock + one `HashMap` probe, no scan. This is the FAST path;
    /// see [`Self::handle_audit`] for the independent ground-truth version
    /// tests cross-check it against.
     fn imp_handle_ref_count(&self, id: crate::handle_ledger::HandleId) -> i64 {
        self.handle_counts
            .lock()
            .expect("World handle_counts: mutex poisoned")
            .get(id)
    }

    /// Ground-truth handle-reference audit: walks every archetype and every
    /// row, re-collecting handle-typed (and content-id-linked) field values
    /// directly from live component data, and tallies them from scratch --
    /// deliberately NOT a dump of the incremental `handle_counts` table, so
    /// tests can use this to catch a real accounting bug in the fast path
    /// rather than only ever confirming the fast path agrees with itself.
    /// Not on any hot path: for tests and tooling, O(total component
    /// instances across the whole `World`).
    ///
    /// Returns only ids with a nonzero tally, sorted by `HandleId`'s bit
    /// pattern (deterministic order for snapshot-style test assertions).
     fn imp_handle_audit(&self) -> Vec<(crate::handle_ledger::HandleId, i64)> {
        let mut tally: std::collections::HashMap<crate::handle_ledger::HandleId, i64> =
            std::collections::HashMap::new();
        let mut scratch = Vec::new();
        for arch in &self.archetypes {
            for (i, col) in arch.columns.iter().enumerate() {
                let Some(col) = col else { continue };
                let Some(collect) = crate::handle_ledger::collect_fn_for(ComponentId(i as u32))
                else {
                    continue;
                };
                for row in 0..col.len() {
                    // SAFETY: `row` is in `[0, col.len())`, freshly queried
                    // from this exact column -- the same contract
                    // `despawn_inner`'s identical collector-walk loop
                    // relies on.
                    let ptr = unsafe { col.get_raw(row) };
                    scratch.clear();
                    (collect)(ptr, &mut scratch);
                    for &id in scratch.iter() {
                        if !id.is_zero() {
                            *tally.entry(id).or_insert(0) += 1;
                        }
                    }
                }
            }
        }
        let mut out: Vec<_> = tally.into_iter().filter(|(_, n)| *n != 0).collect();
        out.sort_by_key(|(id, _)| id.0);
        out
    }

    /// Attach a [`crate::gpu::GpuMirrorHandle`] so that every
    /// `insert`/`insert_dyn`/`get_mut`/`remove`/`despawn` automatically
    /// mirrors any `#[gpu]` fields of the affected component to its GPU
    /// buffer, at row = `entity.index()` -- no per-call opt-in needed.
    ///
    /// Attaching also initializes the mirror from the world's current
    /// contents: every component already present whose type has `#[gpu]`
    /// fields is written as a first insert (so `Once`-mode fields and the
    /// liveness mirror are populated too), auto-registering its buffers if
    /// nothing registered them. A world may therefore be populated before,
    /// after, or across a mirror attach with the same GPU result; no caller
    /// re-inserts anything to make existing data visible.
    ///
    /// Re-attaching a handle that shares state with the attached one (a
    /// clone of it) changes nothing and replays nothing. Attaching a
    /// different handle -- a new store, or a recreated device -- replaces
    /// the previous one and replays into the new one. Passing a handle backed
    /// by a smaller-capacity `SceneGpuStore` than a previous one is the
    /// caller's responsibility to avoid -- this method does no capacity
    /// reconciliation of its own.
    #[cfg(feature = "gpu")]
     fn imp_attach_gpu_mirror(&mut self, mirror: crate::gpu::GpuMirrorHandle) {
        profiling::profile_scope_loc!("World::attach_gpu_mirror");
        let unchanged = self
            .gpu_mirror
            .as_ref()
            .is_some_and(|current| current.imp_shares_state_with(&mirror));
        self.gpu_mirror = Some(mirror);
        if !unchanged {
            self.replay_gpu_mirror();
        }
    }

    /// Write every existing `#[gpu]`-bearing component to the attached
    /// mirror as a first insert. Generic over every registered GPU schema:
    /// it walks the world's columns and uses the same link-time dispatch an
    /// insert uses, so no list of types is involved.
    #[cfg(feature = "gpu")]
    fn replay_gpu_mirror(&self) {
        let Some(mirror) = &self.gpu_mirror else { return };
        for arch in &self.archetypes {
            if arch.entities.is_empty() {
                continue;
            }
            for &cid in &arch.active_cids {
                let Some(dispatches) = crate::gpu::world_mirror::dispatch_for(cid) else {
                    continue;
                };
                let Some(col) = Self::imp_get_erased(arch, cid) else { continue };
                for (row, &entity) in arch.entities.iter().enumerate() {
                    mirror
                        .generations()
                        .imp_note_gpu_bearing_insert(entity.index(), entity.generation());
                    // SAFETY: `row` < `arch.entities.len()` == `col.len()`,
                    // and each dispatch was registered under this column's
                    // own `ComponentId`.
                    for dispatch in dispatches {
                        dispatch(mirror, entity.index(), unsafe { col.get_raw(row) }, true);
                    }
                }
            }
        }
    }

    /// Detach the GPU mirror, if any — subsequent inserts stop writing to
    /// the GPU (existing GPU-side data is left as-is, now unmaintained).
    #[cfg(feature = "gpu")]
     fn imp_detach_gpu_mirror(&mut self) -> Option<crate::gpu::GpuMirrorHandle> {
        self.gpu_mirror.take()
    }

    /// Uploads every row queued since the last call — both `#[gpu(mirror =
    /// DirtyTracked)]` World-mirrored fields (the default `#[gpu]` mode) and,
    /// as of SceneDB#39, `#[gpu(mirror = Once)]` fields and the liveness/
    /// generation mirror, all of which now defer their writes here too
    /// instead of writing immediately inline with `spawn`/`insert`/`despawn`
    /// — coalesced into as few GPU writes as row adjacency allows. Call once
    /// per frame — the World-mirror analogue of the cell-mirrored path's own
    /// boundary-phase sync. `None` if no mirror is attached;
    /// `Some(SyncStats::default()-shaped)` (zero ranges/bytes) if one is
    /// attached but nothing was pending.
    #[cfg(feature = "gpu")]
     fn imp_flush_gpu_mirror(&self, queue: &wgpu::Queue) -> Option<crate::gpu::SyncStats> {
        profiling::profile_scope_loc!("World::flush_gpu_mirror");
        self.drain_shared_mirror();
        let stats = self.gpu_mirror.as_ref().map(|m| {
            let mut batch = crate::gpu::scatter_write::ScatterBatch::default();
            m.generations().flush(queue, &mut batch);
            m.store().flush_batch(queue, batch)
        });
        stats
    }

    /// Publish the current CPU and GPU state to an installed inspector bridge.
    /// Call this after the GPU flush has returned, never from inside a
    /// storage-locking operation.
     fn imp_publish_inspector_snapshot(&self) {
        profiling::profile_scope_loc!("World::publish_inspector_snapshot");
        #[cfg(feature = "telemetry")]
        {
        let now = std::time::Instant::now();
        {
            let mut last_publish = self.inspector_last_publish.lock().expect("inspector publish clock poisoned");
            if last_publish.is_some_and(|last| now.duration_since(last) < std::time::Duration::from_millis(100)) {
                return;
            }
            *last_publish = Some(now);
        }
        self.service_inspector_requests();
        self.notify_inspector();
        }
    }

    /// Tier demand verb (`touch(id | row, range | whole, target_tier)`),
    /// threaded to the attached mirror's store. Movement happens at the
    /// next [`Self::flush_gpu_mirror`] — see `gpu::tier`'s module doc for
    /// the full contract and the ordering promise. Requires a mirror to be
    /// attached; otherwise a loud [`TierError::NotConfigured`](crate::gpu::TierError)
    /// (a `World` with no GPU seam has no tiers to move).
    #[cfg(feature = "gpu")]
     fn imp_touch_tier(
        &self,
        sel: crate::gpu::TierSelector,
        span: crate::gpu::TierSpan,
        target: crate::gpu::Tier,
    ) -> Result<(), crate::gpu::TierError> {
        match &self.gpu_mirror {
            Some(m) => m.store().imp_touch_tier(sel, span, target),
            None => Err(crate::gpu::TierError::NotConfigured),
        }
    }

    /// Withdraw-demand counterpart to [`Self::touch_tier`] — see that
    /// method and `gpu::tier`'s module doc.
    #[cfg(feature = "gpu")]
     fn imp_release_tier(
        &self,
        sel: crate::gpu::TierSelector,
        span: crate::gpu::TierSpan,
    ) -> Result<(), crate::gpu::TierError> {
        match &self.gpu_mirror {
            Some(m) => m.store().imp_release_tier(sel, span),
            None => Err(crate::gpu::TierError::NotConfigured),
        }
    }

    /// Reserves capacity `n` on every registered World-mirrored GPU buffer
    /// right now, ahead of a known-size batch of upcoming inserts — moves
    /// what would otherwise be an unpredictable, mid-batch reallocation
    /// (a real GPU-to-GPU copy, potentially tens of milliseconds at
    /// AAA-relevant scale — see Helio#211's benchmark findings) off the
    /// per-insert critical path and onto this one, caller-controlled call.
    /// `None` if no mirror is attached (nothing to reserve on); `Some(Err(..))`
    /// if some registered column can't grow that far (e.g. the device's own
    /// `wgpu::Limits::max_buffer_size` — see
    /// `gpu::DynamicGpuBuffer::ensure_capacity`'s doc).
    ///
    /// Call this before a batch, not instead of sizing
    /// `register_gpu_columns_growable`'s `initial_capacity` sensibly — the
    /// two aren't redundant: `initial_capacity` is what a *fresh* `World`
    /// starts with, `reserve` is for growing an *already-running* `World`
    /// ahead of a specific future batch.
    #[cfg(feature = "gpu")]
     fn imp_reserve_gpu_mirror_capacity(
        &self,
        queue: &wgpu::Queue,
        n: u32,
    ) -> Option<Result<(), crate::gpu::CapacityError>> {
        self.gpu_mirror
            .as_ref()
            .map(|m| m.store().imp_reserve_world_mirror_capacity(queue, n))
    }

    /// Shrinks every registered World-mirrored GPU buffer to the smallest
    /// capacity that still covers `highest_live_row`, with `slack_factor`
    /// headroom (e.g. `1.5` = 50% extra room before the next growth).
    /// `highest_live_row` must come from the caller — `World` doesn't
    /// currently expose a ready-made "highest live `Entity::index()`" query
    /// on its own; a caller can compute one from `entity_slots.len()` minus
    /// its own trailing-freed-slot bookkeeping, or from whatever tracks
    /// object counts already. Call at a natural boundary (a level unload, a
    /// large despawn batch settling), not every frame — this is a real
    /// GPU-to-GPU copy per buffer that actually shrinks. No-op if no mirror
    /// is attached.
    #[cfg(feature = "gpu")]
     fn imp_shrink_gpu_mirror_to_fit(
        &self,
        queue: &wgpu::Queue,
        highest_live_row: u32,
        slack_factor: f32,
    ) {
        if let Some(mirror) = &self.gpu_mirror {
            mirror
                .store()
                .imp_shrink_world_mirror_to_fit(queue, highest_live_row, slack_factor);
        }
    }

    /// Debug assertion: every archetype's column lengths must equal its entity
    /// count.  Panics on the first mismatch.  Compiled out in release builds
    /// (the loop body becomes a no-op).
    #[inline]
     fn imp_assert_archetype_consistency(&self) {
        #[cfg(debug_assertions)]
        for arch in &self.archetypes {
            let elen = arch.entities.len();
            for (cidx, col) in arch.columns.iter().enumerate() {
                if let Some(c) = col {
                    assert_eq!(
                        c.len(),
                        elen,
                        "ArchetypeId({}) column[{}] len {} != entities.len {} (key={:?})",
                        arch.id.0,
                        cidx,
                        c.len(),
                        elen,
                        arch.key.0,
                    );
                }
            }
        }
    }

    /// Pre-allocate storage for `count` entities.  Call before a batch spawn
    /// loop to avoid repeated capacity-doubling reallocations of the slot vec
    /// and the empty archetype's entity vec.
     fn imp_reserve_entities(&mut self, count: u32) {
        profiling::profile_scope_loc!("World::reserve_entities");
        self.entity_slots.reserve(count as usize);
        self.archetypes[ArchetypeId::EMPTY.0 as usize]
            .entities
            .reserve(count as usize);
    }

    /// Allocate a new entity in the empty archetype.
    ///
    /// Recycles a free slot if one is available; otherwise extends the slot
    /// vec.  The returned handle includes a generation counter that allows
    /// [`is_alive`](Self::is_alive) to detect stale handles after despawn.
    ///
    /// Records into the attached [`crate::replication::SharedChangeTracker`]
    /// automatically, if one is attached ([`Self::attach_change_tracker`]) —
    /// no separate `_tracked` call needed for that; see [`Self::spawn_tracked`]
    /// only if you additionally need to record into a *different*,
    /// explicitly-held tracker.
     fn imp_spawn(&mut self) -> Entity {
        profiling::profile_scope_loc!("World::spawn");
        let entity = if let Some(shared) = self.change_tracker.clone() {
            let mut guard = shared.imp_lock();
            self.imp_spawn_inner(Some(&mut guard))
        } else {
            self.imp_spawn_inner(None)
        };
        entity
    }

    /// Like [`spawn`](Self::spawn) but also records the spawn in `tracker`.
    ///
    /// Redundant with plain [`Self::spawn`] once a change tracker is
    /// attached via [`Self::attach_change_tracker`] — in that case this
    /// records into the ATTACHED tracker (same as `spawn` would), not
    /// `tracker`, so the two spellings can't silently diverge once a
    /// `World` opts into automatic tracking. `tracker` is only actually
    /// used when nothing is attached, preserving this method's exact prior
    /// behavior for a `World` that never calls `attach_change_tracker`.
     fn imp_spawn_tracked(&mut self, tracker: &mut ChangeTracker) -> Entity {
        profiling::profile_scope_loc!("World::spawn_tracked");
        if let Some(shared) = self.change_tracker.clone() {
            let mut guard = shared.imp_lock();
            self.imp_spawn_inner(Some(&mut guard))
        } else {
            self.imp_spawn_inner(Some(tracker))
        }
    }

     fn imp_spawn_inner(&mut self, tracker: Option<&mut ChangeTracker>) -> Entity {
        let (idx, gen) = if let Some(idx) = self.free_slots.pop() {
            let slot = &mut self.entity_slots[idx as usize];
            slot.generation = slot.generation.wrapping_add(1);
            slot.archetype = ArchetypeId::EMPTY;
            (idx, slot.generation)
        } else {
            let idx = self.entity_slots.len() as u32;
            self.entity_slots.push(EntitySlot::empty(0));
            (idx, 0)
        };

        let entity = Entity::new(idx, gen);
        let empty = &mut self.archetypes[ArchetypeId::EMPTY.0 as usize];
        let row = empty.entities.len() as u32;
        empty.entities.push(entity);
        self.entity_slots[idx as usize].row = row;

        // GPU liveness mirror: deliberately NOT touched here (SceneDB#39).
        // A freshly spawned entity has no components yet, so at this point
        // there is no way to know whether it will ever carry a `#[gpu]`
        // field -- writing (or even queuing) a generation entry for every
        // spawn regardless would mean every entity in the World pays a
        // GPU-mirror cost the instant a mirror is attached, whether or not
        // it ever touches GPU-mirrored data. Instead, `insert_inner` queues
        // this row's generation the first time (if ever) it actually
        // receives a `#[gpu]`-bearing component -- see
        // `crate::gpu::world_mirror::GenerationMirror::note_gpu_bearing_insert`'s
        // doc for the full contract this splits across spawn/insert/despawn.

        if let Some(t) = tracker {
            t.imp_record_spawn(entity);
        }

        entity
    }

    /// Remove an entity and all its components from the world.
    ///
    /// Returns `false` if the entity was already dead (generation mismatch or
    /// out-of-bounds index).
    ///
    /// The entity's slot is recycled: the generation is incremented and the
    /// index is pushed onto the free list.  The entity's data is
    /// swap-removed from its archetype.
    ///
    /// Records into the attached change tracker automatically, same as
    /// [`Self::spawn`] — see that method's doc.
     fn imp_despawn(&mut self, entity: Entity) -> bool {
        profiling::profile_scope_loc!("World::despawn");
        let removed = if let Some(shared) = self.change_tracker.clone() {
            let mut guard = shared.imp_lock();
            self.despawn_inner(entity, Some(&mut guard))
        } else {
            self.despawn_inner(entity, None)
        };
        removed
    }

    /// Like [`despawn`](Self::despawn) but also records the despawn in
    /// `tracker`. Redundant with plain [`Self::despawn`] once a change
    /// tracker is attached — see [`Self::spawn_tracked`]'s doc for why.
     fn imp_despawn_tracked(&mut self, entity: Entity, tracker: &mut ChangeTracker) -> bool {
        profiling::profile_scope_loc!("World::despawn_tracked");
        if let Some(shared) = self.change_tracker.clone() {
            let mut guard = shared.imp_lock();
            return self.despawn_inner(entity, Some(&mut guard));
        }
        self.despawn_inner(entity, Some(tracker))
    }

    fn despawn_inner(&mut self, entity: Entity, tracker: Option<&mut ChangeTracker>) -> bool {
        if !self.imp_is_alive(entity) {
            return false;
        }
        // Object subscriptions, resolved while `entity` still places itself
        // in its object: its components' subscribers are told each removal,
        // and an object's own subscriptions end with it.
        let subscribers = self.imp_object_subscribers(entity);
        let ended = match &self.object_subscriptions {
            Some(handle) => crate::object_subscriptions::lock(handle).end(entity),
            None => Vec::new(),
        };
        let (arch_id, row) = {
            let s = &self.entity_slots[entity.index() as usize];
            (s.archetype, s.row as usize)
        };

        // Var-len GPU-pool despawn release (SceneDB#57): free every
        // Vec<T>-typed #[gpu] field's pool allocation the dying entity
        // held, interned or not. Keyed by `entity.index()` -- NOT the
        // archetype `row` above -- because that's what every GPU-mirror
        // row-indexed structure (the handle-table column, an
        // `InternedVarLenPool`'s own row shadow) is keyed by; it's stable
        // across archetype migration, which archetype row is not. Must run
        // before `remove_row` below for the same "the moved entity that
        // replaces this row is a different story" reason the handle-count
        // block below it does -- though in practice this dispatch reads
        // only GPU-mirror-side shadows, never the CPU archetype column
        // itself, so the ordering constraint here is about not racing a
        // LATER despawn of the row that replaces this one, not about this
        // row's own CPU data.
        #[cfg(feature = "gpu")]
        if let Some(mirror) = &self.gpu_mirror {
            let arch = &self.archetypes[arch_id.0 as usize];
            for (i, col) in arch.columns.iter().enumerate() {
                if col.is_some() {
                    let cid = ComponentId(i as u32);
                    for release in crate::gpu::world_mirror::release_dispatch_for(cid).unwrap_or_default() {
                        release(mirror, entity.index());
                    }
                    // Zero the departed component's GPU rows: consumers
                    // reading these buffers by row must not keep seeing it.
                    for clear in crate::gpu::world_mirror::clear_dispatch_for(cid).unwrap_or_default() {
                        clear(mirror, entity.index());
                    }
                }
            }
        }

        // Handle-count despawn fast path: collect EVERY handle field of
        // EVERY component the dying entity carries -- across all of its
        // archetype's columns, in one pass -- and release the whole set
        // ONCE. Must run BEFORE `remove_row` below (that swap-removes the
        // dying row's values out from under us; the moved entity that
        // replaces it is a different story and must not be touched).
        // Duplicates in the slice are meaningful: two components on one
        // entity referencing the same content release TWO references --
        // multiset semantics (see `handle_ledger`'s module doc); this site
        // only reports faithfully. One `HashMap` probe per column type;
        // types without handle/content-id-linked fields miss and cost
        // nothing beyond it.
        {
            let arch = &self.archetypes[arch_id.0 as usize];
            crate::handle_ledger::with_scratch(|dying| {
                for (i, col) in arch.columns.iter().enumerate() {
                    if let Some(col) = col {
                        if let Some(collect) =
                            crate::handle_ledger::collect_fn_for(ComponentId(i as u32))
                        {
                            // SAFETY: `row` indexes a live row of this
                            // exact column: the entity was alive when we
                            // read `(arch_id, row)` above, and
                            // `Archetype::remove_row` (which would shift
                            // rows) has not run yet.
                            let value_ptr = unsafe { col.get_raw(row) };
                            (collect)(value_ptr, dying);
                        }
                    }
                }
                if !dying.is_empty() {
                    // Zero-value convention enforced AT THE BOUNDARY (the
                    // last place it can be): default/never-set fields
                    // collected above must never reach the count table as
                    // fake references. `retain` is in-place -- no
                    // allocation, which keeps this whole path inside the
                    // no-alloc steady-state guarantee.
                    dying.retain(|id| !id.is_zero());
                    if !dying.is_empty() {
                        let mut counts = self
                            .handle_counts
                            .lock()
                            .expect("World handle_counts: mutex poisoned");
                        crate::handle_ledger::release_row(&mut counts, dying);
                    }
                }
            });
        }

        let swapped = self.archetypes[arch_id.0 as usize].remove_row(row);
        if let Some(moved) = swapped {
            self.entity_slots[moved.index() as usize].row = row as u32;
        }
        let slot = &mut self.entity_slots[entity.index() as usize];
        slot.generation = slot.generation.wrapping_add(1);
        let new_generation = slot.generation;
        self.free_slots.push(entity.index());

        // GPU liveness mirror: queue the FRESHLY-BUMPED generation, not
        // `entity`'s own (now-dead) one -- a reader still holding `entity`
        // must see a mismatch against this row going forward, exactly what
        // CPU-side `is_alive` already guarantees for `entity.generation()`
        // vs. `entity_slots[idx].generation`. A genuine no-op (SceneDB#39)
        // if this row never received a `#[gpu]`-bearing component in the
        // first place -- see `GenerationMirror::note_despawn`'s doc. Queued
        // for the next `flush_gpu_mirror`, not written immediately; the
        // "reader must see a mismatch going forward" guarantee only needs to
        // hold by the next point anything actually reads GPU-mirrored state,
        // which is already gated on a flush having happened (same standing
        // assumption every other World-mirrored write in this crate rests
        // on).
        #[cfg(feature = "gpu")]
        if let Some(mirror) = &self.gpu_mirror {
            mirror
                .generations()
                .note_despawn(entity.index(), new_generation);
        }

        if let Some(t) = tracker {
            // One removal per component the entity actually had, recorded
            // before the archetype-level row drop above makes that
            // information unrecoverable -- `active_cids` is the archetype's
            // own (row-independent) schema, so reading it here (after
            // `remove_row`) is exactly as valid as reading it before; this
            // whole entity is dead either way by the time anyone drains
            // this list. Same "unambiguous, per-component-type" contract
            // `remove_inner` uses for the single-component case -- see
            // `ChangeTracker::component_removals`'s doc.
            for &cid in &self.archetypes[arch_id.0 as usize].active_cids {
                t.imp_record_component_removal(entity, cid);
            }
            t.imp_record_despawn(entity);
        }

        // Change journals: one final `Removed` per component the entity
        // actually had (same `active_cids` read as the tracker block above).
        if let Some(journals) = self.change_journals.get() {
            let mut journals = crate::change_journal::lock(journals);
            for &cid in &self.archetypes[arch_id.0 as usize].active_cids {
                journals.record(entity, cid, crate::change_journal::ComponentChangeKind::Removed);
            }
        }

        if let Some((object, callbacks)) = subscribers {
            for &cid in &self.archetypes[arch_id.0 as usize].active_cids {
                crate::object_subscriptions::deliver(
                    &callbacks,
                    object,
                    crate::object_subscriptions::ObjectChange {
                        entity,
                        component: cid,
                        kind: crate::change_journal::ComponentChangeKind::Removed,
                        value: None,
                    },
                );
            }
        }
        for callback in ended {
            callback(entity, &crate::object_subscriptions::ObjectEvent::Despawned);
        }

        true
    }

    /// Returns `true` if `entity` is still alive.
    ///
    /// Checks that the slot exists (index in bounds) and that the stored
    /// generation matches the entity handle's generation â€” meaning the slot
    /// hasn't been recycled since the handle was created.
    #[inline]
     fn imp_is_alive(&self, entity: Entity) -> bool {
        self.entity_slots
            .get(entity.index() as usize)
            .map(|s| s.generation == entity.generation())
            .unwrap_or(false)
    }

    /// Fast path: check whether archetype `arch_id` has a column at `cid`.
    #[inline]
    fn imp_has_column_id(arch: &Archetype, cid: ComponentId) -> bool {
        let idx = cid.0 as usize;
        idx < arch.columns.len() && arch.columns[idx].is_some()
    }

    /// Get a mutable reference to the `ErasedColumn` at `cid` in `arch`.
    #[inline]
    fn imp_get_erased_mut(
        arch: &mut Archetype,
        cid: ComponentId,
    ) -> Option<&mut Box<dyn ErasedColumn>> {
        arch.columns
            .get_mut(cid.0 as usize)
            .and_then(|c| c.as_mut())
    }

    /// Get a shared reference to the `ErasedColumn` at `cid` in `arch`.
    #[inline]
    fn imp_get_erased(arch: &Archetype, cid: ComponentId) -> Option<&Box<dyn ErasedColumn>> {
        arch.columns.get(cid.0 as usize).and_then(|c| c.as_ref())
    }

    /// Ensure the columns vec is large enough for `cid`, then set it.
    #[inline]
    fn imp_set_column(arch: &mut Archetype, cid: ComponentId, col: Box<dyn ErasedColumn>) {
        let idx = cid.0 as usize;
        for _ in arch.columns.len()..=idx {
            arch.columns.push(None);
        }
        arch.columns[idx] = Some(col);
    }

    /// Collect all CIDs that have a column in this archetype (for migration).
    fn collect_cids(arch: &Archetype) -> Vec<ComponentId> {
        arch.columns
            .iter()
            .enumerate()
            .filter(|(_, col)| col.is_some())
            .map(|(i, _)| ComponentId(i as u32))
            .collect()
    }

    /// Collect all CIDs except `skip` (for migration skip).
    fn collect_cids_skip(arch: &Archetype, skip: ComponentId) -> Vec<ComponentId> {
        arch.columns
            .iter()
            .enumerate()
            .filter(|(i, col)| col.is_some() && ComponentId(*i as u32) != skip)
            .map(|(i, _)| ComponentId(i as u32))
            .collect()
    }

    /// Insert a component value whose type is known only at run time.
    ///
    /// The value goes through the same insert path as [`Self::insert`]:
    /// GPU-mirror dispatch (including `#[gpu]` auto-registration), the
    /// handle ledger, the change tracker and change journals
    /// all observe it exactly as they would a typed insert of the same value.
    /// An existing value of the same type on `entity` is replaced in place.
    ///
    /// The value's concrete type must have been registered with
    /// [`crate::component::register_component`]; that is where the column
    /// constructor for a first value of the type comes from.
    ///
    /// Returns the inserted component's [`ComponentId`]. On failure the
    /// value is handed back inside the error, untouched.
     fn imp_insert_dyn(
        &mut self,
        entity: Entity,
        value: Box<dyn Any + Send + Sync>,
    ) -> Result<ComponentId, InsertDynError> {
        profiling::profile_scope_loc!("World::insert_dyn");
        if !self.imp_is_alive(entity) {
            return Err(InsertDynError::DeadEntity { entity, value });
        }
        let Some(info) = crate::component::erased_info((*value).type_id()) else {
            return Err(InsertDynError::Unregistered { value });
        };
        let cid = info.id;
        let source = ErasedInsert { info, value };
        if let Some(shared) = self.change_tracker.clone() {
            let mut guard = shared.imp_lock();
            self.insert_core(entity, source, Some(&mut guard));
        } else {
            self.insert_core(entity, source, None);
        }
        Ok(cid)
    }

    /// Remove `component` from `entity` without knowing its type, returning
    /// the owned value boxed.
    ///
    /// Runs the same removal path as [`Self::remove`]: the GPU row is
    /// cleared and var-len allocations released, the handle ledger releases
    /// the value's handles, and the change tracker and change journals
    /// record the removal. `None` if `entity` is dead or
    /// does not have `component`.
     fn imp_remove_dyn(
        &mut self,
        entity: Entity,
        component: ComponentId,
    ) -> Option<Box<dyn Any + Send + Sync>> {
        profiling::profile_scope_loc!("World::remove_dyn");
        let take = |col: &mut dyn ErasedColumn, row: usize| col.swap_remove_boxed(row);
        let ptr = |value: &Box<dyn Any + Send + Sync>| &**value as *const dyn Any as *const ();
        fn any(value: &Box<dyn Any + Send + Sync>) -> &dyn Any {
            &**value
        }
        if let Some(shared) = self.change_tracker.clone() {
            let mut guard = shared.imp_lock();
            self.remove_core(entity, component, Some(&mut guard), take, ptr, any)
        } else {
            self.remove_core(entity, component, None, take, ptr, any)
        }
    }

    /// Whether `entity` is alive and currently has the component `component`.
     fn imp_has_component(&self, entity: Entity, component: ComponentId) -> bool {
        self.imp_locate(entity)
            .is_some_and(|(arch, _)| Self::imp_has_column_id(&self.archetypes[arch.0 as usize], component))
    }

    /// Shared, type-erased access to `entity`'s `component`: a `&dyn Any`
    /// of the component's own type (so `downcast_ref::<T>()` works).
    /// `None` if the entity is dead or lacks the component.
     fn imp_get_dyn(&self, entity: Entity, component: ComponentId) -> Option<&dyn Any> {
        let (arch, row) = self.imp_locate(entity)?;
        Self::imp_get_erased(&self.archetypes[arch.0 as usize], component).map(|col| col.get_any(row))
    }

    /// Mutable, type-erased access to `entity`'s `component`. The returned
    /// [`MutDyn`] fires write hooks (GPU mirror, change tracker,
    /// change journals, handle ledger) when mutable access is requested. Use
    /// `downcast_ref` for reads that should not report a mutation.
     fn imp_get_dyn_mut(&mut self, entity: Entity, component: ComponentId) -> Option<MutDyn<'_>> {
        let (arch, row) = self.imp_locate(entity)?;
        let subscribers = self.imp_object_subscribers(entity);
        let value = Self::imp_get_erased_mut(&mut self.archetypes[arch.0 as usize], component)
            .map(|col| col.get_any_mut(row))?;
        let value_ptr: *const dyn Any = &*value;
        let hooks = MutHooks::imp_new(
            HookSources {
                #[cfg(feature = "gpu")]
                gpu_mirror: self.gpu_mirror.as_ref(),
                change_tracker: self.change_tracker.as_ref(),
                                change_journals: &self.change_journals,
                handle_counts: &self.handle_counts,
                subscribers,
            },
            entity,
            component,
            value_ptr as *const (),
            value_ptr,
        );
        Some(MutDyn::new(value, hooks))
    }

    /// `(archetype, row)` of a live entity.
    #[inline]
    fn imp_locate(&self, entity: Entity) -> Option<(ArchetypeId, usize)> {
        if !self.imp_is_alive(entity) {
            return None;
        }
        let slot = &self.entity_slots[entity.index() as usize];
        Some((slot.archetype, slot.row as usize))
    }

    /// Spawn `entity` at its EXACT wire index+generation, directly into the
    /// archetype identified by `key`, using `row_ops` to construct any
    /// column the archetype doesn't already have and to fill a placeholder
    /// row in every column of that archetype.
    ///
    /// Used by [`crate::replication::Delta::apply`]: replicated entity
    /// handles are shared verbatim between peers (see `Entity::bits`/
    /// `from_bits` and the replication module doc's "Endianness is a
    /// non-concern" tenet), so a replicated spawn must land at the same
    /// slot the wire value encodes, not the next locally-available one. If
    /// that slot is already live under a different occupant, the incoming
    /// spawn is authoritative and the old occupant is despawned first.
    ///
    /// Every column of the destination archetype (not just the ones newly
    /// created) is grown by one row via its
    /// [`crate::replication::RowOps::push_default`] — a real `T::default()`
    /// push, not a raw byte fill, so this is sound for ANY component type
    /// that implements `Default` (not just `Pod` ones).
    /// [`crate::replication::Delta::apply`] overwrites the real values
    /// afterward via `component_deltas`.
    ///
    /// Returns `None` (leaving the archetype registered but without the
    /// entity) if `row_ops` can't produce ops for one of `key`'s component
    /// ids, **or** if placing `entity` would grow `entity_slots` by more
    /// than `MAX_SLOT_GROWTH_PER_SPAWN` in this one call (see that local
    /// constant's doc, below — a wire-supplied index near `u32::MAX` must
    /// not be able to force a multi-gigabyte allocation).
     fn force_spawn_in_archetype(
        &mut self,
        entity: Entity,
        key: ArchetypeKey,
        mut row_ops: impl FnMut(ComponentId) -> Option<crate::replication::RowOps>,
    ) -> Option<Entity> {
        let idx = entity.index();
        let gen = entity.generation();

        // `idx` is wire-supplied (`Entity::index()` off a replicated,
        // attacker-controlled `Delta::spawned` entry) and the loop below
        // must grow `entity_slots`/`free_slots` to at least `idx + 1` to
        // place the entity there. Unbounded, that lets a single spawn with
        // an index near `u32::MAX` force a huge allocation before a single
        // real entity has been created — confirmed by fuzzing
        // (`delta_apply`'s `oom-*` crash artifacts): a wire index of
        // ~4.06e9 drove `entity_slots`'s `Vec<EntitySlot>` (12 bytes/elem)
        // to a real `malloc(6_442_450_944)` — a single ~6 GiB reallocation
        // (`Vec`'s doubling growth landing on 2^29 elements) — before any
        // of the earlier, smaller reallocations even had a chance to fail
        // gracefully.
        //
        // Bounding *this call's* growth (not the world's total size) is
        // the right invariant: a legitimately large, long-lived world
        // still reaches millions of entity slots over its lifetime just
        // fine, because that growth happens incrementally — one entity at
        // a time, across many separate `Delta`s — never as one call
        // demanding millions of new slots at once the way a single
        // malicious spawn does.
        const MAX_SLOT_GROWTH_PER_SPAWN: u32 = 1 << 20; // ~1M slots, ~12 MiB of EntitySlot
        let current_len = self.entity_slots.len() as u32;
        if idx > current_len && idx - current_len > MAX_SLOT_GROWTH_PER_SPAWN {
            return None;
        }

        while (self.entity_slots.len() as u32) <= idx {
            let new_idx = self.entity_slots.len() as u32;
            self.entity_slots.push(EntitySlot::empty(0));
            self.free_slots.push(new_idx);
        }
        if !self.free_slots.contains(&idx) {
            // `idx` is currently live under some other occupant — the
            // incoming delta is authoritative.
            let old_gen = self.entity_slots[idx as usize].generation;
            self.imp_despawn(Entity::new(idx, old_gen));
        }
        self.free_slots.retain(|&s| s != idx);
        self.entity_slots[idx as usize] = EntitySlot {
            generation: gen,
            archetype: ArchetypeId::EMPTY,
            row: 0,
        };

        let arch_id = self.imp_get_or_create_archetype(key.clone());
        for &cid in &key.0 {
            if !Self::imp_has_column_id(&self.archetypes[arch_id.0 as usize], cid) {
                let ops = row_ops(cid)?;
                let col = (ops.new_column)();
                Self::imp_set_column(&mut self.archetypes[arch_id.0 as usize], cid, col);
            }
        }

        let row = self.archetypes[arch_id.0 as usize].entities.len() as u32;
        self.archetypes[arch_id.0 as usize].entities.push(entity);
        self.entity_slots[idx as usize].archetype = arch_id;
        self.entity_slots[idx as usize].row = row;

        let n = self.archetypes[arch_id.0 as usize].active_cids.len();
        for i in 0..n {
            let cid = self.archetypes[arch_id.0 as usize].active_cids[i];
            let ops = row_ops(cid)?;
            let col = Self::imp_get_erased_mut(&mut self.archetypes[arch_id.0 as usize], cid).unwrap();
            (ops.push_default)(col.as_mut());
        }

        Some(entity)
    }

    /// Write one field's value into `entity`'s existing column for `cid` at
    /// its row, via the field's own
    /// [`crate::replication::FieldOps::decode_into`] closure — no raw
    /// pointers, no byte-width guessing; the closure downcasts to the
    /// concrete column type itself.
    ///
    /// A dead entity or a missing column is a silent no-op (`Ok(())`) —
    /// expected in ordinary operation (e.g. a stale delta arriving after a
    /// despawn, or a relevance change) — but a genuine decode failure from
    /// `decode_into` itself (malformed bytes) is propagated as `Err`.
     fn write_component_field(
        &mut self,
        entity: Entity,
        cid: ComponentId,
        decode_into: &(dyn Fn(&mut dyn ErasedColumn, usize, &[u8]) -> Result<(), crate::replication::ErrorCode>
              + Send
              + Sync),
        bytes: &[u8],
    ) -> Result<(), crate::replication::ErrorCode> {
        if !self.imp_is_alive(entity) {
            return Ok(());
        }
        let (arch_id, row) = {
            let s = &self.entity_slots[entity.index() as usize];
            (s.archetype, s.row as usize)
        };
        let Some(col) = Self::imp_get_erased_mut(&mut self.archetypes[arch_id.0 as usize], cid) else {
            return Ok(());
        };
        let result = decode_into(col.as_mut(), row, bytes);
        // `Delta::apply` writing remote state into this World is a real
        // mutation: change-journal readers (live editor UI reading the same
        // replicated World) must see it. A malformed-bytes `Err` wrote
        // nothing.
        if result.is_ok() {
            self.imp_record_journal(entity, cid, crate::change_journal::ComponentChangeKind::Mutated);
            self.imp_notify_object_write(entity, cid, crate::change_journal::ComponentChangeKind::Mutated);
        }
        result
    }

     fn imp_get_or_create_archetype(&mut self, key: ArchetypeKey) -> ArchetypeId {
        if let Some(&id) = self.archetype_index.get(&key) {
            return id;
        }
        let id = ArchetypeId(self.archetypes.len() as u32);
        self.archetypes.push(Archetype::new(id, key.clone()));
        self.archetype_index.insert(key, id);
        id
    }

    /// Moves one column's element at `old_row` in `old_arch_id` into a
    /// (possibly newly-created) column of the same `cid` in `new_arch_id`.
    /// Shared by [`Self::migrate_row`]/[`Self::migrate_row_skip`].
    ///
    /// Uses the zero-allocation [`ErasedColumn::swap_remove_into`]/
    /// [`ErasedColumn::push_from`] path (through a stack-allocated
    /// [`MoveScratch`]) whenever the element fits it -- true for the
    /// overwhelming majority of real components (anything up to 128 bytes
    /// at up to 16-byte alignment; a 4x4 `[f32; 16]` transform matrix is
    /// exactly 64 bytes at 4-byte alignment, well inside it). Before this,
    /// EVERY column moved during EVERY migration went through
    /// [`ErasedColumn::swap_remove_erased`]/[`ErasedColumn::push_erased`] --
    /// a `Box::new` heap allocation on the way out and a matching
    /// deallocation on the way in, for every single component on every
    /// single entity that migrates. An entity with N components paid for
    /// 2N allocator round trips on every `insert`/`remove` that changed its
    /// archetype. Only a component whose size/alignment genuinely exceeds
    /// the inline scratch capacity (rare) still pays that cost, via the
    /// original path kept as a correctness fallback.
    #[inline]
    fn move_column_row(
        &mut self,
        old_arch_id: ArchetypeId,
        old_row: usize,
        new_arch_id: ArchetypeId,
        cid: ComponentId,
    ) {
        if !Self::imp_has_column_id(&self.archetypes[new_arch_id.0 as usize], cid) {
            let proto = Self::imp_get_erased(&self.archetypes[old_arch_id.0 as usize], cid)
                .unwrap()
                .new_empty();
            Self::imp_set_column(&mut self.archetypes[new_arch_id.0 as usize], cid, proto);
        }

        let (elem_size, elem_align) = {
            let src = Self::imp_get_erased(&self.archetypes[old_arch_id.0 as usize], cid).unwrap();
            (src.element_size(), src.element_align())
        };

        if elem_size <= MoveScratch::CAP && elem_align <= MoveScratch::ALIGN {
            let mut scratch = MoveScratch::new();
            // SAFETY: `scratch` is `MoveScratch::CAP` bytes, `repr(align(16))`
            // (>= `MoveScratch::ALIGN`), and the check above confirms this
            // column's element fits both bounds -- `swap_remove_into`'s
            // safety contract (valid for writes, sufficiently aligned)
            // holds. `old_row` is in bounds because the caller only ever
            // reaches here for a real occupied row of `old_arch_id`.
            unsafe {
                Self::imp_get_erased_mut(&mut self.archetypes[old_arch_id.0 as usize], cid)
                    .unwrap()
                    .swap_remove_into(old_row, scratch.as_mut_ptr());
            }
            // SAFETY: `scratch` now holds a valid, initialized, properly
            // aligned instance of this column's element type -- written by
            // `swap_remove_into` immediately above, with no intervening use
            // of `scratch`. `push_from` is called exactly once per
            // `swap_remove_into` on this path, upholding the "logical
            // ownership handoff, exactly once" contract both methods
            // document -- no double-move, no leak.
            unsafe {
                Self::imp_get_erased_mut(&mut self.archetypes[new_arch_id.0 as usize], cid)
                    .unwrap()
                    .push_from(scratch.as_ptr());
            }
        } else {
            // Fallback: an element too large or too strictly aligned for
            // the inline scratch buffer (rare) -- the original Box-based
            // path. Still fully correct, just not allocation-free.
            let ptr = unsafe {
                Self::imp_get_erased_mut(&mut self.archetypes[old_arch_id.0 as usize], cid)
                    .unwrap()
                    .swap_remove_erased(old_row)
            };
            unsafe {
                Self::imp_get_erased_mut(&mut self.archetypes[new_arch_id.0 as usize], cid)
                    .unwrap()
                    .push_erased(ptr);
            }
        }
    }

    /// Move the entity and all component data from `old_arch_id`/`old_row`
    /// into `new_arch_id`.
    ///
    /// Order of operations (single cohesive window):
    /// 1. Push entity to destination `.entities` (first).
    /// 2. For each component in `active_cids` of the source archetype:
    ///    swap-remove from the source column, ensure the destination column
    ///    exists, and push into it.
    /// 3. Swap-remove the entity from the source archetype and fix the
    ///    swapped-in entity's slot row.
    /// 4. Update the migrated entity's slot.
    ///
    /// The caller is responsible for pushing any *new* component value (not
    /// present in the source archetype) *after* this returns.
    fn imp_migrate_row(
        &mut self,
        entity: Entity,
        old_arch_id: ArchetypeId,
        old_row: usize,
        new_arch_id: ArchetypeId,
    ) {
        // Phase 1: push entity to destination first.
        let new_row = self.archetypes[new_arch_id.0 as usize].entities.len() as u32;
        self.archetypes[new_arch_id.0 as usize]
            .entities
            .push(entity);

        // Phase 2: broadcast each source column into the destination using
        // the pre-computed `active_cids` slice (no heap allocation for the
        // slice itself, and -- via `move_column_row`'s inline scratch path
        // -- none for the moved element's bytes either, for the
        // overwhelming majority of component types).
        let n = self.archetypes[old_arch_id.0 as usize].active_cids.len();
        for i in 0..n {
            let cid = {
                // isolated immutable borrow â€” released before the mutable one
                let src = &self.archetypes[old_arch_id.0 as usize];
                src.active_cids[i]
            };
            self.move_column_row(old_arch_id, old_row, new_arch_id, cid);
        }

        // Phase 3: remove entity from old archetype; fix swapped-in slot.
        let moved = {
            let old_arch = &mut self.archetypes[old_arch_id.0 as usize];
            old_arch.entities.swap_remove(old_row);
            if old_row < old_arch.entities.len() {
                Some(old_arch.entities[old_row])
            } else {
                None
            }
        };
        if let Some(m) = moved {
            self.entity_slots[m.index() as usize].row = old_row as u32;
        }

        // Phase 4: update the migrated entity's slot.
        let slot = &mut self.entity_slots[entity.index() as usize];
        slot.archetype = new_arch_id;
        slot.row = new_row;
    }

    /// Move all components EXCEPT `skip_cid` and push the entity into the
    /// destination archetype.
    ///
    /// Same ordering as [`migrate_row`]: entity first, then columns, then
    /// slot updates.
    fn imp_migrate_row_skip(
        &mut self,
        entity: Entity,
        old_arch_id: ArchetypeId,
        old_row: usize,
        new_arch_id: ArchetypeId,
        skip_cid: ComponentId,
    ) {
        // Phase 1: push entity to destination first.
        let new_row = self.archetypes[new_arch_id.0 as usize].entities.len() as u32;
        self.archetypes[new_arch_id.0 as usize]
            .entities
            .push(entity);

        // Phase 2: migrate all columns except `skip_cid` (see
        // `migrate_row`'s identical use of `move_column_row` for the
        // zero-allocation rationale).
        let n = self.archetypes[old_arch_id.0 as usize].active_cids.len();
        for i in 0..n {
            let cid = {
                let src = &self.archetypes[old_arch_id.0 as usize];
                src.active_cids[i]
            };
            if cid == skip_cid {
                continue;
            }
            self.move_column_row(old_arch_id, old_row, new_arch_id, cid);
        }

        // Phase 3: remove entity from old archetype; fix swapped-in slot.
        let moved = {
            let old_arch = &mut self.archetypes[old_arch_id.0 as usize];
            old_arch.entities.swap_remove(old_row);
            if old_row < old_arch.entities.len() {
                Some(old_arch.entities[old_row])
            } else {
                None
            }
        };
        if let Some(m) = moved {
            self.entity_slots[m.index() as usize].row = old_row as u32;
        }

        // Phase 4: update the migrated entity's slot.
        let slot = &mut self.entity_slots[entity.index() as usize];
        slot.archetype = new_arch_id;
        slot.row = new_row;
    }

}

pub(crate) const API_WORLD_WORLD: pulsar_scenedb::world::WorldWorldFns = pulsar_scenedb::world::WorldWorldFns {
    new: <World as WorldWorldImpl>::imp_new,
    #[cfg(feature = "telemetry")]
    set_inspector_callback: <World as WorldWorldImpl>::imp_set_inspector_callback,
    #[cfg(feature = "telemetry")]
    set_inspector_metadata_callback: <World as WorldWorldImpl>::imp_set_inspector_metadata_callback,
    #[cfg(feature = "telemetry")]
    set_inspector_request_queue: <World as WorldWorldImpl>::imp_set_inspector_request_queue,
    #[cfg(feature = "telemetry")]
    set_inspector_response_callback: <World as WorldWorldImpl>::imp_set_inspector_response_callback,
    new_with_change_tracker: <World as WorldWorldImpl>::imp_new_with_change_tracker,
    attach_change_tracker: <World as WorldWorldImpl>::imp_attach_change_tracker,
    detach_change_tracker: <World as WorldWorldImpl>::imp_detach_change_tracker,
    revision: <World as WorldWorldImpl>::imp_revision,
    open_change_cursor_id: <World as WorldWorldImpl>::imp_open_change_cursor_id,
    read_changes: <World as WorldWorldImpl>::imp_read_changes,
    set_object_resolver: <World as WorldWorldImpl>::imp_set_object_resolver,
    object_of: <World as WorldWorldImpl>::imp_object_of,
    unsubscribe_object: <World as WorldWorldImpl>::imp_unsubscribe_object,
    object_subscribers: <World as WorldWorldImpl>::imp_object_subscribers,
    notify_object_write: <World as WorldWorldImpl>::imp_notify_object_write,
    record_journal: <World as WorldWorldImpl>::imp_record_journal,
    handle_ref_count: <World as WorldWorldImpl>::imp_handle_ref_count,
    handle_audit: <World as WorldWorldImpl>::imp_handle_audit,
    #[cfg(feature = "gpu")]
    attach_gpu_mirror: <World as WorldWorldImpl>::imp_attach_gpu_mirror,
    #[cfg(feature = "gpu")]
    detach_gpu_mirror: <World as WorldWorldImpl>::imp_detach_gpu_mirror,
    #[cfg(feature = "gpu")]
    flush_gpu_mirror: <World as WorldWorldImpl>::imp_flush_gpu_mirror,
    publish_inspector_snapshot: <World as WorldWorldImpl>::imp_publish_inspector_snapshot,
    #[cfg(feature = "gpu")]
    touch_tier: <World as WorldWorldImpl>::imp_touch_tier,
    #[cfg(feature = "gpu")]
    release_tier: <World as WorldWorldImpl>::imp_release_tier,
    #[cfg(feature = "gpu")]
    reserve_gpu_mirror_capacity: <World as WorldWorldImpl>::imp_reserve_gpu_mirror_capacity,
    #[cfg(feature = "gpu")]
    shrink_gpu_mirror_to_fit: <World as WorldWorldImpl>::imp_shrink_gpu_mirror_to_fit,
    assert_archetype_consistency: <World as WorldWorldImpl>::imp_assert_archetype_consistency,
    reserve_entities: <World as WorldWorldImpl>::imp_reserve_entities,
    spawn: <World as WorldWorldImpl>::imp_spawn,
    spawn_tracked: <World as WorldWorldImpl>::imp_spawn_tracked,
    spawn_inner: <World as WorldWorldImpl>::imp_spawn_inner,
    despawn: <World as WorldWorldImpl>::imp_despawn,
    despawn_tracked: <World as WorldWorldImpl>::imp_despawn_tracked,
    is_alive: <World as WorldWorldImpl>::imp_is_alive,
    has_column_id: <World as WorldWorldImpl>::imp_has_column_id,
    get_erased_mut: <World as WorldWorldImpl>::imp_get_erased_mut,
    get_erased: <World as WorldWorldImpl>::imp_get_erased,
    set_column: <World as WorldWorldImpl>::imp_set_column,
    insert_dyn: <World as WorldWorldImpl>::imp_insert_dyn,
    remove_dyn: <World as WorldWorldImpl>::imp_remove_dyn,
    has_component: <World as WorldWorldImpl>::imp_has_component,
    get_dyn: <World as WorldWorldImpl>::imp_get_dyn,
    get_dyn_mut: <World as WorldWorldImpl>::imp_get_dyn_mut,
    locate: <World as WorldWorldImpl>::imp_locate,
    get_or_create_archetype: <World as WorldWorldImpl>::imp_get_or_create_archetype,
    migrate_row: <World as WorldWorldImpl>::imp_migrate_row,
    migrate_row_skip: <World as WorldWorldImpl>::imp_migrate_row_skip,
};






pub(crate) trait InsertDynErrorWorldImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_into_value(self) -> Box<dyn Any + Send + Sync>;
}

impl InsertDynErrorWorldImpl for InsertDynError {
    /// The value that was not inserted.
     fn imp_into_value(self) -> Box<dyn Any + Send + Sync> {
        match self {
            Self::DeadEntity { value, .. } | Self::Unregistered { value } => value,
        }
    }

}

pub(crate) const API_WORLD_INSERTDYNERROR: pulsar_scenedb::world::InsertDynErrorWorldFns = pulsar_scenedb::world::InsertDynErrorWorldFns {
    into_value: <InsertDynError as InsertDynErrorWorldImpl>::imp_into_value,
};


pub(crate) trait InsertDynErrorDisplayImpl: Sized {
    #[allow(dead_code, clippy::all)]
    fn imp_fwd_display_fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result;
}
impl InsertDynErrorDisplayImpl for InsertDynError {
    fn imp_fwd_display_fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DeadEntity { entity, .. } => write!(f, "insert_dyn on dead entity {entity}"),
            Self::Unregistered { .. } => f.write_str(
                "insert_dyn of a type never registered with pulsar_scenedb::component::register_component",
            ),
        }
    }
}

pub(crate) const API_WORLD_INSERTDYNERROR_DISPLAY: pulsar_scenedb::world::InsertDynErrorDisplayFns = pulsar_scenedb::world::InsertDynErrorDisplayFns {
    fwd_display_fmt: <InsertDynError as InsertDynErrorDisplayImpl>::imp_fwd_display_fmt,
};









struct ErasedInsert {
    info: crate::component::ErasedComponentInfo,
    value: Box<dyn Any + Send + Sync>,
}

impl InsertSource for ErasedInsert {
    fn component_id(&self) -> ComponentId {
        self.info.id
    }
    fn value_type_id(&self) -> std::any::TypeId {
        (*self.value).type_id()
    }
    fn value_ptr(&self) -> *const () {
        &*self.value as *const (dyn Any + Send + Sync) as *const ()
    }
    fn value_size(&self) -> usize {
        std::mem::size_of_val(&*self.value)
    }
    fn new_column(&self) -> Box<dyn ErasedColumn> {
        (self.info.new_column)()
    }
    fn overwrite(self, col: &mut dyn ErasedColumn, row: usize) {
        let old = col
            .replace_boxed(row, self.value)
            .unwrap_or_else(|_| unreachable!("the ComponentId was resolved from this value's TypeId"));
        drop(old);
    }
    fn push(self, col: &mut dyn ErasedColumn) {
        col.push_boxed(self.value)
            .unwrap_or_else(|_| unreachable!("the ComponentId was resolved from this value's TypeId"));
    }
}
